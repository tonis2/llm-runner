// The operations a model is written in, over Tensors and views of them.
//
// Each is one kernel dispatch (or two), recorded and not waited for: a model's
// forward pass is a long list of these and one `submit()` at the end. Shapes are
// passed rather than read off the tensors, because the same buffer is reused at
// many shapes - that is what an activation buffer is.
//
// `independent` on the ops that take it leaves out the barrier after the
// dispatch: the next op does not read what this one wrote (Q, K and V are three
// matmuls over one input).

import { GGML, f32 } from './llm.js';
import { dispatch, dispatchCount, pc, groups, flashDefines, submit } from './gpu.js';

// Whether Q8_0 matmuls may run on the matrix cores, in float16. They do when
// the device has cooperative matrices and 64-wide subgroups (the kernel's
// layout), unless a plugin turns it off with `useMatrixCores(false)`.
const L = three.compute.limits;
let matrixCores = L.cooperativeMatrix && L.subgroupSize === 64;
let coopWave32 = L.cooperativeMatrix;
export function useMatrixCores(on) {
	matrixCores = on && L.cooperativeMatrix && L.subgroupSize === 64;
	coopWave32 = on && L.cooperativeMatrix;
}
export function matrixCoresOn() { return matrixCores || coopWave32; }

// y[seq, out] = x[seq, in] @ W[rowOffset .. rowOffset + out, :]^T
//
// `exact` keeps a Q8_0 or FP8 matmul in float32 when the matrix cores are on: their
// operands are float16, so an x that can pass 65504 (the input of a SwiGLU
// down-projection in a model with large activations) has to take the slow path.
//
// A weight with `adapters` (unmerged LoRAs, see `core/weights/lora.js`) has each one's
// rows that fall in the slice added on: y += x @ A^T @ B^T, B carrying the scale.
export function matmul(w, x, y, out, inDim, seq, rowOffset = 0, independent = false, exact = false) {
	const push = pc('uuuu', out, inDim, seq, rowOffset);
	const adapters = w.adapters;
	// The adapters' dispatches read y, so the base matmul keeps its barrier.
	if (adapters) independent = false;
	switch (w.type) {
		case GGML.Q8_0:
			if (matrixCores && !exact && seq >= 16) {
				dispatch('matmul_q8_coop', [w, x, y], [groups(seq, 128) * groups(out, 128)], push, independent);
			} else if (seq >= 64) {
				// Without matrix cores: an 8x8 patch a thread, half the shared-memory
				// reads per multiply-add of the 4x4 kernel.
				dispatch('matmul_q8_8x8', [w, x, y], [groups(seq, 128) * groups(out, 128)], push, independent);
			} else {
				dispatch('matmul_q8', [w, x, y], [groups(seq, 64) * groups(out, 64)], push, independent);
			}
			break;
		case GGML.F8_E4M3:
			if (matrixCores && !exact && seq >= 16) {
				dispatch('matmul_f8_coop', [w, x, y], [groups(seq, 128) * groups(out, 128)], push, independent);
			} else {
				dispatch('matmul_f8', [w, x, y], [groups(seq, 64) * groups(out, 64)], push, independent);
			}
			break;
		case GGML.F16:
			// The weight as stored (a GGUF's F16), its halves straight into the
			// matrix cores' operands; a handful of rows, or no matrix cores, take
			// the one-output-a-workgroup kernel.
			if (matrixCores && !exact && seq >= 16 && inDim % 32 === 0) {
				dispatch('matmul_f16_coop', [w, x, y], [groups(seq, 128) * groups(out, 128)], push, independent);
			} else {
				dispatch('matmul_f16_rows', [w, x, y], [seq, out], push, independent);
			}
			break;
		case GGML.F32:
			if (seq <= 4) dispatch('matmul_f32_rows', [w, x, y], [seq, out], push, independent);
			else dispatch('matmul_f32', [w, x, y], [groups(seq, 64) * groups(out, 64)], push, independent);
			break;
		default:
			throw new Error(`matmul: no kernel for weight type ${w.typeName ?? w.type} (${w.name})`);
	}
	if (adapters) applyAdapters(adapters, x, y, out, inDim, seq, rowOffset);
}

// x @ A^T for the adapters, one buffer for all of them: each adapter's two
// dispatches keep their barriers, so the next one cannot write it early.
let adapterScratch = null;
function adapterRows(count) {
	if (!adapterScratch || adapterScratch.elements < count) {
		if (adapterScratch) {
			// Recorded work may still read the old buffer.
			submit();
			adapterScratch.dispose();
		}
		adapterScratch = f32(count);
	}
	return adapterScratch;
}

// The adapters of weights that read one input (Q, K and V; the two halves of a
// fused gate/up) share a `group`: their A matrices stacked, so one matmul gives
// x @ A^T for all of them. The scratch holds it until anything else is
// dispatched: a member's matmul reuses it when the only dispatch since is its
// own base matmul, over the same x.
function applyAdapters(adapters, x, y, out, inDim, seq, rowOffset) {
	for (const ad of adapters) {
		const lo = Math.max(rowOffset, ad.rowOffset), hi = Math.min(rowOffset + out, ad.rowOffset + ad.rows);
		if (lo >= hi) continue;
		const g = ad.group;
		const r = g.ready;
		if (!(r && r.x === x && r.seq === seq && r.inDim === inDim && dispatchCount() === r.at)) {
			matmul(g.a, x, adapterRows(seq * g.rank), g.rank, inDim, seq);
			g.ready = { x, seq, inDim, at: 0 };
		}
		const count = hi - lo;
		dispatch('lora_up_add', [adapterScratch, ad.b, y], [groups(seq, 64) * groups(count, 64)],
			pc('uuuuuuuu', count, ad.rank, seq, lo - ad.rowOffset, out, lo - rowOffset, g.rank, ad.col));
		g.ready.at = dispatchCount();
	}
	// The next member's base matmul is the one dispatch allowed in between.
	for (const ad of adapters) if (ad.group.ready) ad.group.ready.at = dispatchCount() + 1;
}

// y = x @ W^T + b, W f32 [out, in].
export function linearBias(w, b, x, y, out, inDim, seq) {
	dispatch('linear_bias', [w, b, x, y], [seq * out], pc('uuu', out, inDim, seq));
}

export function silu(x, n) { dispatch('silu', [x], [groups(n, 256)], pc('u', n)); }
export function mul(a, b, n) { dispatch('elemwise_mul', [a, b], [groups(n, 256)], pc('u', n)); }
// gate = silu(gate) * up * scale.
export function siluMul(gate, up, n, scale = 1) { dispatch('silu_mul', [gate, up], [groups(n, 256)], pc('uf', n, scale)); }
export function add(acc, src, n) { dispatch('residual_add', [acc, src], [groups(n, 256)], pc('u', n)); }

export function rmsNorm(x, weight, y, dim, rows, eps) {
	dispatch('rmsnorm_batch', [x, weight, y], [rows], pc('ufu', dim, eps, rows));
}
export function layerNorm(x, y, dim, rows, eps = 1e-6) {
	dispatch('batch_layernorm', [x, y], [rows], pc('ufuu', dim, eps, rows, 0));
}
// Per-head RMSNorm in place on [rows, heads * headDim]. `headNorm` is a
// workgroup per (row, head); `headNormSmall` a thread per (row, head), for
// small heads where a workgroup is mostly idle.
export function headNorm(x, weight, heads, headDim, rows, eps = 1e-6) {
	dispatch('batch_head_norm', [x, weight], [rows * heads], pc('uuuf', heads, headDim, rows, eps));
}
export function headNormSmall(x, weight, heads, headDim, rows, eps, independent = false) {
	dispatch('head_rmsnorm_batch', [x, weight], [groups(rows * heads, 256)], pc('uuuf', headDim, heads, rows, eps), independent);
}
// The Wan-style VAE norm on [C, spatial]: per pixel, x / |x| * sqrt(C) * gamma,
// then SiLU when `silu`.
export function channelRmsNorm(x, gamma, y, channels, spatial, silu = false) {
	dispatch('channel_rmsnorm', [x, gamma, y], [groups(spatial, 256)], pc('uuu', channels, spatial, silu ? 1 : 0));
}
// The residual VAE's parameter-free shortcuts, added into `y`: AvgDown3D from
// [inC, h*fs, w*fs] to [outC, h, w], and DupUp3D from [inC, h, w] to
// [outC, 2h, 2w]. `ftN` is the temporal factor (1 or 2) of one frame.
export function avgDownAdd(x, y, inC, outC, h, w, ftN, fs) {
	dispatch('avg_down', [x, y], [groups(outC * h * w, 256)], pc('uuuuuu', inC, outC, h, w, ftN, fs));
}
export function dupUpAdd(x, y, inC, outC, h, w, ftN) {
	dispatch('dup_up', [x, y], [groups(outC * h * w * 4, 256)], pc('uuuuu', inC, outC, h, w, ftN));
}
export function groupNorm(x, weight, bias, y, channels, spatial, numGroups = 32, eps = 1e-6) {
	dispatch('group_norm', [x, weight, bias, y], [numGroups], pc('uuuf', channels, spatial, numGroups, eps));
}

// out = x * (1 + mod[scaleAt + d]) + mod[shiftAt + d]
export function modulate(x, mod, y, n, dim, scaleAt, shiftAt) {
	dispatch('adaln_modulate', [x, mod, mod, y], [groups(n, 256)], pc('uuuu', n, dim, scaleAt, shiftAt));
}
// residual += mod[gateAt + d] * x
export function gatedAdd(residual, mod, x, n, dim, gateAt) {
	dispatch('gated_residual_linear', [residual, mod, x], [groups(n, 256)], pc('uuuu', n, dim, gateAt, 0));
}

// Rotate-half RoPE from cos/sin tables [tokens, headDim / 2] on [tokens, heads * headDim].
export function ropeNeox(x, cos, sin, headDim, heads, tokens, independent = false) {
	dispatch('rope_neox', [x, cos, sin], [groups(tokens * heads * (headDim / 2), 128)], pc('uuuu', headDim, heads, tokens, 0), independent);
}
// Rotary from tables on [heads, seq, 128].
export function mrope(x, cos, sin, seq, heads, independent = false) {
	dispatch('mrope', [x, cos, sin], [1, seq, heads], pc('uuuu', seq, heads, 0, 0), independent);
}
export function transposeHeads(x, y, seq, heads, headDim, direction = 0, independent = false) {
	dispatch('transpose_heads', [x, y], [groups(seq * heads * headDim, 256)], pc('uuuu', seq, heads, headDim, direction), independent);
}
export function transposeChannelSpatial(x, y, channels, spatial, direction) {
	dispatch('transpose_channel_spatial', [x, y], [groups(channels * spatial, 256)], pc('uuu', channels, spatial, direction));
}

// Q, K, V [heads, seq, hd] -> out [seq, heads * hd], non-causal.
export function flashAttention(q, k, v, out, heads, seq, hd = 128) {
	if (coopWave32 && hd === 128 && (L.maxSharedMemory ?? 0) >= 34000) {
		flashAttentionSplit(q, null, null, k, v, out, heads, seq, 0, seq);
		return;
	}
	if (hd === 64) {
		// Each row split over 4 threads, 2 rows a thread, in registers. Written
		// for GPUs without matrix cores, it is also twice the general kernel's
		// speed on one with them (tests/attention_64.js), which has no head-64
		// kernel of its own.
		dispatch('flash_attention_64', [q, k, v, out], [groups(seq, 64), heads], pc('uuf', heads, seq, 1 / Math.sqrt(hd)));
		return;
	}
	dispatch('flash_attention', [q, k, v, out], [groups(seq, 16), heads], pc('uuuf', hd, heads, seq, 1 / Math.sqrt(hd)), false, flashDefines(hd));
}
// Q [heads, qLen, 128] over the keys of a cached prefix (k1, v1: [heads, l1,
// 128]) followed by the current ones (k2, v2: [heads, l2, 128]); out [qLen,
// heads * 128]. `limits` (a buffer of uints, one a query row, not falling)
// caps the keys each row sees - a block-causal mask. A prefix that is not
// packed gives `layout` { stride, skipAt, skipLen }: its rows `stride` apart a
// head, and keys from `skipAt` on read `skipLen` rows further in.
// `scale` is the scores' (1 / sqrt(128) for a true head width of 128).
export function flashAttentionSplit(q, k1, v1, k2, v2, out, heads, qLen, l1, l2, limits = null, layout = null, scale = 1 / Math.sqrt(128)) {
	const bindings = [q, l1 > 0 ? k1 : k2, l1 > 0 ? v1 : v2, k2, v2, limits ?? q, out];
	const { stride = l1, skipAt = l1, skipLen = 0 } = layout ?? {};
	const use48k = (L.maxSharedMemory ?? 0) < 64000;
	const name = use48k ? 'flash_attention_split_48k' : 'flash_attention_split';
	const rowsPerWg = use48k ? 64 : 128;
	dispatch(name, bindings, [groups(qLen, rowsPerWg), heads],
		pc('uuuufuuuu', heads, qLen, l1, l2, scale, limits ? 1 : 0, stride, skipAt, skipLen));
}
// Head-64 attention on the matrix cores, from rows: q, k, v [seq, heads * 64]
// zero-padded to head width 128 in `pad` ({ q, k, v, o }, [heads, seq, 128]
// each), the split kernel at width 64's scale, the result back to rows out
// [seq, heads * 64]. Twice the work of flash_attention_64 and still twice its
// speed, layout included (DINOv3's 20 heads at 789 tokens: 0.80 ms to 1.58).
export function attention64Padded(q, k, v, out, pad, heads, seq) {
	padHeads(q, pad.q, seq, heads, 64, 128);
	padHeads(k, pad.k, seq, heads, 64, 128);
	padHeads(v, pad.v, seq, heads, 64, 128);
	flashAttentionSplit(pad.q, null, null, pad.k, pad.v, pad.o, heads, seq, 0, seq, null, null, 1 / 8);
	copyRows(pad.o, out, seq * heads, 64, 64, 0, 128);
}
// GQA over a whole prompt, Q [n, qHeads * hd], K/V [n, kvHeads * hd];
// `causal` false lets every token see every other (an LLM2Vec encoder).
export function attentionGqa(q, k, v, out, headDim, kvHeads, qHeads, tokens, causal) {
	dispatch('attention_gqa', [q, k, v, out], [qHeads, tokens], pc('uuuufu', headDim, kvHeads, qHeads, tokens, 1 / Math.sqrt(headDim), causal ? 1 : 0));
}
// Many short attentions over rows of [rows, heads * hd] buffers, picked by
// strides (see attention_rows.shady): `s` is { lq, lk, sequences, qOff, qBs, qIs,
// kvOff, kvBs, kvIs, scale }, strides in rows. `bias` (or null) is added to
// the scores at [sequence * biasBs + (head * lq + i) * lk + key]. lk <= 1024,
// hd <= 128.
export function attentionRows(q, k, v, out, heads, hd, s, bias = null, biasBs = 0) {
	const push = pc('uuuuuuuuuuuuf', heads, hd, s.lq, s.lk, s.qOff ?? 0, s.qBs ?? 0, s.qIs ?? 1,
		s.kvOff ?? 0, s.kvBs ?? 0, s.kvIs ?? 1, biasBs, bias ? 1 : 0, s.scale ?? 1 / Math.sqrt(hd));
	dispatch('attention_rows', [q, k, v, bias ?? q, out], [s.lq, heads, s.sequences ?? 1], push);
}
export function attentionCausal(q, k, v, out, headDim, kvHeads, qHeads, tokens) {
	attentionGqa(q, k, v, out, headDim, kvHeads, qHeads, tokens, true);
}
// The queries `start` .. `start + count` only, so a caller can cut a large one
// up (the Flux VAE's mid block at 1024 is seconds of work).
export function vaeAttention(q, k, v, out, channels, spatial, start = 0, count = spatial) {
	dispatch('vae_attention', [q, k, v, out], [count], pc('uuufuuu', channels, 1, spatial, 1 / Math.sqrt(channels), channels, start, count));
}

export function timestepEmbed(out, dim, timestep) {
	dispatch('timestep_embed', [out], [groups(dim, 256)], pc('uf', dim, timestep));
}
// A crop warped out of an 8-bit image (warp_crop.shady): `image` its bytes,
// `geo` and `wts` the positions (core/image/warp.js cropGeometry), out [3, height,
// width], normalised by `norm` { mean, std } (per channel) or the bytes.
export function warpCrop(image, geo, wts, out, width, height, channels, norm = null) {
	const m = norm?.mean ?? [0, 0, 0], s = norm?.std ?? [1, 1, 1];
	dispatch('warp_crop', [image, geo, wts, out], [groups(width * height, 256)], pc('uuuuffffff', width, height, channels, norm ? 1 : 0, ...m, ...s));
}
export function patchify(latent, patches, channels, height, width, patchSize = 1) {
	dispatch('patchify', [latent, patches], [groups(channels * height * width, 256)], pc('uuuu', channels, height, width, patchSize));
}
export function unpatchify(patches, latent, channels, height, width, patchSize = 1) {
	dispatch('unpatchify', [patches, latent], [groups(channels * height * width, 256)], pc('uuuu', channels, height, width, patchSize));
}
export function eulerStep(x, v, n, dt) {
	dispatch('flow_euler_step', [x, v], [groups(n, 256)], pc('uf', n, dt));
}
// Guidance on [channels, spatial] velocities: v (the unconditional one coming
// in) = v + s * (cond - v), and with `rescale` each pixel's channel vector put
// back to cond's length.
export function cfgCombine(cond, v, channels, spatial, s, rescale) {
	dispatch('cfg_combine', [cond, v], [groups(spatial, 256)], pc('uufu', channels, spatial, s, rescale ? 1 : 0));
}
export function concatRows(a, b, out, rows, aCols, bCols) {
	dispatch('concat_rows', [a, b, out], [groups(rows * (aCols + bCols), 256)], pc('uuu', rows, aCols, bCols));
}
export function copyRows(src, dst, rows, cols, dstStride, dstCol, srcStride = cols) {
	dispatch('copy_rows', [src, dst], [groups(rows * cols, 256)], pc('uuuuu', rows, cols, dstStride, dstCol, srcStride));
}
export function upsample2x(x, y, channels, h, w) {
	dispatch('upsample_nearest', [x, y], [groups(channels * h * w * 4, 256)], pc('uuu', channels, h, w));
}
export function scaleShiftClamp(x, y, n, scale, shift) {
	dispatch('scale_shift_clamp', [x, y], [groups(n, 256)], pc('uff', n, scale, shift));
}

// 2D convolution. `conv` is { weight, bias, inC, outC, k }; weights [k, k, in, out].
// A conv with no bias has `bias` null.
// `out` overrides the output size: a stride-2 downsample with diffusers'
// pad-bottom-right is pad 0 and exactly half the input, the missing row and
// column read as zeros. `reflect` pads by reflection (torch's
// padding_mode="reflect") instead of with zeros.
export function conv2d(conv, x, y, h, w, stride = 1, pad = null, out = null, reflect = false) {
	const k = conv.k;
	const p = pad ?? (k === 3 ? 1 : 0);
	const oh = out ? out.h : Math.floor((h + 2 * p - k) / stride) + 1;
	const ow = out ? out.w : Math.floor((w + 2 * p - k) / stride) + 1;
	const bias = conv.bias ?? conv.weight;
	const push = pc('uuuuuuuuuuuu', conv.inC, conv.outC, h, w, k, k, stride, p + (reflect && p > 0 ? 65536 : 0), 1, oh, ow, conv.bias ? 1 : 0);
	// A narrow input that is not a multiple of 32 (144) runs a half-empty last chunk.
	const coopIn = conv.inC % 32 === 0 || (conv.inC % 16 === 0 && conv.inC >= 128);
	if (stride === 1 && 2 * p === k - 1 && (matrixCores || coopWave32) && coopIn && conv.outC % 4 === 0) {
		// A size-keeping conv (3x3 or 1x1) as an implicit GEMM on the matrix cores.
		dispatch(matrixCores ? 'conv2d_coop' : 'conv2d_coop_w32', [conv.weight, bias, x, y], [groups(oh * ow, 128) * groups(conv.outC, 128)], push);
	} else if (k === 3 && stride === 1 && p === 1) {
		dispatch('conv2d_3x3', [conv.weight, bias, x, y], [groups(ow, 16), groups(oh, 16), groups(conv.outC, 4)], push);
	} else {
		dispatch('conv2d', [conv.weight, bias, x, y], [groups(oh * ow, 256), conv.outC], push);
	}
	return { h: oh, w: ow };
}

// out = x * (1 + mod[scaleAt + d])
export function scaleModulate(x, mod, y, n, dim, scaleAt) {
	dispatch('scale_modulate', [x, mod, y], [groups(n, 256)], pc('uuuu', n, dim, scaleAt, 0));
}
// residual += tanh(mod[gateAt + d]) * x
export function gatedAddTanh(residual, mod, x, n, dim, gateAt) {
	dispatch('gated_residual_tanh', [residual, mod, x], [groups(n, 256)], pc('uuuu', n, dim, gateAt, 0));
}
export function biasAdd(x, bias, n, dim) { dispatch('bias_add', [x, bias], [groups(n, 256)], pc('uu', n, dim)); }
export function fillRows(row, dst, first, rows, dim) {
	if (rows > 0) dispatch('fill_rows', [row, dst], [groups(rows * dim, 256)], pc('uuu', first, rows, dim));
}
export function scale(x, n, s) { dispatch('scale', [x], [groups(n, 256)], pc('uf', n, s)); }

export function layerNormAffine(x, weight, bias, y, dim, rows, eps = 1e-6) {
	dispatch('layernorm_affine', [x, weight, bias, y], [rows], pc('ufuu', dim, eps, rows, 0));
}
export function geluErf(x, n) { dispatch('gelu_erf', [x], [groups(n, 256)], pc('u', n)); }
// CLIP's x * sigmoid(1.702 x), in place.
export function quickGelu(x, n) { dispatch('quick_gelu', [x], [groups(n, 256)], pc('u', n)); }
// [gh * gw, C] tokens to [(gh/2) * (gw/2), 4C], each 2x2 block's side by side.
export function merge2x2(x, y, gh, gw, channels) {
	dispatch('merge_2x2', [x, y], [groups(gh * gw * channels, 256)], pc('uuu', gh, gw, channels));
}
// [seq, heads * hd] to [heads, seq, hdp], zero-padded.
export function padHeads(x, y, seq, heads, hd, hdp) {
	dispatch('pad_heads', [x, y], [groups(heads * seq * hdp, 256)], pc('uuuu', seq, heads, hd, hdp));
}
// Non-causal attention of any head width up to 128 on [heads, seq, hd], the
// width a multiple of 16; `scale` for a head padded out from a narrower one.
export function flashAttentionScalar(q, k, v, out, heads, seq, hd, scale = 1 / Math.sqrt(hd)) {
	dispatch('flash_attention', [q, k, v, out], [groups(seq, 16), heads], pc('uuuf', hd, heads, seq, scale), false, flashDefines(hd));
}
export function gelu(x, n) { dispatch('gelu', [x], [groups(n, 256)], pc('u', n)); }
export function relu(x, n) { dispatch('relu', [x], [groups(n, 256)], pc('u', n)); }
// d *= (a > 0): the gradient back through relu, a being its output.
export function reluGrad(d, a, n) { dispatch('relu_grad', [d, a], [groups(n, 256)], pc('u', n)); }
// One Adam step over p [n] in place, its moments m and v kept beside it: the
// learning rate, one minus beta1 and beta2 to the step's power, the decay.
export function adamStep(p, m, v, g, n, lr, c1, c2, decay) {
	dispatch('adam_step', [p, m, v, g], [groups(n, 256)], pc('uffff', n, lr, c1, c2, decay));
}
// Heatmaps' loss and gradient: scores [images * n, joints] softmaxed over each
// image's n patches against Gaussians about target [images * joints, 4]
// (grid x, grid y, weight, -), the gradient into g and each one's loss.
export function spatialSoftmaxXent(s, g, target, loss, images, n, joints, gw, sigma, scale) {
	dispatch('spatial_softmax_xent', [s, g, target, loss], [images * joints], pc('uuuuff', n, joints, gw, images * joints, sigma, scale));
}
// tanh(x / 3) * 3 in place.
export function tanhClamp(x, n) { dispatch('tanh_clamp', [x], [groups(n, 256)], pc('u', n)); }
// Bilinear resize with align_corners = True.
export function bilinear(x, y, channels, inH, inW, outH, outW) {
	dispatch('bilinear_resize', [x, y], [groups(outH * outW, 256), channels], pc('uuuuu', channels, inH, inW, outH, outW));
}
// Stride == kernel transposed conv; `conv` weight is PyTorch's [in, out, k, k].
export function convTranspose(conv, x, y, h, w) {
	const bias = conv.bias ?? conv.weight;
	dispatch('conv_transpose', [conv.weight, bias, x, y], [groups(h * conv.k * w * conv.k, 256), conv.outC],
		pc('uuuuuu', conv.inC, conv.outC, h, w, conv.k, conv.bias ? 1 : 0));
}
// General 2D transposed conv; `conv` weight is PyTorch's [in, out, k, k].
export function convTranspose2d(conv, x, y, h, w, stride, pad = 0) {
	const oh = (h - 1) * stride - 2 * pad + conv.k;
	const ow = (w - 1) * stride - 2 * pad + conv.k;
	const bias = conv.bias ?? conv.weight;
	dispatch('conv_transpose_2d', [conv.weight, bias, x, y], [groups(oh * ow, 256), conv.outC],
		pc('uuuuuuuu', conv.inC, conv.outC, h, w, conv.k, stride, pad, conv.bias ? 1 : 0));
	return { h: oh, w: ow };
}
// General 2D max pooling over NCHW [channels, h, w].
export function maxPool2d(x, y, channels, h, w, k, stride = 1, pad = 0) {
	const oh = Math.floor((h + 2 * pad - k) / stride) + 1;
	const ow = Math.floor((w + 2 * pad - k) / stride) + 1;
	dispatch('max_pool2d', [x, y], [groups(oh * ow, 256), channels],
		pc('uuuuuuuu', channels, h, w, k, stride, pad, oh, ow));
	return { h: oh, w: ow };
}

// y = x @ W^T + b over many rows: the matmul, then the bias.
export function linearBiasRows(w, b, x, y, out, inDim, seq) {
	matmul(w, x, y, out, inDim, seq);
	biasAdd(y, b, seq * out, out);
}

// ---- 3D and sparse: TRELLIS-family models (LATO.2)

// RoPE on adjacent pairs (x[2p], x[2p+1]) of each head, from cos/sin tables
// [tokens, headDim / 2], on [tokens, heads * headDim] in place.
export function ropePairs(x, cos, sin, headDim, heads, tokens, independent = false) {
	dispatch('rope_pairs', [x, cos, sin], [groups(tokens * heads * (headDim / 2), 128)], pc('uuuu', headDim, heads, tokens, 0), independent);
}
// Per-head RMSNorm in place with a gamma per head: weight [heads * headDim].
export function headNormGamma(x, weight, heads, headDim, rows, eps = 1e-12, independent = false) {
	dispatch('head_norm_gamma', [x, weight], [rows * heads], pc('uuuf', heads, headDim, rows, eps), independent);
}
// GroupNorm over rows [rows, channels], then SiLU when `silu`.
export function groupNormRows(x, weight, bias, y, channels, rows, numGroups, eps = 1e-5, silu = false) {
	dispatch('group_norm_rows', [x, weight, bias, y], [numGroups], pc('uuufu', channels, rows, numGroups, eps, silu ? 1 : 0));
}
// A 3D convolution's patches as rows (im2col3d.shady): `grid` [X, Y, Z] of
// channel-last input, output rows `first` .. `first + rows` of `outGrid`.
export function im2col3d(x, out, channels, grid, k, stride, pad, outGrid, first, rows, cMajor) {
	const n = rows * k * k * k * channels;
	dispatch('im2col3d', [x, out], [groups(n, 256)],
		pc('uuuuuuuuuuuuu', channels, grid[0], grid[1], grid[2], k, stride, pad, outGrid[0], outGrid[1], outGrid[2], first, rows, cMajor ? 1 : 0));
}
// out[r, k * C + c] = x[index[r * K + k], c] (zero for 0xFFFFFFFF).
export function gatherK(x, index, out, channels, k, rows) {
	dispatch('gather_k', [x, index, out], [groups(rows * k * channels, 256)], pc('uuu', channels, k, rows));
}
// [X, Y, Z, C * 8] to [2X, 2Y, 2Z, C], TRELLIS's pixel_shuffle_3d.
export function pixelShuffle3d(x, y, channels, X, Y, Z) {
	dispatch('pixel_shuffle3d', [x, y], [groups(8 * X * Y * Z * channels, 256)], pc('uuuu', channels, X, Y, Z));
}
// Block-diagonal attention over rows grouped by `order`/`span` (attention_window.shady).
export function attentionWindow(q, k, v, order, span, out, heads, hd, n, scale = 1 / Math.sqrt(hd)) {
	dispatch('attention_window', [q, k, v, order, span, out], [n, heads], pc('uuuf', heads, hd, n, scale));
}
// LATO.2's pair edge MLP over all i < j (pair_edges.shady).
export function pairEdges(a, b, w2, count, edges, n, hidden, b2, threshold, cap) {
	dispatch('pair_edges', [a, b, w2, count, edges], [groups(n, 16), groups(n, 16)], pc('uuffu', n, hidden, b2, threshold, cap));
}
// Attention of any head width up to 128 on the matrix cores, rows in and
// rows out: q [qLen, heads * hd] over k, v [kLen, heads * hd] (self-attention
// when they are the same rows), out [qLen, heads * hd]. Each is padded to
// width 128 in `pad` { q, k, v, o }, each at least heads * max(qLen, kLen) * 128.
export function attentionPadded(q, k, v, out, pad, heads, hd, qLen, kLen, scale = 1 / Math.sqrt(hd)) {
	padHeads(q, pad.q, qLen, heads, hd, 128);
	padHeads(k, pad.k, kLen, heads, hd, 128);
	padHeads(v, pad.v, kLen, heads, hd, 128);
	flashAttentionSplit(pad.q, null, null, pad.k, pad.v, pad.o, heads, qLen, 0, kLen, null, null, scale);
	copyRows(pad.o, out, qLen * heads, hd, hd, 0, 128);
}

// Pixal3D's projection conditioning (plugins/pixal3d).
// [h * w, C] rows average-pooled by f x f blocks (avg_pool_rows.shady).
export function avgPoolRows(x, y, channels, h, w, f) {
	dispatch('avg_pool_rows', [x, y], [groups((h / f) * (w / f) * channels, 256)], pc('uuuu', channels, h, w, f));
}
// Bilinear samples of a [h * w, C] rows map at float2 points (bilinear_rows.shady).
export function bilinearRows(x, points, y, channels, h, w, count, stride = channels, col = 0) {
	dispatch('bilinear_rows', [x, points, y], [groups(channels, 256), count], pc('uuuuuu', channels, h, w, count, stride, col));
}
// NAF's upsampled features at float2 points of the s x s map (naf_sample.shady).
export function nafSample(q, k, v, points, y, s, g, count, vd, stride = 4 * vd, col = 0, scale = 1 / 8) {
	dispatch('naf_sample', [q, k, v, points, y], [count], pc('uuuuuuf', s, g, count, stride, col, vd, scale));
}
// Sparse channel-to-spatial: child rows from their parents' channel chunks (c2s_gather.shady).
export function c2sGather(x, codes, y, rows, cols, inCols, chunk, rep = 1) {
	dispatch('c2s_gather', [codes, x, y], [groups(rows * cols, 256)], pc('uuuuu', rows, cols, inCols, chunk, rep));
}
// out [rows, C] = a 3^3 conv summed from its per-tap products z (tap_sum.shady).
export function tapSum(z, table, out, channels, rows) {
	dispatch('tap_sum', [z, table, out], [groups(rows * channels, 256)], pc('uu', channels, rows));
}
// GroupNorm's per-group mean and 1 / std over all rows into stats [2 * groups]
// (group_stats.shady), for gatherKGroupNorm.
export function groupStats(x, stats, channels, rows, numGroups, eps = 1e-5) {
	dispatch('group_stats', [x, stats], [numGroups], pc('uuuf', channels, rows, numGroups, eps));
}
// gatherK with GroupNorm (groupStats' stats, per-channel weight and bias) and
// SiLU applied to each gathered value; zero for 0xFFFFFFFF (gather_k_gn.shady).
export function gatherKGroupNorm(x, index, stats, weight, bias, out, channels, k, rows, numGroups) {
	dispatch('gather_k_gn', [x, index, stats, weight, bias, out], [groups(rows * k * channels, 256)], pc('uuuu', channels, k, rows, numGroups));
}
// Each parent row [parents, C] the mean of its children's; `kids` [parents, 8],
// 0xFFFFFFFF past the last; `extra` added to each count (child_mean.shady).
export function childMean(x, kids, y, channels, parents, extra = 0) {
	dispatch('child_mean', [x, kids, y], [groups(parents * channels, 256)], pc('uuu', channels, parents, extra));
}
// Children's neighbour table from their parents' (child_neighbours.shady).
export function childNeighbours(parentTable, kids, codes, table, children) {
	dispatch('child_neighbours', [parentTable, kids, codes, table], [groups(children * 27, 256)], pc('u', children));
}
// The outside of a voxel shell, flooded from the border of a g^3 grid packed
// 32 cells to a word along z (flood_*.shady); `words` = ceil(g / 32).
export function floodInit(outside, g, words) { dispatch('flood_init', [outside], [groups(g * g * words, 256)], pc('uu', g, words)); }
export function floodSweep(shell, outside, changed, g, words, axis, dir) {
	dispatch('flood_sweep', [shell, outside, changed], [groups(axis === 2 ? g * g : g * words, 64)], pc('uuuu', g, words, axis, dir));
}

// ---- MiniMax H3 / NVFP4 / ConvRot / Audio VAE ops

// Online regular Hadamard rotation (group_size = 256): y = x @ H_256.
// Safe in-place when y === x.
export function convrot256(x, y, totalGroups) {
	dispatch('convrot_256', [x, y], [totalGroups], pc('u', totalGroups));
}

// y[seq, out] = scale[rowOffset + n] * (x[seq, inDim] @ W_i8[rowOffset .., :]^T)
export function matmulInt8Rowwise(w, scale, x, y, out, inDim, seq, rowOffset = 0, independent = false, exact = false) {
	const push = pc('uuuu', out, inDim, seq, rowOffset);
	if (coopWave32 && !exact && seq >= 16 && inDim % 32 === 0) {
		dispatch('matmul_i8_rowwise_coop', [w, scale, x, y], [groups(seq, 128) * groups(out, 128)], push, independent);
	} else {
		dispatch('matmul_i8_rowwise', [w, scale, x, y], [groups(seq, 32) * groups(out, 32)], push, independent);
	}
}

// NVFP4 matmul with optional AWQ pre_quant_scale:
// y[seq, out] = scale2 * ((x * pqs) @ (fp4(w) * f8(ws))^T)
export function matmulNvfp4(w, ws, scale2, pqs, x, y, out, inDim, seq, rowOffset = 0, independent = false, exact = false) {
	const push = pc('uuuufu', out, inDim, seq, rowOffset, scale2, pqs ? 1 : 0);
	if (coopWave32 && !exact && seq >= 16 && inDim % 32 === 0) {
		dispatch('matmul_nvfp4_coop', [w, ws, pqs ?? x, x, y], [groups(seq, 128) * groups(out, 128)], push, independent);
	} else {
		dispatch('matmul_nvfp4', [w, ws, pqs ?? x, x, y], [groups(seq, 32) * groups(out, 32)], push, independent);
	}
}

// Partial split-half RoPE in place on [tokens, heads * headDim].
export function ropePartial(x, cos, sin, headDim, rotDim, heads, tokens, independent = false) {
	dispatch('rope_partial', [x, cos, sin], [groups(tokens * heads * (rotDim / 2), 128)],
		pc('uuuu', headDim, rotDim, heads, tokens), independent);
}

// Segment-aware AdaLN modulate: out[segStart .. +segLen] = src * (1 + mod[scaleOff]) + mod[shiftOff]
export function adalnSegModulate(src, mod, out, segStart, segLen, dim, shiftOff, scaleOff) {
	if (segLen <= 0) return;
	dispatch('adaln_seg', [src, mod, out], [groups(segLen * dim, 256)],
		pc('uuuuuu', segStart, segLen, dim, shiftOff, scaleOff, 0));
}

// Segment-aware gated residual: out[segStart .. +segLen] += src * mod[gateOff]
export function adalnSegGate(src, mod, out, segStart, segLen, dim, gateOff) {
	if (segLen <= 0) return;
	dispatch('adaln_seg', [src, mod, out], [groups(segLen * dim, 256)],
		pc('uuuuuu', segStart, segLen, dim, gateOff, 0, 1));
}

// General 1D convolution over [C, L]. `opts`: { stride, dilation, padLeft, padRight, padMode, groups }.
export function conv1d(conv, x, y, inL, opts = {}) {
	const stride = opts.stride ?? 1;
	const dilation = opts.dilation ?? 1;
	const padLeft = opts.padLeft ?? 0;
	const padRight = opts.padRight ?? padLeft;
	const padMode = opts.padMode === 'replicate' ? 1 : 0;
	const groups_ = opts.groups ?? 1;
	const outL = Math.floor((inL + padLeft + padRight - dilation * (conv.k - 1) - 1) / stride) + 1;
	const bias = conv.bias ?? conv.weight;
	dispatch('conv1d', [conv.weight, bias, x, y], [groups(outL, 256), conv.outC],
		pc('uuuuuuuuuuu', conv.inC, conv.outC, inL, outL, conv.k, stride, dilation, padLeft, padMode, groups_, conv.bias ? 1 : 0));
	return outL;
}

// General 1D transposed convolution over [C, L]. `opts`: { stride, pad, inPad, trimLeft, outL, groups, scale }.
export function convTranspose1d(conv, x, y, inL, opts = {}) {
	const stride = opts.stride ?? 1;
	const pad = opts.pad ?? 0;
	const inPad = opts.inPad ?? 0;
	const trimLeft = opts.trimLeft ?? 0;
	const groups_ = opts.groups ?? 1;
	const scale_ = opts.scale ?? 1.0;
	const fullL = (inL + 2 * inPad - 1) * stride - 2 * pad + conv.k;
	const outL = opts.outL ?? (fullL - trimLeft);
	const bias = conv.bias ?? conv.weight;
	dispatch('conv_transpose_1d', [conv.weight, bias, x, y], [groups(outL, 256), conv.outC],
		pc('uuuuuuuuuuuf', conv.inC, conv.outC, inL, outL, conv.k, stride, pad, inPad, trimLeft, groups_, conv.bias ? 1 : 0, scale_));
	return outL;
}

// Snake / SnakeBeta activation in place on [channels, length].
export function snakeBeta(x, alpha, beta, channels, length, isLog = true) {
	dispatch('snake_beta', [x, alpha, beta ?? alpha], [groups(channels * length, 256)],
		pc('uuu', channels, length, isLog ? 1 : 0));
}

// F16 matmul with optional rowOffset, scale, accumulate, and F32 bias.
// Uses wave32 cooperative matrix cores when available, exact 1D kernel otherwise.
export function matmulF16(w, x, y, out, inDim, seq, opts = {}) {
	const rowOffset = opts.rowOffset ?? 0;
	const scale_ = opts.scale ?? 1.0;
	const accumulate = opts.accumulate ? 1 : 0;
	const bias = opts.bias ?? null;
	const exact = !!opts.exact;
	const independent = !!opts.independent && !bias;
	if (coopWave32 && !exact && seq >= 16 && inDim % 32 === 0) {
		dispatch('matmul_f16_coop_w32', [w, x, y], [groups(seq, 128) * groups(out, 128)],
			pc('uuuufu', out, inDim, seq, rowOffset, scale_, accumulate), independent);
		if (bias) biasAdd(y, bias, seq * out, out);
	} else if (seq >= 16 && inDim >= 16 && inDim % 2 === 0) {
		dispatch('matmul_f16_tiled', [w, bias ?? y, x, y], [groups(seq, 64) * groups(out, 128)],
			pc('uuuufuu', out, inDim, seq, rowOffset, scale_, accumulate, bias ? 1 : 0), independent);
	} else {
		dispatch('matmul_f16_bias', [w, bias ?? y, x, y], [groups(seq * out, 256)],
			pc('uuuufuu', out, inDim, seq, rowOffset, scale_, accumulate, bias ? 1 : 0), independent);
	}
}

// 2D reflect padding on NCHW [c, h, w] -> [c, h + pt + pb, w + pl + pr].
export function padReflect2d(x, y, c, h, w, pt, pb, pl, pr) {
	const outH = h + pt + pb;
	const outW = w + pl + pr;
	dispatch('pad_reflect_2d', [x, y], [groups(c * outH * outW, 256)],
		pc('uuuuuuu', c, h, w, pt, pb, pl, pr));
}

// Deinterleave [seq, heads, 3, hd] into separate q, k, v [seq, heads, hd].
export function deinterleaveQkv(qkv, q, k, v, seq, heads, hd) {
	dispatch('deinterleave_qkv', [qkv, q, k, v], [groups(seq * heads * hd, 256)],
		pc('uuu', seq, heads, hd));
}

// Fused ViT3DDecoder unpatchify + overlap tail capture + spatial linear blending into canvas.
export function vitUnpatchBlend(patches, prevRow, prevLeft, nextRow, nextLeft, canvas, t, h, w, height, width, outY, outX, ovTop, ovBottom, ovLeft, ovRight, keepH, keepW) {
	const total = 3 * (t * 4) * (h * 16) * (w * 16);
	dispatch('vit_unpatch_blend', [patches, prevRow, prevLeft, nextRow, nextLeft, canvas], [groups(total, 256)],
		pc('uuuuuuuuuuuuu', t, h, w, height, width, outY, outX, ovTop, ovBottom, ovLeft, ovRight, keepH, keepW));
}

// Fused ViT3DDecoder temporal overlap blend + ImageNet denorm + clamp + uint8 RGB pack (+ optional floats).
export function vitFinalizeFrames(canvas, prevOverlap, rgbOut, floatsOut, height, width, clipT, fStart, copyFrames, writePos, totalFrames, hasOverlap, overlapFrames, writeFloats) {
	if (copyFrames <= 0) return;
	const total = copyFrames * height * width;
	dispatch('vit_finalize_frames', [canvas, prevOverlap, rgbOut, floatsOut], [groups(total, 256)],
		pc('uuuuuuuuuu', height, width, clipT, fStart, copyFrames, writePos, totalFrames, hasOverlap ? 1 : 0, overlapFrames, writeFloats ? 1 : 0));
}
