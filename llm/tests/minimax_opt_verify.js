// Verification & benchmark suite for MiniMax H3 / wave32 / 48 KB Vulkan optimizations.
// Unit checks run anywhere (wave32 coopmat checks are skipped on wave64 GPUs).
// Real-weight accuracy + perf benchmarks run automatically when Vast.ai model paths exist.
//
//   ./build/llm-runner llm/tests/minimax_opt_verify.js

import { llm, f32, GGML, Tensor } from '/core/llm.js';
import * as op from '/core/ops.js';
import { kernel, pc, groups, submit, flashDefines } from '/core/gpu.js';
import { encodeMiniMaxPrompt } from '/plugins/minimax/text.js';

const L = three.compute.limits;
const isWave32Coop = L.cooperativeMatrix && L.subgroupSize === 32;
const fails = [];

let seed = 1337;
function rand() {
	seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
	return seed / 4294967296;
}
function randn(n, scale = 1.0) {
	const a = new Float32Array(n);
	for (let i = 0; i < n; i++) a[i] = (rand() - 0.5) * 2.0 * scale;
	return a;
}
function uploadF32(arr) {
	const t = f32(arr.length);
	t.buffer.write(arr);
	return t;
}
function uploadU32(arr) {
	const b = new Tensor(three.compute.bytes(arr.byteLength), GGML.F32, [arr.length]);
	b.buffer.write(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength));
	return b;
}
function readF32(t) {
	const b = t.buffer.readBytes();
	return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
}
function stats(got, ref) {
	if (got.length !== ref.length) throw new Error(`length mismatch ${got.length} vs ${ref.length}`);
	let maxAbs = 0, maxRef = 0, sq = 0, nr = 0, ng = 0, dot = 0, nans = 0;
	for (let i = 0; i < got.length; i++) {
		const g = got[i], r = ref[i];
		if (!Number.isFinite(g) || !Number.isFinite(r)) { nans++; continue; }
		const d = Math.abs(g - r);
		if (d > maxAbs) maxAbs = d;
		const ar = Math.abs(r);
		if (ar > maxRef) maxRef = ar;
		sq += d * d; nr += r * r; ng += g * g; dot += g * r;
	}
	return {
		nans,
		maxAbs,
		maxRel: maxRef > 0 ? maxAbs / maxRef : maxAbs,
		relL2: Math.sqrt(sq / (nr + 1e-12)),
		cos: dot / (Math.sqrt(ng) * Math.sqrt(nr) + 1e-12),
	};
}
function check(label, ok, detail) {
	llm.print(`${ok ? 'ok  ' : 'FAIL'} ${label}: ${detail}`);
	if (!ok) fails.push(`${label}: ${detail}`);
}
function f32ToF16Bits(x) {
	const f = new Float32Array(1), u = new Uint32Array(f.buffer);
	f[0] = x;
	const bits = u[0];
	const sign = (bits >>> 16) & 0x8000;
	const e32 = (bits >>> 23) & 0xff;
	const mant = bits & 0x7fffff;
	if (e32 === 255) return sign | 0x7c00 | (mant ? 0x200 : 0);
	const e = e32 - 112;
	if (e >= 31) return sign | 0x7c00;
	if (e <= 0) {
		if (e < -10) return sign;
		const m = mant | 0x800000;
		const sh = 14 - e;
		let h = m >>> sh;
		const rem = m & ((1 << sh) - 1);
		const half = 1 << (sh - 1);
		if (rem > half || (rem === half && (h & 1))) h++;
		return sign | h;
	}
	let h = (e << 10) | (mant >>> 13);
	const rem = mant & 0x1fff;
	if (rem > 0x1000 || (rem === 0x1000 && (h & 1))) h++;
	return sign | h;
}
function packF16(arr) {
	const u16 = new Uint16Array(arr.length);
	for (let i = 0; i < arr.length; i++) u16[i] = f32ToF16Bits(arr[i]);
	return new Uint32Array(u16.buffer);
}

llm.print(`device: ${L.device} coop=${L.cooperativeMatrix} subgroup=${L.subgroupSize} maxShmem=${L.maxSharedMemory}`);

// 1. matmul_f16_tiled vs matmul_f16_bias (runs on both wave32 and wave64)
{
	const kTiled = kernel('matmul_f16_tiled');
	const kRef = kernel('matmul_f16_bias');
	const cases = [
		{ name: 'm193_k256_n128_off0_nobias', seq: 193, inDim: 256, outDim: 128, totalOut: 128, rowOff: 0, scale: 1.0, acc: 0, bias: 0 },
		{ name: 'm67_k144_n96_off32_bias_acc', seq: 67, inDim: 144, outDim: 96, totalOut: 144, rowOff: 32, scale: 0.5, acc: 1, bias: 1 },
	];
	for (const c of cases) {
		const wArr = randn(c.totalOut * c.inDim, 0.5);
		const xArr = randn(c.seq * c.inDim, 100.0); // includes values outside safe f16 product range
		const bArr = randn(c.totalOut, 0.3);
		const yInit = randn(c.seq * c.outDim, 2.0);
		const w = uploadU32(packF16(wArr));
		const b = uploadF32(bArr);
		const x = uploadF32(xArr);
		const y1 = uploadF32(yInit);
		const y2 = uploadF32(yInit);
		const push = pc('uuuufuu', c.outDim, c.inDim, c.seq, c.rowOff, c.scale, c.acc, c.bias);
		kTiled.dispatch([w, b, x, y1], { workgroups: [groups(c.seq, 64) * groups(c.outDim, 128), 1, 1], push });
		kRef.dispatch([w, b, x, y2], { workgroups: [groups(c.seq * c.outDim, 256), 1, 1], push });
		submit();
		const st = stats(readF32(y1), readF32(y2));
		check(`matmul_f16_tiled/${c.name}`, st.nans === 0 && st.maxRel < 1e-5,
			`maxRel=${st.maxRel.toExponential(2)} relL2=${st.relL2.toExponential(2)} nans=${st.nans}`);
		for (const t of [w, b, x, y1, y2]) t.dispose();
	}
}

// 2. vit_unpatch_blend + vit_finalize_frames vs JS reference (runs on both GPUs)
{
	const IMAGENET_MEAN = [0.485, 0.456, 0.406];
	const IMAGENET_STD = [0.229, 0.224, 0.225];
	const tileH = 256, tileW = 256;
	const height = 512, width = 768;
	const ys = { idx: [0, 256], len: [256, 256], overlaps: [64] }; // wait: let's test overlap > 0 explicitly
	const ysOv = { idx: [0, 192, 256], len: [256, 256, 256], overlaps: [64, 192] }; // 3 rows -> 512
	const xsOv = { idx: [0, 192, 384, 512], len: [256, 256, 256, 256], overlaps: [64, 64, 128] }; // 4 cols -> 768
	const t = 7, clipT = t * 4;
	const totalFrames = 43; // 2 chunks: first 20 + 5 overlap? 17+17+5? Simulate exact j=0/j=1 pattern
	const hw = height * width;

	const chunkData = [0, 1].map(() => {
		const tiles = [];
		for (let i = 0; i < ysOv.idx.length; i++) {
			const row = [];
			for (let j = 0; j < xsOv.idx.length; j++) {
				row.push(randn(t * 16 * 16 * 3072, 2.5));
			}
			tiles.push(row);
		}
		return tiles;
	});

	// JS reference
	function unpatchJs(pF32, t, h, w) {
		const oT = t * 4, oH = h * 16, oW = w * 16;
		const out = new Float32Array(3 * oT * oH * oW);
		let row = 0;
		for (let lt = 0; lt < t; lt++) for (let lh = 0; lh < h; lh++) for (let lw = 0; lw < w; lw++, row++) {
			const rOff = row * 3072;
			for (let c = 0; c < 3; c++) for (let pt = 0; pt < 4; pt++) for (let py = 0; py < 16; py++) {
				const dst = ((c * oT + lt * 4 + pt) * oH + lh * 16 + py) * oW + lw * 16;
				const src = rOff + c * 1024 + pt * 256 + py * 16;
				out.set(pF32.subarray(src, src + 16), dst);
			}
		}
		return out;
	}
	function slice4dJs(src, sT, sH, sW, t0, t1, h0, h1, w0, w1) {
		const dT = t1 - t0, dH = h1 - h0, dW = w1 - w0;
		const out = new Float32Array(3 * dT * dH * dW);
		for (let c = 0; c < 3; c++) for (let f = 0; f < dT; f++) for (let y = 0; y < dH; y++) {
			const sOff = ((c * sT + t0 + f) * sH + h0 + y) * sW + w0;
			out.set(src.subarray(sOff, sOff + dW), ((c * dT + f) * dH + y) * dW);
		}
		return out;
	}
	function blendJs(a, aT, aH, aW, b, bT, bH, bW, ov, axis) {
		const oT = axis === 0 ? bT : aT, oH = axis === 1 ? bH : aH, oW = axis === 2 ? bW : aW;
		const out = new Float32Array(3 * oT * oH * oW);
		for (let c = 0; c < 3; c++) for (let f = 0; f < oT; f++) for (let y = 0; y < oH; y++) for (let x = 0; x < oW; x++) {
			const coord = axis === 0 ? f : (axis === 1 ? y : x);
			let v = b[((c * bT + f) * bH + y) * bW + x];
			if (coord < ov) {
				const wb = coord / ov, wa = 1 - wb;
				const af = axis === 0 ? aT - ov + f : f;
				const ay = axis === 1 ? aH - ov + y : y;
				const ax = axis === 2 ? aW - ov + x : x;
				v = a[((c * aT + af) * aH + ay) * aW + ax] * wa + v * wb;
			}
			out[((c * oT + f) * oH + y) * oW + x] = v;
		}
		return out;
	}

	const refRgb = new Uint8Array(totalFrames * hw * 3);
	const refFloats = new Float32Array(3 * totalFrames * hw);
	let decOv = null, wp = 0;
	for (let ci = 0; ci < 2; ci++) {
		const canvasJs = new Float32Array(3 * clipT * hw);
		let rowTails = [], outY = 0;
		for (let i = 0; i < ysOv.idx.length; i++) {
			const newTails = [];
			let leftTail = null, outX = 0, placedH = 0;
			for (let j = 0; j < xsOv.idx.length; j++) {
				let tile = unpatchJs(chunkData[ci][i][j], t, 16, 16);
				const ovB = i < ysOv.idx.length - 1 ? ysOv.overlaps[i] : 0;
				const ovR = j < xsOv.idx.length - 1 ? xsOv.overlaps[j] : 0;
				if (ovB > 0) newTails.push(slice4dJs(tile, clipT, tileH, tileW, 0, clipT, tileH - ovB, tileH, 0, tileW));
				const nextLeft = ovR > 0 ? slice4dJs(tile, clipT, tileH, tileW, 0, clipT, 0, tileH, tileW - ovR, tileW) : null;
				if (i > 0) tile = blendJs(rowTails[j], clipT, ysOv.overlaps[i - 1], tileW, tile, clipT, tileH, tileW, ysOv.overlaps[i - 1], 1);
				if (j > 0) tile = blendJs(leftTail, clipT, tileH, xsOv.overlaps[j - 1], tile, clipT, tileH, tileW, xsOv.overlaps[j - 1], 2);
				leftTail = nextLeft;
				const keepH = tileH - ovB, keepW = tileW - ovR;
				for (let c = 0; c < 3; c++) for (let f = 0; f < clipT; f++) for (let y = 0; y < keepH; y++) {
					const sOff = ((c * clipT + f) * tileH + y) * tileW;
					canvasJs.set(tile.subarray(sOff, sOff + keepW), ((c * clipT + f) * height + outY + y) * width + outX);
				}
				placedH = keepH; outX += keepW;
			}
			rowTails = newTails; outY += placedH;
		}
		let part0 = slice4dJs(canvasJs, clipT, height, width, 3, 20, 0, height, 0, width);
		if (decOv) {
			part0 = blendJs(decOv, 5, height, width, part0, 17, height, width, 5, 0);
			decOv = null;
		}
		for (let f = 0; f < 17; f++) {
			const df = wp + f;
			for (let p = 0; p < hw; p++) {
				for (let c = 0; c < 3; c++) {
					const r = Math.min(1, Math.max(0, part0[(c * 17 + f) * hw + p] * IMAGENET_STD[c] + IMAGENET_MEAN[c]));
					refRgb[(df * hw + p) * 3 + c] = Math.round(r * 255);
					refFloats[(c * totalFrames + df) * hw + p] = r;
				}
			}
		}
		wp += 17;
		decOv = slice4dJs(canvasJs, clipT, height, width, 23, 28, 0, height, 0, width);
	}
	for (let f = 0; f < 5; f++) {
		const df = wp + f;
		for (let p = 0; p < hw; p++) {
			for (let c = 0; c < 3; c++) {
				const r = Math.min(1, Math.max(0, decOv[(c * 5 + f) * hw + p] * IMAGENET_STD[c] + IMAGENET_MEAN[c]));
				refRgb[(df * hw + p) * 3 + c] = Math.round(r * 255);
				refFloats[(c * totalFrames + df) * hw + p] = r;
			}
		}
	}

	// GPU path
	const canvasGpu = f32(3 * clipT * hw);
	const prevOv = f32(3 * 5 * hw);
	const dummyOv = f32(1);
	const patchesGpu = f32(t * 16 * 16 * 3072);
	const rgbGpu = new Tensor(three.compute.bytes(totalFrames * hw * 3), GGML.U8, [totalFrames * hw * 3]);
	const floatsGpu = f32(3 * totalFrames * hw);
	const rowA = xsOv.idx.map(() => f32(3 * clipT * 192 * tileW));
	const rowB = xsOv.idx.map(() => f32(3 * clipT * 192 * tileW));
	const leftA = f32(3 * clipT * tileH * 128);
	const leftB = f32(3 * clipT * tileH * 128);
	const dPR = f32(1), dPL = f32(1), dNR = f32(1), dNL = f32(1);
	let hasOv = false, wpGpu = 0;
	for (let ci = 0; ci < 2; ci++) {
		let pRows = rowA, nRows = rowB, outY = 0;
		for (let i = 0; i < ysOv.idx.length; i++) {
			const ovT = i > 0 ? ysOv.overlaps[i - 1] : 0;
			const ovB = i < ysOv.idx.length - 1 ? ysOv.overlaps[i] : 0;
			const keepH = tileH - ovB;
			let pL = leftA, nL = leftB, outX = 0;
			for (let j = 0; j < xsOv.idx.length; j++) {
				const ovLf = j > 0 ? xsOv.overlaps[j - 1] : 0;
				const ovR = j < xsOv.idx.length - 1 ? xsOv.overlaps[j] : 0;
				const keepW = tileW - ovR;
				patchesGpu.buffer.write(chunkData[ci][i][j]);
				op.vitUnpatchBlend(patchesGpu,
					ovT > 0 ? pRows[j] : dPR,
					ovLf > 0 ? pL : dPL,
					ovB > 0 ? nRows[j] : dNR,
					ovR > 0 ? nL : dNL,
					canvasGpu, t, 16, 16, height, width, outY, outX,
					ovT, ovB, ovLf, ovR, keepH, keepW);
				submit();
				const tmp = pL; pL = nL; nL = tmp;
				outX += keepW;
			}
			const tmp = pRows; pRows = nRows; nRows = tmp;
			outY += keepH;
		}
		op.vitFinalizeFrames(canvasGpu, prevOv, rgbGpu, floatsGpu, height, width, clipT, 3, 17, wpGpu, totalFrames, hasOv, 5, true);
		wpGpu += 17;
		for (let c = 0; c < 3; c++) {
			three.compute.copy(canvasGpu.buffer, prevOv.buffer, { srcOffset: (c * clipT + 23) * hw * 4, dstOffset: c * 5 * hw * 4, size: 5 * hw * 4 });
		}
		hasOv = true;
	}
	op.vitFinalizeFrames(prevOv, dummyOv, rgbGpu, floatsGpu, height, width, 5, 0, 5, wpGpu, totalFrames, false, 0, true);
	submit();

	const fSt = stats(readF32(floatsGpu), refFloats);
	const gotRgb = new Uint8Array(rgbGpu.buffer.readBytes());
	let maxRgbDiff = 0;
	for (let i = 0; i < gotRgb.length; i++) {
		const d = Math.abs(gotRgb[i] - refRgb[i]);
		if (d > maxRgbDiff) maxRgbDiff = d;
	}
	check('vit_unpatch_blend+finalize (floats)', fSt.nans === 0 && fSt.maxAbs < 1e-5, `maxAbs=${fSt.maxAbs.toExponential(2)} nans=${fSt.nans}`);
	check('vit_unpatch_blend+finalize (rgb)', maxRgbDiff <= 1, `maxDiff=${maxRgbDiff}`);
	for (const x of [canvasGpu, prevOv, dummyOv, patchesGpu, rgbGpu, floatsGpu, leftA, leftB, dPR, dPL, dNR, dNL, ...rowA, ...rowB]) x.dispose();
	void ys;
}

// 3. Wave32 cooperative matrix kernel unit checks (Blackwell / NVIDIA)
if (isWave32Coop) {
	// 3a. flash_attention_split_48k vs flash_attention
	{
		const k48 = kernel('flash_attention_split_48k');
		const kScalar = kernel('flash_attention', flashDefines(128));
		for (const [heads, seq] of [[4, 77], [8, 300]]) {
			const n = heads * seq * 128;
			const q = uploadF32(randn(n, 1.5)), k = uploadF32(randn(n, 1.5)), v = uploadF32(randn(n, 1.5));
			const o1 = f32(n), o2 = f32(n);
			const sc = 1 / Math.sqrt(128);
			k48.dispatch([q, k, v, k, v, q, o1], { workgroups: [groups(seq, 64), heads, 1], push: pc('uuuufuuuu', heads, seq, 0, seq, sc, 0, 0, 0, 0) });
			kScalar.dispatch([q, k, v, o2], { workgroups: [groups(seq, 16), heads, 1], push: pc('uuuf', 128, heads, seq, sc) });
			submit();
			const st = stats(readF32(o1), readF32(o2));
			check(`flash_attention_split_48k/${heads}x${seq}x128`, st.nans === 0 && st.maxRel < 5e-3,
				`maxRel=${st.maxRel.toExponential(2)} relL2=${st.relL2.toExponential(2)} nans=${st.nans}`);
			for (const t of [q, k, v, o1, o2]) t.dispose();
		}
		// Split prefix with limits and skipLen > 0
		{
			const heads = 4, qLen = 90, l1 = 50, l2 = 40, skipAt = 20, skipLen = 15, stride1 = l1 + skipLen;
			const total = l1 + l2;
			const qArr = randn(heads * qLen * 128, 1.2);
			const k1Arr = randn(heads * stride1 * 128, 1.2);
			const v1Arr = randn(heads * stride1 * 128, 1.2);
			const k2Arr = randn(heads * l2 * 128, 1.2);
			const v2Arr = randn(heads * l2 * 128, 1.2);
			const limArr = new Uint32Array(qLen);
			for (let i = 0; i < qLen; i++) limArr[i] = Math.min(total, 15 + i);
			const q = uploadF32(qArr), k1 = uploadF32(k1Arr), v1 = uploadF32(v1Arr), k2 = uploadF32(k2Arr), v2 = uploadF32(v2Arr);
			const lim = uploadU32(limArr);
			const o = f32(heads * qLen * 128);
			const sc = 1 / Math.sqrt(128);
			k48.dispatch([q, k1, v1, k2, v2, lim, o], {
				workgroups: [groups(qLen, 64), heads, 1],
				push: pc('uuuufuuuu', heads, qLen, l1, l2, sc, 1, stride1, skipAt, skipLen),
			});
			submit();
			const got = readF32(o);
			const ref = new Float32Array(heads * qLen * 128);
			for (let h = 0; h < heads; h++) {
				for (let i = 0; i < qLen; i++) {
					const limI = limArr[i];
					const scores = new Float32Array(limI);
					let mx = -1e30;
					for (let j = 0; j < limI; j++) {
						let dot = 0;
						for (let d = 0; d < 128; d++) {
							const qv = qArr[(h * qLen + i) * 128 + d];
							const kv = j < l1
								? k1Arr[(h * stride1 + (j < skipAt ? j : j + skipLen)) * 128 + d]
								: k2Arr[(h * l2 + (j - l1)) * 128 + d];
							dot += qv * kv;
						}
						scores[j] = dot * sc;
						if (scores[j] > mx) mx = scores[j];
					}
					let sum = 0;
					for (let j = 0; j < limI; j++) { scores[j] = Math.exp(scores[j] - mx); sum += scores[j]; }
					for (let d = 0; d < 128; d++) {
						let acc = 0;
						for (let j = 0; j < limI; j++) {
							const vv = j < l1
								? v1Arr[(h * stride1 + (j < skipAt ? j : j + skipLen)) * 128 + d]
								: v2Arr[(h * l2 + (j - l1)) * 128 + d];
							acc += scores[j] * vv;
						}
						ref[(i * heads + h) * 128 + d] = acc / sum;
					}
				}
			}
			const st = stats(got, ref);
			check('flash_attention_split_48k/prefix_skip_limit', st.nans === 0 && st.maxRel < 5e-3,
				`maxRel=${st.maxRel.toExponential(2)} relL2=${st.relL2.toExponential(2)} nans=${st.nans}`);
			for (const t of [q, k1, v1, k2, v2, lim, o]) t.dispose();
		}
		// attention64Padded vs flashAttention (hd=64)
		{
			const heads = 8, seq = 300, hd = 64, n = seq * heads * hd;
			const q = uploadF32(randn(n, 1.2)), k = uploadF32(randn(n, 1.2)), v = uploadF32(randn(n, 1.2));
			const o1 = f32(n), o2 = f32(n);
			const qt = f32(heads * seq * hd), kt = f32(heads * seq * hd), vt = f32(heads * seq * hd);
			const pad = { q: f32(heads * seq * 128), k: f32(heads * seq * 128), v: f32(heads * seq * 128), o: f32(seq * heads * 128) };
			op.attention64Padded(q, k, v, o1, pad, heads, seq);
			op.transposeHeads(q, qt, seq, heads, hd, 0, true);
			op.transposeHeads(k, kt, seq, heads, hd, 0, true);
			op.transposeHeads(v, vt, seq, heads, hd, 0);
			op.flashAttention(qt, kt, vt, o2, heads, seq, hd);
			submit();
			const st = stats(readF32(o1), readF32(o2));
			check(`attention64Padded/${heads}x${seq}x${hd}`, st.nans === 0 && st.maxRel < 5e-3,
				`maxRel=${st.maxRel.toExponential(2)} relL2=${st.relL2.toExponential(2)} nans=${st.nans}`);
			for (const t of [q, k, v, o1, o2, qt, kt, vt, pad.q, pad.k, pad.v, pad.o]) t.dispose();
		}
	}

	// 3b. matmul_nvfp4_coop vs matmul_nvfp4
	{
		const kCoop = kernel('matmul_nvfp4_coop');
		const kRef = kernel('matmul_nvfp4');
		const seq = 137, inDim = 256, outDim = 192;
		const wWords = new Uint32Array(outDim * (inDim / 8));
		for (let i = 0; i < wWords.length; i++) wWords[i] = (rand() * 0xffffffff) >>> 0;
		const wsBytes = new Uint8Array(outDim * (inDim / 16));
		for (let i = 0; i < wsBytes.length; i++) {
			// Safe normal E4M3 scale bytes (exp 3..10, mant 0..7)
			const exp = 3 + Math.floor(rand() * 8);
			const mant = Math.floor(rand() * 8);
			wsBytes[i] = (exp << 3) | mant;
		}
		const wsWords = new Uint32Array(wsBytes.buffer);
		const w = uploadU32(wWords), ws = uploadU32(wsWords);
		const pqs = uploadF32(randn(inDim, 1.5));
		const x = uploadF32(randn(seq * inDim, 1.0));
		for (const hasPqs of [0, 1]) {
			const y1 = f32(seq * outDim), y2 = f32(seq * outDim);
			const push = pc('uuuufu', outDim, inDim, seq, 0, 0.025, hasPqs);
			kCoop.dispatch([w, ws, hasPqs ? pqs : x, x, y1], { workgroups: [groups(seq, 128) * groups(outDim, 128), 1, 1], push });
			kRef.dispatch([w, ws, hasPqs ? pqs : x, x, y2], { workgroups: [groups(seq, 32) * groups(outDim, 32), 1, 1], push });
			submit();
			const st = stats(readF32(y1), readF32(y2));
			check(`matmul_nvfp4_coop/pqs=${hasPqs}`, st.nans === 0 && st.maxRel < 5e-3,
				`maxRel=${st.maxRel.toExponential(2)} relL2=${st.relL2.toExponential(2)} nans=${st.nans}`);
			y1.dispose(); y2.dispose();
		}
		for (const t of [w, ws, pqs, x]) t.dispose();
	}

	// 3c. conv2d_coop_w32 vs conv2d_3x3 (reflect=false and reflect=true)
	{
		const kCoop = kernel('conv2d_coop_w32');
		const kRef = kernel('conv2d_3x3');
		const inC = 128, outC = 256, H = 32, W = 32;
		const wt = uploadF32(randn(9 * inC * outC, 0.1));
		const bi = uploadF32(randn(outC, 0.2));
		const x = uploadF32(randn(inC * H * W, 1.0));
		for (const reflect of [false, true]) {
			const y1 = f32(outC * H * W), y2 = f32(outC * H * W);
			const pad = 1 + (reflect ? 65536 : 0);
			const push = pc('uuuuuuuuuuuu', inC, outC, H, W, 3, 3, 1, pad, 1, H, W, 1);
			kCoop.dispatch([wt, bi, x, y1], { workgroups: [groups(H * W, 128) * groups(outC, 128), 1, 1], push });
			kRef.dispatch([wt, bi, x, y2], { workgroups: [groups(W, 16), groups(H, 16), groups(outC, 4)], push });
			submit();
			const st = stats(readF32(y1), readF32(y2));
			check(`conv2d_coop_w32/reflect=${reflect}`, st.nans === 0 && st.maxRel < 5e-3,
				`maxRel=${st.maxRel.toExponential(2)} relL2=${st.relL2.toExponential(2)} nans=${st.nans}`);
			y1.dispose(); y2.dispose();
		}
		for (const t of [wt, bi, x]) t.dispose();
	}
} else {
	llm.print('skip wave32 coopmat unit checks (not wave32 cooperative matrix device)');
}

// 4. Real-weight accuracy + perf benchmarks on Vast.ai
const TE = '/workspace/ComfyUI/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors';
const TOK_DIR = '/workspace/ComfyUI/comfy/text_encoders/qwen25_tokenizer';
if (isWave32Coop && llm.exists(TE)) {
	llm.print('\n=== Blackwell Benchmarks & Real-Weight Checks ===');

	// Attention: [56, 4096, 128] scalar vs 48k, plus 48k at full Ref2V [56, 9490, 128]
	{
		const k48 = kernel('flash_attention_split_48k');
		const kScalar = kernel('flash_attention', flashDefines(128));
		for (const seq of [4096, 9490]) {
			const heads = 56, n = heads * seq * 128;
			const q = f32(n), k = f32(n), v = f32(n), o = f32(n);
			const sc = 1 / Math.sqrt(128);
			// Warmup k48 so steady-state runtime (not shader compilation) is measured.
			k48.dispatch([q, k, v, k, v, q, o], { workgroups: [groups(seq, 64), heads, 1], push: pc('uuuufuuuu', heads, seq, 0, seq, sc, 0, 0, 0, 0) });
			submit();
			const t0 = llm.now();
			k48.dispatch([q, k, v, k, v, q, o], { workgroups: [groups(seq, 64), heads, 1], push: pc('uuuufuuuu', heads, seq, 0, seq, sc, 0, 0, 0, 0) });
			submit();
			const t48 = llm.now() - t0;
			const flops = 4 * seq * seq * 128 * heads;
			if (seq === 4096) {
				kScalar.dispatch([q, k, v, o], { workgroups: [groups(seq, 16), heads, 1], push: pc('uuuf', 128, heads, seq, sc) });
				submit();
				const t1 = llm.now();
				kScalar.dispatch([q, k, v, o], { workgroups: [groups(seq, 16), heads, 1], push: pc('uuuf', 128, heads, seq, sc) });
				submit();
				const ts = llm.now() - t1;
				llm.print(`bench attn 56x${seq}x128: scalar ${ts.toFixed(1)}ms (${(flops / ts / 1e9).toFixed(1)} TFLOPS) | 48k ${t48.toFixed(1)}ms (${(flops / t48 / 1e9).toFixed(1)} TFLOPS) | ${(ts / t48).toFixed(2)}x`);
			} else {
				llm.print(`bench attn 56x${seq}x128: 48k ${t48.toFixed(1)}ms (${(flops / t48 / 1e9).toFixed(1)} TFLOPS)`);
			}
			for (const t of [q, k, v, o]) t.dispose();
		}
	}

	// fc2.lora_A: [9490, 14336] -> 128
	{
		const seq = 9490, inDim = 14336, outDim = 128;
		const w = new Tensor(three.compute.bytes(outDim * inDim * 2), GGML.F16, [inDim, outDim]);
		const x = f32(seq * inDim), y = f32(seq * outDim);
		const kTiled = kernel('matmul_f16_tiled'), kOld = kernel('matmul_f16_bias');
		const push = pc('uuuufuu', outDim, inDim, seq, 0, 1.0, 0, 0);
		kTiled.dispatch([w, y, x, y], { workgroups: [groups(seq, 64) * groups(outDim, 128), 1, 1], push });
		submit();
		const t0 = llm.now();
		for (let i = 0; i < 3; i++) kTiled.dispatch([w, y, x, y], { workgroups: [groups(seq, 64) * groups(outDim, 128), 1, 1], push });
		submit();
		const tT = (llm.now() - t0) / 3;
		const t1 = llm.now();
		kOld.dispatch([w, y, x, y], { workgroups: [groups(seq * outDim, 256), 1, 1], push });
		submit();
		const tO = llm.now() - t1;
		llm.print(`bench fc2.lora_A [${seq}x${inDim}]->${outDim}: old ${tO.toFixed(2)}ms | tiled ${tT.toFixed(2)}ms | ${(tO / tT).toFixed(2)}x`);
		for (const t of [w, x, y]) t.dispose();
	}

	// ViT3DDecoder attention: attention64Padded vs flash_attention_64 at [32, 1797, 64]
	{
		const heads = 32, seq = 1797, hd = 64;
		const q = f32(seq * heads * hd), k = f32(seq * heads * hd), v = f32(seq * heads * hd), o = f32(seq * heads * hd);
		const qt = f32(heads * seq * hd), kt = f32(heads * seq * hd), vt = f32(heads * seq * hd);
		const pad = { q: f32(heads * seq * 128), k: f32(heads * seq * 128), v: f32(heads * seq * 128), o: f32(seq * heads * 128) };
		op.attention64Padded(q, k, v, o, pad, heads, seq);
		submit();
		const t0 = llm.now();
		for (let i = 0; i < 10; i++) op.attention64Padded(q, k, v, o, pad, heads, seq);
		submit();
		const tPad = (llm.now() - t0) / 10;
		op.transposeHeads(q, qt, seq, heads, hd, 0, true);
		op.transposeHeads(k, kt, seq, heads, hd, 0, true);
		op.transposeHeads(v, vt, seq, heads, hd, 0);
		op.flashAttention(qt, kt, vt, o, heads, seq, hd);
		submit();
		const t1 = llm.now();
		for (let i = 0; i < 10; i++) {
			op.transposeHeads(q, qt, seq, heads, hd, 0, true);
			op.transposeHeads(k, kt, seq, heads, hd, 0, true);
			op.transposeHeads(v, vt, seq, heads, hd, 0);
			op.flashAttention(qt, kt, vt, o, heads, seq, hd);
		}
		submit();
		const t64 = (llm.now() - t1) / 10;
		llm.print(`bench vit_attn 32x1797x64: flash_64 ${t64.toFixed(2)}ms | padded_48k ${tPad.toFixed(2)}ms | ${(t64 / tPad).toFixed(2)}x`);
		for (const t of [q, k, v, o, qt, kt, vt, pad.q, pad.k, pad.v, pad.o]) t.dispose();
	}

	// Video VAE encoder conv2d: 512x128x128->512 and 1024x32x32->1024
	for (const [inC, outC, H, W] of [[512, 512, 128, 128], [1024, 1024, 32, 32]]) {
		const wt = f32(9 * inC * outC), bi = f32(outC), x = f32(inC * H * W), y = f32(outC * H * W);
		const push = pc('uuuuuuuuuuuu', inC, outC, H, W, 3, 3, 1, 1 + 65536, 1, H, W, 1);
		const kCoop = kernel('conv2d_coop_w32'), k3x3 = kernel('conv2d_3x3');
		kCoop.dispatch([wt, bi, x, y], { workgroups: [groups(H * W, 128) * groups(outC, 128), 1, 1], push });
		submit();
		const t0 = llm.now();
		kCoop.dispatch([wt, bi, x, y], { workgroups: [groups(H * W, 128) * groups(outC, 128), 1, 1], push });
		submit();
		const tC = llm.now() - t0;
		const t1 = llm.now();
		k3x3.dispatch([wt, bi, x, y], { workgroups: [groups(W, 16), groups(H, 16), groups(outC, 4)], push });
		submit();
		const t3 = llm.now() - t1;
		llm.print(`bench conv2d ${inC}x${H}x${W}->${outC}: 3x3 ${t3.toFixed(2)}ms | coop_w32 ${tC.toFixed(2)}ms | ${(t3 / tC).toFixed(2)}x`);
		for (const t of [wt, bi, x, y]) t.dispose();
	}

	// Real Qwen3-VL-32B NVFP4 single-layer bench & accuracy
	{
		const m = llm.open(TE);
		for (const cfg of [
			{ key: 'model.layers.0.self_attn.q_proj', pqs: false },
			{ key: 'model.layers.0.mlp.down_proj', pqs: true },
		]) {
			const w = m.upload(`${cfg.key}.weight`, 'raw');
			const ws = m.upload(`${cfg.key}.weight_scale`, 'nvfp4_scale');
			const s2 = m.floats(`${cfg.key}.weight_scale_2`)[0];
			const pqs = cfg.pqs ? m.upload(`${cfg.key}.pre_quant_scale`, 'f32') : null;
			const [halfIn, outDim] = m.shape(`${cfg.key}.weight`);
			const inDim = halfIn * 2, seq = 407;
			const x = uploadF32(randn(seq * inDim, 0.5));
			const y1 = f32(seq * outDim), y2 = f32(seq * outDim);
			op.matmulNvfp4(w, ws, s2, pqs, x, y1, outDim, inDim, seq, 0, false, false);
			op.matmulNvfp4(w, ws, s2, pqs, x, y2, outDim, inDim, seq, 0, false, true);
			submit();
			const st = stats(readF32(y1), readF32(y2));
			check(`nvfp4_real/${cfg.key}`, st.nans === 0 && st.cos > 0.9999 && st.maxRel < 5e-3,
				`cos=${st.cos.toFixed(6)} maxRel=${st.maxRel.toExponential(2)} nans=${st.nans}`);
			const t0 = llm.now();
			for (let i = 0; i < 10; i++) op.matmulNvfp4(w, ws, s2, pqs, x, y1, outDim, inDim, seq, 0, false, false);
			submit();
			const tC = (llm.now() - t0) / 10;
			const t1 = llm.now();
			for (let i = 0; i < 5; i++) op.matmulNvfp4(w, ws, s2, pqs, x, y2, outDim, inDim, seq, 0, false, true);
			submit();
			const tS = (llm.now() - t1) / 5;
			llm.print(`bench nvfp4 ${cfg.key} [${seq}x${inDim}]->${outDim}: scalar ${tS.toFixed(2)}ms | coop ${tC.toFixed(2)}ms | ${(tS / tC).toFixed(2)}x`);
			for (const t of [w, ws, pqs, x, y1, y2]) if (t) t.dispose();
		}
		m.close();
	}

	// Real 50-layer Qwen3-VL-32B text encoder: coop vs exact scalar
	{
		const prompt = 'The woman in the image is dancing gracefully in a sunlit studio with warm ambient music.';
		op.useMatrixCores(false);
		const t0 = llm.now();
		const refOut = await encodeMiniMaxPrompt(TE, prompt, { tokenizerDir: TOK_DIR });
		const tRef = llm.now() - t0;
		const refArr = new Float32Array(readF32(refOut.tensor));
		refOut.dispose();

		op.useMatrixCores(true);
		const t1 = llm.now();
		const coopOut = await encodeMiniMaxPrompt(TE, prompt, { tokenizerDir: TOK_DIR });
		const tCoop = llm.now() - t1;
		const coopArr = new Float32Array(readF32(coopOut.tensor));
		coopOut.dispose();

		const st = stats(coopArr, refArr);
		check('qwen3vl_50L_coop_vs_scalar', st.nans === 0 && st.cos > 0.999,
			`cos=${st.cos.toFixed(6)} relL2=${st.relL2.toExponential(2)} maxRel=${st.maxRel.toExponential(2)} nans=${st.nans} | scalar ${(tRef / 1000).toFixed(2)}s vs coop ${(tCoop / 1000).toFixed(2)}s (${(tRef / tCoop).toFixed(2)}x)`);
	}
}

if (fails.length) throw new Error(`minimax_opt_verify FAILED (${fails.length}): ${fails.join('; ')}`);
llm.print('=== minimax_opt_verify: all ok ===');
