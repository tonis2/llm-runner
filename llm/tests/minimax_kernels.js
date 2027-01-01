// Golden verification of MiniMax H3 host extensions & Shady kernels against
// PyTorch / comfy_kitchen outputs generated in /tmp/minimax_golden.
//
// Run on Vast.ai after generating /tmp/minimax_golden:
//   ./build/llm-runner llm/tests/minimax_kernels.js

import { llm, f32, video } from '/core/llm.js';
import * as op from '/core/ops.js';
import { submit } from '/core/gpu.js';

const DIR = '/tmp/minimax_golden';
const DIT = '/workspace/ComfyUI/models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors';
const TE = '/workspace/ComfyUI/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors';
const TOK_DIR = '/workspace/ComfyUI/comfy/text_encoders/qwen25_tokenizer';
const MINIMAX_EXTRA = {
	'<d>': 151669, '</d>': 151670, '<|cutoff|>': 151671,
	'<|lyrics_start|>': 151672, '<|lyrics_end|>': 151673,
	'<|caption_start|>': 151674, '<|caption_end|>': 151675,
};

function readF32(name) {
	const bytes = llm.readBytes(`${DIR}/${name}`);
	return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
}

function uploadF32(arr) {
	const t = f32(arr.length);
	t.buffer.write(arr);
	return t;
}

function stats(got, ref) {
	if (got.length !== ref.length) throw new Error(`length mismatch ${got.length} vs ${ref.length}`);
	let maxAbs = 0, maxRef = 0, sumSq = 0;
	for (let i = 0; i < got.length; i++) {
		const d = Math.abs(got[i] - ref[i]);
		if (d > maxAbs) maxAbs = d;
		const r = Math.abs(ref[i]);
		if (r > maxRef) maxRef = r;
		sumSq += d * d;
	}
	return { maxAbs, maxRel: maxRef > 0 ? maxAbs / maxRef : maxAbs, rmse: Math.sqrt(sumSq / got.length) };
}

function readGpuF32(t) {
	const b = t.buffer.readBytes();
	return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
}

const meta = JSON.parse(llm.readText(`${DIR}/meta.json`));
const fails = [];
function check(label, ok, detail) {
	llm.print(`${ok ? 'ok  ' : 'FAIL'} ${label}: ${detail}`);
	if (!ok) fails.push(`${label}: ${detail}`);
}

// 1. Real DiT ConvRot + INT8 rowwise (both exact F32 and wave32 coop FP16)
{
	const m = llm.open(DIT);
	const w = m.upload('blocks.0.attn.qkv_proj.weight', 'raw');
	const sc = m.upload('blocks.0.attn.qkv_proj.weight_scale', 'f32');
	const [inDim, outDim] = m.shape('blocks.0.attn.qkv_proj.weight');
	const seq = meta.i8_seq;
	const xRaw = readF32('i8_x.bin');
	const xRotRef = readF32('i8_x_rot_ref.bin');
	const yRef = readF32('i8_y_ref.bin');

	const x = uploadF32(xRaw);
	op.convrot256(x, x, seq * (inDim / 256));
	submit();
	const rotSt = stats(readGpuF32(x), xRotRef);
	check('convrot_256', rotSt.maxRel < 1e-5, `maxAbs=${rotSt.maxAbs.toExponential(2)} maxRel=${rotSt.maxRel.toExponential(2)}`);

	const yExact = f32(seq * outDim);
	op.matmulInt8Rowwise(w, sc, x, yExact, outDim, inDim, seq, 0, false, true);
	submit();
	const exSt = stats(readGpuF32(yExact), yRef);
	check('matmul_i8_rowwise (exact)', exSt.maxRel < 1e-4, `maxAbs=${exSt.maxAbs.toExponential(2)} maxRel=${exSt.maxRel.toExponential(2)}`);

	const yCoop = f32(seq * outDim);
	op.matmulInt8Rowwise(w, sc, x, yCoop, outDim, inDim, seq, 0, false, false);
	submit();
	const coSt = stats(readGpuF32(yCoop), yRef);
	check('matmul_i8_rowwise_coop', coSt.maxRel < 5e-3, `maxAbs=${coSt.maxAbs.toExponential(2)} maxRel=${coSt.maxRel.toExponential(2)}`);

	// Benchmark wave32 coop matmul on Blackwell
	const bSeq = 1024;
	const bx = f32(bSeq * inDim);
	const by = f32(bSeq * outDim);
	op.matmulInt8Rowwise(w, sc, bx, by, outDim, inDim, bSeq, 0, false, false);
	submit();
	const reps = 10;
	const t0 = llm.now();
	for (let r = 0; r < reps; r++) {
		op.matmulInt8Rowwise(w, sc, bx, by, outDim, inDim, bSeq, 0, false, false);
	}
	submit();
	const ms = (llm.now() - t0) / reps;
	const tflops = (2 * bSeq * inDim * outDim) / (ms / 1000) / 1e12;
	llm.print(`bench matmul_i8_rowwise_coop [${bSeq}x${inDim}]->${outDim}: ${ms.toFixed(2)} ms (${tflops.toFixed(1)} TFLOPS)`);

	for (const t of [w, sc, x, yExact, yCoop, bx, by]) t.dispose();
	m.close();
}

// 2. Real Qwen3-VL-32B NVFP4 (with & without AWQ pre_quant_scale)
{
	const m = llm.open(TE);
	for (const cfg of [
		{ key: 'model.layers.0.mlp.down_proj', tag: 'nvfp4_down_awq', hasPqs: true },
		{ key: 'model.layers.0.self_attn.q_proj', tag: 'nvfp4_q', hasPqs: false },
	]) {
		const w = m.upload(`${cfg.key}.weight`, 'raw');
		const ws = m.upload(`${cfg.key}.weight_scale`, 'nvfp4_scale');
		const s2 = m.floats(`${cfg.key}.weight_scale_2`)[0];
		const pqs = cfg.hasPqs ? m.upload(`${cfg.key}.pre_quant_scale`, 'f32') : null;
		const [halfIn, outDim] = m.shape(`${cfg.key}.weight`);
		const inDim = halfIn * 2;
		const seq = meta[`${cfg.tag}_seq`];
		const x = uploadF32(readF32(`${cfg.tag}_x.bin`));
		const yRef = readF32(`${cfg.tag}_y_ref.bin`);
		const y = f32(seq * outDim);
		op.matmulNvfp4(w, ws, s2, pqs, x, y, outDim, inDim, seq, 0);
		submit();
		const st = stats(readGpuF32(y), yRef);
		check(cfg.tag, st.maxRel < 1e-3, `in=${inDim} out=${outDim} seq=${seq} maxAbs=${st.maxAbs.toExponential(2)} maxRel=${st.maxRel.toExponential(2)}`);
		for (const t of [w, ws, pqs, x, y]) if (t) t.dispose();
	}

	// 3. Real safetensors INT8 embedRows
	const ids = new Uint32Array(meta.embed_ids);
	const embRef = readF32('embed_ref.bin');
	const embDim = meta.embed_dim;
	const embOut = f32(ids.length * embDim);
	m.embedRows('model.embed_tokens.weight', ids, embOut, 'model.embed_tokens.weight_scale');
	submit();
	const eSt = stats(readGpuF32(embOut), embRef);
	check('embedRows (safetensors I8)', eSt.maxAbs < 1e-6, `maxAbs=${eSt.maxAbs.toExponential(2)} maxRel=${eSt.maxRel.toExponential(2)}`);
	embOut.dispose();
	m.close();
}

// 4. File-based BPE tokenizer vs ComfyUI MiniMaxH3Tokenizer
{
	const tok = llm.openTokenizer(
		`${TOK_DIR}/vocab.json`,
		`${TOK_DIR}/merges.txt`,
		`${TOK_DIR}/tokenizer_config.json`,
		MINIMAX_EXTRA,
	);
	let tokMismatches = 0;
	for (const tc of meta.tokenizer_cases) {
		const got = Array.from(tok.encode(tc.text, true));
		const same = got.length === tc.ids.length && got.every((v, i) => v === tc.ids[i]);
		if (!same) {
			tokMismatches++;
			llm.print(`DIFF tokenizer ${JSON.stringify(tc.text)}:`);
			llm.print(`  got:  ${JSON.stringify(got)}`);
			llm.print(`  want: ${JSON.stringify(tc.ids)}`);
		} else {
			llm.print(`ok   tokenizer ${JSON.stringify(tc.text)} (${got.length} tokens)`);
		}
	}
	check('tokenizerOpenFiles', tokMismatches === 0, `${meta.tokenizer_cases.length - tokMismatches}/${meta.tokenizer_cases.length} exact matches`);
}

// 5. Partial split-half RoPE
for (const cfg of [
	{ tag: 'rope_dit', hd: 128, rot: 96, heads: 4, seq: 19 },
	{ tag: 'rope_vae', hd: 64, rot: 48, heads: 4, seq: 19 },
]) {
	const x = uploadF32(readF32(`${cfg.tag}_x.bin`));
	const cos = uploadF32(readF32(`${cfg.tag}_cos.bin`));
	const sin = uploadF32(readF32(`${cfg.tag}_sin.bin`));
	const ref = readF32(`${cfg.tag}_ref.bin`);
	op.ropePartial(x, cos, sin, cfg.hd, cfg.rot, cfg.heads, cfg.seq);
	submit();
	const st = stats(readGpuF32(x), ref);
	check(cfg.tag, st.maxAbs < 1e-5, `maxAbs=${st.maxAbs.toExponential(2)} maxRel=${st.maxRel.toExponential(2)}`);
	for (const t of [x, cos, sin]) t.dispose();
}

// 6. Audio VAE 1D kernels (conv1d, conv_transpose_1d, upsample1d, snake_beta)
{
	// conv1d dilated zero-pad
	const c1x = uploadF32(readF32('conv1d_x.bin'));
	const c1w = uploadF32(readF32('conv1d_w.bin'));
	const c1b = uploadF32(readF32('conv1d_b.bin'));
	const c1ref = readF32('conv1d_ref.bin');
	const c1y = f32(c1ref.length);
	op.conv1d({ weight: c1w, bias: c1b, inC: 8, outC: 6, k: 5 }, c1x, c1y, 32, { stride: 1, dilation: 3, padLeft: 6, padRight: 6 });
	submit();
	const s1 = stats(readGpuF32(c1y), c1ref);
	check('conv1d (dilated)', s1.maxAbs < 1e-5, `maxAbs=${s1.maxAbs.toExponential(2)}`);

	// conv1d replicate-pad depthwise (DownSample1d)
	const dwx = uploadF32(readF32('dw1d_x.bin'));
	const dww = uploadF32(readF32('dw1d_w.bin'));
	const dwref = readF32('dw1d_ref.bin');
	const dwy = f32(dwref.length);
	op.conv1d({ weight: dww, bias: null, inC: 8, outC: 8, k: 12 }, dwx, dwy, 32, { stride: 2, padLeft: 5, padRight: 6, padMode: 'replicate', groups: 8 });
	submit();
	const s2 = stats(readGpuF32(dwy), dwref);
	check('conv1d (depthwise replicate)', s2.maxAbs < 1e-5, `maxAbs=${s2.maxAbs.toExponential(2)}`);

	// conv_transpose_1d (BigVGAN upsampler)
	const ctx = uploadF32(readF32('ct1d_x.bin'));
	const ctw = uploadF32(readF32('ct1d_w.bin'));
	const ctb = uploadF32(readF32('ct1d_b.bin'));
	const ctref = readF32('ct1d_ref.bin');
	const cty = f32(ctref.length);
	op.convTranspose1d({ weight: ctw, bias: ctb, inC: 8, outC: 6, k: 11 }, ctx, cty, 16, { stride: 5, pad: 3 });
	submit();
	const s3 = stats(readGpuF32(cty), ctref);
	check('conv_transpose_1d (BigVGAN)', s3.maxAbs < 1e-5, `maxAbs=${s3.maxAbs.toExponential(2)}`);

	// conv_transpose_1d fused UpSample1d (ratio=2, k=12, in_pad=5, trim_left=15, scale=2.0)
	const upx = uploadF32(readF32('up1d_x.bin'));
	const upw = uploadF32(readF32('up1d_w.bin'));
	const upref = readF32('up1d_ref.bin');
	const upy = f32(upref.length);
	op.convTranspose1d({ weight: upw, bias: null, inC: 8, outC: 8, k: 12 }, upx, upy, 16, { stride: 2, pad: 0, inPad: 5, trimLeft: 15, outL: 32, groups: 8, scale: 2.0 });
	submit();
	const s4 = stats(readGpuF32(upy), upref);
	check('conv_transpose_1d (UpSample1d)', s4.maxAbs < 1e-5, `maxAbs=${s4.maxAbs.toExponential(2)}`);

	// snake_beta (log scale)
	const snx = uploadF32(readF32('snake_x.bin'));
	const sna = uploadF32(readF32('snake_a.bin'));
	const snb = uploadF32(readF32('snake_b.bin'));
	const snref = readF32('snake_ref.bin');
	op.snakeBeta(snx, sna, snb, 8, 32, true);
	submit();
	const s5 = stats(readGpuF32(snx), snref);
	check('snake_beta', s5.maxAbs < 1e-5, `maxAbs=${s5.maxAbs.toExponential(2)}`);

	for (const t of [c1x, c1w, c1b, c1y, dwx, dww, dwy, ctx, ctw, ctb, cty, upx, upw, upy, snx, sna, snb]) t.dispose();
}

// 7. videoEncode with stereo 32 kHz audio
{
	const w = 64, h = 64, frames = 5, sr = 32000;
	const rgb = new Uint8Array(frames * w * h * 3);
	for (let f = 0; f < frames; f++) {
		for (let i = 0; i < w * h; i++) {
			const o = (f * w * h + i) * 3;
			rgb[o] = (i % w) * 4;
			rgb[o + 1] = Math.floor(i / w) * 4;
			rgb[o + 2] = f * 50;
		}
	}
	const samples = Math.ceil(sr * frames / 24);
	const pcm = new Float32Array(samples * 2);
	for (let i = 0; i < samples; i++) {
		const s = 0.25 * Math.sin(2 * Math.PI * 440 * i / sr);
		pcm[i * 2] = s;
		pcm[i * 2 + 1] = -s;
	}
	const mp4 = video.encodeMp4({ width: w, height: h, fps: 24, frames: rgb, audio: pcm, sampleRate: sr, channels: 2 });
	llm.writeBytes(`${DIR}/encoded_av.mp4`, mp4);
	check('video.encodeMp4', mp4.length > 1000, `wrote ${mp4.length} bytes`);
}

if (fails.length) throw new Error(`minimax_kernels FAILED (${fails.length}): ${fails.join('; ')}`);
llm.print('=== minimax_kernels: all ok ===');
