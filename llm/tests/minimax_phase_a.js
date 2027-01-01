// Verification for Phase A: Qwen2.5 pre-tokenizer edge cases, matmulF16 (coop + bias),
// padReflect2d, and deinterleaveQkv against PyTorch references in /tmp/minimax_golden_a.

import { llm, f32 } from '/core/llm.js';
import * as op from '/core/ops.js';
import { submit } from '/core/gpu.js';

const DIR = '/tmp/minimax_golden_a';
const DIT = '/workspace/ComfyUI/models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors';
const LORA = '/workspace/ComfyUI/models/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors';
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
function readGpuF32(t) {
	const b = t.buffer.readBytes();
	return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
}
function stats(got, ref) {
	if (got.length !== ref.length) throw new Error(`length mismatch ${got.length} vs ${ref.length}`);
	let maxAbs = 0, maxRef = 0;
	for (let i = 0; i < got.length; i++) {
		const d = Math.abs(got[i] - ref[i]);
		if (d > maxAbs) maxAbs = d;
		const r = Math.abs(ref[i]);
		if (r > maxRef) maxRef = r;
	}
	return { maxAbs, maxRel: maxRef > 0 ? maxAbs / maxRef : maxAbs };
}

const meta = JSON.parse(llm.readText(`${DIR}/meta.json`));
const fails = [];
function check(label, ok, detail) {
	llm.print(`${ok ? 'ok  ' : 'FAIL'} ${label}: ${detail}`);
	if (!ok) fails.push(`${label}: ${detail}`);
}

// 1. Qwen2.5 tokenizer exact match across edge cases
{
	const tok = llm.openTokenizer(
		`${TOK_DIR}/vocab.json`,
		`${TOK_DIR}/merges.txt`,
		`${TOK_DIR}/tokenizer_config.json`,
		MINIMAX_EXTRA,
	);
	let bad = 0;
	for (const tc of meta.tokenizer_cases) {
		const got = Array.from(tok.encode(tc.text, true));
		const ok = got.length === tc.ids.length && got.every((v, i) => v === tc.ids[i]);
		if (!ok) {
			bad++;
			llm.print(`DIFF tokenizer ${JSON.stringify(tc.text)}`);
			llm.print(`  got:  ${JSON.stringify(got)}`);
			llm.print(`  want: ${JSON.stringify(tc.ids)}`);
		} else {
			llm.print(`ok   tok ${JSON.stringify(tc.text)} (${got.length})`);
		}
	}
	check('qwen2_tokenizer', bad === 0, `${meta.tokenizer_cases.length - bad}/${meta.tokenizer_cases.length} exact`);
}

// 2. matmulF16 coop (seq=160, in=5376, out=384) & accumulate (in=384, out=7168) using real Turbo LoRA
{
	const lora = llm.open(LORA);
	const a = lora.upload('diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight', 'f16');
	const b = lora.upload('diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight', 'f16');
	const seq = meta.f16_seq;
	const x = uploadF32(readF32('f16_x.bin'));
	const baseY = readF32('f16_base_y.bin');
	const refA = readF32('f16_a_ref.bin');
	const refAcc = readF32('f16_acc_ref.bin');
	const tmp = f32(seq * 384);
	op.matmulF16(a, x, tmp, 384, 5376, seq);
	submit();
	const sA = stats(readGpuF32(tmp), refA);
	check('matmul_f16_coop_w32', sA.maxRel < 1e-3, `maxAbs=${sA.maxAbs.toExponential(2)} maxRel=${sA.maxRel.toExponential(2)}`);

	const y = uploadF32(baseY);
	op.matmulF16(b, tmp, y, 7168, 384, seq, { rowOffset: 7168, scale: meta.f16_scale, accumulate: true });
	submit();
	const sAcc = stats(readGpuF32(y), refAcc);
	check('matmul_f16_coop_w32 (acc+scale+off)', sAcc.maxRel < 1e-3, `maxAbs=${sAcc.maxAbs.toExponential(2)} maxRel=${sAcc.maxRel.toExponential(2)}`);
	for (const t of [a, b, x, tmp, y]) t.dispose();
	lora.close();
}

// 3. matmulF16 bias exact (seq=3, in=8, out=96768 > 65535!) on real DiT adaln_proj
{
	const dit = llm.open(DIT);
	const w = dit.upload('blocks.0.adaln_proj.linear.weight', 'f16');
	const b = dit.upload('blocks.0.adaln_proj.linear.bias', 'f32');
	const x = uploadF32(readF32('adaln_x.bin'));
	const ref = readF32('adaln_ref.bin');
	const y = f32(meta.adaln_seq * 96768);
	op.matmulF16(w, x, y, 96768, 8, meta.adaln_seq, { bias: b, exact: true });
	submit();
	const st = stats(readGpuF32(y), ref);
	check('matmul_f16_bias (96768)', st.maxRel < 1e-5, `maxAbs=${st.maxAbs.toExponential(2)} maxRel=${st.maxRel.toExponential(2)}`);
	for (const t of [w, b, x, y]) t.dispose();
	dit.close();
}

// 4. padReflect2d (0, 1, 0, 1) and (1, 1, 1, 1)
for (const cfg of [
	{ tag: 'pad_br', c: 4, h: 7, w: 9, pt: 0, pb: 1, pl: 0, pr: 1 },
	{ tag: 'pad_all', c: 3, h: 6, w: 5, pt: 1, pb: 1, pl: 1, pr: 1 },
]) {
	const x = uploadF32(readF32(`${cfg.tag}_x.bin`));
	const ref = readF32(`${cfg.tag}_ref.bin`);
	const y = f32(ref.length);
	op.padReflect2d(x, y, cfg.c, cfg.h, cfg.w, cfg.pt, cfg.pb, cfg.pl, cfg.pr);
	submit();
	const st = stats(readGpuF32(y), ref);
	check(cfg.tag, st.maxAbs < 1e-6, `maxAbs=${st.maxAbs.toExponential(2)}`);
	x.dispose(); y.dispose();
}

// 5. deinterleaveQkv
{
	const qkv = uploadF32(readF32('qkv_in.bin'));
	const rq = readF32('qkv_q_ref.bin');
	const rk = readF32('qkv_k_ref.bin');
	const rv = readF32('qkv_v_ref.bin');
	const q = f32(rq.length), k = f32(rk.length), v = f32(rv.length);
	op.deinterleaveQkv(qkv, q, k, v, meta.qkv_seq, meta.qkv_heads, meta.qkv_hd);
	submit();
	const m = Math.max(stats(readGpuF32(q), rq).maxAbs, stats(readGpuF32(k), rk).maxAbs, stats(readGpuF32(v), rv).maxAbs);
	check('deinterleaveQkv', m < 1e-6, `maxAbs=${m.toExponential(2)}`);
	for (const t of [qkv, q, k, v]) t.dispose();
}

if (fails.length) throw new Error(`minimax_phase_a FAILED (${fails.length}): ${fails.join('; ')}`);
llm.print('=== minimax_phase_a: all ok ===');
