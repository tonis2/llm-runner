// Golden check for MiniMax H3 packed AV DiT (base and 8-step Turbo LoRA)
// against ComfyUI MiniMaxH3Model.forward in /tmp/minimax_ref_dit.

import { llm, f32 } from '/core/llm.js';
import { submit } from '/core/gpu.js';
import { MiniMaxDiT } from '/plugins/minimax/dit.js';

const DIR = '/tmp/minimax_ref_dit';
const DIT = '/workspace/ComfyUI/models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors';
const LORA = '/workspace/ComfyUI/models/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors';

function readF32(name) {
	const b = llm.readBytes(`${DIR}/${name}`);
	return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
}
function uploadF32(arr) {
	const t = f32(arr.length);
	t.buffer.write(arr);
	return t;
}
function compare(label, got, ref) {
	if (got.length !== ref.length) throw new Error(`${label}: len mismatch ${got.length} vs ${ref.length}`);
	let dot = 0, ng = 0, nr = 0, sq = 0, maxAbs = 0, nans = 0;
	for (let i = 0; i < got.length; i++) {
		const g = got[i], r = ref[i];
		if (!Number.isFinite(g) || !Number.isFinite(r)) { nans++; continue; }
		dot += g * r; ng += g * g; nr += r * r;
		const d = g - r;
		sq += d * d;
		const ad = Math.abs(d);
		if (ad > maxAbs) maxAbs = ad;
	}
	const cos = dot / (Math.sqrt(ng) * Math.sqrt(nr) + 1e-12);
	const relL2 = Math.sqrt(sq / (nr + 1e-12));
	llm.print(`  ${label}: nans=${nans} cos=${cos.toFixed(6)} relL2=${relL2.toExponential(3)} maxAbs=${maxAbs.toExponential(3)}`);
	return { nans, cos, relL2, maxAbs };
}

const meta = JSON.parse(llm.readText(`${DIR}/meta.json`));
const textRaw = readF32('text_states.bin');
const videoX = readF32('video_x.bin');
const audioX = readF32('audio_x.bin');
const textTags = new Uint8Array(meta.text_tags);
const fails = [];

for (const tc of meta.cases) {
	const dit = new MiniMaxDiT(DIT);
	const loras = tc.use_lora ? [{ path: LORA, strength: 1.0 }] : [];
	await dit.load(loras);
	const textGpu = uploadF32(textRaw);
	const refined = await dit.preprocessText(textGpu, meta.text_dim, meta.text_len);
	textGpu.dispose();
	const { videoVel, audioVel } = await dit.forward(
		videoX, audioX, refined, meta.text_len, textTags,
		meta.latent_t, meta.latent_h, meta.latent_w, meta.audio_t, meta.sigma_v,
		{ shiftVideo: meta.shift_video, shiftAudio: meta.shift_audio, audioScale: meta.audio_scale },
	);
	refined.dispose();
	dit.dispose();
	submit();

	const refV = readF32(tc.ref_v);
	const refA = readF32(tc.ref_a);
	llm.print(`[${tc.name}]`);
	const sv = compare(`${tc.name}/video_vel (w8a8)`, videoVel, refV);
	const sa = compare(`${tc.name}/audio_vel (w8a8)`, audioVel, refA);
	if (sv.nans > 0 || !Number.isFinite(sv.cos) || sv.cos < 0.995 || sv.relL2 > 0.08) {
		fails.push(`${tc.name}/video_vel (w8a8): nans=${sv.nans} cos=${sv.cos.toFixed(5)} relL2=${sv.relL2.toExponential(2)}`);
	}
	if (sa.nans > 0 || !Number.isFinite(sa.cos) || sa.cos < 0.995 || sa.relL2 > 0.08) {
		fails.push(`${tc.name}/audio_vel (w8a8): nans=${sa.nans} cos=${sa.cos.toFixed(5)} relL2=${sa.relL2.toExponential(2)}`);
	}

	const exactVName = tc.exact_v ?? `${tc.name === 'base' ? 'base_fp32' : 'lora_fp32'}_v.bin`;
	const exactAName = tc.exact_a ?? `${tc.name === 'base' ? 'base_fp32' : 'lora_fp32'}_a.bin`;
	if (llm.exists(`${DIR}/${exactVName}`) && llm.exists(`${DIR}/${exactAName}`)) {
		const ev = compare(`${tc.name}/video_vel (fp32)`, videoVel, readF32(exactVName));
		const ea = compare(`${tc.name}/audio_vel (fp32)`, audioVel, readF32(exactAName));
		if (ev.nans > 0 || !Number.isFinite(ev.cos) || ev.cos < 0.9995 || ev.relL2 > 0.03) {
			fails.push(`${tc.name}/video_vel (fp32): nans=${ev.nans} cos=${ev.cos.toFixed(5)} relL2=${ev.relL2.toExponential(2)}`);
		}
		if (ea.nans > 0 || !Number.isFinite(ea.cos) || ea.cos < 0.9995 || ea.relL2 > 0.03) {
			fails.push(`${tc.name}/audio_vel (fp32): nans=${ea.nans} cos=${ea.cos.toFixed(5)} relL2=${ea.relL2.toExponential(2)}`);
		}
	}
}

if (fails.length) throw new Error(`minimax_verify_dit FAILED: ${fails.join('; ')}`);
llm.print('=== minimax_verify_dit: all ok ===');
