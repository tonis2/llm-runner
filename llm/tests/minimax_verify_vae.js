// Golden check for MiniMax H3 Video VAE (ViT3DDecoder + single-frame EncoderFCN3D)
// and Audio VAE (BigVGAN 32 kHz stereo decoder) against ComfyUI in /tmp/minimax_ref_vae.

import { llm, image } from '/core/llm.js';
import { decodeVideoLatents, encodeImageLatent } from '/plugins/minimax/video_vae.js';
import { decodeAudioLatents } from '/plugins/minimax/audio_vae.js';

const DIR = '/tmp/minimax_ref_vae';
const VVAE = '/workspace/ComfyUI/models/vae/minimax_h3_video_vae_int8_convrot.safetensors';
const AVAE = '/workspace/ComfyUI/models/vae/minimax_h3_audio_vae_fp32.safetensors';

function readF32(name) {
	const b = llm.readBytes(`${DIR}/${name}`);
	return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
}
function compare(label, got, ref) {
	if (got.length !== ref.length) throw new Error(`${label}: len mismatch ${got.length} vs ${ref.length}`);
	let maxAbs = 0, sumAbs = 0, nans = 0, dot = 0, ng = 0, nr = 0, sq = 0;
	for (let i = 0; i < got.length; i++) {
		const g = got[i], r = ref[i];
		if (!Number.isFinite(g) || !Number.isFinite(r)) { nans++; continue; }
		const d = Math.abs(g - r);
		if (d > maxAbs) maxAbs = d;
		sumAbs += d;
		dot += g * r; ng += g * g; nr += r * r; sq += d * d;
	}
	const meanAbs = sumAbs / got.length;
	const cos = dot / (Math.sqrt(ng) * Math.sqrt(nr) + 1e-12);
	const relL2 = Math.sqrt(sq / (nr + 1e-12));
	llm.print(`  ${label}: nans=${nans} cos=${cos.toFixed(7)} relL2=${relL2.toExponential(3)} maxAbs=${maxAbs.toExponential(3)} meanAbs=${meanAbs.toExponential(3)}`);
	return { nans, cos, relL2, maxAbs, meanAbs };
}

const meta = JSON.parse(llm.readText(`${DIR}/meta.json`));
const fails = [];

// 1. Video VAE decode (single tile & tiled+temporal)
for (const tc of meta.video_decode) {
	const z = readF32(tc.z);
	const ref = readF32(tc.ref);
	const out = await decodeVideoLatents(VVAE, z, tc.t, tc.h, tc.w, { returnFloats: true });
	const st = compare(`video_decode/${tc.name}`, out.floats, ref);
	if (st.nans > 0 || st.cos < 0.9999 || st.relL2 > 0.015 || st.meanAbs > 0.004) {
		fails.push(`video_decode/${tc.name}: nans=${st.nans} cos=${st.cos.toFixed(6)} relL2=${st.relL2.toExponential(2)} meanAbs=${st.meanAbs.toExponential(2)}`);
	}
}

// 2. Video VAE single-frame encode (tiled EncoderFCN3D)
{
	const tc = meta.video_encode;
	const img = image.load(`${DIR}/${tc.image}`);
	const ref = readF32(tc.ref);
	const out = encodeImageLatent(VVAE, img);
	const st = compare('video_encode', out.data, ref);
	if (st.nans > 0 || st.cos < 0.999 || st.relL2 > 0.01) {
		fails.push(`video_encode: nans=${st.nans} cos=${st.cos.toFixed(6)} relL2=${st.relL2.toExponential(2)}`);
	}
}

// 3. Audio VAE decode (BigVGAN stereo)
{
	const tc = meta.audio_decode;
	const z = readF32(tc.z);
	const ref = readF32(tc.ref);
	const out = await decodeAudioLatents(AVAE, z, tc.audio_t);
	// Convert ref [2, L] planar to interleaved [L * 2]
	const L = tc.audio_t * 800;
	const refInt = new Float32Array(L * 2);
	for (let i = 0; i < L; i++) {
		refInt[i * 2] = ref[i];
		refInt[i * 2 + 1] = ref[L + i];
	}
	const st = compare('audio_decode', out.samples, refInt);
	if (st.nans > 0 || st.cos < 0.99999 || st.relL2 > 1e-3 || st.maxAbs > 2e-3) {
		fails.push(`audio_decode: nans=${st.nans} cos=${st.cos.toFixed(7)} relL2=${st.relL2.toExponential(2)} maxAbs=${st.maxAbs.toExponential(2)}`);
	}
}

if (fails.length) throw new Error(`minimax_verify_vae FAILED: ${fails.join('; ')}`);
llm.print('=== minimax_verify_vae: all ok ===');
