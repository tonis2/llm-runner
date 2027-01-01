// MiniMax H3 Audio VAE decoder: BigVGAN 32 kHz stereo vocoder (pure F32).
// Exact port of ComfyUI comfy/ldm/minimax/audio_vae.py.

import { llm, f32 } from '/core/llm.js';
import * as op from '/core/ops.js';
import { submit, copy, breathe } from '/core/gpu.js';

export const AUDIO_SAMPLE_RATE = 32000;
export const SAMPLES_PER_LATENT = 800;

const UPSAMPLE_RATES = [5, 5, 2, 2, 2, 2, 2];
const UPSAMPLE_KERNELS = [9, 9, 4, 4, 4, 4, 4];
const RESBLOCK_KERNELS = [3, 7, 11];
const RESBLOCK_DILATIONS = [1, 3, 5];

function upload(arr) {
	const t = f32(arr.length);
	t.buffer.write(arr);
	return t;
}

function uploadDepthwiseFilter(m, name, channels) {
	const f = m.floats(name); // [1, 1, 12]
	const out = new Float32Array(channels * f.length);
	for (let c = 0; c < channels; c++) out.set(f, c * f.length);
	return { weight: upload(out), bias: null, inC: channels, outC: channels, k: f.length };
}

function loadConv1d(m, prefix, inC, outC, k, hasBias = true) {
	return {
		weight: m.upload(`${prefix}.weight`, 'f32'),
		bias: hasBias ? m.upload(`${prefix}.bias`, 'f32') : null,
		inC,
		outC,
		k,
	};
}

function loadActivation1d(m, prefix, channels) {
	return {
		alpha: m.upload(`${prefix}.act.alpha`, 'f32'),
		beta: m.upload(`${prefix}.act.beta`, 'f32'),
		upFilter: uploadDepthwiseFilter(m, `${prefix}.upsample.filter`, channels),
		downFilter: uploadDepthwiseFilter(m, `${prefix}.downsample.lowpass.filter`, channels),
		channels,
	};
}

function disposeConv(c) {
	if (!c) return;
	c.weight.dispose();
	if (c.bias) c.bias.dispose();
}

function disposeAct(a) {
	a.alpha.dispose();
	a.beta.dispose();
	disposeConv(a.upFilter);
	disposeConv(a.downFilter);
}

function runActivation1d(act, src, dst, upBuf, L) {
	const C = act.channels;
	op.convTranspose1d(act.upFilter, src, upBuf, L, {
		stride: 2, pad: 0, inPad: 5, trimLeft: 15, outL: 2 * L, groups: C, scale: 2.0,
	});
	op.snakeBeta(upBuf, act.alpha, act.beta, C, 2 * L, true);
	op.conv1d(act.downFilter, upBuf, dst, 2 * L, {
		stride: 2, padLeft: 5, padRight: 6, padMode: 'replicate', groups: C,
	});
}

// Decode normalized audio latents [32, 2, audioT] -> { sampleRate: 32000, channels: 2, samples: Float32Array (interleaved) }.
export async function decodeAudioLatents(vaePath, audioLatentF32, audioT) {
	const t0 = llm.now();
	const m = llm.open(vaePath);
	const mean = m.floats('latents_mean');
	const std = m.floats('latents_std');
	const decInProj = loadConv1d(m, 'dec_in_proj', 32, 2048, 1, true);
	const convPre = loadConv1d(m, 'decoder.conv_pre', 2048, 1024, 7, true);
	const ups = [];
	const resblocks = [];
	for (let i = 0; i < UPSAMPLE_RATES.length; i++) {
		const inC = 1024 >> i;
		const outC = 1024 >> (i + 1);
		ups.push(loadConv1d(m, `decoder.ups.${i}.0`, inC, outC, UPSAMPLE_KERNELS[i], true));
		for (let j = 0; j < RESBLOCK_KERNELS.length; j++) {
			const idx = i * RESBLOCK_KERNELS.length + j;
			const k = RESBLOCK_KERNELS[j];
			const rp = `decoder.resblocks.${idx}`;
			const convs1 = [];
			const convs2 = [];
			const acts = [];
			for (let s = 0; s < RESBLOCK_DILATIONS.length; s++) {
				convs1.push(loadConv1d(m, `${rp}.convs1.${s}`, outC, outC, k, true));
				convs2.push(loadConv1d(m, `${rp}.convs2.${s}`, outC, outC, k, true));
				acts.push(loadActivation1d(m, `${rp}.activations.${2 * s}`, outC));
				acts.push(loadActivation1d(m, `${rp}.activations.${2 * s + 1}`, outC));
			}
			resblocks.push({ convs1, convs2, acts });
		}
	}
	const actPost = loadActivation1d(m, 'decoder.activation_post', 8);
	const convPost = loadConv1d(m, 'decoder.conv_post', 8, 1, 7, false);
	m.close();

	// Exact peak buffer sizes across all stages.
	let maxActElems = 2048 * audioT;
	let maxUpElems = 16 * audioT * SAMPLES_PER_LATENT;
	{
		let curL = audioT;
		for (let i = 0; i < UPSAMPLE_RATES.length; i++) {
			curL *= UPSAMPLE_RATES[i];
			const ch = 1024 >> (i + 1);
			if (ch * curL > maxActElems) maxActElems = ch * curL;
			if (2 * ch * curL > maxUpElems) maxUpElems = 2 * ch * curL;
		}
	}
	const outSamples = audioT * SAMPLES_PER_LATENT;
	const a = {
		bufIn: f32(32 * audioT),
		bufA: f32(maxActElems),
		bufB: f32(maxActElems),
		resX: f32(maxActElems),
		resSum: f32(maxActElems),
		xt: f32(maxActElems),
		tmp: f32(maxActElems),
		upBuf: f32(maxUpElems),
		wave: f32(outSamples),
	};

	const interleaved = new Float32Array(2 * outSamples);
	try {
		for (let sc = 0; sc < 2; sc++) {
			const zCh = new Float32Array(32 * audioT);
			for (let c = 0; c < 32; c++) {
				const st = std[c], mn = mean[c];
				const srcOff = (c * 2 + sc) * audioT;
				const dstOff = c * audioT;
				for (let t = 0; t < audioT; t++) zCh[dstOff + t] = audioLatentF32[srcOff + t] * st + mn;
			}
			a.bufIn.buffer.write(zCh);
			op.conv1d(decInProj, a.bufIn, a.bufA, audioT, { stride: 1, padLeft: 0, padRight: 0 });
			op.conv1d(convPre, a.bufA, a.bufB, audioT, { stride: 1, padLeft: 3, padRight: 3 });

			let cur = a.bufB;
			let nxt = a.bufA;
			let curL = audioT;
			for (let i = 0; i < UPSAMPLE_RATES.length; i++) {
				const u = UPSAMPLE_RATES[i];
				const kUp = UPSAMPLE_KERNELS[i];
				const ch = 1024 >> (i + 1);
				curL = op.convTranspose1d(ups[i], cur, nxt, curL, { stride: u, pad: (kUp - u) >> 1 });
				const elems = ch * curL;
				const bytes = elems * 4;
				for (let j = 0; j < RESBLOCK_KERNELS.length; j++) {
					const rb = resblocks[i * RESBLOCK_KERNELS.length + j];
					const kr = RESBLOCK_KERNELS[j];
					copy(nxt, a.resX, bytes);
					for (let s = 0; s < RESBLOCK_DILATIONS.length; s++) {
						const d = RESBLOCK_DILATIONS[s];
						const p1 = ((kr * d - d) >> 1);
						const p2 = ((kr - 1) >> 1);
						runActivation1d(rb.acts[2 * s], a.resX, a.xt, a.upBuf, curL);
						op.conv1d(rb.convs1[s], a.xt, a.tmp, curL, { stride: 1, dilation: d, padLeft: p1, padRight: p1 });
						runActivation1d(rb.acts[2 * s + 1], a.tmp, a.xt, a.upBuf, curL);
						op.conv1d(rb.convs2[s], a.xt, a.tmp, curL, { stride: 1, dilation: 1, padLeft: p2, padRight: p2 });
						op.add(a.resX, a.tmp, elems);
					}
					if (j === 0) copy(a.resX, a.resSum, bytes);
					else op.add(a.resSum, a.resX, elems);
				}
				op.scale(a.resSum, elems, 1.0 / RESBLOCK_KERNELS.length);
				copy(a.resSum, cur, bytes);
				await breathe(true);
			}
			runActivation1d(actPost, cur, a.tmp, a.upBuf, curL);
			op.conv1d(convPost, a.tmp, a.wave, curL, { stride: 1, padLeft: 3, padRight: 3 });
			submit();
			const rawBytes = a.wave.buffer.readBytes();
			const pcm = new Float32Array(rawBytes.buffer, rawBytes.byteOffset, outSamples);
			for (let i = 0; i < outSamples; i++) {
				let v = pcm[i];
				if (v > 1.0) v = 1.0;
				else if (v < -1.0) v = -1.0;
				interleaved[i * 2 + sc] = v;
			}
		}
		llm.print(`  [minimax/audio_vae] decoded ${audioT} latents -> ${outSamples} stereo samples in ${llm.since(t0)}`);
		return { sampleRate: AUDIO_SAMPLE_RATE, channels: 2, samples: interleaved };
	} finally {
		submit();
		for (const t of Object.values(a)) t.dispose();
		disposeConv(decInProj);
		disposeConv(convPre);
		for (const u of ups) disposeConv(u);
		for (const rb of resblocks) {
			for (const c of rb.convs1) disposeConv(c);
			for (const c of rb.convs2) disposeConv(c);
			for (const ac of rb.acts) disposeAct(ac);
		}
		disposeAct(actPost);
		disposeConv(convPost);
	}
}
