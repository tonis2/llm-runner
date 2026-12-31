// GVHMR Relative Transformer (`gvhmr_siga24_release.ckpt`).
//
// Inputs for sequence length L:
//   kp2d      Float32Array [L, 17, 3] (full-image x, y, conf)
//   bbxXys    Float32Array [L, 3]     (cx, cy, s)
//   K         [fx, fy, cx, cy] (or Float32Array [L, 4])
//   camAngvel Float32Array [L, 6]     (row-major 6D of R_w2c[t+1] @ R_w2c[t]^T)
//   imgSeq    Float32Array [L, 1024]  (HMR2.0a token_out)
//
// Outputs:
//   predX            Float32Array [L, 151]
//   predCam          Float32Array [L, 3] (s >= 0.25, tx, ty)
//   staticConfLogits Float32Array [L, 6]

import { llm, f32 } from '/core/llm.js';
import { openTorch } from '/core/weights/torch.js';
import * as op from '/core/ops.js';
import { submit, uploadEach } from '/core/gpu.js';
import { CAM_ANGVEL_MEAN, CAM_ANGVEL_STD, PRED_CAM_MEAN, PRED_CAM_STD } from './stats.js';

const P = 'pipeline.denoiser3d.';
const EPS_BLOCK = 1e-6;
const EPS_NORM = 1e-5;
const NUM_KP = 17;
const MAX_LEN = 120;

function uploadF32(data) {
	const t = f32(data.length);
	t.buffer.write(data instanceof Float32Array ? data : Float32Array.from(data));
	return t;
}

function uploadU32(data) {
	const t = f32(data.length);
	t.buffer.write(data);
	return t;
}

function disposeAll(v) {
	if (!v) return;
	if (typeof v.dispose === 'function') { v.dispose(); return; }
	if (typeof v === 'object') for (const x of Object.values(v)) disposeAll(x);
}

// Port of hmr_cam.py `normalize_kp2d`: marks out-of-bbox keypoints invisible
// (conf = 0) and normalizes xy to [-1, 1] relative to bbox center and scale.
export function normalizeKp2d(kp2d, bbxXys, L) {
	const out = new Float32Array(L * NUM_KP * 3);
	for (let f = 0; f < L; f++) {
		const cx = bbxXys[f * 3], cy = bbxXys[f * 3 + 1], s = Math.max(bbxXys[f * 3 + 2], 1e-5);
		const hs = s * 0.5;
		const xmin = cx - hs, xmax = cx + hs, ymin = cy - hs, ymax = cy + hs;
		for (let j = 0; j < NUM_KP; j++) {
			const o = (f * NUM_KP + j) * 3;
			const x = kp2d[o], y = kp2d[o + 1], c = kp2d[o + 2];
			const outside = x < xmin || x > xmax || y < ymin || y > ymax;
			out[o] = (2 * (x - cx)) / s;
			out[o + 1] = (2 * (y - cy)) / s;
			out[o + 2] = outside ? 0 : c;
		}
	}
	return out;
}

// Interleaved RoPE cos/sin tables [L, headDim / 2] matching GVHMR `ROPE`
// (`freqs = 1 / 10000^(2p / headDim)` repeated for each pair).
function buildRopeTables(L, headDim) {
	const half = headDim >> 1;
	const cos = new Float32Array(L * half);
	const sin = new Float32Array(L * half);
	for (let t = 0; t < L; t++) {
		for (let p = 0; p < half; p++) {
			const freq = 1 / Math.pow(10000, (2 * p) / headDim);
			const ang = t * freq;
			cos[t * half + p] = Math.cos(ang);
			sin[t * half + p] = Math.sin(ang);
		}
	}
	return { cos, sin };
}

// Sliding-window attention spans matching `relative_transformer.py` lines 146-154.
function buildWindowSpan(L, maxLen = MAX_LEN) {
	const order = new Uint32Array(L);
	const span = new Uint32Array(L * 2);
	for (let i = 0; i < L; i++) {
		order[i] = i;
		if (L > maxLen) {
			let lo = Math.max(0, i - (maxLen >> 1));
			let hi = Math.min(L, i + (maxLen >> 1));
			hi = Math.max(maxLen, hi);
			lo = Math.min(L - maxLen, lo);
			span[2 * i] = lo;
			span[2 * i + 1] = hi;
		} else {
			span[2 * i] = 0;
			span[2 * i + 1] = L;
		}
	}
	return { order, span };
}

export class GvhmrModel {
	constructor(path) {
		this.path = path;
	}

	async load() {
		const t0 = llm.now();
		this.m = openTorch(this.path);
		const m = this.m;
		const f = (name) => m.upload(`${P}${name}`, 'f32');

		this.dim = m.shape(`${P}blocks.0.norm1.weight`)[0]; // 512
		this.mlpDim = m.shape(`${P}blocks.0.mlp.fc1.weight`)[1]; // 2048
		this.obsHidden = m.shape(`${P}embed_noisyobs.fc1.weight`)[1]; // 1024
		this.outDim = m.shape(`${P}final_layer.fc2.weight`)[1]; // 151
		this.headDim = 64;
		this.heads = this.dim / this.headDim; // 8
		this.imgDim = m.shape(`${P}imgseq_embedder.0.weight`)[0]; // 1024

		// Host weights for the small 2D keypoint input projection (conf-masked).
		this.learnedPosParams = m.floats(`${P}learned_pos_params`); // [17, 32]
		this.learnedPosW = m.floats(`${P}learned_pos_linear.weight`); // [32, 2]
		this.learnedPosB = m.floats(`${P}learned_pos_linear.bias`); // [32]

		this.emb = await uploadEach({
			obs1w: () => f('embed_noisyobs.fc1.weight'), obs1b: () => f('embed_noisyobs.fc1.bias'),
			obs2w: () => f('embed_noisyobs.fc2.weight'), obs2b: () => f('embed_noisyobs.fc2.bias'),
			cliff1w: () => f('cliffcam_embedder.0.weight'), cliff1b: () => f('cliffcam_embedder.0.bias'),
			cliff2w: () => f('cliffcam_embedder.3.weight'), cliff2b: () => f('cliffcam_embedder.3.bias'),
			ang1w: () => f('cam_angvel_embedder.0.weight'), ang1b: () => f('cam_angvel_embedder.0.bias'),
			ang2w: () => f('cam_angvel_embedder.3.weight'), ang2b: () => f('cam_angvel_embedder.3.bias'),
			imgNw: () => f('imgseq_embedder.0.weight'), imgNb: () => f('imgseq_embedder.0.bias'),
			imgW: () => f('imgseq_embedder.1.weight'), imgB: () => f('imgseq_embedder.1.bias'),
		});

		let depth = 0;
		while (m.has(`${P}blocks.${depth}.norm1.weight`)) depth++;
		this.blocks = [];
		for (let l = 0; l < depth; l++) {
			const b = `blocks.${l}.`;
			this.blocks.push(await uploadEach({
				gateMsa: () => f(`${b}gate_msa`), gateMlp: () => f(`${b}gate_mlp`),
				n1w: () => f(`${b}norm1.weight`), n1b: () => f(`${b}norm1.bias`),
				qw: () => f(`${b}attn.query.weight`), qb: () => f(`${b}attn.query.bias`),
				kw: () => f(`${b}attn.key.weight`), kb: () => f(`${b}attn.key.bias`),
				vw: () => f(`${b}attn.value.weight`), vb: () => f(`${b}attn.value.bias`),
				pw: () => f(`${b}attn.proj.weight`), pb: () => f(`${b}attn.proj.bias`),
				n2w: () => f(`${b}norm2.weight`), n2b: () => f(`${b}norm2.bias`),
				fc1w: () => f(`${b}mlp.fc1.weight`), fc1b: () => f(`${b}mlp.fc1.bias`),
				fc2w: () => f(`${b}mlp.fc2.weight`), fc2b: () => f(`${b}mlp.fc2.bias`),
			}));
		}

		this.headsW = await uploadEach({
			fin1w: () => f('final_layer.fc1.weight'), fin1b: () => f('final_layer.fc1.bias'),
			fin2w: () => f('final_layer.fc2.weight'), fin2b: () => f('final_layer.fc2.bias'),
			cam1w: () => f('pred_cam_head.fc1.weight'), cam1b: () => f('pred_cam_head.fc1.bias'),
			cam2w: () => f('pred_cam_head.fc2.weight'), cam2b: () => f('pred_cam_head.fc2.bias'),
			sc1w: () => f('static_conf_head.fc1.weight'), sc1b: () => f('static_conf_head.fc1.bias'),
			sc2w: () => f('static_conf_head.fc2.weight'), sc2b: () => f('static_conf_head.fc2.bias'),
		});
		this.camHidden = m.shape(`${P}pred_cam_head.fc1.weight`)[1];
		this.scHidden = m.shape(`${P}static_conf_head.fc1.weight`)[1];
		this.finHidden = m.shape(`${P}final_layer.fc1.weight`)[1];
		this.scDim = m.shape(`${P}static_conf_head.fc2.weight`)[1]; // 6

		llm.print(`  GVHMR: dim ${this.dim}, ${depth} blocks, ${this.heads} heads, loaded in ${llm.since(t0)}`);
	}

	dispose() {
		disposeAll(this.emb);
		disposeAll(this.headsW);
		for (const b of this.blocks ?? []) disposeAll(b);
		this.m?.close();
		this.emb = this.headsW = this.blocks = this.m = null;
	}

	// Run GVHMR transformer on the full sequence of length L.
	predict({ kp2d, bbxXys, K, camAngvel, imgSeq, length }) {
		const L = length;
		if (L <= 0) throw new Error('GVHMR: empty sequence');
		const D = this.dim, M = this.mlpDim, H = this.heads, HD = this.headDim;

		// 1. Build host-side masked 2D observation embeddings [L, 17 * 32 = 544].
		const normKp = normalizeKp2d(kp2d, bbxXys, L);
		const obsIn = new Float32Array(L * NUM_KP * 32);
		for (let f = 0; f < L; f++) {
			for (let j = 0; j < NUM_KP; j++) {
				const ko = (f * NUM_KP + j) * 3;
				const dst = (f * NUM_KP + j) * 32;
				if (normKp[ko + 2] > 0.5) {
					const x = normKp[ko], y = normKp[ko + 1];
					for (let k = 0; k < 32; k++) {
						obsIn[dst + k] = this.learnedPosW[k * 2] * x + this.learnedPosW[k * 2 + 1] * y + this.learnedPosB[k];
					}
				} else {
					obsIn.set(this.learnedPosParams.subarray(j * 32, (j + 1) * 32), dst);
				}
			}
		}

		// 2. Build cliffcam [L, 3] and normalized cam_angvel [L, 6].
		const cliff = new Float32Array(L * 3);
		const [fx, , icx, icy] = K;
		for (let f = 0; f < L; f++) {
			cliff[f * 3] = (bbxXys[f * 3] - icx) / fx;
			cliff[f * 3 + 1] = (bbxXys[f * 3 + 1] - icy) / fx;
			cliff[f * 3 + 2] = bbxXys[f * 3 + 2] / fx;
		}
		const angNorm = new Float32Array(L * 6);
		for (let f = 0; f < L; f++) {
			for (let k = 0; k < 6; k++) {
				angNorm[f * 6 + k] = (camAngvel[f * 6 + k] - CAM_ANGVEL_MEAN[k]) / CAM_ANGVEL_STD[k];
			}
		}

		const { cos, sin } = buildRopeTables(L, HD);
		const { order, span } = buildWindowSpan(L, MAX_LEN);

		const t = {
			obsIn: uploadF32(obsIn),
			obsH: f32(L * this.obsHidden),
			x: f32(L * D),
			tmp: f32(L * D),
			cliffIn: uploadF32(cliff),
			angIn: uploadF32(angNorm),
			imgIn: uploadF32(imgSeq),
			imgN: f32(L * this.imgDim),
			cos: uploadF32(cos),
			sin: uploadF32(sin),
			order: uploadU32(order),
			span: uploadU32(span),
			n: f32(L * D), q: f32(L * D), k: f32(L * D), v: f32(L * D), ao: f32(L * D),
			mlp: f32(L * M),
			finH: f32(L * this.finHidden), finOut: f32(L * this.outDim),
			camH: f32(L * this.camHidden), camOut: f32(L * 3),
			scH: f32(L * this.scHidden), scOut: f32(L * this.scDim),
		};

		try {
			const e = this.emb;
			// obs embedder (timm Mlp -> exact erf GELU)
			op.linearBiasRows(e.obs1w, e.obs1b, t.obsIn, t.obsH, this.obsHidden, NUM_KP * 32, L);
			op.geluErf(t.obsH, L * this.obsHidden);
			op.linearBiasRows(e.obs2w, e.obs2b, t.obsH, t.x, D, this.obsHidden, L);

			// cliffcam embedder (Linear -> SiLU -> Linear)
			op.linearBiasRows(e.cliff1w, e.cliff1b, t.cliffIn, t.tmp, D, 3, L);
			op.silu(t.tmp, L * D);
			op.linearBiasRows(e.cliff2w, e.cliff2b, t.tmp, t.n, D, D, L);
			op.add(t.x, t.n, L * D);

			// cam_angvel embedder (Linear -> SiLU -> Linear)
			op.linearBiasRows(e.ang1w, e.ang1b, t.angIn, t.tmp, D, 6, L);
			op.silu(t.tmp, L * D);
			op.linearBiasRows(e.ang2w, e.ang2b, t.tmp, t.n, D, D, L);
			op.add(t.x, t.n, L * D);

			// imgseq embedder (LayerNorm(eps=1e-5) -> Linear)
			op.layerNormAffine(t.imgIn, e.imgNw, e.imgNb, t.imgN, this.imgDim, L, EPS_NORM);
			op.linearBiasRows(e.imgW, e.imgB, t.imgN, t.n, D, this.imgDim, L);
			op.add(t.x, t.n, L * D);

			// 12 x EncoderRoPEBlock (note: MLP uses tanh-approx GELU!)
			for (const b of this.blocks) {
				op.layerNormAffine(t.x, b.n1w, b.n1b, t.n, D, L, EPS_BLOCK);
				op.linearBiasRows(b.qw, b.qb, t.n, t.q, D, D, L);
				op.linearBiasRows(b.kw, b.kb, t.n, t.k, D, D, L);
				op.linearBiasRows(b.vw, b.vb, t.n, t.v, D, D, L);
				op.ropePairs(t.q, t.cos, t.sin, HD, H, L);
				op.ropePairs(t.k, t.cos, t.sin, HD, H, L);
				op.attentionWindow(t.q, t.k, t.v, t.order, t.span, t.ao, H, HD, L);
				op.linearBiasRows(b.pw, b.pb, t.ao, t.tmp, D, D, L);
				op.gatedAdd(t.x, b.gateMsa, t.tmp, L * D, D, 0);

				op.layerNormAffine(t.x, b.n2w, b.n2b, t.n, D, L, EPS_BLOCK);
				op.linearBiasRows(b.fc1w, b.fc1b, t.n, t.mlp, M, D, L);
				op.gelu(t.mlp, L * M);
				op.linearBiasRows(b.fc2w, b.fc2b, t.mlp, t.tmp, D, M, L);
				op.gatedAdd(t.x, b.gateMlp, t.tmp, L * D, D, 0);
			}

			// Output heads (timm Mlp -> exact erf GELU)
			const h = this.headsW;
			op.linearBiasRows(h.fin1w, h.fin1b, t.x, t.finH, this.finHidden, D, L);
			op.geluErf(t.finH, L * this.finHidden);
			op.linearBiasRows(h.fin2w, h.fin2b, t.finH, t.finOut, this.outDim, this.finHidden, L);

			op.linearBiasRows(h.cam1w, h.cam1b, t.x, t.camH, this.camHidden, D, L);
			op.geluErf(t.camH, L * this.camHidden);
			op.linearBiasRows(h.cam2w, h.cam2b, t.camH, t.camOut, 3, this.camHidden, L);

			op.linearBiasRows(h.sc1w, h.sc1b, t.x, t.scH, this.scHidden, D, L);
			op.geluErf(t.scH, L * this.scHidden);
			op.linearBiasRows(h.sc2w, h.sc2b, t.scH, t.scOut, this.scDim, this.scHidden, L);

			submit();

			const predX = new Float32Array(t.finOut.buffer.readBytes(0, L * this.outDim * 4).buffer);
			const predCamRaw = new Float32Array(t.camOut.buffer.readBytes(0, L * 3 * 4).buffer);
			const staticConfLogits = new Float32Array(t.scOut.buffer.readBytes(0, L * this.scDim * 4).buffer);

			// avgbeta=True: average betas [126..136] across all L frames.
			for (let k = 126; k < 136; k++) {
				let sum = 0;
				for (let f = 0; f < L; f++) sum += predX[f * this.outDim + k];
				const mean = sum / L;
				for (let f = 0; f < L; f++) predX[f * this.outDim + k] = mean;
			}

			// Unnormalize pred_cam and clamp scale >= 0.25.
			const predCam = new Float32Array(L * 3);
			for (let f = 0; f < L; f++) {
				const s = predCamRaw[f * 3] * PRED_CAM_STD[0] + PRED_CAM_MEAN[0];
				predCam[f * 3] = Math.max(0.25, s);
				predCam[f * 3 + 1] = predCamRaw[f * 3 + 1] * PRED_CAM_STD[1] + PRED_CAM_MEAN[1];
				predCam[f * 3 + 2] = predCamRaw[f * 3 + 2] * PRED_CAM_STD[2] + PRED_CAM_MEAN[2];
			}
			return { predX, predCam, staticConfLogits };
		} finally {
			submit();
			disposeAll(t);
		}
	}
}
