// MiniMax H3 packed audio-video DiT (50-layer single-stream INT8 ConvRot +
// curve-compressed AdaLN + runtime F16 Turbo LoRA on unrotated activations).
// Exact port of ComfyUI comfy/ldm/minimax/model.py.

import { llm, f32 } from '/core/llm.js';
import * as op from '/core/ops.js';
import { submit, copy, breathe } from '/core/gpu.js';
import { FRAME_PER_TOKEN, FRAME_RESCALE, timeShiftSigma, DEFAULT_SHIFT_VIDEO, DEFAULT_SHIFT_AUDIO } from './sched.js';

export const DIT_DIM = 5376;
export const DIT_LAYERS = 50;
export const DIT_HEADS = 56;
export const DIT_HEAD_DIM = 128;
export const DIT_INNER = DIT_HEADS * DIT_HEAD_DIM; // 7168
export const DIT_FFN = 14336;
export const VIDEO_LATENT_DIM = 24;
export const VIDEO_PATCH_DIM = 96; // 24 * 1 * 2 * 2
export const AUDIO_LATENT_DIM = 32;
export const VISUAL_COND_TIMESTEP = 0.999;
export const AUDIO_COND_TIMESTEP = 1.0;
const EPS = 1e-5;
const ROT_DIM = 96;
const MOD_STRIDE = 6 * DIT_DIM; // 32256

function upload(arr) {
	const t = f32(arr.length);
	t.buffer.write(arr);
	return t;
}

function disposeObj(obj) {
	if (!obj) return;
	for (const v of Object.values(obj)) {
		if (!v) continue;
		if (typeof v.dispose === 'function') v.dispose();
		else if (Array.isArray(v)) for (const x of v) disposeObj(x);
		else if (typeof v === 'object') disposeObj(v);
	}
}

export function patchifyVideo(latent, tFull, hFull, wFull, c = VIDEO_LATENT_DIM) {
	const t = tFull, h = hFull >> 1, w = wFull >> 1;
	const out = new Float32Array(t * h * w * c * 4);
	let row = 0;
	for (let ti = 0; ti < t; ti++) {
		for (let hi = 0; hi < h; hi++) {
			for (let wi = 0; wi < w; wi++, row++) {
				const rOff = row * c * 4;
				for (let ci = 0; ci < c; ci++) {
					const base = ((ci * tFull + ti) * hFull + hi * 2) * wFull + wi * 2;
					const dst = rOff + ci * 4;
					out[dst] = latent[base];
					out[dst + 1] = latent[base + 1];
					out[dst + 2] = latent[base + wFull];
					out[dst + 3] = latent[base + wFull + 1];
				}
			}
		}
	}
	return out;
}

export function unpatchifyVideo(rows, t, h, w, c = VIDEO_LATENT_DIM) {
	const hFull = h * 2, wFull = w * 2;
	const out = new Float32Array(c * t * hFull * wFull);
	let row = 0;
	for (let ti = 0; ti < t; ti++) {
		for (let hi = 0; hi < h; hi++) {
			for (let wi = 0; wi < w; wi++, row++) {
				const rOff = row * c * 4;
				for (let ci = 0; ci < c; ci++) {
					const base = ((ci * t + ti) * hFull + hi * 2) * wFull + wi * 2;
					const src = rOff + ci * 4;
					out[base] = rows[src];
					out[base + 1] = rows[src + 1];
					out[base + wFull] = rows[src + 2];
					out[base + wFull + 1] = rows[src + 3];
				}
			}
		}
	}
	return out;
}

// [C=32, ch=2, T] -> [2*T, 32] channel-major (ch0 t0..T-1, ch1 t0..T-1).
export function packAudio(latent, audioT, c = AUDIO_LATENT_DIM) {
	const out = new Float32Array(2 * audioT * c);
	for (let ch = 0; ch < 2; ch++) {
		for (let t = 0; t < audioT; t++) {
			const dst = (ch * audioT + t) * c;
			for (let ci = 0; ci < c; ci++) {
				out[dst + ci] = latent[(ci * 2 + ch) * audioT + t];
			}
		}
	}
	return out;
}

// [2*T, 32] -> [C=32, ch=2, T].
export function unpackAudio(rows, audioT, c = AUDIO_LATENT_DIM) {
	const out = new Float32Array(c * 2 * audioT);
	for (let ch = 0; ch < 2; ch++) {
		for (let t = 0; t < audioT; t++) {
			const src = (ch * audioT + t) * c;
			for (let ci = 0; ci < c; ci++) {
				out[(ci * 2 + ch) * audioT + t] = rows[src + ci];
			}
		}
	}
	return out;
}

function axisFromSqrtArea(dim, patch, sqrtArea) {
	const ratio = dim / sqrtArea;
	const n = Math.floor(dim / patch);
	const out = new Float64Array(n);
	const start = (1.0 - ratio) * 0.5;
	const step = ratio / n;
	for (let i = 0; i < n; i++) out[i] = (i * step + start) * 32.0;
	return out;
}

function frameGrid(h, w) {
	const area = Math.sqrt(h * w);
	const ha = axisFromSqrtArea(h, 2, area);
	const wa = axisFromSqrtArea(w, 2, area);
	const hw = new Float64Array(ha.length * wa.length * 2);
	let p = 0;
	for (let i = 0; i < ha.length; i++) {
		for (let j = 0; j < wa.length; j++) {
			hw[p++] = ha[i];
			hw[p++] = wa[j];
		}
	}
	return { hw, rows: ha.length * wa.length, wLow: wa[0], wHigh: wa[wa.length - 1] };
}

function videoTSpans(n) {
	const out = new Float64Array(n);
	for (let k = 0; k < n; k++) out[k] = FRAME_RESCALE * FRAME_PER_TOKEN[k % 5];
	return out;
}

function videoTGrid(n, origin) {
	const spans = videoTSpans(n);
	const out = new Float64Array(n);
	let acc = origin;
	for (let k = 0; k < n; k++) {
		out[k] = acc;
		acc += spans[k];
	}
	return out;
}

function refTSpan(blk) {
	if (blk.kind === 'image') return 1.0;
	if (blk.kind === 'audio') return blk.refAudioT;
	if (blk.kind === 'video' || blk.kind === 'video_audio') {
		const spans = videoTSpans(blk.latentT);
		let sum = 0;
		for (let i = 0; i < spans.length; i++) sum += spans[i];
		return Math.max(blk.refAudioT || 0, sum);
	}
	return 0;
}

function pushAudioGrid(posList, cursor, t, wLow, wHigh) {
	const g = new Float64Array(t * 2 * 3);
	for (let i = 0; i < t; i++) {
		const r0 = i * 3;
		g[r0] = cursor + i; g[r0 + 1] = 0; g[r0 + 2] = wLow;
		const r1 = (t + i) * 3;
		g[r1] = cursor + i; g[r1 + 1] = 0; g[r1 + 2] = wHigh;
	}
	posList.push(g);
}

function pushVideoGrid(posList, vt, fg, cursor) {
	const tg = videoTGrid(vt, cursor);
	const g = new Float64Array(vt * fg.rows * 3);
	let o = 0;
	for (let ti = 0; ti < vt; ti++) {
		const tv = tg[ti];
		for (let r = 0; r < fg.rows; r++) {
			g[o++] = tv;
			g[o++] = fg.hw[r * 2];
			g[o++] = fg.hw[r * 2 + 1];
		}
	}
	posList.push(g);
}

export class PackedLayout {
	constructor(textLen, latentT, latentH, latentW, audioT, invFreq, keyframes = null, refs = null) {
		const fg = frameGrid(latentH, latentW);
		const segments = [];
		const posList = [];
		let row = 0;
		const addSeg = (kind, len) => {
			segments.push({ start: row, len, kind });
			row += len;
		};

		const textPos = new Float64Array(textLen * 3);
		for (let i = 0; i < textLen; i++) textPos[i * 3] = i;
		posList.push(textPos);
		addSeg('text', textLen);

		let cursor = textLen;
		for (const blk of refs ?? []) cursor += refTSpan(blk);

		if (keyframes) {
			for (const kf of keyframes) {
				const condT = cursor + FRAME_RESCALE * kf.resolvedFrameIndex;
				if (kf.latent) {
					const vt = kf.t ?? 1;
					const n = vt * fg.rows;
					pushVideoGrid(posList, vt, fg, condT);
					addSeg('cond', n);
				}
				if (kf.audioLatent) {
					const rt = kf.audioT;
					pushAudioGrid(posList, condT, rt, fg.wLow, fg.wHigh);
					addSeg('cond_audio', rt * 2);
				}
			}
		}

		if (refs) {
			cursor = textLen;
			for (const blk of refs) {
				if (blk.kind === 'image') {
					const rfg = frameGrid(blk.h, blk.w);
					const g = new Float64Array(rfg.rows * 3);
					for (let r = 0; r < rfg.rows; r++) {
						g[r * 3] = cursor;
						g[r * 3 + 1] = rfg.hw[r * 2];
						g[r * 3 + 2] = rfg.hw[r * 2 + 1];
					}
					posList.push(g);
					addSeg('ref_img', rfg.rows);
					cursor += 1.0;
				} else if (blk.kind === 'audio') {
					const rt = blk.refAudioT;
					if (rt > 0) {
						pushAudioGrid(posList, cursor, rt, fg.wLow, fg.wHigh);
						addSeg('ref_audio', rt * 2);
					}
					cursor += rt;
				}
			}
		}

		pushAudioGrid(posList, cursor, audioT, fg.wLow, fg.wHigh);
		addSeg('audio', audioT * 2);
		pushVideoGrid(posList, latentT, fg, cursor);
		addSeg('video', latentT * fg.rows);

		this.seqLen = row;
		this.segments = segments;
		this.signature = `${textLen}:${latentT}:${latentH}:${latentW}:${audioT}:${(keyframes?.length ?? 0)}:${(refs?.length ?? 0)}`;

		const halfRot = ROT_DIM / 2; // 48 = 3 * 16
		const cos = new Float32Array(row * halfRot);
		const sin = new Float32Array(row * halfRot);
		let s = 0;
		for (const g of posList) {
			const n = g.length / 3;
			for (let i = 0; i < n; i++, s++) {
				const pt = g[i * 3], ph = g[i * 3 + 1], pw = g[i * 3 + 2];
				const off = s * halfRot;
				for (let k = 0; k < 16; k++) {
					const iv = invFreq[k];
					const at = pt * iv, ah = ph * iv, aw = pw * iv;
					cos[off + k] = Math.cos(at);
					sin[off + k] = Math.sin(at);
					cos[off + 16 + k] = Math.cos(ah);
					sin[off + 16 + k] = Math.sin(ah);
					cos[off + 32 + k] = Math.cos(aw);
					sin[off + 32 + k] = Math.sin(aw);
				}
			}
		}
		this.ropeCos = upload(cos);
		this.ropeSin = upload(sin);
	}

	dispose() {
		this.ropeCos.dispose();
		this.ropeSin.dispose();
	}
}

function loadLoraAdapters(loraList) {
	const blockLoras = Array.from({ length: DIT_LAYERS }, () => ({ qkv: [], out: [], fc1: [], fc2: [] }));
	const refLoras = Array.from({ length: 2 }, () => ({ qkv: [], out: [], fc1: [], fc2: [] }));
	const targetMap = {
		'attn.qkv_proj': 'qkv',
		'attn.out_proj': 'out',
		'mlp.fc1': 'fc1',
		'mlp.fc2': 'fc2',
	};
	for (const entry of loraList) {
		const path = typeof entry === 'string' ? entry : entry.path;
		const strength = typeof entry === 'string' ? 1.0 : (entry.strength ?? 1.0);
		if (!path || strength === 0) continue;
		const m = llm.open(path);
		const loadSlot = (dst, prefix) => {
			const aKey = `${prefix}.lora_A.weight`;
			const bKey = `${prefix}.lora_B.weight`;
			if (!m.has(aKey) || !m.has(bKey)) return;
			const aShape = m.shape(aKey); // reversed: [inDim, rank]
			const rank = aShape[1];
			const alphaKey = `${prefix}.alpha`;
			const alpha = m.has(alphaKey) ? m.floats(alphaKey)[0] : rank;
			dst.push({
				a: m.upload(aKey, 'f16'),
				b: m.upload(bKey, 'f16'),
				rank,
				scale: (alpha / rank) * strength,
			});
		};
		for (let i = 0; i < DIT_LAYERS; i++) {
			for (const [sub, slot] of Object.entries(targetMap)) {
				loadSlot(blockLoras[i][slot], `diffusion_model.blocks.${i}.${sub}`);
			}
		}
		for (let i = 0; i < 2; i++) {
			for (const [sub, slot] of Object.entries(targetMap)) {
				loadSlot(refLoras[i][slot], `diffusion_model.token_refiner.blocks.${i}.${sub}`);
			}
		}
		m.close();
		llm.print(`  [minimax/lora] loaded ${path} (strength=${strength})`);
	}
	return { blockLoras, refLoras };
}

function applyLoraLinear(adapters, xUnrot, scratch, yTargets, inDim, seq, exactA = false) {
	if (!adapters || adapters.length === 0) return;
	for (const ad of adapters) {
		op.matmulF16(ad.a, xUnrot, scratch, ad.rank, inDim, seq, { exact: exactA });
		for (const tgt of yTargets) {
			op.matmulF16(ad.b, scratch, tgt.buf, tgt.out, ad.rank, seq, {
				rowOffset: tgt.rowOffset ?? 0,
				scale: ad.scale,
				accumulate: true,
			});
		}
	}
}

export class MiniMaxDiT {
	constructor(path) {
		this.path = path;
		this.blocks = [];
		this.refBlocks = [];
		this.lora = null;
		this.g = null;
		this.act = null;
		this.actSeq = 0;
		this.actM = 0;
		this.layout = null;
	}

	async load(loraList = []) {
		const t0 = llm.now();
		const m = llm.open(this.path);
		this.adalnTTable = m.floats('adaln_t_table'); // [1025, 8]
		this.adalnGrid = this.adalnTTable.length / 8;
		this.invFreq = m.floats('rope.inv_freq'); // [16]

		this.g = {
			videoProjW: m.upload('video_patch_proj.weight', 'f32'),
			videoProjB: m.upload('video_patch_proj.bias', 'f32'),
			audioProjW: m.upload('audio_patch_proj.weight', 'f32'),
			audioProjB: m.upload('audio_patch_proj.bias', 'f32'),
			condProjW: m.upload('condition_proj.weight', 'f16'),
			condProjB: m.upload('condition_proj.bias', 'f32'),
			refFinalNorm: m.upload('token_refiner.final_norm.weight', 'f32'),
			finalNorm: m.upload('final_layer.norm.weight', 'f32'),
			finalAdalnW: m.upload('final_layer.adaln_proj.linear.weight', 'f16'),
			finalAdalnB: m.upload('final_layer.adaln_proj.linear.bias', 'f32'),
			videoOutW: m.upload('final_layer.video_out.weight', 'f32'),
			videoOutB: m.upload('final_layer.video_out.bias', 'f32'),
			audioOutW: m.upload('final_layer.audio_out.weight', 'f32'),
			audioOutB: m.upload('final_layer.audio_out.bias', 'f32'),
		};

		this.refBlocks = [];
		for (let i = 0; i < 2; i++) {
			const p = `token_refiner.blocks.${i}.`;
			this.refBlocks.push({
				norm1: m.upload(`${p}norm1.weight`, 'f32'),
				norm2: m.upload(`${p}norm2.weight`, 'f32'),
				qNorm: m.upload(`${p}attn.q_norm.weight`, 'f32'),
				kNorm: m.upload(`${p}attn.k_norm.weight`, 'f32'),
				qkvW: m.upload(`${p}attn.qkv_proj.weight`, 'f16'),
				outW: m.upload(`${p}attn.out_proj.weight`, 'f16'),
				fc1W: m.upload(`${p}mlp.fc1.weight`, 'f16'),
				fc2W: m.upload(`${p}mlp.fc2.weight`, 'f16'),
			});
		}

		this.blocks = [];
		for (let i = 0; i < DIT_LAYERS; i++) {
			const p = `blocks.${i}.`;
			this.blocks.push({
				norm1: m.upload(`${p}norm1.weight`, 'f32'),
				norm2: m.upload(`${p}norm2.weight`, 'f32'),
				qNorm: m.upload(`${p}attn.q_norm.weight`, 'f32'),
				kNorm: m.upload(`${p}attn.k_norm.weight`, 'f32'),
				adalnW: m.upload(`${p}adaln_proj.linear.weight`, 'f16'),
				adalnB: m.upload(`${p}adaln_proj.linear.bias`, 'f32'),
				qkvW: m.upload(`${p}attn.qkv_proj.weight`, 'raw'),
				qkvS: m.upload(`${p}attn.qkv_proj.weight_scale`, 'f32'),
				outW: m.upload(`${p}attn.out_proj.weight`, 'raw'),
				outS: m.upload(`${p}attn.out_proj.weight_scale`, 'f32'),
				fc1W: m.upload(`${p}mlp.fc1.weight`, 'raw'),
				fc1S: m.upload(`${p}mlp.fc1.weight_scale`, 'f32'),
				fc2W: m.upload(`${p}mlp.fc2.weight`, 'raw'),
				fc2S: m.upload(`${p}mlp.fc2.weight_scale`, 'f32'),
			});
			if ((i + 1) % 5 === 0) await breathe(true);
		}
		m.close();

		this.lora = loraList.length > 0 ? loadLoraAdapters(loraList) : null;
		this.maxLoraRank = 384;
		if (this.lora) {
			for (const b of this.lora.blockLoras) {
				for (const slot of ['qkv', 'out', 'fc1', 'fc2']) {
					for (const ad of b[slot]) if (ad.rank > this.maxLoraRank) this.maxLoraRank = ad.rank;
				}
			}
		}
		llm.print(`  [minimax/dit] loaded ${DIT_LAYERS} blocks${this.lora ? ' + LoRA' : ''} in ${llm.since(t0)}`);
	}

	// Run condition_proj + 2-layer token_refiner (no RoPE) once per prompt.
	async preprocessText(textStatesGpu, textDim, textLen) {
		if (textDim === DIT_DIM) return textStatesGpu;
		const D = DIT_DIM, H = DIT_HEADS, hd = DIT_HEAD_DIM, I = DIT_INNER, F = DIT_FFN;
		const h = f32(textLen * D);
		const x = f32(textLen * D);
		const q = f32(textLen * I);
		const k = f32(textLen * I);
		const v = f32(textLen * I);
		const qt = f32(textLen * I);
		const kt = f32(textLen * I);
		const vt = f32(textLen * I);
		const attnOut = f32(textLen * I);
		const outBuf = f32(textLen * D);
		const gate = f32(textLen * F);
		const val = f32(textLen * F);
		const loraTmp = this.lora ? f32(textLen * this.maxLoraRank) : null;
		try {
			op.matmulF16(this.g.condProjW, textStatesGpu, h, D, textDim, textLen, { bias: this.g.condProjB });
			for (let i = 0; i < 2; i++) {
				const b = this.refBlocks[i];
				const lr = this.lora ? this.lora.refLoras[i] : null;
				op.rmsNorm(h, b.norm1, x, D, textLen, EPS);
				op.matmulF16(b.qkvW, x, q, I, D, textLen, { rowOffset: 0, independent: true });
				op.matmulF16(b.qkvW, x, k, I, D, textLen, { rowOffset: I, independent: true });
				op.matmulF16(b.qkvW, x, v, I, D, textLen, { rowOffset: 2 * I });
				if (lr) {
					applyLoraLinear(lr.qkv, x, loraTmp, [
						{ buf: q, out: I, rowOffset: 0 },
						{ buf: k, out: I, rowOffset: I },
						{ buf: v, out: I, rowOffset: 2 * I },
					], D, textLen);
				}
				op.headNormSmall(q, b.qNorm, H, hd, textLen, EPS, true);
				op.headNormSmall(k, b.kNorm, H, hd, textLen, EPS);
				op.transposeHeads(q, qt, textLen, H, hd, 0, true);
				op.transposeHeads(k, kt, textLen, H, hd, 0, true);
				op.transposeHeads(v, vt, textLen, H, hd, 0);
				op.flashAttention(qt, kt, vt, attnOut, H, textLen, hd);
				op.matmulF16(b.outW, attnOut, outBuf, D, I, textLen);
				if (lr) applyLoraLinear(lr.out, attnOut, loraTmp, [{ buf: outBuf, out: D }], I, textLen);
				op.add(h, outBuf, textLen * D);

				op.rmsNorm(h, b.norm2, x, D, textLen, EPS);
				op.matmulF16(b.fc1W, x, gate, F, D, textLen, { rowOffset: 0, independent: true });
				op.matmulF16(b.fc1W, x, val, F, D, textLen, { rowOffset: F });
				if (lr) {
					applyLoraLinear(lr.fc1, x, loraTmp, [
						{ buf: gate, out: F, rowOffset: 0 },
						{ buf: val, out: F, rowOffset: F },
					], D, textLen);
				}
				op.siluMul(gate, val, textLen * F);
				op.matmulF16(b.fc2W, gate, outBuf, D, F, textLen);
				if (lr) applyLoraLinear(lr.fc2, gate, loraTmp, [{ buf: outBuf, out: D }], F, textLen, true);
				op.add(h, outBuf, textLen * D);
			}
			const out = f32(textLen * D);
			op.rmsNorm(h, this.g.refFinalNorm, out, D, textLen, EPS);
			submit();
			return out;
		} finally {
			submit();
			for (const t of [h, x, q, k, v, qt, kt, vt, attnOut, outBuf, gate, val, loraTmp]) if (t) t.dispose();
		}
	}

	ensureAct(seq, M) {
		if (this.act && this.actSeq >= seq && this.actM >= M) return this.act;
		if (this.act) {
			submit();
			disposeObj(this.act);
		}
		const D = DIT_DIM, I = DIT_INNER, F = DIT_FFN;
		this.act = {
			h: f32(seq * D),
			x: f32(seq * D),
			xMod: f32(seq * D),
			xRot: f32(seq * I), // >= seq * D
			q: f32(seq * I),
			k: f32(seq * I),
			v: f32(seq * I),
			qt: f32(seq * I),
			kt: f32(seq * I),
			vt: f32(seq * I),
			attnOut: f32(seq * I),
			outBuf: f32(seq * D),
			gate: f32(seq * F),
			val: f32(seq * F),
			ffnRot: f32(seq * F),
			modBuf: f32(M * 3 * MOD_STRIDE),
			tEmb: f32(M * 8),
			loraTmp: this.lora ? f32(seq * this.maxLoraRank) : null,
		};
		this.actSeq = seq;
		this.actM = M;
		return this.act;
	}

	releaseWork() {
		submit();
		if (this.act) {
			disposeObj(this.act);
			this.act = null;
			this.actSeq = 0;
			this.actM = 0;
		}
		if (this.layout) {
			this.layout.dispose();
			this.layout = null;
		}
	}

	interpAdaln(uniqueT) {
		const G = this.adalnGrid;
		const tbl = this.adalnTTable;
		const out = new Float32Array(uniqueT.length * 8);
		for (let i = 0; i < uniqueT.length; i++) {
			const tv = Math.min(1.0, Math.max(0.0, uniqueT[i]));
			const pos = tv * (G - 1);
			const i0 = Math.min(G - 2, Math.floor(pos));
			const frac = pos - i0;
			const o0 = i0 * 8, o1 = (i0 + 1) * 8, od = i * 8;
			for (let d = 0; d < 8; d++) out[od + d] = tbl[o0 + d] + (tbl[o1 + d] - tbl[o0 + d]) * frac;
		}
		return out;
	}

	// One forward step in ModelSamplingAV carried coordinates.
	// Returns { videoVel: Float32Array [24, T, H, W], audioVel: Float32Array [32, 2, audioT] }.
	async forward(videoX, audioCarried, refinedTextGpu, textLen, textTags, latentT, latentH, latentW, audioT, sigmaV, opts = {}) {
		const shiftV = opts.shiftVideo ?? DEFAULT_SHIFT_VIDEO;
		const shiftA = opts.shiftAudio ?? DEFAULT_SHIFT_AUDIO;
		const audioScale = opts.audioScale ?? (shiftV / shiftA);
		const keyframes = opts.keyframes ?? null;
		const refs = opts.refs ?? null;
		const seed = opts.seed ?? 0;
		const visAug = opts.visualCondNoiseAug ?? VISUAL_COND_TIMESTEP;
		const audAug = opts.audioCondNoiseAug ?? AUDIO_COND_TIMESTEP;

		const sigmaVClamped = Math.max(sigmaV, 1e-6);
		const sigmaA = timeShiftSigma(sigmaVClamped, shiftV, shiftA);
		const carry = audioScale !== 1.0 ? (sigmaA / sigmaVClamped) : 1.0;

		const audioTrue = new Float32Array(audioCarried.length);
		if (carry !== 1.0) {
			for (let i = 0; i < audioCarried.length; i++) audioTrue[i] = audioCarried[i] * carry;
		} else {
			audioTrue.set(audioCarried);
		}

		const sig = `${textLen}:${latentT}:${latentH}:${latentW}:${audioT}:${(keyframes?.length ?? 0)}:${(refs?.length ?? 0)}`;
		if (!this.layout || this.layout.signature !== sig) {
			if (this.layout) this.layout.dispose();
			this.layout = new PackedLayout(textLen, latentT, latentH, latentW, audioT, this.invFreq, keyframes, refs);
		}
		const layout = this.layout;
		const S = layout.seqLen;
		const D = DIT_DIM, H = DIT_HEADS, hd = DIT_HEAD_DIM, I = DIT_INNER, F = DIT_FFN;

		const tV = 1.0 - sigmaVClamped;
		const tA = 1.0 - sigmaA;
		const segT = {
			text: tV, video: tV, audio: tA,
			cond: Math.max(tV, visAug), ref_img: Math.max(tV, visAug),
			cond_audio: Math.max(tA, audAug), ref_audio: Math.max(tA, audAug),
		};
		const uniqueSet = new Set([tV, tA]);
		for (const seg of layout.segments) uniqueSet.add(segT[seg.kind]);
		const uniqueT = Array.from(uniqueSet).sort((a, b) => a - b);
		const tRow = new Map();
		uniqueT.forEach((v, i) => tRow.set(v, i));
		const M = uniqueT.length;

		const segTag = { text: 1, video: 0, audio: 2, cond: 0, ref_img: 0, cond_audio: 2, ref_audio: 2 };
		const modSegments = [];
		for (const seg of layout.segments) {
			const rowBase = tRow.get(segT[seg.kind]) * 3;
			if (seg.kind === 'text' && textTags) {
				let runStart = 0;
				for (let i = 1; i <= seg.len; i++) {
					if (i === seg.len || textTags[i] !== textTags[runStart]) {
						modSegments.push({ start: seg.start + runStart, len: i - runStart, modRow: rowBase + textTags[runStart] });
						runStart = i;
					}
				}
			} else {
				modSegments.push({ start: seg.start, len: seg.len, modRow: rowBase + segTag[seg.kind] });
			}
		}

		const a = this.ensureAct(S, M);
		const tEmbCpu = this.interpAdaln(uniqueT);
		a.tEmb.buffer.write(tEmbCpu);

		// Pack condition + target video and audio rows in segment order.
		const condVidRows = [];
		const condAudRows = [];
		if (keyframes) {
			for (const kf of keyframes) {
				if (kf.latent) {
					const r = patchifyVideo(kf.latent, kf.t ?? 1, latentH, latentW);
					if (visAug < 1.0) {
						const noise = llm.randomNormal(r.length, seed);
						for (let i = 0; i < r.length; i++) r[i] = visAug * r[i] + (1.0 - visAug) * noise[i];
					}
					condVidRows.push(r);
				}
				if (kf.audioLatent) {
					const r = packAudio(kf.audioLatent, kf.audioT);
					if (audAug < 1.0) {
						const noise = llm.randomNormal(r.length, seed + 1);
						for (let i = 0; i < r.length; i++) r[i] = audAug * r[i] + (1.0 - audAug) * noise[i];
					}
					condAudRows.push(r);
				}
			}
		}
		if (refs) {
			for (const blk of refs) {
				if (blk.kind === 'image' && blk.latent) {
					const r = patchifyVideo(blk.latent, 1, blk.h, blk.w);
					if (visAug < 1.0) {
						const noise = llm.randomNormal(r.length, seed);
						for (let i = 0; i < r.length; i++) r[i] = visAug * r[i] + (1.0 - visAug) * noise[i];
					}
					condVidRows.push(r);
				} else if (blk.kind === 'audio' && blk.audioLatent) {
					condAudRows.push(packAudio(blk.audioLatent, blk.refAudioT));
				}
			}
		}

		const targetVidRows = patchifyVideo(videoX, latentT, latentH, latentW);
		const targetAudRows = packAudio(audioTrue, audioT);
		const totalVidRows = targetVidRows.length / VIDEO_PATCH_DIM + condVidRows.reduce((s, r) => s + r.length / VIDEO_PATCH_DIM, 0);
		const totalAudRows = targetAudRows.length / AUDIO_LATENT_DIM + condAudRows.reduce((s, r) => s + r.length / AUDIO_LATENT_DIM, 0);
		const allVid = new Float32Array(totalVidRows * VIDEO_PATCH_DIM);
		let vp = 0;
		for (const r of condVidRows) { allVid.set(r, vp); vp += r.length; }
		allVid.set(targetVidRows, vp);
		const allAud = new Float32Array(totalAudRows * AUDIO_LATENT_DIM);
		let ap = 0;
		for (const r of condAudRows) { allAud.set(r, ap); ap += r.length; }
		allAud.set(targetAudRows, ap);

		const vidInT = upload(allVid);
		const vidEmbT = f32(totalVidRows * D);
		const audInT = upload(allAud);
		const audEmbT = f32(totalAudRows * D);
		let vOutT = null, aOutT = null;
		try {
			op.linearBiasRows(this.g.videoProjW, this.g.videoProjB, vidInT, vidEmbT, D, VIDEO_PATCH_DIM, totalVidRows);
			op.linearBiasRows(this.g.audioProjW, this.g.audioProjB, audInT, audEmbT, D, AUDIO_LATENT_DIM, totalAudRows);

			let vOff = 0, aOff = 0;
			let vidSeg = null, audSeg = null;
			for (const seg of layout.segments) {
				const bytes = seg.len * D * 4;
				if (seg.kind === 'text') {
					copy(refinedTextGpu, a.h, bytes, 0, seg.start * D * 4);
				} else if (seg.kind === 'cond' || seg.kind === 'ref_img' || seg.kind === 'video') {
					copy(vidEmbT, a.h, bytes, vOff * D * 4, seg.start * D * 4);
					vOff += seg.len;
					if (seg.kind === 'video') vidSeg = seg;
				} else {
					copy(audEmbT, a.h, bytes, aOff * D * 4, seg.start * D * 4);
					aOff += seg.len;
					if (seg.kind === 'audio') audSeg = seg;
				}
			}

			// 50 packed AV transformer blocks
			for (let i = 0; i < DIT_LAYERS; i++) {
				const b = this.blocks[i];
				const lr = this.lora ? this.lora.blockLoras[i] : null;
				op.matmulF16(b.adalnW, a.tEmb, a.modBuf, 3 * MOD_STRIDE, 8, M, { bias: b.adalnB, exact: true });

				op.rmsNorm(a.h, b.norm1, a.x, D, S, EPS);
				for (const seg of modSegments) {
					const base = seg.modRow * MOD_STRIDE;
					op.adalnSegModulate(a.x, a.modBuf, a.xMod, seg.start, seg.len, D, base, base + D);
				}
				op.convrot256(a.xMod, a.xRot, S * (D / 256));
				op.matmulInt8Rowwise(b.qkvW, b.qkvS, a.xRot, a.q, I, D, S, 0, true);
				op.matmulInt8Rowwise(b.qkvW, b.qkvS, a.xRot, a.k, I, D, S, I, true);
				op.matmulInt8Rowwise(b.qkvW, b.qkvS, a.xRot, a.v, I, D, S, 2 * I, false);
				if (lr) {
					// CRITICAL: LoRA reads unrotated xMod (before convrot256).
					applyLoraLinear(lr.qkv, a.xMod, a.loraTmp, [
						{ buf: a.q, out: I, rowOffset: 0 },
						{ buf: a.k, out: I, rowOffset: I },
						{ buf: a.v, out: I, rowOffset: 2 * I },
					], D, S);
				}
				op.headNormSmall(a.q, b.qNorm, H, hd, S, EPS, true);
				op.headNormSmall(a.k, b.kNorm, H, hd, S, EPS);
				op.ropePartial(a.q, layout.ropeCos, layout.ropeSin, hd, ROT_DIM, H, S, true);
				op.ropePartial(a.k, layout.ropeCos, layout.ropeSin, hd, ROT_DIM, H, S);
				op.transposeHeads(a.q, a.qt, S, H, hd, 0, true);
				op.transposeHeads(a.k, a.kt, S, H, hd, 0, true);
				op.transposeHeads(a.v, a.vt, S, H, hd, 0);
				op.flashAttention(a.qt, a.kt, a.vt, a.attnOut, H, S, hd);
				op.convrot256(a.attnOut, a.xRot, S * (I / 256));
				op.matmulInt8Rowwise(b.outW, b.outS, a.xRot, a.outBuf, D, I, S);
				if (lr) applyLoraLinear(lr.out, a.attnOut, a.loraTmp, [{ buf: a.outBuf, out: D }], I, S);
				for (const seg of modSegments) {
					op.adalnSegGate(a.outBuf, a.modBuf, a.h, seg.start, seg.len, D, seg.modRow * MOD_STRIDE + 2 * D);
				}

				op.rmsNorm(a.h, b.norm2, a.x, D, S, EPS);
				for (const seg of modSegments) {
					const base = seg.modRow * MOD_STRIDE + 3 * D;
					op.adalnSegModulate(a.x, a.modBuf, a.xMod, seg.start, seg.len, D, base, base + D);
				}
				op.convrot256(a.xMod, a.xRot, S * (D / 256));
				op.matmulInt8Rowwise(b.fc1W, b.fc1S, a.xRot, a.gate, F, D, S, 0, true);
				op.matmulInt8Rowwise(b.fc1W, b.fc1S, a.xRot, a.val, F, D, S, F, false);
				if (lr) {
					applyLoraLinear(lr.fc1, a.xMod, a.loraTmp, [
						{ buf: a.gate, out: F, rowOffset: 0 },
						{ buf: a.val, out: F, rowOffset: F },
					], D, S);
				}
				op.siluMul(a.gate, a.val, S * F);
				op.convrot256(a.gate, a.ffnRot, S * (F / 256));
				op.matmulInt8Rowwise(b.fc2W, b.fc2S, a.ffnRot, a.outBuf, D, F, S);
				if (lr) applyLoraLinear(lr.fc2, a.gate, a.loraTmp, [{ buf: a.outBuf, out: D }], F, S, true);
				for (const seg of modSegments) {
					op.adalnSegGate(a.outBuf, a.modBuf, a.h, seg.start, seg.len, D, seg.modRow * MOD_STRIDE + 5 * D);
				}
				if ((i + 1) % 5 === 0) await breathe(true);
			}

			// FinalLayer: norm -> shift/scale (no SiLU) -> video_out / audio_out
			op.matmulF16(this.g.finalAdalnW, a.tEmb, a.modBuf, 2 * D, 8, M, { bias: this.g.finalAdalnB, exact: true });
			op.rmsNorm(a.h, this.g.finalNorm, a.x, D, S, EPS);
			const tvBase = tRow.get(tV) * 2 * D;
			const taBase = tRow.get(tA) * 2 * D;
			op.adalnSegModulate(a.x, a.modBuf, a.xMod, vidSeg.start, vidSeg.len, D, tvBase, tvBase + D);
			op.adalnSegModulate(a.x, a.modBuf, a.xMod, audSeg.start, audSeg.len, D, taBase, taBase + D);
			copy(a.xMod, a.outBuf, vidSeg.len * D * 4, vidSeg.start * D * 4, 0);
			vOutT = f32(vidSeg.len * VIDEO_PATCH_DIM);
			op.linearBiasRows(this.g.videoOutW, this.g.videoOutB, a.outBuf, vOutT, VIDEO_PATCH_DIM, D, vidSeg.len);
			copy(a.xMod, a.outBuf, audSeg.len * D * 4, audSeg.start * D * 4, 0);
			aOutT = f32(audSeg.len * AUDIO_LATENT_DIM);
			op.linearBiasRows(this.g.audioOutW, this.g.audioOutB, a.outBuf, aOutT, AUDIO_LATENT_DIM, D, audSeg.len);
			submit();

			const vb = vOutT.buffer.readBytes();
			const vRows = new Float32Array(vb.buffer, vb.byteOffset, vidSeg.len * VIDEO_PATCH_DIM);
			const ab = aOutT.buffer.readBytes();
			const aRows = new Float32Array(ab.buffer, ab.byteOffset, audSeg.len * AUDIO_LATENT_DIM);

			const videoVel = unpatchifyVideo(vRows, latentT, latentH >> 1, latentW >> 1);
			for (let i = 0; i < videoVel.length; i++) videoVel[i] = -videoVel[i];
			const audioRaw = unpackAudio(aRows, audioT);
			const audioVel = new Float32Array(audioRaw.length);
			if (audioScale !== 1.0) {
				const k1 = 1.0 - audioScale;
				const k2 = 1.0 + (audioScale - 1.0) * sigmaA;
				for (let i = 0; i < audioRaw.length; i++) {
					audioVel[i] = k1 * audioTrue[i] + k2 * (-audioRaw[i]);
				}
			} else {
				for (let i = 0; i < audioRaw.length; i++) audioVel[i] = -audioRaw[i];
			}
			return { videoVel, audioVel };
		} finally {
			submit();
			vidInT.dispose(); vidEmbT.dispose();
			audInT.dispose(); audEmbT.dispose();
			if (vOutT) vOutT.dispose();
			if (aOutT) aOutT.dispose();
		}
	}

	dispose() {
		this.releaseWork();
		if (this.g) disposeObj(this.g);
		for (const b of this.refBlocks) disposeObj(b);
		for (const b of this.blocks) disposeObj(b);
		if (this.lora) disposeObj(this.lora);
		this.g = null;
		this.refBlocks = [];
		this.blocks = [];
		this.lora = null;
	}
}
