// MiniMax H3 Video VAE: ViT3DDecoder (INT8 ConvRot, 36 layers, spatial tiling
// + temporal chunking) and single-frame EncoderFCN3D (causal 3D CNN reduced to
// reflect-padded 2D conv taking temporal tap kt - 1).
// Exact port of ComfyUI comfy/ldm/minimax/vae.py.

import { llm, f32, GGML, Tensor } from '/core/llm.js';
import * as op from '/core/ops.js';
import { submit, copy, breathe } from '/core/gpu.js';

const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];
const VAE_RATIO = 16;
const VAE_RATIO_T = 4;
const CLIP_LENGTH = 17;
const TOKEN_DROP = 3;
const FRAME_PRE_PADDING = (VAE_RATIO_T - (CLIP_LENGTH % VAE_RATIO_T)) % VAE_RATIO_T; // 3
const TOKENS_CHUNK_SIZE = Math.ceil(CLIP_LENGTH / VAE_RATIO_T); // 5
const TOKEN_OVERLAP = (TOKENS_CHUNK_SIZE - (TOKEN_DROP % TOKENS_CHUNK_SIZE)) % TOKENS_CHUNK_SIZE; // 2
const FRAME_OVERLAP = Math.max(TOKEN_OVERLAP * VAE_RATIO_T - FRAME_PRE_PADDING, 0); // 5
const TILE_SIZE = 256;
const TILE_OVERLAP_MIN = 64;

const VIT = {
	dim: 2048,
	heads: 32,
	headDim: 64,
	ffn: 8192,
	layers: 36,
	patchT: 4,
	patchH: 16,
	patchW: 16,
	inC: 24,
	outC: 3,
	regs: 4,
	eps: 1e-5,
	ropeTheta: 100.0,
	rotDim: 48,
};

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
		else if (typeof v === 'object') disposeObj(v);
	}
}

function splitTiles(inputLen) {
	if (TILE_SIZE >= inputLen) return { idx: [0], len: [inputLen], overlaps: [] };
	let N = Math.ceil(inputLen / TILE_SIZE);
	let overlaps, remaining;
	while (true) {
		overlaps = new Array(N - 1).fill(TILE_OVERLAP_MIN);
		remaining = TILE_SIZE * N - overlaps.reduce((a, b) => a + b, 0) - inputLen;
		if (remaining < 0) N++;
		else break;
	}
	const units = Math.floor(remaining / VAE_RATIO);
	for (let i = 0; i < units; i++) overlaps[i % (N - 1)] += VAE_RATIO;
	const idx = [0];
	for (let i = 0; i < N - 1; i++) idx.push(idx[idx.length - 1] + TILE_SIZE - overlaps[i]);
	return { idx, len: new Array(N).fill(TILE_SIZE), overlaps };
}

function decodeTemporalChunks(zLen) {
	let pseudo = zLen + TOKEN_DROP;
	let padTokens = (TOKENS_CHUNK_SIZE - (pseudo % TOKENS_CHUNK_SIZE)) % TOKENS_CHUNK_SIZE;
	pseudo += padTokens;
	let numChunks = Math.floor(pseudo / TOKENS_CHUNK_SIZE) - (TOKEN_DROP > 0 ? 1 : 0);
	if (numChunks < 1) {
		padTokens += TOKENS_CHUNK_SIZE;
		numChunks += 1;
	}
	return { padTokens, numChunks };
}

function decodeTemporalPadFrames(zLen, padTokens) {
	if (padTokens <= 0) return 0;
	const intraTail = CLIP_LENGTH % VAE_RATIO_T;
	if (intraTail === 0) return padTokens * VAE_RATIO_T;
	const before = zLen - padTokens;
	let total = 0;
	for (let k = 0; k < padTokens; k++) {
		total += ((before + k) % TOKENS_CHUNK_SIZE === 0) ? intraTail : VAE_RATIO_T;
	}
	return total;
}

function decodeTemporalFramePlan(zLen, numChunks, padTokens) {
	const chunkDec = TOKENS_CHUNK_SIZE * VAE_RATIO_T;
	const splitCount = (TOKEN_DROP > 0 ? 1 : 0) + 1;
	let total = 0, finalOv = 0;
	for (let i = 0; i < numChunks; i++) {
		const tStart = i * TOKENS_CHUNK_SIZE;
		const tEnd = tStart + TOKENS_CHUNK_SIZE + TOKEN_OVERLAP;
		const clipTokenLen = Math.max(0, Math.min(tEnd, zLen) - Math.min(tStart, zLen));
		const clipFrameLen = clipTokenLen * VAE_RATIO_T;
		for (let j = 0; j < splitCount; j++) {
			const fStart = j * chunkDec;
			const fEnd = Math.min(fStart + chunkDec, clipFrameLen);
			const cf = Math.max(0, fEnd - fStart - FRAME_PRE_PADDING);
			if (j === 0) total += cf;
			else finalOv = cf;
		}
	}
	return total + finalOv - decodeTemporalPadFrames(zLen, padTokens);
}

// Blend along axis dim (0 = T, 1 = H, 2 = W) for flat [C, T, H, W] buffers.
function blend4D(a, aT, aH, aW, b, bT, bH, bW, C, extent, axis) {
	const aDim = axis === 0 ? aT : (axis === 1 ? aH : aW);
	const bDim = axis === 0 ? bT : (axis === 1 ? bH : bW);
	const ov = Math.min(aDim, bDim, extent);
	const oT = axis === 0 ? bT : aT;
	const oH = axis === 1 ? bH : aH;
	const oW = axis === 2 ? bW : aW;
	const out = new Float32Array(C * oT * oH * oW);
	for (let c = 0; c < C; c++) {
		for (let t = 0; t < oT; t++) {
			for (let h = 0; h < oH; h++) {
				for (let w = 0; w < oW; w++) {
					const coord = axis === 0 ? t : (axis === 1 ? h : w);
					const bIdx = ((c * bT + t) * bH + h) * bW + w;
					let v = b[bIdx];
					if (coord < ov) {
						const wb = coord / ov;
						const wa = 1.0 - wb;
						const at = axis === 0 ? (aT - ov + t) : t;
						const ah = axis === 1 ? (aH - ov + h) : h;
						const aw = axis === 2 ? (aW - ov + w) : w;
						const aIdx = ((c * aT + at) * aH + ah) * aW + aw;
						v = a[aIdx] * wa + v * wb;
					}
					out[((c * oT + t) * oH + h) * oW + w] = v;
				}
			}
		}
	}
	return { data: out, T: oT, H: oH, W: oW };
}

function slice4D(src, sT, sH, sW, C, t0, t1, h0, h1, w0, w1) {
	const dT = t1 - t0, dH = h1 - h0, dW = w1 - w0;
	const out = new Float32Array(C * dT * dH * dW);
	for (let c = 0; c < C; c++) {
		for (let t = 0; t < dT; t++) {
			for (let h = 0; h < dH; h++) {
				const sOff = ((c * sT + (t0 + t)) * sH + (h0 + h)) * sW + w0;
				const dOff = ((c * dT + t) * dH + h) * dW;
				out.set(src.subarray(sOff, sOff + dW), dOff);
			}
		}
	}
	return { data: out, T: dT, H: dH, W: dW };
}

function buildVitRope(t, h, w) {
	const nPatches = t * h * w;
	const seq = nPatches + 1 + VIT.regs;
	const halfRot = VIT.rotDim / 2; // 24 = 8 * 3
	const inv = new Float32Array(8);
	for (let k = 0; k < 8; k++) inv[k] = 1.0 / Math.pow(VIT.ropeTheta, k / 8);
	const cT = new Float32Array(t);
	const cH = new Float32Array(h);
	const cW = new Float32Array(w);
	for (let i = 0; i < t; i++) cT[i] = ((i + 0.5) / t) * 2.0 - 1.0;
	for (let i = 0; i < h; i++) cH[i] = ((i + 0.5) / h) * 2.0 - 1.0;
	for (let i = 0; i < w; i++) cW[i] = ((i + 0.5) / w) * 2.0 - 1.0;
	const cos = new Float32Array(seq * halfRot);
	const sin = new Float32Array(seq * halfRot);
	const twoPi = 2.0 * Math.PI;
	let row = 0;
	for (let ti = 0; ti < t; ti++) {
		for (let hi = 0; hi < h; hi++) {
			for (let wi = 0; wi < w; wi++, row++) {
				const off = row * halfRot;
				for (let k = 0; k < 8; k++) {
					const at = twoPi * cT[ti] * inv[k];
					const ah = twoPi * cH[hi] * inv[k];
					const aw = twoPi * cW[wi] * inv[k];
					cos[off + k] = Math.cos(at);
					sin[off + k] = Math.sin(at);
					cos[off + 8 + k] = Math.cos(ah);
					sin[off + 8 + k] = Math.sin(ah);
					cos[off + 16 + k] = Math.cos(aw);
					sin[off + 16 + k] = Math.sin(aw);
				}
			}
		}
	}
	// Suffix tokens (register + zero token) have coord (0, 0, 0) => cos=1, sin=0.
	for (; row < seq; row++) {
		const off = row * halfRot;
		for (let k = 0; k < halfRot; k++) cos[off + k] = 1.0;
	}
	return { cos: upload(cos), sin: upload(sin) };
}

function loadVitWeights(m) {
	const ones64 = new Float32Array(VIT.headDim);
	ones64.fill(1.0);
	const regToks = m.floats('decoder.register_tokens'); // [1, 4, 2048]
	const suffix = new Float32Array((1 + VIT.regs) * VIT.dim);
	suffix.set(regToks.subarray(0, VIT.regs * VIT.dim), 0);
	const g = {
		pqcW: m.upload('post_quant_conv.weight', 'f32'),
		pqcB: m.upload('post_quant_conv.bias', 'f32'),
		xEmbW: m.upload('decoder.x_embedder.weight', 'f32'),
		xEmbB: m.upload('decoder.x_embedder.bias', 'f32'),
		suffix: upload(suffix),
		normOutW: m.upload('decoder.norm_out.weight', 'f32'),
		normOutB: m.upload('decoder.norm_out.bias', 'f32'),
		projOutW: m.upload('decoder.proj_out.weight', 'f32'),
		projOutB: m.upload('decoder.proj_out.bias', 'f32'),
		ones64: upload(ones64),
	};
	const blocks = [];
	for (let i = 0; i < VIT.layers; i++) {
		const p = `decoder.transformer_blocks.${i}.`;
		const w1b = m.floats(`${p}ff.w1.bias`);
		blocks.push({
			norm1: m.upload(`${p}norm1.weight`, 'f32'),
			norm2: m.upload(`${p}norm2.weight`, 'f32'),
			scale1: m.upload(`${p}scale1`, 'f32'),
			scale2: m.upload(`${p}scale2`, 'f32'),
			qkvW: m.upload(`${p}attn.to_qkv.weight`, 'raw'),
			qkvS: m.upload(`${p}attn.to_qkv.weight_scale`, 'f32'),
			qkvB: m.upload(`${p}attn.to_qkv.bias`, 'f32'),
			outW: m.upload(`${p}attn.to_out.weight`, 'raw'),
			outS: m.upload(`${p}attn.to_out.weight_scale`, 'f32'),
			outB: m.upload(`${p}attn.to_out.bias`, 'f32'),
			w1W: m.upload(`${p}ff.w1.weight`, 'raw'),
			w1S: m.upload(`${p}ff.w1.weight_scale`, 'f32'),
			w1bGate: upload(w1b.subarray(0, VIT.ffn)),
			w1bVal: upload(w1b.subarray(VIT.ffn, 2 * VIT.ffn)),
			w2W: m.upload(`${p}ff.w2.weight`, 'raw'),
			w2S: m.upload(`${p}ff.w2.weight_scale`, 'f32'),
			w2B: m.upload(`${p}ff.w2.bias`, 'f32'),
		});
	}
	return { g, blocks };
}

export class MiniMaxVideoVAE {
	constructor(path) {
		this.path = path;
		this.mean = null;
		this.std = null;
		this.vit = null;
		this.enc = null;
	}

	ensureMeta(m) {
		if (!this.mean) this.mean = m.floats('latents_mean');
		if (!this.std) this.std = m.floats('latents_std');
	}

	ensureVit() {
		if (!this.vit) {
			const m = llm.open(this.path);
			try {
				this.ensureMeta(m);
				this.vit = loadVitWeights(m);
			} finally {
				m.close();
			}
		}
		return this.vit;
	}

	ensureEnc() {
		if (!this.enc) {
			const m = llm.open(this.path);
			try {
				this.ensureMeta(m);
				this.enc = loadEncoderWeights(m);
			} finally {
				m.close();
			}
		}
		return this.enc;
	}

	dispose() {
		submit();
		if (this.vit) {
			disposeObj(this.vit);
			this.vit = null;
		}
		if (this.enc) {
			disposeObj(this.enc);
			this.enc = null;
		}
	}
}

function createVitWork(maxT, maxH, maxW, usePadded) {
	const D = VIT.dim, H = VIT.heads, hd = VIT.headDim, F = VIT.ffn;
	const nPatches = maxT * maxH * maxW;
	const seq = nPatches + 1 + VIT.regs;
	return {
		zIn: f32(nPatches * VIT.inC),
		zMid: f32(nPatches * VIT.inC),
		h: f32(seq * D),
		x: f32(seq * D),
		xRot: f32(seq * D),
		qkv: f32(seq * 3 * D),
		q: f32(seq * D),
		k: f32(seq * D),
		v: f32(seq * D),
		attnOut: f32(seq * D),
		outBuf: f32(seq * D),
		gate: f32(seq * F),
		val: f32(seq * F),
		ffnRot: f32(seq * F),
		patches: f32(nPatches * 3072),
		padQ: usePadded ? f32(H * seq * 128) : f32(H * seq * hd),
		padK: usePadded ? f32(H * seq * 128) : f32(H * seq * hd),
		padV: usePadded ? f32(H * seq * 128) : f32(H * seq * hd),
		padO: usePadded ? f32(H * seq * 128) : null,
	};
}

function getVitRope(ropeCache, t, h, w) {
	const key = `${t}:${h}:${w}`;
	let rope = ropeCache.get(key);
	if (!rope) {
		rope = buildVitRope(t, h, w);
		ropeCache.set(key, rope);
	}
	return rope;
}

function runSingleVitTile(vit, a, ropeCache, zTile, t, h, w, usePadded) {
	const D = VIT.dim, H = VIT.heads, hd = VIT.headDim, F = VIT.ffn;
	const nPatches = t * h * w;
	const seq = nPatches + 1 + VIT.regs;
	const zRows = new Float32Array(nPatches * VIT.inC);
	for (let c = 0; c < VIT.inC; c++) {
		const cOff = c * nPatches;
		for (let p = 0; p < nPatches; p++) zRows[p * VIT.inC + c] = zTile[cOff + p];
	}
	const rope = getVitRope(ropeCache, t, h, w);
	a.zIn.buffer.write(zRows);
	op.linearBiasRows(vit.g.pqcW, vit.g.pqcB, a.zIn, a.zMid, VIT.inC, VIT.inC, nPatches);
	op.linearBiasRows(vit.g.xEmbW, vit.g.xEmbB, a.zMid, a.h, D, VIT.inC, nPatches);
	copy(vit.g.suffix, a.h, (1 + VIT.regs) * D * 4, 0, nPatches * D * 4);

	for (let i = 0; i < VIT.layers; i++) {
		const b = vit.blocks[i];
		op.rmsNorm(a.h, b.norm1, a.x, D, seq, VIT.eps);
		op.convrot256(a.x, a.xRot, seq * (D / 256));
		op.matmulInt8Rowwise(b.qkvW, b.qkvS, a.xRot, a.qkv, 3 * D, D, seq);
		op.biasAdd(a.qkv, b.qkvB, seq * 3 * D, 3 * D);
		op.deinterleaveQkv(a.qkv, a.q, a.k, a.v, seq, H, hd);
		op.headNormSmall(a.q, vit.g.ones64, H, hd, seq, VIT.eps, true);
		op.headNormSmall(a.k, vit.g.ones64, H, hd, seq, VIT.eps);
		op.ropePartial(a.q, rope.cos, rope.sin, hd, VIT.rotDim, H, seq, true);
		op.ropePartial(a.k, rope.cos, rope.sin, hd, VIT.rotDim, H, seq);
		if (usePadded) {
			op.attention64Padded(a.q, a.k, a.v, a.attnOut, { q: a.padQ, k: a.padK, v: a.padV, o: a.padO }, H, seq);
		} else {
			op.transposeHeads(a.q, a.padQ, seq, H, hd, 0, true);
			op.transposeHeads(a.k, a.padK, seq, H, hd, 0, true);
			op.transposeHeads(a.v, a.padV, seq, H, hd, 0);
			op.flashAttention(a.padQ, a.padK, a.padV, a.attnOut, H, seq, hd);
		}
		op.convrot256(a.attnOut, a.xRot, seq * (D / 256));
		op.matmulInt8Rowwise(b.outW, b.outS, a.xRot, a.outBuf, D, D, seq);
		op.biasAdd(a.outBuf, b.outB, seq * D, D);
		op.adalnSegGate(a.outBuf, b.scale1, a.h, 0, seq, D, 0);

		op.rmsNorm(a.h, b.norm2, a.x, D, seq, VIT.eps);
		op.convrot256(a.x, a.xRot, seq * (D / 256));
		op.matmulInt8Rowwise(b.w1W, b.w1S, a.xRot, a.gate, F, D, seq, 0, true);
		op.matmulInt8Rowwise(b.w1W, b.w1S, a.xRot, a.val, F, D, seq, F, false);
		op.biasAdd(a.gate, b.w1bGate, seq * F, F);
		op.biasAdd(a.val, b.w1bVal, seq * F, F);
		op.siluMul(a.gate, a.val, seq * F);
		op.convrot256(a.gate, a.ffnRot, seq * (F / 256));
		op.matmulInt8Rowwise(b.w2W, b.w2S, a.ffnRot, a.outBuf, D, F, seq);
		op.biasAdd(a.outBuf, b.w2B, seq * D, D);
		op.adalnSegGate(a.outBuf, b.scale2, a.h, 0, seq, D, 0);
	}
	op.layerNormAffine(a.h, vit.g.normOutW, vit.g.normOutB, a.x, D, nPatches, VIT.eps);
	op.linearBiasRows(vit.g.projOutW, vit.g.projOutB, a.x, a.patches, 3072, D, nPatches);
}

async function tiledDecodeGpu(vit, a, ropeCache, canvas, z, t, h, w, ys, xs, tails, usePadded) {
	const height = h * VAE_RATIO, width = w * VAE_RATIO;
	let prevRowTails = tails.rowA;
	let nextRowTails = tails.rowB;
	let outY = 0;
	for (let i = 0; i < ys.idx.length; i++) {
		const zi = ys.idx[i] / VAE_RATIO, zl = ys.len[i] / VAE_RATIO;
		const ovTop = i > 0 ? ys.overlaps[i - 1] : 0;
		const ovBottom = i < ys.idx.length - 1 ? ys.overlaps[i] : 0;
		const keepH = ys.len[i] - ovBottom;
		let prevLeft = tails.leftA;
		let nextLeft = tails.leftB;
		let outX = 0;
		for (let j = 0; j < xs.idx.length; j++) {
			const zj = xs.idx[j] / VAE_RATIO, zw = xs.len[j] / VAE_RATIO;
			const ovLeft = j > 0 ? xs.overlaps[j - 1] : 0;
			const ovRight = j < xs.idx.length - 1 ? xs.overlaps[j] : 0;
			const keepW = xs.len[j] - ovRight;
			const tileLat = slice4D(z, t, h, w, VIT.inC, 0, t, zi, zi + zl, zj, zj + zw);
			runSingleVitTile(vit, a, ropeCache, tileLat.data, t, zl, zw, usePadded);
			op.vitUnpatchBlend(
				a.patches,
				ovTop > 0 ? prevRowTails[j] : tails.dummyPrevR,
				ovLeft > 0 ? prevLeft : tails.dummyPrevL,
				ovBottom > 0 ? nextRowTails[j] : tails.dummyNextR,
				ovRight > 0 ? nextLeft : tails.dummyNextL,
				canvas,
				t, zl, zw, height, width, outY, outX,
				ovTop, ovBottom, ovLeft, ovRight, keepH, keepW,
			);
			// Ensure a.zIn and a.patches finish before the next tile overwrites a.zIn.
			submit();
			const tmpL = prevLeft; prevLeft = nextLeft; nextLeft = tmpL;
			outX += keepW;
			await breathe(false);
		}
		const tmpR = prevRowTails; prevRowTails = nextRowTails; nextRowTails = tmpR;
		outY += keepH;
	}
}

// Decode normalized video latents [24, latentT, latentH, latentW] -> { width, height, frames, fps: 24, rgb: Uint8Array, floats? }.
export async function decodeVideoLatents(vaeOrPath, latentF32, latentT, latentH, latentW, opts = {}) {
	const t0 = llm.now();
	const owned = typeof vaeOrPath === 'string';
	const vae = owned ? new MiniMaxVideoVAE(vaeOrPath) : vaeOrPath;
	const vit = vae.ensureVit();
	const mean = vae.mean;
	const std = vae.std;

	const height = latentH * VAE_RATIO, width = latentW * VAE_RATIO;
	const spatial = latentT * latentH * latentW;
	const zNorm = new Float32Array(latentF32.length);
	for (let c = 0; c < VIT.inC; c++) {
		const st = std[c], mn = mean[c], off = c * spatial;
		for (let i = 0; i < spatial; i++) zNorm[off + i] = latentF32[off + i] * st + mn;
	}

	const ys = splitTiles(height), xs = splitTiles(width);
	const maxZh = Math.max(...ys.len) / VAE_RATIO;
	const maxZw = Math.max(...xs.len) / VAE_RATIO;
	const maxT = latentT === 1 ? 1 : TOKENS_CHUNK_SIZE + TOKEN_OVERLAP;
	const maxClipT = maxT * VAE_RATIO_T;
	const maxTileH = maxZh * VAE_RATIO;
	const maxTileW = maxZw * VAE_RATIO;
	const maxOvY = ys.overlaps.length > 0 ? Math.max(...ys.overlaps) : 0;
	const maxOvX = xs.overlaps.length > 0 ? Math.max(...xs.overlaps) : 0;
	const usePadded = op.matrixCoresOn() && (three.compute.limits.maxSharedMemory ?? 0) >= 34000;

	const { padTokens, numChunks } = latentT === 1 ? { padTokens: 0, numChunks: 1 } : decodeTemporalChunks(latentT);
	const totalFrames = latentT === 1 ? 1 : decodeTemporalFramePlan(latentT + padTokens, numChunks, padTokens);

	const a = createVitWork(maxT, maxZh, maxZw, usePadded);
	const ropeCache = new Map();
	const canvas = f32(3 * maxClipT * height * width);
	const prevOverlap = f32(3 * FRAME_OVERLAP * height * width);
	const dummyOverlap = f32(1);
	const dummyFloats = opts.returnFloats ? null : f32(1);
	const rgbGpu = new Tensor(three.compute.bytes(totalFrames * height * width * 3), GGML.U8, [totalFrames * height * width * 3]);
	const floatsGpu = opts.returnFloats ? f32(3 * totalFrames * height * width) : null;
	const tails = {
		rowA: ys.overlaps.length > 0 ? xs.idx.map(() => f32(3 * maxClipT * maxOvY * maxTileW)) : [],
		rowB: ys.overlaps.length > 0 ? xs.idx.map(() => f32(3 * maxClipT * maxOvY * maxTileW)) : [],
		leftA: xs.overlaps.length > 0 ? f32(3 * maxClipT * maxTileH * maxOvX) : null,
		leftB: xs.overlaps.length > 0 ? f32(3 * maxClipT * maxTileH * maxOvX) : null,
		dummyPrevR: f32(1),
		dummyPrevL: f32(1),
		dummyNextR: f32(1),
		dummyNextL: f32(1),
	};

	try {
		if (latentT === 1) {
			await tiledDecodeGpu(vit, a, ropeCache, canvas, zNorm, 1, latentH, latentW, ys, xs, tails, usePadded);
			op.vitFinalizeFrames(canvas, dummyOverlap, rgbGpu, floatsGpu ?? dummyFloats,
				height, width, 4, 3, 1, 0, 1, false, 0, !!opts.returnFloats);
			submit();
			const rgb = new Uint8Array(rgbGpu.buffer.readBytes());
			let floats = null;
			if (floatsGpu) {
				const fb = floatsGpu.buffer.readBytes();
				floats = new Float32Array(fb.buffer, fb.byteOffset, 3 * height * width);
			}
			return { width, height, frames: 1, fps: 24, rgb, ...(floats ? { floats } : {}) };
		}

		const paddedT = latentT + padTokens;
		const zPad = new Float32Array(VIT.inC * paddedT * latentH * latentW);
		const lhw = latentH * latentW;
		for (let c = 0; c < VIT.inC; c++) {
			const sOff = c * latentT * lhw, dOff = c * paddedT * lhw;
			zPad.set(zNorm.subarray(sOff, sOff + latentT * lhw), dOff);
			const tailOff = sOff + (latentT - 1) * lhw;
			for (let k = 0; k < padTokens; k++) zPad.set(zNorm.subarray(tailOff, tailOff + lhw), dOff + (latentT + k) * lhw);
		}

		const chunkDec = TOKENS_CHUNK_SIZE * VAE_RATIO_T;
		const splitCount = (TOKEN_DROP > 0 ? 1 : 0) + 1;
		const hw = height * width;
		let hasOverlap = false;
		let prevOverlapLen = 0;
		let writePos = 0;

		for (let i = 0; i < numChunks; i++) {
			const tStart = i * TOKENS_CHUNK_SIZE;
			const tEnd = Math.min(tStart + TOKENS_CHUNK_SIZE + TOKEN_OVERLAP, paddedT);
			const clipZ = slice4D(zPad, paddedT, latentH, latentW, VIT.inC, tStart, tEnd, 0, latentH, 0, latentW);
			const clipT = clipZ.T * VAE_RATIO_T;
			await tiledDecodeGpu(vit, a, ropeCache, canvas, clipZ.data, clipZ.T, latentH, latentW, ys, xs, tails, usePadded);
			for (let j = 0; j < splitCount; j++) {
				const fStart = j * chunkDec;
				const fEnd = Math.min(fStart + chunkDec, clipT);
				const partLen = fEnd - fStart - FRAME_PRE_PADDING;
				if (partLen <= 0) continue;
				const partStart = fStart + FRAME_PRE_PADDING;
				if (j === 0) {
					const copyFrames = Math.min(partLen, Math.max(0, totalFrames - writePos));
					if (copyFrames > 0) {
						op.vitFinalizeFrames(canvas, prevOverlap, rgbGpu, floatsGpu ?? dummyFloats,
							height, width, clipT, partStart, copyFrames, writePos, totalFrames,
							hasOverlap, prevOverlapLen, !!opts.returnFloats);
						writePos += copyFrames;
					}
					hasOverlap = false;
					prevOverlapLen = 0;
				} else {
					for (let c = 0; c < 3; c++) {
						copy(canvas, prevOverlap, partLen * hw * 4, (c * clipT + partStart) * hw * 4, c * partLen * hw * 4);
					}
					hasOverlap = true;
					prevOverlapLen = partLen;
				}
			}
		}
		if (hasOverlap) {
			const copyFrames = Math.min(prevOverlapLen, Math.max(0, totalFrames - writePos));
			if (copyFrames > 0) {
				op.vitFinalizeFrames(prevOverlap, dummyOverlap, rgbGpu, floatsGpu ?? dummyFloats,
					height, width, prevOverlapLen, 0, copyFrames, writePos, totalFrames,
					false, 0, !!opts.returnFloats);
			}
		}
		submit();
		const rgb = new Uint8Array(rgbGpu.buffer.readBytes());
		let floats = null;
		if (floatsGpu) {
			const fb = floatsGpu.buffer.readBytes();
			floats = new Float32Array(fb.buffer, fb.byteOffset, 3 * totalFrames * height * width);
		}
		llm.print(`  [minimax/video_vae] decoded [${latentT}x${latentH}x${latentW}] -> ${totalFrames} frames ${width}x${height} in ${llm.since(t0)}`);
		return { width, height, frames: totalFrames, fps: 24, rgb, ...(floats ? { floats } : {}) };
	} finally {
		submit();
		disposeObj(a);
		for (const r of ropeCache.values()) disposeObj(r);
		canvas.dispose();
		prevOverlap.dispose();
		dummyOverlap.dispose();
		if (dummyFloats) dummyFloats.dispose();
		rgbGpu.dispose();
		if (floatsGpu) floatsGpu.dispose();
		for (const t of tails.rowA) t.dispose();
		for (const t of tails.rowB) t.dispose();
		if (tails.leftA) tails.leftA.dispose();
		if (tails.leftB) tails.leftB.dispose();
		tails.dummyPrevR.dispose();
		tails.dummyPrevL.dispose();
		tails.dummyNextR.dispose();
		tails.dummyNextL.dispose();
		if (owned) vae.dispose();
	}
}

// Load a 5D CausalConv3d weight [outC, inC, kt, kh, kw] collapsed to single-frame
// 2D tap t = kt - 1, transposed to [kh, kw, inC, outC] for op.conv2d.
function loadCausalConvAs2d(m, prefix) {
	const wRaw = m.floats(`${prefix}.weight`);
	const sh = m.shape(`${prefix}.weight`); // reversed: [kw, kh, kt, inC, outC]
	const kw = sh[0], kh = sh[1], kt = sh[2], inC = sh[3], outC = sh[4];
	const w2d = new Float32Array(kh * kw * inC * outC);
	const tLast = kt - 1;
	for (let oc = 0; oc < outC; oc++) {
		for (let ic = 0; ic < inC; ic++) {
			for (let ky = 0; ky < kh; ky++) {
				for (let kx = 0; kx < kw; kx++) {
					const src = ((((oc * inC + ic) * kt + tLast) * kh + ky) * kw + kx);
					const dst = ((ky * kw + kx) * inC + ic) * outC + oc;
					w2d[dst] = wRaw[src];
				}
			}
		}
	}
	return {
		weight: upload(w2d),
		bias: m.has(`${prefix}.bias`) ? m.upload(`${prefix}.bias`, 'f32') : null,
		inC,
		outC,
		k: kw,
	};
}

function loadEncoderWeights(m) {
	const ch = 128, chMult = [1, 2, 2, 4, 4, 8], spaceDown = [2, 2, 2, 2, 1, 1];
	const loadGN = (p) => ({ w: m.upload(`${p}.weight`, 'f32'), b: m.upload(`${p}.bias`, 'f32') });
	const down = [];
	for (let l = 0; l < chMult.length; l++) {
		const blocks = [];
		for (let b = 0; b < 2; b++) {
			const p = `encoder.down.${l}.block.${b}`;
			blocks.push({
				norm1: loadGN(`${p}.norm1`),
				norm2: loadGN(`${p}.norm2`),
				conv1: loadCausalConvAs2d(m, `${p}.conv1`),
				conv2: loadCausalConvAs2d(m, `${p}.conv2`),
				shortcut: m.has(`${p}.nin_shortcut.weight`) ? loadCausalConvAs2d(m, `${p}.nin_shortcut`) : null,
			});
		}
		down.push({
			blocks,
			downsample: spaceDown[l] === 2 ? loadCausalConvAs2d(m, `encoder.down.${l}.downsample.conv`) : null,
		});
	}
	return {
		convIn: loadCausalConvAs2d(m, 'encoder.conv_in'),
		down,
		normOut: loadGN('encoder.norm_out'),
		convOut: loadCausalConvAs2d(m, 'encoder.conv_out'),
		quantConv: loadCausalConvAs2d(m, 'quant_conv'),
		chMult: chMult.map((k) => ch * k),
	};
}

function encodeSingleTile(enc, tileF32, H, W) {
	const xIn = upload(tileF32);
	const tmp = [];
	const alloc = (n) => { const t = f32(n); tmp.push(t); return t; };
	try {
		let curH = H, curW = W;
		let h = alloc(128 * curH * curW);
		op.conv2d(enc.convIn, xIn, h, curH, curW, 1, 1, null, true);

		for (let l = 0; l < enc.down.length; l++) {
			const lvl = enc.down[l];
			for (const blk of lvl.blocks) {
				const inC = blk.conv1.inC, outC = blk.conv1.outC;
				const n1 = alloc(inC * curH * curW);
				op.groupNorm(h, blk.norm1.w, blk.norm1.b, n1, inC, curH * curW, 32, 1e-6);
				op.silu(n1, inC * curH * curW);
				const c1 = alloc(outC * curH * curW);
				op.conv2d(blk.conv1, n1, c1, curH, curW, 1, 1, null, true);
				const n2 = alloc(outC * curH * curW);
				op.groupNorm(c1, blk.norm2.w, blk.norm2.b, n2, outC, curH * curW, 32, 1e-6);
				op.silu(n2, outC * curH * curW);
				const c2 = alloc(outC * curH * curW);
				op.conv2d(blk.conv2, n2, c2, curH, curW, 1, 1, null, true);
				let skip = h;
				if (blk.shortcut) {
					skip = alloc(outC * curH * curW);
					op.conv2d(blk.shortcut, h, skip, curH, curW, 1, 0);
				}
				op.add(c2, skip, outC * curH * curW);
				h = c2;
			}
			if (lvl.downsample) {
				const c = lvl.downsample.inC;
				const padBuf = alloc(c * (curH + 1) * (curW + 1));
				op.padReflect2d(h, padBuf, c, curH, curW, 0, 1, 0, 1);
				const nextH = curH >> 1, nextW = curW >> 1;
				const ds = alloc(lvl.downsample.outC * nextH * nextW);
				op.conv2d(lvl.downsample, padBuf, ds, curH + 1, curW + 1, 2, 0);
				h = ds;
				curH = nextH;
				curW = nextW;
			}
		}
		const nOut = alloc(1024 * curH * curW);
		op.groupNorm(h, enc.normOut.w, enc.normOut.b, nOut, 1024, curH * curW, 32, 1e-6);
		op.silu(nOut, 1024 * curH * curW);
		const cOut = alloc(48 * curH * curW);
		op.conv2d(enc.convOut, nOut, cOut, curH, curW, 1, 1, null, true);
		const moments = alloc(48 * curH * curW);
		op.conv2d(enc.quantConv, cOut, moments, curH, curW, 1, 0);
		submit();
		const mb = moments.buffer.readBytes();
		const mf = new Float32Array(mb.buffer, mb.byteOffset, 48 * curH * curW);
		return { data: new Float32Array(mf), T: 1, H: curH, W: curW };
	} finally {
		submit();
		xIn.dispose();
		for (const t of tmp) t.dispose();
	}
}

// Encode a single RGB8/RGBA8 IMAGE -> normalized latent Float32Array [24, 1, H/16, W/16].
export function encodeImageLatent(vaeOrPath, img) {
	const t0 = llm.now();
	const H = img.height, W = img.width, ch = img.channels;
	if (H % VAE_RATIO !== 0 || W % VAE_RATIO !== 0) {
		throw new Error(`minimax video VAE encode expects multiples of ${VAE_RATIO}, got ${W}x${H}`);
	}
	const normImg = new Float32Array(3 * H * W);
	const hw = H * W;
	for (let i = 0; i < hw; i++) {
		const o = i * ch;
		normImg[i] = (img.pixels[o] / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
		normImg[hw + i] = (img.pixels[o + (ch > 1 ? 1 : 0)] / 255.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
		normImg[2 * hw + i] = (img.pixels[o + (ch > 2 ? 2 : 0)] / 255.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
	}

	const owned = typeof vaeOrPath === 'string';
	const vae = owned ? new MiniMaxVideoVAE(vaeOrPath) : vaeOrPath;
	const enc = vae.ensureEnc();
	const mean = vae.mean;
	const std = vae.std;

	const lH = H / VAE_RATIO, lW = W / VAE_RATIO;
	const momentsCanvas = new Float32Array(48 * lH * lW);
	try {
		const ys = splitTiles(H), xs = splitTiles(W);
		let rowTails = [];
		let outY = 0;
		for (let i = 0; i < ys.idx.length; i++) {
			const newTails = [];
			let leftTail = null;
			let outX = 0;
			let placedH = 0;
			for (let j = 0; j < xs.idx.length; j++) {
				const tileImg = slice4D(normImg, 1, H, W, 3, 0, 1, ys.idx[i], ys.idx[i] + ys.len[i], xs.idx[j], xs.idx[j] + xs.len[j]);
				let tile = encodeSingleTile(enc, tileImg.data, ys.len[i], xs.len[j]);
				const ovY = i < ys.idx.length - 1 ? ys.overlaps[i] / VAE_RATIO : 0;
				const ovX = j < xs.idx.length - 1 ? xs.overlaps[j] / VAE_RATIO : 0;
				if (ovY > 0) newTails.push(slice4D(tile.data, 1, tile.H, tile.W, 48, 0, 1, tile.H - ovY, tile.H, 0, tile.W));
				const nextLeft = ovX > 0 ? slice4D(tile.data, 1, tile.H, tile.W, 48, 0, 1, 0, tile.H, tile.W - ovX, tile.W) : null;
				if (i > 0) tile = blend4D(rowTails[j].data, 1, rowTails[j].H, rowTails[j].W, tile.data, 1, tile.H, tile.W, 48, ys.overlaps[i - 1] / VAE_RATIO, 1);
				if (j > 0) tile = blend4D(leftTail.data, 1, leftTail.H, leftTail.W, tile.data, 1, tile.H, tile.W, 48, xs.overlaps[j - 1] / VAE_RATIO, 2);
				leftTail = nextLeft;
				const keepH = tile.H - ovY, keepW = tile.W - ovX;
				for (let c = 0; c < 48; c++) {
					for (let y = 0; y < keepH; y++) {
						const sOff = (c * tile.H + y) * tile.W;
						const dOff = (c * lH + (outY + y)) * lW + outX;
						momentsCanvas.set(tile.data.subarray(sOff, sOff + keepW), dOff);
					}
				}
				placedH = keepH;
				outX += keepW;
			}
			rowTails = newTails;
			outY += placedH;
		}
		const lhw = lH * lW;
		const z = new Float32Array(24 * lhw);
		for (let c = 0; c < 24; c++) {
			const mn = mean[c], invSt = 1.0 / std[c];
			const off = c * lhw;
			for (let i = 0; i < lhw; i++) z[off + i] = (momentsCanvas[off + i] - mn) * invSt;
		}
		llm.print(`  [minimax/video_vae] encoded ${W}x${H} -> [24, 1, ${lH}, ${lW}] in ${llm.since(t0)}`);
		return { data: z, t: 1, h: lH, w: lW };
	} finally {
		if (owned) vae.dispose();
	}
}
