// Shared ViT-Huge/16 (256x192) backbone used by both ViTPose-H and HMR2.0a.
//
// Input:  NCHW [3, 256, 192] (ImageNet normalized)
// Patch:  Conv2d(3 -> 1280, k=16, stride=16, pad=2) -> [1280, 16, 12] -> [192, 1280]
//         (CRITICAL: pad=2 from OpenMMLab's `padding=4 + 2*(1//2 - 1) = 2`,
//         so 16*15 + 16 - 4 = 256 and 16*11 + 16 - 4 = 192.)
// Pos:    pos_embed[1..192] + pos_embed[0] (folded once at load time)
// Blocks: 32 x pre-norm ViT block (dim=1280, heads=16, hd=80, mlp=5120,
//         LayerNorm eps=1e-6, exact erf GELU)
// Output: [192, 1280] after `last_norm`.

import { llm, f32 } from '/core/llm.js';
import * as op from '/core/ops.js';
import { submit, breathe, breathing, uploadEach } from '/core/gpu.js';
import { IMAGENET, uploadImage, warpCropGpu } from '/core/image/warp.js';
import { transposeConv2dWeight } from './weights.js';

export const CROP_W = 192;
export const CROP_H = 256;
export const GRID_H = 16;
export const GRID_W = 12;
export const TOKENS = GRID_H * GRID_W; // 192
const HEAD_DIM = 80;
const EPS = 1e-6;

function upload(data, shape = [data.length]) {
	const t = f32(data.length, shape);
	t.buffer.write(data instanceof Float32Array ? data : Float32Array.from(data));
	return t;
}

function disposeAll(v) {
	if (!v) return;
	if (typeof v.dispose === 'function') { v.dispose(); return; }
	if (typeof v === 'object') for (const x of Object.values(v)) disposeAll(x);
}

// Compute the affine matrix mapping source image pixels onto the 192x256 crop
// matching GVHMR's `crop_and_resize(img, center, size, 256, enlarge=1.0)` followed
// by horizontal slice `[:, :, :, 32:224]`.
export function crop192Affine(bbxXys) {
	const [cx, cy, s] = bbxXys;
	const a = 255 / Math.max(s, 1e-3);
	const tx = 127.5 - a * cx - 32;
	const ty = 127.5 - a * cy;
	return [a, 0, tx, 0, a, ty];
}

// Horizontally mirrored affine for `warpCropGpu(..., { width: 192, height: 256, mirror: true })`.
export function flipCrop192Affine(affine, imgWidth) {
	const [a, , tx, , d, ty] = affine;
	return [a, 0, (CROP_W - 1) - a * (imgWidth - 1) - tx, 0, d, ty];
}

// Warp a 192x256 normalized crop from an uploaded frame tensor.
export function warpCrop192(imageTensor, img, bbxXys, { flip = false } = {}) {
	const base = crop192Affine(bbxXys);
	const affine = flip ? flipCrop192Affine(base, img.width) : base;
	return warpCropGpu(imageTensor, img, affine, { width: CROP_W, height: CROP_H, mirror: flip, norm: IMAGENET });
}

export { uploadImage };

export class ViTHuge {
	constructor(m, { prefix = 'backbone.', linear = 'q8', label = 'ViT-Huge' } = {}) {
		this.m = m;
		this.p = prefix;
		this.linear = linear;
		this.label = label;
		const posShape = m.shape(`${prefix}pos_embed`); // GGUF order: [dim, tokens+1, 1]
		this.dim = posShape[0];
		this.heads = this.dim / HEAD_DIM;
		if (posShape[1] !== TOKENS + 1) {
			throw new Error(`${label}: expected ${TOKENS + 1} pos_embed tokens, got ${posShape[1]}`);
		}
		this.ffn = m.shape(`${prefix}blocks.0.mlp.fc1.weight`)[1];
		let depth = 0;
		while (m.has(`${prefix}blocks.${depth}.norm1.weight`)) depth++;
		this.depth = depth;
	}

	async load() {
		const m = this.m, P = this.p, D = this.dim;
		const t0 = llm.now();
		const f = (name) => m.upload(`${P}${name}`, 'f32');
		const w = (name) => m.upload(`${P}${name}`, this.linear);

		// PatchEmbed conv [outC=1280, inC=3, 16, 16] -> [16, 16, 3, 1280]
		const convRaw = m.floats(`${P}patch_embed.proj.weight`);
		const patchW = transposeConv2dWeight(convRaw, { outC: D, inC: 3, kh: 16, kw: 16 });
		// Fold pos_embed[:, 1:] + pos_embed[:, :1]
		const peRaw = m.floats(`${P}pos_embed`);
		const pos = new Float32Array(TOKENS * D);
		for (let t = 0; t < TOKENS; t++) {
			const dst = t * D;
			const src = (t + 1) * D;
			for (let c = 0; c < D; c++) pos[dst + c] = peRaw[src + c] + peRaw[c];
		}
		this.g = {
			patch: { weight: upload(patchW), bias: f('patch_embed.proj.bias'), inC: 3, outC: D, k: 16 },
			pos: upload(pos),
			normW: f('last_norm.weight'),
			normB: f('last_norm.bias'),
		};
		this.blocks = [];
		for (let l = 0; l < this.depth; l++) {
			const b = `blocks.${l}.`;
			this.blocks.push(await uploadEach({
				n1w: () => f(`${b}norm1.weight`), n1b: () => f(`${b}norm1.bias`),
				qkv: () => w(`${b}attn.qkv.weight`), qkvB: () => f(`${b}attn.qkv.bias`),
				proj: () => w(`${b}attn.proj.weight`), projB: () => f(`${b}attn.proj.bias`),
				n2w: () => f(`${b}norm2.weight`), n2b: () => f(`${b}norm2.bias`),
				fc1: () => w(`${b}mlp.fc1.weight`), fc1B: () => f(`${b}mlp.fc1.bias`),
				fc2: () => w(`${b}mlp.fc2.weight`), fc2B: () => f(`${b}mlp.fc2.bias`),
			}));
		}
		// Reusable scratch activations for single-crop encoding.
		const n = TOKENS, F = this.ffn, nh = this.heads;
		this.act = {
			patchCh: f32(n * D),
			x: f32(n * D), q: f32(n * D), k: f32(n * D), v: f32(n * D), o: f32(n * D), up: f32(n * F),
			pad: { q: f32(n * nh * 128), k: f32(n * nh * 128), v: f32(n * nh * 128), o: f32(n * nh * 128) },
			h: f32(n * D),
			out: f32(n * D),
		};
		llm.print(`  ${this.label}: dim ${D}, ${this.depth} blocks, ${this.heads} heads (hd=${HEAD_DIM}), ${this.linear} weights, loaded in ${llm.since(t0)}`);
	}

	dispose() {
		disposeAll(this.g);
		disposeAll(this.act);
		for (const b of this.blocks ?? []) disposeAll(b);
		this.g = null;
		this.act = null;
		this.blocks = null;
	}

	// Encodes an NCHW [3, 256, 192] GPU tensor into internal buffer [192, 1280]
	// (valid until the next encode call or dispose).
	async encode(inputTensor) {
		const D = this.dim, F = this.ffn, nh = this.heads, n = TOKENS;
		const a = this.act;
		op.conv2d(this.g.patch, inputTensor, a.patchCh, CROP_H, CROP_W, 16, 2, { h: GRID_H, w: GRID_W });
		op.transposeChannelSpatial(a.patchCh, a.h, D, n, 0);
		op.add(a.h, this.g.pos, n * D);
		submit();
		for (const b of this.blocks) {
			op.layerNormAffine(a.h, b.n1w, b.n1b, a.x, D, n, EPS);
			op.matmul(b.qkv, a.x, a.q, D, D, n, 0, true);
			op.matmul(b.qkv, a.x, a.k, D, D, n, D, true);
			op.matmul(b.qkv, a.x, a.v, D, D, n, 2 * D);
			op.biasAdd(a.q, b.qkvB.view(0, D * 4), n * D, D);
			op.biasAdd(a.k, b.qkvB.view(D * 4, D * 4), n * D, D);
			op.biasAdd(a.v, b.qkvB.view(2 * D * 4, D * 4), n * D, D);
			op.attentionPadded(a.q, a.k, a.v, a.o, a.pad, nh, HEAD_DIM, n, n);
			op.linearBiasRows(b.proj, b.projB, a.o, a.q, D, D, n);
			op.add(a.h, a.q, n * D);

			op.layerNormAffine(a.h, b.n2w, b.n2b, a.x, D, n, EPS);
			op.linearBiasRows(b.fc1, b.fc1B, a.x, a.up, F, D, n);
			op.geluErf(a.up, n * F);
			op.linearBiasRows(b.fc2, b.fc2B, a.up, a.q, D, F, n);
			op.add(a.h, a.q, n * D);
			if (breathing()) await breathe(true);
		}
		op.layerNormAffine(a.h, this.g.normW, this.g.normB, a.out, D, n, EPS);
		submit();
		return a.out;
	}
}
