// HMR2.0a image feature extractor for GVHMR (`feat_mode=True`).
//
// Backbone: ViTHuge (`backbone.*`, 192x256 -> [192, 1280])
// Head:     SMPLTransformerDecoderHead (only_return_token_out=True):
//           1 query token initialized from `to_token_embedding(0) + pos_embedding`,
//           6 layers of PreNorm(SelfAttn) -> PreNorm(CrossAttn over 192 ViT tokens)
//           -> PreNorm(FFN GELU-erf), LayerNorm eps=1e-5.
// Output:   Float32Array [F, 1024].

import { llm, f32 } from '/core/llm.js';
import { openTorch } from '/core/weights/torch.js';
import * as op from '/core/ops.js';
import { submit, copy, uploadEach } from '/core/gpu.js';
import { ViTHuge, TOKENS, uploadImage, warpCrop192 } from './vit_huge.js';

const EPS = 1e-5;

function upload(data) {
	const t = f32(data.length);
	t.buffer.write(data instanceof Float32Array ? data : Float32Array.from(data));
	return t;
}

function disposeAll(v) {
	if (!v) return;
	if (typeof v.dispose === 'function') { v.dispose(); return; }
	if (typeof v === 'object') for (const x of Object.values(v)) disposeAll(x);
}

export class Hmr2Extractor {
	constructor(path, { linear = 'q8' } = {}) {
		this.path = path;
		this.linear = linear;
	}

	async load() {
		const t0 = llm.now();
		this.m = openTorch(this.path, { select: (v) => (v instanceof Map && v.has('state_dict') ? v.get('state_dict') : v) });
		this.backbone = new ViTHuge(this.m, { prefix: 'backbone.', linear: this.linear, label: 'HMR2-ViT' });
		await this.backbone.load();

		const m = this.m;
		const P = 'smpl_head.transformer.';
		const posShape = m.shape(`${P}pos_embedding`);
		const dim = this.dim = posShape[0];
		const kvShape = m.shape(`${P}transformer.layers.0.1.fn.to_kv.weight`); // [ctx=1280, 2*inner=1024]
		const ctxDim = this.ctxDim = kvShape[0];
		const inner = this.inner = kvShape[1] / 2;
		this.headDim = 64;
		this.heads = inner / this.headDim;
		this.mlpDim = m.shape(`${P}transformer.layers.0.2.fn.net.0.weight`)[1];

		const tokBias = m.floats(`${P}to_token_embedding.bias`);
		const posEmb = m.floats(`${P}pos_embedding`);
		const init = new Float32Array(dim);
		for (let i = 0; i < dim; i++) init[i] = tokBias[i] + posEmb[i];
		this.initToken = upload(init);

		let depth = 0;
		while (m.has(`${P}transformer.layers.${depth}.0.norm.weight`)) depth++;
		this.layers = [];
		const f = (name) => m.upload(`${P}${name}`, 'f32');
		for (let l = 0; l < depth; l++) {
			const b = `transformer.layers.${l}.`;
			this.layers.push(await uploadEach({
				saNw: () => f(`${b}0.norm.weight`), saNb: () => f(`${b}0.norm.bias`),
				// For seq=1 self-attention, softmax([[s]]) = 1, so output = to_out(v).
				saQkv: () => f(`${b}0.fn.to_qkv.weight`),
				saOw: () => f(`${b}0.fn.to_out.0.weight`), saOb: () => f(`${b}0.fn.to_out.0.bias`),
				caNw: () => f(`${b}1.norm.weight`), caNb: () => f(`${b}1.norm.bias`),
				caQ: () => f(`${b}1.fn.to_q.weight`),
				caKv: () => f(`${b}1.fn.to_kv.weight`),
				caOw: () => f(`${b}1.fn.to_out.0.weight`), caOb: () => f(`${b}1.fn.to_out.0.bias`),
				ffNw: () => f(`${b}2.norm.weight`), ffNb: () => f(`${b}2.norm.bias`),
				ff1w: () => f(`${b}2.fn.net.0.weight`), ff1b: () => f(`${b}2.fn.net.0.bias`),
				ff2w: () => f(`${b}2.fn.net.3.weight`), ff2b: () => f(`${b}2.fn.net.3.bias`),
			}));
		}
		this.act = {
			x: f32(dim),
			n: f32(dim),
			v: f32(inner),
			q: f32(inner),
			k: f32(TOKENS * inner),
			cv: f32(TOKENS * inner),
			ao: f32(inner),
			proj: f32(dim),
			ff: f32(this.mlpDim),
		};
		llm.print(`  HMR2 decoder: dim ${dim}, ${depth} layers, ${this.heads} heads, loaded in ${llm.since(t0)}`);
	}

	dispose() {
		this.backbone?.dispose();
		this.initToken?.dispose();
		disposeAll(this.act);
		for (const l of this.layers ?? []) disposeAll(l);
		this.m?.close();
		this.backbone = this.initToken = this.act = this.layers = this.m = null;
	}

	async extractFrame(img, bbxXys) {
		const D = this.dim, I = this.inner, C = this.ctxDim, M = this.mlpDim;
		const a = this.act;
		const imgGpu = uploadImage(img);
		let ctx;
		try {
			const crop = warpCrop192(imgGpu, img, bbxXys, { flip: false });
			try {
				ctx = await this.backbone.encode(crop);
			} finally {
				crop.dispose();
			}
			copy(this.initToken, a.x, D * 4);
			for (const l of this.layers) {
				// 1. PreNorm Self-Attention (1 token -> softmax([dot]) == 1 -> to_out(v))
				op.layerNormAffine(a.x, l.saNw, l.saNb, a.n, D, 1, EPS);
				op.matmul(l.saQkv, a.n, a.v, I, D, 1, 2 * I);
				op.linearBiasRows(l.saOw, l.saOb, a.v, a.proj, D, I, 1);
				op.add(a.x, a.proj, D);

				// 2. PreNorm Cross-Attention (1 query over 192 ViT tokens)
				op.layerNormAffine(a.x, l.caNw, l.caNb, a.n, D, 1, EPS);
				op.matmul(l.caQ, a.n, a.q, I, D, 1, 0, true);
				op.matmul(l.caKv, ctx, a.k, I, C, TOKENS, 0, true);
				op.matmul(l.caKv, ctx, a.cv, I, C, TOKENS, I);
				op.attentionRows(a.q, a.k, a.cv, a.ao, this.heads, this.headDim, { lq: 1, lk: TOKENS });
				op.linearBiasRows(l.caOw, l.caOb, a.ao, a.proj, D, I, 1);
				op.add(a.x, a.proj, D);

				// 3. PreNorm FFN (GELU-erf)
				op.layerNormAffine(a.x, l.ffNw, l.ffNb, a.n, D, 1, EPS);
				op.linearBiasRows(l.ff1w, l.ff1b, a.n, a.ff, M, D, 1);
				op.geluErf(a.ff, M);
				op.linearBiasRows(l.ff2w, l.ff2b, a.ff, a.proj, D, M, 1);
				op.add(a.x, a.proj, D);
			}
			submit();
			return new Float32Array(a.x.buffer.readBytes(0, D * 4).buffer);
		} finally {
			imgGpu.dispose();
		}
	}

	// Extracts HMR2 features for all frames -> Float32Array [F, 1024].
	async extractAll(source, bbxXys, { onFrame = null } = {}) {
		const F = source.count;
		const out = new Float32Array(F * this.dim);
		for (let i = 0; i < F; i++) {
			const img = source.read(i);
			const feat = await this.extractFrame(img, bbxXys.subarray(i * 3, i * 3 + 3));
			out.set(feat, i * this.dim);
			if (onFrame) await onFrame(i + 1, F);
		}
		return out;
	}
}
