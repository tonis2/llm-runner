// MiniMax H3 text & vision encoder: Qwen3-VL-32B (truncated to 50 layers,
// NVFP4+AWQ LM + BF16 27-layer ViT with DeepStack at layers 8, 16, 24).
//
// Reads `visual.*` and `model.*` directly from the same safetensors file.
// Outputs the unnormalized layer-50 hidden states [seq, 5120] and per-token
// modality tags (0 = vision block incl. <|vision_start|>/<|vision_end|>, 1 = text).

import { llm, f32, image } from '/core/llm.js';
import * as op from '/core/ops.js';
import { submit, copy, breathe } from '/core/gpu.js';
import { ropeTables } from '/core/models/qwen3.js';

export const VISION_START = 151652;
export const VISION_END = 151653;
export const IMAGE_PAD = 151655;
export const PAD_TOKEN = 151643;
export const MINIMAX_EXTRA_TOKENS = {
	'<d>': 151669,
	'</d>': 151670,
	'<|cutoff|>': 151671,
	'<|lyrics_start|>': 151672,
	'<|lyrics_end|>': 151673,
	'<|caption_start|>': 151674,
	'<|caption_end|>': 151675,
};

const LM = {
	dim: 5120,
	ffn: 25600,
	nLayers: 50,
	nHeads: 64,
	nKvHeads: 8,
	headDim: 128,
	ropeTheta: 5000000.0,
	ropeSections: [24, 20, 20],
	eps: 1e-6,
};

const VIS = {
	dim: 1152,
	heads: 16,
	headDim: 72,
	headPad: 80,
	ffn: 4304,
	depth: 27,
	patch: 16,
	merge: 2,
	grid: 48,
	outDim: 5120,
	deepstackAt: [8, 16, 24],
	eps: 1e-6,
	minPixels: 3136,
	maxPixels: 12845056,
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

export function resolveTokenizerDir(textModelPath, explicitDir = '') {
	if (explicitDir && llm.exists(`${explicitDir}/vocab.json`)) return explicitDir;
	const slash = textModelPath.lastIndexOf('/');
	const dir = slash > 0 ? textModelPath.slice(0, slash) : '.';
	const sibling = `${dir}/qwen25_tokenizer`;
	if (llm.exists(`${sibling}/vocab.json`)) return sibling;
	if (llm.exists(`${dir}/vocab.json`)) return dir;
	throw new Error(`cannot locate qwen25_tokenizer (need vocab.json, merges.txt, tokenizer_config.json): set tokenizer_dir or place qwen25_tokenizer next to ${textModelPath}`);
}

function smartVisionSize(width, height) {
	const factor = VIS.patch * VIS.merge;
	let hBar = Math.round(height / factor) * factor;
	let wBar = Math.round(width / factor) * factor;
	if (hBar * wBar > VIS.maxPixels) {
		const beta = Math.sqrt((height * width) / VIS.maxPixels);
		hBar = Math.max(factor, Math.floor(height / beta / factor) * factor);
		wBar = Math.max(factor, Math.floor(width / beta / factor) * factor);
	} else if (hBar * wBar < VIS.minPixels) {
		const beta = Math.sqrt(VIS.minPixels / (height * width));
		hBar = Math.ceil(height * beta / factor) * factor;
		wBar = Math.ceil(width * beta / factor) * factor;
	}
	return { w: Math.max(factor, wBar), h: Math.max(factor, hBar) };
}

function visionRopeTables(gh, gw) {
	const half = VIS.headDim / 2;
	const quarter = half / 2;
	const inv = new Float32Array(quarter);
	for (let k = 0; k < quarter; k++) {
		inv[k] = Math.fround(1 / Math.fround(Math.pow(10000, Math.fround((2 * k) / half))));
	}
	const n = gh * gw;
	const cos = new Float32Array(n * half);
	const sin = new Float32Array(n * half);
	for (let t = 0; t < n; t++) {
		const row = Math.floor(t / gw);
		const col = t % gw;
		for (let j = 0; j < half; j++) {
			const angle = Math.fround((j < quarter ? row : col) * inv[j % quarter]);
			cos[t * half + j] = Math.cos(angle);
			sin[t * half + j] = Math.sin(angle);
		}
	}
	return { cos: upload(cos), sin: upload(sin) };
}

function loadVisionWeights(m) {
	const D = VIS.dim, P = VIS.patch, pd = 3 * P * P;
	// Sum both temporal slices [1152, 3, 2, 16, 16] and reorder [c, y, x] -> [y, x, c].
	const pwRaw = m.floats('visual.patch_embed.proj.weight');
	const patchW = new Float32Array(D * pd);
	for (let o = 0; o < D; o++) {
		for (let c = 0; c < 3; c++) {
			for (let py = 0; py < P; py++) {
				for (let px = 0; px < P; px++) {
					const base = ((o * 3 + c) * 2) * P * P + py * P + px;
					const sum = pwRaw[base] + pwRaw[base + P * P];
					patchW[o * pd + (py * P + px) * 3 + c] = sum;
				}
			}
		}
	}
	const g = {
		patchW: upload(patchW),
		patchB: m.upload('visual.patch_embed.proj.bias', 'f32'),
		pos: m.upload('visual.pos_embed.weight', 'f32'),
		mergerNormW: m.upload('visual.merger.norm.weight', 'f32'),
		mergerNormB: m.upload('visual.merger.norm.bias', 'f32'),
		mergerFc1W: m.upload('visual.merger.linear_fc1.weight', 'f16'),
		mergerFc1B: m.upload('visual.merger.linear_fc1.bias', 'f32'),
		mergerFc2W: m.upload('visual.merger.linear_fc2.weight', 'f16'),
		mergerFc2B: m.upload('visual.merger.linear_fc2.bias', 'f32'),
	};
	const blocks = [];
	for (let l = 0; l < VIS.depth; l++) {
		const p = `visual.blocks.${l}.`;
		const qkvBias = m.floats(`${p}attn.qkv.bias`);
		blocks.push({
			ln1w: m.upload(`${p}norm1.weight`, 'f32'),
			ln1b: m.upload(`${p}norm1.bias`, 'f32'),
			qkvW: m.upload(`${p}attn.qkv.weight`, 'f16'),
			qb: upload(qkvBias.subarray(0, D)),
			kb: upload(qkvBias.subarray(D, 2 * D)),
			vb: upload(qkvBias.subarray(2 * D, 3 * D)),
			projW: m.upload(`${p}attn.proj.weight`, 'f16'),
			projB: m.upload(`${p}attn.proj.bias`, 'f32'),
			ln2w: m.upload(`${p}norm2.weight`, 'f32'),
			ln2b: m.upload(`${p}norm2.bias`, 'f32'),
			fc1W: m.upload(`${p}mlp.linear_fc1.weight`, 'f16'),
			fc1B: m.upload(`${p}mlp.linear_fc1.bias`, 'f32'),
			fc2W: m.upload(`${p}mlp.linear_fc2.weight`, 'f16'),
			fc2B: m.upload(`${p}mlp.linear_fc2.bias`, 'f32'),
		});
	}
	const deepstack = [];
	for (let k = 0; k < VIS.deepstackAt.length; k++) {
		const p = `visual.deepstack_merger_list.${k}.`;
		deepstack.push({
			normW: m.upload(`${p}norm.weight`, 'f32'),
			normB: m.upload(`${p}norm.bias`, 'f32'),
			fc1W: m.upload(`${p}linear_fc1.weight`, 'f16'),
			fc1B: m.upload(`${p}linear_fc1.bias`, 'f32'),
			fc2W: m.upload(`${p}linear_fc2.weight`, 'f16'),
			fc2B: m.upload(`${p}linear_fc2.bias`, 'f32'),
		});
	}
	return { g, blocks, deepstack };
}

function visionMergerMlp(fc1W, fc1B, fc2W, fc2B, x, tmp, out, rows) {
	const W = 4 * VIS.dim;
	op.matmulF16(fc1W, x, tmp, W, W, rows, { bias: fc1B });
	op.geluErf(tmp, rows * W);
	op.matmulF16(fc2W, tmp, out, VIS.outDim, W, rows, { bias: fc2B });
}

async function encodeSingleVisionImage(vw, img) {
	const { w, h } = smartVisionSize(img.width, img.height);
	const sized = (img.width === w && img.height === h) ? img : image.resize(img, w, h);
	const pixels = image.toTensor(sized); // [3, H, W] in [-1, 1]
	const D = VIS.dim, H = VIS.heads, hd = VIS.headDim, F = VIS.ffn;
	const gh = h / VIS.patch, gw = w / VIS.patch, N = gh * gw, M = N / 4;
	const imgT = upload(pixels);
	const patches = f32(N * 3 * VIS.patch * VIS.patch);
	const usePadded = op.matrixCoresOn() && (three.compute.limits.maxSharedMemory ?? 0) >= 34000;
	const a = {
		h: f32(N * D), x: f32(N * D), q: f32(N * D), k: f32(N * D), v: f32(N * D),
		qp: f32(N * H * (usePadded ? 128 : VIS.headPad)),
		kp: f32(N * H * (usePadded ? 128 : VIS.headPad)),
		vp: f32(N * H * (usePadded ? 128 : VIS.headPad)),
		o: f32(N * H * (usePadded ? 128 : VIS.headPad)),
		ffn: f32(N * F),
		merged: f32(M * 4 * D), m1: f32(M * 4 * D),
		posT: f32(VIS.grid * VIS.grid * D),
	};
	const rope = visionRopeTables(gh, gw);
	try {
		op.patchify(imgT, patches, 3, h, w, VIS.patch);
		op.matmul(vw.g.patchW, patches, a.h, D, 3 * VIS.patch * VIS.patch, N);
		op.biasAdd(a.h, vw.g.patchB, N * D, D);
		op.transposeChannelSpatial(vw.g.pos, a.posT, D, VIS.grid * VIS.grid, 1);
		op.bilinear(a.posT, a.q, D, VIS.grid, VIS.grid, gh, gw);
		op.transposeChannelSpatial(a.q, a.x, D, N, 0);
		op.add(a.h, a.x, N * D);
		submit();

		const deepstack = [];
		for (let l = 0; l < VIS.depth; l++) {
			const b = vw.blocks[l];
			op.layerNormAffine(a.h, b.ln1w, b.ln1b, a.x, D, N, VIS.eps);
			op.matmulF16(b.qkvW, a.x, a.q, D, D, N, { rowOffset: 0, independent: true });
			op.matmulF16(b.qkvW, a.x, a.k, D, D, N, { rowOffset: D, independent: true });
			op.matmulF16(b.qkvW, a.x, a.v, D, D, N, { rowOffset: 2 * D });
			op.biasAdd(a.q, b.qb, N * D, D);
			op.biasAdd(a.k, b.kb, N * D, D);
			op.biasAdd(a.v, b.vb, N * D, D);
			op.ropeNeox(a.q, rope.cos, rope.sin, hd, H, N, true);
			op.ropeNeox(a.k, rope.cos, rope.sin, hd, H, N);
			if (usePadded) {
				op.attentionPadded(a.q, a.k, a.v, a.x, { q: a.qp, k: a.kp, v: a.vp, o: a.o }, H, hd, N, N, 1 / Math.sqrt(hd));
			} else {
				op.padHeads(a.q, a.qp, N, H, hd, VIS.headPad);
				op.padHeads(a.k, a.kp, N, H, hd, VIS.headPad);
				op.padHeads(a.v, a.vp, N, H, hd, VIS.headPad);
				op.flashAttentionScalar(a.qp, a.kp, a.vp, a.o, H, N, VIS.headPad, 1 / Math.sqrt(hd));
				op.copyRows(a.o, a.x, N * H, hd, hd, 0, VIS.headPad);
			}
			op.matmulF16(b.projW, a.x, a.q, D, D, N, { bias: b.projB });
			op.add(a.h, a.q, N * D);

			op.layerNormAffine(a.h, b.ln2w, b.ln2b, a.x, D, N, VIS.eps);
			op.matmulF16(b.fc1W, a.x, a.ffn, F, D, N, { bias: b.fc1B });
			op.gelu(a.ffn, N * F);
			op.matmulF16(b.fc2W, a.ffn, a.q, D, F, N, { bias: b.fc2B });
			op.add(a.h, a.q, N * D);

			const dsIdx = VIS.deepstackAt.indexOf(l);
			if (dsIdx >= 0) {
				const dm = vw.deepstack[dsIdx];
				const dsOut = f32(M * VIS.outDim);
				// DeepStack merger applies LayerNorm(4*dim) AFTER spatial 2x2 merge.
				op.merge2x2(a.h, a.merged, gh, gw, D);
				op.layerNormAffine(a.merged, dm.normW, dm.normB, a.m1, 4 * D, M, VIS.eps);
				visionMergerMlp(dm.fc1W, dm.fc1B, dm.fc2W, dm.fc2B, a.m1, a.merged, dsOut, M);
				deepstack.push(dsOut);
			}
			await breathe(true);
		}
		const main = f32(M * VIS.outDim);
		// Main merger applies LayerNorm(dim) BEFORE spatial 2x2 merge.
		op.layerNormAffine(a.h, vw.g.mergerNormW, vw.g.mergerNormB, a.x, D, N, VIS.eps);
		op.merge2x2(a.x, a.merged, gh, gw, D);
		visionMergerMlp(vw.g.mergerFc1W, vw.g.mergerFc1B, vw.g.mergerFc2W, vw.g.mergerFc2B, a.merged, a.m1, main, M);
		submit();
		return { main, deepstack, tokens: M, gh: gh / 2, gw: gw / 2 };
	} finally {
		submit();
		disposeObj(a);
		disposeObj(rope);
		imgT.dispose();
		patches.dispose();
	}
}

export function buildMiniMaxPrompt(tok, prompt, seenImages = [], refItems = null) {
	const ids = [];
	const blocks = [];
	const addText = (s) => {
		if (!s) return;
		const t = tok.encode(s, true);
		for (let i = 0; i < t.length; i++) ids.push(t[i]);
	};
	let imgIdx = 0;
	const addVision = (seen) => {
		ids.push(VISION_START);
		blocks.push({ at: ids.length, rows: seen.tokens, gh: seen.gh, gw: seen.gw, idx: imgIdx++ });
		for (let j = 0; j < seen.tokens; j++) ids.push(IMAGE_PAD);
		ids.push(VISION_END);
	};

	if (refItems && refItems.length > 0) {
		const counters = { image: 0, audio: 0 };
		for (const item of refItems) {
			if (item.type === 'image') {
				counters.image++;
				addText(`<Picture ${counters.image}>: `);
				addVision(seenImages[imgIdx]);
			} else if (item.type === 'audio') {
				counters.audio++;
				addText(`<Audio ${counters.audio}>: `);
			}
		}
	} else {
		for (let i = 0; i < seenImages.length; i++) {
			addText(`<Picture ${i + 1}>: `);
			addVision(seenImages[i]);
		}
	}
	addText(prompt);
	if (ids.length === 0) ids.push(PAD_TOKEN);

	const seq = ids.length;
	const tokenTags = new Uint8Array(seq);
	tokenTags.fill(1);
	for (const b of blocks) {
		const lo = Math.max(0, b.at - 1);
		const hi = Math.min(seq - 1, b.at + b.rows);
		for (let i = lo; i <= hi; i++) tokenTags[i] = 0;
	}

	let positions = null;
	if (blocks.length > 0) {
		positions = new Int32Array(3 * seq);
		let pos = 0;
		let t = 0;
		for (const b of blocks) {
			for (; t < b.at; t++, pos++) {
				positions[3 * t] = pos;
				positions[3 * t + 1] = pos;
				positions[3 * t + 2] = pos;
			}
			for (let r = 0; r < b.gh; r++) {
				for (let c = 0; c < b.gw; c++, t++) {
					positions[3 * t] = pos;
					positions[3 * t + 1] = pos + r;
					positions[3 * t + 2] = pos + c;
				}
			}
			pos += Math.max(b.gh, b.gw);
		}
		for (; t < seq; t++, pos++) {
			positions[3 * t] = pos;
			positions[3 * t + 1] = pos;
			positions[3 * t + 2] = pos;
		}
	}
	return { ids: Uint32Array.from(ids), blocks, tokenTags, positions };
}

function loadNvfp4(m, prefix) {
	return {
		w: m.upload(`${prefix}.weight`, 'raw'),
		ws: m.upload(`${prefix}.weight_scale`, 'nvfp4_scale'),
		s2: m.floats(`${prefix}.weight_scale_2`)[0],
		pqs: m.has(`${prefix}.pre_quant_scale`) ? m.upload(`${prefix}.pre_quant_scale`, 'f32') : null,
	};
}

function disposeNvfp4(q) {
	q.w.dispose();
	q.ws.dispose();
	if (q.pqs) q.pqs.dispose();
}

// Encode a MiniMax H3 prompt (+ optional images for FL2V/Ref2V) using
// Qwen3-VL-32B NVFP4+AWQ. Returns { tensor [seq, 5120] GPU F32, n, dim, tokenTags, ids, dispose() }.
export async function encodeMiniMaxPrompt(textModelPath, prompt, opts = {}) {
	const t0 = llm.now();
	const tokDir = resolveTokenizerDir(textModelPath, opts.tokenizerDir || '');
	const tok = llm.openTokenizer(
		`${tokDir}/vocab.json`,
		`${tokDir}/merges.txt`,
		`${tokDir}/tokenizer_config.json`,
		MINIMAX_EXTRA_TOKENS,
	);
	const images = opts.images ?? [];
	const refItems = opts.refItems ?? null;
	const m = llm.open(textModelPath);
	const seen = [];
	try {
		if (images.length > 0) {
			const tv = llm.now();
			const vw = loadVisionWeights(m);
			try {
				for (const img of images) seen.push(await encodeSingleVisionImage(vw, img));
			} finally {
				disposeObj(vw);
			}
			llm.print(`  [minimax/vision] ${images.length} image(s) encoded in ${llm.since(tv)}`);
		}

		const { ids, blocks, tokenTags, positions } = buildMiniMaxPrompt(tok, prompt, seen, refItems);
		const n = ids.length;
		const dim = LM.dim;
		const qDim = LM.nHeads * LM.headDim;
		const kvDim = LM.nKvHeads * LM.headDim;

		const hidden = f32(n * dim);
		const norm = f32(n * dim);
		const q = f32(n * qDim);
		const k = f32(n * kvDim);
		const v = f32(n * kvDim);
		const attn = f32(n * qDim);
		const gate = f32(n * LM.ffn);
		const up = f32(n * LM.ffn);
		const down = f32(n * dim);
		const maxDeepRows = blocks.reduce((mx, b) => Math.max(mx, b.rows), 1);
		const deep = f32(maxDeepRows * dim);

		m.embedRows('model.embed_tokens.weight', ids, hidden, 'model.embed_tokens.weight_scale');
		for (const b of blocks) {
			copy(seen[b.idx].main, hidden, b.rows * dim * 4, 0, b.at * dim * 4);
		}
		const rope = ropeTables(n, LM.headDim, LM.ropeTheta, positions, positions ? LM.ropeSections : null);
		const cos = upload(rope.cos);
		const sin = upload(rope.sin);

		try {
			const tl = llm.now();
			for (let l = 0; l < LM.nLayers; l++) {
				const p = `model.layers.${l}.`;
				const inLn = m.upload(`${p}input_layernorm.weight`, 'f32');
				const postLn = m.upload(`${p}post_attention_layernorm.weight`, 'f32');
				const qNorm = m.upload(`${p}self_attn.q_norm.weight`, 'f32');
				const kNorm = m.upload(`${p}self_attn.k_norm.weight`, 'f32');
				const qW = loadNvfp4(m, `${p}self_attn.q_proj`);
				const kW = loadNvfp4(m, `${p}self_attn.k_proj`);
				const vW = loadNvfp4(m, `${p}self_attn.v_proj`);
				const oW = loadNvfp4(m, `${p}self_attn.o_proj`);
				const gateW = loadNvfp4(m, `${p}mlp.gate_proj`);
				const upW = loadNvfp4(m, `${p}mlp.up_proj`);
				const downW = loadNvfp4(m, `${p}mlp.down_proj`);

				op.rmsNorm(hidden, inLn, norm, dim, n, LM.eps);
				op.matmulNvfp4(qW.w, qW.ws, qW.s2, qW.pqs, norm, q, qDim, dim, n, 0, true);
				op.matmulNvfp4(kW.w, kW.ws, kW.s2, kW.pqs, norm, k, kvDim, dim, n, 0, true);
				op.matmulNvfp4(vW.w, vW.ws, vW.s2, vW.pqs, norm, v, kvDim, dim, n, 0);
				op.headNormSmall(q, qNorm, LM.nHeads, LM.headDim, n, LM.eps, true);
				op.headNormSmall(k, kNorm, LM.nKvHeads, LM.headDim, n, LM.eps);
				op.ropeNeox(q, cos, sin, LM.headDim, LM.nHeads, n, true);
				op.ropeNeox(k, cos, sin, LM.headDim, LM.nKvHeads, n);
				op.attentionCausal(q, k, v, attn, LM.headDim, LM.nKvHeads, LM.nHeads, n);
				op.matmulNvfp4(oW.w, oW.ws, oW.s2, oW.pqs, attn, norm, dim, qDim, n, 0);
				op.add(hidden, norm, n * dim);

				op.rmsNorm(hidden, postLn, norm, dim, n, LM.eps);
				op.matmulNvfp4(gateW.w, gateW.ws, gateW.s2, gateW.pqs, norm, gate, LM.ffn, dim, n, 0, true);
				op.matmulNvfp4(upW.w, upW.ws, upW.s2, upW.pqs, norm, up, LM.ffn, dim, n, 0);
				op.siluMul(gate, up, n * LM.ffn);
				op.matmulNvfp4(downW.w, downW.ws, downW.s2, downW.pqs, gate, down, dim, LM.ffn, n, 0);
				op.add(hidden, down, n * dim);

				if (l < 3) {
					for (const b of blocks) {
						const ds = seen[b.idx].deepstack;
						if (l >= ds.length) continue;
						copy(hidden, deep, b.rows * dim * 4, b.at * dim * 4);
						op.add(deep, ds[l], b.rows * dim);
						copy(deep, hidden, b.rows * dim * 4, 0, b.at * dim * 4);
					}
				}
				// Ensure streamed layer weights finish executing before disposal.
				submit();
				inLn.dispose(); postLn.dispose(); qNorm.dispose(); kNorm.dispose();
				disposeNvfp4(qW); disposeNvfp4(kW); disposeNvfp4(vW); disposeNvfp4(oW);
				disposeNvfp4(gateW); disposeNvfp4(upW); disposeNvfp4(downW);
				if ((l + 1) % 5 === 0) await breathe(false);
			}
			llm.print(`  [minimax/text] ${LM.nLayers} layers x ${n} tokens in ${llm.since(tl)} (total ${llm.since(t0)})`);
		} finally {
			for (const t of [norm, q, k, v, attn, gate, up, down, deep, cos, sin]) t.dispose();
		}
		return {
			tensor: hidden,
			n,
			dim,
			tokenTags,
			ids,
			dispose() { hidden.dispose(); },
		};
	} finally {
		for (const s of seen) {
			s.main.dispose();
			for (const d of s.deepstack) d.dispose();
		}
		m.close();
	}
}
