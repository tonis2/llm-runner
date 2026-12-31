// Native YOLOv8x person detector + ByteTrack-style multi-frame tracker for GVHMR.
//
// Reads yolov8x.pt directly via openYoloModel(), folds BatchNorm2d (eps=0.001)
// into Conv2d weights at load time, runs the 23-layer CSPDarknet+PAN+Detect
// graph on Vulkan, decodes class 0 (person) boxes on the host, associates
// tracks across frames, interpolates gaps, and applies 2x moving-average smoothing.

import { llm, f32 } from '/core/llm.js';
import * as op from '/core/ops.js';
import { submit, copy, uploadEach, breathe } from '/core/gpu.js';
import { openYoloModel, foldBatchNormConv2d, transposeConv2dWeight } from './weights.js';

const INPUT_SIZE = 640;
const BN_EPS = 0.001;
const REG_MAX = 16;

function upload(data) {
	const t = f32(data.length);
	t.buffer.write(data instanceof Float32Array ? data : Float32Array.from(data));
	return t;
}

function disposeConv(c) {
	c?.weight?.dispose();
	c?.bias?.dispose();
}

function sigmoid(x) {
	return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
}

// Convert xyxy [L, 4] -> bbx_xys [L, 3] (cx, cy, s) matching GVHMR `get_bbx_xys_from_xyxy`.
export function getBbxXysFromXyxy(xyxy, L, baseEnlarge = 1.2) {
	const out = new Float32Array(L * 3);
	const aspect = 192 / 256;
	for (let f = 0; f < L; f++) {
		const x1 = xyxy[f * 4], y1 = xyxy[f * 4 + 1], x2 = xyxy[f * 4 + 2], y2 = xyxy[f * 4 + 3];
		const cx = (x1 + x2) * 0.5;
		const cy = (y1 + y2) * 0.5;
		let w = Math.max(1, x2 - x1);
		let h = Math.max(1, y2 - y1);
		if (w > aspect * h) h = w / aspect;
		else if (w < aspect * h) w = h * aspect;
		out[f * 3] = cx;
		out[f * 3 + 1] = cy;
		out[f * 3 + 2] = Math.max(w, h) * baseEnlarge;
	}
	return out;
}

// Letterbox an 8-bit image to 640x640 (pad value 114/255) and return NCHW [3, 640, 640] F32 in [0, 1].
function letterbox(img) {
	const { width: W, height: H, channels: ch, pixels } = img;
	const scale = Math.min(INPUT_SIZE / W, INPUT_SIZE / H);
	const newW = Math.max(1, Math.round(W * scale));
	const newH = Math.max(1, Math.round(H * scale));
	const padX = Math.floor((INPUT_SIZE - newW) * 0.5);
	const padY = Math.floor((INPUT_SIZE - newH) * 0.5);
	const plane = INPUT_SIZE * INPUT_SIZE;
	const floats = new Float32Array(3 * plane);
	floats.fill(114 / 255);
	const inv255 = 1 / 255;
	const sx = W / newW, sy = H / newH;
	for (let y = 0; y < newH; y++) {
		const fy0 = Math.max(0, Math.min(H - 1, (y + 0.5) * sy - 0.5));
		const y0 = Math.floor(fy0);
		const y1 = Math.min(H - 1, y0 + 1);
		const wy = fy0 - y0;
		const dstRow = (y + padY) * INPUT_SIZE + padX;
		for (let x = 0; x < newW; x++) {
			const fx0 = Math.max(0, Math.min(W - 1, (x + 0.5) * sx - 0.5));
			const x0 = Math.floor(fx0);
			const x1 = Math.min(W - 1, x0 + 1);
			const wx = fx0 - x0;
			const w00 = (1 - wx) * (1 - wy), w01 = wx * (1 - wy), w10 = (1 - wx) * wy, w11 = wx * wy;
			const i00 = (y0 * W + x0) * ch, i01 = (y0 * W + x1) * ch;
			const i10 = (y1 * W + x0) * ch, i11 = (y1 * W + x1) * ch;
			const d = dstRow + x;
			for (let c = 0; c < 3; c++) {
				const cc = ch === 1 ? 0 : c;
				const v = w00 * pixels[i00 + cc] + w01 * pixels[i01 + cc] + w10 * pixels[i10 + cc] + w11 * pixels[i11 + cc];
				floats[c * plane + d] = v * inv255;
			}
		}
	}
	return { floats, scale, padX, padY };
}

export class YoloV8x {
	constructor(path) {
		this.path = path;
	}

	async load() {
		const t0 = llm.now();
		this.m = openYoloModel(this.path);
		const m = this.m;

		const loadConvBn = (prefix) => {
			const dims = m.dims(`${prefix}.conv.weight`); // [outC, inC, kh, kw]
			const [outC, inC, kh, kw] = dims;
			const folded = foldBatchNormConv2d(
				m.floats(`${prefix}.conv.weight`),
				m.has(`${prefix}.conv.bias`) ? m.floats(`${prefix}.conv.bias`) : null,
				m.floats(`${prefix}.bn.weight`),
				m.floats(`${prefix}.bn.bias`),
				m.floats(`${prefix}.bn.running_mean`),
				m.floats(`${prefix}.bn.running_var`),
				BN_EPS,
				{ outC, inC, kh, kw },
			);
			return { weight: upload(folded.weight), bias: upload(folded.bias), inC, outC, k: kh };
		};

		const loadPlainConv = (prefix) => {
			const [outC, inC, kh, kw] = m.dims(`${prefix}.weight`);
			const w = transposeConv2dWeight(m.floats(`${prefix}.weight`), { outC, inC, kh, kw });
			return {
				weight: upload(w),
				bias: m.has(`${prefix}.bias`) ? m.upload(`${prefix}.bias`, 'f32') : null,
				inC, outC, k: kh,
			};
		};

		const loadC2f = (idx, add) => {
			const p = `model.${idx}`;
			let n = 0;
			while (m.has(`${p}.m.${n}.cv1.conv.weight`)) n++;
			const blocks = [];
			for (let k = 0; k < n; k++) {
				blocks.push({
					cv1: loadConvBn(`${p}.m.${k}.cv1`),
					cv2: loadConvBn(`${p}.m.${k}.cv2`),
				});
			}
			const cv1 = loadConvBn(`${p}.cv1`);
			const cv2 = loadConvBn(`${p}.cv2`);
			return { cv1, cv2, blocks, add, c: cv1.outC >> 1 };
		};

		this.layers = [];
		const loadLayer = async (spec) => {
			this.layers.push(spec);
			await breathe();
		};
		await loadLayer({ kind: 'conv', c: loadConvBn('model.0'), s: 2, p: 1 });
		await loadLayer({ kind: 'conv', c: loadConvBn('model.1'), s: 2, p: 1 });
		await loadLayer({ kind: 'c2f', ...loadC2f(2, true) });
		await loadLayer({ kind: 'conv', c: loadConvBn('model.3'), s: 2, p: 1 });
		await loadLayer({ kind: 'c2f', ...loadC2f(4, true) });
		await loadLayer({ kind: 'conv', c: loadConvBn('model.5'), s: 2, p: 1 });
		await loadLayer({ kind: 'c2f', ...loadC2f(6, true) });
		await loadLayer({ kind: 'conv', c: loadConvBn('model.7'), s: 2, p: 1 });
		await loadLayer({ kind: 'c2f', ...loadC2f(8, true) });
		await loadLayer({ kind: 'sppf', cv1: loadConvBn('model.9.cv1'), cv2: loadConvBn('model.9.cv2') });
		await loadLayer({ kind: 'c2f', ...loadC2f(12, false) });
		await loadLayer({ kind: 'c2f', ...loadC2f(15, false) });
		await loadLayer({ kind: 'conv', c: loadConvBn('model.16'), s: 2, p: 1 });
		await loadLayer({ kind: 'c2f', ...loadC2f(18, false) });
		await loadLayer({ kind: 'conv', c: loadConvBn('model.19'), s: 2, p: 1 });
		await loadLayer({ kind: 'c2f', ...loadC2f(21, false) });

		this.detect = [];
		for (let s = 0; s < 3; s++) {
			this.detect.push({
				stride: 8 << s,
				box0: loadConvBn(`model.22.cv2.${s}.0`),
				box1: loadConvBn(`model.22.cv2.${s}.1`),
				box2: loadPlainConv(`model.22.cv2.${s}.2`),
				cls0: loadConvBn(`model.22.cv3.${s}.0`),
				cls1: loadConvBn(`model.22.cv3.${s}.1`),
				cls2: loadPlainConv(`model.22.cv3.${s}.2`),
			});
			await breathe();
		}
		this.m.close();
		this.m = null;
		llm.print(`  YOLOv8x weights folded & loaded in ${llm.since(t0)}`);
	}

	dispose() {
		for (const l of this.layers ?? []) {
			if (l.kind === 'conv') disposeConv(l.c);
			else if (l.kind === 'sppf') { disposeConv(l.cv1); disposeConv(l.cv2); }
			else if (l.kind === 'c2f') {
				disposeConv(l.cv1); disposeConv(l.cv2);
				for (const b of l.blocks) { disposeConv(b.cv1); disposeConv(b.cv2); }
			}
		}
		for (const d of this.detect ?? []) {
			disposeConv(d.box0); disposeConv(d.box1); disposeConv(d.box2);
			disposeConv(d.cls0); disposeConv(d.cls1); disposeConv(d.cls2);
		}
		this.m?.close();
		this.layers = this.detect = this.m = null;
	}

	// Returns [{ box: [x1, y1, x2, y2], score }] for class 0 (person).
	detectImage(img, { conf = 0.2, iou = 0.45 } = {}) {
		const { floats, scale, padX, padY } = letterbox(img);
		const temps = [];
		const alloc = (n) => { const t = f32(n); temps.push(t); return t; };
		const convAct = (conv, x, h, w, s = 1, p = 0) => {
			const oh = Math.floor((h + 2 * p - conv.k) / s) + 1;
			const ow = Math.floor((w + 2 * p - conv.k) / s) + 1;
			const y = alloc(conv.outC * oh * ow);
			op.conv2d(conv, x, y, h, w, s, p, { h: oh, w: ow });
			op.silu(y, conv.outC * oh * ow);
			return { t: y, h: oh, w: ow, c: conv.outC };
		};
		const convPlain = (conv, x, h, w) => {
			const y = alloc(conv.outC * h * w);
			op.conv2d(conv, x, y, h, w, 1, 0, { h, w });
			return { t: y, h, w, c: conv.outC };
		};
		const runC2f = (l, inp) => {
			const y = convAct(l.cv1, inp.t, inp.h, inp.w, 1, 0);
			const hw = inp.h * inp.w;
			const c = l.c;
			const totalChunks = 2 + l.blocks.length;
			const cat = alloc(totalChunks * c * hw);
			copy(y.t, cat, c * hw * 4, 0, 0);
			copy(y.t, cat, c * hw * 4, c * hw * 4, c * hw * 4);
			let cur = y.t.view(c * hw * 4, c * hw * 4);
			for (let k = 0; k < l.blocks.length; k++) {
				const b = l.blocks[k];
				const h1 = convAct(b.cv1, cur, inp.h, inp.w, 1, 1);
				const h2 = convAct(b.cv2, h1.t, inp.h, inp.w, 1, 1);
				if (l.add) op.add(h2.t, cur, c * hw);
				copy(h2.t, cat, c * hw * 4, 0, (2 + k) * c * hw * 4);
				cur = h2.t;
			}
			return convAct(l.cv2, cat, inp.h, inp.w, 1, 0);
		};
		const concat2 = (a, b) => {
			const hw = a.h * a.w;
			const out = alloc((a.c + b.c) * hw);
			copy(a.t, out, a.c * hw * 4, 0, 0);
			copy(b.t, out, b.c * hw * 4, 0, a.c * hw * 4);
			return { t: out, h: a.h, w: a.w, c: a.c + b.c };
		};
		const upsample = (a) => {
			const out = alloc(a.c * a.h * a.w * 4);
			op.upsample2x(a.t, out, a.c, a.h, a.w);
			return { t: out, h: a.h * 2, w: a.w * 2, c: a.c };
		};

		try {
			const x0 = alloc(floats.length);
			x0.buffer.write(floats);
			const L = this.layers;
			let cur = { t: x0, h: INPUT_SIZE, w: INPUT_SIZE, c: 3 };
			cur = convAct(L[0].c, cur.t, cur.h, cur.w, 2, 1);
			cur = convAct(L[1].c, cur.t, cur.h, cur.w, 2, 1);
			cur = runC2f(L[2], cur);
			cur = convAct(L[3].c, cur.t, cur.h, cur.w, 2, 1);
			const p3b = cur = runC2f(L[4], cur);
			cur = convAct(L[5].c, cur.t, cur.h, cur.w, 2, 1);
			const p4b = cur = runC2f(L[6], cur);
			cur = convAct(L[7].c, cur.t, cur.h, cur.w, 2, 1);
			cur = runC2f(L[8], cur);

			// SPPF (layer 9)
			const sp = L[9];
			const sx = convAct(sp.cv1, cur.t, cur.h, cur.w, 1, 0);
			const hw5 = sx.h * sx.w;
			const m1 = alloc(sx.c * hw5), m2 = alloc(sx.c * hw5), m3 = alloc(sx.c * hw5);
			op.maxPool2d(sx.t, m1, sx.c, sx.h, sx.w, 5, 1, 2);
			op.maxPool2d(m1, m2, sx.c, sx.h, sx.w, 5, 1, 2);
			op.maxPool2d(m2, m3, sx.c, sx.h, sx.w, 5, 1, 2);
			const scat = alloc(4 * sx.c * hw5);
			copy(sx.t, scat, sx.c * hw5 * 4, 0, 0);
			copy(m1, scat, sx.c * hw5 * 4, 0, sx.c * hw5 * 4);
			copy(m2, scat, sx.c * hw5 * 4, 0, 2 * sx.c * hw5 * 4);
			copy(m3, scat, sx.c * hw5 * 4, 0, 3 * sx.c * hw5 * 4);
			const p5b = convAct(sp.cv2, scat, sx.h, sx.w, 1, 0);

			// Neck
			const n12 = runC2f(L[10], concat2(upsample(p5b), p4b));
			const d0 = runC2f(L[11], concat2(upsample(n12), p3b));
			const c16 = convAct(L[12].c, d0.t, d0.h, d0.w, 2, 1);
			const d1 = runC2f(L[13], concat2(c16, n12));
			const c19 = convAct(L[14].c, d1.t, d1.h, d1.w, 2, 1);
			const d2 = runC2f(L[15], concat2(c19, p5b));

			const feats = [d0, d1, d2];
			const heads = feats.map((ft, s) => {
				const d = this.detect[s];
				const b0 = convAct(d.box0, ft.t, ft.h, ft.w, 1, 1);
				const b1 = convAct(d.box1, b0.t, b0.h, b0.w, 1, 1);
				const b2 = convPlain(d.box2, b1.t, b1.h, b1.w);
				const c0 = convAct(d.cls0, ft.t, ft.h, ft.w, 1, 1);
				const c1 = convAct(d.cls1, c0.t, c0.h, c0.w, 1, 1);
				const c2 = convPlain(d.cls2, c1.t, c1.h, c1.w);
				return { h: ft.h, w: ft.w, stride: d.stride, box: b2.t, cls: c2.t };
			});
			submit();

			// Decode only class 0 (person) and DFL boxes on host.
			const cands = [];
			const bins = new Float32Array(REG_MAX);
			for (const hd of heads) {
				const hw = hd.h * hd.w;
				// Read channel 0 (person class logits) only!
				const cls0 = new Float32Array(hd.cls.buffer.readBytes(0, hw * 4).buffer);
				let boxData = null;
				for (let i = 0; i < hw; i++) {
					const score = sigmoid(cls0[i]);
					if (score < conf) continue;
					if (!boxData) boxData = new Float32Array(hd.box.buffer.readBytes(0, 64 * hw * 4).buffer);
					const gx = i % hd.w;
					const gy = Math.floor(i / hd.w);
					const dist = [0, 0, 0, 0];
					for (let side = 0; side < 4; side++) {
						let maxV = -Infinity;
						for (let b = 0; b < REG_MAX; b++) {
							const v = boxData[(side * REG_MAX + b) * hw + i];
							bins[b] = v;
							if (v > maxV) maxV = v;
						}
						let sumE = 0, expB = 0;
						for (let b = 0; b < REG_MAX; b++) {
							const e = Math.exp(bins[b] - maxV);
							sumE += e;
							expB += e * b;
						}
						dist[side] = expB / sumE;
					}
					const x1 = Math.max(0, Math.min(img.width, ((gx + 0.5 - dist[0]) * hd.stride - padX) / scale));
					const y1 = Math.max(0, Math.min(img.height, ((gy + 0.5 - dist[1]) * hd.stride - padY) / scale));
					const x2 = Math.max(0, Math.min(img.width, ((gx + 0.5 + dist[2]) * hd.stride - padX) / scale));
					const y2 = Math.max(0, Math.min(img.height, ((gy + 0.5 + dist[3]) * hd.stride - padY) / scale));
					if (x2 > x1 + 2 && y2 > y1 + 2) cands.push({ box: [x1, y1, x2, y2], score });
				}
			}
			return nms(cands, iou);
		} finally {
			submit();
			for (const t of temps) t.dispose();
		}
	}
}

function boxIou(a, b) {
	const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
	const x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
	const iw = Math.max(0, x2 - x1), ih = Math.max(0, y2 - y1);
	const inter = iw * ih;
	const ua = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
	const ub = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
	return inter / Math.max(1e-6, ua + ub - inter);
}

function nms(cands, iouThr) {
	cands.sort((a, b) => b.score - a.score);
	const kept = [];
	for (const c of cands) {
		if (kept.every((k) => boxIou(k.box, c.box) < iouThr)) kept.push(c);
	}
	return kept;
}

// ByteTrack-style greedy two-stage association across all frames.
function associateTracks(detections, { highThr = 0.5, lowThr = 0.2, maxAge = 30 } = {}) {
	let nextId = 1;
	const tracks = []; // { id, box, vel, age, history: [{ frame, box }] }
	const active = [];

	const predictBox = (tr) => {
		const [x1, y1, x2, y2] = tr.box;
		const [vx, vy] = tr.vel;
		return [x1 + vx, y1 + vy, x2 + vx, y2 + vy];
	};
	const matchGreedy = (trList, detList, minIou = 0.2) => {
		const pairs = [];
		for (let ti = 0; ti < trList.length; ti++) {
			const pb = predictBox(trList[ti]);
			for (let di = 0; di < detList.length; di++) {
				const iou = boxIou(pb, detList[di].box);
				if (iou >= minIou) pairs.push({ ti, di, iou });
			}
		}
		pairs.sort((a, b) => b.iou - a.iou);
		const usedT = new Set(), usedD = new Set(), matches = [];
		for (const p of pairs) {
			if (usedT.has(p.ti) || usedD.has(p.di)) continue;
			usedT.add(p.ti); usedD.add(p.di);
			matches.push(p);
		}
		return {
			matches,
			unmatchedT: trList.filter((_, i) => !usedT.has(i)),
			unmatchedD: detList.filter((_, i) => !usedD.has(i)),
		};
	};
	const updateTrack = (tr, frame, box) => {
		const pcx = (tr.box[0] + tr.box[2]) * 0.5, pcy = (tr.box[1] + tr.box[3]) * 0.5;
		const cx = (box[0] + box[2]) * 0.5, cy = (box[1] + box[3]) * 0.5;
		const dt = Math.max(1, tr.age + 1);
		tr.vel = [(cx - pcx) / dt, (cy - pcy) / dt];
		tr.box = box.slice();
		tr.age = 0;
		tr.history.push({ frame, box: box.slice() });
	};

	for (let f = 0; f < detections.length; f++) {
		const high = detections[f].filter((d) => d.score >= highThr);
		const low = detections[f].filter((d) => d.score >= lowThr && d.score < highThr);
		const m1 = matchGreedy(active, high, 0.2);
		for (const { ti, di } of m1.matches) updateTrack(active[ti], f, high[di].box);
		const m2 = matchGreedy(m1.unmatchedT, low, 0.3);
		for (const { ti, di } of m2.matches) updateTrack(m1.unmatchedT[ti], f, low[di].box);
		for (const tr of m2.unmatchedT) tr.age++;
		for (const d of m1.unmatchedD) {
			const tr = { id: nextId++, box: d.box.slice(), vel: [0, 0], age: 0, history: [{ frame: f, box: d.box.slice() }] };
			tracks.push(tr);
			active.push(tr);
		}
		for (let i = active.length - 1; i >= 0; i--) if (active[i].age > maxAge) active.splice(i, 1);
	}
	return tracks;
}

function movingAverageSmooth(xyxy, L, win = 5) {
	const half = win >> 1;
	const out = new Float32Array(L * 4);
	for (let f = 0; f < L; f++) {
		let sum = 0;
		let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
		for (let k = -half; k <= half; k++) {
			const idx = f + k < 0 ? 0 : (f + k >= L ? L - 1 : f + k);
			s0 += xyxy[idx * 4]; s1 += xyxy[idx * 4 + 1]; s2 += xyxy[idx * 4 + 2]; s3 += xyxy[idx * 4 + 3];
			sum++;
		}
		out[f * 4] = s0 / sum; out[f * 4 + 1] = s1 / sum; out[f * 4 + 2] = s2 / sum; out[f * 4 + 3] = s3 / sum;
	}
	return out;
}

// Track the primary person (or the track best matching `bbox` on frame 0).
// Returns { bbxXyxy Float32Array [L, 4], bbxXys Float32Array [L, 3] }.
export async function trackPerson(source, yolo, { bbox = null, conf = 0.5, onFrame = null } = {}) {
	const L = source.count, W = source.width, H = source.height;
	const detections = new Array(L);
	for (let f = 0; f < L; f++) {
		const img = source.read(f);
		detections[f] = yolo.detectImage(img, { conf: 0.2, iou: 0.45 });
		if (onFrame) await onFrame(f + 1, L);
	}

	let tracks = associateTracks(detections, { highThr: conf, lowThr: 0.2, maxAge: 30 });
	if (tracks.length === 0) {
		tracks = associateTracks(detections, { highThr: 0.25, lowThr: 0.15, maxAge: 30 });
	}
	let chosen = null;
	if (tracks.length > 0) {
		if (bbox) {
			let bestScore = -1;
			for (const tr of tracks) {
				const f0 = tr.history[0];
				const score = f0.frame < 10 ? boxIou(f0.box, bbox) : 0;
				if (score > bestScore) { bestScore = score; chosen = tr; }
			}
			if (bestScore < 0.05) chosen = null;
		}
		if (!chosen) {
			let bestArea = -1;
			for (const tr of tracks) {
				let area = 0;
				for (const h of tr.history) area += ((h.box[2] - h.box[0]) * (h.box[3] - h.box[1])) / (W * H);
				if (area > bestArea) { bestArea = area; chosen = tr; }
			}
		}
	}

	const xyxy = new Float32Array(L * 4);
	if (!chosen) {
		const fallback = bbox ?? [0, 0, W, H];
		llm.print('  YOLOv8x: no person track found; using fallback box');
		for (let f = 0; f < L; f++) xyxy.set(fallback, f * 4);
	} else {
		const hist = chosen.history;
		const seen = new Int32Array(L).fill(-1);
		hist.forEach((h, i) => { seen[h.frame] = i; });
		// Linearly interpolate missing interior frames and hold edge frames.
		for (let f = 0; f < L; f++) {
			if (seen[f] >= 0) {
				xyxy.set(hist[seen[f]].box, f * 4);
			} else if (f < hist[0].frame) {
				xyxy.set(hist[0].box, f * 4);
			} else if (f > hist[hist.length - 1].frame) {
				xyxy.set(hist[hist.length - 1].box, f * 4);
			} else {
				let prev = f - 1;
				while (seen[prev] < 0) prev--;
				let next = f + 1;
				while (seen[next] < 0) next++;
				const t = (f - prev) / (next - prev);
				const a = hist[seen[prev]].box, b = hist[seen[next]].box;
				for (let k = 0; k < 4; k++) xyxy[f * 4 + k] = a[k] + (b[k] - a[k]) * t;
			}
		}
		// Match GVHMR tracker.py: 2 passes of 5-frame moving average smoothing.
		const s1 = movingAverageSmooth(xyxy, L, 5);
		const s2 = movingAverageSmooth(s1, L, 5);
		xyxy.set(s2);
		llm.print(`  YOLOv8x: selected track #${chosen.id} (${hist.length}/${L} detected frames)`);
	}
	return { bbxXyxy: xyxy, bbxXys: getBbxXysFromXyxy(xyxy, L, 1.2) };
}
