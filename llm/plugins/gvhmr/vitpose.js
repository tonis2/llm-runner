// ViTPose-Huge 2D COCO-17 keypoint extractor for GVHMR.
//
// Backbone: ViTHuge (`backbone.*`, 192x256 -> [192, 1280] -> [1280, 16, 12])
// Head:     ConvTranspose2d(1280->256, k=4, s=2, p=1) + BN + ReLU  -> [256, 32, 24]
//           ConvTranspose2d(256->256, k=4, s=2, p=1) + BN + ReLU   -> [256, 64, 48]
//           Conv2d(256->17, k=1, s=1, p=0)                         -> [17, 64, 48]
// Decode:   flip-test averaging + DARK/UDP sub-pixel refinement + image mapping.

import { llm, f32 } from '/core/llm.js';
import { openTorch } from '/core/weights/torch.js';
import * as op from '/core/ops.js';
import { submit } from '/core/gpu.js';
import { ViTHuge, GRID_H, GRID_W, TOKENS, uploadImage, warpCrop192 } from './vit_huge.js';
import { foldBatchNormConvTranspose2d, transposeConv2dWeight } from './weights.js';

export const HM_W = 48;
export const HM_H = 64;
export const NUM_KP = 17;

const FLIP_PAIRS = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10], [11, 12], [13, 14], [15, 16]];
const COCO_LINKS = [
	[0, 1], [0, 2], [1, 3], [2, 4],
	[5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
	[5, 11], [6, 12], [11, 12],
	[11, 13], [13, 15], [12, 14], [14, 16],
];

function upload(data) {
	const t = f32(data.length);
	t.buffer.write(data instanceof Float32Array ? data : Float32Array.from(data));
	return t;
}

// 3x3 Gaussian blur (sigma = 0.8, matching cv2.GaussianBlur(hm, (3, 3), 0))
// with BORDER_REFLECT_101.
function gaussianBlur3x3(src, out, w, h) {
	const s = 0.8;
	const k0 = Math.exp(-1 / (2 * s * s));
	const k1 = 1;
	const sum = 4 * k0 * k0 + 4 * k0 + 1;
	const wc = k1 / sum, ws = k0 / sum, wd = (k0 * k0) / sum;
	const r101 = (i, n) => (i < 0 ? -i : (i >= n ? 2 * n - 2 - i : i));
	for (let y = 0; y < h; y++) {
		const ym = r101(y - 1, h) * w, y0 = y * w, yp = r101(y + 1, h) * w;
		for (let x = 0; x < w; x++) {
			const xm = r101(x - 1, w), xp = r101(x + 1, w);
			out[y0 + x] =
				wd * (src[ym + xm] + src[ym + xp] + src[yp + xm] + src[yp + xp]) +
				ws * (src[ym + x] + src[yp + x] + src[y0 + xm] + src[y0 + xp]) +
				wc * src[y0 + x];
		}
	}
}

// Exact port of mmpose/GVHMR `keypoints_from_heatmaps(..., use_udp=True)`.
// `heatmaps` is Float32Array [17, 64, 48]. Returns Float32Array [17 * 3] (x, y, conf).
export function decodeHeatmapsUdp(heatmaps, bbxXys) {
	const size = HM_W * HM_H;
	const blur = new Float32Array(size);
	const logHm = new Float32Array(size);
	const out = new Float32Array(NUM_KP * 3);
	const [cx, cy, bbxS] = bbxXys;
	const scaleX = bbxS * (24 / 32);
	const scaleY = bbxS;

	for (let j = 0; j < NUM_KP; j++) {
		const hm = heatmaps.subarray(j * size, (j + 1) * size);
		// Argmax before blur (matches _get_max_preds in kp2d_utils.py).
		let maxVal = -Infinity, maxIdx = 0;
		for (let i = 0; i < size; i++) {
			if (hm[i] > maxVal) { maxVal = hm[i]; maxIdx = i; }
		}
		let px = maxVal > 0 ? maxIdx % HM_W : -1;
		let py = maxVal > 0 ? Math.floor(maxIdx / HM_W) : -1;
		if (px >= 0 && py >= 0) {
			gaussianBlur3x3(hm, blur, HM_W, HM_H);
			for (let i = 0; i < size; i++) {
				const v = blur[i] < 0.001 ? 0.001 : (blur[i] > 50 ? 50 : blur[i]);
				logHm[i] = Math.log(v);
			}
			const at = (x, y) => {
				const cxp = x < 0 ? 0 : (x >= HM_W ? HM_W - 1 : x);
				const cyp = y < 0 ? 0 : (y >= HM_H ? HM_H - 1 : y);
				return logHm[cyp * HM_W + cxp];
			};
			const i0 = at(px, py);
			const ix1 = at(px + 1, py);
			const ix1_ = at(px - 1, py);
			const iy1 = at(px, py + 1);
			const iy1_ = at(px, py - 1);
			const ix1y1 = at(px + 1, py + 1);
			const ix1_y1_ = at(px - 1, py - 1);
			const dx = 0.5 * (ix1 - ix1_);
			const dy = 0.5 * (iy1 - iy1_);
			const dxx = ix1 - 2 * i0 + ix1_;
			const dyy = iy1 - 2 * i0 + iy1_;
			const dxy = 0.5 * (ix1y1 - ix1 - iy1 + i0 + i0 - ix1_ - iy1_ + ix1_y1_);
			const eps = 1.1920929e-7;
			const a = dxx + eps, d = dyy + eps, b = dxy;
			const det = a * d - b * b;
			if (Math.abs(det) > 1e-12) {
				const ox = (d * dx - b * dy) / det;
				const oy = (-b * dx + a * dy) / det;
				if (Math.abs(ox) < 2 && Math.abs(oy) < 2) {
					px -= ox;
					py -= oy;
				}
			}
		}
		out[j * 3] = px * (scaleX / (HM_W - 1)) + cx - scaleX * 0.5;
		out[j * 3 + 1] = py * (scaleY / (HM_H - 1)) + cy - scaleY * 0.5;
		out[j * 3 + 2] = maxVal;
	}
	return out;
}

export class ViTPose {
	constructor(path, { linear = 'q8', flipTest = true } = {}) {
		this.path = path;
		this.linear = linear;
		this.flipTest = flipTest;
	}

	async load() {
		const t0 = llm.now();
		this.m = openTorch(this.path, { select: (v) => (v instanceof Map && v.has('state_dict') ? v.get('state_dict') : v) });
		this.backbone = new ViTHuge(this.m, { prefix: 'backbone.', linear: this.linear, label: 'ViTPose-H' });
		await this.backbone.load();

		const m = this.m;
		const loadDeconv = (cIdx, bnIdx, inC, outC) => {
			const folded = foldBatchNormConvTranspose2d(
				m.floats(`keypoint_head.deconv_layers.${cIdx}.weight`),
				null,
				m.floats(`keypoint_head.deconv_layers.${bnIdx}.weight`),
				m.floats(`keypoint_head.deconv_layers.${bnIdx}.bias`),
				m.floats(`keypoint_head.deconv_layers.${bnIdx}.running_mean`),
				m.floats(`keypoint_head.deconv_layers.${bnIdx}.running_var`),
				1e-5,
				{ inC, outC, k: 4 },
			);
			return { weight: upload(folded.weight), bias: upload(folded.bias), inC, outC, k: 4 };
		};
		this.d1 = loadDeconv(0, 1, this.backbone.dim, 256);
		this.d2 = loadDeconv(3, 4, 256, 256);
		const fw = transposeConv2dWeight(m.floats('keypoint_head.final_layer.weight'), { outC: NUM_KP, inC: 256, kh: 1, kw: 1 });
		this.finalConv = { weight: upload(fw), bias: m.upload('keypoint_head.final_layer.bias', 'f32'), inC: 256, outC: NUM_KP, k: 1 };
		this.act = {
			feat: f32(this.backbone.dim * TOKENS),
			h1: f32(256 * 32 * 24),
			h2: f32(256 * HM_H * HM_W),
			hm: f32(NUM_KP * HM_H * HM_W),
		};
		llm.print(`  ViTPose-H head loaded in ${llm.since(t0)}`);
	}

	dispose() {
		this.backbone?.dispose();
		for (const c of [this.d1, this.d2, this.finalConv]) {
			c?.weight?.dispose();
			c?.bias?.dispose();
		}
		for (const t of Object.values(this.act ?? {})) t?.dispose();
		this.m?.close();
		this.backbone = this.d1 = this.d2 = this.finalConv = this.act = this.m = null;
	}

	async runHeatmap(inputTensor) {
		const D = this.backbone.dim;
		const tokens = await this.backbone.encode(inputTensor);
		const a = this.act;
		op.transposeChannelSpatial(tokens, a.feat, D, TOKENS, 1);
		op.convTranspose2d(this.d1, a.feat, a.h1, GRID_H, GRID_W, 2, 1);
		op.relu(a.h1, 256 * 32 * 24);
		op.convTranspose2d(this.d2, a.h1, a.h2, 32, 24, 2, 1);
		op.relu(a.h2, 256 * HM_H * HM_W);
		op.conv2d(this.finalConv, a.h2, a.hm, HM_H, HM_W, 1, 0, { h: HM_H, w: HM_W });
		submit();
		return new Float32Array(a.hm.buffer.readBytes(0, NUM_KP * HM_H * HM_W * 4).buffer);
	}

	async extractFrame(img, bbxXys) {
		const imgGpu = uploadImage(img);
		try {
			const crop = warpCrop192(imgGpu, img, bbxXys, { flip: false });
			let hm;
			try {
				hm = await this.runHeatmap(crop);
			} finally {
				crop.dispose();
			}
			if (this.flipTest) {
				const cropFlip = warpCrop192(imgGpu, img, bbxXys, { flip: true });
				let hmF;
				try {
					hmF = await this.runHeatmap(cropFlip);
				} finally {
					cropFlip.dispose();
				}
				const size = HM_W * HM_H;
				const swap = new Int32Array(NUM_KP);
				for (let j = 0; j < NUM_KP; j++) swap[j] = j;
				for (const [l, r] of FLIP_PAIRS) { swap[l] = r; swap[r] = l; }
				const avg = new Float32Array(NUM_KP * size);
				for (let j = 0; j < NUM_KP; j++) {
					const sj = swap[j];
					const dst = j * size, src = sj * size;
					for (let y = 0; y < HM_H; y++) {
						const row = y * HM_W;
						for (let x = 0; x < HM_W; x++) {
							avg[dst + row + x] = 0.5 * (hm[dst + row + x] + hmF[src + row + (HM_W - 1 - x)]);
						}
					}
				}
				hm = avg;
			}
			return decodeHeatmapsUdp(hm, bbxXys);
		} finally {
			imgGpu.dispose();
		}
	}

	// Extracts COCO-17 keypoints for all frames -> Float32Array [F, 17, 3].
	async extractAll(source, bbxXys, { onFrame = null } = {}) {
		const F = source.count;
		const out = new Float32Array(F * NUM_KP * 3);
		for (let i = 0; i < F; i++) {
			const img = source.read(i);
			const kp = await this.extractFrame(img, bbxXys.subarray(i * 3, i * 3 + 3));
			out.set(kp, i * NUM_KP * 3);
			if (onFrame) await onFrame(i + 1, F);
		}
		return out;
	}
}

// Overlay bbox and COCO-17 skeleton onto a copy of `img` for visual QA.
export function drawKeypoints(img, kp2d, bbxXyxy = null, confThr = 0.3) {
	const { width: W, height: H, channels: C } = img;
	const pixels = new Uint8Array(img.pixels);
	const dot = (x, y, r, g, b, rad = 2) => {
		const ix = Math.round(x), iy = Math.round(y);
		for (let dy = -rad; dy <= rad; dy++) {
			const py = iy + dy;
			if (py < 0 || py >= H) continue;
			for (let dx = -rad; dx <= rad; dx++) {
				const px = ix + dx;
				if (px < 0 || px >= W) continue;
				const o = (py * W + px) * C;
				pixels[o] = r; pixels[o + 1] = g; pixels[o + 2] = b;
			}
		}
	};
	const line = (x0, y0, x1, y1, r, g, b, rad = 1) => {
		const n = Math.max(1, Math.ceil(Math.hypot(x1 - x0, y1 - y0)));
		for (let k = 0; k <= n; k++) {
			const t = k / n;
			dot(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, r, g, b, rad);
		}
	};
	if (bbxXyxy) {
		const [x1, y1, x2, y2] = bbxXyxy;
		line(x1, y1, x2, y1, 255, 180, 60, 1);
		line(x2, y1, x2, y2, 255, 180, 60, 1);
		line(x2, y2, x1, y2, 255, 180, 60, 1);
		line(x1, y2, x1, y1, 255, 180, 60, 1);
	}
	for (const [a, b] of COCO_LINKS) {
		const ca = kp2d[a * 3 + 2], cb = kp2d[b * 3 + 2];
		if (ca >= confThr && cb >= confThr) {
			line(kp2d[a * 3], kp2d[a * 3 + 1], kp2d[b * 3], kp2d[b * 3 + 1], 40, 230, 120, 1);
		}
	}
	for (let j = 0; j < NUM_KP; j++) {
		if (kp2d[j * 3 + 2] >= confThr) {
			const isLeft = j % 2 === 1;
			dot(kp2d[j * 3], kp2d[j * 3 + 1], isLeft ? 70 : 255, isLeft ? 180 : 90, isLeft ? 255 : 90, 3);
		}
	}
	return { width: W, height: H, channels: C, pixels };
}
