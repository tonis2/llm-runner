// Checkpoint discovery and BatchNorm-folding helpers for GVHMR.
//
// Expected directory layout (matches ryanrudes/gvhmr and upstream GVHMR):
//   <dir>/gvhmr/gvhmr_siga24_release.ckpt
//   <dir>/hmr2/epoch=10-step=25000.ckpt
//   <dir>/vitpose/vitpose-h-multi-coco.pth
//   <dir>/yolo/yolov8x.pt

import { llm, Model } from '/core/llm.js';
import { readTorch, tensorsIn, tableShape } from '/core/weights/torch.js';

const H = globalThis.__llm;

function pickExisting(candidates) {
	for (const p of candidates) if (p && llm.exists(p)) return p;
	return null;
}

export function resolveCheckpoints(path, { needYolo = true } = {}) {
	if (!path) throw new Error('model path is required (folder containing gvhmr/, hmr2/, vitpose/, yolo/)');
	const root = path.endsWith('.ckpt') || path.endsWith('.pth')
		? path.slice(0, Math.max(0, path.lastIndexOf('/')))
		: path.replace(/\/+$/, '');
	const gvhmr = path.endsWith('gvhmr_siga24_release.ckpt') || path.endsWith('.ckpt')
		? path
		: pickExisting([
			`${root}/gvhmr/gvhmr_siga24_release.ckpt`,
			`${root}/gvhmr_siga24_release.ckpt`,
		]);
	// If a direct .ckpt was passed, search its parent too.
	const base = path.endsWith('.ckpt') || path.endsWith('.pth')
		? root.slice(0, Math.max(0, root.lastIndexOf('/')))
		: root;
	const hmr2 = pickExisting([
		`${root}/hmr2/epoch=10-step=25000.ckpt`,
		`${base}/hmr2/epoch=10-step=25000.ckpt`,
		`${root}/hmr2a.ckpt`,
		`${base}/hmr2a.ckpt`,
	]);
	const vitpose = pickExisting([
		`${root}/vitpose/vitpose-h-multi-coco.pth`,
		`${base}/vitpose/vitpose-h-multi-coco.pth`,
		`${root}/vitpose-h-multi-coco.pth`,
		`${base}/vitpose-h-multi-coco.pth`,
	]);
	const yolo = pickExisting([
		`${root}/yolo/yolov8x.pt`,
		`${base}/yolo/yolov8x.pt`,
		`${root}/yolov8x.pt`,
		`${base}/yolov8x.pt`,
	]);
	if (!gvhmr || !llm.exists(gvhmr)) throw new Error(`GVHMR checkpoint not found under ${path} (expected gvhmr/gvhmr_siga24_release.ckpt)`);
	if (!hmr2) throw new Error(`HMR2 checkpoint not found under ${path} (expected hmr2/epoch=10-step=25000.ckpt)`);
	if (!vitpose) throw new Error(`ViTPose checkpoint not found under ${path} (expected vitpose/vitpose-h-multi-coco.pth)`);
	if (needYolo && !yolo) throw new Error(`YOLOv8x checkpoint not found under ${path} (expected yolo/yolov8x.pt)`);
	return { root, gvhmr, hmr2, vitpose, yolo };
}

// Fold BatchNorm2d into a Conv2d weight and transpose PyTorch [outC, inC, kh, kw]
// into op.conv2d layout [kh, kw, inC, outC] (F32).
export function foldBatchNormConv2d(wOihw, wBias, gamma, beta, mean, variance, eps, { outC, inC, kh, kw }) {
	const weight = new Float32Array(kh * kw * inC * outC);
	const bias = new Float32Array(outC);
	const kk = kh * kw;
	for (let oc = 0; oc < outC; oc++) {
		const s = gamma ? gamma[oc] / Math.sqrt(variance[oc] + eps) : 1;
		const b0 = wBias ? wBias[oc] : 0;
		const mu = mean ? mean[oc] : 0;
		const bt = beta ? beta[oc] : 0;
		bias[oc] = bt + (b0 - mu) * s;
		for (let ic = 0; ic < inC; ic++) {
			const srcBase = (oc * inC + ic) * kk;
			for (let ky = 0; ky < kh; ky++) {
				for (let kx = 0; kx < kw; kx++) {
					const src = srcBase + ky * kw + kx;
					const dst = ((ky * kw + kx) * inC + ic) * outC + oc;
					weight[dst] = wOihw[src] * s;
				}
			}
		}
	}
	return { weight, bias, inC, outC, k: kh, kh, kw };
}

// Transpose a plain PyTorch Conv2d weight [outC, inC, kh, kw] -> [kh, kw, inC, outC].
export function transposeConv2dWeight(wOihw, { outC, inC, kh, kw }) {
	const out = new Float32Array(kh * kw * inC * outC);
	const kk = kh * kw;
	for (let oc = 0; oc < outC; oc++) {
		for (let ic = 0; ic < inC; ic++) {
			const srcBase = (oc * inC + ic) * kk;
			for (let ky = 0; ky < kh; ky++) {
				for (let kx = 0; kx < kw; kx++) {
					out[((ky * kw + kx) * inC + ic) * outC + oc] = wOihw[srcBase + ky * kw + kx];
				}
			}
		}
	}
	return out;
}

// Fold BatchNorm2d into a ConvTranspose2d weight [inC, outC, k, k].
// NOTE: In ConvTranspose2d, axis 1 (not axis 0) is outC!
export function foldBatchNormConvTranspose2d(wIokw, wBias, gamma, beta, mean, variance, eps, { inC, outC, k }) {
	const kk = k * k;
	const scale = new Float32Array(outC);
	const bias = new Float32Array(outC);
	for (let oc = 0; oc < outC; oc++) {
		const s = gamma[oc] / Math.sqrt(variance[oc] + eps);
		scale[oc] = s;
		bias[oc] = beta[oc] + ((wBias ? wBias[oc] : 0) - mean[oc]) * s;
	}
	const weight = new Float32Array(inC * outC * kk);
	for (let ic = 0; ic < inC; ic++) {
		for (let oc = 0; oc < outC; oc++) {
			const s = scale[oc];
			const base = (ic * outC + oc) * kk;
			for (let p = 0; p < kk; p++) weight[base + p] = wIokw[base + p] * s;
		}
	}
	return { weight, bias, inC, outC, k };
}

// Strip PyTorch nn.Module internal dict wrappers from pickled Ultralytics keys.
function cleanModulePath(raw) {
	return raw
		.replace(/\._modules\./g, '.')
		.replace(/\._parameters\./g, '.')
		.replace(/\._buffers\./g, '.')
		.replace(/^_modules\./, '')
		.replace(/^_parameters\./, '')
		.replace(/^_buffers\./, '');
}

// Open yolov8x.pt as an llm.js Model with clean keys like `model.0.conv.weight`.
export function openYoloModel(path) {
	const t0 = llm.now();
	const { value, entries, root, reader } = readTorch(path);
	if (!(value instanceof Map) || !value.has('model')) {
		throw new Error(`${path} is not a YOLOv8 checkpoint (missing 'model')`);
	}
	const raw = tensorsIn(value.get('model'));
	const all = new Map();
	for (const [k, t] of raw) all.set(cleanModulePath(k), t);
	const header = {};
	const where = (t) => {
		const e = entries.get(`${root}data/${t.storage.key}`);
		if (!e) throw new Error(`${path}: storage ${t.storage.key} is missing`);
		if (e.method !== 0) throw new Error(`${path}: storage ${t.storage.key} is compressed`);
		const start = e.offset() + t.offset * t.storage.size;
		return [start, start + t.elements * t.storage.size];
	};
	for (const [name, t] of all) {
		if (!t.contiguous || !['F32', 'F16', 'BF16'].includes(t.dtype)) continue;
		header[name] = { dtype: t.dtype, shape: tableShape(t.shape), data_offsets: where(t) };
	}
	const model = new Model(path, H.modelOpen(path, JSON.stringify(header)));
	model.format = 'torch';
	model.torch = all;
	model.pickle = value;
	model.dims = (name) => {
		const t = all.get(name);
		if (!t) throw new Error(`${path} has no tensor named ${name}`);
		return t.shape.slice();
	};
	llm.print(`  YOLOv8x: ${model.tensors.size} tensors in ${path}, read in ${llm.since(t0)}`);
	return model;
}
