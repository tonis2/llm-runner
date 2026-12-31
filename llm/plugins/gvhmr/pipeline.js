// Shared GVHMR pipeline orchestration (imported by both main.js and nodes.js,
// without calling llm.plugin).

import { llm } from '/core/llm.js';
import { motionGlb } from '/core/motion/glb.js';
import { motionBvh } from '/core/motion/bvh.js';
import { resolveCheckpoints } from './weights.js';
import { openFrameSource } from './video.js';
import { YoloV8x, trackPerson, getBbxXysFromXyxy } from './yolo.js';
import { ViTPose, drawKeypoints } from './vitpose.js';
import { Hmr2Extractor } from './hmr2.js';
import { estimateCameraMotion } from './vo.js';
import { GvhmrModel } from './gvhmr.js';
import {
	decodePredX, computeTranslFullCam, rolloutGlobal,
	ppStaticJoint, ppStaticJointCam, processIk, toMotionClip,
} from './postprocess.js';

const round = (v, d = 5) => Number(v.toFixed(d));

export function parseBox(v) {
	if (v === undefined || v === null || v === '') return null;
	const list = Array.isArray(v) ? v.map(Number) : String(v).split(',').map(Number);
	if (list.length !== 4 || list.some((x) => !Number.isFinite(x))) {
		throw new Error(`bbox wants x1,y1,x2,y2, got ${v}`);
	}
	return list;
}

export function buildCameraIntrinsics(width, height, { focal = 0, fMm = 0 } = {}) {
	let f;
	if (focal > 0) f = Number(focal);
	else if (fMm > 0) f = (Math.hypot(width, height) / Math.hypot(24, 36)) * Number(fMm);
	else f = Math.hypot(width, height);
	return [f, f, width * 0.5, height * 0.5];
}

function boxFromKp(kp, W, H) {
	let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity, count = 0;
	for (let j = 0; j < 17; j++) {
		if (kp[j * 3 + 2] < 0.3) continue;
		const x = kp[j * 3], y = kp[j * 3 + 1];
		if (x < x1) x1 = x; if (x > x2) x2 = x;
		if (y < y1) y1 = y; if (y > y2) y2 = y;
		count++;
	}
	if (count < 4 || x2 <= x1 + 4 || y2 <= y1 + 4) return null;
	const bw = x2 - x1, bh = y2 - y1;
	return [
		Math.max(0, x1 - 0.1 * bw),
		Math.max(0, y1 - 0.15 * bh),
		Math.min(W, x2 + 0.1 * bw),
		Math.min(H, y2 + 0.05 * bh),
	];
}

// Keypoint-guided single-person tracker fallback (when tracker='keypoint').
async function trackWithKeypoints(source, vitpose, { bbox = null, onFrame = null } = {}) {
	const L = source.count, W = source.width, H = source.height;
	const xyxy = new Float32Array(L * 4);
	const xys = new Float32Array(L * 3);
	const kp2d = new Float32Array(L * 17 * 3);
	let box = bbox ? bbox.slice() : [0, 0, W, H];
	for (let f = 0; f < L; f++) {
		const img = source.read(f);
		if (f === 0 && !bbox) {
			const xys0 = getBbxXysFromXyxy(Float32Array.from(box), 1, 1.2);
			const kp0 = await vitpose.extractFrame(img, xys0);
			const found = boxFromKp(kp0, W, H);
			if (found) box = found;
		}
		const bxys = getBbxXysFromXyxy(Float32Array.from(box), 1, 1.2);
		const kp = await vitpose.extractFrame(img, bxys);
		xyxy.set(box, f * 4);
		xys.set(bxys, f * 3);
		kp2d.set(kp, f * 17 * 3);
		const next = boxFromKp(kp, W, H);
		if (next) box = next;
		if (onFrame) await onFrame(f + 1, L);
	}
	return { bbxXyxy: xyxy, bbxXys: xys, kp2d };
}

// Run full GVHMR inference sequentially, keeping peak VRAM low.
export async function runGvhmrPipeline({
	modelPath, videoPath, linear = 'q8', tracker = 'yolo',
	staticCam = false, fMm = 0, focal = 0, bbox = null,
	first = 0, count = 0, stride = 1, fps = 0,
	postproc = true, facing = 'forward', flipTest = true,
	onProgress = null,
}) {
	const needYolo = tracker !== 'keypoint';
	const ckpts = resolveCheckpoints(modelPath, { needYolo });
	const source = openFrameSource(videoPath, { first, count, stride, fps: fps > 0 ? fps : null });
	const L = source.count;
	const K = buildCameraIntrinsics(source.width, source.height, { focal, fMm });
	const totalSteps = needYolo ? L * 4 : L * 3;
	let done = 0;
	const bump = (k, label) => onProgress?.(done + k, totalSteps, label);

	llm.print(`  GVHMR input: ${source.path} (${L} frames, ${source.width}x${source.height} @ ${source.fps.toFixed(2)} fps, static_cam=${staticCam}, tracker=${tracker})`);

	let bbxXyxy, bbxXys, kp2d;
	if (needYolo) {
		const yolo = new YoloV8x(ckpts.yolo);
		await yolo.load();
		try {
			const res = await trackPerson(source, yolo, {
				bbox, onFrame: (k) => bump(k, 'track'),
			});
			bbxXyxy = res.bbxXyxy;
			bbxXys = res.bbxXys;
		} finally {
			yolo.dispose();
		}
		done += L;
	}

	const vitpose = new ViTPose(ckpts.vitpose, { linear, flipTest });
	await vitpose.load();
	try {
		if (!needYolo) {
			const res = await trackWithKeypoints(source, vitpose, {
				bbox, onFrame: (k) => bump(k, 'vitpose'),
			});
			bbxXyxy = res.bbxXyxy;
			bbxXys = res.bbxXys;
			kp2d = res.kp2d;
		} else {
			kp2d = await vitpose.extractAll(source, bbxXys, {
				onFrame: (k) => bump(k, 'vitpose'),
			});
		}
	} finally {
		vitpose.dispose();
	}
	done += L;

	const hmr2 = new Hmr2Extractor(ckpts.hmr2, { linear });
	await hmr2.load();
	let imgSeq;
	try {
		imgSeq = await hmr2.extractAll(source, bbxXys, {
			onFrame: (k) => bump(k, 'hmr2'),
		});
	} finally {
		hmr2.dispose();
	}
	done += L;

	const tVo = llm.now();
	const vo = estimateCameraMotion(source, bbxXyxy, K, { staticCam });
	if (!staticCam) llm.print(`  VO: estimated camera motion in ${llm.since(tVo)}`);

	// Preview overlay for frame 0 (returned to Studio nodes and optional CLI preview=).
	const preview = drawKeypoints(source.read(0), kp2d.subarray(0, 51), bbxXyxy.subarray(0, 4));

	const preproc = {
		name: source.name,
		fps: source.fps,
		width: source.width,
		height: source.height,
		length: L,
		K,
		bbxXyxy,
		bbxXys,
		kp2d,
		camAngvel: vo.camAngvel,
		imgSeq,
	};
	const clip = await solveFromPreproc(ckpts.gvhmr, preproc, { staticCam, postproc, facing });
	bump(L, 'done');
	return { clip, preproc, preview };
}

export async function solveFromPreproc(gvhmrCkpt, data, { staticCam = false, postproc = true, facing = 'forward' } = {}) {
	const L = data.length;
	const model = new GvhmrModel(gvhmrCkpt);
	await model.load();
	let out;
	try {
		out = model.predict({
			kp2d: data.kp2d,
			bbxXys: data.bbxXys,
			K: data.K,
			camAngvel: data.camAngvel,
			imgSeq: data.imgSeq,
			length: L,
		});
	} finally {
		model.dispose();
	}
	const dec = decodePredX(out.predX, L);
	const incamTransl = computeTranslFullCam(out.predCam, data.bbxXys, data.K, L);
	const glob = rolloutGlobal(dec.globalOrientGv, dec.localTranslVel, dec.globalOrientC, data.camAngvel, L);
	const globalPose = { bodyPose: dec.bodyPose, globalOrient: glob.globalOrient, transl: glob.transl };
	const incamPose = { bodyPose: dec.bodyPose, globalOrient: dec.globalOrientC, transl: incamTransl };
	if (postproc) {
		globalPose.transl = staticCam
			? ppStaticJointCam(globalPose, incamPose, out.staticConfLogits, L)
			: ppStaticJoint(globalPose, out.staticConfLogits, L);
		globalPose.bodyPose = processIk(globalPose, out.staticConfLogits, L);
	}
	const clip = toMotionClip(globalPose, out.staticConfLogits, L, { fps: data.fps, facing });
	clip.name = data.name ?? 'gvhmr';
	clip.staticCam = staticCam;
	return clip;
}

export function serializePreproc(preproc) {
	return JSON.stringify({
		name: preproc.name,
		fps: preproc.fps,
		width: preproc.width,
		height: preproc.height,
		length: preproc.length,
		K: Array.from(preproc.K, (v) => round(v, 4)),
		bbx_xyxy: Array.from(preproc.bbxXyxy, (v) => round(v, 2)),
		bbx_xys: Array.from(preproc.bbxXys, (v) => round(v, 2)),
		kp2d: Array.from(preproc.kp2d, (v) => round(v, 4)),
		cam_angvel: Array.from(preproc.camAngvel, (v) => round(v, 6)),
		img_seq: Array.from(preproc.imgSeq, (v) => round(v, 5)),
	});
}

export function deserializePreproc(text) {
	const d = JSON.parse(text);
	return {
		name: d.name ?? 'gvhmr',
		fps: d.fps ?? 30,
		width: d.width,
		height: d.height,
		length: d.length,
		K: d.K,
		bbxXyxy: Float32Array.from(d.bbx_xyxy),
		bbxXys: Float32Array.from(d.bbx_xys),
		kp2d: Float32Array.from(d.kp2d),
		camAngvel: Float32Array.from(d.cam_angvel),
		imgSeq: Float32Array.from(d.img_seq),
	};
}

export function gvhmrClipGlb(clip) {
	return motionGlb({
		name: clip.name ?? 'gvhmr',
		skeleton: clip.skeleton,
		fps: clip.fps,
		frames: clip.frames,
		rotations: clip.rotations,
		root: clip.root,
		rest: [0, 0, 0],
		generator: 'llm-runner gvhmr',
		extras: { source: 'gvhmr', static_cam: !!clip.staticCam, fps: clip.fps },
	});
}

export function gvhmrClipBvh(clip) {
	return motionBvh({
		skeleton: clip.skeleton,
		fps: clip.fps,
		frames: clip.frames,
		rotations: clip.rotations,
		root: clip.root,
		rest: [0, 0, 0],
		scale: 100,
	});
}
