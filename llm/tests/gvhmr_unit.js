// Unit tests for GVHMR kernels, math, post-processing, native VO, and Studio nodes.
//   ./build/llm-runner llm/tests/gvhmr_unit.js

import { llm, f32 } from '/core/llm.js';
import * as op from '/core/ops.js';
import { submit } from '/core/gpu.js';
import { loadPlugins } from '/core/graph/plugins.js';
import { catalogue } from '/core/graph/registry.js';
import { accepts } from '/core/graph/types.js';
import { MEAN, STD } from '/plugins/gvhmr/stats.js';
import { normalizeKp2d } from '/plugins/gvhmr/gvhmr.js';
import { getBbxXysFromXyxy } from '/plugins/gvhmr/yolo.js';
import {
	aaToMat, matToAa, rot6dToMat, matToRot6d, matMul3, matT3,
	gaussianSmooth1d, rolloutGlobal, ppStaticJoint, ppStaticJointCam, processIk, fkSmplx22,
} from '/plugins/gvhmr/postprocess.js';
import { estimatePairRotation } from '/plugins/gvhmr/vo.js';

function assert(cond, msg) {
	if (!cond) throw new Error(`assertion failed: ${msg}`);
}

function approx(a, b, tol, msg) {
	if (!(Math.abs(a - b) <= tol)) throw new Error(`${msg}: got ${a}, expected ${b} (diff ${Math.abs(a - b)} > ${tol})`);
}

function makeRng(seed = 1) {
	let s = seed >>> 0;
	return () => { s = (1664525 * s + 1013904223) >>> 0; return s / 4294967296; };
}

function testConvTranspose2d() {
	const rng = makeRng(10);
	const inC = 4, outC = 3, inH = 5, inW = 6, k = 4, stride = 2, pad = 1;
	const outH = (inH - 1) * stride - 2 * pad + k;
	const outW = (inW - 1) * stride - 2 * pad + k;
	const x = Float32Array.from({ length: inC * inH * inW }, () => rng() * 2 - 1);
	const w = Float32Array.from({ length: inC * outC * k * k }, () => rng() * 2 - 1);
	const b = Float32Array.from({ length: outC }, () => rng() * 2 - 1);

	const tx = f32(x.length), tw = f32(w.length), tb = f32(b.length), ty = f32(outC * outH * outW);
	tx.buffer.write(x); tw.buffer.write(w); tb.buffer.write(b);
	const dims = op.convTranspose2d({ weight: tw, bias: tb, inC, outC, k }, tx, ty, inH, inW, stride, pad);
	submit();
	assert(dims.h === outH && dims.w === outW, `convTranspose2d dims ${dims.h}x${dims.w}`);
	const got = new Float32Array(ty.buffer.readBytes(0, outC * outH * outW * 4).buffer);

	// CPU reference
	let maxErr = 0;
	for (let oc = 0; oc < outC; oc++) {
		for (let oh = 0; oh < outH; oh++) {
			for (let ow = 0; ow < outW; ow++) {
				let sum = b[oc];
				for (let ic = 0; ic < inC; ic++) {
					for (let ih = 0; ih < inH; ih++) {
						for (let iw = 0; iw < inW; iw++) {
							const ky = oh + pad - ih * stride;
							const kx = ow + pad - iw * stride;
							if (ky >= 0 && ky < k && kx >= 0 && kx < k) {
								sum += x[(ic * inH + ih) * inW + iw] * w[((ic * outC + oc) * k + ky) * k + kx];
							}
						}
					}
				}
				maxErr = Math.max(maxErr, Math.abs(got[(oc * outH + oh) * outW + ow] - sum));
			}
		}
	}
	tx.dispose(); tw.dispose(); tb.dispose(); ty.dispose();
	assert(maxErr < 1e-5, `convTranspose2d maxErr=${maxErr}`);
	llm.print(`  ok conv_transpose_2d (maxErr=${maxErr.toExponential(2)})`);
}

function testMaxPool2d() {
	const rng = makeRng(20);
	const C = 3, inH = 7, inW = 9, k = 5, stride = 1, pad = 2;
	const outH = Math.floor((inH + 2 * pad - k) / stride) + 1;
	const outW = Math.floor((inW + 2 * pad - k) / stride) + 1;
	const x = Float32Array.from({ length: C * inH * inW }, () => rng() * 10 - 8); // includes all-negative regions
	const tx = f32(x.length), ty = f32(C * outH * outW);
	tx.buffer.write(x);
	const dims = op.maxPool2d(tx, ty, C, inH, inW, k, stride, pad);
	submit();
	assert(dims.h === outH && dims.w === outW, `maxPool2d dims ${dims.h}x${dims.w}`);
	const got = new Float32Array(ty.buffer.readBytes(0, C * outH * outW * 4).buffer);

	let maxErr = 0;
	for (let c = 0; c < C; c++) {
		for (let oh = 0; oh < outH; oh++) {
			for (let ow = 0; ow < outW; ow++) {
				let m = -Infinity;
				for (let ky = 0; ky < k; ky++) {
					const ih = oh * stride + ky - pad;
					if (ih < 0 || ih >= inH) continue;
					for (let kx = 0; kx < k; kx++) {
						const iw = ow * stride + kx - pad;
						if (iw < 0 || iw >= inW) continue;
						m = Math.max(m, x[(c * inH + ih) * inW + iw]);
					}
				}
				maxErr = Math.max(maxErr, Math.abs(got[(c * outH + oh) * outW + ow] - m));
			}
		}
	}
	tx.dispose(); ty.dispose();
	assert(maxErr < 1e-6, `maxPool2d maxErr=${maxErr}`);
	llm.print(`  ok max_pool2d (maxErr=${maxErr.toExponential(2)})`);
}

function testMathAndPostproc() {
	assert(MEAN.length === 151 && STD.length === 151, 'stats length');
	// Rotation round-trips
	const tests = [[0.2, -0.5, 0.7], [0, 0, 0], [1.2, 0.3, -0.9], [0, Math.PI * 0.9, 0]];
	for (const aa of tests) {
		const R = aaToMat(aa[0], aa[1], aa[2]);
		const R2 = rot6dToMat(matToRot6d(R));
		for (let i = 0; i < 9; i++) approx(R[i], R2[i], 1e-10, `rot6d roundtrip ${i}`);
		const aa2 = matToAa(R2);
		const R3 = aaToMat(aa2[0], aa2[1], aa2[2]);
		for (let i = 0; i < 9; i++) approx(R[i], R3[i], 1e-10, `aa roundtrip ${i}`);
	}

	// normalizeKp2d masks out-of-bbox keypoints
	const kp = new Float32Array(17 * 3);
	kp[0] = 100; kp[1] = 100; kp[2] = 0.9; // center -> (0, 0, 0.9)
	kp[3] = 500; kp[4] = 100; kp[5] = 0.9; // outside -> conf=0
	const nkp = normalizeKp2d(kp, Float32Array.from([100, 100, 200]), 1);
	approx(nkp[0], 0, 1e-6, 'normKp center x');
	approx(nkp[1], 0, 1e-6, 'normKp center y');
	approx(nkp[2], 0.9, 1e-6, 'normKp inside conf');
	approx(nkp[5], 0, 1e-6, 'normKp outside conf');

	// getBbxXysFromXyxy
	const xys = getBbxXysFromXyxy(Float32Array.from([10, 20, 110, 220]), 1, 1.2);
	approx(xys[0], 60, 1e-5, 'bbx cx');
	approx(xys[1], 120, 1e-5, 'bbx cy');
	approx(xys[2], 240, 1e-5, 'bbx size');

	// gaussianSmooth1d preserves constants
	const constSeq = new Float64Array(20 * 3).fill(3.5);
	const sm = gaussianSmooth1d(constSeq, 20, 3, 3);
	for (const v of sm) approx(v, 3.5, 1e-10, 'gaussianSmooth1d constant');

	// rolloutGlobal + static joint postproc + CCD-IK reduce drift of planted foot
	const L = 12;
	const bodyPose = new Float64Array(L * 63);
	const orientGv = new Float64Array(L * 3);
	const orientC = new Float64Array(L * 3);
	const localVel = new Float64Array(L * 3);
	const camAngvel = new Float32Array(L * 6);
	const staticLogits = new Float32Array(L * 6);
	for (let f = 0; f < L; f++) {
		localVel[f * 3] = 0.03; // drifting sideways even though L_ankle is confident static
		camAngvel.set([1, 0, 0, 0, 1, 0], f * 6);
		staticLogits[f * 6] = 6.0; // L_ankle strongly static
	}
	const glob = rolloutGlobal(orientGv, localVel, orientC, camAngvel, L);
	const incam = { bodyPose, globalOrient: orientC, transl: new Float64Array(L * 3) };
	const beforeFk = fkSmplx22(bodyPose, glob.globalOrient, glob.transl, L).worldP;
	const driftBefore = Math.abs(beforeFk[((L - 1) * 22 + 7) * 3] - beforeFk[7 * 3]);

	const gpMove = { bodyPose, globalOrient: glob.globalOrient, transl: Float64Array.from(glob.transl) };
	gpMove.transl = ppStaticJoint(gpMove, staticLogits, L);
	const afterMoveFk = fkSmplx22(bodyPose, gpMove.globalOrient, gpMove.transl, L).worldP;
	const driftMove = Math.abs(afterMoveFk[((L - 1) * 22 + 7) * 3] - afterMoveFk[7 * 3]);
	assert(driftMove < driftBefore * 0.1, `ppStaticJoint drift ${driftMove} vs ${driftBefore}`);

	const gpStatic = { bodyPose, globalOrient: glob.globalOrient, transl: Float64Array.from(glob.transl) };
	gpStatic.transl = ppStaticJointCam(gpStatic, incam, staticLogits, L);
	const afterStaticFk = fkSmplx22(bodyPose, gpStatic.globalOrient, gpStatic.transl, L).worldP;
	const driftStatic = Math.abs(afterStaticFk[((L - 1) * 22 + 7) * 3] - afterStaticFk[7 * 3]);
	assert(driftStatic < driftBefore * 0.1, `ppStaticJointCam drift ${driftStatic} vs ${driftBefore}`);

	const ikPose = processIk(gpMove, staticLogits, L);
	for (const v of ikPose) assert(Number.isFinite(v), 'processIk produced non-finite value');
	llm.print(`  ok math/postproc (drift ${driftBefore.toFixed(3)} -> move ${driftMove.toFixed(4)}, static ${driftStatic.toFixed(4)})`);
}

function testVoSyntheticRotation() {
	// Generate a rich multi-frequency textured background image (320x240)
	const W = 320, H = 240;
	const f = 320, cx = W * 0.5, cy = H * 0.5;
	const K = [f, f, cx, cy];
	const rng = makeRng(99);
	const blobs = Array.from({ length: 60 }, () => ({
		x: rng() * W, y: rng() * H, r: 4 + rng() * 14, c: 30 + rng() * 220,
	}));
	const tex = (u, v) => {
		let val = 80 + 35 * Math.sin(u * 0.11) * Math.cos(v * 0.13) + 25 * Math.sin((u + v) * 0.23);
		for (const b of blobs) {
			const d2 = (u - b.x) * (u - b.x) + (v - b.y) * (v - b.y);
			val += (b.c - 120) * Math.exp(-d2 / (b.r * b.r));
		}
		return Math.max(0, Math.min(255, Math.round(val)));
	};
	const renderWithRot = (R) => {
		// Given ground-truth R_0->1, pixel in img1 maps to ray u1, corresponding to ray u0 = R^T * u1 in img0.
		const Rt = matT3(R);
		const pixels = new Uint8Array(W * H * 3);
		for (let y = 0; y < H; y++) {
			for (let x = 0; x < W; x++) {
				const rx = (x - cx) / f, ry = (y - cy) / f, rz = 1;
				const ux = Rt[0] * rx + Rt[1] * ry + Rt[2] * rz;
				const uy = Rt[3] * rx + Rt[4] * ry + Rt[5] * rz;
				const uz = Math.max(0.1, Rt[6] * rx + Rt[7] * ry + Rt[8] * rz);
				const sx = (ux / uz) * f + cx;
				const sy = (uy / uz) * f + cy;
				const v = tex(sx, sy);
				const o = (y * W + x) * 3;
				pixels[o] = pixels[o + 1] = pixels[o + 2] = v;
			}
		}
		return { width: W, height: H, channels: 3, pixels };
	};
	const Rgt = matMul3(aaToMat(0, (5 * Math.PI) / 180, 0), aaToMat((-3 * Math.PI) / 180, 0, 0));
	const imgA = renderWithRot(aaToMat(0, 0, 0));
	const imgB = renderWithRot(Rgt);
	const res = estimatePairRotation(imgA, imgB, K);
	const diffR = matMul3(res.R, matT3(Rgt));
	const tr = Math.max(-1, Math.min(1, (diffR[0] + diffR[4] + diffR[8] - 1) * 0.5));
	const errDeg = (Math.acos(tr) * 180) / Math.PI;
	assert(res.inliers >= 20, `VO too few inliers: ${res.inliers}`);
	assert(errDeg < 1.5, `VO rotation error ${errDeg.toFixed(2)} deg >= 1.5 deg`);
	llm.print(`  ok VO synthetic rotation (mode=${res.mode}, inliers=${res.inliers}/${res.matches}, err=${errDeg.toFixed(3)} deg)`);
}

async function testNodeRegistration() {
	await loadPlugins();
	const defs = catalogue();
	assert('gvhmr.load' in defs, 'missing gvhmr.load node');
	assert('gvhmr.pose_video' in defs, 'missing gvhmr.pose_video node');
	assert(accepts('MODEL', 'MODEL'), 'MODEL->MODEL');
	const saveGlb = defs['motion.save_glb'];
	const saveBvh = defs['motion.save_bvh'];
	const poseVideo = defs['gvhmr.pose_video'];
	assert(saveGlb && saveBvh, 'missing motion.save_glb / motion.save_bvh');
	const motOut = poseVideo.outputs.find((o) => o.name === 'motion');
	assert(motOut && accepts(saveGlb.inputs.find((i) => i.name === 'motion').type, motOut.type), 'gvhmr.pose_video -> motion.save_glb');
	assert(accepts(saveBvh.inputs.find((i) => i.name === 'motion').type, motOut.type), 'gvhmr.pose_video -> motion.save_bvh');
	llm.print('  ok Studio node registration & wire compatibility');
}

function assertThrows(fn, msg) {
	let threw = false;
	try { fn(); } catch { threw = true; }
	assert(threw, msg);
}

function testImageResizeAndValidation() {
	const W = 812, H = 720;
	const pixels = new Uint8Array(W * H * 3);
	for (let i = 0; i < pixels.length; i += 3) {
		pixels[i] = (i / 3) & 255;
		pixels[i + 1] = 100;
		pixels[i + 2] = 200;
	}
	const img = { width: W, height: H, channels: 3, pixels };
	const resized = llm.image.resize(img, 640, 567);
	assert(resized.width === 640 && resized.height === 567 && resized.channels === 3, `unexpected resize dims ${resized.width}x${resized.height}x${resized.channels}`);
	assert(resized.pixels.length === 640 * 567 * 3, `unexpected resize bytes ${resized.pixels.length}`);

	assertThrows(() => llm.image.resize(img, 'exact', 640, 567), '4-arg resize should throw');
	assertThrows(() => llm.image.resize(img, 0, 100), 'width=0 resize should throw');
	assertThrows(() => llm.image.resize(img, -5, 100), 'width=-5 resize should throw');
	assertThrows(() => llm.image.resize(img, NaN, 100), 'width=NaN resize should throw');
	assertThrows(() => llm.image.resize(img, Infinity, 100), 'width=Infinity resize should throw');
	assertThrows(() => llm.image.cropTo(img, 0, 100), 'cropTo width=0 should throw');
	assertThrows(() => llm.image.fit16(img, 0), 'fit16 size=0 should throw');
	llm.print('  ok image resize & dimension validation');
}

function testVideoFallback() {
	const basePath = 'lib/three.c3l/lib/image.c3l/test/baseline_96x64.mp4';
	const highPath = 'lib/three.c3l/lib/image.c3l/test/high_64x48.mp4';

	const baseInfo = llm.video.info(basePath);
	assert(baseInfo.width === 96 && baseInfo.height === 64 && baseInfo.frames === 12, `baseline info ${JSON.stringify(baseInfo)}`);
	const bf0 = llm.video.frame(basePath, 0);
	const bf1 = llm.video.frame(basePath, 1);
	assert(bf0.width === 96 && bf0.height === 64 && bf0.channels === 3, 'baseline frame 0 dims');
	assert(bf1.pixels.length === 96 * 64 * 3, 'baseline frame 1 bytes');

	const highInfo = llm.video.info(highPath);
	assert(highInfo.width === 64 && highInfo.height === 48 && highInfo.frames === 3, `high info ${JSON.stringify(highInfo)}`);
	const hf0 = llm.video.frame(highPath, 0);
	const hf1 = llm.video.frame(highPath, 1);
	const hf2 = llm.video.frame(highPath, 2);
	const hf2Repeat = llm.video.frame(highPath, 2);
	const hf0Seek = llm.video.frame(highPath, 0);
	assert(hf0.width === 64 && hf0.height === 48 && hf0.channels === 3, 'high frame 0 dims');
	assert(hf1.pixels.length === 64 * 48 * 3 && hf2.pixels.length === 64 * 48 * 3, 'high frame bytes');
	for (let i = 0; i < hf2.pixels.length; i++) {
		assert(hf2.pixels[i] === hf2Repeat.pixels[i], `high cached frame mismatch at ${i}`);
		assert(hf0.pixels[i] === hf0Seek.pixels[i], `high seek frame mismatch at ${i}`);
	}
	llm.print('  ok video native & ffmpeg fallback');
}

llm.print('=== gvhmr_unit ===');
testImageResizeAndValidation();
testVideoFallback();
testConvTranspose2d();
testMaxPool2d();
testMathAndPostproc();
testVoSyntheticRotation();
await testNodeRegistration();
llm.print('=== all ok ===');
