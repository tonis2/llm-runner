// GVHMR EnDecoder, global Gravity-View rollout, static-joint post-processing,
// CCD-IK, and conversion to llm-runner's standard MOTION clip on `smplx22`.
//
// All rotations follow PyTorch3D conventions in float64 on the host:
//   - rot6d is the first two ROWS of the 3x3 rotation matrix: [r00,r01,r02,r10,r11,r12].
//   - quaternions returned for MOTION are [x, y, z, w] (xyzw).

import { SKELETONS } from '/plugins/kimodo/skeletons.js';
import { MEAN, STD } from './stats.js';

export const SMPLX_PARENTS = SKELETONS.smplx22.parents; // 22 joints
const J = 22;
const STATIC_JOINT_IDS = [7, 10, 8, 11, 20, 21]; // L_ankle, L_foot, R_ankle, R_foot, L_wrist, R_wrist
const LEFT_LEG = [0, 1, 4, 7, 10];
const RIGHT_LEG = [0, 2, 5, 8, 11];
const LEFT_HAND = [9, 13, 16, 18, 20];
const RIGHT_HAND = [9, 14, 17, 19, 21];

const clamp = (x, lo, hi) => (x < lo ? lo : (x > hi ? hi : x));
const sigmoid = (x) => (x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)));

// ------------------------------------------------------------ 3D math (f64)

function vnorm(x, y, z) {
	const n = Math.hypot(x, y, z);
	return n > 1e-12 ? [x / n, y / n, z / n] : [0, 0, 0];
}

function vcross(a, b) {
	return [
		a[1] * b[2] - a[2] * b[1],
		a[2] * b[0] - a[0] * b[2],
		a[0] * b[1] - a[1] * b[0],
	];
}

export function matMul3(a, b) {
	const o = new Float64Array(9);
	for (let r = 0; r < 3; r++) {
		for (let c = 0; c < 3; c++) {
			o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
		}
	}
	return o;
}

export function matT3(m) {
	return new Float64Array([m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]);
}

export function matVec3(m, v) {
	return [
		m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
		m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
		m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
	];
}

export function matToRot6d(m) {
	return [m[0], m[1], m[2], m[3], m[4], m[5]];
}

// PyTorch3D row-major `rotation_6d_to_matrix`.
export function rot6dToMat(d, o = 0) {
	let ax = d[o], ay = d[o + 1], az = d[o + 2];
	let bx = d[o + 3], by = d[o + 4], bz = d[o + 5];
	const na = Math.hypot(ax, ay, az);
	if (na < 1e-12) return new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
	const b1x = ax / na, b1y = ay / na, b1z = az / na;
	const dot = b1x * bx + b1y * by + b1z * bz;
	bx -= dot * b1x; by -= dot * b1y; bz -= dot * b1z;
	const nb = Math.hypot(bx, by, bz);
	const b2x = nb > 1e-12 ? bx / nb : 0;
	const b2y = nb > 1e-12 ? by / nb : 1;
	const b2z = nb > 1e-12 ? bz / nb : 0;
	const b3x = b1y * b2z - b1z * b2y;
	const b3y = b1z * b2x - b1x * b2z;
	const b3z = b1x * b2y - b1y * b2x;
	return new Float64Array([b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z]);
}

export function aaToMat(x, y, z) {
	const theta = Math.hypot(x, y, z);
	if (theta < 1e-8) {
		return new Float64Array([
			1, -z, y,
			z, 1, -x,
			-y, x, 1,
		]);
	}
	const kx = x / theta, ky = y / theta, kz = z / theta;
	const c = Math.cos(theta), s = Math.sin(theta), t = 1 - c;
	return new Float64Array([
		c + kx * kx * t, kx * ky * t - kz * s, kx * kz * t + ky * s,
		ky * kx * t + kz * s, c + ky * ky * t, ky * kz * t - kx * s,
		kz * kx * t - ky * s, kz * ky * t + kx * s, c + kz * kz * t,
	]);
}

// Matrix -> quaternion [x, y, z, w] (Shepperd's method).
export function matToQuat(m) {
	const tr = m[0] + m[4] + m[8];
	let x, y, z, w;
	if (tr > 0) {
		const s = Math.sqrt(tr + 1) * 2;
		w = 0.25 * s;
		x = (m[7] - m[5]) / s;
		y = (m[2] - m[6]) / s;
		z = (m[3] - m[1]) / s;
	} else if (m[0] > m[4] && m[0] > m[8]) {
		const s = Math.sqrt(1 + m[0] - m[4] - m[8]) * 2;
		w = (m[7] - m[5]) / s;
		x = 0.25 * s;
		y = (m[1] + m[3]) / s;
		z = (m[2] + m[6]) / s;
	} else if (m[4] > m[8]) {
		const s = Math.sqrt(1 + m[4] - m[0] - m[8]) * 2;
		w = (m[2] - m[6]) / s;
		x = (m[1] + m[3]) / s;
		y = 0.25 * s;
		z = (m[5] + m[7]) / s;
	} else {
		const s = Math.sqrt(1 + m[8] - m[0] - m[4]) * 2;
		w = (m[3] - m[1]) / s;
		x = (m[2] + m[6]) / s;
		y = (m[5] + m[7]) / s;
		z = 0.25 * s;
	}
	const n = Math.hypot(x, y, z, w) || 1;
	return [x / n, y / n, z / n, w / n];
}

export function quatToMat(q) {
	const [x, y, z, w] = q;
	return new Float64Array([
		1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
		2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
		2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
	]);
}

export function matToAa(m) {
	let [x, y, z, w] = matToQuat(m);
	if (w < 0) { x = -x; y = -y; z = -z; w = -w; }
	const sinH = Math.hypot(x, y, z);
	if (sinH < 1e-8) return [2 * x, 2 * y, 2 * z];
	const angle = 2 * Math.atan2(sinH, clamp(w, -1, 1));
	return [(x / sinH) * angle, (y / sinH) * angle, (z / sinH) * angle];
}

function qmul(a, b) {
	return [
		a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
		a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
		a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
		a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
	];
}

function qinv(q) { return [-q[0], -q[1], -q[2], q[3]]; }

function qnorm(q) {
	const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
	return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
}

function qrot(q, v) {
	const [x, y, z, w] = q;
	const ax = y * v[2] - z * v[1], ay = z * v[0] - x * v[2], az = x * v[1] - y * v[0];
	const bx = y * az - z * ay, by = z * ax - x * az, bz = x * ay - y * ax;
	return [v[0] + 2 * (w * ax + bx), v[1] + 2 * (w * ay + by), v[2] + 2 * (w * az + bz)];
}

function qbetween(a, b) {
	const u = vnorm(a[0], a[1], a[2]);
	const v = vnorm(b[0], b[1], b[2]);
	const dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
	if (dot < -0.999999) {
		let ortho = vcross([1, 0, 0], u);
		if (Math.hypot(ortho[0], ortho[1], ortho[2]) < 1e-6) ortho = vcross([0, 1, 0], u);
		const n = vnorm(ortho[0], ortho[1], ortho[2]);
		return [n[0], n[1], n[2], 0];
	}
	const c = vcross(u, v);
	return qnorm([c[0], c[1], c[2], 1 + dot]);
}

export function qslerp(q0, q1, t) {
	let a = qnorm(q0), b = qnorm(q1);
	let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
	if (dot < 0) { dot = -dot; b = [-b[0], -b[1], -b[2], -b[3]]; }
	if (dot > 0.9995) {
		return qnorm([
			a[0] + t * (b[0] - a[0]),
			a[1] + t * (b[1] - a[1]),
			a[2] + t * (b[2] - a[2]),
			a[3] + t * (b[3] - a[3]),
		]);
	}
	const theta0 = Math.acos(clamp(dot, -1, 1));
	const theta = theta0 * t;
	const s0 = Math.cos(theta) - (dot * Math.sin(theta)) / Math.sin(theta0);
	const s1 = Math.sin(theta) / Math.sin(theta0);
	return qnorm([
		s0 * a[0] + s1 * b[0],
		s0 * a[1] + s1 * b[1],
		s0 * a[2] + s1 * b[2],
		s0 * a[3] + s1 * b[3],
	]);
}

// 1D Gaussian smooth with replicate edge padding (matches GVHMR net_utils.py).
export function gaussianSmooth1d(data, L, cols, sigma = 3) {
	if (L <= 1 || sigma <= 0) return Float64Array.from(data);
	const radius = Math.floor(4 * sigma + 0.5);
	const kLen = 2 * radius + 1;
	const kern = new Float64Array(kLen);
	let sum = 0;
	for (let i = -radius; i <= radius; i++) {
		const v = Math.exp((-0.5 * i * i) / (sigma * sigma));
		kern[i + radius] = v;
		sum += v;
	}
	for (let i = 0; i < kLen; i++) kern[i] /= sum;
	const out = new Float64Array(L * cols);
	for (let f = 0; f < L; f++) {
		for (let c = 0; c < cols; c++) {
			let acc = 0;
			for (let i = -radius; i <= radius; i++) {
				const idx = f + i < 0 ? 0 : (f + i >= L ? L - 1 : f + i);
				acc += kern[i + radius] * data[idx * cols + c];
			}
			out[f * cols + c] = acc;
		}
	}
	return out;
}

// ------------------------------------------------------ EnDecoder & Rollout

export function decodePredX(predX, L) {
	const bodyPose = new Float64Array(L * 63);
	const betas = new Float64Array(L * 10);
	const globalOrientC = new Float64Array(L * 3);
	const globalOrientGv = new Float64Array(L * 3);
	const localTranslVel = new Float64Array(L * 3);
	const x = new Float64Array(151);

	for (let f = 0; f < L; f++) {
		const o = f * 151;
		for (let k = 0; k < 151; k++) x[k] = predX[o + k] * STD[k] + MEAN[k];
		for (let j = 0; j < 21; j++) {
			const aa = matToAa(rot6dToMat(x, j * 6));
			bodyPose[f * 63 + j * 3] = aa[0];
			bodyPose[f * 63 + j * 3 + 1] = aa[1];
			bodyPose[f * 63 + j * 3 + 2] = aa[2];
		}
		for (let k = 0; k < 10; k++) betas[f * 10 + k] = x[126 + k];
		const aac = matToAa(rot6dToMat(x, 136));
		globalOrientC.set(aac, f * 3);
		const aagv = matToAa(rot6dToMat(x, 142));
		globalOrientGv.set(aagv, f * 3);
		localTranslVel[f * 3] = x[148];
		localTranslVel[f * 3 + 1] = x[149];
		localTranslVel[f * 3 + 2] = x[150];
	}
	return { bodyPose, betas, globalOrientC, globalOrientGv, localTranslVel };
}

export function computeTranslFullCam(predCam, bbxXys, K, L) {
	const [fx, , icx, icy] = K;
	const out = new Float64Array(L * 3);
	for (let f = 0; f < L; f++) {
		const s = predCam[f * 3], tx = predCam[f * 3 + 1], ty = predCam[f * 3 + 2];
		const cx = bbxXys[f * 3], cy = bbxXys[f * 3 + 1], b = bbxXys[f * 3 + 2];
		const sb = s * b + 1e-9;
		out[f * 3] = tx + (2 * (cx - icx)) / sb;
		out[f * 3 + 1] = ty + (2 * (cy - icy)) / sb;
		out[f * 3 + 2] = (2 * fx) / sb;
	}
	return out;
}

function asIdentity(R) {
	const aa = matToAa(R);
	if (Math.hypot(aa[0], aa[1], aa[2]) < 1e-5) return new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
	return R;
}

function rolloutLocalTranslVel(localVel, globalOrient, L) {
	const transl = new Float64Array(L * 3);
	for (let f = 1; f < L; f++) {
		const p = f - 1;
		const R = aaToMat(globalOrient[p * 3], globalOrient[p * 3 + 1], globalOrient[p * 3 + 2]);
		const v = matVec3(R, [localVel[p * 3], localVel[p * 3 + 1], localVel[p * 3 + 2]]);
		transl[f * 3] = transl[p * 3] + v[0];
		transl[f * 3 + 1] = transl[p * 3 + 1] + v[1];
		transl[f * 3 + 2] = transl[p * 3 + 2] + v[2];
	}
	return transl;
}

// Port of `get_smpl_params_w_Rt_v2`: rolls out GV0 orientation and translation,
// then applies `any->ay` (rotation by pi about Z: diag(-1, -1, 1)) into Y-up.
export function rolloutGlobal(globalOrientGv, localTranslVel, globalOrientC, camAngvel, L) {
	const aaTp1ToT = new Float64Array(L * 3);
	const Rgv = new Array(L);

	for (let f = 0; f < L; f++) {
		const R_t_to_tp1 = asIdentity(rot6dToMat(camAngvel, f * 6));
		const rg = aaToMat(globalOrientGv[f * 3], globalOrientGv[f * 3 + 1], globalOrientGv[f * 3 + 2]);
		const rc = aaToMat(globalOrientC[f * 3], globalOrientC[f * 3 + 1], globalOrientC[f * 3 + 2]);
		Rgv[f] = rg;
		const R_c2gv = matMul3(rg, matT3(rc));
		const R_cnext2gv = matMul3(R_c2gv, matT3(R_t_to_tp1));
		// Column 2 (camera view axis in GV), flattened to XZ plane.
		const v1 = vnorm(R_c2gv[2], 0, R_c2gv[8]);
		const v2 = vnorm(R_cnext2gv[2], 0, R_cnext2gv[8]);
		const c = vcross(v2, v1);
		const cn = vnorm(c[0], c[1], c[2]);
		const dot = clamp(v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2], -1, 1);
		const ang = Math.acos(dot);
		aaTp1ToT[f * 3] = cn[0] * ang;
		aaTp1ToT[f * 3 + 1] = cn[1] * ang;
		aaTp1ToT[f * 3 + 2] = cn[2] * ang;
	}

	const aaSmooth = gaussianSmooth1d(aaTp1ToT, L, 3, 3);
	let R_t_to_0 = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
	const globalOrient = new Float64Array(L * 3);
	for (let f = 0; f < L; f++) {
		if (f > 0) {
			const R_tp1_to_t = matT3(aaToMat(aaSmooth[f * 3], aaSmooth[f * 3 + 1], aaSmooth[f * 3 + 2]));
			R_t_to_0 = matMul3(R_t_to_0, R_tp1_to_t);
		}
		const R_w = asIdentity(R_t_to_0);
		globalOrient.set(matToAa(matMul3(R_w, Rgv[f])), f * 3);
	}

	const translAny = rolloutLocalTranslVel(localTranslVel, globalOrient, L);

	// `any->ay`: R_z(pi) = diag(-1, -1, 1).
	const RzPi = new Float64Array([-1, 0, 0, 0, -1, 0, 0, 0, 1]);
	const outOrient = new Float64Array(L * 3);
	const outTransl = new Float64Array(L * 3);
	for (let f = 0; f < L; f++) {
		const Rg = aaToMat(globalOrient[f * 3], globalOrient[f * 3 + 1], globalOrient[f * 3 + 2]);
		outOrient.set(matToAa(matMul3(RzPi, Rg)), f * 3);
		outTransl[f * 3] = -translAny[f * 3];
		outTransl[f * 3 + 1] = -translAny[f * 3 + 1];
		outTransl[f * 3 + 2] = translAny[f * 3 + 2];
	}
	return { globalOrient: outOrient, transl: outTransl };
}

// ------------------------------------------------------------ FK & Postproc

// Returns local rotations [L, 22, 9], world rotations [L, 22, 9], and world
// positions [L, 22, 3] using `SKELETONS.smplx22` offsets (root offset = transl).
export function fkSmplx22(bodyPose, globalOrient, transl, L, offsets = SKELETONS.smplx22.offsets) {
	const localR = new Array(L * J);
	const worldR = new Array(L * J);
	const worldP = new Float64Array(L * J * 3);
	for (let f = 0; f < L; f++) {
		const base = f * J;
		for (let j = 0; j < J; j++) {
			const R = j === 0
				? aaToMat(globalOrient[f * 3], globalOrient[f * 3 + 1], globalOrient[f * 3 + 2])
				: aaToMat(bodyPose[f * 63 + (j - 1) * 3], bodyPose[f * 63 + (j - 1) * 3 + 1], bodyPose[f * 63 + (j - 1) * 3 + 2]);
			localR[base + j] = R;
			const p = SMPLX_PARENTS[j];
			if (p < 0) {
				worldR[base + j] = R;
				worldP[(base + j) * 3] = transl[f * 3];
				worldP[(base + j) * 3 + 1] = transl[f * 3 + 1];
				worldP[(base + j) * 3 + 2] = transl[f * 3 + 2];
			} else {
				const pr = worldR[base + p];
				worldR[base + j] = matMul3(pr, R);
				const off = matVec3(pr, offsets[j]);
				worldP[(base + j) * 3] = worldP[(base + p) * 3] + off[0];
				worldP[(base + j) * 3 + 1] = worldP[(base + p) * 3 + 1] + off[1];
				worldP[(base + j) * 3 + 2] = worldP[(base + p) * 3 + 2] + off[2];
			}
		}
	}
	return { localR, worldR, worldP };
}

function groundTransl(transl, worldP, origTransl, L) {
	let minY = Infinity;
	for (let f = 0; f < L; f++) {
		const dy = transl[f * 3 + 1] - origTransl[f * 3 + 1];
		for (let j = 0; j < J; j++) {
			const y = worldP[(f * J + j) * 3 + 1] + dy;
			if (y < minY) minY = y;
		}
	}
	if (Number.isFinite(minY)) {
		for (let f = 0; f < L; f++) transl[f * 3 + 1] -= minY;
	}
}

// Port of `pp_static_joint` (for moving cameras).
export function ppStaticJoint(globalPose, staticConfLogits, L) {
	const { worldP } = fkSmplx22(globalPose.bodyPose, globalPose.globalOrient, globalPose.transl, L);
	const post = Float64Array.from(globalPose.transl);
	if (L <= 1) {
		groundTransl(post, worldP, globalPose.transl, L);
		return post;
	}
	const nj = STATIC_JOINT_IDS.length;
	const accX = new Float64Array(L), accY = new Float64Array(L), accZ = new Float64Array(L);
	for (let f = 0; f < L - 1; f++) {
		let active = 0;
		const logits = new Float64Array(nj);
		let maxL = -Infinity;
		for (let k = 0; k < nj; k++) {
			const lv = staticConfLogits[f * nj + k];
			if (lv > 0) {
				active++;
				logits[k] = lv;
				if (lv > maxL) maxL = lv;
			} else {
				logits[k] = -1e6;
			}
		}
		let dx = 0, dy = 0, dz = 0;
		if (active > 0) {
			let sumE = 0;
			const w = new Float64Array(nj);
			for (let k = 0; k < nj; k++) {
				const e = Math.exp(logits[k] - maxL);
				w[k] = e; sumE += e;
			}
			for (let k = 0; k < nj; k++) {
				const wk = w[k] / sumE;
				const j = STATIC_JOINT_IDS[k];
				const a = (f * J + j) * 3, b = ((f + 1) * J + j) * 3;
				dx += wk * (worldP[b] - worldP[a]);
				dy += wk * (worldP[b + 1] - worldP[a + 1]);
				dz += wk * (worldP[b + 2] - worldP[a + 2]);
			}
		}
		accX[f + 1] = post[(f + 1) * 3] - post[f * 3] - dx;
		accY[f + 1] = post[(f + 1) * 3 + 1] - post[f * 3 + 1] - dy;
		accZ[f + 1] = post[(f + 1) * 3 + 2] - post[f * 3 + 2] - dz;
	}
	for (let f = 1; f < L; f++) {
		post[f * 3] = post[(f - 1) * 3] + accX[f];
		post[f * 3 + 1] = post[(f - 1) * 3 + 1] + accY[f];
		post[f * 3 + 2] = post[(f - 1) * 3 + 2] + accZ[f];
	}
	// Smooth X and Z with sigma=3 (matching GVHMR pp_static_joint).
	const xs = new Float64Array(L), zs = new Float64Array(L);
	for (let f = 0; f < L; f++) { xs[f] = post[f * 3]; zs[f] = post[f * 3 + 2]; }
	const xsS = gaussianSmooth1d(xs, L, 1, 3);
	const zsS = gaussianSmooth1d(zs, L, 1, 3);
	for (let f = 0; f < L; f++) { post[f * 3] = xsS[f]; post[f * 3 + 2] = zsS[f]; }
	groundTransl(post, worldP, globalPose.transl, L);
	return post;
}

// Port of `pp_static_joint_cam` (for static cameras).
export function ppStaticJointCam(globalPose, incamPose, staticConfLogits, L) {
	const { worldP: predWJ } = fkSmplx22(globalPose.bodyPose, globalPose.globalOrient, globalPose.transl, L);
	const smoothIncamT = gaussianSmooth1d(incamPose.transl, L, 3, 5);
	const { worldP: predCJ } = fkSmplx22(incamPose.bodyPose, incamPose.globalOrient, smoothIncamT, L);

	// T_c2w from frame 0.
	const Rgv0 = aaToMat(globalPose.globalOrient[0], globalPose.globalOrient[1], globalPose.globalOrient[2]);
	const Rc0 = aaToMat(incamPose.globalOrient[0], incamPose.globalOrient[1], incamPose.globalOrient[2]);
	const Rc2w = matMul3(Rgv0, matT3(Rc0));
	const rcj0 = matVec3(Rc2w, [predCJ[0], predCJ[1], predCJ[2]]);
	const tc2w = [predWJ[0] - rcj0[0], predWJ[1] - rcj0[1], predWJ[2] - rcj0[2]];

	const postT = Float64Array.from(globalPose.transl);
	const postJ = Float64Array.from(predWJ);

	// 1. Keep drift close to smoothed in-camera pelvis trajectory.
	for (let i = 1; i < L; i++) {
		const pc = matVec3(Rc2w, [predCJ[i * J * 3], predCJ[i * J * 3 + 1], predCJ[i * J * 3 + 2]]);
		const targetX = pc[0] + tc2w[0];
		const targetY = pc[1] + tc2w[1];
		const targetZ = pc[2] + tc2w[2];
		const dxRaw = postJ[i * J * 3] - targetX;
		const dyRaw = postJ[i * J * 3 + 1] - targetY;
		const dzRaw = postJ[i * J * 3 + 2] - targetZ;
		const dx = Math.abs(dxRaw) < 0.25 ? 0 : clamp(dxRaw, -0.02, 0.02);
		const dy = Math.abs(dyRaw) < 0.25 ? 0 : clamp(dyRaw, -0.02, 0.02);
		const dz = Math.abs(dzRaw) < 0.25 ? 0 : clamp(dzRaw, -0.02, 0.02);
		if (dx === 0 && dy === 0 && dz === 0) continue;
		for (let f = i; f < L; f++) {
			postT[f * 3] -= dx; postT[f * 3 + 1] -= dy; postT[f * 3 + 2] -= dz;
			for (let j = 0; j < J; j++) {
				const o = (f * J + j) * 3;
				postJ[o] -= dx; postJ[o + 1] -= dy; postJ[o + 2] -= dz;
			}
		}
	}

	// 2. Keep stationary joints stationary in X/Z.
	const nj = STATIC_JOINT_IDS.length;
	for (let i = 1; i < L; i++) {
		let sumX = 0, sumZ = 0, count = 0;
		for (let k = 0; k < nj; k++) {
			if (sigmoid(staticConfLogits[(i - 1) * nj + k]) > 0.8) {
				const j = STATIC_JOINT_IDS[k];
				const a = ((i - 1) * J + j) * 3, b = (i * J + j) * 3;
				sumX += postJ[b] - postJ[a];
				sumZ += postJ[b + 2] - postJ[a + 2];
				count++;
			}
		}
		if (count === 0) continue;
		const dx = sumX / count, dz = sumZ / count;
		for (let f = i; f < L; f++) {
			postT[f * 3] -= dx; postT[f * 3 + 2] -= dz;
			for (let j = 0; j < J; j++) {
				const o = (f * J + j) * 3;
				postJ[o] -= dx; postJ[o + 2] -= dz;
			}
		}
	}

	groundTransl(postT, predWJ, globalPose.transl, L);
	return postT;
}

// Port of `CCD_IK` (position-only with rot_weight=0, max_iter=2) on one chain of one frame.
function solveChainIk(localR, frameBase, chain, targetIndices, targets, offsets, maxIter = 2) {
	const N = chain.length;
	const cLocalR = chain.map((j) => new Float64Array(localR[frameBase + j]));
	const cLocalT = chain.map((j, ci) => (ci === 0 ? [0, 0, 0] : offsets[j].slice()));
	// Root of chain is held in world space during IK.
	const gR = new Array(N), gP = new Array(N);
	const updateFk = () => {
		for (let ci = 0; ci < N; ci++) {
			if (ci === 0) {
				gR[0] = cLocalR[0];
				gP[0] = [0, 0, 0];
			} else {
				gR[ci] = matMul3(gR[ci - 1], cLocalR[ci]);
				const off = matVec3(gR[ci - 1], cLocalT[ci]);
				gP[ci] = [gP[ci - 1][0] + off[0], gP[ci - 1][1] + off[1], gP[ci - 1][2] + off[2]];
			}
		}
	};
	// Need world root orientation & position from the full frame FK first.
	const fullWorldR = new Array(J);
	const fullWorldP = new Array(J);
	for (let j = 0; j < J; j++) {
		const p = SMPLX_PARENTS[j];
		if (p < 0) {
			fullWorldR[j] = localR[frameBase + j];
			fullWorldP[j] = [0, 0, 0];
		} else {
			fullWorldR[j] = matMul3(fullWorldR[p], localR[frameBase + j]);
			const off = matVec3(fullWorldR[p], offsets[j]);
			fullWorldP[j] = [fullWorldP[p][0] + off[0], fullWorldP[p][1] + off[1], fullWorldP[p][2] + off[2]];
		}
	}
	cLocalR[0] = fullWorldR[chain[0]];
	const rootP = fullWorldP[chain[0]];
	const relTargets = targets.map((t) => [t[0] - rootP[0], t[1] - rootP[1], t[2] - rootP[2]]);
	updateFk();

	for (let iter = 0; iter < maxIter; iter++) {
		for (let i = 1; i < N - 1; i++) {
			const pos = gP[i];
			const q = matToQuat(gR[i]);
			let xx = 0, xy = 0, xz = 0, yx = 0, yy = 0, yz = 0, count = 0;
			const w = (i + 1) / N;
			for (let ti = 0; ti < targetIndices.length; ti++) {
				const ej = targetIndices[ti];
				if (i >= ej) continue;
				const ep = gP[ej];
				const tp = relTargets[ti];
				const qd = qbetween(
					[ep[0] - pos[0], ep[1] - pos[1], ep[2] - pos[2]],
					[tp[0] - pos[0], tp[1] - pos[1], tp[2] - pos[2]],
				);
				const qs = qslerp(q, qmul(qd, q), w);
				const rx = qrot(qs, [1, 0, 0]);
				const ry = qrot(qs, [0, 1, 0]);
				xx += rx[0]; xy += rx[1]; xz += rx[2];
				yx += ry[0]; yy += ry[1]; yz += ry[2];
				count++;
			}
			if (count > 0) {
				const xv = vnorm(xx / count, xy / count, xz / count);
				const yv = vnorm(yx / count, yy / count, yz / count);
				const zv = vcross(xv, yv);
				const solved = new Float64Array([
					xv[0], yv[0], zv[0],
					xv[1], yv[1], zv[1],
					xv[2], yv[2], zv[2],
				]);
				cLocalR[i] = matMul3(matT3(gR[i - 1]), solved);
				updateFk();
			}
		}
	}
	for (let ci = 1; ci < N; ci++) localR[frameBase + chain[ci]] = cLocalR[ci];
}

// Port of `process_ik`: locks high-confidence feet/wrists and runs 2-iter CCD-IK.
export function processIk(globalPose, staticConfLogits, L) {
	const offsets = SKELETONS.smplx22.offsets;
	const { localR, worldP } = fkSmplx22(globalPose.bodyPose, globalPose.globalOrient, globalPose.transl, L, offsets);
	const nj = STATIC_JOINT_IDS.length;
	const targetPos = Float64Array.from(worldP);
	for (let f = 1; f < L; f++) {
		for (let k = 0; k < nj; k++) {
			const j = STATIC_JOINT_IDS[k];
			const c = sigmoid(staticConfLogits[(f - 1) * nj + k]);
			const prev = ((f - 1) * J + j) * 3, cur = (f * J + j) * 3;
			targetPos[cur] = targetPos[prev] * c + worldP[cur] * (1 - c);
			targetPos[cur + 1] = targetPos[prev + 1] * c + worldP[cur + 1] * (1 - c);
			targetPos[cur + 2] = targetPos[prev + 2] * c + worldP[cur + 2] * (1 - c);
		}
	}
	const outBody = new Float64Array(L * 63);
	for (let f = 0; f < L; f++) {
		const base = f * J;
		const p0 = [worldP[base * 3], worldP[base * 3 + 1], worldP[base * 3 + 2]];
		const rel = (j) => {
			const o = (base + j) * 3;
			return [targetPos[o] - p0[0], targetPos[o + 1] - p0[1], targetPos[o + 2] - p0[2]];
		};
		solveChainIk(localR, base, LEFT_LEG, [3, 4], [rel(7), rel(10)], offsets, 2);
		solveChainIk(localR, base, RIGHT_LEG, [3, 4], [rel(8), rel(11)], offsets, 2);
		solveChainIk(localR, base, LEFT_HAND, [4], [rel(20)], offsets, 2);
		solveChainIk(localR, base, RIGHT_HAND, [4], [rel(21)], offsets, 2);
		for (let j = 1; j < J; j++) outBody.set(matToAa(localR[base + j]), f * 63 + (j - 1) * 3);
	}
	return outBody;
}

// ------------------------------------------------------ Conversion to MOTION

function makeSmplx22Skeleton() {
	const base = SKELETONS.smplx22;
	return {
		...base,
		jointCount: base.names.length,
		restRoot: [0, 0, 0],
		index: (name) => base.names.indexOf(name),
	};
}

// Builds a standard llm-runner MOTION clip from post-processed global SMPL-X 22 params.
export function toMotionClip(globalPose, staticConfLogits, L, { fps = 30, facing = 'forward' } = {}) {
	const skeleton = makeSmplx22Skeleton();
	const rotations = new Float32Array(L * J * 4);
	const root = new Float32Array(L * 3);
	const contacts = new Float32Array(L * 4);

	for (let f = 0; f < L; f++) {
		const q0 = matToQuat(aaToMat(globalPose.globalOrient[f * 3], globalPose.globalOrient[f * 3 + 1], globalPose.globalOrient[f * 3 + 2]));
		rotations.set(q0, f * J * 4);
		for (let j = 1; j < J; j++) {
			const o = f * 63 + (j - 1) * 3;
			const q = matToQuat(aaToMat(globalPose.bodyPose[o], globalPose.bodyPose[o + 1], globalPose.bodyPose[o + 2]));
			rotations.set(q, (f * J + j) * 4);
		}
		root[f * 3] = globalPose.transl[f * 3];
		root[f * 3 + 1] = globalPose.transl[f * 3 + 1];
		root[f * 3 + 2] = globalPose.transl[f * 3 + 2];
		for (let k = 0; k < 4; k++) {
			contacts[f * 4 + k] = sigmoid(staticConfLogits[f * 6 + k]) > 0.5 ? 1 : 0;
		}
	}

	// Keep consecutive quaternions in the same hemisphere for smooth glTF/SLERP.
	for (let f = 1; f < L; f++) {
		for (let j = 0; j < J; j++) {
			const a = ((f - 1) * J + j) * 4, b = (f * J + j) * 4;
			const dot = rotations[a] * rotations[b] + rotations[a + 1] * rotations[b + 1] +
				rotations[a + 2] * rotations[b + 2] + rotations[a + 3] * rotations[b + 3];
			if (dot < 0) for (let k = 0; k < 4; k++) rotations[b + k] = -rotations[b + k];
		}
	}

	if (facing !== 'camera') {
		// Turn average hip facing to +z about +y.
		const across = [
			skeleton.offsets[1][0] - skeleton.offsets[2][0],
			skeleton.offsets[1][1] - skeleton.offsets[2][1],
			skeleton.offsets[1][2] - skeleton.offsets[2][2],
		];
		let s = 0, c = 0;
		for (let f = 0; f < L; f++) {
			const o = f * J * 4;
			const x = qrot([rotations[o], rotations[o + 1], rotations[o + 2], rotations[o + 3]], across);
			const ang = Math.atan2(-x[2], x[0]);
			s += Math.sin(ang); c += Math.cos(ang);
		}
		const yaw = -Math.atan2(s, c);
		const turn = [0, Math.sin(yaw * 0.5), 0, Math.cos(yaw * 0.5)];
		const sx = root[0], sz = root[2];
		for (let f = 0; f < L; f++) {
			const o = f * J * 4;
			const q = qnorm(qmul(turn, [rotations[o], rotations[o + 1], rotations[o + 2], rotations[o + 3]]));
			rotations.set(q, o);
			const rp = qrot(turn, [root[f * 3] - sx, root[f * 3 + 1], root[f * 3 + 2] - sz]);
			root[f * 3] = rp[0];
			root[f * 3 + 1] = rp[1];
			root[f * 3 + 2] = rp[2];
		}
	}

	// Shift XZ so frame 0 pelvis starts at origin.
	const rx0 = root[0], rz0 = root[2];
	for (let f = 0; f < L; f++) { root[f * 3] -= rx0; root[f * 3 + 2] -= rz0; }

	return {
		skeleton,
		fps,
		frames: L,
		rotations,
		root,
		contacts,
		name: 'gvhmr',
	};
}
