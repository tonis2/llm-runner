// Native visual odometry (camera rotation estimator) for GVHMR.
//
// Estimates world-to-camera rotations R_w2c [F, 9] and per-frame relative
// rotation cam_angvel [F, 6] (PyTorch3D row-major 6D of R_w2c[t+1] @ R_w2c[t]^T)
// without OpenCV or pycolmap:
//   1. Samples keyframes every `step` frames (always including 0 and F - 1).
//   2. Detects bucketed Shi-Tomasi corners outside the person bbox mask.
//   3. Tracks points with 3-level pyramidal Lucas-Kanade + forward-backward check.
//   4. Estimates relative rotation via normalized 8-point Essential Matrix RANSAC
//      with cheirality selection, falling back to 2-point Kabsch pure-rotation
//      RANSAC when parallax is tiny or cheirality is ambiguous.
//   5. Accumulates rotations and SLERP-interpolates across all F frames.

import { llm } from '/core/llm.js';
import { matMul3, matT3, matToRot6d, matToQuat, quatToMat, qslerp } from './postprocess.js';

// Downsample RGB image to grayscale [dw * dh] Float32Array in [0..255].
function toGrayDownscaled(img, maxSide = 480) {
	const { width: W, height: H, channels: C, pixels } = img;
	const scale = Math.min(1, maxSide / Math.max(W, H));
	const dw = Math.max(32, Math.round(W * scale));
	const dh = Math.max(32, Math.round(H * scale));
	const gray = new Float32Array(dw * dh);
	for (let y = 0; y < dh; y++) {
		const y0 = Math.floor((y * H) / dh);
		const y1 = Math.max(y0 + 1, Math.floor(((y + 1) * H) / dh));
		for (let x = 0; x < dw; x++) {
			const x0 = Math.floor((x * W) / dw);
			const x1 = Math.max(x0 + 1, Math.floor(((x + 1) * W) / dw));
			let s = 0, n = 0;
			for (let sy = y0; sy < y1; sy++) {
				for (let sx = x0; sx < x1; sx++) {
					const o = (sy * W + sx) * C;
					s += 0.299 * pixels[o] + 0.587 * pixels[o + 1] + 0.114 * pixels[o + 2];
					n++;
				}
			}
			gray[y * dw + x] = s / n;
		}
	}
	return { data: gray, w: dw, h: dh, sx: dw / W, sy: dh / H };
}

function buildPyramid(gray, w, h, levels = 4) {
	const pyr = [{ data: gray, w, h }];
	for (let lv = 1; lv < levels; lv++) {
		const prev = pyr[lv - 1];
		if (Math.min(prev.w >> 1, prev.h >> 1) < 32) break;
		const nw = prev.w >> 1;
		const nh = prev.h >> 1;
		const out = new Float32Array(nw * nh);
		for (let y = 0; y < nh; y++) {
			const py = Math.min(prev.h - 2, y * 2);
			for (let x = 0; x < nw; x++) {
				const px = Math.min(prev.w - 2, x * 2);
				out[y * nw + x] = 0.25 * (
					prev.data[py * prev.w + px] +
					prev.data[py * prev.w + px + 1] +
					prev.data[(py + 1) * prev.w + px] +
					prev.data[(py + 1) * prev.w + px + 1]
				);
			}
		}
		pyr.push({ data: out, w: nw, h: nh });
	}
	return pyr;
}

function sampleBilinear(img, w, h, x, y) {
	const cx = x < 0 ? 0 : (x > w - 1 ? w - 1 : x);
	const cy = y < 0 ? 0 : (y > h - 1 ? h - 1 : y);
	const x0 = Math.min(w - 2, Math.floor(cx));
	const y0 = Math.min(h - 2, Math.floor(cy));
	const fx = cx - x0, fy = cy - y0;
	const i = y0 * w + x0;
	const v0 = img[i] + fx * (img[i + 1] - img[i]);
	const v1 = img[i + w] + fx * (img[i + w + 1] - img[i + w]);
	return v0 + fy * (v1 - v0);
}

// Grid-bucketed Shi-Tomasi corners avoiding `maskBox` [x1, y1, x2, y2].
function detectCorners(gray, w, h, maskBox, maxPts = 280) {
	const resp = new Float32Array(w * h);
	const margin = 4;
	const gx = new Float32Array(w * h), gy = new Float32Array(w * h);
	for (let y = 1; y < h - 1; y++) {
		for (let x = 1; x < w - 1; x++) {
			const o = y * w + x;
			gx[o] = 0.5 * (gray[o + 1] - gray[o - 1]);
			gy[o] = 0.5 * (gray[o + w] - gray[o - w]);
		}
	}
	let maxR = 0;
	for (let y = margin; y < h - margin; y++) {
		for (let x = margin; x < w - margin; x++) {
			if (maskBox && x >= maskBox[0] && x <= maskBox[2] && y >= maskBox[1] && y <= maskBox[3]) continue;
			let sxx = 0, sxy = 0, syy = 0;
			for (let dy = -1; dy <= 1; dy++) {
				for (let dx = -1; dx <= 1; dx++) {
					const o = (y + dy) * w + (x + dx);
					sxx += gx[o] * gx[o];
					sxy += gx[o] * gy[o];
					syy += gy[o] * gy[o];
				}
			}
			const tr = sxx + syy;
			const disc = Math.sqrt(Math.max(0, (sxx - syy) * (sxx - syy) + 4 * sxy * sxy));
			const minEig = 0.5 * (tr - disc);
			resp[y * w + x] = minEig;
			if (minEig > maxR) maxR = minEig;
		}
	}
	if (maxR <= 1e-3) return [];
	const thr = maxR * 0.01;
	const cell = Math.max(12, Math.floor(Math.sqrt((w * h) / maxPts)));
	const gw = Math.ceil(w / cell), gh = Math.ceil(h / cell);
	const best = new Array(gw * gh).fill(null);
	for (let y = margin; y < h - margin; y++) {
		for (let x = margin; x < w - margin; x++) {
			const r = resp[y * w + x];
			if (r < thr) continue;
			const bi = Math.floor(y / cell) * gw + Math.floor(x / cell);
			if (!best[bi] || r > best[bi].r) best[bi] = { x, y, r };
		}
	}
	return best.filter(Boolean).sort((a, b) => b.r - a.r).slice(0, maxPts);
}

// Track one point with pyramidal Lucas-Kanade optical flow.
function trackPointKlt(pyrA, pyrB, x0, y0, iters = 12) {
	const L = pyrA.length;
	let ux = 0, uy = 0;
	for (let lv = L - 1; lv >= 0; lv--) {
		const a = pyrA[lv], b = pyrB[lv];
		const scale = 1 / (1 << lv);
		const px = x0 * scale, py = y0 * scale;
		const win = lv === 0 ? 4 : 3;
		if (lv === L - 1) {
			if (px < 2 || py < 2 || px >= a.w - 3 || py >= a.h - 3) return null;
			// Coarse integer SSD search to enter the global basin on large shifts / periodic textures.
			let bestSsd = Infinity, bestDx = 0, bestDy = 0;
			const r = 2;
			for (let dy = -9; dy <= 9; dy++) {
				const cy = py + dy;
				if (cy < r || cy >= b.h - r - 1) continue;
				for (let dx = -9; dx <= 9; dx++) {
					const cx = px + dx;
					if (cx < r || cx >= b.w - r - 1) continue;
					let ssd = 0;
					for (let wy = -r; wy <= r; wy++) {
						for (let wx = -r; wx <= r; wx++) {
							const d = sampleBilinear(a.data, a.w, a.h, px + wx, py + wy) - sampleBilinear(b.data, b.w, b.h, cx + wx, cy + wy);
							ssd += d * d;
						}
					}
					if (ssd < bestSsd) { bestSsd = ssd; bestDx = dx; bestDy = dy; }
				}
			}
			ux = bestDx; uy = bestDy;
		} else {
			ux *= 2; uy *= 2;
			if (lv > 0 && (px < 2 || py < 2 || px >= a.w - 3 || py >= a.h - 3)) return null;
			if (lv === 0 && (px < win + 1 || py < win + 1 || px >= a.w - win - 2 || py >= a.h - win - 2)) return null;
		}

		const N = (2 * win + 1) * (2 * win + 1);
		const I0 = new Float32Array(N), Ix = new Float32Array(N), Iy = new Float32Array(N);
		let gxx = 0, gxy = 0, gyy = 0, idx = 0;
		for (let dy = -win; dy <= win; dy++) {
			for (let dx = -win; dx <= win; dx++) {
				const sx = px + dx, sy = py + dy;
				I0[idx] = sampleBilinear(a.data, a.w, a.h, sx, sy);
				const ix = 0.5 * (sampleBilinear(a.data, a.w, a.h, sx + 1, sy) - sampleBilinear(a.data, a.w, a.h, sx - 1, sy));
				const iy = 0.5 * (sampleBilinear(a.data, a.w, a.h, sx, sy + 1) - sampleBilinear(a.data, a.w, a.h, sx, sy - 1));
				Ix[idx] = ix; Iy[idx] = iy;
				gxx += ix * ix; gxy += ix * iy; gyy += iy * iy;
				idx++;
			}
		}
		const det = gxx * gyy - gxy * gxy;
		if (det < 1e-3) return null;
		const inv00 = gyy / det, inv01 = -gxy / det, inv11 = gxx / det;

		for (let it = 0; it < iters; it++) {
			const tx = px + ux, ty = py + uy;
			if (tx < 1 || ty < 1 || tx >= b.w - 2 || ty >= b.h - 2) return null;
			let bx = 0, by = 0;
			idx = 0;
			for (let dy = -win; dy <= win; dy++) {
				for (let dx = -win; dx <= win; dx++) {
					const diff = I0[idx] - sampleBilinear(b.data, b.w, b.h, tx + dx, ty + dy);
					bx += diff * Ix[idx];
					by += diff * Iy[idx];
					idx++;
				}
			}
			const du = inv00 * bx + inv01 * by;
			const dv = inv01 * bx + inv11 * by;
			ux += du; uy += dv;
			if (du * du + dv * dv < 1e-4) break;
		}
	}
	const fx = x0 + ux, fy = y0 + uy;
	const base = pyrB[0];
	if (fx < 2 || fy < 2 || fx >= base.w - 3 || fy >= base.h - 3) return null;
	return [fx, fy];
}

// ------------------------------------------------------ Linear Algebra (f64)

// Jacobi eigendecomposition of symmetric N x N matrix A (row-major).
// Returns { vals: Float64Array(N), vecs: Float64Array(N*N) } with eigenvectors as columns.
function jacobiSymmetric(A, N, maxSweeps = 40) {
	const M = Float64Array.from(A);
	const V = new Float64Array(N * N);
	for (let i = 0; i < N; i++) V[i * N + i] = 1;
	for (let sw = 0; sw < maxSweeps; sw++) {
		let maxOff = 0;
		for (let p = 0; p < N - 1; p++) {
			for (let q = p + 1; q < N; q++) {
				const apq = M[p * N + q];
				if (Math.abs(apq) <= 1e-13) continue;
				maxOff = Math.max(maxOff, Math.abs(apq));
				const app = M[p * N + p], aqq = M[q * N + q];
				const tau = (aqq - app) / (2 * apq);
				const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
				const c = 1 / Math.sqrt(1 + t * t);
				const s = t * c;
				M[p * N + p] = app - t * apq;
				M[q * N + q] = aqq + t * apq;
				M[p * N + q] = M[q * N + p] = 0;
				for (let k = 0; k < N; k++) {
					if (k === p || k === q) continue;
					const mkp = M[k * N + p], mkq = M[k * N + q];
					M[k * N + p] = M[p * N + k] = c * mkp - s * mkq;
					M[k * N + q] = M[q * N + k] = s * mkp + c * mkq;
				}
				for (let k = 0; k < N; k++) {
					const vkp = V[k * N + p], vkq = V[k * N + q];
					V[k * N + p] = c * vkp - s * vkq;
					V[k * N + q] = s * vkp + c * vkq;
				}
			}
		}
		if (maxOff < 1e-12) break;
	}
	const vals = new Float64Array(N);
	for (let i = 0; i < N; i++) vals[i] = M[i * N + i];
	return { vals, vecs: V };
}

// Smallest right singular vector of M x N matrix A via eigendecomposition of A^T A.
function nullVector(A, M, N) {
	const AtA = new Float64Array(N * N);
	for (let r = 0; r < M; r++) {
		for (let i = 0; i < N; i++) {
			const ai = A[r * N + i];
			for (let j = i; j < N; j++) AtA[i * N + j] += ai * A[r * N + j];
		}
	}
	for (let i = 0; i < N; i++) for (let j = 0; j < i; j++) AtA[i * N + j] = AtA[j * N + i];
	const { vals, vecs } = jacobiSymmetric(AtA, N);
	let best = 0;
	for (let i = 1; i < N; i++) if (vals[i] < vals[best]) best = i;
	const v = new Float64Array(N);
	for (let i = 0; i < N; i++) v[i] = vecs[i * N + best];
	return v;
}

// 3x3 SVD via eigendecomposition of A^T A (sorted descending singular values).
function svd3(A) {
	const AtA = matMul3(matT3(A), A);
	const { vals, vecs } = jacobiSymmetric(AtA, 3);
	const order = [0, 1, 2].sort((a, b) => vals[b] - vals[a]);
	const S = order.map((i) => Math.sqrt(Math.max(0, vals[i])));
	const V = new Float64Array(9);
	for (let col = 0; col < 3; col++) {
		for (let r = 0; r < 3; r++) V[r * 3 + col] = vecs[r * 3 + order[col]];
	}
	const detV = V[0] * (V[4] * V[8] - V[5] * V[7]) - V[1] * (V[3] * V[8] - V[5] * V[6]) + V[2] * (V[3] * V[7] - V[4] * V[6]);
	if (detV < 0) for (let r = 0; r < 3; r++) V[r * 3 + 2] = -V[r * 3 + 2];

	const AV = matMul3(A, V);
	const U = new Float64Array(9);
	for (let col = 0; col < 2; col++) {
		const n = Math.hypot(AV[col], AV[3 + col], AV[6 + col]);
		if (n > 1e-12) for (let r = 0; r < 3; r++) U[r * 3 + col] = AV[r * 3 + col] / n;
	}
	// Third column via cross product to enforce right-handed orthonormal U.
	U[2] = U[3] * U[7] - U[6] * U[4];
	U[5] = U[6] * U[1] - U[0] * U[7];
	U[8] = U[0] * U[4] - U[3] * U[1];
	const n2 = Math.hypot(U[2], U[5], U[8]);
	if (n2 > 1e-12) { U[2] /= n2; U[5] /= n2; U[8] /= n2; }
	// Check sign of third column against AV[:, 2] if singular value > 0.
	if (S[2] > 1e-10) {
		const dot = U[2] * AV[2] + U[5] * AV[5] + U[8] * AV[8];
		if (dot < 0) { U[2] = -U[2]; U[5] = -U[5]; U[8] = -U[8]; }
	}
	return { U, S, V };
}

function det3(m) {
	return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
}

function rotAngle(R) {
	const tr = (R[0] + R[4] + R[8] - 1) * 0.5;
	return Math.acos(tr < -1 ? -1 : (tr > 1 ? 1 : tr));
}

// Kabsch/Wahba optimal rotation R such that R * u0[i] ≈ u1[i].
function solveKabsch(u0, u1, idxs) {
	const H = new Float64Array(9);
	for (const i of idxs) {
		const a = u0[i], b = u1[i];
		for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) H[r * 3 + c] += b[r] * a[c];
	}
	const { U, V } = svd3(H);
	const R = matMul3(U, matT3(V));
	if (det3(R) < 0) {
		const U2 = Float64Array.from(U);
		U2[2] = -U2[2]; U2[5] = -U2[5]; U2[8] = -U2[8];
		return matMul3(U2, matT3(V));
	}
	return R;
}

// Deterministic LCG PRNG for reproducible RANSAC.
function makeRng(seed = 1234567) {
	let s = seed >>> 0;
	return () => {
		s = (1664525 * s + 1013904223) >>> 0;
		return s / 4294967296;
	};
}

function sampleUnique(rng, n, k) {
	const out = [];
	while (out.length < k) {
		const idx = Math.floor(rng() * n);
		if (!out.includes(idx)) out.push(idx);
	}
	return out;
}

// Pure-rotation 2-point Kabsch RANSAC fallback (exact for tripod pan/tilt).
function estimateRotationKabsch(u0, u1, angThrRad = (1.5 * Math.PI) / 180) {
	const n = u0.length;
	const rng = makeRng(42);
	const cosThr = Math.cos(angThrRad);
	let bestInliers = [];
	let bestR = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
	for (let it = 0; it < 200; it++) {
		const pair = sampleUnique(rng, n, 2);
		const R = solveKabsch(u0, u1, pair);
		const inl = [];
		for (let i = 0; i < n; i++) {
			const a = u0[i], b = u1[i];
			const rx = R[0] * a[0] + R[1] * a[1] + R[2] * a[2];
			const ry = R[3] * a[0] + R[4] * a[1] + R[5] * a[2];
			const rz = R[6] * a[0] + R[7] * a[1] + R[8] * a[2];
			if (rx * b[0] + ry * b[1] + rz * b[2] >= cosThr) inl.push(i);
		}
		if (inl.length > bestInliers.length) {
			bestInliers = inl;
			bestR = R;
		}
	}
	if (bestInliers.length >= 4) bestR = solveKabsch(u0, u1, bestInliers);
	return { R: bestR, inliers: bestInliers.length, mode: 'kabsch' };
}

// Hartley isotropic normalization for 2D projective points [x, y] indexed by `idxs`.
function hartleyTransform(pts, idxs) {
	const m = idxs.length;
	let mx = 0, my = 0;
	for (const i of idxs) { mx += pts[i][0]; my += pts[i][1]; }
	mx /= m; my /= m;
	let meanDist = 0;
	for (const i of idxs) meanDist += Math.hypot(pts[i][0] - mx, pts[i][1] - my);
	meanDist /= m;
	const s = meanDist > 1e-12 ? Math.SQRT2 / meanDist : 1;
	const T = new Float64Array([
		s, 0, -s * mx,
		0, s, -s * my,
		0, 0, 1,
	]);
	return { T, mx, my, s };
}

function solveEssential8Point(p0, p1, idxs) {
	const m = idxs.length;
	const t0 = hartleyTransform(p0, idxs);
	const t1 = hartleyTransform(p1, idxs);
	const A = new Float64Array(m * 9);
	for (let r = 0; r < m; r++) {
		const i = idxs[r];
		const ax = (p0[i][0] - t0.mx) * t0.s;
		const ay = (p0[i][1] - t0.my) * t0.s;
		const bx = (p1[i][0] - t1.mx) * t1.s;
		const by = (p1[i][1] - t1.my) * t1.s;
		const o = r * 9;
		// b_n^T E_n a_n = 0
		A[o] = bx * ax; A[o + 1] = bx * ay; A[o + 2] = bx;
		A[o + 3] = by * ax; A[o + 4] = by * ay; A[o + 5] = by;
		A[o + 6] = ax; A[o + 7] = ay; A[o + 8] = 1;
	}
	const En = nullVector(A, m, 9);
	const Eraw = matMul3(matMul3(matT3(t1.T), En), t0.T);
	const { U, V } = svd3(Eraw);
	return matMul3(matMul3(U, new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 0])), matT3(V));
}

// Normalized 8-point Essential Matrix RANSAC + cheirality check.
function estimateRelativeRotation(u0, u1, focalPx) {
	const n = u0.length;
	const I = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
	if (n < 8) return { R: I, inliers: 0, mode: 'identity' };

	// Estimate pure-rotation fit first so tiny-parallax / tripod pans stay exact.
	const kabsch = estimateRotationKabsch(u0, u1, 2.0 / Math.max(focalPx, 100));
	if (n < 16) return kabsch;

	// Projective image-plane coordinates (z = 1) for the 8-point Essential Matrix.
	const p0 = u0.map((v) => [v[0] / v[2], v[1] / v[2]]);
	const p1 = u1.map((v) => [v[0] / v[2], v[1] / v[2]]);

	const rng = makeRng(1337);
	const sampsonThr = Math.pow(1.8 / Math.max(focalPx, 100), 2);
	let bestE = null, bestInliers = [];

	for (let it = 0; it < 250; it++) {
		const idxs = sampleUnique(rng, n, 8);
		const E = solveEssential8Point(p0, p1, idxs);
		const inl = [];
		for (let i = 0; i < n; i++) {
			const a = p0[i], b = p1[i];
			const ea0 = E[0] * a[0] + E[1] * a[1] + E[2];
			const ea1 = E[3] * a[0] + E[4] * a[1] + E[5];
			const ea2 = E[6] * a[0] + E[7] * a[1] + E[8];
			const etb0 = E[0] * b[0] + E[3] * b[1] + E[6];
			const etb1 = E[1] * b[0] + E[4] * b[1] + E[7];
			const num = b[0] * ea0 + b[1] * ea1 + ea2;
			const den = ea0 * ea0 + ea1 * ea1 + etb0 * etb0 + etb1 * etb1;
			if (den > 1e-18 && (num * num) / den < sampsonThr) inl.push(i);
		}
		if (inl.length > bestInliers.length) {
			bestInliers = inl;
			bestE = E;
		}
	}

	// If pure rotation already explains >= 85% of correspondences as well as E, prefer Kabsch
	// (avoids ill-conditioned E under zero-translation tripod pans!).
	if (!bestE || bestInliers.length < 12 || (kabsch.inliers >= bestInliers.length * 0.85 && kabsch.inliers >= Math.max(12, n * 0.5))) {
		return kabsch;
	}

	// Refine E on all inliers with Hartley normalization.
	const eRef = solveEssential8Point(p0, p1, bestInliers);
	const { U, V } = svd3(eRef);
	const W = new Float64Array([0, -1, 0, 1, 0, 0, 0, 0, 1]);
	const R1 = matMul3(matMul3(U, W), matT3(V));
	const R2 = matMul3(matMul3(U, matT3(W)), matT3(V));
	const t = [U[2], U[5], U[8]];
	const cands = [
		{ R: R1, t },
		{ R: R1, t: [-t[0], -t[1], -t[2]] },
		{ R: R2, t },
		{ R: R2, t: [-t[0], -t[1], -t[2]] },
	];
	let bestCount = -1, bestR = kabsch.R;
	for (const c of cands) {
		let R = c.R;
		if (det3(R) < 0) R = new Float64Array(R.map((v) => -v));
		// Cheirality: triangulate depth z1, z2 along rays b ≈ z1 * (R a) + t.
		let pos = 0;
		for (const i of bestInliers) {
			const a = u0[i], b = u1[i];
			const ra = [
				R[0] * a[0] + R[1] * a[1] + R[2] * a[2],
				R[3] * a[0] + R[4] * a[1] + R[5] * a[2],
				R[6] * a[0] + R[7] * a[1] + R[8] * a[2],
			];
			const n11 = ra[0] * ra[0] + ra[1] * ra[1] + ra[2] * ra[2];
			const n12 = -(ra[0] * b[0] + ra[1] * b[1] + ra[2] * b[2]);
			const n22 = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
			const det = n11 * n22 - n12 * n12;
			if (Math.abs(det) < 1e-8) continue;
			const r1 = -(ra[0] * c.t[0] + ra[1] * c.t[1] + ra[2] * c.t[2]);
			const r2 = b[0] * c.t[0] + b[1] * c.t[1] + b[2] * c.t[2];
			const z1 = (n22 * r1 - n12 * r2) / det;
			const z2 = (-n12 * r1 + n11 * r2) / det;
			if (z1 > 0 && z2 > 0) pos++;
		}
		if (pos > bestCount) { bestCount = pos; bestR = R; }
	}
	if (bestCount < Math.max(8, bestInliers.length * 0.4)) return kabsch;
	return { R: bestR, inliers: bestCount, mode: 'essential' };
}

// Compute R_delta between two images (for unit testing too).
export function estimatePairRotation(imgA, imgB, K, { maskBoxA = null, maskBoxB = null, maxSide = 480 } = {}) {
	const ga = toGrayDownscaled(imgA, maxSide);
	const gb = toGrayDownscaled(imgB, maxSide);
	const pyrA = buildPyramid(ga.data, ga.w, ga.h, 4);
	const pyrB = buildPyramid(gb.data, gb.w, gb.h, 4);
	const maskA = maskBoxA ? [maskBoxA[0] * ga.sx, maskBoxA[1] * ga.sy, maskBoxA[2] * ga.sx, maskBoxA[3] * ga.sy] : null;
	const maskB = maskBoxB ? [maskBoxB[0] * gb.sx, maskBoxB[1] * gb.sy, maskBoxB[2] * gb.sx, maskBoxB[3] * gb.sy] : null;
	const corners = detectCorners(ga.data, ga.w, ga.h, maskA, 280);
	const fx = K[0] * ga.sx, fy = K[1] * ga.sy, cx = K[2] * ga.sx, cy = K[3] * ga.sy;
	const u0 = [], u1 = [];
	for (const pt of corners) {
		const fwd = trackPointKlt(pyrA, pyrB, pt.x, pt.y);
		if (!fwd) continue;
		if (maskB && fwd[0] >= maskB[0] && fwd[0] <= maskB[2] && fwd[1] >= maskB[1] && fwd[1] <= maskB[3]) continue;
		const bwd = trackPointKlt(pyrB, pyrA, fwd[0], fwd[1]);
		if (!bwd || Math.hypot(bwd[0] - pt.x, bwd[1] - pt.y) > 1.5) continue;
		const rx0 = (pt.x - cx) / fx, ry0 = (pt.y - cy) / fy;
		const n0 = Math.hypot(rx0, ry0, 1);
		const rx1 = (fwd[0] - cx) / fx, ry1 = (fwd[1] - cy) / fy;
		const n1 = Math.hypot(rx1, ry1, 1);
		u0.push([rx0 / n0, ry0 / n0, 1 / n0]);
		u1.push([rx1 / n1, ry1 / n1, 1 / n1]);
	}
	return { ...estimateRelativeRotation(u0, u1, fx), matches: u0.length };
}

export function camAngvelFromRotations(R_w2c, L) {
	const out = new Float32Array(L * 6);
	for (let f = 0; f < L; f++) {
		if (f < L - 1) {
			const R0 = R_w2c.subarray(f * 9, f * 9 + 9);
			const R1 = R_w2c.subarray((f + 1) * 9, (f + 1) * 9 + 9);
			const rel = matMul3(R1, matT3(R0));
			out.set(matToRot6d(rel), f * 6);
		} else if (L > 1) {
			out.set(out.subarray((L - 2) * 6, (L - 1) * 6), f * 6);
		} else {
			out.set([1, 0, 0, 0, 1, 0], 0);
		}
	}
	return out;
}

function enlargeBox(box, frac = 0.1) {
	if (!box) return null;
	const w = box[2] - box[0], h = box[3] - box[1];
	return [box[0] - w * frac, box[1] - h * frac, box[2] + w * frac, box[3] + h * frac];
}

// Compute camera rotations R_w2c [L, 9] and cam_angvel [L, 6] for a clip.
export function estimateCameraMotion(source, bbxXyxy, K, { staticCam = false, step = 4, onFrame = null } = {}) {
	const L = source.count;
	const R_w2c = new Float64Array(L * 9);
	if (staticCam || L <= 1) {
		for (let f = 0; f < L; f++) R_w2c.set([1, 0, 0, 0, 1, 0, 0, 0, 1], f * 9);
		return { R_w2c, camAngvel: camAngvelFromRotations(R_w2c, L) };
	}

	const sampleIdxs = [];
	for (let i = 0; i < L; i += step) sampleIdxs.push(i);
	if (sampleIdxs[sampleIdxs.length - 1] !== L - 1) sampleIdxs.push(L - 1);

	const qSamples = new Array(sampleIdxs.length);
	qSamples[0] = [0, 0, 0, 1];
	let Rcur = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
	let prevImg = source.read(sampleIdxs[0]);
	for (let si = 1; si < sampleIdxs.length; si++) {
		const ia = sampleIdxs[si - 1], ib = sampleIdxs[si];
		const currImg = source.read(ib);
		const ma = bbxXyxy ? enlargeBox(bbxXyxy.subarray(ia * 4, ia * 4 + 4)) : null;
		const mb = bbxXyxy ? enlargeBox(bbxXyxy.subarray(ib * 4, ib * 4 + 4)) : null;
		const res = estimatePairRotation(prevImg, currImg, K, { maskBoxA: ma, maskBoxB: mb });
		const ang = rotAngle(res.R);
		if (res.inliers < 12 || ang > (45 * Math.PI) / 180) {
			llm.print(`  VO: frames ${ia}->${ib} weak (${res.inliers}/${res.matches} inliers, ${(ang * 180 / Math.PI).toFixed(1)} deg), holding identity`);
		} else {
			Rcur = matMul3(res.R, Rcur);
		}
		qSamples[si] = matToQuat(Rcur);
		prevImg = currImg;
		if (onFrame) onFrame(si, sampleIdxs.length - 1);
	}

	// SLERP-interpolate sample rotations to every frame.
	for (let si = 0; si < sampleIdxs.length - 1; si++) {
		const i0 = sampleIdxs[si], i1 = sampleIdxs[si + 1];
		const q0 = qSamples[si], q1 = qSamples[si + 1];
		for (let f = i0; f <= i1; f++) {
			const t = i1 > i0 ? (f - i0) / (i1 - i0) : 0;
			R_w2c.set(quatToMat(qslerp(q0, q1, t)), f * 9);
		}
	}
	return { R_w2c, camAngvel: camAngvelFromRotations(R_w2c, L) };
}
