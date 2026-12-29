// SAM 3D Body over a folder of video frames: one person, followed from frame
// to frame by a box around the keypoints the frame before found, in place of
// a person detector.
//
//   const paths = listFrames('frames/');           // ffmpeg -i clip.mp4 frames/%05d.png
//   const posed = await poseFrames(model, paths, { bbox, onFrame });
//
// Each posed frame keeps what a motion and an overlay need, not the whole
// pose: model parameters, camera translation, the 2D keypoints, the box.

import { llm } from '/core/llm.js';

const IMAGE = /\.(png|jpe?g)$/i;

// The frame images in `dir`, in name order (zero-padded numbers sort right).
export function listFrames(dir) {
	const paths = llm.listDir(dir).filter((e) => !e.dir && IMAGE.test(e.name)).map((e) => `${dir.replace(/\/+$/, '')}/${e.name}`);
	if (paths.length === 0) throw new Error(`${dir} holds no .png or .jpg frames`);
	return paths;
}

// A person box [x1, y1, x2, y2] around 2D keypoints [70 * 2]: a margin on each
// side and more above, where the keypoints stop short of the top of the head.
export function keypointBox(kp, width, height) {
	let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity;
	for (let i = 0; i < kp.length; i += 2) {
		x1 = Math.min(x1, kp[i]);
		x2 = Math.max(x2, kp[i]);
		y1 = Math.min(y1, kp[i + 1]);
		y2 = Math.max(y2, kp[i + 1]);
	}
	const w = x2 - x1, h = y2 - y1;
	const box = [x1 - 0.1 * w, y1 - 0.15 * h, x2 + 0.1 * w, y2 + 0.05 * h];
	box[0] = Math.max(0, box[0]);
	box[1] = Math.max(0, box[1]);
	box[2] = Math.min(width, box[2]);
	box[3] = Math.min(height, box[3]);
	if (!(box[2] - box[0] >= 16 && box[3] - box[1] >= 16)) return null;
	return box;
}

// How much of a pose the crop saw: the fraction of its keypoints inside it.
function inCrop(pose) {
	const c = pose.pred_keypoints_2d_cropped;
	let n = 0;
	for (let i = 0; i < c.length; i += 2) if (Math.abs(c[i]) <= 0.5 && Math.abs(c[i + 1]) <= 0.5) n++;
	return n / (c.length / 2);
}

// Downsample an image to at most `maxSide` on its longer edge, averaging pixels
// inside each destination cell to suppress compression noise.
function downsampleRgb(img, maxSide = 160) {
	const { width, height, channels, pixels } = img;
	const scale = Math.min(1, maxSide / Math.max(width, height));
	const dw = Math.max(1, Math.round(width * scale));
	const dh = Math.max(1, Math.round(height * scale));
	const out = new Uint8Array(dw * dh * 3);
	for (let y = 0; y < dh; y++) {
		const y0 = Math.floor((y * height) / dh);
		const y1 = Math.max(y0 + 1, Math.floor(((y + 1) * height) / dh));
		for (let x = 0; x < dw; x++) {
			const x0 = Math.floor((x * width) / dw);
			const x1 = Math.max(x0 + 1, Math.floor(((x + 1) * width) / dw));
			let r = 0, g = 0, b = 0, n = 0;
			for (let sy = y0; sy < y1; sy++) {
				for (let sx = x0; sx < x1; sx++) {
					const o = (sy * width + sx) * channels;
					r += pixels[o];
					g += pixels[o + 1];
					b += pixels[o + 2];
					n++;
				}
			}
			const d = (y * dw + x) * 3;
			out[d] = Math.round(r / n);
			out[d + 1] = Math.round(g / n);
			out[d + 2] = Math.round(b / n);
		}
	}
	return { width: dw, height: dh, pixels: out };
}

// Largest 4-connected component box passing area [0.5%, 65%] and aspect [0.15, 2.5].
function largestSubjectBox(mask, width, height) {
	const np = width * height;
	const visited = new Uint8Array(np);
	const stack = new Int32Array(np);
	const minArea = np * 0.005;
	const maxArea = np * 0.65;
	let bestArea = 0;
	let best = null;
	for (let start = 0; start < np; start++) {
		if (!mask[start] || visited[start]) continue;
		let top = 0;
		stack[top++] = start;
		visited[start] = 1;
		let area = 0;
		let x1 = width, y1 = height, x2 = -1, y2 = -1;
		while (top > 0) {
			const p = stack[--top];
			area++;
			const x = p % width;
			const y = (p - x) / width;
			if (x < x1) x1 = x;
			if (x > x2) x2 = x;
			if (y < y1) y1 = y;
			if (y > y2) y2 = y;
			if (x > 0 && mask[p - 1] && !visited[p - 1]) { visited[p - 1] = 1; stack[top++] = p - 1; }
			if (x + 1 < width && mask[p + 1] && !visited[p + 1]) { visited[p + 1] = 1; stack[top++] = p + 1; }
			if (y > 0 && mask[p - width] && !visited[p - width]) { visited[p - width] = 1; stack[top++] = p - width; }
			if (y + 1 < height && mask[p + width] && !visited[p + width]) { visited[p + width] = 1; stack[top++] = p + width; }
		}
		if (area < minArea || area > maxArea || area <= bestArea) continue;
		const bw = x2 - x1 + 1, bh = y2 - y1 + 1;
		const aspect = bw / bh;
		if (aspect < 0.15 || aspect > 2.5) continue;
		bestArea = area;
		best = [x1, y1, x2 + 1, y2 + 1];
	}
	if (!best) return null;
	const w = best[2] - best[0], h = best[3] - best[1];
	const box = [
		Math.max(0, best[0] - 0.18 * w),
		Math.max(0, best[1] - 0.15 * h),
		Math.min(width, best[2] + 0.18 * w),
		Math.min(height, best[3] + 0.18 * h),
	];
	const bw = box[2] - box[0], bh = box[3] - box[1];
	if (bw < 16 || bh < 16 || bw * bh > 0.92 * np) return null;
	return box;
}

/**
 * Detect a rough subject box [x1, y1, x2, y2] in frame 0 from sampled RGB
 * frames (`Uint8Array` or `{ pixels, channels }`).
 *
 * Path A diffs frame 0 against the per-pixel temporal median when at least 4
 * frames are given (catches moving subjects even on gradients or clutter).
 * Path B falls back to diffing frame 0 against a uniform border backdrop
 * (`borderStd < 22`) for stationary subjects. Returns null if inconclusive.
 */
export function detectSubjectBox(frames, width, height) {
	if (!frames || frames.length === 0 || width < 16 || height < 16) return null;
	const np = width * height;
	const raw = frames.map((f) => (f instanceof Uint8Array ? f : f.pixels));
	const chans = raw.map((p, i) => (frames[i] instanceof Uint8Array ? Math.round(p.length / np) : frames[i].channels));
	const f0 = raw[0], c0 = chans[0];

	// Path A: temporal median foreground mask against frame 0.
	if (frames.length >= 4) {
		const n = frames.length;
		const vals = new Uint8Array(n);
		const mid = n >> 1;
		const mask = new Uint8Array(np);
		for (let p = 0; p < np; p++) {
			let maxDiff = 0;
			const o0 = p * c0;
			for (let c = 0; c < 3; c++) {
				for (let t = 0; t < n; t++) {
					const v = raw[t][p * chans[t] + c];
					let j = t;
					while (j > 0 && vals[j - 1] > v) {
						vals[j] = vals[j - 1];
						j--;
					}
					vals[j] = v;
				}
				const med = (n & 1) ? vals[mid] : Math.round((vals[mid - 1] + vals[mid]) * 0.5);
				const d = Math.abs(f0[o0 + c] - med);
				if (d > maxDiff) maxDiff = d;
			}
			if (maxDiff > 24) mask[p] = 1;
		}
		const found = largestSubjectBox(mask, width, height);
		if (found) return found;
	}

	// Path B: uniform border-backdrop fallback for static subjects.
	let sr = 0, sg = 0, sb = 0, sr2 = 0, sg2 = 0, sb2 = 0, bn = 0;
	const addBorder = (x, y) => {
		const o = (y * width + x) * c0;
		const r = f0[o], g = f0[o + 1], b = f0[o + 2];
		sr += r; sg += g; sb += b;
		sr2 += r * r; sg2 += g * g; sb2 += b * b;
		bn++;
	};
	for (let x = 0; x < width; x++) {
		addBorder(x, 0);
		if (height > 1) addBorder(x, height - 1);
	}
	for (let y = 1; y < height - 1; y++) {
		addBorder(0, y);
		if (width > 1) addBorder(width - 1, y);
	}
	const mr = sr / bn, mg = sg / bn, mb = sb / bn;
	const vr = Math.max(0, sr2 / bn - mr * mr);
	const vg = Math.max(0, sg2 / bn - mg * mg);
	const vb = Math.max(0, sb2 / bn - mb * mb);
	const borderStd = Math.sqrt((vr + vg + vb) / 3);
	if (borderStd >= 22) return null;

	const thresh = Math.max(24, borderStd * 3);
	const mask = new Uint8Array(np);
	for (let p = 0; p < np; p++) {
		const o = p * c0;
		const dr = f0[o] - mr, dg = f0[o + 1] - mg, db = f0[o + 2] - mb;
		if (Math.hypot(dr, dg, db) > thresh) mask[p] = 1;
	}
	return largestSubjectBox(mask, width, height);
}

// Sample up to `maxSample` evenly spaced frames (always including frame 0) at
// reduced resolution and return a full-resolution subject box for frame 0.
export function detectInitialBox(paths, { maxSample = 16 } = {}) {
	if (!paths || paths.length === 0) return null;
	const count = Math.min(paths.length, Math.max(1, maxSample));
	const sampled = [];
	let fullW = 0, fullH = 0, dw = 0, dh = 0;
	for (let k = 0; k < count; k++) {
		const idx = count === 1 ? 0 : Math.round((k * (paths.length - 1)) / (count - 1));
		const img = llm.image.load(paths[idx]);
		if (k === 0) { fullW = img.width; fullH = img.height; }
		const small = downsampleRgb(img, 160);
		if (k === 0) { dw = small.width; dh = small.height; }
		if (small.width !== dw || small.height !== dh) continue;
		sampled.push(small.pixels);
	}
	const box = detectSubjectBox(sampled, dw, dh);
	if (!box) return null;
	const sx = fullW / dw, sy = fullH / dh;
	const scaled = [
		Math.max(0, box[0] * sx),
		Math.max(0, box[1] * sy),
		Math.min(fullW, box[2] * sx),
		Math.min(fullH, box[3] * sy),
	];
	const bw = scaled[2] - scaled[0], bh = scaled[3] - scaled[1];
	if (bw < 16 || bh < 16 || bw * bh > 0.92 * fullW * fullH) return null;
	return scaled;
}

/**
 * Poses every frame of `paths` in turn.
 *
 *   bbox     the person's box in the first frame; without one, auto-detects
 *            the subject box across sampled frames (falling back to the whole
 *            frame if inconclusive or cropped tightly), then re-poses frame 0
 *            in the box its keypoints found
 *   focal    focal length in pixels (the image diagonal without one)
 *   hands    pose the hands as well (the model loaded with them)
 *   onFrame  (record, index, count) after each frame, awaited
 *
 * Returns a record a frame: { path, size, bbox, camera, params [204],
 * cam_t [3], keypoints_2d [140], in_crop }, and with hands `hands` [left,
 * right], whether each hand decoder's hand was used; a hand it was not used
 * for keeps the finger angles of the last frame it was (holdHands).
 */
export async function poseFrames(model, paths, { bbox = null, focal = null, hands = false, handStride = 1, onFrame = null } = {}) {
	const out = [];
	let autoBox = null;
	if (!bbox && paths.length > 0) {
		autoBox = detectInitialBox(paths);
		if (autoBox) llm.print(`  auto bbox: [${autoBox.map((v) => Math.round(v)).join(', ')}]`);
	}
	let box = bbox ?? autoBox;
	const stride = Math.max(1, Math.trunc(handStride));
	for (let i = 0; i < paths.length; i++) {
		const t0 = llm.now();
		const img = llm.image.load(paths[i]);
		// Hand passes on every `stride`th frame; the others take their fingers
		// from those (holdHands).
		const handPass = hands && i % stride === 0;
		// The first frame without an explicit box is posed once for the box alone: no hands.
		const search = i === 0 && !bbox;
		let pose = await model.poseImage(img, { bbox: box, focal, hands: handPass && !search, quiet: true });
		if (search) {
			if (autoBox && inCrop(pose) < 0.7) {
				pose = await model.poseImage(img, { bbox: null, focal, hands: false, quiet: true });
			}
			const found = keypointBox(pose.pred_keypoints_2d, img.width, img.height);
			if (found || handPass) pose = await model.poseImage(img, { bbox: found, focal, hands: handPass, quiet: true });
		}
		const record = {
			path: paths[i],
			size: [img.width, img.height],
			bbox: pose.bbox.slice(),
			camera: pose.camera.slice(),
			params: Float64Array.from(pose.mhr_model_params),
			cam_t: Array.from(pose.pred_cam_t),
			keypoints_2d: Float64Array.from(pose.pred_keypoints_2d),
			in_crop: inCrop(pose),
		};
		if (hands) {
			record.hands = pose.hands_used ? pose.hands_used.slice() : [false, false];
			record.hand_pass = handPass;
		}
		out.push(record);
		// The next frame's box: around this one's keypoints, or this box again
		// when they make none.
		box = keypointBox(record.keypoints_2d, img.width, img.height) ?? record.bbox;
		llm.print(`frame ${i + 1}/${paths.length} (${llm.since(t0)})`);
		await onFrame?.(record, i, paths.length);
	}
	if (hands) {
		const [l, r] = holdHands(out, [model.heads.handLeft, model.heads.handRight], { stride });
		llm.print(`  hands from neighbouring accepted frames: left ${l.held} held, ${l.blended} blended; right ${r.held} held, ${r.blended} blended; of ${out.length} frames`);
	}
	return out;
}

/**
 * Each hand's finger angles through the frames the hand decoder's hand was
 * not used for (`record.hands` [left, right] false: rejected, or no hand pass
 * there): the body decoder's rough fingers would flicker in and out. A gap
 * between two accepted frames no longer than `stride` - 1 frames (what
 * hand_stride skips) is blended linearly between them; a longer one, or one
 * at either end, keeps the last accepted frame's angles (the first's, before
 * it). The wrist stays the body decoder's, which still sees the arm. `sides`
 * are the model-parameter indices of each hand's angles [left, right]. In
 * place; returns each hand's { held, blended } frame counts.
 */
export function holdHands(posed, sides, { stride = 1 } = {}) {
	return sides.map((idx, s) => {
		const used = posed.map((r) => !!r.hands?.[s]);
		const counts = { held: 0, blended: 0 };
		const first = used.indexOf(true);
		if (first < 0) return counts;
		let prev = -1;
		for (let f = 0; f < posed.length; f++) {
			if (used[f]) { prev = f; continue; }
			let next = f + 1;
			while (next < posed.length && !used[next]) next++;
			const gap = next - prev - 1;
			if (prev >= 0 && next < posed.length && gap < stride) {
				const u = (f - prev) / (next - prev), a = posed[prev].params, b = posed[next].params;
				for (const i of idx) posed[f].params[i] = a[i] + (b[i] - a[i]) * u;
				counts.blended++;
			} else {
				const from = posed[prev >= 0 ? prev : first].params;
				for (const i of idx) posed[f].params[i] = from[i];
				counts.held++;
			}
		}
		return counts;
	});
}
