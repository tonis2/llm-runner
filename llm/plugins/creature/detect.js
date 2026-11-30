// A joint finder made for one rig: DINOv3's patch features under a small head
// trained on pictures of that rig in poses it can take (train.js, from
// Rigsmith's render_poses). It finds every joint it was trained on in a frame,
// with no labels, as the tracker's tracks: what /fit takes.
//
//   const finder = Finder.load('zidane.finder.safetensors');
//   const tracks = await finder.detect(encoder, frames, { region });
//
// The head, per patch: the token [D] through the PCA the trainer found
// (whitened, [K]), a hidden layer [H] with relu, a score per joint [J]. A
// joint's scores over the picture's patches, softmaxed, are where it is: the
// peak, placed between patches by the parabola through the log scores about it,
// and the mass near the peak as how sure (the trainer fitted the softmax to a
// Gaussian of `sigma` patches there, and a Gaussian's log is that parabola).
// The second peak is kept too, as a second hypothesis, when it holds mass of
// its own: a left leg's heatmap often lights the right leg as well, and the fit
// takes whichever its motion agrees with.
//
// Frames are looked at twice: once whole (or `region`), to find the figure,
// and again cropped square round the joints found then, as the trainer framed
// its pictures (the joints' box `fill` of the side), the crop's centre and side
// smoothed over the clip. With `flip`, the crop is looked at mirrored as well,
// each joint's scores there read as its partner's (left for right), and the
// two averaged.
//
// Hands are small in a picture of the whole body: a hand is a few patches,
// its knuckles one or two. A finder with `hands` looks again at each hand,
// cropped square round where the first look put it (`scale` times the joints'
// box) at `size` pixels, with a head of its own; the left hand mirrored, so the
// one head knows a right hand. Its points (the wrist, the knuckles, the finger
// tips) replace the first look's. `feet` the same: the ankle, the toes and the
// heel.
//
// The finder file is a .safetensors: pca [K, D], pca_bias [K], w1 [H, K],
// b1 [H], w2 [J, H], b2 [J] in float32, the hand head's as hand_pca and so on
// (the foot head's foot_pca),
// and `finder` in its metadata, JSON: { version, joints, size, dim, layers?,
// rank, hidden, sigma, fill, landmarks?, hands?, feet?, report }, hands { size, rank,
// hidden, sigma, scale, points, hands: [{ points, anchors, mirror }], report }.
// `layers`: the DINOv3 blocks laid beside the last one's patches (dim is the
// backbone's width times their number plus one).
// `joints` are the points it finds: the rig's joints, then its landmarks
// (points of the mesh, [{ name, joint, offset }]: the joint each rides and its
// place from that joint at rest), which the fit takes as markers.

import { llm, f32 } from '/core/llm.js';
import * as op from '/core/ops.js';
import { submit, breathe, breathing } from '/core/gpu.js';
import { PATCH } from '/core/models/dinov3.js';
import { uploadImage, warpCropGpu, boxAffine } from '/core/image/warp.js';
import { bad } from './request.js';

export const FINDER_VERSION = 1;
const NAMES = ['pca', 'pca_bias', 'w1', 'b1', 'w2', 'b2'];
// The parts looked at again, closer, each with a head of its own: their key
// in the metadata and their weights' prefix.
export const PART_KINDS = [{ kind: 'hands', prefix: 'hand' }, { kind: 'feet', prefix: 'foot' }];

function upload(data, shape = [data.length]) {
	const t = f32(data.length, shape);
	t.buffer.write(data);
	return t;
}

// The head's weights on the GPU and the matmuls through them. Training keeps
// its own copies of the trainable four and writes them back here (set()).
export class Head {
	// `w` { pca, pca_bias, w1, b1, w2, b2 } as Float32Arrays.
	constructor(w, { dim, rank, hidden, joints }) {
		Object.assign(this, { dim, rank, hidden, joints });
		this.g = {
			pca: upload(w.pca, [dim, rank]), pcaBias: upload(w.pca_bias),
			w1: upload(w.w1, [rank, hidden]), b1: upload(w.b1),
			w2: upload(w.w2, [hidden, joints]), b2: upload(w.b2),
		};
	}

	set(name, data) { this.g[name].buffer.write(data); }

	dispose() {
		for (const t of Object.values(this.g)) t.dispose();
		this.g = null;
	}

	// tokens [n, D] -> features [n, K] (whitened PCA).
	project(tokens, out, n) {
		op.matmul(this.g.pca, tokens, out, this.rank, this.dim, n);
		op.biasAdd(out, this.g.pcaBias, n * this.rank, this.rank);
	}

	// features [n, K] -> hidden [n, H], relu'd.
	hide(features, out, n) {
		op.matmul(this.g.w1, features, out, this.hidden, this.rank, n);
		op.biasAdd(out, this.g.b1, n * this.hidden, this.hidden);
		op.relu(out, n * this.hidden);
	}

	// hidden [n, H] -> scores [n, J].
	score(hidden, out, n) {
		op.matmul(this.g.w2, hidden, out, this.joints, this.hidden, n);
		op.biasAdd(out, this.g.b2, n * this.joints, this.joints);
	}

	// tokens [n, D] -> scores [n, J], read back.
	scores(tokens, n) {
		const f = f32(n * this.rank), h = f32(n * this.hidden), s = f32(n * this.joints);
		try {
			this.project(tokens, f, n);
			this.hide(f, h, n);
			this.score(h, s, n);
			submit();
			return new Float32Array(s.buffer.readBytes(0, n * this.joints * 4).buffer);
		} finally {
			f.dispose();
			h.dispose();
			s.dispose();
		}
	}
}

// A finder's file: the weights and what they were trained for.
export function saveFinder(path, weights, meta) {
	const header = {}, parts = [];
	let at = 0;
	const shape = (rank, hidden, joints) => [[rank, meta.dim], [rank], [hidden, rank], [hidden], [joints, hidden], [joints]];
	const shapes = Object.fromEntries(NAMES.map((n, i) => [n, shape(meta.rank, meta.hidden, meta.joints.length)[i]]));
	for (const { kind, prefix } of PART_KINDS) {
		const h = meta[kind];
		if (h) NAMES.forEach((n, i) => { shapes[`${prefix}_${n}`] = shape(h.rank, h.hidden, h.points.length)[i]; });
	}
	for (const name of Object.keys(shapes)) {
		const data = weights[name];
		if (data.length !== shapes[name].reduce((a, b) => a * b, 1)) throw new Error(`finder: ${name} has ${data.length} values for shape ${shapes[name]}`);
		header[name] = { dtype: 'F32', shape: shapes[name], data_offsets: [at, at + data.length * 4] };
		parts.push(data);
		at += data.length * 4;
	}
	header.__metadata__ = { finder: JSON.stringify({ version: FINDER_VERSION, ...meta }) };
	let json = JSON.stringify(header);
	while ((8 + json.length) % 8) json += ' ';
	const bytes = new Uint8Array(8 + json.length + at);
	new DataView(bytes.buffer).setUint32(0, json.length, true);
	for (let i = 0; i < json.length; i++) bytes[8 + i] = json.charCodeAt(i);
	let p = 8 + json.length;
	for (const data of parts) {
		bytes.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), p);
		p += data.byteLength;
	}
	llm.writeBytes(path, bytes);
}

// A joint's best peaks in its scores (column j of [N, J]) over a gw x gh grid:
// [{ at: [gx, gy], mass }], the best first, a second one (a peak of its own) at
// least 3 patches away when it holds `second` of the mass or more.
//
// A peak's place between patches: along x, the parabola through the log scores
// left of, at and right of it, summed over its row and the rows either side
// (each row of a Gaussian's log is the same parabola, so the sum is too, with a
// third of the noise); along y the same over columns. A centroid of the
// probabilities would pull it toward the patch's centre, and a joint moving
// across patches would jump.
export function peaks(scores, j, J, gw, gh, { second = 0.15 } = {}) {
	const N = gw * gh;
	let m = -Infinity;
	for (let n = 0; n < N; n++) if (scores[n * J + j] > m) m = scores[n * J + j];
	const p = new Float64Array(N);
	let z = 0;
	for (let n = 0; n < N; n++) { p[n] = Math.exp(scores[n * J + j] - m); z += p[n]; }
	for (let n = 0; n < N; n++) p[n] /= z;
	const s = (x, y) => scores[(y * gw + x) * J + j];
	// Along one axis: the parabola's vertex from the summed differences.
	const vertex = (num, den) => (den > 1e-6 ? Math.max(-0.5, Math.min(0.5, num / (2 * den))) : 0);
	const r = Math.max(2, Math.round(gw / 16));
	const around = (b, rad) => {
		const bx = b % gw, by = Math.floor(b / gw), ri = Math.ceil(rad), r2 = rad * rad;
		let mass = 0;
		for (let y = Math.max(0, by - ri); y <= Math.min(gh - 1, by + ri); y++) {
			for (let x = Math.max(0, bx - ri); x <= Math.min(gw - 1, bx + ri); x++) {
				if ((x - bx) ** 2 + (y - by) ** 2 <= r2) mass += p[y * gw + x];
			}
		}
		let dx = 0, dy = 0;
		if (bx > 0 && bx < gw - 1) {
			let num = 0, den = 0;
			for (let y = Math.max(0, by - 1); y <= Math.min(gh - 1, by + 1); y++) {
				const l = s(bx - 1, y), c = s(bx, y), q = s(bx + 1, y);
				num += q - l; den += 2 * c - l - q;
			}
			dx = vertex(num, den);
		}
		if (by > 0 && by < gh - 1) {
			let num = 0, den = 0;
			for (let x = Math.max(0, bx - 1); x <= Math.min(gw - 1, bx + 1); x++) {
				const u = s(x, by - 1), c = s(x, by), d = s(x, by + 1);
				num += d - u; den += 2 * c - u - d;
			}
			dy = vertex(num, den);
		}
		return { at: [bx + dx, by + dy], mass };
	};
	// Whether patch n is at least as likely as every patch round it.
	const crest = (n) => {
		const nx = n % gw, ny = Math.floor(n / gw);
		for (let y = Math.max(0, ny - 1); y <= Math.min(gh - 1, ny + 1); y++) {
			for (let x = Math.max(0, nx - 1); x <= Math.min(gw - 1, nx + 1); x++) if (p[y * gw + x] > p[n]) return false;
		}
		return true;
	};
	let best = 0;
	for (let n = 1; n < N; n++) if (p[n] > p[best]) best = n;
	const out = [around(best, r)];
	const bx = best % gw, by = Math.floor(best / gw), minSep2 = (r + 1) ** 2;
	let next = -1;
	for (let n = 0; n < N; n++) {
		if ((n % gw - bx) ** 2 + (Math.floor(n / gw) - by) ** 2 < minSep2) continue;
		if ((next < 0 || p[n] > p[next]) && crest(n)) next = n;
	}
	if (next >= 0) {
		const q = around(next, r);
		if (q.mass >= second) out.push(q);
	}
	return out;
}

// The point's name on the body's other side: thigh_L and thigh_R, head.left
// and head.right, LeftArm and RightArm; a point on the middle is its own.
export function partner(name) {
	const swap = { L: 'R', R: 'L', l: 'r', r: 'l' };
	let n = name.replace(/\.(left|right)$/, (_, s) => (s === 'left' ? '.right' : '.left'));
	n = n.replace(/([_.])([LRlr])(?=$|\.)/, (_, sep, s) => sep + swap[s]);
	n = n.replace(/^(l_|r_|L_|R_)/, (p) => ({ l_: 'r_', r_: 'l_', L_: 'R_', R_: 'L_' })[p]);
	return n.replace(/Left|Right/, (s) => (s === 'Left' ? 'Right' : 'Left'));
}

// The landmarks a fit takes by default: all but a mirror pair on one joint (a
// head's two sides), whose pictures are each other's mirror image, so that a
// finder takes one for the other; a pair on two joints (the heels) is told
// apart by the legs it hangs from.
export function fittedLandmarks(landmarks) {
	return landmarks.filter((m) => {
		const p = partner(m.name);
		return p === m.name || !landmarks.some((o) => o.name === p && o.joint === m.joint);
	});
}

// A square box of side `side` about (cx, cy).
const square = (cx, cy, side) => [cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2];

// Values over frames, missing ones (null) filled from their neighbours and the
// rest averaged over a window of `half` frames either side.
function smoothed(values, half) {
	const n = values.length, known = values.map((v, i) => [i, v]).filter(([, v]) => v !== null);
	if (!known.length) return values.map(() => null);
	const filled = values.map((v, i) => {
		if (v !== null) return v;
		let a = null, b = null;
		for (const k of known) { if (k[0] < i) a = k; else { b = k; break; } }
		if (!a) return b[1];
		if (!b) return a[1];
		return a[1] + ((b[1] - a[1]) * (i - a[0])) / (b[0] - a[0]);
	});
	return filled.map((_, i) => {
		let s = 0, c = 0;
		for (let k = Math.max(0, i - half); k <= Math.min(n - 1, i + half); k++) { s += filled[k]; c++; }
		return s / c;
	});
}

export class Finder {
	constructor(head, meta) {
		this.head = head;
		this.meta = meta;
		this.joints = meta.joints;
		this.size = meta.size;
		this.fill = meta.fill ?? [0.45, 0.75];
		this.landmarks = meta.landmarks ?? [];
		// Each point's partner on the other side, for looking mirrored.
		this.mirror = this.joints.map((n) => { const k = this.joints.indexOf(partner(n)); return k < 0 ? this.joints.indexOf(n) : k; });
		// The points it gives: the joints, then the parts' the first look lacks.
		this.points = this.joints.slice();
		for (const { kind } of PART_KINDS) for (const h of meta[kind]?.[kind] ?? []) for (const n of h.points) if (!this.points.includes(n)) this.points.push(n);
		this.parts = {};
	}

	static load(path) {
		if (!llm.exists(path)) throw bad(`finder: ${path} does not exist (train one with POST /train)`);
		const m = llm.open(path);
		try {
			const text = m.meta('finder', null);
			if (!text) throw bad(`finder: ${path} is not a joint finder (no "finder" in its metadata)`);
			const meta = JSON.parse(text);
			if (meta.version !== FINDER_VERSION) throw bad(`finder: ${path} is version ${meta.version}; this plugin reads ${FINDER_VERSION}`);
			const w = {};
			for (const name of NAMES) w[name] = m.floats(name);
			const head = new Head(w, { dim: meta.dim, rank: meta.rank, hidden: meta.hidden, joints: meta.joints.length });
			const finder = new Finder(head, meta);
			for (const { kind, prefix } of PART_KINDS) {
				const h = meta[kind];
				if (!h) continue;
				const hw = {};
				for (const name of NAMES) hw[name] = m.floats(`${prefix}_${name}`);
				finder.parts[kind] = new Head(hw, { dim: meta.dim, rank: h.rank, hidden: h.hidden, joints: h.points.length });
			}
			finder.path = path;
			return finder;
		} finally {
			m.close();
		}
	}

	dispose() {
		this.head?.dispose();
		for (const h of Object.values(this.parts ?? {})) h.dispose();
		this.head = null;
		this.parts = {};
	}

	// One look through `head` at the S x S crop `affine` makes of `image`.
	async look(encoder, image, img, affine, S, head, mirror) {
		const layers = this.meta.layers ?? [];
		const input = warpCropGpu(image, img, affine, { width: S, height: S, mirror });
		const tokens = await encoder.encode(input, S, S, { tokens: true, quiet: true, layers });
		input.dispose();
		try {
			return head.scores(tokens, (S / PATCH) ** 2);
		} finally {
			tokens.dispose();
		}
	}

	// A part's points (`kind`: hands, feet) in `box` (frame pixels, square) of
	// `img`, as findIn's; `mirror` for a left one, which the head knows as a right.
	async findPart(encoder, img, box, mirror, kind) {
		const H = this.meta[kind], S = H.size, G = S / PATCH, P = H.points.length;
		const affine = boxAffine(box, S, S), [a, , tx, , d, ty] = affine;
		const image = uploadImage(img);
		let scores;
		try {
			scores = await this.look(encoder, image, img, mirror ? [a, 0, S - 1 - tx - a * (img.width - 1), 0, d, ty] : affine, S, this.parts[kind], mirror);
		} finally {
			image.dispose();
		}
		// A mirrored crop's column gx is the crop's G - 1 - gx.
		const toFrame = ([gx, gy]) => [((mirror ? G - 1 - gx : gx) * PATCH + (PATCH - 1) / 2 - tx) / a, (gy * PATCH + (PATCH - 1) / 2 - ty) / d];
		return Array.from({ length: P }, (_, j) => peaks(scores, j, P, G, G).map((q) => ({ at: toFrame(q.at), score: q.mass })));
	}

	// Every joint in `box` (frame pixels, square) of `img`: per joint its peaks
	// in frame pixels, [{ at: [x, y], score }]. `flip`: looked at mirrored too.
	async findIn(encoder, img, box, { flip = false } = {}) {
		const S = this.size, G = S / PATCH, J = this.joints.length;
		const layers = this.meta.layers ?? [];
		if (encoder.dim * (layers.length + 1) !== this.meta.dim) throw bad(`finder: trained on ${this.meta.dim}-wide features, the loaded backbone gives ${encoder.dim * (layers.length + 1)}`);
		const affine = boxAffine(box, S, S);
		const image = uploadImage(img);
		const look = (m, mirror) => this.look(encoder, image, img, m, S, this.head, mirror);
		let scores;
		try {
			scores = await look(affine, false);
			if (flip) {
				// The mirrored image through the crop that puts column i where the
				// crop's column S - 1 - i was: patch column gx is the crop's G - 1 - gx.
				const [a, , tx, , d, ty] = affine;
				const mirrored = await look([a, 0, S - 1 - tx - a * (img.width - 1), 0, d, ty], true);
				for (let gy = 0; gy < G; gy++) {
					for (let gx = 0; gx < G; gx++) {
						const n = gy * G + gx, m = gy * G + (G - 1 - gx);
						for (let j = 0; j < J; j++) scores[n * J + j] = (scores[n * J + j] + mirrored[m * J + this.mirror[j]]) / 2;
					}
				}
			}
		} finally {
			image.dispose();
		}
		const [a, , tx, , d, ty] = affine;
		const toFrame = ([gx, gy]) => [(gx * PATCH + (PATCH - 1) / 2 - tx) / a, (gy * PATCH + (PATCH - 1) / 2 - ty) / d];
		const out = [];
		for (let j = 0; j < J; j++) out.push(peaks(scores, j, J, G, G).map((q) => ({ at: toFrame(q.at), score: q.mass })));
		return out;
	}

	// The joints the first peaks of `found` put with score `least` or more:
	// their box's centre and longer side, or null.
	static boxOf(found, least = 0.3) {
		const pts = found.map((q) => q[0]).filter((q) => q.score >= least).map((q) => q.at);
		if (pts.length < 3) return null;
		const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
		const x1 = Math.min(...xs), x2 = Math.max(...xs), y1 = Math.min(...ys), y2 = Math.max(...ys);
		return { cx: (x1 + x2) / 2, cy: (y1 + y2) / 2, side: Math.max(x2 - x1, y2 - y1) };
	}

	/**
	 * Every frame's joints, as track.js's tracks. `frames` { count, image(k) };
	 * `region` [x1, y1, x2, y2] where the figure is (the whole frame when null);
	 * a keyframe every `keyEvery` frames (the fit starts from those). `every`:
	 * the first, whole-frame look on every so many frames only.
	 */
	async detect(encoder, frames, { region = null, keyEvery = 6, every = 3, flip = false, onFrame = null } = {}) {
		const count = frames.count, t0 = llm.now();
		const first = frames.image(0);
		const whole = region ?? [0, 0, first.width, first.height];
		const wide = square((whole[0] + whole[2]) / 2, (whole[1] + whole[3]) / 2, Math.max(whole[2] - whole[0], whole[3] - whole[1]));
		const parts = PART_KINDS.filter(({ kind }) => this.parts[kind]).flatMap(({ kind }) => this.meta[kind][kind].map((h) => ({ ...h, kind })));
		const looks = Math.ceil(count / every) + count * ((flip ? 2 : 1) + parts.length);
		let done = 0;

		// The figure, frame by frame: where its joints are when the frame is
		// looked at whole.
		const cx = new Array(count).fill(null), cy = new Array(count).fill(null), side = new Array(count).fill(null);
		for (let k = 0; k < count; k += every) {
			const box = Finder.boxOf(await this.findIn(encoder, frames.image(k), wide));
			if (box) { cx[k] = box.cx; cy[k] = box.cy; side[k] = box.side; }
			onFrame?.(++done, looks);
			if (breathing()) await breathe();
		}
		if (!side.some((v) => v !== null)) throw bad('finder: found no figure in the frames (is it the rig the finder was trained on? give region)');
		const fillMid = (this.fill[0] + this.fill[1]) / 2;
		// Smoothed long: the box follows the toes up and down every step, and a crop
		// that does slides the patches against the head and the hips.
		const scx = smoothed(cx, 6), scy = smoothed(cy, 6), sside = smoothed(side, 12);

		// Then each frame cropped round it.
		const J = this.points.length, found = [], boxes = [];
		for (let k = 0; k < count; k++) {
			const img = frames.image(k);
			const box = square(scx[k], scy[k], Math.max(32, sside[k] / fillMid));
			boxes.push(box.map((v) => Math.round(v * 10) / 10));
			const f = await this.findIn(encoder, img, box, { flip });
			done += flip ? 2 : 1;
			// Each part looked at again, round where the joints by it were found.
			for (const h of parts) {
				const at = h.anchors.map((n) => f[this.joints.indexOf(n)][0].at);
				const cx = at.reduce((s, p) => s + p[0], 0) / at.length, cy = at.reduce((s, p) => s + p[1], 0) / at.length;
				const got = await this.findPart(encoder, img, square(cx, cy, Math.max(16, this.meta[h.kind].scale * sside[k])), h.mirror, h.kind);
				h.points.forEach((n, p) => { f[this.points.indexOf(n)] = got[p]; });
				done++;
			}
			found.push(f);
			onFrame?.(done, looks);
			if (breathing()) await breathe();
		}

		// As the tracker's hypotheses: one per stretch from a keyframe, the
		// first peaks; and one over every frame with the second peaks.
		const round = (p) => [Math.round(p[0] * 100) / 100, Math.round(p[1] * 100) / 100];
		const score = (s) => Math.round(s * 1000) / 1000;
		const hypotheses = [];
		for (let from = 0; from < count; from += keyEvery) {
			const to = Math.min(count, from + keyEvery), ks = [];
			for (let k = from; k < to; k++) ks.push(k);
			hypotheses.push({
				from, direction: 1, frames: ks,
				tracks: ks.map((k) => found[k].map((q) => round(q[0].at))),
				scores: ks.map((k) => found[k].map((q) => score(q[0].score))),
			});
		}
		const all = Array.from({ length: count }, (_, k) => k);
		if (found.some((f) => f.some((q) => q.length > 1))) {
			hypotheses.push({
				from: 0, direction: 1, frames: all,
				tracks: all.map((k) => found[k].map((q) => (q[1] ? round(q[1].at) : null))),
				scores: all.map((k) => found[k].map((q) => (q[1] ? score(q[1].score) : null))),
			});
		}
		const seconds = (llm.now() - t0) / 1000;
		const sure = found.flat().map((q) => q[0].score).sort((a, b) => a - b);
		llm.print(`  found ${J} joints in ${count} frames in ${seconds.toFixed(1)}s (${looks} looks), median score ${sure[sure.length >> 1].toFixed(2)}`);
		return {
			points: this.points.slice(), frames: count, size: [first.width, first.height], region: whole, width: this.size,
			boxes, hypotheses, seconds: Math.round(seconds * 10) / 10,
		};
	}
}
