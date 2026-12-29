// The MHR motion skeleton and clip writers against MHR's own forward
// kinematics, with no network: only the rig file.
//
//   llm-runner tests/sam3dbody_motion.js mhr=build/sam-3d-body-dinov3/assets/mhr_model.pt
//
// 1. The rest skeleton (identity turns) stands where MHR's zero pose does.
// 2. A frame's parent-local turns, run down the skeleton, put every joint where
//    MHR's own FK puts it, for random poses and proportions.
// 3. BVH's Z-X-Y Euler angles turn back into the same rotations.
// 4. A clip of a standing pose stands on y = 0 with both feet down.
// 5. A camera tilted down sees a person walking up to it sink: the floor is
//    levelled, and the feet are on it at both ends.
// 6. Hands the hand decoder's answer was not used for keep the last accepted
//    frame's finger angles, the frames before the first the first's; with a
//    hand stride, gaps it could have made are blended.
import { llm } from '/core/llm.js';
import { forward, mul, axisAngle } from '/core/motion/rotation.js';
import { MHR, JOINTS, MODEL_PARAMS } from '/plugins/sam3dbody/mhr.js';
import { MotionSkeleton, PROPORTIONS } from '/plugins/sam3dbody/skeleton.js';
import { assembleMotion } from '/plugins/sam3dbody/motion.js';
import { holdHands, detectSubjectBox } from '/plugins/sam3dbody/frames.js';
import { cleanUpMotion } from '/core/motion/cleanup.js';
import { motionBvh } from '/core/motion/bvh.js';

const config = globalThis.__llm_config;
const mhr = new MHR(config.mhr ?? 'build/sam-3d-body-dinov3/assets/mhr_model.pt');
let failures = 0;
const check = (ok, msg) => { llm.print(`${ok ? 'ok  ' : 'FAIL'} ${msg}`); if (!ok) failures++; };

let seed = 7;
const random = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648 - 0.5; };

// MHR's own joint positions (metres, its frame), joint 0 left out.
function mhrJoints(params) {
	const world = mhr.skeleton(mhr.jointParameters(params));
	return world.slice(1).map((g) => g.t.map((v) => v / 100));
}

function worst(a, b) {
	let w = 0;
	for (let j = 0; j < a.length; j++) for (let d = 0; d < 3; d++) w = Math.max(w, Math.abs(a[j][d] - b[j][d]));
	return w;
}

// 1. Rest.
{
	const skeleton = new MotionSkeleton(mhr);
	check(skeleton.names[0] === 'root' && skeleton.jointCount === JOINTS - 1, `126 joints from '${skeleton.names[0]}'`);
	const rest = forward(skeleton, () => [0, 0, 0, 1], skeleton.restRoot).positions;
	const e = worst(rest, mhrJoints(new Float64Array(MODEL_PARAMS)));
	check(e < 1e-9, `rest pose matches MHR's zero pose (worst ${e.toExponential(2)} m)`);
	check(skeleton.aboveGround > 0 && skeleton.aboveGround < 0.05, `lowest rest joint ${skeleton.aboveGround.toFixed(4)} m over the soles`);
}

// 2. Posed frames.
{
	let e = 0;
	for (let trial = 0; trial < 5; trial++) {
		const params = new Float64Array(MODEL_PARAMS);
		for (let i = 3; i < PROPORTIONS; i++) params[i] = random() * 1.2;
		const proportions = new Float64Array(MODEL_PARAMS - PROPORTIONS);
		for (let i = 0; i < proportions.length; i++) proportions[i] = random() * 0.6;
		const skeleton = new MotionSkeleton(mhr, proportions);
		const { local, root } = skeleton.frame(params);
		const got = forward(skeleton, (j) => Array.from(local.subarray(j * 4, j * 4 + 4)), root).positions;
		e = Math.max(e, worst(got, mhrJoints(skeleton.params(params))));
	}
	check(e < 1e-9, `posed joints match MHR's FK (worst ${e.toExponential(2)} m)`);
}

// 3. BVH angles back to rotations.
{
	const skeleton = { names: ['a', 'b'], parents: [-1, 0], offsets: [[0, 0, 0], [0, 1, 0]] };
	const turns = [];
	for (let i = 0; i < 8; i++) {
		const axis = [random(), random(), random()];
		const n = Math.hypot(...axis);
		turns.push(axisAngle(axis.map((v) => v / n), random() * 5));
	}
	const rotations = Float32Array.from(turns.flat());
	const text = motionBvh({ skeleton, fps: 30, frames: 4, rotations, root: new Float32Array(12) });
	const rowsOut = text.trim().split('\n').slice(-4).map((l) => l.split(' ').map(Number));
	const R = (axis, deg) => axisAngle(axis, (deg * Math.PI) / 180);
	let e = 0;
	rowsOut.forEach((row, f) => {
		for (let j = 0; j < 2; j++) {
			const [z, x, y] = row.slice(3 + j * 3, 6 + j * 3);
			const q = mul(mul(R([0, 0, 1], z), R([1, 0, 0], x)), R([0, 1, 0], y));
			const want = turns[f * 2 + j];
			const dot = Math.abs(q[0] * want[0] + q[1] * want[1] + q[2] * want[2] + q[3] * want[3]);
			e = Math.max(e, 1 - dot);
		}
	});
	check(e < 1e-9, `BVH Z-X-Y angles give the rotations back (worst 1 - |dot| ${e.toExponential(2)})`);
	check(text.includes('ROOT a') && text.includes('JOINT b') && text.includes('End Site'), 'BVH hierarchy');
}

// 4. A standing clip, the camera 3 m away; Kimodo's clean-up plants its feet
//    where they stand.
{
	// MHR's zero pose, which SAM 3D Body's camera frame (y and z flipped) sees
	// upright and facing it.
	const params = new Float64Array(MODEL_PARAMS);
	const frames = Array.from({ length: 12 }, () => ({ params, cam_t: [0.1, 0.2, 3] }));
	const clip = assembleMotion(mhr, frames, { fps: 24, smooth: 5 });
	const J = clip.skeleton.jointCount;
	const posAt = (f) => forward(clip.skeleton, (j) => Array.from(clip.rotations.subarray((f * J + j) * 4, (f * J + j + 1) * 4)), clip.root.subarray(f * 3, f * 3 + 3)).positions;
	const p = posAt(5);
	const low = Math.min(...p.map((v) => v[1]));
	check(Math.abs(low - clip.skeleton.aboveGround) < 1e-6, `stands on y = 0 (lowest joint ${low.toFixed(4)} m)`);
	const head = p[clip.skeleton.index('c_head')];
	check(head[1] > 1.4, `head up (${head[1].toFixed(3)} m)`);
	check(Math.abs(clip.root[0]) < 1e-9 && Math.abs(clip.root[2]) < 1e-9, 'pelvis starts over the origin');
	check(Math.abs(clip.camera[2] - 3) < 0.05, `camera ~3 m in front (${clip.camera.map((v) => v.toFixed(3)).join(' ')})`);
	check(Array.from(clip.contacts).every((c) => c === 1), 'both feet down every frame');
	const before = posAt(5);
	const done = cleanUpMotion({ skeleton: clip.skeleton, key: 'mhr', frames: clip.frames, rotations: clip.rotations, root: clip.root, contacts: clip.contacts });
	let moved = 0;
	posAt(5).forEach((v, j) => { for (let d = 0; d < 3; d++) moved = Math.max(moved, Math.abs(v[d] - before[j][d])); });
	check(done.plantedFrames > 0 && moved < 0.01, `clean-up planted ${done.plantedFrames} foot frames, moved joints at most ${(moved * 1000).toFixed(2)} mm`);
}

// 5. Tilted camera.
{
	const tilt = (6 * Math.PI) / 180;
	const params = new Float64Array(MODEL_PARAMS);
	params[3] = tilt;
	// Walking 2 m towards a camera pitched down by `tilt`: in its frame (y
	// down, z forward) the body leans by the tilt, and its path is the level one
	// turned by it, coming nearer and lower.
	const frames = Array.from({ length: 48 }, (_, f) => {
		const d = 5 - (2 * f) / 47;
		return { params, cam_t: [0, 1.2 * Math.cos(tilt) - d * Math.sin(tilt), d * Math.cos(tilt) + 1.2 * Math.sin(tilt)] };
	});
	const clip = assembleMotion(mhr, frames, { fps: 24, smooth: 5 });
	const J = clip.skeleton.jointCount;
	const posAt = (f) => forward(clip.skeleton, (j) => Array.from(clip.rotations.subarray((f * J + j) * 4, (f * J + j + 1) * 4)), clip.root.subarray(f * 3, f * 3 + 3)).positions;
	const angle = (2 * Math.acos(Math.min(1, clip.cameraRotation[3])) * 180) / Math.PI;
	check(Math.abs(angle - 6) < 0.2, `camera found ${angle.toFixed(2)} degrees off level`);
	const lows = [0, 47].map((f) => Math.min(...posAt(f).map((v) => v[1])));
	check(lows.every((v) => Math.abs(v - clip.skeleton.aboveGround) < 0.005), `on the floor at both ends (lowest joints ${lows.map((v) => v.toFixed(4)).join(', ')} m)`);
	const head = posAt(47)[clip.skeleton.index('c_head')];
	const head0 = posAt(0)[clip.skeleton.index('c_head')];
	check(Math.abs(head[1] - head0[1]) < 0.005, `head height steady (${head0[1].toFixed(3)} to ${head[1].toFixed(3)} m)`);
}

// 6. Held hands.
{
	const used = [[false, true], [true, true], [false, true], [false, false], [true, false]];
	const posed = used.map((hands, f) => ({ hands, params: Float64Array.from({ length: 6 }, (_, i) => f * 10 + i) }));
	const held = holdHands(posed, [[0, 1], [2, 3]]);
	const got = posed.map((r) => Array.from(r.params.slice(0, 4)));
	const want = [[10, 11, 2, 3], [10, 11, 12, 13], [10, 11, 22, 23], [10, 11, 22, 23], [40, 41, 22, 23]];
	check(JSON.stringify(got) === JSON.stringify(want) && held[0].held === 3 && held[1].held === 2, `hands held from the last accepted frame (${held.map((h) => h.held).join(', ')} held)`);
	check(posed.every((r, f) => r.params[4] === f * 10 + 4), 'other parameters untouched');
	// Stride 2: one frame between accepted ones is blended, two are held.
	const used2 = [true, false, true, false, false, true];
	const posed2 = used2.map((u, f) => ({ hands: [u, false], params: Float64Array.from({ length: 2 }, (_, i) => (u ? f * 10 + i : 999)) }));
	const c = holdHands(posed2, [[0, 1], []], { stride: 2 });
	const got2 = posed2.map((r) => Array.from(r.params));
	const want2 = [[0, 1], [10, 11], [20, 21], [20, 21], [20, 21], [50, 51]];
	check(JSON.stringify(got2) === JSON.stringify(want2) && c[0].blended === 1 && c[0].held === 2, `hand stride 2: a one-frame gap blended, a two-frame gap held (${c[0].blended} blended, ${c[0].held} held)`);
}

// 7. Subject auto-bbox detection (temporal median diff, uniform backdrop, cluttered reject).
{
	const W = 160, H = 90;
	const fillRect = (buf, x0, y0, x1, y1, rgb) => {
		for (let y = Math.max(0, y0); y < Math.min(H, y1); y++) {
			for (let x = Math.max(0, x0); x < Math.min(W, x1); x++) {
				const o = (y * W + x) * 3;
				buf[o] = rgb[0]; buf[o + 1] = rgb[1]; buf[o + 2] = rgb[2];
			}
		}
	};
	// Off-center moving figure on a horizontal gradient backdrop (Path A).
	const moving = Array.from({ length: 6 }, (_, f) => {
		const buf = new Uint8Array(W * H * 3);
		for (let y = 0; y < H; y++) {
			for (let x = 0; x < W; x++) {
				const o = (y * W + x) * 3;
				const v = 180 + Math.round((x / W) * 60);
				buf[o] = v; buf[o + 1] = v; buf[o + 2] = v;
			}
		}
		const cx = 24 + f * 20;
		fillRect(buf, cx, 20, cx + 18, 70, [30, 40, 60]);
		return buf;
	});
	const bMove = detectSubjectBox(moving, W, H);
	check(!!bMove && bMove[0] < 24 && bMove[2] > 42 && bMove[2] < 60 && bMove[1] < 20 && bMove[3] > 70,
		`auto-bbox tracks off-center moving figure (${bMove ? bMove.map((v) => Math.round(v)).join(',') : 'null'})`);

	// Stationary figure on a uniform studio backdrop (Path B).
	const staticStudio = Array.from({ length: 4 }, () => {
		const buf = new Uint8Array(W * H * 3);
		buf.fill(225);
		fillRect(buf, 70, 18, 90, 72, [40, 50, 90]);
		return buf;
	});
	const bStatic = detectSubjectBox(staticStudio, W, H);
	check(!!bStatic && bStatic[0] < 70 && bStatic[2] > 90 && bStatic[1] < 18 && bStatic[3] > 72,
		`auto-bbox finds stationary figure on uniform backdrop (${bStatic ? bStatic.map((v) => Math.round(v)).join(',') : 'null'})`);

	// Cluttered stationary noise -> inconclusive (null).
	const clutter = new Uint8Array(W * H * 3);
	for (let i = 0; i < clutter.length; i++) clutter[i] = Math.floor((random() + 0.5) * 255);
	const bClutter = detectSubjectBox([clutter, clutter, clutter, clutter], W, H);
	check(bClutter === null, `auto-bbox returns null on cluttered stationary noise (${bClutter})`);
}

mhr.close();
llm.print(failures ? `${failures} FAILED` : 'all passed');
