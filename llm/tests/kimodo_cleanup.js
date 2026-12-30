// The Kimodo plugin's host-side motion work, checked on synthetic motions of the
// SOMA skeleton: turns read off guide-pose positions (poses.js) and upstream's
// clean-up (cleanup.js) planting feet and meeting whole-body and hand keys.
// `llm-runner tests/kimodo_cleanup.js`.
import { llm } from '/core/llm.js';
import { SKELETONS } from '/plugins/kimodo/skeletons.js';
import { restPositions, placePoses, globalTurns, encodePoses } from '/plugins/kimodo/poses.js';
import { cleanUpMotion } from '/core/motion/cleanup.js';
import { forward, axisAngle, mul, conjugate, rotate, sub, length, IDENTITY } from '/core/motion/rotation.js';

const sk = SKELETONS.soma30;
const J = sk.parents.length;
const idx = new Map(sk.names.map((n, j) => [n, j]));
let failures = 0;
const check = (ok, msg) => { llm.print(`${ok ? 'ok  ' : 'FAIL'} ${msg}`); if (!ok) failures++; };
const qdist = (a, b) => 1 - Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]);

// 1. Turns of the rest pose are identity; of a turned rest pose, the turn.
{
	const rest = restPositions(sk);
	const turns = globalTurns(rest, sk);
	check(turns.every((q) => qdist(q, IDENTITY) < 1e-9), 'rest turns are identity');
	const R = axisAngle([0.3, 0.9, 0.1].map((v) => v / Math.hypot(0.3, 0.9, 0.1)), 0.8);
	const turned = rest.map((p) => rotate(R, p));
	const t2 = globalTurns(turned, sk);
	check(t2.every((q) => qdist(q, R) < 1e-9), 'a turned pose reads as that turn for every joint');
}

// A pose: rest with the right arm raised and the left knee bent, standing on the floor.
const raise = axisAngle([0, 0, 1], 1.2); // right arm up (about +Z, towards +Y for -X arm)
const bend = axisAngle([1, 0, 0], -0.9);
function localOf(j) {
	if (sk.names[j] === 'RightArm') return raise;
	if (sk.names[j] === 'RightForeArm') return axisAngle([0, 1, 0], 0.7);
	if (sk.names[j] === 'LeftShin') return axisAngle([1, 0, 0], 0.9);
	if (sk.names[j] === 'LeftLeg') return bend;
	return IDENTITY;
}
const floor = Math.min(...restPositions(sk).map((p) => p[1]));
const hipsAt = [0.1, -floor, 0.3];
const key = forward(sk, localOf, hipsAt);

// 2. Turns from positions reproduce the posed joints (FK from derived locals).
{
	const turns = globalTurns(key.positions, sk);
	const locals = turns.map((q, j) => (sk.parents[j] < 0 ? q : mul([-turns[sk.parents[j]][0], -turns[sk.parents[j]][1], -turns[sk.parents[j]][2], turns[sk.parents[j]][3]], q)));
	const again = forward(sk, (j) => locals[j], hipsAt);
	const err = Math.max(...again.positions.map((p, j) => length(sub(p, key.positions[j]))));
	check(err < 1e-6, `turns from positions rebuild the pose (max ${err.toExponential(2)} m)`);
}

// A drifting "generated" motion: rest pose, hips sliding along +Z at 1 m/s, feet flagged down.
const N = 150;
function generated() {
	const rotations = new Float32Array(N * J * 4);
	const root = new Float32Array(N * 3);
	const contacts = new Float32Array(N * 4);
	for (let f = 0; f < N; f++) {
		// Knees bent: thighs forward, shins back, hips lowered to keep the feet down.
		for (let j = 0; j < J; j++) {
			const n = sk.names[j];
			const q = n.endsWith('Leg') ? axisAngle([1, 0, 0], -0.4) : n.endsWith('Shin') ? axisAngle([1, 0, 0], 0.8) : n.endsWith('Foot') ? axisAngle([1, 0, 0], -0.4) : IDENTITY;
			rotations.set(q, (f * J + j) * 4);
		}
		root[f * 3] = 0;
		root[f * 3 + 1] = -floor - 0.07 + 0.01 * Math.sin(f / 7);
		root[f * 3 + 2] = f / 30 * 0.1;
		for (let k = 0; k < 4; k++) contacts[f * 4 + k] = f < 60 ? 1 : 0;
	}
	return { rotations, root, contacts };
}
const footAt = (m, f, name) => forward(sk, (j) => Array.from(m.rotations.subarray((f * J + j) * 4, (f * J + j) * 4 + 4)), Array.from(m.root.subarray(f * 3, f * 3 + 3))).positions[idx.get(name)];

// 3. Planted feet stop sliding.
{
	const m = generated();
	const before = length(sub(footAt(m, 50, 'LeftFoot'), footAt(m, 10, 'LeftFoot')));
	const t0 = llm.now();
	const r = cleanUpMotion({ skeleton: sk, key: 'soma30', frames: N, ...m, keys: [] });
	const after = length(sub(footAt(m, 50, 'LeftFoot'), footAt(m, 10, 'LeftFoot')));
	check(after < 0.01 && before > 0.1, `planted left foot slides ${before.toFixed(3)} m before, ${after.toFixed(4)} m after (${r.plantedFrames} frames, ${(llm.now() - t0).toFixed(0)} ms)`);
	const finite = m.rotations.every(Number.isFinite) && m.root.every(Number.isFinite);
	check(finite, 'all values finite');
}

// 4. A whole-body key is met exactly.
{
	const m = generated();
	const rig = { rest: {}, keys: [] };
	// Hand the key over the way crig does: named joint positions (here every joint, in metres).
	const rest = restPositions(sk);
	sk.names.forEach((n, j) => { rig.rest[n] = [rest[j][0], rest[j][1] - floor, rest[j][2]]; });
	const joints = {};
	sk.names.forEach((n, j) => { joints[n] = key.positions[j]; });
	rig.keys.push({ frame: 90, joints });
	const placed = placePoses(rig, sk, N);
	const errPlaced = Math.max(...placed[0].positions.map((p, j) => length(sub(p, key.positions[j]))));
	check(errPlaced < 1e-6, `placing a pose of the skeleton itself keeps it (max ${errPlaced.toExponential(2)} m)`);
	cleanUpMotion({ skeleton: sk, key: 'soma30', frames: N, ...m, keys: placed });
	const hit = Math.max(...sk.names.map((n, j) => length(sub(footAt(m, 90, n), key.positions[j]))));
	check(hit < 1e-3, `whole-body key met: max joint error ${hit.toExponential(2)} m`);
	const near = length(sub(footAt(m, 89, 'RightHand'), footAt(m, 90, 'RightHand')));
	check(near < 0.1, `frame before the key eases in (right hand moves ${near.toFixed(3)} m in one frame)`);
}

// 5. A right-hand-only key: the hand reaches it, the rest is the motion's.
{
	const m = generated();
	const rig = { rest: {}, keys: [] };
	const rest = restPositions(sk);
	sk.names.forEach((n, j) => { rig.rest[n] = [rest[j][0], rest[j][1] - floor, rest[j][2]]; });
	const joints = {};
	sk.names.forEach((n, j) => { joints[n] = key.positions[j]; });
	rig.keys.push({ frame: 100, joints, effectors: ['RightHand'] });
	const placed = placePoses(rig, sk, N);
	const enc = encodePoses(placed, sk, { globalMean: new Float32Array(5), globalStd: new Float32Array(5).fill(1), bodyMean: new Float32Array(9 + 12 * J - 5), bodyStd: new Float32Array(9 + 12 * J - 5).fill(1) }, N);
	const D = 9 + 12 * J;
	const masked = enc.mask.subarray(100 * D, 101 * D).reduce((a, b) => a + b, 0);
	check(masked === 5 + 2 * 3 + 6, `a hand key masks root 5 + 2 positions + one 6D turn (${masked})`);
	cleanUpMotion({ skeleton: sk, key: 'soma30', frames: N, ...m, keys: placed });
	const hand = length(sub(footAt(m, 100, 'RightHand'), key.positions[idx.get('RightHand')]));
	check(hand < 0.005, `right hand key met: ${hand.toExponential(2)} m`);
	const hips = footAt(m, 100, 'Hips');
	const off = Math.hypot(hips[0] - key.positions[0][0], hips[2] - key.positions[0][2]);
	check(off <= 0.0401, `hips kept within 4 cm of the key's over the floor (${off.toFixed(4)} m)`);
}

// 6. Multi-child turns are identity at rest and match R when turned across every skeleton.
{
	const R = axisAngle([0.3, 0.9, 0.1].map((v) => v / Math.hypot(0.3, 0.9, 0.1)), 0.8);
	for (const [name, s] of Object.entries(SKELETONS)) {
		const rest = restPositions(s);
		const turns = globalTurns(rest, s);
		check(turns.every((q) => qdist(q, IDENTITY) < 1e-9), `${name}: rest turns are identity`);
		const turned = rest.map((p) => rotate(R, p));
		const t2 = globalTurns(turned, s);
		check(t2.every((q) => qdist(q, R) < 1e-9), `${name}: turned pose reads as that turn for every joint`);
	}
}

// 7. A rig with different internal proportions (sideways clavicles, back-set hips,
//    omitted face/neck2) keeps clean turns, symmetric shoulders, FK-consistent
//    positions, and tracks yaw without counter-twisting the head.
{
	const qDeg = (q) => 2 * Math.acos(Math.min(1, Math.abs(q[3]))) * 180 / Math.PI;
	const localOf = (turns, j) => (sk.parents[j] < 0 ? turns[j] : mul(conjugate(turns[sk.parents[j]]), turns[j]));
	const turnY = (joints, angle) => {
		const r = axisAngle([0, 1, 0], angle);
		return Object.fromEntries(Object.entries(joints).map(([n, p]) => [n, rotate(r, p)]));
	};
	const rigRest = {
		Hips: [0, 0.95, 0],
		Spine1: [0, 1.05, 0],
		Spine2: [0, 1.20, 0],
		Chest: [0, 1.35, -0.02],
		Neck1: [0, 1.54, -0.02],
		Head: [0, 1.66, 0.02],
		LeftShoulder: [0.08, 1.49, -0.02],
		LeftArm: [0.21, 1.49, -0.02],
		LeftForeArm: [0.45, 1.49, -0.02],
		LeftHand: [0.70, 1.49, -0.02],
		LeftHandThumbEnd: [0.79, 1.45, 0.05],
		LeftHandMiddleEnd: [0.87, 1.48, -0.02],
		RightShoulder: [-0.08, 1.49, -0.02],
		RightArm: [-0.21, 1.49, -0.02],
		RightForeArm: [-0.45, 1.49, -0.02],
		RightHand: [-0.70, 1.49, -0.02],
		RightHandThumbEnd: [-0.79, 1.45, 0.05],
		RightHandMiddleEnd: [-0.87, 1.48, -0.02],
		LeftLeg: [0.11, 0.91, -0.02],
		LeftShin: [0.12, 0.49, 0.0],
		LeftFoot: [0.13, 0.05, -0.02],
		LeftToeBase: [0.13, 0.0, 0.10],
		RightLeg: [-0.11, 0.91, -0.02],
		RightShin: [-0.12, 0.49, 0.0],
		RightFoot: [-0.13, 0.05, -0.02],
		RightToeBase: [-0.13, 0.0, 0.10],
	};

	const checkFk = (p) => {
		const locals = p.turns.map((_, j) => localOf(p.turns, j));
		const fk = forward(sk, (j) => locals[j], p.positions[0]).positions;
		return Math.max(...p.positions.map((pos, j) => length(sub(pos, fk[j]))));
	};

	const full = placePoses({
		rest: rigRest,
		keys: [
			{ frame: 0, joints: rigRest },
			{ frame: 10, joints: turnY(rigRest, Math.PI / 2) },
			{ frame: 20, joints: turnY(rigRest, Math.PI) },
		],
	}, sk, 30);

	const chestJ = idx.get('Chest');
	const headJ = idx.get('Head');
	const lShJ = idx.get('LeftShoulder');
	const rShJ = idx.get('RightShoulder');
	const restChestG = qDeg(full[0].turns[chestJ]);
	const restChestL = qDeg(localOf(full[0].turns, chestJ));
	const restHeadL = qDeg(localOf(full[0].turns, headJ));
	const restLShL = qDeg(localOf(full[0].turns, lShJ));
	const restRShL = qDeg(localOf(full[0].turns, rShJ));
	const restFkErr = checkFk(full[0]);
	check(restChestG < 10 && restChestL < 10, `alt rig rest Chest global ${restChestG.toFixed(1)}°, local ${restChestL.toFixed(1)}° (< 10°)`);
	check(restHeadL < 5, `alt rig rest Head local ${restHeadL.toFixed(1)}° (< 5°)`);
	check(Math.abs(restLShL - restRShL) < 5, `alt rig rest shoulder locals symmetric (${restLShL.toFixed(1)}° vs ${restRShL.toFixed(1)}°)`);
	check(restFkErr < 1e-6, `alt rig rest positions match FK (max ${restFkErr.toExponential(2)} m)`);

	const baseLocals = full[0].turns.map((_, j) => qDeg(localOf(full[0].turns, j)));
	for (const [entry, label] of [[full[1], '+90°'], [full[2], '180°']]) {
		const headL = qDeg(localOf(entry.turns, headJ));
		const maxLocalDiff = Math.max(...entry.turns.slice(1).map((_, k) => Math.abs(qDeg(localOf(entry.turns, k + 1)) - baseLocals[k + 1])));
		const fkErr = checkFk(entry);
		check(headL < 5, `alt rig ${label} Head local ${headL.toFixed(1)}° (< 5°)`);
		check(maxLocalDiff < 1, `alt rig ${label} local turn angles match rest (max diff ${maxLocalDiff.toFixed(2)}°)`);
		check(fkErr < 1e-6, `alt rig ${label} positions match FK (max ${fkErr.toExponential(2)} m)`);
	}

	const minimalNames = [
		'Hips', 'Spine1', 'Chest', 'Neck1', 'Head',
		'LeftArm', 'LeftForeArm', 'LeftHand',
		'RightArm', 'RightForeArm', 'RightHand',
		'LeftLeg', 'LeftShin', 'LeftFoot',
		'RightLeg', 'RightShin', 'RightFoot',
	];
	const minRest = Object.fromEntries(minimalNames.map((n) => [n, rigRest[n]]));
	const minimal = placePoses({
		rest: minRest,
		keys: [
			{ frame: 0, joints: minRest },
			{ frame: 10, joints: turnY(minRest, Math.PI / 2) },
			{ frame: 20, joints: turnY(minRest, Math.PI) },
		],
	}, sk, 30);
	const yawOf = (q) => {
		const fwd = rotate(q, [0, 0, 1]);
		return Math.atan2(fwd[0], fwd[2]) * 180 / Math.PI;
	};
	const angleDiff = (a, b) => Math.abs((((a - b) + 540) % 360) - 180);
	for (const [entry, expectedYaw, label] of [[minimal[0], 0, 'rest'], [minimal[1], 90, '+90°'], [minimal[2], 180, '180°']]) {
		const chestYaw = yawOf(entry.turns[chestJ]);
		const yawErr = angleDiff(chestYaw, expectedYaw);
		const headL = qDeg(localOf(entry.turns, headJ));
		const fkErr = checkFk(entry);
		check(yawErr < 5, `minimal rig ${label} Chest yaw ${chestYaw.toFixed(1)}° vs ${expectedYaw}° (err ${yawErr.toFixed(1)}°)`);
		check(headL < 5, `minimal rig ${label} Head local ${headL.toFixed(1)}° (< 5°)`);
		check(fkErr < 1e-6, `minimal rig ${label} positions match FK (max ${fkErr.toExponential(2)} m)`);
	}
}

if (failures) throw new Error(`${failures} check(s) failed`);
