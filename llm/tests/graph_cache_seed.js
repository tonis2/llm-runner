// Checks for file-stamp cache invalidation, seed = -1 auto-randomization, and
// Qwen-Image reference-latent seed mixing (no models required).
//   llm-runner tests/graph_cache_seed.js

import { llm, image } from '/core/llm.js';
import { defineNodes } from '/core/graph/registry.js';
import { Executor } from '/core/graph/executor.js';
import '/core/nodes.js';
import { mixRefSeed } from '/plugins/qwenimage/nodes.js';

const fails = [];
const check = (ok, what) => {
	llm.print(`graph_cache_seed: ${ok ? 'ok  ' : 'FAIL'} ${what}`);
	if (!ok) fails.push(what);
};

const dir = 'build/test_cache_seed';
globalThis.__llm.makeDir(dir);

function makePng(path, value) {
	const pixels = new Uint8Array(4 * 4 * 3).fill(value);
	image.savePng(path, { width: 4, height: 4, channels: 3, pixels });
}

try {
	// 1. llm.fileStamp
	const missing = `${dir}/missing.png`;
	check(llm.fileStamp(missing) === '', 'missing file returns empty stamp');
	check(llm.fileStamp(dir) === '', 'directory returns empty stamp');
	check(llm.fileStamp('') === '', 'empty path returns empty stamp');

	const imgPath = `${dir}/input.png`;
	makePng(imgPath, 40);
	const stamp1 = llm.fileStamp(imgPath);
	check(stamp1.length > 0 && stamp1.includes(':'), `regular file has non-empty stamp (${stamp1})`);

	// Immediate overwrite with identical dimensions (and same uncompressed PNG length).
	makePng(imgPath, 200);
	const stamp2 = llm.fileStamp(imgPath);
	check(stamp2.length > 0 && stamp2 !== stamp1, `immediate overwrite changes stamp (${stamp1} -> ${stamp2})`);

	// 2. Executor cache invalidation on PATH overwrite
	let seenPixels = null;
	defineNodes('test_cache_seed', {
		'test.inspect': {
			title: 'inspect', category: 'test', output: true,
			inputs: { image: 'IMAGE' },
			outputs: {},
			run({ image: img }) { seenPixels = img.pixels[0]; return { pixel: img.pixels[0] }; },
		},
		'test.gen': {
			title: 'gen', category: 'test',
			inputs: { image: 'IMAGE', seed: 'INT=42' },
			outputs: { seed: 'INT' },
			run({ seed }) { return { seed }; },
		},
		'test.out': {
			title: 'out', category: 'test', output: true,
			inputs: { seed: 'INT' },
			outputs: {},
			run({ seed }) { return { seed }; },
		},
	});

	const ex = new Executor({ keep: true, log: () => {} });
	makePng(imgPath, 33);
	const r1 = await ex.run({
		nodes: [
			{ id: 'load', type: 'core.load_image', params: { path: imgPath } },
			{ id: 'sink', type: 'test.inspect', params: { image: { from: 'load.image' } } },
		],
	});
	check(r1.ran.includes('load') && seenPixels === 33, `first load ran and read 33 (got ${seenPixels})`);

	const r2 = await ex.run({
		nodes: [
			{ id: 'load', type: 'core.load_image', params: { path: imgPath } },
			{ id: 'sink', type: 'test.inspect', params: { image: { from: 'load.image' } } },
		],
	});
	check(r2.cached.includes('load') && seenPixels === 33, 'unchanged file hits cache');

	makePng(imgPath, 177);
	const r3 = await ex.run({
		nodes: [
			{ id: 'load', type: 'core.load_image', params: { path: imgPath } },
			{ id: 'sink', type: 'test.inspect', params: { image: { from: 'load.image' } } },
		],
	});
	check(r3.ran.includes('load') && seenPixels === 177, `overwritten file invalidated cache and read 177 (got ${seenPixels})`);

	// 3. seed = -1 auto-randomization vs fixed seed caching
	const fixedGraph = (seed) => ({
		nodes: [
			{ id: 'load', type: 'core.load_image', params: { path: imgPath } },
			{ id: 'gen', type: 'test.gen', params: { image: { from: 'load.image' }, seed } },
			{ id: 'out', type: 'test.out', params: { seed: { from: 'gen.seed' } } },
		],
	});
	const f1 = await ex.run(fixedGraph(42));
	const f2 = await ex.run(fixedGraph(42));
	check(f1.ran.includes('gen') && f2.cached.includes('gen') && f2.results.out.seed === 42, 'fixed seed 42 caches on second run');

	const autoSeeds = [];
	let allUpstreamCached = true;
	let allGenRan = true;
	for (let i = 0; i < 3; i++) {
		const res = await ex.run(fixedGraph(-1));
		if (!res.cached.includes('load')) allUpstreamCached = false;
		if (!res.ran.includes('gen')) allGenRan = false;
		autoSeeds.push(res.results.out.seed);
	}
	check(allUpstreamCached, 'auto seed keeps upstream load cached');
	check(allGenRan, 'auto seed re-runs generator every time');
	check(autoSeeds.every((s) => Number.isInteger(s) && s >= 0), `auto seeds are non-negative integers (${autoSeeds.join(', ')})`);
	check(new Set(autoSeeds).size === 3, `auto seeds are distinct (${autoSeeds.join(', ')})`);
	ex.clear();

	// 4. mixRefSeed determinism and separation
	const refA = [{ w: 4, h: 4, data: new Float32Array(64).fill(0.25) }];
	const refA2 = [{ w: 4, h: 4, data: new Float32Array(64).fill(0.25) }];
	const refB = [{ w: 4, h: 4, data: new Float32Array(64).fill(0.5) }];
	const m1 = mixRefSeed(42, refA);
	const m2 = mixRefSeed(42, refA2);
	const m3 = mixRefSeed(42, refB);
	check(m1 === m2, `mixRefSeed is deterministic (${m1} === ${m2})`);
	check(m1 !== 42, `mixRefSeed differs from base seed (${m1} !== 42)`);
	check(m1 !== m3, `mixRefSeed differs across reference latents (${m1} !== ${m3})`);
} finally {
	// Leave workspace clean after test runs.
}

if (fails.length) throw new Error(`${fails.length} failed: ${fails.join('; ')}`);
llm.print('graph_cache_seed: all ok');
