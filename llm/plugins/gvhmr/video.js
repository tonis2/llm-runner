// Unified frame source for GVHMR: accepts either an .mp4/.mov video file
// (decoded via llm.video) or a directory of sorted PNG/JPEG frames.

import { llm } from '/core/llm.js';

const IMAGE = /\.(png|jpe?g)$/i;

function isDirectory(path) {
	try {
		return globalThis.__llm.listDir(path).length > 0;
	} catch {
		return false;
	}
}

export function openFrameSource(source, { first = 0, count = 0, stride = 1, fps = null } = {}) {
	if (!source) throw new Error('video/frames path is required');
	const step = Math.max(1, Math.trunc(Number(stride) || 1));
	const start = Math.max(0, Math.trunc(Number(first) || 0));
	const limit = Math.max(0, Math.trunc(Number(count) || 0));
	if (isDirectory(source)) {
		const all = llm.listDir(source)
			.filter((e) => !e.dir && IMAGE.test(e.name))
			.map((e) => `${source.replace(/\/+$/, '')}/${e.name}`);
		if (all.length === 0) throw new Error(`${source} holds no .png or .jpg frames`);
		let paths = all.slice(start).filter((_, i) => i % step === 0);
		if (limit > 0) paths = paths.slice(0, limit);
		if (paths.length === 0) throw new Error(`${source}: no frames left after first=${start} stride=${step} count=${limit}`);
		const img0 = llm.image.load(paths[0]);
		const outFps = fps && fps > 0 ? Number(fps) : 30 / step;
		return {
			kind: 'dir',
			path: source,
			width: img0.width,
			height: img0.height,
			count: paths.length,
			fps: outFps,
			name: source.replace(/\/+$/, '').split('/').pop() || 'capture',
			framePath: (i) => paths[i],
			read: (i) => (i === 0 ? img0 : llm.image.load(paths[i])),
		};
	}
	if (!llm.exists(source)) throw new Error(`${source} does not exist`);
	const info = llm.video.info(source);
	const indices = [];
	for (let k = start; k < info.frames; k += step) {
		indices.push(k);
		if (limit > 0 && indices.length >= limit) break;
	}
	if (indices.length === 0) throw new Error(`${source}: no frames left after first=${start} stride=${step} count=${limit} (video has ${info.frames})`);
	const outFps = fps && fps > 0 ? Number(fps) : info.fps / step;
	return {
		kind: 'video',
		path: source,
		width: info.width,
		height: info.height,
		count: indices.length,
		fps: outFps,
		rawFps: info.fps,
		name: source.replace(/\/+$/, '').split('/').pop().replace(/\.[^.]+$/, '') || 'capture',
		framePath: (i) => `${source}#${indices[i]}`,
		read: (i) => llm.video.frame(source, indices[i]),
	};
}
