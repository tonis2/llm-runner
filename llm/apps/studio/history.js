// Session output gallery: keeps generated images (with prompt, seed, timing,
// and graph snapshot) in memory for the History drawer, Lightbox A/B compare,
// workflow restore, and 1-click "Use as input" iterative editing.

import { llm, image } from '/core/llm.js';
import { numberedPath } from '/core/graph/output.js';
import { app, setImage } from './app.js';
import { defOf } from './doc.js';
import { nodeWidthOf } from './theme.js';

const MAX_HISTORY = 48;
const THUMB_MAX = 128;
let nextHistoryId = 1;

function extractMeta(docSnap) {
	const nodes = docSnap?.nodes ?? [];
	let prompt = '';
	let seed = null;
	for (const n of nodes) {
		if (!prompt && typeof n.params?.prompt === 'string' && n.params.prompt.trim()) {
			prompt = n.params.prompt.trim();
		}
		if (seed === null && typeof n.params?.seed === 'number') {
			seed = n.params.seed;
		}
	}
	return { prompt, seed };
}

function makeThumbTex(img) {
	const s = THUMB_MAX / Math.max(img.width, img.height, 1);
	const w = Math.max(1, Math.round(img.width * s));
	const h = Math.max(1, Math.round(img.height * s));
	const small = image.resize(img, w, h);
	return { tex: three.ui.texture(small), width: w, height: h };
}

function freeEntry(entry) {
	if (!entry) return;
	if (entry.tex) three.ui.freeTexture(entry.tex);
	if (entry.thumbTex) three.ui.freeTexture(entry.thumbTex);
	entry.tex = 0;
	entry.thumbTex = 0;
}

export function recordOutput({ nodeId, nodeTitle, img, localPath = null, remotePath = null, elapsedMs = null, docSnapshot = null }) {
	if (!img || !img.pixels) return null;
	const tex = three.ui.texture(img);
	const thumb = makeThumbTex(img);
	const meta = extractMeta(docSnapshot);
	const entry = {
		id: nextHistoryId++,
		nodeId,
		nodeTitle: nodeTitle || nodeId,
		width: img.width,
		height: img.height,
		tex,
		thumbTex: thumb.tex,
		thumbW: thumb.width,
		thumbH: thumb.height,
		img,
		localPath,
		remotePath,
		elapsedMs,
		prompt: meta.prompt,
		seed: meta.seed,
		graphSnapshot: docSnapshot ? JSON.parse(JSON.stringify(docSnapshot)) : null,
		createdAt: Date.now(),
	};
	app.history.unshift(entry);
	while (app.history.length > MAX_HISTORY) {
		freeEntry(app.history.pop());
	}
	app.widgets.history?.update();
	app.widgets.chrome?.update();
	return entry;
}

export function clearHistory() {
	for (const entry of app.history) freeEntry(entry);
	app.history = [];
	if (app.lightbox?.entryId) {
		app.lightbox.entryId = null;
		app.lightbox.compareId = null;
		app.lightbox.open = false;
	}
	app.widgets.history?.update();
	app.widgets.lightbox?.update();
	app.widgets.chrome?.update();
}

export function historyById(id) {
	return app.history.find((e) => e.id === id) ?? null;
}

// Send a history entry (or { img, localPath, remotePath, nodeTitle }) to a
// `core.load_image` node in the current graph — creating one if needed.
export async function sendOutputToInput(entry) {
	if (!entry || !entry.img) {
		app.say('no image pixels available for that output', true);
		return null;
	}
	const doc = app.doc;
	doc.checkpoint('Use output as input');

	let target = app.selected ? doc.node(app.selected) : null;
	if (!target || target.type !== 'core.load_image') {
		target = doc.nodes.find((n) => n.type === 'core.load_image') ?? null;
	}
	if (!target) {
		let minX = 80, topY = 80;
		if (doc.nodes.length > 0) {
			minX = Math.min(...doc.nodes.map((n) => n.pos[0]));
			topY = Math.min(...doc.nodes.map((n) => n.pos[1]));
		}
		const w = nodeWidthOf(defOf('core.load_image'));
		target = doc.add('core.load_image', [Math.round(minX - w - 60), Math.round(topY)]);
	}

	let path = null;
	if (app.backend?.isRemote) {
		if (entry.remotePath) {
			path = entry.remotePath;
		} else {
			let localFile = entry.localPath;
			if (!localFile || !llm.exists(localFile)) {
				localFile = numberedPath('output/studio-input-#.png');
				const slash = localFile.lastIndexOf('/');
				if (slash > 0) globalThis.__llm.makeDir(localFile.slice(0, slash));
				image.savePng(localFile, entry.img);
			}
			app.say(`uploading ${localFile}…`);
			const up = await app.backend.uploadFile(localFile);
			path = up.path;
		}
	} else {
		if (entry.localPath && llm.exists(entry.localPath)) {
			path = entry.localPath;
		} else {
			path = numberedPath('output/studio-input-#.png');
			const slash = path.lastIndexOf('/');
			if (slash > 0) globalThis.__llm.makeDir(path.slice(0, slash));
			image.savePng(path, entry.img);
		}
	}

	doc.setParam(target.id, 'path', path);
	setImage(target.id, entry.img);
	app.select(target.id);
	if (app.lightbox?.open) {
		app.lightbox.open = false;
		app.widgets.lightbox?.update();
	}
	app.say(`sent output to ${target.id} (${path})`);
	app.changed();
	return target;
}
