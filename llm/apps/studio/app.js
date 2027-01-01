// Studio v2 shared state, run/cancel helpers, and texture bookkeeping.

import { llm, image } from '/core/llm.js';
import { Cancelled } from '/core/graph/executor.js';
import { writeSettings } from '/core/graph/plugins.js';
import { Doc, defOf, isWired } from './doc.js';
import { LocalBackend } from './backend.js';
import { DEFAULT_DRAWER_W, DEFAULT_INSPECTOR_W } from './theme.js';

export const app = {
	doc: new Doc(),
	selected: null,
	selection: new Set(),
	selectedWire: null,
	selectedGroup: null,
	// Per node: 'running', 'done', 'cached' or 'error', for the last run.
	nodeState: {},
	// Per node: execution time in ms for the last run.
	nodeTiming: {},
	// Per node: { tex, width, height, img }.
	images: {},
	progress: null,
	running: false,
	cancelRequested: false,
	status: 'ready',
	statusError: false,
	settings: {},
	plugins: [],
	backend: new LocalBackend(),
	nodeOutputs: {},
	executor: null,
	widgets: {},

	// Studio v2 shell & workflow state.
	drawerTab: 'nodes', // 'nodes' | 'queue' | 'history' | 'templates' | null
	drawerW: DEFAULT_DRAWER_W,
	inspectorOpen: false,
	inspectorW: DEFAULT_INSPECTOR_W,
	snapToGrid: false,
	showMinimap: true,
	advancedOpen: new Set(),
	clipboard: null,
	history: [],
	lightbox: {
		open: false,
		entryId: null,
		compareId: null,
		comparing: false,
		split: 0.5,
		zoom: 1,
		pan: [0, 0],
		dragging: null,
		fallbackNode: null,
	},
	onOutput: null,

	get leftTab() { return this.drawerTab; },
	set leftTab(v) { this.drawerTab = v; },

	select(id) {
		if (this.selected === id && this.selection.size === (id ? 1 : 0)) return;
		this.selected = id;
		this.selection = new Set(id ? [id] : []);
		this.selectedWire = null;
		this.selectedGroup = null;
		this.refresh();
	},

	changed() {
		const w = this.widgets;
		if (w.canvas) w.canvas.version++;
		if (w.inspector) w.inspector.update();
		if (w.status) w.status.update();
		if (w.chrome) w.chrome.update();
	},

	refresh() {
		for (const w of Object.values(this.widgets)) w.update();
	},

	say(text, error = false) {
		this.status = String(text);
		this.statusError = error;
		if (error) llm.print(`studio: ${text}`);
		if (this.widgets.status) this.widgets.status.update();
	},

	saveSettings() {
		try {
			writeSettings(this.settings);
		} catch (e) {
			this.say(`could not save settings: ${e.message}`, true);
		}
	},
};

export function safe(fn) {
	return (...args) => {
		try {
			const r = fn(...args);
			if (r && typeof r.catch === 'function') r.catch((e) => app.say(e.message ?? String(e), true));
		} catch (e) {
			app.say(e && e.message ? e.message : String(e), true);
		}
	};
}

export function setImage(id, img) {
	const had = app.images[id];
	const tex = three.ui.texture(img, had ? had.tex : 0);
	app.images[id] = { tex, width: img.width, height: img.height, img };
	app.changed();
}

export function dropImages() {
	for (const img of Object.values(app.images)) three.ui.freeTexture(img.tex);
	app.images = {};
}

export function findMissingRequiredPath(graph, targets = null) {
	const list = Array.isArray(graph?.nodes) ? graph.nodes : [];
	const byId = new Map(list.map((n) => [n.id, n]));
	const roots = targets && targets.length
		? targets.map((id) => byId.get(id)).filter(Boolean)
		: list.filter((n) => !n.muted && n.type !== 'core.note' && defOf(n.type).output);
	const seen = new Set();
	const visit = (n) => {
		if (!n || seen.has(n.id) || n.muted || n.type === 'core.note') return null;
		seen.add(n.id);
		const def = defOf(n.type);
		const params = n.params ?? {};
		for (const input of def.inputs ?? []) {
			const v = params[input.name];
			if (v && typeof v === 'object' && !Array.isArray(v) && typeof v.from === 'string') {
				const dot = v.from.lastIndexOf('.');
				if (dot > 0) {
					const hit = visit(byId.get(v.from.slice(0, dot)));
					if (hit) return hit;
				}
			} else if (Array.isArray(v)) {
				for (const item of v) {
					if (item && typeof item.from === 'string') {
						const dot = item.from.lastIndexOf('.');
						if (dot > 0) {
							const hit = visit(byId.get(item.from.slice(0, dot)));
							if (hit) return hit;
						}
					}
				}
			} else if (input.type === 'PATH' && !input.optional && !isWired(v)) {
				if (typeof v !== 'string' || !v.trim()) {
					return { nodeId: n.id, nodeTitle: def.title, inputName: input.name, kind: input.kind || 'file' };
				}
			}
		}
		return null;
	};
	for (const r of roots) {
		const hit = visit(r);
		if (hit) return hit;
	}
	return null;
}

export async function run(targets = null) {
	if (app.running) return;
	const graph = app.doc.graph();
	const missing = findMissingRequiredPath(graph, targets);
	if (missing) {
		app.select(missing.nodeId);
		app.nodeState[missing.nodeId] = 'error';
		app.say(`Select a ${missing.kind} for ${missing.nodeId}.${missing.inputName} before running (see the Setup Note)`, true);
		app.refresh();
		return;
	}
	await runGraph(graph, { targets, show: true });
}

export async function runGraph(graph, { targets = null, label = '', show = true, attachJobId = null } = {}) {
	if (app.running) return { status: 'error', error: 'already running', node: null, outputs: [] };
	if (app.backend?.isRemote && !app.backend.connected) {
		app.say('not connected to remote server', true);
		return { status: 'error', error: 'not connected to remote server', node: null, outputs: [] };
	}
	const say = (text, error = false) => app.say(label ? `${label} · ${text}` : text, error);
	app.running = true;
	app.cancelRequested = false;
	app.nodeState = {};
	app.progress = null;
	if (show) {
		app.nodeOutputs = {};
		app.nodeTiming = {};
	}
	say(attachJobId ? `attached to remote job ${attachJobId}…` : 'running…');
	const t0 = llm.now();
	let current = null;
	try {
		const onProgress = async (e) => {
			if (e.previewImage) {
				if (show) setImage(e.node, e.previewImage);
			} else if (e.start) {
				current = e.node;
				if (show) app.nodeState[e.node] = 'running';
				app.progress = { node: e.node, step: 0, total: 0 };
				say(e.seed !== undefined ? `running ${e.node} (seed ${e.seed})…` : `running ${e.node}…`);
			} else if (e.done) {
				if (show) {
					app.nodeState[e.node] = 'done';
					if (typeof e.ms === 'number') app.nodeTiming[e.node] = e.ms;
				}
				app.progress = null;
			} else {
				app.progress = { node: e.node, step: e.step, total: e.total };
				say(`${e.node}: step ${e.step}/${e.total}`);
				if (!app.backend.isRemote && show && e.latent) {
					const img = await app.backend.previewFor(e.latent(), app.settings);
					if (img) setImage(e.node, img);
				}
			}
			app.changed();
		};
		const runRes = attachJobId && app.backend.isRemote
			? await app.backend.attach(attachJobId, { onProgress, cancelled: () => app.cancelRequested })
			: await app.backend.run(graph, { targets, onProgress, cancelled: () => app.cancelRequested });
		const { results, ran, cached } = runRes;
		const nodeOutputs = runRes.nodeOutputs ?? {};
		const docSnap = show ? app.doc.toJSON() : graph;
		if (show) {
			for (const id of cached) app.nodeState[id] = 'cached';
			app.nodeOutputs = nodeOutputs;
		}
		for (const [id, r] of Object.entries(results)) {
			let img = r?.image?.pixels ? r.image : null;
			if (!img && !app.backend.isRemote && typeof r?.output === 'string' && /\.(png|jpe?g)$/i.test(r.output) && llm.exists(r.output)) {
				img = image.load(r.output);
			}
			if (show && img) setImage(id, img);
			if (img && app.onOutput) {
				const n = app.doc.node(id);
				const outMeta = nodeOutputs[id] ?? {};
				const localPath = outMeta.localPath ?? (typeof r?.output === 'string' && !app.backend.isRemote ? r.output : null);
				const remotePath = outMeta.remotePath ?? (typeof r?.output === 'string' && app.backend.isRemote ? r.output : null);
				app.onOutput({
					nodeId: id,
					nodeTitle: n ? defOf(n.type).title : id,
					img,
					localPath,
					remotePath,
					elapsedMs: app.nodeTiming[id] ?? (llm.now() - t0),
					docSnapshot: docSnap,
				});
			}
		}
		const outputs = Array.isArray(runRes.outputs)
			? runRes.outputs
			: Object.values(results).map((r) => r && r.output).filter((o) => typeof o === 'string');
		say(`done in ${((llm.now() - t0) / 1000).toFixed(1)}s: ${ran.length} ran, ${cached.length} cached${outputs.length ? ` · saved ${outputs.join(', ')}` : ''}`);
		return { status: 'done', error: null, node: null, outputs, results };
	} catch (e) {
		if (e instanceof Cancelled || e?.cancelled) {
			if (current) delete app.nodeState[current];
			say('cancelled');
			return { status: 'cancelled', error: null, node: current, outputs: [] };
		}
		const at = e && e.node ? e.node : current;
		const message = e && e.message ? e.message : String(e);
		if (at && show) {
			app.nodeState[at] = 'error';
			app.selected = at;
		}
		say(`${at ? at + ': ' : ''}${message}`, true);
		return { status: 'error', error: message, node: at, outputs: [] };
	} finally {
		app.running = false;
		app.progress = null;
		app.refresh();
	}
}

export function cancel() {
	if (app.running) {
		app.cancelRequested = true;
		app.say('cancelling after this step…');
	}
}

export async function freeMemory() {
	if (app.running) return;
	try {
		await app.backend.clearCache();
		app.nodeState = {};
		app.nodeTiming = {};
		app.say(app.backend.isRemote ? 'freed cached models on the remote server' : 'freed the cached models and results');
	} catch (e) {
		app.say(`could not free memory: ${e.message ?? e}`, true);
	}
	app.refresh();
}
