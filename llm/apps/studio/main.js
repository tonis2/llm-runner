// llm-runner Studio v2: canvas-first node editor for local and remote GPU graphs.

import { llm } from '/core/llm.js';
import { readSettings, writeText } from '/core/graph/plugins.js';
import { app, run, runGraph, cancel, dropImages } from './app.js';
import { Doc, refreshTypes, clearVaeFormats, defOf } from './doc.js';
import { LocalBackend, RemoteBackend } from './backend.js';
import { GraphCanvas } from './canvas.js';
import { Palette, HistoryPanel, TemplatesPanel, Inspector, StatusBar, Chrome, Dialogs, safe, removeSelected } from './panels.js';
import { QueuePanel, addToQueue } from './queue.js';
import { recordOutput } from './history.js';
import { Lightbox, closeLightbox, stepLightbox } from './lightbox.js';
import { CUI_THEME, CATEGORY_ACCENT } from './theme.js';

try { three.window.title = 'llm-runner studio'; } catch { /* headless */ }

function uiSize() {
	const r = three.renderSize();
	const scale = Math.max(1, three.window.scale || 1);
	if (Math.abs(three.ui.scale - scale) > 0.01) three.ui.scale = scale;
	return [Math.floor(r.width / scale), Math.floor(r.height / scale)];
}

function registerCategoryIcons() {
	Palette.icons = new Set();
	for (const [cat, rgba] of Object.entries(CATEGORY_ACCENT)) {
		try {
			const name = `cat:${cat}`;
			three.ui.icon(name, '<svg viewBox="-9 -9 18 18"><circle cx="0" cy="0" r="4.5" fill="currentColor"/></svg>', {
				color: rgba,
				dim: rgba,
			});
			Palette.icons.add(name);
		} catch { /* icons optional in headless mocks */ }
	}
}

function saveLastGraph(path) {
	if (app.backend?.isRemote) {
		app.settings.remotes = app.settings.remotes ?? {};
		app.settings.remotes[app.backend.url] = { ...(app.settings.remotes[app.backend.url] ?? {}), last_graph: path };
	} else {
		app.settings.last_graph = path;
	}
	app.saveSettings();
}

function loadLastGraph() {
	if (app.backend?.isRemote) {
		return app.settings.remotes?.[app.backend.url]?.last_graph ?? null;
	}
	return app.settings.last_graph ?? null;
}

function applyDoc(graph, { path = null, template = false } = {}) {
	dropImages();
	app.doc = new Doc(graph);
	app.doc.path = template ? null : path;
	app.selected = null;
	app.selection = new Set();
	app.selectedWire = null;
	app.selectedGroup = null;
	app.nodeState = {};
	app.nodeOutputs = {};
	app.nodeTiming = {};
	if (!template && path) saveLastGraph(path);
	app.widgets.canvas.autoFrame = true;
	app.widgets.canvas.frame();
	app.refresh();
}

function updateWindowTitle() {
	try {
		if (app.backend?.isRemote) {
			const gpu = app.backend.gpuName ? ` (${app.backend.gpuName})` : '';
			three.window.title = `llm-runner studio — ${app.backend.hostKey}${gpu}`;
		} else {
			three.window.title = 'llm-runner studio';
		}
	} catch { /* headless */ }
}

app.actions = {
	newGraph() {
		applyDoc({ nodes: [] });
		app.say('new graph');
	},

	open(path, { template = false } = {}) {
		const graph = JSON.parse(llm.readText(path));
		applyDoc(graph, { path, template });
		app.say(`${template ? 'template' : 'opened'} ${path}`);
	},

	async openTemplate(tpl) {
		if (!tpl) return;
		const graph = await app.backend.readTemplate(tpl);
		applyDoc(graph, { template: true });
		if (tpl.missingPlugins?.length) {
			app.say(`template ${tpl.title || tpl.name} (requires plugin: ${tpl.missingPlugins.join(', ')})`, true);
		} else {
			app.say(`template ${tpl.title || tpl.name}`);
		}
	},

	applyPluginUpdate(info) {
		app.plugins = info.plugins ?? app.plugins;
		clearVaeFormats();
		if (info.types) refreshTypes(info.types);
		else refreshTypes();
		app.refresh();
	},

	openPlugins(tab = 'installed') {
		const d = app.widgets.dialogs;
		if (!d) return;
		const src = app.backend?.isRemote ? app.backend.serverSettings : app.settings;
		d.settingsText = src.preview_vae ?? '';
		d.settingsMatrixCores = src.matrix_cores ?? true;
		d.settingsRegistry = src.plugin_registry ?? '';
		d.settingsModelDir = src.model_dir ?? '';
		d.pluginsTab = tab;
		d.plugins = true;
		if (tab === 'browse' && d.registryPlugins.length === 0 && !d.registryLoading) {
			d.loadRegistry();
		}
		d.update();
	},

	save(path = app.doc.path) {
		if (!path) {
			const d = app.widgets.dialogs;
			d.saveAsText = 'graphs/graph.json';
			d.saveAs = true;
			return;
		}
		if (!path.endsWith('.json')) path += '.json';
		const slash = path.lastIndexOf('/');
		if (slash > 0) globalThis.__llm.makeDir(path.slice(0, slash));
		const text = JSON.stringify(app.doc.toJSON(), null, '\t') + '\n';
		writeText(path, text);
		app.doc.path = path;
		app.doc.dirty = false;
		saveLastGraph(path);
		app.say(`saved ${path}`);
		app.refresh();
	},

	async reconnect() {
		if (!app.backend?.isRemote) return;
		app.say(`connecting to ${app.backend.url}…`);
		try {
			const info = await app.backend.connect();
			app.plugins = info.plugins;
			clearVaeFormats();
			const types = refreshTypes(info.types);
			updateWindowTitle();
			const loaded = app.plugins.filter((p) => p.loaded).map((p) => p.name);
			app.say(`connected to ${app.backend.hostKey} · ${loaded.join(', ')} · ${Object.keys(types).length} node types`);
			if (info.activeJobId && !app.running) {
				runGraph(app.doc.graph(), { attachJobId: info.activeJobId, show: true });
			}
		} catch (e) {
			app.backend.connected = false;
			const hint = e?.peerSha256 && !app.backend.remote.pin ? ` (use --pin ${e.peerSha256} to trust this server)` : '';
			app.say(`could not connect to ${app.backend.url}: ${e.message ?? e}${hint}`, true);
		}
		app.refresh();
	},
};

async function boot() {
	three.ui.setTheme(CUI_THEME);
	registerCategoryIcons();
	app.onOutput = recordOutput;

	app.settings = readSettings();
	const remote = globalThis.__llm_remote;
	app.backend = remote ? new RemoteBackend(remote) : new LocalBackend();
	Doc.vaeFormatOf = app.backend.isRemote ? (path) => {
		const cached = app.backend.cachedVaeFormat(path);
		if (cached !== undefined) return cached;
		app.backend.fetchVaeFormat(path, () => app.changed());
		return null;
	} : null;

	if (!app.backend.isRemote) {
		const { setBreather } = await import('/core/gpu.js');
		setBreather(() => three.nextFrame());
	}

	let activeJobId = null;
	let types = {};
	try {
		const info = await app.backend.connect(app.settings);
		app.plugins = info.plugins;
		types = refreshTypes(info.types);
		activeJobId = info.activeJobId;
	} catch (e) {
		app.plugins = [];
		types = refreshTypes({});
		const hint = e?.peerSha256 && !remote?.pin ? ` (use --pin ${e.peerSha256} to trust this server)` : '';
		app.say(`could not connect to ${remote?.url ?? 'server'}: ${e.message ?? e}${hint}`, true);
	}
	updateWindowTitle();

	app.widgets.canvas = new GraphCanvas();
	app.widgets.palette = new Palette();
	app.widgets.queue = new QueuePanel();
	app.widgets.history = new HistoryPanel();
	app.widgets.templates = new TemplatesPanel();
	app.widgets.inspector = new Inspector();
	app.widgets.status = new StatusBar();
	app.widgets.dialogs = new Dialogs();
	app.widgets.lightbox = new Lightbox();
	const chrome = new Chrome();
	app.widgets.chrome = chrome;
	chrome.resize(...uiSize());

	const config = globalThis.__llm_config ?? {};
	const first = config.graph ?? loadLastGraph();
	try {
		if (first && llm.exists(first)) app.actions.open(first, { template: first.includes('/templates/') });
	} catch (e) {
		app.say(`could not open ${first}: ${e.message}`, true);
	}
	const loaded = app.plugins.filter((p) => p.loaded).map((p) => p.name);
	if (!app.statusError) {
		const prefix = app.backend.isRemote ? `connected to ${app.backend.hostKey} · ` : 'plugins: ';
		app.say(`${prefix}${loaded.join(', ')} · ${Object.keys(types).length} node types`);
	}

	chrome.mount();
	app.widgets.dialogs.mount();
	app.widgets.lightbox.mount();
	app.widgets.canvas.frame();

	if (activeJobId) {
		runGraph(app.doc.graph(), { attachJobId: activeJobId, show: true });
	}

	three.systems.frame('studio.layout', () => chrome.resize(...uiSize()));
	three.systems.frame('studio.drops', () => {
		const paths = three.window.takeDrops();
		if (paths.length) safe(() => app.widgets.canvas.dropFiles(paths))();
	});

	const ctrl = () => three.input.isDown('ctrl') || three.input.isDown('control');
	const shift = () => three.input.isDown('shift');

	three.onKeyDown('escape', safe(() => {
		if (app.lightbox?.open) closeLightbox();
		else cancel();
	}));
	three.onKeyDown('left', safe(() => { if (app.lightbox?.open) stepLightbox(-1); }));
	three.onKeyDown('right', safe(() => { if (app.lightbox?.open) stepLightbox(1); }));
	three.onKeyDown('delete', safe(removeSelected));
	three.onKeyDown('s', safe(() => { if (ctrl()) app.actions.save(); }));
	three.onKeyDown('r', safe(() => { if (ctrl()) run(); }));
	three.onKeyDown('e', safe(() => { if (ctrl()) addToQueue(); }));
	three.onKeyDown('z', safe(() => {
		if (!ctrl()) return;
		app.widgets.canvas.command(shift() ? 'redo' : 'undo');
	}));
	three.onKeyDown('y', safe(() => { if (ctrl()) app.widgets.canvas.command('redo'); }));
	three.onKeyDown('g', safe(() => { if (ctrl()) app.widgets.canvas.createGroupFromSelection(); }));
	three.onKeyDown('m', safe(() => {
		if (!ctrl()) return;
		app.doc.checkpoint('mute');
		app.doc.toggleMute(app.selection);
		app.changed();
	}));
	three.onKeyDown('l', safe(() => {
		if (!ctrl() || !shift()) return;
		app.doc.checkpoint('tidy');
		app.doc.autoLayout();
		app.widgets.canvas.frame();
		app.changed();
		app.say('tidied layout');
	}));
	three.onKeyDown('i', safe(() => {
		if (!ctrl()) return;
		app.inspectorOpen = !app.inspectorOpen;
		chrome.relayout();
	}));
	three.onKeyDown('d', safe(() => {
		if (!ctrl()) return;
		app.widgets.canvas.command('duplicate');
	}));

	if (config.shot) {
		(async () => {
			for (let i = 0; i < 3; i++) await three.nextFrame();
			if (config.drop) app.widgets.canvas.dropFiles(String(config.drop).split(','));
			if (config.run) await run();
			if (config.select) app.select(config.select);
			if (config.pick) {
				const [id, name] = String(config.pick).split('.');
				const input = defOf(app.doc.node(id)?.type).inputs.find((i) => i.name === name);
				if (input) app.widgets.dialogs.pickFile(id, input);
				else app.say(`pick: no setting ${config.pick}`, true);
			}
			for (let i = 0; i < 3; i++) await three.nextFrame();
			three.ui.flush();
			const s = three.screenshot(config.shot);
			llm.print(`studio: wrote ${s.path} · ${app.status}`);
			if (config.quit !== false) three.quit();
		})().catch((e) => { llm.print(`studio: ${e.stack ?? e}`); three.quit(); });
	}
}

boot().catch((e) => llm.print(`studio: could not start: ${e.stack ?? e.message ?? e}`));
