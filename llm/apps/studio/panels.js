// Everything around the canvas: the node list, the inspector for the selected
// node, the status bar, the menu, and the dialogs.

import { llm } from '/core/llm.js';
import { app, run, cancel, freeMemory, dropImages, safe } from './app.js';
import { editor } from './fields.js';
import { allTypes, defOf, isSetting } from './doc.js';
import { addToQueue, runQueue, stopQueueAfterCurrent, queueCounts } from './queue.js';
import { renderRemotePicker } from './remote_browser.js';
import {
	THEME, typeColor, BAR_H, STATUS_H, TAB_H, PALETTE_W, INSPECTOR_W,
} from './theme.js';

const {
	Stack, Row, Column, Padding, Anchored, Scroll,
	Rect, Label, Drawing, Select, TextField, Tree, Button, Checkbox,
	MenuBar, FileBrowser, Dialog,
} = three.ui;

// Lines of at most `width` points.
function wrap(text, width, size) {
	const lines = [];
	let line = '';
	for (const word of String(text).split(/\s+/)) {
		const next = line ? `${line} ${word}` : word;
		if (line && three.ui.measure(next, { size })[0] > width) {
			lines.push(line);
			line = word;
		} else {
			line = next;
		}
	}
	if (line) lines.push(line);
	return lines;
}

// ---------------------------------------------------------------------------
// Node list

export class Palette extends three.Widget {
	constructor() {
		super();
		this.search = '';
		this.height = 400;
		this.collapsed = {};
	}

	items() {
		const q = this.search.trim().toLowerCase();
		const byCategory = new Map();
		for (const [type, d] of Object.entries(allTypes())) {
			if (q && !`${type} ${d.title} ${d.category}`.toLowerCase().includes(q)) continue;
			if (!byCategory.has(d.category)) byCategory.set(d.category, []);
			byCategory.get(d.category).push({ type, title: d.title, plugin: d.plugin });
		}
		const items = [];
		for (const cat of [...byCategory.keys()].sort()) {
			const open = q || !this.collapsed[cat];
			items.push({ label: cat, depth: 0, expandable: true, expanded: open, category: cat });
			if (!open) continue;
			for (const t of byCategory.get(cat).sort((a, b) => a.title.localeCompare(b.title))) {
				items.push({ label: t.title, trailing: t.plugin, depth: 1, type: t.type });
			}
		}
		return items;
	}

	pick(item) {
		if (!item) return;
		if (item.category) {
			this.collapsed = { ...this.collapsed, [item.category]: !this.collapsed[item.category] };
			return;
		}
		const canvas = app.widgets.canvas;
		const n = app.doc.add(item.type, canvas.center());
		app.select(n.id);
		app.changed();
	}

	render() {
		const items = this.items();
		return new Padding({ insets: 8 },
			new Column({ gap: 8 },
				new Label('Nodes', { textSize: 13 }),
				new TextField({
					key: 'paletteSearch', text: this.search, placeholder: 'Search', size: [PALETTE_W - 16, 0],
					onChange: safe((t) => { this.search = t; }),
				}),
				new Scroll({ key: 'paletteScroll', size: [PALETTE_W - 16, Math.max(this.height - 80, 60)] },
					new Tree({
						key: 'paletteTree', rows: items, selected: -1,
						onSelect: safe((i) => this.pick(items[i])),
					})),
			),
		);
	}
}

// ---------------------------------------------------------------------------
// Inspector: the selected node's settings and picture

export class Inspector extends three.Widget {
	constructor() {
		super();
		this.height = 400;
	}

	field(n, input, width) {
		return editor(n, input, { key: `${n.id}:${input.name}`, width, height: input.multiline ? 140 : 0 });
	}

	render() {
		const w = INSPECTOR_W - 24;
		const n = app.selected ? app.doc.node(app.selected) : null;
		const rows = [];
		if (!n) {
			rows.push(new Label('Nothing selected', { textSize: 13 }));
			rows.push(new Label('Click a node to edit it.', { color: THEME.dim, textSize: 11 }));
			rows.push(new Label('Drag from a port to wire it; drag the', { color: THEME.dim, textSize: 11 }));
			rows.push(new Label('background to select, right or middle', { color: THEME.dim, textSize: 11 }));
			rows.push(new Label('drag to pan, wheel to zoom. Space or a', { color: THEME.dim, textSize: 11 }));
			rows.push(new Label('right click adds a node.', { color: THEME.dim, textSize: 11 }));
		} else {
			const def = defOf(n.type);
			rows.push(new Label(def.title, { textSize: 15 }));
			rows.push(new Label(`${n.id} · ${n.type}`, { color: THEME.dim, textSize: 11 }));
			for (const line of wrap(def.description ?? '', w, 11)) rows.push(new Label(line, { color: THEME.dim, textSize: 11 }));
			if (app.nodeState[n.id] === 'error' && app.statusError) {
				for (const line of wrap(app.status, w, 11)) rows.push(new Label(line, { color: THEME.error, textSize: 11 }));
			}
			for (const input of def.inputs) {
				const wires = app.doc.wires(n.id, input.name);
				const tag = (input.kind && input.type !== 'ENUM' ? `${input.type}(${input.kind})` : input.type) + (input.many ? ' (many)' : '');
				rows.push(new Row({ gap: 6, cross: 'center' },
					new Rect({ size: [8, 8], radius: 4, color: typeColor(input.type) }),
					new Label(input.name, { textSize: 12 }),
					new Label(tag, { color: THEME.dim, textSize: 10 }),
				));
				if (wires.length > 0) {
					for (const wire of wires) {
						rows.push(new Row({ gap: 6, cross: 'center' },
							new Label(`← ${wire.node}.${wire.port}`, { color: THEME.dim, textSize: 12 }),
							new Button('Unwire', safe(() => { app.doc.disconnect(n.id, input.name, wire); app.changed(); }), { key: `unwire:${n.id}:${input.name}:${wire.node}.${wire.port}` }),
						));
					}
				} else if (isSetting(input)) {
					rows.push(this.field(n, input, w));
				} else {
					rows.push(new Label(input.optional ? 'optional · not wired' : 'needs a wire', {
						color: input.optional ? THEME.dim : THEME.error, textSize: 11,
					}));
				}
			}
			const img = app.images[n.id];
			if (img) {
				const h = Math.round(w * img.height / img.width);
				rows.push(new Label(`${img.width} × ${img.height}`, { color: THEME.dim, textSize: 11 }));
				rows.push(new Drawing({ key: `preview:${n.id}`, size: [w, h], ops: [{ op: 'image', at: [0, 0], size: [w, h], texture: img.tex, radius: 4 }] }));
			}
			const outMeta = app.nodeOutputs?.[n.id];
			if (app.backend?.isRemote && outMeta?.remotePath) {
				rows.push(new Button('Save copy locally…', safe(() => app.widgets.dialogs.openDownload(outMeta.remotePath)), { key: `saveCopy:${n.id}` }));
			}
			rows.push(new Row({ gap: 6 },
				new Button('Run to here', safe(() => run([n.id]))),
				new Button('Duplicate', safe(() => { const c = app.doc.duplicate(n.id); if (c) app.select(c.id); app.changed(); })),
				new Button('Delete', safe(() => removeSelected())),
			));
		}
		return new Scroll({ key: 'inspectorScroll', size: [INSPECTOR_W, this.height] },
			new Padding({ insets: 12 }, new Column({ gap: 7 }, ...rows)));
	}
}

// Everything selected on the canvas — the nodes, or the one wire.
export function removeSelected() {
	app.widgets.canvas.deleteSelection();
}

// ---------------------------------------------------------------------------
// Status bar

export class StatusBar extends three.Widget {
	constructor() {
		super();
		this.width = 800;
	}

	render() {
		const p = app.progress;
		const frac = p && p.total ? p.step / p.total : app.running ? 0.02 : 0;
		const doc = app.doc;
		const name = `${doc.path ? doc.path.split('/').pop() : 'untitled'}${doc.dirty ? ' *' : ''}`;
		const q = queueCounts();
		return new Stack({ size: [this.width, STATUS_H] },
			new Rect({ color: THEME.header, solid: true }),
			new Anchored({ h: 'start', v: 'center', margin: [8, 0] },
				new Row({ gap: 10, cross: 'center' },
					app.running
						? new Button('Cancel', safe(cancel), { key: 'runButton' })
						: new Button('Run', safe(() => run()), { key: 'runButton' }),
						new Button('Add to queue', safe(addToQueue), { key: 'queueAddButton' }),
						app.queueRunning
							? new Button(app.queueStopAfter ? 'Stopping…' : 'Stop queue after this', safe(stopQueueAfterCurrent), { key: 'queueRunButton' })
							: new Button(`Run queue (${q.runnable})`, safe(runQueue), { key: 'queueRunButton' }),
					new Drawing({
						key: 'progress', size: [140, 6], ops: [
							{ op: 'rect', at: [0, 0], size: [140, 6], radius: 3, color: THEME.body },
							{ op: 'rect', at: [0, 0], size: [140 * frac, 6], radius: 3, color: THEME.running },
						],
					}),
					new Label(app.status, { color: app.statusError ? THEME.error : THEME.text, textSize: 12 }),
				)),
			new Anchored({ h: 'end', v: 'center', margin: [10, 0] },
				new Row({ gap: 8, cross: 'center' },
					...(app.backend?.isRemote ? [
						new Label(app.backend.label, { color: app.backend.connected ? THEME.running : THEME.error, textSize: 11 }),
						...(!app.backend.connected ? [new Button('Reconnect', safe(() => app.actions.reconnect()), { key: 'reconnectBtn' })] : []),
					] : []),
					new Label(name, { color: THEME.dim, textSize: 12 }),
				)),
		);
	}
}

// ---------------------------------------------------------------------------
// Menu and layout

function templates() {
	return app.backend?.templates ?? [];
}

function menuSpec() {
	return [
		{ title: 'File', items: ['New', 'Open…', 'Save', 'Save as…', '-', 'Quit'] },
		{ title: 'Templates', items: templates().map((t) => t.name) },
		{ title: 'Run', items: ['Run', 'Cancel', '-', 'Add to queue', 'Run queue', 'Stop queue after this item', '-', 'Free memory'] },
		{ title: 'View', items: app.backend?.isRemote ? ['Frame all', '-', 'Reconnect', 'Plugins and settings…'] : ['Frame all', '-', 'Plugins and settings…'] },
	];
}

function onMenu(menu, item) {
	const spec = menuSpec()[menu];
	const label = spec && spec.items[item];
	const d = app.widgets.dialogs;
	if (spec.title === 'Templates') return app.actions.openTemplate(templates()[item]);
	switch (label) {
		case 'New': return app.actions.newGraph();
		case 'Open…': d.openFile = true; return;
		case 'Save': return app.actions.save();
		case 'Save as…': d.saveAsText = app.doc.path ?? 'graphs/graph.json'; d.saveAs = true; return;
		case 'Quit': return three.quit();
		case 'Run': return run();
		case 'Cancel': return cancel();
		case 'Add to queue': return addToQueue();
		case 'Run queue': return runQueue();
		case 'Stop queue after this item': return stopQueueAfterCurrent();
		case 'Free memory': return freeMemory();
		case 'Frame all': return app.widgets.canvas.frame();
		case 'Reconnect': return app.actions.reconnect();
		case 'Plugins and settings…':
			d.settingsText = app.backend?.isRemote
				? (app.backend.serverSettings.preview_vae ?? '')
				: (app.settings.preview_vae ?? '');
			d.settingsMatrixCores = app.backend?.isRemote
				? (app.backend.serverSettings.matrix_cores ?? true)
				: (app.settings.matrix_cores ?? true);
			d.plugins = true;
			return;
	}
}

export class Chrome extends three.Widget {
	constructor() {
		super();
		this.size = [1200, 800];
	}

	render() {
		const [W, H] = this.size;
		const mid = Math.max(H - BAR_H - STATUS_H, 100);
		const { canvas, palette, queue, inspector, status } = app.widgets;
		// Keyed by the size, so a new window size rebuilds the layout rather
		// than patching sizes into boxes that were laid out for the old one.
		const k = `${W}x${H}`;
		const tab = app.leftTab ?? 'nodes';
		const tabButton = (id, label) => new Button(label, safe(() => { app.leftTab = id; this.update(); }), {
			key: `tab:${id}`, size: [(PALETTE_W - 20) / 2, TAB_H - 6], color: tab === id ? THEME.accent : THEME.header,
		});
		const left = new Column({},
			new Padding({ insets: [6, 8, 0, 8] },
				new Row({ gap: 4 },
					tabButton('nodes', 'Nodes'),
					tabButton('queue', `Queue (${app.queue.length})`),
				)),
			tab === 'queue' ? queue : palette,
		);
		return new Stack({},
			new Column({ key: `layout:${k}` },
				new Rect({ size: [W, BAR_H], color: THEME.header }),
				new Row({},
					new Stack({ key: `left:${k}`, size: [PALETTE_W, mid] }, new Rect({ color: THEME.panel, solid: true }), left),
					new Rect({ size: [1, mid], color: THEME.border }),
					canvas,
					new Rect({ size: [1, mid], color: THEME.border }),
					new Stack({ key: `right:${k}`, size: [INSPECTOR_W, mid] }, new Rect({ color: THEME.panel, solid: true }), inspector),
				),
				status,
			),
			new Anchored({ h: 'start', v: 'start' }, new MenuBar(menuSpec(), safe(onMenu))),
		);
	}

	// Called every frame with the interface's size; lays the panels out again
	// when the window changed.
	resize(W, H) {
		if (this.size[0] === W && this.size[1] === H) return;
		this.size = [W, H];
		const mid = Math.max(H - BAR_H - STATUS_H, 100);
		const { canvas, palette, queue, inspector, status } = app.widgets;
		canvas.setSize([Math.max(W - PALETTE_W - INSPECTOR_W - 2, 100), mid]);
		palette.height = mid - TAB_H;
		queue.height = mid - TAB_H;
		inspector.height = mid;
		status.width = W;
	}
}

// ---------------------------------------------------------------------------
// Dialogs

const MODEL_MASK = ['*.gguf', '*.safetensors'];
const IMAGE_MASK = ['*.png', '*.jpg', '*.jpeg'];
// a PATH's kind to its files; any other kind is a model's weights
const MASKS = { image: IMAGE_MASK, mesh: ['*.glb'] };

function dirOf(path) {
	if (typeof path !== 'string') return '';
	const slash = path.lastIndexOf('/');
	return slash > 0 ? path.slice(0, slash) : '';
}

export class Dialogs extends three.Widget {
	static layer = 1;

	constructor() {
		super();
		this.openFile = false;
		this.saveAs = false;
		this.saveAsText = '';
		this.plugins = false;
		this.settingsText = '';
		this.settingsMatrixCores = true;
		this.pick = null;   // { node, input, kind, start }
		this.pickDir = '';  // where the picker is, for a folder input
		this.pickMode = 'server';
		this.remoteDir = '';
		this.remoteParent = '';
		this.remotePathInput = '';
		this.remoteEntries = [];
		this.remoteLoading = false;
		this.remoteError = '';
		this.downloadOpen = false;
		this.downloadRemotePath = '';
		this.downloadLocalText = '';
	}

	async browseRemote(dir) {
		if (!app.backend?.isRemote) return;
		this.remoteLoading = true;
		this.remoteError = '';
		this.update();
		try {
			const res = await app.backend.listDir(dir);
			this.remoteDir = res.dir || dir || '.';
			this.remoteParent = res.parent || '/';
			this.remotePathInput = this.remoteDir;
			this.remoteEntries = res.entries ?? [];
		} catch (e) {
			this.remoteError = e.message || String(e);
		} finally {
			this.remoteLoading = false;
			this.update();
		}
	}

	openDownload(remotePath) {
		const base = String(remotePath).replace(/\\/g, '/').split('/').pop() || 'output.bin';
		this.downloadRemotePath = remotePath;
		this.downloadLocalText = `output/${base}`;
		this.downloadOpen = true;
	}

	pickFile(node, input) {
		const current = app.doc.node(node)?.params[input.name];
		const kind = input.kind ?? '';
		if (app.backend?.isRemote) {
			const here = kind === 'dir' && typeof current === 'string' && current ? current : dirOf(current);
			const start = here || app.backend.homeDir || '.';
			this.pickMode = 'server';
			this.remoteDir = start;
			this.remotePathInput = start;
			this.remoteEntries = [];
			this.remoteError = '';
			this.pick = { node, input: input.name, kind, start };
			this.browseRemote(start);
			return;
		}
		// a folder input opens in the folder it names
		const here = kind === 'dir' && typeof current === 'string' && llm.exists(current) ? current : dirOf(current);
		const start = here || app.settings.model_dir || globalThis.__llm.homeDir();
		this.pickDir = start;
		this.pick = { node, input: input.name, kind, start };
	}

	// A PATH input's picker: a file, or for PATH(dir) the folder it is in
	// (Use this folder, or a file chosen inside it).
	picker(pick) {
		const choose = (path) => {
			app.doc.setParam(pick.node, pick.input, path);
			if (!app.backend?.isRemote && !MASKS[pick.kind]) app.settings.model_dir = dirOf(path);
			this.pick = null;
			app.changed();
		};
		const folder = pick.kind === 'dir';
		const mask = folder ? [] : MASKS[pick.kind] ?? MODEL_MASK;
		if (app.backend?.isRemote) {
			const allowLocalUpload = pick.kind === 'image' || pick.kind === 'mesh';
			return renderRemotePicker({
				dialogs: this,
				pick,
				backend: app.backend,
				mask,
				folder,
				allowLocalUpload,
				safe,
				onChoose: (remotePath) => choose(remotePath),
				onCancel: () => { this.pick = null; },
			});
		}
		const props = {
			key: `pickBrowser:${pick.node}:${pick.input}`, start: pick.start,
			mask,
			onChoose: safe((path) => choose(folder ? dirOf(path) : path)),
		};
		if (folder) props.onChange = safe((dir) => { this.pickDir = dir; });
		const browser = new FileBrowser(props);
		const key = `pickScroll:${pick.node}:${pick.input}`;
		if (!folder) return new Scroll({ key }, browser);
		return new Column({ gap: 8 },
			new Label(this.pickDir, { color: THEME.dim, textSize: 11 }),
			new Scroll({ key, size: [496, 300] }, browser),
			new Row({ gap: 8 },
				new Button('Cancel', safe(() => { this.pick = null; })),
				new Button('Use this folder', safe(() => choose(this.pickDir))),
			),
		);
	}

	render() {
		const pick = this.pick;
		const children = [
			new Dialog({
				key: 'openDialog', title: 'Open graph', open: this.openFile,
				modal: true, closeOutside: true, size: [460, 380],
				onDismiss: safe(() => { this.openFile = false; }),
			},
				new Scroll({ key: 'openScroll' },
					new FileBrowser({
						key: 'openBrowser', start: llm.exists('graphs') ? 'graphs' : '.', mask: ['*.json'],
						onChoose: safe((path) => { this.openFile = false; app.actions.open(path); }),
					})),
			),
			new Dialog({
				key: 'saveAsDialog', title: 'Save graph as', open: this.saveAs,
				modal: true, closeOutside: true, size: [420, 0],
				onDismiss: safe(() => { this.saveAs = false; }),
			},
				new Column({ gap: 8 },
					new TextField({ key: 'saveAsField', text: this.saveAsText, size: [396, 0], onChange: (t) => { this.saveAsText = t; } }),
					new Row({ gap: 8 },
						new Button('Cancel', safe(() => { this.saveAs = false; })),
						new Button('Save', safe(() => { this.saveAs = false; app.actions.save(this.saveAsText); })),
					),
				),
			),
			new Dialog({
				key: 'pickDialog', title: pick ? `Choose ${pick.input}${pick.kind === 'dir' ? ' (a folder)' : ''}` : 'Choose a file', open: !!pick,
				modal: true, closeOutside: true, size: [520, 420],
				onDismiss: safe(() => { this.pick = null; }),
			},
				pick && this.picker(pick),
			),
			new Dialog({
				key: 'downloadDialog', title: 'Save copy locally', open: this.downloadOpen,
				modal: true, closeOutside: true, size: [440, 0],
				onDismiss: safe(() => { this.downloadOpen = false; }),
			},
				new Column({ gap: 8 },
					new Label(`From server: ${this.downloadRemotePath}`, { color: THEME.dim, textSize: 11 }),
					new TextField({ key: 'downloadLocalField', text: this.downloadLocalText, size: [416, 0], onChange: (t) => { this.downloadLocalText = t; } }),
					new Row({ gap: 8 },
						new Button('Cancel', safe(() => { this.downloadOpen = false; })),
						new Button('Save', safe(async () => {
							const src = this.downloadRemotePath;
							const dst = this.downloadLocalText.trim();
							this.downloadOpen = false;
							if (!dst || !app.backend?.isRemote) return;
							app.say(`downloading ${src}…`);
							await app.backend.downloadFile(src, dst);
							app.say(`saved local copy to ${dst}`);
						})),
					),
				),
			),
			new Dialog({
				key: 'pluginsDialog', title: app.backend?.isRemote ? 'Remote server plugins and settings' : 'Plugins and settings', open: this.plugins,
				modal: true, closeOutside: true, size: [520, 0],
				onDismiss: safe(() => { this.plugins = false; }),
			},
				new Column({ gap: 8 },
					new Label(app.backend?.isRemote
						? `Server: ${app.backend.url} (graphs and known_hosts remain local)`
						: `Plugins in ${llm.root}/plugins/ (changes apply on the next start)`, { color: THEME.dim, textSize: 11 }),
					...app.plugins.map((p) => new Column({ gap: 2 },
						new Row({ gap: 10, cross: 'center' },
							new Checkbox(p.name, p.enabled !== false, safe((on) => togglePlugin(p, on)), { key: `plugin:${p.name}` }),
							new Label(p.version ? `v${p.version}` : '', { color: THEME.dim, textSize: 11 }),
							new Label(p.loaded ? 'loaded' : p.error ? 'failed' : p.enabled === false ? 'disabled' : '', {
								color: p.error ? THEME.error : THEME.dim, textSize: 11,
							}),
						),
						p.description && new Label(p.description, { color: THEME.dim, textSize: 11 }),
						p.error && new Label(p.error, { color: THEME.error, textSize: 11 }),
					)),
					new Rect({ size: [496, 1], color: THEME.border }),
					new Checkbox('Use matrix cores', !!this.settingsMatrixCores, safe((on) => { this.settingsMatrixCores = on; this.update(); }), { key: 'matrixCores' }),
					new Label('Step preview decoder (taef1 for Z-Image; empty for none)', { color: THEME.dim, textSize: 11 }),
					new TextField({ key: 'previewVae', text: this.settingsText, size: [496, 0], onChange: (t) => { this.settingsText = t; } }),
					new Row({ gap: 8 },
						new Button('Close', safe(() => { this.plugins = false; })),
						new Button('Save', safe(async () => {
							const vae = this.settingsText.trim();
							if (app.backend?.isRemote) {
								await app.backend.saveServerSettings({ preview_vae: vae, matrix_cores: !!this.settingsMatrixCores });
								this.plugins = false;
								app.say('server settings saved');
							} else {
								app.settings.preview_vae = vae || undefined;
								app.settings.matrix_cores = !!this.settingsMatrixCores;
								app.saveSettings();
								this.plugins = false;
								app.say('settings saved');
							}
						})),
					),
				),
			),
		];
		return new Stack({}, ...children);
	}
}

function togglePlugin(p, on) {
	if (app.backend?.isRemote) {
		const disabled = new Set(app.backend.serverSettings.disabled_plugins ?? []);
		if (on) disabled.delete(p.name);
		else disabled.add(p.name);
		p.enabled = on;
		app.backend.saveServerSettings({ disabled_plugins: [...disabled] })
			.catch((e) => app.say(`could not save server settings: ${e.message ?? e}`, true));
		app.widgets.dialogs.update();
		return;
	}
	const disabled = new Set(app.settings.disabled_plugins ?? []);
	if (on) disabled.delete(p.name);
	else disabled.add(p.name);
	app.settings.disabled_plugins = [...disabled];
	p.enabled = on;
	app.saveSettings();
	app.widgets.dialogs.update();
}

export { dropImages, safe };
