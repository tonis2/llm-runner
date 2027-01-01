// Studio v2 surrounding chrome: TopBar, 44px ActivityRail, resizable Drawer
// (Nodes / Queue / History / Templates), collapsible resizable Inspector,
// quiet 24px FooterBar, and Dialogs.

import { llm } from '/core/llm.js';
import { DEFAULT_REGISTRY_URL } from '/core/graph/plugins.js';
import { app, run, cancel, freeMemory, dropImages, safe } from './app.js';
import { editor } from './fields.js';
import { allTypes, defOf, isSetting } from './doc.js';
import { addToQueue, runQueue, stopQueueAfterCurrent } from './queue.js';
import { clearHistory, sendOutputToInput } from './history.js';
import { openLightbox } from './lightbox.js';
import { renderRemotePicker } from './remote_browser.js';
import {
	THEME, GROUP_PALETTE, TOP_BAR_H, FOOTER_H, RAIL_W, SPLITTER_W,
	DEFAULT_DRAWER_W, DEFAULT_INSPECTOR_W, typeColor, categoryAccent,
} from './theme.js';

const {
	Stack, Row, Column, Padding, Anchored, Scroll,
	Rect, Label, Drawing, TextField, Tree, Button, Checkbox,
	MenuBar, FileBrowser, Dialog, Tooltip,
} = three.ui;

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
// Nodes palette drawer

export class Palette extends three.Widget {
	constructor() {
		super();
		this.search = '';
		this.width = DEFAULT_DRAWER_W;
		this.height = 400;
		this.collapsed = {};
	}

	items() {
		const q = this.search.trim().toLowerCase();
		const byCategory = new Map();
		for (const [type, d] of Object.entries(allTypes())) {
			if (q && !`${type} ${d.title} ${d.category}`.toLowerCase().includes(q)) continue;
			if (!byCategory.has(d.category)) byCategory.set(d.category, []);
			byCategory.get(d.category).push({ type, title: d.title, plugin: d.plugin, category: d.category });
		}
		const items = [];
		for (const cat of [...byCategory.keys()].sort()) {
			const open = q || !this.collapsed[cat];
			const icon = `cat:${cat}`;
			items.push({
				label: cat,
				depth: 0,
				expandable: true,
				expanded: open,
				category: cat,
				...(Palette.icons?.has(icon) ? { icon } : {}),
			});
			if (!open) continue;
			for (const t of byCategory.get(cat).sort((a, b) => a.title.localeCompare(b.title))) {
				items.push({ label: t.title, trailing: t.plugin === 'core' ? '' : t.plugin, depth: 1, type: t.type });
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
		app.doc.checkpoint('add node');
		const n = app.doc.add(item.type, app.widgets.canvas.center());
		app.select(n.id);
		app.changed();
	}

	render() {
		const inner = Math.max(120, this.width - 20);
		const items = this.items();
		return new Padding({ insets: 10 },
			new Column({ gap: 8 },
				new Label('Nodes', { textSize: 13 }),
				new TextField({
					key: 'paletteSearch', text: this.search, placeholder: 'Search nodes…', size: [inner, 0],
					onChange: safe((t) => { this.search = t; }),
				}),
				new Scroll({ key: 'paletteScroll', size: [inner, Math.max(this.height - 80, 60)] },
					new Tree({
						key: 'paletteTree', rows: items, selected: items.length,
						style: { iconSize: 10, rowHeight: 23 },
						onSelect: safe((i) => this.pick(items[i])),
					})),
			),
		);
	}
}
Palette.icons = new Set();

// ---------------------------------------------------------------------------
// Output History / Gallery drawer

export class HistoryPanel extends three.Widget {
	constructor() {
		super();
		this.width = DEFAULT_DRAWER_W;
		this.height = 400;
	}

	render() {
		const inner = Math.max(120, this.width - 20);
		const cols = inner >= 210 ? 2 : 1;
		const gap = 8;
		const cardW = Math.floor((inner - gap * (cols - 1)) / cols);
		const imgH = Math.round(cardW * 0.78);
		const rows = [];

		if (app.history.length === 0) {
			rows.push(new Label('No outputs yet.', { textSize: 12, color: THEME.dim }));
			rows.push(new Label('Run a graph to collect previews here for Lightbox A/B comparison and 1-click re-editing.', { textSize: 11, color: THEME.dim }));
		} else {
			for (let i = 0; i < app.history.length; i += cols) {
				const slice = app.history.slice(i, i + cols);
				const tiles = slice.map((entry) => {
					const s = Math.min(cardW / Math.max(entry.thumbW, 1), imgH / Math.max(entry.thumbH, 1));
					const tw = Math.max(1, entry.thumbW * s);
					const th = Math.max(1, entry.thumbH * s);
					const meta = entry.seed !== null ? `seed ${entry.seed < 0 ? 'auto' : entry.seed}` : `${entry.width}×${entry.height}`;
					return new Column({ gap: 3, size: [cardW, imgH + 42] },
						new Tooltip('Click to open in Lightbox',
							new Drawing({
								key: `histImg:${entry.id}`,
								size: [cardW, imgH],
								ops: [
									{ op: 'rect', at: [0, 0], size: [cardW, imgH], radius: 6, color: THEME.body, borderColor: THEME.border, borderWidth: 1 },
									{ op: 'image', at: [(cardW - tw) / 2, (imgH - th) / 2], size: [tw, th], texture: entry.thumbTex, radius: 4 },
								],
								onClick: safe(() => openLightbox(entry)),
							})),
						new Row({ gap: 4, main: 'between', cross: 'center', size: [cardW, 20] },
							new Label(meta, { textSize: 10, color: THEME.dim }),
							new Button('Use', safe(() => sendOutputToInput(entry)), { key: `histUse:${entry.id}`, size: [34, 18], textSize: 10 }),
						),
					);
				});
				rows.push(new Row({ gap }, ...tiles));
			}
		}

		return new Padding({ insets: 10 },
			new Column({ gap: 8 },
				new Row({ gap: 6, main: 'between', cross: 'center', size: [inner, 22] },
					new Label(`History (${app.history.length})`, { textSize: 13 }),
					...(app.history.length ? [new Button('Clear', safe(clearHistory), { key: 'histClear', size: [46, 22], textSize: 11 })] : []),
				),
				new Scroll({ key: 'historyScroll', size: [inner, Math.max(this.height - 56, 60)] },
					new Column({ gap: 6 }, ...rows)),
			),
		);
	}
}

// ---------------------------------------------------------------------------
// Templates drawer

export class TemplatesPanel extends three.Widget {
	constructor() {
		super();
		this.search = '';
		this.width = DEFAULT_DRAWER_W;
		this.height = 400;
	}

	render() {
		const inner = Math.max(120, this.width - 20);
		const q = this.search.trim().toLowerCase();
		const all = app.backend?.templates ?? [];
		const list = all.filter((t) => !q || `${t.title || t.name} ${t.name} ${t.plugin || ''} ${t.description || ''}`.toLowerCase().includes(q));
		const byPlugin = new Map();
		for (const t of list) {
			const group = t.plugin || 'other';
			if (!byPlugin.has(group)) byPlugin.set(group, []);
			byPlugin.get(group).push(t);
		}
		const children = [];
		for (const group of [...byPlugin.keys()].sort()) {
			children.push(new Padding({ insets: [6, 0, 0, 0] },
				new Label(group.toUpperCase(), { textSize: 10, color: THEME.dim })));
			for (const t of byPlugin.get(group)) {
				const missing = Array.isArray(t.missingPlugins) && t.missingPlugins.length > 0;
				const sub = missing ? `requires: ${t.missingPlugins.join(', ')}` : (t.description || '');
				children.push(new Column({ gap: 2 },
					new Button(t.title || t.name, safe(() => {
						if (missing) app.actions.openPlugins('browse');
						else app.actions.openTemplate(t);
					}), {
						key: `tpl:${t.id || t.name}`,
						size: [inner, 26],
						textSize: 12,
						color: missing ? THEME.active : THEME.control,
						textColor: missing ? THEME.warning : THEME.text,
					}),
					...(sub ? [new Label(sub, { textSize: 10, color: missing ? THEME.warning : THEME.dim })] : []),
				));
			}
		}
		if (children.length === 0) {
			if (all.length === 0) {
				children.push(
					new Label('No templates yet — install a plugin to get started.', { textSize: 11, color: THEME.dim }),
					new Button('Browse & Install Plugins', safe(() => app.actions.openPlugins('browse')), {
						key: 'tplInstallPlugins', size: [inner, 28], textSize: 11, color: THEME.accent,
					}),
				);
			} else {
				children.push(new Label('No matching templates.', { textSize: 11, color: THEME.dim }));
			}
		}
		return new Padding({ insets: 10 },
			new Column({ gap: 8 },
				new Label('Templates', { textSize: 13 }),
				new TextField({
					key: 'tplSearch', text: this.search, placeholder: 'Filter templates…', size: [inner, 0],
					onChange: safe((t) => { this.search = t; }),
				}),
				new Scroll({ key: 'tplScroll', size: [inner, Math.max(this.height - 80, 60)] },
					new Column({ gap: 5 }, ...children)),
			),
		);
	}
}

// ---------------------------------------------------------------------------
// Collapsible right Inspector

export class Inspector extends three.Widget {
	constructor() {
		super();
		this.width = DEFAULT_INSPECTOR_W;
		this.height = 400;
	}

	field(n, input, width) {
		return editor(n, input, { key: `insp:${n.id}:${input.name}`, width, height: input.multiline ? 140 : 0, compact: false });
	}

	renderMulti(w) {
		const count = app.selection.size;
		const align = (mode) => safe(() => { app.doc.checkpoint(`align ${mode}`); app.doc.align(app.selection, mode); app.changed(); });
		const bw = Math.floor((w - 8) / 2);
		return [
			new Label(`${count} nodes selected`, { textSize: 14 }),
			new Button('Group selection (Ctrl+G)', safe(() => app.widgets.canvas.createGroupFromSelection()), { key: 'inspGroup', size: [w, 28], textSize: 12, color: THEME.accent }),
			new Rect({ size: [w, 1], color: THEME.border }),
			new Label('Align & distribute', { textSize: 11, color: THEME.dim }),
			new Row({ gap: 8 },
				new Button('Align Left', align('left'), { size: [bw, 26], textSize: 11 }),
				new Button('Align Top', align('top'), { size: [bw, 26], textSize: 11 }),
			),
			new Row({ gap: 8 },
				new Button('Center X', align('center-x'), { size: [bw, 26], textSize: 11 }),
				new Button('Center Y', align('center-y'), { size: [bw, 26], textSize: 11 }),
			),
			new Row({ gap: 8 },
				new Button('Distribute H', align('distribute-h'), { size: [bw, 26], textSize: 11 }),
				new Button('Distribute V', align('distribute-v'), { size: [bw, 26], textSize: 11 }),
			),
			new Rect({ size: [w, 1], color: THEME.border }),
			new Row({ gap: 6 },
				new Button('Mute / Unmute', safe(() => { app.doc.checkpoint('mute'); app.doc.toggleMute(app.selection); app.changed(); }), { size: [Math.floor((w - 12) / 3), 26], textSize: 11 }),
				new Button('Duplicate', safe(() => app.widgets.canvas.command('duplicate')), { size: [Math.floor((w - 12) / 3), 26], textSize: 11 }),
				new Button('Delete', safe(removeSelected), { size: [Math.floor((w - 12) / 3), 26], textSize: 11 }),
			),
		];
	}

	render() {
		const w = Math.max(160, this.width - 24);
		const rows = [];
		const selCount = app.selection?.size ?? 0;
		const n = selCount === 1 && app.selected ? app.doc.node(app.selected) : null;

		rows.push(new Row({ main: 'between', cross: 'center', size: [w, 22] },
			new Label('Inspector', { textSize: 12, color: THEME.dim }),
			new Button('×', safe(() => { app.inspectorOpen = false; app.widgets.chrome?.relayout(); }), { key: 'inspClose', size: [22, 20], textSize: 12, color: [0, 0, 0, 0] }),
		));
		rows.push(new Rect({ size: [w, 1], color: THEME.border }));

		if (selCount > 1) {
			rows.push(...this.renderMulti(w));
		} else if (!n) {
			rows.push(new Label('Nothing selected', { textSize: 13 }));
			rows.push(new Label('Select a node to inspect all settings, full file paths, and outputs.', { color: THEME.dim, textSize: 11 }));
			rows.push(new Row({ gap: 6 },
				new Button('Tidy layout', safe(() => { app.doc.checkpoint('tidy'); app.doc.autoLayout(); app.widgets.canvas.frame(); app.changed(); }), { size: [Math.floor((w - 6) / 2), 26], textSize: 11 }),
				new Button('Frame all', safe(() => app.widgets.canvas.frame()), { size: [Math.floor((w - 6) / 2), 26], textSize: 11 }),
			));
			rows.push(new Rect({ size: [w, 1], color: THEME.border }));
			rows.push(new Label('Shortcuts', { textSize: 11, color: THEME.dim }));
			for (const line of [
				'Space / Tab   Add node',
				'Ctrl+R        Run graph',
				'Ctrl+E        Add to queue',
				'Ctrl+Z / Y    Undo / Redo',
				'Ctrl+C / V    Copy / Paste',
				'Ctrl+G        Group selection',
				'Ctrl+M        Bypass / Mute',
				'Ctrl+Shift+L  Tidy layout',
				'Ctrl+I        Toggle Inspector',
				'F             Frame all',
			]) {
				rows.push(new Label(line, { textSize: 10, color: THEME.dim }));
			}
		} else {
			const def = defOf(n.type);
			const accent = categoryAccent(def);
			rows.push(new Row({ gap: 8, cross: 'center' },
				new Rect({ size: [8, 8], radius: 4, color: accent }),
				new Label(def.title, { textSize: 15 }),
			));
			rows.push(new Label(`${n.id} · ${n.type}`, { color: THEME.dim, textSize: 11 }));
			for (const line of wrap(def.description ?? '', w, 11)) rows.push(new Label(line, { color: THEME.dim, textSize: 11 }));
			if (app.nodeState[n.id] === 'error' && app.statusError) {
				for (const line of wrap(app.status, w, 11)) rows.push(new Label(line, { color: THEME.error, textSize: 11 }));
			}
			const q3 = Math.floor((w - 12) / 3);
			rows.push(new Row({ gap: 6 },
				new Button(n.collapsed ? 'Expand' : 'Collapse', safe(() => { app.doc.checkpoint('collapse'); app.doc.toggleCollapse(n.id); app.changed(); }), { key: `inspCol:${n.id}`, size: [q3, 24], textSize: 11 }),
				new Button(n.muted ? 'Unmute' : 'Bypass', safe(() => { app.doc.checkpoint('mute'); app.doc.toggleMute([n.id]); app.changed(); }), { key: `inspMute:${n.id}`, size: [q3, 24], textSize: 11, ...(n.muted ? { color: THEME.warning } : {}) }),
				new Button('Run here', safe(() => run([n.id])), { key: `inspRun:${n.id}`, size: [q3, 24], textSize: 11, color: THEME.accent }),
			));
			rows.push(new Rect({ size: [w, 1], color: THEME.border }));

			for (const input of def.inputs) {
				const wires = app.doc.wires(n.id, input.name);
				const tag = (input.kind && input.type !== 'ENUM' ? `${input.type}(${input.kind})` : input.type) + (input.many ? ' (many)' : '');
				rows.push(new Row({ gap: 6, cross: 'center' },
					new Rect({ size: [7, 7], radius: input.many ? 1 : 3.5, color: typeColor(input.type) }),
					new Label(input.name, { textSize: 11 }),
					new Label(tag, { color: THEME.dim, textSize: 10 }),
				));
				if (wires.length > 0) {
					for (const wire of wires) {
						rows.push(new Row({ gap: 6, cross: 'center' },
							new Label(`← ${wire.node}.${wire.port}`, { color: THEME.dim, textSize: 11 }),
							new Button('Unwire', safe(() => { app.doc.checkpoint('disconnect'); app.doc.disconnect(n.id, input.name, wire); app.changed(); }), { key: `unwire:${n.id}:${input.name}:${wire.node}.${wire.port}`, size: [52, 20], textSize: 10 }),
						));
					}
				} else if (isSetting(input)) {
					rows.push(this.field(n, input, w));
				} else {
					rows.push(new Label(input.optional ? 'optional · not wired' : 'needs a wire', {
						color: input.optional ? THEME.dim : THEME.error, textSize: 10,
					}));
				}
			}

			const img = app.images[n.id];
			if (img) {
				const h = Math.round(w * img.height / Math.max(img.width, 1));
				rows.push(new Rect({ size: [w, 1], color: THEME.border }));
				rows.push(new Label(`${img.width} × ${img.height}`, { color: THEME.dim, textSize: 11 }));
				rows.push(new Drawing({
					key: `preview:${n.id}`,
					size: [w, h],
					ops: [{ op: 'image', at: [0, 0], size: [w, h], texture: img.tex, radius: 6 }],
					onClick: safe(() => openLightbox(n.id)),
				}));
				rows.push(new Row({ gap: 6 },
					new Button('Open Lightbox', safe(() => openLightbox(n.id)), { key: `inspLb:${n.id}`, size: [Math.floor((w - 6) / 2), 26], textSize: 11 }),
					new Button('Use as input', safe(() => sendOutputToInput({
						img: img.img,
						localPath: app.nodeOutputs?.[n.id]?.localPath ?? null,
						remotePath: app.nodeOutputs?.[n.id]?.remotePath ?? null,
						nodeTitle: def.title,
					})), { key: `inspUse:${n.id}`, size: [Math.floor((w - 6) / 2), 26], textSize: 11 }),
				));
			}
			const outMeta = app.nodeOutputs?.[n.id];
			if (app.backend?.isRemote && outMeta?.remotePath) {
				rows.push(new Button('Save copy locally…', safe(() => app.widgets.dialogs.openDownload(outMeta.remotePath)), { key: `saveCopy:${n.id}`, size: [w, 26], textSize: 11 }));
			}
			rows.push(new Row({ gap: 6 },
				new Button('Duplicate', safe(() => { app.doc.checkpoint('duplicate'); const c = app.doc.duplicate(n.id); if (c) app.select(c.id); app.changed(); }), { size: [Math.floor((w - 6) / 2), 26], textSize: 11 }),
				new Button('Delete', safe(removeSelected), { size: [Math.floor((w - 6) / 2), 26], textSize: 11 }),
			));
		}

		return new Scroll({ key: 'inspectorScroll', size: [this.width, this.height] },
			new Padding({ insets: 12 }, new Column({ gap: 7 }, ...rows)));
	}
}

export function removeSelected() {
	app.widgets.canvas.deleteSelection();
}

// ---------------------------------------------------------------------------
// Quiet 24px footer bar

export class StatusBar extends three.Widget {
	constructor() {
		super();
		this.width = 800;
	}

	render() {
		const nodes = app.doc.nodes.length;
		const wires = app.doc.nodes.reduce((sum, n) => {
			for (const inp of defOf(n.type).inputs) sum += app.doc.wires(n.id, inp.name).length;
			return sum;
		}, 0);
		const rightParts = [`${nodes} nodes · ${wires} wires`];
		if (app.backend?.gpuName) rightParts.push(app.backend.gpuName);
		return new Stack({ size: [this.width, FOOTER_H] },
			new Rect({ color: THEME.rail, solid: true }),
			new Anchored({ h: 'start', v: 'start' }, new Rect({ size: [this.width, 1], color: THEME.border })),
			new Anchored({ h: 'start', v: 'center', margin: [10, 0] },
				new Label(app.status.slice(0, 140), { color: app.statusError ? THEME.error : THEME.dim, textSize: 11 })),
			new Anchored({ h: 'end', v: 'center', margin: [10, 0] },
				new Label(rightParts.join(' · '), { color: THEME.dim, textSize: 11 })),
		);
	}
}

// ---------------------------------------------------------------------------
// Menu bar and Studio v2 Chrome

function templates() {
	return app.backend?.templates ?? [];
}

function menuSpec() {
	return [
		{ title: 'File', items: ['New', 'Open…', 'Save', 'Save as…', '-', 'Quit'] },
		{ title: 'Edit', items: ['Undo', 'Redo', '-', 'Copy', 'Cut', 'Paste', 'Duplicate', 'Delete', '-', 'Select all'] },
		{ title: 'Graph', items: ['Tidy layout', 'Frame all', 'Group selection', 'Bypass / Mute', 'Toggle Inspector', '-', 'Toggle Minimap', 'Toggle Grid snap'] },
		{ title: 'Templates', items: templates().length ? templates().map((t) => `${t.plugin ? `${t.plugin}: ` : ''}${t.title || t.name}`) : ['(no templates — install a plugin)'] },
		{ title: 'Run', items: ['Run', 'Cancel', '-', 'Add to queue', 'Run queue', 'Stop queue after this item', '-', 'Free memory'] },
		{ title: 'View', items: app.backend?.isRemote ? ['Nodes', 'Queue', 'History', 'Templates', '-', 'Reconnect', 'Plugins and settings…'] : ['Nodes', 'Queue', 'History', 'Templates', '-', 'Plugins and settings…'] },
	];
}

function onMenu(menu, item) {
	const spec = menuSpec()[menu];
	const label = spec && spec.items[item];
	const d = app.widgets.dialogs;
	const c = app.widgets.canvas;
	if (spec.title === 'Templates') {
		const list = templates();
		if (!list.length) return app.actions.openPlugins('browse');
		return app.actions.openTemplate(list[item]);
	}
	switch (label) {
		case 'New': return app.actions.newGraph();
		case 'Open…': d.openFile = true; return;
		case 'Save': return app.actions.save();
		case 'Save as…': d.saveAsText = app.doc.path ?? 'graphs/graph.json'; d.saveAs = true; return;
		case 'Quit': return three.quit();
		case 'Undo': return c.command('undo');
		case 'Redo': return c.command('redo');
		case 'Copy': return c.command('copy');
		case 'Cut': return c.command('cut');
		case 'Paste': return c.command('paste');
		case 'Duplicate': return c.command('duplicate');
		case 'Delete': return c.command('delete');
		case 'Select all': return c.command('selectAll');
		case 'Tidy layout': app.doc.checkpoint('tidy'); app.doc.autoLayout(); c.frame(); app.changed(); return;
		case 'Frame all': return c.frame();
		case 'Group selection': return c.createGroupFromSelection();
		case 'Bypass / Mute': app.doc.checkpoint('mute'); app.doc.toggleMute(app.selection); app.changed(); return;
		case 'Toggle Inspector': app.inspectorOpen = !app.inspectorOpen; app.widgets.chrome?.relayout(); return;
		case 'Toggle Minimap': app.showMinimap = !app.showMinimap; c.update(); return;
		case 'Toggle Grid snap': app.snapToGrid = !app.snapToGrid; c.update(); return;
		case 'Run': return run();
		case 'Cancel': return cancel();
		case 'Add to queue': return addToQueue();
		case 'Run queue': return runQueue();
		case 'Stop queue after this item': return stopQueueAfterCurrent();
		case 'Free memory': return freeMemory();
		case 'Nodes': app.drawerTab = 'nodes'; app.widgets.chrome?.relayout(); return;
		case 'Queue': app.drawerTab = 'queue'; app.widgets.chrome?.relayout(); return;
		case 'History': app.drawerTab = 'history'; app.widgets.chrome?.relayout(); return;
		case 'Templates': app.drawerTab = 'templates'; app.widgets.chrome?.relayout(); return;
		case 'Reconnect': return app.actions.reconnect();
		case 'Plugins and settings…':
			return app.actions.openPlugins('installed');
	}
}

function railIconOps(id, active, color, badge = 0) {
	const ops = [];
	if (active) {
		ops.push({ op: 'rect', at: [0, 6], size: [3, 24], radius: 1.5, color: THEME.accent });
		ops.push({ op: 'rect', at: [5, 2], size: [34, 32], radius: 7, color: THEME.active });
	}
	const cx = 22, cy = 18;
	switch (id) {
		case 'nodes':
			ops.push({ op: 'rect', at: [cx - 8, cy - 7], size: [6, 6], radius: 1.5, borderColor: color, borderWidth: 1.5 });
			ops.push({ op: 'rect', at: [cx + 2, cy - 7], size: [6, 6], radius: 1.5, borderColor: color, borderWidth: 1.5 });
			ops.push({ op: 'rect', at: [cx - 3, cy + 2], size: [6, 6], radius: 1.5, borderColor: color, borderWidth: 1.5 });
			ops.push({ op: 'line', from: [cx - 2, cy - 4], to: [cx + 2, cy - 4], thickness: 1.2, color });
			ops.push({ op: 'line', from: [cx, cy - 4], to: [cx, cy + 2], thickness: 1.2, color });
			break;
		case 'queue':
			ops.push({ op: 'line', from: [cx - 7, cy - 5], to: [cx + 7, cy - 5], thickness: 1.8, color });
			ops.push({ op: 'line', from: [cx - 7, cy], to: [cx + 7, cy], thickness: 1.8, color });
			ops.push({ op: 'line', from: [cx - 7, cy + 5], to: [cx + 3, cy + 5], thickness: 1.8, color });
			break;
		case 'history':
			ops.push({ op: 'rect', at: [cx - 8, cy - 7], size: [16, 14], radius: 2, borderColor: color, borderWidth: 1.5 });
			ops.push({ op: 'circle', center: [cx - 3, cy - 2], radius: 1.6, color });
			ops.push({ op: 'line', from: [cx - 6, cy + 4], to: [cx, cy - 1], thickness: 1.4, color });
			ops.push({ op: 'line', from: [cx, cy - 1], to: [cx + 5, cy + 4], thickness: 1.4, color });
			break;
		case 'templates':
			ops.push({ op: 'rect', at: [cx - 6, cy - 7], size: [12, 14], radius: 2, borderColor: color, borderWidth: 1.5 });
			ops.push({ op: 'line', from: [cx - 3, cy - 3], to: [cx + 3, cy - 3], thickness: 1.2, color });
			ops.push({ op: 'line', from: [cx - 3, cy + 1], to: [cx + 3, cy + 1], thickness: 1.2, color });
			break;
		case 'vram':
			ops.push({ op: 'rect', at: [cx - 7, cy - 5], size: [14, 10], radius: 2, borderColor: color, borderWidth: 1.5 });
			ops.push({ op: 'line', from: [cx - 4, cy + 5], to: [cx - 4, cy + 8], thickness: 1.4, color });
			ops.push({ op: 'line', from: [cx, cy + 5], to: [cx, cy + 8], thickness: 1.4, color });
			ops.push({ op: 'line', from: [cx + 4, cy + 5], to: [cx + 4, cy + 8], thickness: 1.4, color });
			break;
		case 'settings':
			ops.push({ op: 'circle', center: [cx, cy], radius: 6, borderColor: color, borderWidth: 1.6 });
			ops.push({ op: 'circle', center: [cx, cy], radius: 2, color });
			break;
	}
	if (badge > 0) {
		const bx = 33, by = 6;
		ops.push({ op: 'circle', center: [bx, by], radius: 7, color: THEME.accent });
		const txt = badge > 9 ? '9+' : String(badge);
		ops.push({ op: 'text', at: [bx - (txt.length > 1 ? 5.5 : 3), by - 5.5], text: txt, size: 9, color: [1, 1, 1, 1] });
	}
	return ops;
}

export class Chrome extends three.Widget {
	constructor() {
		super();
		this.size = [1280, 800];
		this.dragSplit = null;
	}

	relayout() {
		const [W, H] = this.size;
		const mid = Math.max(H - TOP_BAR_H - FOOTER_H, 100);
		const drawerW = app.drawerTab ? app.drawerW + SPLITTER_W : 0;
		const inspW = app.inspectorOpen ? app.inspectorW + SPLITTER_W : 0;
		const canvasW = Math.max(W - RAIL_W - drawerW - inspW, 120);
		const { canvas, palette, queue, history, templates, inspector, status, lightbox } = app.widgets;
		canvas.setSize([canvasW, mid]);
		if (palette) { palette.width = app.drawerW; palette.height = mid; }
		if (queue) { queue.width = app.drawerW; queue.height = mid; }
		if (history) { history.width = app.drawerW; history.height = mid; }
		if (templates) { templates.width = app.drawerW; templates.height = mid; }
		if (inspector) { inspector.width = app.inspectorW; inspector.height = mid; }
		if (status) status.width = W;
		if (lightbox) lightbox.size = [W, H];
		this.update();
	}

	resize(W, H) {
		if (this.size[0] === W && this.size[1] === H) return;
		this.size = [W, H];
		this.relayout();
	}

	splitter(key, side, mid) {
		return new Drawing({
			key,
			size: [SPLITTER_W, mid],
			ops: [{ op: 'rect', at: [1, 0], size: [1, mid], color: THEME.border }],
			onPointer: safe((e) => {
				if (e.phase === 'down' && e.button === 0) {
					this.dragSplit = { side, startX: e.x };
				} else if (e.phase === 'move' && (e.buttons & 1) && this.dragSplit?.side === side) {
					const dx = e.x - this.dragSplit.startX;
					if (side === 'left') {
						app.drawerW = Math.max(200, Math.min(420, app.drawerW + dx));
					} else {
						app.inspectorW = Math.max(240, Math.min(460, app.inspectorW - dx));
					}
					this.relayout();
				} else if (e.phase === 'up') {
					this.dragSplit = null;
				}
			}),
		});
	}

	render() {
		const [W, H] = this.size;
		const mid = Math.max(H - TOP_BAR_H - FOOTER_H, 100);
		const { canvas, palette, queue, history, templates: tplWidget, inspector, status } = app.widgets;
		const doc = app.doc;
		const docName = `${doc.path ? doc.path.split('/').pop() : 'untitled'}${doc.dirty ? ' •' : ''}`;
		const k = `${W}x${H}:${app.drawerTab || 'closed'}:${app.drawerW}:${app.inspectorOpen ? app.inspectorW : 0}`;

		const railBtn = (id, tip, onClick, { active = false, badge = 0 } = {}) => new Tooltip(tip,
			new Drawing({
				key: `rail:${id}`,
				size: [RAIL_W, 36],
				ops: railIconOps(id, active, active ? THEME.text : THEME.dim, badge),
				onClick: safe(onClick),
			}));

		const toggleTab = (id) => () => {
			app.drawerTab = app.drawerTab === id ? null : id;
			this.relayout();
		};

		const rail = new Stack({ size: [RAIL_W, mid] },
			new Rect({ color: THEME.rail, solid: true }),
			new Anchored({ h: 'end', v: 'start' }, new Rect({ size: [1, mid], color: THEME.border })),
			new Column({ size: [RAIL_W, mid], main: 'between' },
				new Padding({ insets: [8, 0, 0, 0] },
					new Column({ gap: 4 },
						railBtn('nodes', 'Nodes', toggleTab('nodes'), { active: app.drawerTab === 'nodes' }),
						railBtn('queue', 'Queue', toggleTab('queue'), { active: app.drawerTab === 'queue', badge: app.queue.length }),
						railBtn('history', 'Output history', toggleTab('history'), { active: app.drawerTab === 'history', badge: app.history.length }),
						railBtn('templates', 'Templates', toggleTab('templates'), { active: app.drawerTab === 'templates' }),
					)),
				new Padding({ insets: [0, 0, 8, 0] },
					new Column({ gap: 4 },
						railBtn('vram', 'Free cached models / VRAM', () => freeMemory()),
						railBtn('settings', 'Plugins and settings…', () => app.actions.openPlugins('installed')),
					)),
			),
		);

		let drawerContent = null;
		if (app.drawerTab === 'queue') drawerContent = queue;
		else if (app.drawerTab === 'history') drawerContent = history;
		else if (app.drawerTab === 'templates') drawerContent = tplWidget;
		else if (app.drawerTab === 'nodes') drawerContent = palette;

		const topBar = new Stack({ size: [W, TOP_BAR_H] },
			new MenuBar(menuSpec(), safe(onMenu), { key: 'menuBar', size: [W, TOP_BAR_H] }),
			new Anchored({ h: 'center', v: 'center' },
				new Label(docName, { textSize: 12, color: doc.dirty ? THEME.text : THEME.dim })),
			new Anchored({ h: 'end', v: 'center', margin: [10, 0] },
				new Row({ gap: 8, cross: 'center' },
					app.backend?.isRemote
						? new Row({ gap: 6, cross: 'center' },
							new Rect({ size: [7, 7], radius: 3.5, color: app.backend.connected ? THEME.running : THEME.error }),
							new Label(app.backend.label, { color: app.backend.connected ? THEME.running : THEME.error, textSize: 11 }),
							...(!app.backend.connected ? [new Button('Reconnect', safe(() => app.actions.reconnect()), { key: 'reconnectBtn', size: [72, 22], textSize: 11 })] : []),
						)
						: new Label('Local', { color: THEME.dim, textSize: 11 }),
					new Button('Inspector', safe(() => { app.inspectorOpen = !app.inspectorOpen; this.relayout(); }), {
						key: 'topInspectorBtn',
						size: [68, 22],
						textSize: 11,
						...(app.inspectorOpen ? { color: THEME.accent } : { color: THEME.control }),
					}),
				)),
		);

		const midRow = new Row({},
			rail,
			...(drawerContent ? [
				new Stack({ key: `left:${k}`, size: [app.drawerW, mid] }, new Rect({ color: THEME.panel, solid: true }), drawerContent),
				this.splitter('splitLeft', 'left', mid),
			] : []),
			canvas,
			...(app.inspectorOpen ? [
				this.splitter('splitRight', 'right', mid),
				new Stack({ key: `right:${k}`, size: [app.inspectorW, mid] }, new Rect({ color: THEME.panel, solid: true }), inspector),
			] : []),
		);

		return new Column({ key: `layout:${k}` },
			topBar,
			midRow,
			status,
		);
	}
}

// ---------------------------------------------------------------------------
// Dialogs

const MODEL_MASK = ['*.gguf', '*.safetensors'];
const IMAGE_MASK = ['*.png', '*.jpg', '*.jpeg'];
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
		this.pluginsTab = 'installed';
		this.settingsText = '';
		this.settingsMatrixCores = true;
		this.settingsRegistry = '';
		this.settingsModelDir = '';
		this.registryFilter = '';
		this.registryPlugins = [];
		this.registryBaseUrl = '';
		this.registryResolvedUrl = '';
		this.registryCoreVersion = 1;
		this.registryLoading = false;
		this.registryError = '';
		this.registryBusy = '';
		this.pick = null;
		this.pickDir = '';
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
		this.renameGroupOpen = false;
		this.renameGroupId = null;
		this.renameGroupText = '';
	}

	openRenameGroup(g) {
		this.renameGroupId = g.id;
		this.renameGroupText = g.title;
		this.renameGroupOpen = true;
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

	async loadRegistry(urlOverride = '') {
		if (!app.backend?.fetchRegistry) return;
		this.registryLoading = true;
		this.registryError = '';
		this.update();
		try {
			const reg = await app.backend.fetchRegistry(urlOverride || this.settingsRegistry.trim());
			this.registryPlugins = Array.isArray(reg.plugins) ? reg.plugins : [];
			this.registryBaseUrl = reg.baseUrl || '';
			this.registryResolvedUrl = reg.url || '';
			this.registryCoreVersion = reg.coreVersion ?? 1;
		} catch (e) {
			this.registryError = e.message || String(e);
		} finally {
			this.registryLoading = false;
			this.update();
		}
	}

	async installEntry(entry) {
		const id = entry.id || entry.name;
		this.registryBusy = `Installing ${id}…`;
		this.registryError = '';
		this.update();
		try {
			const res = await app.backend.installPlugin(entry, {
				baseUrl: this.registryBaseUrl,
				registryUrl: this.registryResolvedUrl,
				onProgress: ({ step, total }) => {
					this.registryBusy = `Installing ${id} (${step}/${total})…`;
					this.update();
				},
			});
			app.actions.applyPluginUpdate(res);
			const note = res.needsRestart ? ' (restart to reload updated code)' : '';
			app.say(`installed ${id} v${entry.version || ''}${note}`);
		} catch (e) {
			this.registryError = e.message || String(e);
			app.say(`could not install ${id}: ${this.registryError}`, true);
		} finally {
			this.registryBusy = '';
			this.update();
		}
	}

	async removePlugin(name) {
		this.registryBusy = `Removing ${name}…`;
		this.registryError = '';
		this.update();
		try {
			const res = await app.backend.uninstallPlugin(name);
			app.actions.applyPluginUpdate(res);
			app.say(`removed plugin ${name}`);
		} catch (e) {
			this.registryError = e.message || String(e);
			app.say(`could not remove ${name}: ${this.registryError}`, true);
		} finally {
			this.registryBusy = '';
			this.update();
		}
	}

	renderPluginsBody() {
		const W = 576;
		const tabBtn = (id, label) => new Button(label, safe(() => {
			this.pluginsTab = id;
			if (id === 'browse' && this.registryPlugins.length === 0 && !this.registryLoading) this.loadRegistry();
			this.update();
		}), {
			key: `pluginTab:${id}`,
			size: [Math.floor((W - 12) / 3), 26],
			textSize: 11,
			color: this.pluginsTab === id ? THEME.accent : THEME.control,
		});

		const tplCount = new Map();
		for (const t of app.backend?.templates ?? []) {
			tplCount.set(t.plugin, (tplCount.get(t.plugin) ?? 0) + 1);
		}
		const regMap = new Map(this.registryPlugins.map((e) => [e.id || e.name, e]));

		let content;
		if (this.pluginsTab === 'browse') {
			const q = this.registryFilter.trim().toLowerCase();
			const installedMap = new Map(app.plugins.map((p) => [p.name, p]));
			const rows = this.registryPlugins
				.filter((e) => !q || `${e.id || e.name} ${e.description || ''}`.toLowerCase().includes(q))
				.map((e) => {
					const id = e.id || e.name;
					const cur = installedMap.get(id);
					const tooNew = (e.requires_core ?? 0) > this.registryCoreVersion;
					const sameVer = cur && cur.version === e.version;
					const models = Array.isArray(e.models) ? e.models : [];
					const tpls = Array.isArray(e.templates) ? e.templates : [];
					const modelSummary = models.length
						? `Models: ${models.map((m) => `${m.name}${m.size ? ` (${m.size})` : ''}`).join(', ')}`
						: '';
					const tplSummary = tpls.length ? `Templates: ${tpls.map((t) => t.title || t.file).join(', ')}` : '';
					let action;
					if (tooNew) action = new Label(`needs core v${e.requires_core}`, { textSize: 10, color: THEME.error });
					else if (cur?.linked) action = new Label('linked (dev)', { textSize: 10, color: THEME.dim });
					else if (sameVer) action = new Label('installed', { textSize: 10, color: THEME.running });
					else if (this.registryBusy) action = new Label('busy…', { textSize: 10, color: THEME.dim });
					else action = new Button(cur ? 'Update' : 'Install', safe(() => this.installEntry(e)), {
						key: `regInstall:${id}`,
						size: [74, 24],
						textSize: 11,
						color: THEME.accent,
					});
					return new Column({ gap: 3 },
						new Row({ gap: 8, main: 'between', cross: 'center', size: [W - 16, 24] },
							new Row({ gap: 8, cross: 'center' },
								new Label(id, { textSize: 12 }),
								new Label(e.version ? `v${e.version}` : '', { textSize: 10, color: THEME.dim }),
							),
							action,
						),
						...wrap(e.description || '', W - 24, 10).map((line) => new Label(line, { textSize: 10, color: THEME.dim })),
						...wrap(tplSummary, W - 24, 10).map((line) => new Label(line, { textSize: 10, color: THEME.text })),
						...wrap(modelSummary, W - 24, 10).map((line) => new Label(line, { textSize: 10, color: THEME.dim })),
						new Rect({ size: [W - 16, 1], color: THEME.border }),
					);
				});

			content = new Column({ gap: 8 },
				new Row({ gap: 6, cross: 'center' },
					new TextField({
						key: 'regUrlInput',
						text: this.settingsRegistry,
						placeholder: DEFAULT_REGISTRY_URL,
						size: [W - 84, 0],
						textSize: 11,
						onChange: (t) => { this.settingsRegistry = t; },
					}),
					new Button(this.registryLoading ? '…' : 'Refresh', safe(() => this.loadRegistry()), {
						key: 'regRefreshBtn', size: [78, 24], textSize: 11,
					}),
				),
				new TextField({
					key: 'regFilterInput',
					text: this.registryFilter,
					placeholder: 'Filter available plugins…',
					size: [W, 0],
					textSize: 11,
					onChange: safe((t) => { this.registryFilter = t; }),
				}),
				...(this.registryBusy ? [new Label(this.registryBusy, { textSize: 11, color: THEME.running })] : []),
				...(this.registryError ? [new Label(this.registryError, { textSize: 11, color: THEME.error })] : []),
				...(this.registryLoading ? [new Label('Fetching registry…', { textSize: 11, color: THEME.dim })] : []),
				new Scroll({ key: 'regScroll', size: [W, 260] },
					new Column({ gap: 8 }, ...(rows.length ? rows : [new Label(this.registryLoading ? '' : 'No plugins found in registry.', { textSize: 11, color: THEME.dim })]))),
			);
		} else if (this.pluginsTab === 'settings') {
			content = new Column({ gap: 8 },
				new Label('Plugin registry URL', { color: THEME.dim, textSize: 11 }),
				new TextField({
					key: 'settingsRegistryField',
					text: this.settingsRegistry,
					placeholder: DEFAULT_REGISTRY_URL,
					size: [W, 0],
					textSize: 11,
					onChange: (t) => { this.settingsRegistry = t; },
				}),
				...(!app.backend?.isRemote ? [
					new Label('Default models folder', { color: THEME.dim, textSize: 11 }),
					new TextField({
						key: 'settingsModelDirField',
						text: this.settingsModelDir,
						placeholder: '(remembers last folder picked)',
						size: [W, 0],
						textSize: 11,
						onChange: (t) => { this.settingsModelDir = t; },
					}),
				] : []),
				new Checkbox('Use matrix cores', !!this.settingsMatrixCores, safe((on) => { this.settingsMatrixCores = on; this.update(); }), { key: 'matrixCores' }),
				new Label('Step preview decoder (taef1 for Z-Image; empty for none)', { color: THEME.dim, textSize: 11 }),
				new TextField({ key: 'previewVae', text: this.settingsText, size: [W, 0], textSize: 11, onChange: (t) => { this.settingsText = t; } }),
				new Row({ gap: 8 },
					new Button('Save settings', safe(async () => {
						const vae = this.settingsText.trim();
						const reg = this.settingsRegistry.trim();
						const modelDir = this.settingsModelDir.trim();
						if (app.backend?.isRemote) {
							await app.backend.saveServerSettings({
								preview_vae: vae,
								matrix_cores: !!this.settingsMatrixCores,
								plugin_registry: reg,
							});
							app.say('server settings saved');
						} else {
							app.settings.preview_vae = vae || undefined;
							app.settings.matrix_cores = !!this.settingsMatrixCores;
							app.settings.plugin_registry = reg || undefined;
							app.settings.model_dir = modelDir || undefined;
							app.saveSettings();
							app.say('settings saved');
						}
					}), { key: 'settingsSaveBtn', size: [110, 26], textSize: 11, color: THEME.accent }),
				),
			);
		} else {
			const rows = app.plugins.map((p) => {
				const tc = tplCount.get(p.name) ?? 0;
				const regEntry = regMap.get(p.name);
				const hasUpdate = regEntry && regEntry.version && regEntry.version !== p.version && !p.linked && !p.core;
				const badge = p.core ? 'core'
					: p.error ? 'failed'
						: p.linked ? 'linked'
							: p.loaded ? 'loaded'
								: p.enabled === false ? 'disabled' : '';
				return new Column({ gap: 2 },
					new Row({ gap: 8, main: 'between', cross: 'center', size: [W - 16, 24] },
						new Row({ gap: 8, cross: 'center' },
							p.core
								? new Label(p.name, { textSize: 12 })
								: new Checkbox(p.name, p.enabled !== false, safe((on) => togglePlugin(p, on)), { key: `plugin:${p.name}` }),
							new Label(p.version ? `v${p.version}` : '', { color: THEME.dim, textSize: 10 }),
							new Label(badge, { color: p.error ? THEME.error : THEME.dim, textSize: 10 }),
							...(tc > 0 ? [new Label(`${tc} tpl`, { color: THEME.dim, textSize: 10 })] : []),
						),
						new Row({ gap: 6, cross: 'center' },
							...(hasUpdate ? [new Button('Update', safe(() => this.installEntry(regEntry)), { key: `upd:${p.name}`, size: [64, 22], textSize: 10, color: THEME.accent })] : []),
							...(!p.core && !p.linked ? [new Button('Remove', safe(() => this.removePlugin(p.name)), { key: `rm:${p.name}`, size: [64, 22], textSize: 10, color: THEME.control })] : []),
						),
					),
					...wrap(p.description || '', W - 24, 10).map((line) => new Label(line, { color: THEME.dim, textSize: 10 })),
					...(p.error ? [new Label(p.error, { color: THEME.error, textSize: 10 })] : []),
				);
			});
			content = new Column({ gap: 8 },
				new Label(app.backend?.isRemote
					? `Server: ${app.backend.url} (enable/disable applies on server restart; install/remove updates live)`
					: `Plugins in ${llm.root}/plugins/ (enable/disable applies on next start; install/remove updates live)`, { color: THEME.dim, textSize: 10 }),
				...(this.registryBusy ? [new Label(this.registryBusy, { textSize: 11, color: THEME.running })] : []),
				...(this.registryError ? [new Label(this.registryError, { textSize: 11, color: THEME.error })] : []),
				new Scroll({ key: 'installedPluginsScroll', size: [W, 290] },
					new Column({ gap: 6 }, ...rows)),
			);
		}

		return new Column({ gap: 10 },
			new Row({ gap: 6 },
				tabBtn('installed', `Installed (${app.plugins.length})`),
				tabBtn('browse', 'Browse & Download'),
				tabBtn('settings', 'Settings'),
			),
			new Rect({ size: [W, 1], color: THEME.border }),
			content,
			new Row({ gap: 8 },
				new Button('Close', safe(() => { this.plugins = false; }), { key: 'pluginsCloseBtn', size: [80, 26], textSize: 11 }),
			),
		);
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
		const here = kind === 'dir' && typeof current === 'string' && llm.exists(current) ? current : dirOf(current);
		const start = here || app.settings.model_dir || globalThis.__llm.homeDir();
		this.pickDir = start;
		this.pick = { node, input: input.name, kind, start };
	}

	picker(pick) {
		const choose = (path) => {
			app.doc.checkpoint('set path');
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
				key: 'renameGroupDialog', title: 'Rename group', open: this.renameGroupOpen,
				modal: true, closeOutside: true, size: [360, 0],
				onDismiss: safe(() => { this.renameGroupOpen = false; }),
			},
				new Column({ gap: 8 },
					new TextField({ key: 'renameGroupField', text: this.renameGroupText, size: [336, 0], onChange: (t) => { this.renameGroupText = t; } }),
					new Row({ gap: 8 },
						new Button('Cancel', safe(() => { this.renameGroupOpen = false; })),
						new Button('Rename', safe(() => {
							const id = this.renameGroupId;
							const title = this.renameGroupText.trim() || 'Group';
							this.renameGroupOpen = false;
							if (!id) return;
							app.doc.checkpoint('rename group');
							app.doc.renameGroup(id, title);
							app.changed();
						})),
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
				modal: true, closeOutside: true, size: [600, 0],
				onDismiss: safe(() => { this.plugins = false; }),
			},
				this.renderPluginsBody(),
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
