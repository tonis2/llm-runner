// Studio v2 GraphCanvas: dot-grid NodeGraph with color-coded compact cards,
// collapsible nodes, backdrop groups, Undo/Redo, Copy/Cut/Paste, Mute/Bypass,
// floating top-center Run Pill, bottom-left Canvas HUD, and bottom-right Minimap.

import { image } from '/core/llm.js';
import { accepts } from '/core/graph/types.js';
import { app, run, cancel, setImage, safe } from './app.js';
import { allTypes, defOf, isSetting, isWired } from './doc.js';
import { layoutOf, noteTextHeight } from './layout.js';
import { editor, visibleCardInputs } from './fields.js';
import { addToQueue, runQueue, stopQueueAfterCurrent, queueCounts } from './queue.js';
import { openLightbox } from './lightbox.js';
import { renderCanvasHud, renderMinimap } from './minimap.js';
import {
	THEME, GROUP_PALETTE, hex, typeColor, categoryColor, nodeWidthOf,
	NODE_PAD, PROMPT_H, RAIL_W, SPLITTER_W, TOP_BAR_H,
} from './theme.js';

const {
	NodeGraph, NodeCard, PortRow, ContextMenu, Column, Row, Padding, Rect,
	Label, Drawing, Stack, Anchored, Button, Tooltip,
} = three.ui;

const IMAGE_FILE = /\.(png|jpe?g)$/i;
const GRID_SNAP = 20;

export class GraphCanvas extends three.Widget {
	constructor() {
		super();
		this.size = [800, 600];
		this.view = { pan: [0, 0], zoom: 1 };
		this.version = 0;
		this.autoFrame = true;
		this.menu = null;
	}

	setSize(size) {
		this.size = size;
		if (this.autoFrame) this.frame();
	}

	toGraph([x, y]) { const v = this.view; return [x / v.zoom + v.pan[0], y / v.zoom + v.pan[1]]; }
	toScreen([x, y]) { const v = this.view; return [(x - v.pan[0]) * v.zoom, (y - v.pan[1]) * v.zoom]; }

	center() { return this.toGraph([this.size[0] / 2 - 128, this.size[1] / 3]); }

	leftOffset() {
		return RAIL_W + (app.drawerTab ? app.drawerW + SPLITTER_W : 0);
	}

	frame() {
		const nodes = app.doc.nodes;
		const groups = app.doc.groups ?? [];
		if (nodes.length === 0 && groups.length === 0) { this.view = { pan: [0, 0], zoom: 1 }; return; }
		let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
		for (const n of nodes) {
			const lo = layoutOf(n, app.images[n.id], {
				showAdvanced: app.advancedOpen.has(n.id),
				isRemote: !!app.backend?.isRemote,
			});
			x0 = Math.min(x0, n.pos[0]); y0 = Math.min(y0, n.pos[1]);
			x1 = Math.max(x1, n.pos[0] + lo.w); y1 = Math.max(y1, n.pos[1] + lo.h);
		}
		for (const g of groups) {
			x0 = Math.min(x0, g.pos[0]); y0 = Math.min(y0, g.pos[1]);
			x1 = Math.max(x1, g.pos[0] + g.size[0]); y1 = Math.max(y1, g.pos[1] + g.size[1]);
		}
		const pad = 64;
		const zoom = Math.min(1.15, Math.max(0.25, Math.min(this.size[0] / (x1 - x0 + 2 * pad), this.size[1] / (y1 - y0 + 2 * pad))));
		this.view = {
			zoom,
			pan: [(x0 + x1) / 2 - this.size[0] / 2 / zoom, (y0 + y1) / 2 - this.size[1] / 2 / zoom - 18 / zoom],
		};
		this.version++;
		this.update();
	}

	zoomBy(factor) {
		const cx = this.size[0] / 2;
		const cy = this.size[1] / 2;
		const anchor = this.toGraph([cx, cy]);
		const zoom = Math.min(3, Math.max(0.2, this.view.zoom * factor));
		this.autoFrame = false;
		this.view = { zoom, pan: [anchor[0] - cx / zoom, anchor[1] - cy / zoom] };
		this.version++;
		this.update();
	}

	resetZoom() {
		const cx = this.size[0] / 2;
		const cy = this.size[1] / 2;
		const anchor = this.toGraph([cx, cy]);
		this.autoFrame = false;
		this.view = { zoom: 1, pan: [anchor[0] - cx, anchor[1] - cy] };
		this.version++;
		this.update();
	}

	model() {
		const doc = app.doc;
		const index = new Map(doc.nodes.map((n, i) => [n.id, i]));
		const nodes = [];
		const ports = [];
		const info = [];
		const portOf = new Map();
		const p = app.progress;
		const selection = app.selection ?? new Set();

		doc.nodes.forEach((n, i) => {
			const def = defOf(n.type);
			const isNote = n.type === 'core.note';
			const state = app.nodeState[n.id];
			const timing = app.nodeTiming?.[n.id];
			const tag = isNote ? ''
				: n.muted ? 'muted'
					: state === 'cached' ? 'cached'
						: typeof timing === 'number' ? `${(timing / 1000).toFixed(1)}s`
							: n.id;
			nodes.push({
				pos: n.pos,
				width: nodeWidthOf(def),
				title: isNote ? (n.params?.title || def.title) : def.title,
				tag,
				header: categoryColor(def),
				selected: selection.has(n.id),
				running: state === 'running',
				error: state === 'error',
				muted: !!n.muted,
				collapsed: !!n.collapsed,
				progress: state === 'running' && p && p.node === n.id && p.total ? p.step / p.total : 0,
			});
			if (isNote) return;
			const isRemote = !!app.backend?.isRemote;
			const visibleSet = new Set(visibleCardInputs(n, def, app.advancedOpen.has(n.id), isRemote).shown.map((x) => x.name));
			for (const input of def.inputs) {
				const wired = isWired(n.params[input.name]);
				const setting = isSetting(input);
				if (setting && !wired && !visibleSet.has(input.name)) continue;
				portOf.set(`${n.id}<${input.name}`, ports.length);
				info.push({ node: n.id, input: input.name, type: input.type });
				ports.push({
					node: i,
					label: input.name + (input.optional || setting ? '' : ' *'),
					color: typeColor(input.type),
					square: !!input.many,
					hollow: setting && !wired,
				});
			}
			for (const output of def.outputs) {
				portOf.set(`${n.id}>${output.name}`, ports.length);
				info.push({ node: n.id, output: output.name, type: output.type });
				ports.push({
					node: i,
					output: true,
					label: output.kind ? `${output.name} (${output.kind})` : output.name,
					color: typeColor(output.type),
				});
			}
		});

		const wires = [];
		const wireInfo = [];
		const chosen = app.selectedWire;
		for (const n of doc.nodes) {
			for (const input of defOf(n.type).inputs) {
				for (const w of doc.wires(n.id, input.name)) {
					const from = portOf.get(`${w.node}>${w.port}`);
					const to = portOf.get(`${n.id}<${input.name}`);
					if (from === undefined || to === undefined) continue;
					const selected = !!chosen && chosen.node === n.id && chosen.input === input.name
						&& chosen.src.node === w.node && chosen.src.port === w.port;
					wires.push({ from, to, selected });
					wireInfo.push({ node: n.id, input: input.name, src: w });
				}
			}
		}

		const groups = (doc.groups ?? []).map((g) => ({
			pos: g.pos,
			size: g.size,
			title: g.title,
			color: g.color,
			selected: app.selectedGroup === g.id,
		}));
		return { nodes, ports, wires, groups, info, portOf, wireInfo, index };
	}

	body(n, portOf) {
		const def = defOf(n.type);
		const inner = nodeWidthOf(def) - 2 * NODE_PAD;
		if (n.type === 'core.note') {
			const textInput = (def.inputs ?? []).find((i) => i.name === 'text');
			if (!textInput) return null;
			return editor(n, textInput, {
				key: `field:${n.id}:text`,
				width: inner,
				height: noteTextHeight(n),
				textSize: 11,
				compact: true,
			});
		}
		const isRemote = !!app.backend?.isRemote;
		const expanded = app.advancedOpen.has(n.id);
		const { shown } = visibleCardInputs(n, def, expanded, isRemote);
		const defaultHidden = visibleCardInputs(n, def, false, isRemote).hiddenCount;
		const rows = [];

		for (const input of shown) {
			const field = editor(n, input, {
				key: `field:${n.id}:${input.name}`,
				width: inner,
				height: input.multiline ? PROMPT_H : 0,
				textSize: 12,
				compact: true,
			});
			rows.push(new PortRow(portOf.get(`${n.id}<${input.name}`), field));
		}

		if (defaultHidden > 0) {
			const label = expanded ? '▾ Less settings' : `▸ ${defaultHidden} more`;
			rows.push(new Button(label, safe(() => {
				if (app.advancedOpen.has(n.id)) app.advancedOpen.delete(n.id);
				else app.advancedOpen.add(n.id);
				app.changed();
			}), {
				key: `more:${n.id}`,
				size: [inner, 20],
				textSize: 10,
				color: [0, 0, 0, 0],
				textColor: THEME.dim,
			}));
		}

		const img = app.images[n.id];
		if (img) {
			const h = Math.min(Math.round(inner * img.height / Math.max(img.width, 1)), 220);
			rows.push(new Tooltip('Click to inspect in Lightbox',
				new Drawing({
					key: `thumb:${n.id}`,
					size: [inner, h],
					ops: [{ op: 'image', at: [0, 0], size: [inner, h], texture: img.tex, radius: 5 }],
					onClick: safe(() => openLightbox(n.id)),
				})));
		}
		return rows.length ? new Column({ gap: 5 }, ...rows) : null;
	}

	floatingRunPill() {
		const p = app.progress;
		const q = queueCounts();
		const frac = p && p.total ? p.step / p.total : app.running ? 0.05 : 0;
		const barW = 140;
		const label = p && p.total ? `${p.node} · ${p.step}/${p.total}` : (p?.node ? `${p.node}…` : 'running…');
		return new Anchored({ h: 'center', v: 'start', margin: [0, 12] },
			new Stack({ wrap: true },
				new Rect({ color: THEME.pill, radius: 10, borderColor: THEME.border, borderWidth: 1, solid: true }),
				new Padding({ insets: [6, 8, 6, 8] },
					app.running
						? new Row({ gap: 8, cross: 'center' },
							new Column({ gap: 3 },
								new Label(label, { textSize: 11, color: THEME.text }),
								new Drawing({
									key: 'runProgress',
									size: [barW, 5],
									ops: [
										{ op: 'rect', at: [0, 0], size: [barW, 5], radius: 2.5, color: THEME.body },
										{ op: 'rect', at: [0, 0], size: [Math.max(4, barW * frac), 5], radius: 2.5, color: THEME.running },
									],
								}),
							),
							new Button('Cancel', safe(cancel), { key: 'runButton', size: [58, 26], textSize: 11, color: hex(0x471c22) }),
							...(app.queueRunning ? [
								new Button(app.queueStopAfter ? 'Stopping…' : 'Stop Q', safe(stopQueueAfterCurrent), { key: 'queueRunButton', size: [66, 26], textSize: 11 }),
							] : []),
						)
						: new Row({ gap: 6, cross: 'center' },
							new Tooltip('Run graph (Ctrl+R)',
								new Button('▶ Run', safe(() => run()), { key: 'runButton', size: [74, 28], textSize: 12, color: THEME.accent })),
							new Tooltip('Add snapshot to queue (Ctrl+E)',
								new Button('+ Queue', safe(addToQueue), { key: 'queueAddButton', size: [68, 28], textSize: 11 })),
							new Tooltip('Run queued items sequentially',
								new Button(`Run Q (${q.runnable})`, safe(runQueue), { key: 'queueRunButton', size: [78, 28], textSize: 11 })),
						),
				),
			));
	}

	render() {
		const m = this.model();
		this.current = m;
		const doc = app.doc;
		const cards = doc.nodes.map((n, i) => new NodeCard(i, this.body(n, m.portOf)));
		const children = [
			new NodeGraph({
				key: 'graph',
				size: this.size,
				nodes: m.nodes,
				ports: m.ports,
				wires: m.wires,
				groups: m.groups,
				view: this.view,
				dots: true,
				radii: THEME.nodeRadius,
				planeColor: THEME.canvas,
				gridColor: THEME.grid,
				cardColor: THEME.node,
				headerColor: THEME.nodeHeader,
				cardBorder: THEME.nodeBorder,
				textColor: THEME.text,
				accent: THEME.accent,
				onView: (pan, zoom) => { this.autoFrame = false; this.view = { pan, zoom }; },
				onSelect: (node, mode) => this.selectNodes(node >= 0 ? [doc.nodes[node]?.id] : [], mode),
				onBox: (nodes, mode) => this.selectNodes(nodes.map((i) => doc.nodes[i]?.id), mode),
				onMove: (dx, dy, done) => this.moveSelection(dx, dy, done),
				canConnect: (from, to) => this.canConnect(from, to),
				onConnect: (from, to) => this.connect(from, to),
				onDisconnect: (wire) => this.disconnect(wire),
				onWireSelect: (wire) => this.selectWire(wire),
				onWireDropped: (port, plane, screen) => this.openAddMenu(screen, plane, port),
				onContext: (target, index, plane, screen) => this.context(target, index, plane, screen),
				onCommand: (name) => this.command(name),
				onAddRequest: (plane, screen) => this.openAddMenu(screen, plane),
				onCollapse: (ni) => this.toggleCollapse(ni),
				onGroupMove: (gi, dx, dy, resize, done) => this.moveGroup(gi, dx, dy, resize, done),
				onGroupSelect: (gi) => this.selectGroup(gi),
			}, ...cards),
		];
		if (doc.nodes.length === 0 && doc.groups.length === 0) {
			const hasTemplates = (app.backend?.templates?.length ?? 0) > 0;
			children.push(new Anchored({ h: 'center', v: 'center' },
				new Column({ gap: 10, cross: 'center' },
					new Label('Empty canvas', { textSize: 15, color: THEME.text }),
					new Label('Press Space, right-click to add a node, or start from a plugin template.', { textSize: 12, color: THEME.dim }),
					new Row({ gap: 8 },
						...(hasTemplates ? [
							new Button('Open Templates', safe(() => {
								app.drawerTab = 'templates';
								app.widgets.chrome?.relayout();
							}), { key: 'emptyOpenTemplates', size: [126, 28], textSize: 12, color: THEME.accent }),
						] : []),
						new Button('Install Plugins…', safe(() => app.actions.openPlugins?.('browse')), {
							key: 'emptyInstallPlugins',
							size: [126, 28],
							textSize: 12,
							...(hasTemplates ? { color: THEME.control } : { color: THEME.accent }),
						}),
					),
				)));
		}
		children.push(this.floatingRunPill());
		children.push(renderCanvasHud({
			zoom: this.view.zoom,
			snapToGrid: app.snapToGrid,
			showMinimap: app.showMinimap,
			inspectorOpen: app.inspectorOpen,
			onZoomOut: safe(() => this.zoomBy(1 / 1.2)),
			onZoomReset: safe(() => this.resetZoom()),
			onZoomIn: safe(() => this.zoomBy(1.2)),
			onFit: safe(() => this.frame()),
			onTidy: safe(() => { app.doc.checkpoint('tidy'); app.doc.autoLayout(); this.frame(); app.changed(); app.say('tidied layout'); }),
			onToggleSnap: safe(() => { app.snapToGrid = !app.snapToGrid; app.say(`grid snap ${app.snapToGrid ? 'on' : 'off'}`); this.update(); }),
			onToggleMap: safe(() => { app.showMinimap = !app.showMinimap; this.update(); }),
			onToggleInspector: safe(() => { app.inspectorOpen = !app.inspectorOpen; app.widgets.chrome?.relayout(); }),
		}));
		if (app.showMinimap) {
			children.push(renderMinimap({
				doc,
				canvas: this,
				nodeState: app.nodeState,
				selection: app.selection,
				isRemote: !!app.backend?.isRemote,
				advancedOpen: app.advancedOpen,
			}));
		}
		const menu = this.menu;
		children.push(new ContextMenu({
			key: 'graphMenu',
			items: menu ? menu.items : [],
			open: !!menu,
			at: menu ? menu.at : [0, 0],
			searchable: !!menu && menu.kind === 'add',
			placeholder: 'Add a node…',
			onChoose: (i) => this.choose(i),
			onDismiss: () => { this.menu = null; },
		}));
		return new Stack({ size: this.size }, ...children);
	}

	selectNodes(ids, mode) {
		const selection = new Set(mode === 'replace' ? [] : app.selection ?? []);
		for (const id of ids) {
			if (!id) continue;
			if (mode === 'toggle' && selection.has(id)) selection.delete(id);
			else selection.add(id);
		}
		app.selectedWire = null;
		app.selectedGroup = null;
		app.selection = selection;
		const last = ids.filter(Boolean).at(-1);
		app.selected = last && selection.has(last) ? last : (selection.values().next().value ?? null);
		app.refresh();
	}

	selectGroup(gi) {
		const g = app.doc.groups[gi];
		if (!g) return;
		app.selectedGroup = g.id;
		app.selectedWire = null;
		app.selection = new Set();
		app.selected = null;
		app.refresh();
	}

	moveSelection(dx, dy, done) {
		if (!done) app.doc.beginDrag();
		const selection = app.selection ?? new Set();
		const snap = app.snapToGrid && done ? GRID_SNAP : 0;
		for (const n of app.doc.nodes) {
			if (!selection.has(n.id)) continue;
			let nx = n.pos[0] + dx;
			let ny = n.pos[1] + dy;
			if (snap > 0) {
				nx = Math.round(nx / snap) * snap;
				ny = Math.round(ny / snap) * snap;
			} else if (done) {
				nx = Math.round(nx);
				ny = Math.round(ny);
			}
			n.pos = [nx, ny];
		}
		app.doc.dirty = true;
		if (done) app.doc.endDrag('move');
		this.version++;
	}

	moveGroup(gi, dx, dy, resize, done) {
		const g = app.doc.groups[gi];
		if (!g) return;
		if (!done) app.doc.beginDrag();
		if (resize) app.doc.resizeGroup(g.id, dx, dy, done);
		else app.doc.moveGroup(g.id, dx, dy, true, done, app.snapToGrid ? GRID_SNAP : 0);
		if (done) app.doc.endDrag(resize ? 'resize group' : 'move group');
		this.version++;
	}

	toggleCollapse(ni) {
		const n = app.doc.nodes[ni];
		if (!n) return;
		app.doc.checkpoint('collapse');
		app.doc.toggleCollapse(n.id);
		app.changed();
	}

	canConnect(from, to) {
		const m = this.current;
		const a = m?.info[from], b = m?.info[to];
		return !!a && !!b && a.node !== b.node && accepts(b.type, a.type);
	}

	connect(from, to) {
		const m = this.current;
		const a = m.info[from], b = m.info[to];
		app.doc.checkpoint('connect');
		const problem = app.doc.connect(a.node, a.output, b.node, b.input);
		if (problem) app.say(problem, true);
		app.changed();
	}

	disconnect(wire) {
		const w = this.current.wireInfo[wire];
		if (!w) return;
		app.doc.checkpoint('disconnect');
		app.doc.disconnect(w.node, w.input, w.src);
		app.selectedWire = null;
		app.changed();
	}

	selectWire(wire) {
		const w = this.current.wireInfo[wire];
		app.selectedWire = w ? { node: w.node, input: w.input, src: w.src } : null;
		app.selectedGroup = null;
		this.version++;
	}

	createGroupFromSelection() {
		app.doc.checkpoint('group');
		const g = app.doc.addGroupAround(app.selection, 'Group', GROUP_PALETTE[0].color, this.center());
		app.selectedGroup = g.id;
		app.say(`created ${g.title}`);
		app.refresh();
		return g;
	}

	command(name) {
		switch (name) {
			case 'undo':
				if (app.doc.undo()) { app.selected = null; app.selection = new Set(); app.say('undone'); app.refresh(); }
				return;
			case 'redo':
				if (app.doc.redo()) { app.selected = null; app.selection = new Set(); app.say('redone'); app.refresh(); }
				return;
			case 'copy':
				if ((app.selection?.size ?? 0) > 0) {
					app.clipboard = app.doc.serializeNodes(app.selection);
					app.say(`copied ${app.clipboard.nodes.length} node(s)`);
				}
				return;
			case 'cut':
				if ((app.selection?.size ?? 0) > 0) {
					app.clipboard = app.doc.serializeNodes(app.selection);
					this.deleteSelection();
				}
				return;
			case 'paste':
				if (app.clipboard?.nodes?.length) {
					app.doc.checkpoint('paste');
					const ids = app.doc.pasteClip(app.clipboard, [36, 36]);
					this.selectNodes(ids, 'replace');
					app.say(`pasted ${ids.length} node(s)`);
					app.changed();
				}
				return;
			case 'delete': return this.deleteSelection();
			case 'duplicate': {
				if ((app.selection?.size ?? 0) === 0) return;
				app.doc.checkpoint('duplicate');
				const copies = [...app.selection].map((id) => app.doc.duplicate(id)).filter(Boolean);
				if (copies.length) this.selectNodes(copies.map((c) => c.id), 'replace');
				return app.changed();
			}
			case 'selectAll': return this.selectNodes(app.doc.nodes.map((n) => n.id), 'replace');
		}
	}

	deleteSelection() {
		if (app.running) return;
		if (app.selectedGroup) {
			app.doc.checkpoint('delete group');
			app.doc.removeGroup(app.selectedGroup);
			app.selectedGroup = null;
			return app.refresh();
		}
		const w = app.selectedWire;
		if (w) {
			app.doc.checkpoint('disconnect');
			app.doc.disconnect(w.node, w.input, w.src);
			app.selectedWire = null;
			return app.changed();
		}
		if ((app.selection?.size ?? 0) === 0) return;
		app.doc.checkpoint('delete');
		for (const id of app.selection) {
			app.doc.remove(id);
			if (app.images[id]) {
				three.ui.freeTexture(app.images[id].tex);
				delete app.images[id];
			}
			app.advancedOpen.delete(id);
		}
		app.selection = new Set();
		app.selected = null;
		app.refresh();
	}

	openAddMenu(at, plane, port = null) {
		const types = allTypes();
		const from = port === null ? null : this.current.info[port];
		const entries = [];
		for (const [type, def] of Object.entries(types)) {
			if (from) {
				const fits = from.output
					? def.inputs.some((i) => accepts(i.type, from.type))
					: def.outputs.some((o) => accepts(from.type, o.type));
				if (!fits) continue;
			}
			entries.push({ type, def });
		}
		entries.sort((a, b) => (a.def.category ?? '').localeCompare(b.def.category ?? '') || a.def.title.localeCompare(b.def.title));
		this.menu = {
			kind: 'add',
			at: [at[0], at[1]],
			plane,
			from,
			entries,
			items: entries.map(({ def }) => ({ label: def.title, category: def.category })),
		};
	}

	context(target, index, plane, screen) {
		if (target === 'node') {
			const n = app.doc.nodes[index];
			if (!n) return;
			if (!(app.selection ?? new Set()).has(n.id)) this.selectNodes([n.id], 'replace');
			const actions = [
				{ label: 'Run up to here', run: () => run([n.id]) },
				...(app.images[n.id] ? [{ label: 'Inspect output', run: () => openLightbox(n.id) }] : []),
				{ label: n.collapsed ? 'Expand node' : 'Collapse node', run: () => { app.doc.checkpoint('collapse'); app.doc.toggleCollapse(n.id); app.changed(); } },
				{ label: n.muted ? 'Unmute node' : 'Bypass / Mute', run: () => { app.doc.checkpoint('mute'); app.doc.toggleMute(app.selection); app.changed(); } },
				{ label: 'Open in Inspector', run: () => { app.inspectorOpen = true; app.widgets.chrome?.relayout(); } },
				{ label: 'Group selection', run: () => this.createGroupFromSelection() },
				{ label: 'Duplicate', run: () => this.command('duplicate') },
				{ label: 'Delete', run: () => this.deleteSelection() },
			];
			this.menu = { kind: 'actions', at: [screen[0], screen[1]], actions, items: actions.map((a) => a.label) };
			return;
		}
		if (target === 'group') {
			const g = app.doc.groups[index];
			if (!g) return;
			this.selectGroup(index);
			const actions = [
				{ label: 'Rename group…', run: () => { app.widgets.dialogs.openRenameGroup(g); } },
				...GROUP_PALETTE.map((c) => ({
					label: `Color: ${c.name}`,
					run: () => { app.doc.checkpoint('group color'); app.doc.setGroupColor(g.id, c.color); app.changed(); },
				})),
				{ label: 'Delete group', run: () => { app.doc.checkpoint('delete group'); app.doc.removeGroup(g.id); app.selectedGroup = null; app.refresh(); } },
			];
			this.menu = { kind: 'actions', at: [screen[0], screen[1]], actions, items: actions.map((a) => a.label) };
			return;
		}
		if (target === 'wire') {
			this.selectWire(index);
			return this.deleteSelection();
		}
		this.openAddMenu(screen, plane);
	}

	choose(i) {
		const menu = this.menu;
		this.menu = null;
		if (!menu) return;
		if (menu.kind === 'actions') {
			menu.actions[i]?.run();
			return;
		}
		const { type, def } = menu.entries[i];
		app.doc.checkpoint('add node');
		const n = app.doc.add(type, [Math.round(menu.plane[0]), Math.round(menu.plane[1])]);
		const from = menu.from;
		if (from) {
			const problem = from.output
				? (() => {
					const into = def.inputs.find((x) => accepts(x.type, from.type));
					return into ? app.doc.connect(from.node, from.output, n.id, into.name) : null;
				})()
				: (() => {
					const out = def.outputs.find((x) => accepts(from.type, x.type));
					return out ? app.doc.connect(n.id, out.name, from.node, from.input) : null;
				})();
			if (problem) app.say(problem, true);
		}
		this.selectNodes([n.id], 'replace');
		app.changed();
	}

	dropFiles(paths) {
		const p = three.input.pointer;
		const scale = Math.max(1, three.window.scale || 1);
		const local = [p.x / scale - this.leftOffset(), p.y / scale - TOP_BAR_H];
		const onCanvas = local[0] >= 0 && local[1] >= 0 && local[0] < this.size[0] && local[1] < this.size[1];
		let at = onCanvas ? this.toGraph(local) : this.center();
		const target = onCanvas ? this.nodeAt(at) : null;
		const images = paths.filter((f) => IMAGE_FILE.test(f));
		const skipped = paths.filter((f) => !IMAGE_FILE.test(f));
		let added = null;
		const name = (f) => f.slice(f.lastIndexOf('/') + 1);
		if (images.length) app.doc.checkpoint('drop image');
		for (const path of images) {
			let node;
			if (target?.type === 'core.load_image' && path === images[0]) {
				node = target;
			} else {
				node = app.doc.add('core.load_image', at);
				at = [at[0], at[1] + layoutOf(node).h + 20];
			}
			added = node;
			if (app.backend?.isRemote) {
				try { setImage(node.id, image.load(path)); } catch { /* preview optional */ }
				app.say(`uploading ${name(path)}…`);
				app.backend.uploadFile(path).then((up) => {
					app.doc.setParam(node.id, 'path', up.path);
					app.say(`uploaded ${name(path)} → ${up.path}`);
					app.changed();
				}).catch((e) => app.say(`upload failed: ${e.message ?? e}`, true));
			} else {
				app.doc.setParam(node.id, 'path', path);
			}
		}
		if (added) {
			this.selectNodes([added.id], 'replace');
			app.changed();
		}
		if (skipped.length) app.say(`not an image (png or jpeg): ${skipped.map(name).join(', ')}`, true);
		else if (images.length && !app.backend?.isRemote) app.say(`dropped ${images.map(name).join(', ')}`);
	}

	nodeAt(g) {
		const nodes = app.doc.nodes;
		for (let k = nodes.length - 1; k >= 0; k--) {
			const n = nodes[k];
			const lo = layoutOf(n, app.images[n.id], {
				showAdvanced: app.advancedOpen.has(n.id),
				isRemote: !!app.backend?.isRemote,
			});
			if (g[0] >= n.pos[0] && g[0] <= n.pos[0] + lo.w && g[1] >= n.pos[1] && g[1] <= n.pos[1] + lo.h) return n;
		}
		return null;
	}
}
