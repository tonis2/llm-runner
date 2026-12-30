// The graph being edited: nodes with settings, positions, flags, wires, and
// backdrop groups — stored in the same JSON shape `llm-runner run` accepts.
//
//   {
//     nodes: [{ id, type, params, pos: [x, y], muted?, collapsed? }],
//     groups?: [{ id, title, pos: [x, y], size: [w, h], color }]
//   }

import { llm } from '/core/llm.js';
import { catalogue } from '/core/graph/registry.js';
import { accepts, PRIMITIVES } from '/core/graph/types.js';
import { vaeKind, KIND_FORMAT } from '/core/vae/latents.js';
import { GROUP_PALETTE, nodeWidthOf } from './theme.js';

let types = {};
export function refreshTypes(remoteTypes = null) { types = remoteTypes ?? catalogue(); return types; }
export function allTypes() { return types; }
export function clearVaeFormats() { vaeFormats.clear(); }

export function defOf(type) {
	return types[type] ?? { title: `${type} (missing)`, category: 'missing', inputs: [], outputs: [], missing: true };
}

export function isWire(v) {
	return v !== null && typeof v === 'object' && !Array.isArray(v) && typeof v.from === 'string';
}

function splitWire(text) {
	const dot = text.lastIndexOf('.');
	return { node: text.slice(0, dot), port: text.slice(dot + 1) };
}

function wireList(v) {
	if (isWire(v)) return [v];
	return Array.isArray(v) && v.length > 0 && v.every(isWire) ? v : [];
}

export function isWired(v) { return wireList(v).length > 0; }

const vaeFormats = new Map();
function vaeFormatOf(path) {
	if (typeof path !== 'string' || !path) return null;
	if (Doc.vaeFormatOf) return Doc.vaeFormatOf(path);
	if (vaeFormats.has(path)) return vaeFormats.get(path);
	let format = null;
	try {
		if (llm.exists(path)) {
			const m = llm.open(path);
			format = KIND_FORMAT[vaeKind(m)] ?? null;
			m.close();
		}
	} catch { format = null; }
	vaeFormats.set(path, format);
	return format;
}

const MAX_UNDO = 100;

function clone(v) {
	return JSON.parse(JSON.stringify(v));
}

export class Doc {
	constructor(graph = { nodes: [] }) {
		this.nodes = [];
		this.groups = [];
		this.path = null;
		this.dirty = false;
		this.undoStack = [];
		this.redoStack = [];
		this._dragSnap = null;
		this._fieldSnap = null;
		this.load(graph);
	}

	load(graph) {
		const list = Array.isArray(graph.nodes)
			? graph.nodes
			: Object.entries(graph.nodes ?? {}).map(([id, n]) => ({ id, ...n }));
		this.nodes = list.map((n) => ({
			id: String(n.id),
			type: n.type,
			params: clone(n.params ?? n.inputs ?? {}),
			pos: Array.isArray(n.pos) ? [n.pos[0], n.pos[1]] : null,
			...(n.muted ? { muted: true } : {}),
			...(n.collapsed ? { collapsed: true } : {}),
		}));
		for (const e of graph.edges ?? []) {
			const n = this.node(e.to[0]);
			if (!n) continue;
			const w = { from: `${e.from[0]}.${e.from[1]}` };
			const many = defOf(n.type).inputs.find((i) => i.name === e.to[1])?.many;
			n.params[e.to[1]] = many ? [...wireList(n.params[e.to[1]]), w] : w;
		}
		this.groups = (Array.isArray(graph.groups) ? graph.groups : []).map((g, i) => ({
			id: String(g.id ?? `group${i + 1}`),
			title: String(g.title ?? 'Group'),
			pos: Array.isArray(g.pos) ? [g.pos[0], g.pos[1]] : [0, 0],
			size: Array.isArray(g.size) ? [Math.max(180, g.size[0]), Math.max(120, g.size[1])] : [360, 240],
			color: Array.isArray(g.color) ? [...g.color] : [...GROUP_PALETTE[0].color],
		}));
		if (this.nodes.some((n) => !n.pos)) this.autoLayout();
		this.undoStack = [];
		this.redoStack = [];
		this._dragSnap = null;
		this._fieldSnap = null;
		this.dirty = false;
	}

	toJSON() {
		const out = {
			nodes: this.nodes.map((n) => ({
				id: n.id,
				type: n.type,
				params: n.params,
				pos: n.pos.map(Math.round),
				...(n.muted ? { muted: true } : {}),
				...(n.collapsed ? { collapsed: true } : {}),
			})),
		};
		if (this.groups.length > 0) {
			out.groups = this.groups.map((g) => ({
				id: g.id,
				title: g.title,
				pos: g.pos.map(Math.round),
				size: g.size.map(Math.round),
				color: g.color,
			}));
		}
		return out;
	}

	// For the Executor: nodes without UI-only geometry/collapse state.
	graph() {
		return {
			nodes: this.nodes.map((n) => ({
				id: n.id,
				type: n.type,
				params: n.params,
				...(n.muted ? { muted: true } : {}),
			})),
		};
	}

	// ------------------------------------------------------------------
	// Undo / Redo

	snapshotState() {
		return clone({ nodes: this.nodes, groups: this.groups });
	}

	_pushUndo(snap) {
		this.undoStack.push(snap);
		if (this.undoStack.length > MAX_UNDO) this.undoStack.shift();
		this.redoStack = [];
	}

	checkpoint(_label = '') {
		this._pushUndo(this.snapshotState());
	}

	beginDrag() {
		if (!this._dragSnap) this._dragSnap = this.snapshotState();
	}

	endDrag(_label = 'move') {
		if (!this._dragSnap) return;
		const snap = this._dragSnap;
		this._dragSnap = null;
		if (JSON.stringify(snap) !== JSON.stringify({ nodes: this.nodes, groups: this.groups })) {
			this._pushUndo(snap);
		}
	}

	beginFieldEdit() {
		if (!this._fieldSnap) this._fieldSnap = this.snapshotState();
	}

	endFieldEdit(_label = 'edit') {
		if (!this._fieldSnap) return;
		const snap = this._fieldSnap;
		this._fieldSnap = null;
		if (JSON.stringify(snap) !== JSON.stringify({ nodes: this.nodes, groups: this.groups })) {
			this._pushUndo(snap);
		}
	}

	canUndo() { return this.undoStack.length > 0; }
	canRedo() { return this.redoStack.length > 0; }

	_restore(state) {
		this.nodes = clone(state.nodes);
		this.groups = clone(state.groups ?? []);
		this.dirty = true;
	}

	undo() {
		if (!this.undoStack.length) return false;
		this.redoStack.push(this.snapshotState());
		this._restore(this.undoStack.pop());
		return true;
	}

	redo() {
		if (!this.redoStack.length) return false;
		this.undoStack.push(this.snapshotState());
		this._restore(this.redoStack.pop());
		return true;
	}

	// ------------------------------------------------------------------
	// Nodes & Groups

	node(id) { return this.nodes.find((n) => n.id === id) ?? null; }
	group(id) { return this.groups.find((g) => g.id === id) ?? null; }

	wire(id, input) {
		return this.wires(id, input)[0] ?? null;
	}

	wires(id, input) {
		const n = this.node(id);
		return n ? wireList(n.params[input]).map((w) => splitWire(w.from)) : [];
	}

	freshId(type) {
		const base = (type.split('.').pop() || 'node').replace(/[^a-z0-9_]/gi, '_');
		if (!this.node(base)) return base;
		for (let i = 2; ; i++) if (!this.node(`${base}${i}`)) return `${base}${i}`;
	}

	freshGroupId() {
		for (let i = 1; ; i++) if (!this.group(`group${i}`)) return `group${i}`;
	}

	add(type, pos) {
		const n = { id: this.freshId(type), type, params: {}, pos: [pos[0], pos[1]] };
		this.nodes.push(n);
		this.dirty = true;
		return n;
	}

	remove(id) {
		this.nodes = this.nodes.filter((n) => n.id !== id);
		for (const n of this.nodes) {
			for (const [k, v] of Object.entries(n.params)) {
				const ws = wireList(v);
				if (ws.length === 0) continue;
				const left = ws.filter((w) => splitWire(w.from).node !== id);
				if (left.length === ws.length) continue;
				if (left.length === 0) delete n.params[k];
				else n.params[k] = Array.isArray(v) ? left : left[0];
			}
		}
		this.dirty = true;
	}

	duplicate(id) {
		const n = this.node(id);
		if (!n) return null;
		const params = {};
		for (const [k, v] of Object.entries(n.params)) if (!isWired(v)) params[k] = clone(v);
		const copy = {
			id: this.freshId(n.type),
			type: n.type,
			params,
			pos: [n.pos[0] + 30, n.pos[1] + 30],
			...(n.muted ? { muted: true } : {}),
			...(n.collapsed ? { collapsed: true } : {}),
		};
		this.nodes.push(copy);
		this.dirty = true;
		return copy;
	}

	// Copy selected nodes and internal wires between them.
	serializeNodes(ids) {
		const idSet = new Set(ids);
		const nodes = [];
		for (const n of this.nodes) {
			if (!idSet.has(n.id)) continue;
			const params = {};
			for (const [k, v] of Object.entries(n.params)) {
				const ws = wireList(v);
				if (ws.length === 0) {
					params[k] = clone(v);
					continue;
				}
				const internal = ws.filter((w) => idSet.has(splitWire(w.from).node));
				if (internal.length === 0) continue;
				params[k] = Array.isArray(v) ? clone(internal) : clone(internal[0]);
			}
			nodes.push({
				id: n.id,
				type: n.type,
				params,
				pos: [...n.pos],
				...(n.muted ? { muted: true } : {}),
				...(n.collapsed ? { collapsed: true } : {}),
			});
		}
		return { nodes };
	}

	pasteClip(clip, offset = [36, 36]) {
		if (!clip?.nodes?.length) return [];
		const map = new Map();
		const created = [];
		for (const src of clip.nodes) {
			const id = this.freshId(src.type);
			map.set(src.id, id);
			const n = {
				id,
				type: src.type,
				params: {},
				pos: [Math.round(src.pos[0] + offset[0]), Math.round(src.pos[1] + offset[1])],
				...(src.muted ? { muted: true } : {}),
				...(src.collapsed ? { collapsed: true } : {}),
			};
			this.nodes.push(n);
			created.push({ src, n });
		}
		const remapWire = (w) => {
			const { node, port } = splitWire(w.from);
			const mapped = map.get(node);
			return mapped ? { from: `${mapped}.${port}` } : null;
		};
		for (const { src, n } of created) {
			for (const [k, v] of Object.entries(src.params ?? {})) {
				const ws = wireList(v);
				if (ws.length === 0) {
					n.params[k] = clone(v);
					continue;
				}
				const mapped = ws.map(remapWire).filter(Boolean);
				if (mapped.length === 0) continue;
				n.params[k] = Array.isArray(v) ? mapped : mapped[0];
			}
		}
		this.dirty = true;
		return created.map((c) => c.n.id);
	}

	addGroupAround(nodeIds, title = 'Group', color = GROUP_PALETTE[0].color, fallbackPos = [80, 80]) {
		const picked = [...(nodeIds ?? [])].map((id) => this.node(id)).filter(Boolean);
		let pos, size;
		if (picked.length > 0) {
			let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
			for (const n of picked) {
				const w = nodeWidthOf(defOf(n.type));
				const h = Doc.heightOf ? Doc.heightOf(n) : 140;
				x0 = Math.min(x0, n.pos[0]);
				y0 = Math.min(y0, n.pos[1]);
				x1 = Math.max(x1, n.pos[0] + w);
				y1 = Math.max(y1, n.pos[1] + h);
			}
			pos = [Math.round(x0 - 24), Math.round(y0 - 44)];
			size = [Math.max(180, Math.round(x1 - x0 + 48)), Math.max(120, Math.round(y1 - y0 + 64))];
		} else {
			pos = [Math.round(fallbackPos[0]), Math.round(fallbackPos[1])];
			size = [360, 240];
		}
		const g = { id: this.freshGroupId(), title, pos, size, color: [...color] };
		this.groups.push(g);
		this.dirty = true;
		return g;
	}

	moveGroup(groupId, dx, dy, moveContained = true, done = false, snap = 0) {
		const g = this.group(groupId);
		if (!g) return;
		const x0 = g.pos[0], y0 = g.pos[1], x1 = x0 + g.size[0], y1 = y0 + g.size[1];
		const contained = moveContained ? this.nodes.filter((n) => {
			const w = nodeWidthOf(defOf(n.type));
			const h = Doc.heightOf ? Doc.heightOf(n) : 120;
			const cx = n.pos[0] + w / 2;
			const cy = n.pos[1] + h / 2;
			return cx >= x0 && cx <= x1 && cy >= y0 && cy <= y1;
		}) : [];
		let nx = g.pos[0] + dx;
		let ny = g.pos[1] + dy;
		if (done && snap > 0) {
			nx = Math.round(nx / snap) * snap;
			ny = Math.round(ny / snap) * snap;
		} else if (done) {
			nx = Math.round(nx);
			ny = Math.round(ny);
		}
		const adx = nx - g.pos[0];
		const ady = ny - g.pos[1];
		g.pos = [nx, ny];
		for (const n of contained) {
			n.pos = done ? [Math.round(n.pos[0] + adx), Math.round(n.pos[1] + ady)] : [n.pos[0] + adx, n.pos[1] + ady];
		}
		this.dirty = true;
	}

	resizeGroup(groupId, dx, dy, done = false) {
		const g = this.group(groupId);
		if (!g) return;
		let nw = Math.max(180, g.size[0] + dx);
		let nh = Math.max(120, g.size[1] + dy);
		if (done) { nw = Math.round(nw); nh = Math.round(nh); }
		g.size = [nw, nh];
		this.dirty = true;
	}

	removeGroup(groupId) {
		this.groups = this.groups.filter((g) => g.id !== groupId);
		this.dirty = true;
	}

	renameGroup(groupId, title) {
		const g = this.group(groupId);
		if (!g) return;
		g.title = String(title || 'Group');
		this.dirty = true;
	}

	setGroupColor(groupId, color) {
		const g = this.group(groupId);
		if (!g) return;
		g.color = [...color];
		this.dirty = true;
	}

	toggleMute(ids) {
		const picked = [...(ids ?? [])].map((id) => this.node(id)).filter(Boolean);
		if (!picked.length) return false;
		const mute = picked.some((n) => !n.muted);
		for (const n of picked) {
			if (mute) n.muted = true;
			else delete n.muted;
		}
		this.dirty = true;
		return mute;
	}

	toggleCollapse(id) {
		const n = this.node(id);
		if (!n) return false;
		if (n.collapsed) delete n.collapsed;
		else n.collapsed = true;
		this.dirty = true;
		return !!n.collapsed;
	}

	setParam(id, input, value) {
		const n = this.node(id);
		if (!n) return;
		if (value === undefined) delete n.params[input];
		else n.params[input] = value;
		this.dirty = true;
	}

	disconnect(id, input, src = null) {
		const n = this.node(id);
		const ws = n ? wireList(n.params[input]) : [];
		if (ws.length === 0) return;
		const left = src ? ws.filter((w) => w.from !== `${src.node}.${src.port}`) : [];
		if (left.length === ws.length) return;
		if (left.length === 0) delete n.params[input];
		else n.params[input] = left;
		this.dirty = true;
	}

	upstream(id, seen = new Set()) {
		const n = this.node(id);
		if (!n) return seen;
		for (const w of Object.values(n.params).flatMap(wireList)) {
			const src = splitWire(w.from).node;
			if (seen.has(src)) continue;
			seen.add(src);
			this.upstream(src, seen);
		}
		return seen;
	}

	formatOf(id, port) {
		const n = this.node(id);
		if (!n) return null;
		const def = defOf(n.type);
		const out = def.outputs.find((o) => o.name === port);
		if (!out) return null;
		if (out.type === 'LATENT' && out.kind) return out.kind;
		if (out.type === 'VAE') {
			const p = n.params.path;
			return isWire(p) ? null : vaeFormatOf(p);
		}
		if (out.type === 'LATENT') {
			const vaeIn = def.inputs.find((i) => i.type === 'VAE');
			const w = vaeIn && this.wire(id, vaeIn.name);
			return w ? this.formatOf(w.node, w.port) : null;
		}
		return null;
	}

	formatProblem(id) {
		const n = this.node(id);
		if (!n) return null;
		const def = defOf(n.type);
		let vaeFormat = null, latentFormat = null;
		for (const input of def.inputs) {
			const w = this.wire(id, input.name);
			if (!w) continue;
			const f = this.formatOf(w.node, w.port);
			if (!f) continue;
			if (input.type === 'LATENT' && input.kind && input.kind !== f) {
				return `${n.id}.${input.name} takes ${input.kind} latents; ${w.node} makes ${f}`;
			}
			if (input.type === 'VAE') vaeFormat = f;
			if (input.type === 'LATENT') latentFormat = f;
		}
		if (vaeFormat && latentFormat && vaeFormat !== latentFormat) {
			return `this VAE decodes ${vaeFormat} latents, and the latent wired in is ${latentFormat}`;
		}
		return null;
	}

	connect(src, port, dst, input) {
		const a = this.node(src), b = this.node(dst);
		if (!a || !b) return 'no such node';
		if (src === dst) return 'a node cannot feed itself';
		const out = defOf(a.type).outputs.find((o) => o.name === port);
		const into = defOf(b.type).inputs.find((i) => i.name === input);
		if (!out || !into) return 'no such port';
		if (!accepts(into.type, out.type)) return `${b.id}.${input} takes ${into.type}, not ${out.type}`;
		if (this.upstream(src).has(dst)) return 'that wire would make a loop';
		const before = b.params[input];
		const w = { from: `${src}.${port}` };
		if (into.many) {
			const ws = wireList(before);
			if (ws.some((x) => x.from === w.from)) return null;
			b.params[input] = [...ws, w];
		} else {
			b.params[input] = w;
		}
		for (const n of [b, ...this.nodes.filter((m) => this.upstream(m.id).has(dst))]) {
			const problem = this.formatProblem(n.id);
			if (problem) {
				if (before === undefined) delete b.params[input];
				else b.params[input] = before;
				return problem;
			}
		}
		this.dirty = true;
		return null;
	}

	static heightOf = null;
	static vaeFormatOf = null;

	// Depth columns with barycenter ordering to reduce wire crossings, spaced by
	// each column's actual widest card.
	autoLayout() {
		const depth = new Map();
		const depthOf = (id, trail = new Set()) => {
			if (depth.has(id)) return depth.get(id);
			if (trail.has(id)) return 0;
			trail.add(id);
			let d = 0;
			const n = this.node(id);
			for (const w of Object.values(n?.params ?? {}).flatMap(wireList)) {
				d = Math.max(d, depthOf(splitWire(w.from).node, trail) + 1);
			}
			depth.set(id, d);
			return d;
		};
		const columns = [];
		for (const n of this.nodes) {
			const d = depthOf(n.id);
			(columns[d] ??= []).push(n);
		}
		const placedY = new Map();
		let x = 40;
		for (let d = 0; d < columns.length; d++) {
			const col = columns[d] ?? [];
			if (d > 0) {
				col.sort((a, b) => {
					const avg = (n) => {
						const ys = Object.values(n.params ?? {}).flatMap(wireList)
							.map((w) => placedY.get(splitWire(w.from).node))
							.filter((y) => y !== undefined);
						if (!ys.length) return 1e9;
						return ys.reduce((s, y) => s + y, 0) / ys.length;
					};
					return avg(a) - avg(b);
				});
			}
			let y = 40;
			let maxW = 0;
			for (const n of col) {
				const w = nodeWidthOf(defOf(n.type));
				const h = Doc.heightOf ? Doc.heightOf(n) : 140;
				n.pos = [Math.round(x), Math.round(y)];
				placedY.set(n.id, y + h / 2);
				y += h + 28;
				maxW = Math.max(maxW, w);
			}
			x += maxW + 68;
		}
		this.dirty = true;
	}

	align(ids, mode) {
		const picked = [...(ids ?? [])].map((id) => this.node(id)).filter(Boolean);
		if (picked.length < 2) return;
		const box = (n) => ({
			n,
			w: nodeWidthOf(defOf(n.type)),
			h: Doc.heightOf ? Doc.heightOf(n) : 120,
		});
		const items = picked.map(box);
		switch (mode) {
			case 'left': {
				const minX = Math.min(...items.map((i) => i.n.pos[0]));
				for (const i of items) i.n.pos = [Math.round(minX), i.n.pos[1]];
				break;
			}
			case 'top': {
				const minY = Math.min(...items.map((i) => i.n.pos[1]));
				for (const i of items) i.n.pos = [i.n.pos[0], Math.round(minY)];
				break;
			}
			case 'center-x': {
				const cx = items.reduce((s, i) => s + i.n.pos[0] + i.w / 2, 0) / items.length;
				for (const i of items) i.n.pos = [Math.round(cx - i.w / 2), i.n.pos[1]];
				break;
			}
			case 'center-y': {
				const cy = items.reduce((s, i) => s + i.n.pos[1] + i.h / 2, 0) / items.length;
				for (const i of items) i.n.pos = [i.n.pos[0], Math.round(cy - i.h / 2)];
				break;
			}
			case 'distribute-h': {
				if (items.length < 3) break;
				items.sort((a, b) => a.n.pos[0] - b.n.pos[0]);
				const first = items[0].n.pos[0];
				const last = items[items.length - 1].n.pos[0];
				const step = (last - first) / (items.length - 1);
				items.forEach((it, idx) => { it.n.pos = [Math.round(first + idx * step), it.n.pos[1]]; });
				break;
			}
			case 'distribute-v': {
				if (items.length < 3) break;
				items.sort((a, b) => a.n.pos[1] - b.n.pos[1]);
				const first = items[0].n.pos[1];
				const last = items[items.length - 1].n.pos[1];
				const step = (last - first) / (items.length - 1);
				items.forEach((it, idx) => { it.n.pos = [it.n.pos[0], Math.round(first + idx * step)]; });
				break;
			}
		}
		this.dirty = true;
	}
}

export function isSetting(input) { return PRIMITIVES.has(input.type); }
