// Fullscreen output Lightbox with zoom/pan, A/B split-compare divider,
// workflow restore, remote download, and 1-click "Use as input".

import { app, safe } from './app.js';
import { Doc } from './doc.js';
import { historyById, sendOutputToInput } from './history.js';
import { THEME, hex } from './theme.js';

const { Stack, Column, Anchored, Rect, Label, Drawing, Button, Tooltip, Row } = three.ui;

const TOOLBAR_H = 46;
const FILMSTRIP_H = 82;

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

function defaultCompareEntry(mainId) {
	if (app.history.length > 1) {
		const idx = app.history.findIndex((e) => e.id === mainId);
		if (idx >= 0 && idx + 1 < app.history.length) return app.history[idx + 1];
		const other = app.history.find((e) => e.id !== mainId);
		if (other) return other;
	}
	const loadNode = app.doc.nodes.find((n) => n.type === 'core.load_image' && app.images[n.id]);
	if (loadNode) {
		const im = app.images[loadNode.id];
		return { id: null, nodeId: loadNode.id, nodeTitle: loadNode.id, tex: im.tex, width: im.width, height: im.height, img: im.img ?? null };
	}
	return null;
}

export function openLightbox(entryOrNodeId) {
	const lb = app.lightbox;
	lb.zoom = 1;
	lb.pan = [0, 0];
	lb.dragging = null;
	lb.fallbackNode = null;
	if (typeof entryOrNodeId === 'string') {
		const match = app.history.find((e) => e.nodeId === entryOrNodeId);
		if (match) {
			lb.entryId = match.id;
		} else if (app.images[entryOrNodeId]) {
			lb.entryId = null;
			lb.fallbackNode = entryOrNodeId;
		} else {
			return;
		}
	} else if (entryOrNodeId && entryOrNodeId.id) {
		lb.entryId = entryOrNodeId.id;
	} else if (app.history.length > 0) {
		lb.entryId = app.history[0].id;
	} else {
		return;
	}
	if (!lb.compareId || lb.compareId === lb.entryId) {
		const cmp = defaultCompareEntry(lb.entryId);
		lb.compareId = cmp?.id ?? null;
	}
	lb.open = true;
	app.widgets.lightbox?.update();
}

export function closeLightbox() {
	if (!app.lightbox?.open) return;
	app.lightbox.open = false;
	app.lightbox.dragging = null;
	app.widgets.lightbox?.update();
}

export function stepLightbox(delta) {
	const lb = app.lightbox;
	if (!lb?.open || app.history.length === 0) return;
	const idx = app.history.findIndex((e) => e.id === lb.entryId);
	const next = idx < 0 ? 0 : (idx + delta + app.history.length) % app.history.length;
	lb.entryId = app.history[next].id;
	lb.zoom = 1;
	lb.pan = [0, 0];
	app.widgets.lightbox?.update();
}

export class Lightbox extends three.Widget {
	static layer = 2;

	constructor() {
		super();
		this.size = [1280, 800];
	}

	currentMain() {
		const lb = app.lightbox;
		if (lb.entryId) {
			const e = historyById(lb.entryId);
			if (e) return e;
		}
		if (lb.fallbackNode && app.images[lb.fallbackNode]) {
			const im = app.images[lb.fallbackNode];
			const out = app.nodeOutputs?.[lb.fallbackNode] ?? {};
			return {
				id: null,
				nodeId: lb.fallbackNode,
				nodeTitle: lb.fallbackNode,
				tex: im.tex,
				width: im.width,
				height: im.height,
				img: im.img ?? null,
				localPath: out.localPath ?? null,
				remotePath: out.remotePath ?? null,
			};
		}
		return null;
	}

	currentCompare(main) {
		const lb = app.lightbox;
		if (!lb.comparing) return null;
		if (lb.compareId) {
			const e = historyById(lb.compareId);
			if (e) return e;
		}
		return defaultCompareEntry(main?.id ?? null);
	}

	imageRect(item, vw, vh) {
		const lb = app.lightbox;
		const fit = Math.min((vw - 48) / Math.max(item.width, 1), (vh - 40) / Math.max(item.height, 1), 1.5);
		const scale = Math.max(0.05, fit * lb.zoom);
		const w = item.width * scale;
		const h = item.height * scale;
		const x = (vw - w) / 2 + lb.pan[0];
		const y = (vh - h) / 2 + lb.pan[1];
		return { x, y, w, h, scale };
	}

	onViewportPointer(e, vw, vh, main, cmp) {
		const lb = app.lightbox;
		if (e.phase === 'wheel') {
			if (!e.wheel) return;
			const factor = e.wheel > 0 ? 1.15 : 1 / 1.15;
			const nextZoom = clamp(lb.zoom * factor, 0.2, 8);
			const cx = vw / 2, cy = vh / 2;
			const ratio = nextZoom / lb.zoom;
			lb.pan = [
				(lb.pan[0] + cx - e.x) * ratio - (cx - e.x),
				(lb.pan[1] + cy - e.y) * ratio - (cy - e.y),
			];
			lb.zoom = nextZoom;
			this.update();
			return;
		}
		if (e.phase === 'down' && e.button === 0) {
			const splitX = clamp(vw * lb.split, 2, vw - 2);
			if (cmp && Math.abs(e.x - splitX) <= 18) {
				lb.dragging = { mode: 'split' };
			} else {
				lb.dragging = { mode: 'pan', lastX: e.x, lastY: e.y };
			}
			return;
		}
		if (e.phase === 'move' && lb.dragging) {
			if (lb.dragging.mode === 'split') {
				lb.split = clamp(e.x / Math.max(vw, 1), 0.02, 0.98);
				this.update();
			} else if (lb.dragging.mode === 'pan') {
				lb.pan = [lb.pan[0] + (e.x - lb.dragging.lastX), lb.pan[1] + (e.y - lb.dragging.lastY)];
				lb.dragging.lastX = e.x;
				lb.dragging.lastY = e.y;
				this.update();
			}
			return;
		}
		if (e.phase === 'up') {
			lb.dragging = null;
		}
	}

	render() {
		const lb = app.lightbox;
		if (!lb?.open) return null;
		const main = this.currentMain();
		if (!main) {
			lb.open = false;
			return null;
		}
		const [W, H] = this.size;
		const hasStrip = app.history.length > 0;
		const vh = Math.max(120, H - TOOLBAR_H - (hasStrip ? FILMSTRIP_H : 0));
		const vw = Math.max(200, W);
		const cmp = this.currentCompare(main);
		const rectB = this.imageRect(main, vw, vh);
		const splitX = Math.round(clamp(vw * lb.split, 2, vw - 2));

		const metaParts = [`${main.width} × ${main.height}`];
		if (main.seed !== null && main.seed !== undefined) metaParts.push(main.seed < 0 ? 'seed auto' : `seed ${main.seed}`);
		if (main.elapsedMs) metaParts.push(`${(main.elapsedMs / 1000).toFixed(1)}s`);
		metaParts.push(`${Math.round(lb.zoom * 100)}%`);

		const toolbar = new Stack({ size: [W, TOOLBAR_H] },
			new Rect({ color: hex(0x11141b, 0.96), solid: true }),
			new Anchored({ h: 'start', v: 'center', margin: [14, 0] },
				new Row({ gap: 10, cross: 'center' },
					new Label(main.nodeTitle || 'Output', { textSize: 13, color: THEME.text }),
					new Label(metaParts.join(' · '), { textSize: 11, color: THEME.dim }),
				)),
			new Anchored({ h: 'end', v: 'center', margin: [14, 0] },
				new Row({ gap: 6, cross: 'center' },
					new Tooltip('Compare before/after with a draggable split slider',
						new Button(lb.comparing ? 'Compare A/B ✓' : 'Compare A/B', safe(() => {
							lb.comparing = !lb.comparing;
							if (lb.comparing && !this.currentCompare(main)) {
								lb.comparing = false;
								app.say('nothing to compare with yet', true);
							}
							this.update();
						}), { key: 'lbCompare', size: [108, 28], textSize: 11, ...(lb.comparing ? { color: THEME.accent } : {}) })),
					main.img && new Tooltip('Send this output to a Load image node',
						new Button('Use as input', safe(() => sendOutputToInput(main)), { key: 'lbUseInput', size: [96, 28], textSize: 11, color: THEME.accent })),
					main.graphSnapshot && new Button('Restore workflow', safe(() => {
						app.doc.checkpoint('Restore workflow from history');
						app.doc = new Doc(main.graphSnapshot);
						app.doc.dirty = true;
						app.widgets.canvas.frame();
						closeLightbox();
						app.say('restored workflow snapshot from history');
						app.refresh();
					}), { key: 'lbRestore', size: [112, 28], textSize: 11 }),
					(app.backend?.isRemote && main.remotePath) && new Button('Save locally…', safe(() => {
						app.widgets.dialogs.openDownload(main.remotePath);
					}), { key: 'lbSaveLocal', size: [96, 28], textSize: 11 }),
					new Button('1:1', safe(() => {
						const fit = Math.min((vw - 48) / Math.max(main.width, 1), (vh - 40) / Math.max(main.height, 1), 1.5);
						lb.zoom = clamp(1 / Math.max(fit, 0.05), 0.2, 8);
						lb.pan = [0, 0];
						this.update();
					}), { key: 'lb1to1', size: [40, 28], textSize: 11 }),
					new Button('Fit', safe(() => { lb.zoom = 1; lb.pan = [0, 0]; this.update(); }), { key: 'lbFit', size: [38, 28], textSize: 11 }),
					new Button('Close', safe(closeLightbox), { key: 'lbClose', size: [54, 28], textSize: 11 }),
				)),
			new Anchored({ h: 'start', v: 'end' }, new Rect({ size: [W, 1], color: THEME.border })),
		);

		const imageOps = [
			{ op: 'image', at: [rectB.x, rectB.y], size: [rectB.w, rectB.h], texture: main.tex, radius: 2 },
		];
		const overlayOps = [];
		if (cmp) {
			const t = clamp((splitX - rectB.x) / Math.max(rectB.w, 1), 0, 1);
			if (t > 0.001) {
				imageOps.push({
					op: 'image',
					at: [rectB.x, rectB.y],
					size: [rectB.w * t, rectB.h],
					uv: [0, 0, t, 1],
					texture: cmp.tex,
				});
			}
			const pillW = 116;
			const nameA = String(cmp.nodeTitle || 'A').slice(0, 13);
			const nameB = String(main.nodeTitle || 'B').slice(0, 13);
			overlayOps.push({ op: 'line', from: [splitX, 0], to: [splitX, vh], thickness: 2, color: [1, 1, 1, 0.92] });
			overlayOps.push({ op: 'circle', center: [splitX, vh / 2], radius: 15, color: hex(0x171b24, 0.95), borderColor: [1, 1, 1, 0.85], borderWidth: 1.5 });
			overlayOps.push({ op: 'text', at: [splitX - 9, vh / 2 - 7], text: '‹›', size: 13, color: [1, 1, 1, 1] });
			overlayOps.push({ op: 'rect', at: [14, 14], size: [pillW, 22], radius: 11, color: hex(0x12151d, 0.90), borderColor: THEME.border, borderWidth: 1 });
			overlayOps.push({ op: 'text', at: [24, 19], text: `A · ${nameA}`, size: 10, color: THEME.text });
			overlayOps.push({ op: 'rect', at: [vw - pillW - 14, 14], size: [pillW, 22], radius: 11, color: hex(0x12151d, 0.90), borderColor: THEME.border, borderWidth: 1 });
			overlayOps.push({ op: 'text', at: [vw - pillW - 4, 19], text: `B · ${nameB}`, size: 10, color: THEME.text });
		}

		const viewportChildren = [
			new Drawing({
				key: 'lbImages',
				size: [vw, vh],
				ops: imageOps,
			}),
			new Drawing({
				key: 'lbOverlay',
				size: [vw, vh],
				ops: overlayOps,
				onPointer: safe((e) => this.onViewportPointer(e, vw, vh, main, cmp)),
			}),
		];

		const children = [
			new Rect({ size: [W, H], color: hex(0x07080c, 0.94), solid: true }),
			new Column({ size: [W, H] },
				toolbar,
				new Stack({ size: [vw, vh] }, ...viewportChildren),
				hasStrip && this.filmstrip(W, main, cmp),
			),
		];
		return new Stack({ key: 'lightboxRoot', size: [W, H] }, ...children);
	}

	filmstrip(W, main, cmp) {
		const maxShown = Math.max(1, Math.floor((W - 32) / 68));
		const shown = app.history.slice(0, maxShown);
		const tiles = shown.map((entry) => {
			const isB = entry.id === main.id;
			const isA = cmp && entry.id === cmp.id;
			const s = Math.min(54 / Math.max(entry.thumbW, 1), 54 / Math.max(entry.thumbH, 1));
			const tw = Math.max(1, entry.thumbW * s);
			const th = Math.max(1, entry.thumbH * s);
			const border = isB ? THEME.accent : isA ? THEME.warning : THEME.border;
			return new Drawing({
				key: `lbTile:${entry.id}`,
				size: [60, 60],
				ops: [
					{ op: 'rect', at: [0, 0], size: [60, 60], radius: 6, color: THEME.panel, borderColor: border, borderWidth: isB || isA ? 2 : 1 },
					{ op: 'image', at: [(60 - tw) / 2, (60 - th) / 2], size: [tw, th], texture: entry.thumbTex, radius: 4 },
					...(isA ? [{ op: 'text', at: [4, 2], text: 'A', size: 10, color: THEME.warning }] : []),
					...(isB ? [{ op: 'text', at: [4, 2], text: 'B', size: 10, color: THEME.accent }] : []),
				],
				onPointer: safe((e) => {
					if (e.phase !== 'down') return;
					if (e.button === 1 || e.shift) {
						app.lightbox.compareId = entry.id;
						app.lightbox.comparing = true;
					} else if (e.button === 0) {
						app.lightbox.entryId = entry.id;
					}
					this.update();
				}),
			});
		});
		return new Stack({ size: [W, FILMSTRIP_H] },
			new Rect({ color: hex(0x11141b, 0.96), solid: true }),
			new Anchored({ h: 'start', v: 'start' }, new Rect({ size: [W, 1], color: THEME.border })),
			new Anchored({ h: 'center', v: 'center' }, new Row({ gap: 8, cross: 'center' }, ...tiles)),
		);
	}
}
