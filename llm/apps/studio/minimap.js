// Canvas bottom-left HUD pill and bottom-right interactive minimap.

import { defOf } from './doc.js';
import { layoutOf } from './layout.js';
import { THEME, categoryAccent, nodeWidthOf } from './theme.js';

const { Anchored, Stack, Rect, Padding, Row, Button, Drawing, Tooltip } = three.ui;

export function renderCanvasHud({
	zoom,
	snapToGrid,
	showMinimap,
	inspectorOpen,
	onZoomOut,
	onZoomReset,
	onZoomIn,
	onFit,
	onTidy,
	onToggleSnap,
	onToggleMap,
	onToggleInspector,
}) {
	const btn = (label, onClick, { tip, w = 0, active = false, key }) => new Tooltip(tip,
		new Button(label, onClick, {
			key,
			size: [w, 24],
			textSize: 11,
			...(active ? { color: THEME.accent } : { color: THEME.control }),
		}));
	const sep = () => new Rect({ size: [1, 16], color: THEME.border });

	return new Anchored({ h: 'start', v: 'end', margin: [12, 12] },
		new Stack({ wrap: true },
			new Rect({ color: THEME.pill, radius: 8, borderColor: THEME.border, borderWidth: 1, solid: true }),
			new Padding({ insets: [4, 5, 4, 5] },
				new Row({ gap: 4, cross: 'center' },
					btn('−', onZoomOut, { tip: 'Zoom out', w: 24, key: 'hudZoomOut' }),
					btn(`${Math.round(zoom * 100)}%`, onZoomReset, { tip: 'Reset zoom to 100%', w: 46, key: 'hudZoomPct' }),
					btn('+', onZoomIn, { tip: 'Zoom in', w: 24, key: 'hudZoomIn' }),
					sep(),
					btn('Fit', onFit, { tip: 'Frame graph (F)', w: 34, key: 'hudFit' }),
					btn('Tidy', onTidy, { tip: 'Auto-layout graph (Ctrl+Shift+L)', w: 40, key: 'hudTidy' }),
					btn('Snap', onToggleSnap, { tip: 'Snap moved nodes to 20px grid', w: 42, active: snapToGrid, key: 'hudSnap' }),
					btn('Map', onToggleMap, { tip: 'Toggle minimap', w: 38, active: showMinimap, key: 'hudMap' }),
					sep(),
					btn('Inspector', onToggleInspector, { tip: 'Toggle node inspector (Ctrl+I)', w: 68, active: inspectorOpen, key: 'hudInsp' }),
				)),
		));
}

export function renderMinimap({ doc, canvas, nodeState, selection, size = [180, 118], isRemote = false, advancedOpen = null }) {
	const [W, H] = size;
	const pad = 10;
	const view = canvas.view;
	const vw = canvas.size[0] / view.zoom;
	const vh = canvas.size[1] / view.zoom;
	const vx0 = view.pan[0], vy0 = view.pan[1];

	let x0 = vx0, y0 = vy0, x1 = vx0 + vw, y1 = vy0 + vh;
	for (const g of doc.groups ?? []) {
		x0 = Math.min(x0, g.pos[0]); y0 = Math.min(y0, g.pos[1]);
		x1 = Math.max(x1, g.pos[0] + g.size[0]); y1 = Math.max(y1, g.pos[1] + g.size[1]);
	}
	for (const n of doc.nodes) {
		const w = nodeWidthOf(defOf(n.type));
		const h = layoutOf(n, undefined, { showAdvanced: advancedOpen?.has(n.id), isRemote }).h;
		x0 = Math.min(x0, n.pos[0]); y0 = Math.min(y0, n.pos[1]);
		x1 = Math.max(x1, n.pos[0] + w); y1 = Math.max(y1, n.pos[1] + h);
	}
	x0 -= 80; y0 -= 80; x1 += 80; y1 += 80;
	const bw = Math.max(1, x1 - x0);
	const bh = Math.max(1, y1 - y0);
	const scale = Math.min((W - pad * 2) / bw, (H - pad * 2) / bh);
	const ox = (W - bw * scale) / 2;
	const oy = (H - bh * scale) / 2;
	const sx = (gx) => ox + (gx - x0) * scale;
	const sy = (gy) => oy + (gy - y0) * scale;

	const ops = [
		{ op: 'rect', at: [0, 0], size: [W, H], radius: 8, color: THEME.pill, borderColor: THEME.border, borderWidth: 1 },
	];
	for (const g of doc.groups ?? []) {
		const c = g.color ?? THEME.accent;
		ops.push({
			op: 'rect',
			at: [sx(g.pos[0]), sy(g.pos[1])],
			size: [Math.max(4, g.size[0] * scale), Math.max(4, g.size[1] * scale)],
			radius: 2,
			color: [c[0], c[1], c[2], 0.14],
			borderColor: [c[0], c[1], c[2], 0.45],
			borderWidth: 1,
		});
	}
	for (const n of doc.nodes) {
		const def = defOf(n.type);
		const w = nodeWidthOf(def);
		const h = layoutOf(n, undefined, { showAdvanced: advancedOpen?.has(n.id), isRemote }).h;
		const st = nodeState?.[n.id];
		const sel = selection?.has(n.id);
		const color = st === 'error' ? THEME.error
			: st === 'running' ? THEME.running
				: sel ? THEME.accent
					: categoryAccent(def);
		ops.push({
			op: 'rect',
			at: [sx(n.pos[0]), sy(n.pos[1])],
			size: [Math.max(4, w * scale), Math.max(3, h * scale)],
			radius: 2,
			color: n.muted ? [color[0], color[1], color[2], 0.35] : [color[0], color[1], color[2], 0.85],
		});
	}
	ops.push({
		op: 'rect',
		at: [sx(vx0), sy(vy0)],
		size: [Math.max(8, vw * scale), Math.max(6, vh * scale)],
		radius: 2,
		color: [THEME.accent[0], THEME.accent[1], THEME.accent[2], 0.08],
		borderColor: [THEME.accent[0], THEME.accent[1], THEME.accent[2], 0.85],
		borderWidth: 1,
	});

	const recenter = (e) => {
		const gx = (e.x - ox) / scale + x0;
		const gy = (e.y - oy) / scale + y0;
		canvas.autoFrame = false;
		canvas.view = { zoom: view.zoom, pan: [gx - vw / 2, gy - vh / 2] };
		canvas.version++;
		canvas.update();
	};

	return new Anchored({ h: 'end', v: 'end', margin: [12, 12] },
		new Drawing({
			key: 'minimap',
			size: [W, H],
			ops,
			onPointer: (e) => {
				if ((e.phase === 'down' && e.button === 0) || (e.phase === 'move' && (e.buttons & 1))) {
					recenter(e);
				}
			},
		}));
}
