// Studio v2 end-to-end UI check and screenshot capture:
// - compact DragFloat editing, prompt typing, node dragging, zooming
// - Undo/Redo, Copy/Paste with internal wires, Group creation, Collapse toggle
// - Bypass/Mute execution in Executor
// - Tidy auto-layout
// - Session History gallery, Lightbox A/B compare, and 1-click "Use as input"
//
//   llm-runner ui --entry llm/tests/ui_studio.js

import { llm, image } from '/core/llm.js';
import { app, run } from '/apps/studio/app.js';
import { Doc } from '/apps/studio/doc.js';
import { layoutOf } from '/apps/studio/layout.js';
import { recordOutput, sendOutputToInput } from '/apps/studio/history.js';
import { openLightbox, closeLightbox } from '/apps/studio/lightbox.js';
import { TOP_BAR_H, GROUP_PALETTE } from '/apps/studio/theme.js';
import '/apps/studio/main.js';

const frames = async (n) => { for (let i = 0; i < n; i++) await three.nextFrame(); };
const fails = [];
const check = (ok, what) => { llm.print(`ui_studio: ${ok ? 'ok  ' : 'FAIL'} ${what}`); if (!ok) fails.push(what); };

function pixel(g) {
	const c = app.widgets.canvas;
	const [x, y] = c.toScreen(g);
	const s = three.ui.scale;
	return [(x + c.leftOffset()) * s, (y + TOP_BAR_H) * s];
}
function fieldPoint(id, input, fx = 0.72) {
	const n = app.doc.node(id);
	const f = layoutOf(n, app.images[id], {
		showAdvanced: app.advancedOpen.has(id),
		isRemote: !!app.backend?.isRemote,
	}).fields.find((f) => f.input.name === input);
	return pixel([n.pos[0] + f.x + f.w * fx, n.pos[1] + f.y + f.h / 2]);
}
async function click([x, y]) {
	three.input.movePointer(x, y);
	await frames(2);
	three.input.pressButton(0);
	await frames(2);
	three.input.releaseButton(0);
	await frames(2);
}
async function tap(...keys) {
	for (const k of keys) three.input.press(k);
	await frames(2);
	for (const k of [...keys].reverse()) three.input.release(k);
	await frames(2);
}
async function typeText(text) {
	three.clipboard.write(text);
	await tap('controlleft', 'v');
}

function makePattern(path, w, h, mode) {
	const f = new Float32Array(3 * w * h);
	for (let y = 0; y < h; y++) {
		for (let x = 0; x < w; x++) {
			const i = y * w + x;
			if (mode === 0) {
				f[i] = 0.2 + 0.75 * (x / w);
				f[w * h + i] = 0.35 + 0.45 * (y / h);
				f[2 * w * h + i] = 0.65;
			} else {
				const checker = ((x >> 4) + (y >> 4)) & 1;
				f[i] = checker ? 0.92 : 0.16;
				f[w * h + i] = 0.25 + 0.6 * (x / w);
				f[2 * w * h + i] = checker ? 0.35 : 0.85;
			}
		}
	}
	image.savePng(path, image.fromTensor(f, w, h, 3));
	return path;
}

(async () => {
	while (!app.widgets.canvas || !app.widgets.chrome) await frames(1);
	await frames(6);
	const savedClip = three.clipboard.read();

	// Load the Qwen-Image Edit template for the primary screenshot.
	const qwenTpl = JSON.parse(llm.readText(`${llm.root}/plugins/qwenimage/templates/qwenimage-edit.json`));
	app.doc = new Doc(qwenTpl);
	app.doc.path = `${llm.root}/plugins/qwenimage/templates/qwenimage-edit.json`;
	app.doc.addGroupAround(['prompt', 'sample'], 'Prompt & Sampling', GROUP_PALETTE[1].color);
	app.doc.toggleCollapse('vae');
	app.widgets.canvas.autoFrame = true;
	app.widgets.canvas.frame();
	app.refresh();
	await frames(6);
	three.ui.flush();
	const mainShot = three.screenshot('tests/out/ui_studio_main.png');
	llm.print(`ui_studio: wrote ${mainShot.path}`);

	// Verify collapsed card height shrunk to header.
	check(app.doc.node('vae').collapsed === true && layoutOf(app.doc.node('vae')).h === 26, 'collapsed vae node shrinks to header');

	// Verify DragFloat editing on `sample.steps` (click right half to enter edit, type 12, Enter).
	app.doc.toggleCollapse('vae');
	app.widgets.canvas.frame();
	app.refresh();
	await frames(4);
	const stepPt = fieldPoint('sample', 'steps', 0.82);
	await click(stepPt);
	await tap('controlleft', 'a');
	await typeText('12');
	await tap('enter');
	await frames(3);
	if (app.doc.node('sample').params.steps !== 12) {
		llm.print(`  diag steps: pt=${stepPt.map((v) => v.toFixed(1))} view=${JSON.stringify(app.widgets.canvas.view)} pos=${JSON.stringify(app.doc.node('sample').pos)}`);
	}
	check(app.doc.node('sample').params.steps === 12, `steps edited via DragFloat: ${app.doc.node('sample').params.steps}`);

	// Prompt editing inside node card.
	const promptPt = fieldPoint('prompt', 'prompt', 0.5);
	await click(promptPt);
	await tap('controlleft', 'a');
	await typeText('a fox\nin snow');
	await tap('escape');
	await frames(2);
	if (app.doc.node('prompt').params.prompt !== 'a fox\nin snow') {
		llm.print(`  diag prompt: pt=${promptPt.map((v) => v.toFixed(1))} view=${JSON.stringify(app.widgets.canvas.view)} pos=${JSON.stringify(app.doc.node('prompt').pos)}`);
	}
	check(app.doc.node('prompt').params.prompt === 'a fox\nin snow', `prompt typed in node: ${JSON.stringify(app.doc.node('prompt').params.prompt)}`);

	// Drag `decode` by its header.
	const dec = app.doc.node('decode');
	const before = [...dec.pos];
	const [hx, hy] = pixel([dec.pos[0] + 100, dec.pos[1] + 12]);
	three.input.movePointer(hx, hy);
	await frames(2);
	three.input.pressButton(0);
	await frames(2);
	for (let i = 1; i <= 5; i++) { three.input.movePointer(hx + i * 20, hy + i * 10); await frames(1); }
	three.input.releaseButton(0);
	await frames(2);
	const moved = [dec.pos[0] - before[0], dec.pos[1] - before[1]];
	check(moved[0] > 15 && moved[1] > 8, `decode dragged by ${moved.join(', ')} units`);

	// Undo / Redo.
	app.widgets.canvas.command('undo');
	await frames(2);
	check(Math.abs(app.doc.node('decode').pos[0] - before[0]) < 1, 'undo restored decode position');
	app.widgets.canvas.command('redo');
	await frames(2);
	check(app.doc.node('decode').pos[0] > before[0] + 15, 'redo re-applied decode move');

	// Zoom with wheel over canvas.
	const z0 = app.widgets.canvas.view.zoom;
	three.input.movePointer(...pixel([app.doc.node('sample').pos[0] + 40, app.doc.node('sample').pos[1] + 10]));
	await frames(2);
	three.input.scroll(3);
	await frames(3);
	check(app.widgets.canvas.view.zoom > z0, `zoomed from ${z0.toFixed(2)} to ${app.widgets.canvas.view.zoom.toFixed(2)}`);

	// Copy / Paste preserving internal wires.
	app.widgets.canvas.selectNodes(['decode', 'save'], 'replace');
	app.widgets.canvas.command('copy');
	app.widgets.canvas.command('paste');
	await frames(2);
	const pastedIds = [...app.selection];
	const pastedSave = pastedIds.map((id) => app.doc.node(id)).find((n) => n?.type === 'core.save_image');
	const pastedDec = pastedIds.map((id) => app.doc.node(id)).find((n) => n?.type === 'core.vae_decode');
	check(!!pastedSave && !!pastedDec && pastedSave.params.image?.from === `${pastedDec.id}.image`,
		`paste remapped internal wire: ${JSON.stringify(pastedSave?.params?.image)}`);

	// Tidy layout.
	const oldX = app.doc.node('vae').pos[0];
	app.doc.setParam('vae', 'path', app.doc.node('vae').params.path);
	app.doc.node('vae').pos = [900, 900];
	app.doc.autoLayout();
	check(app.doc.node('vae').pos[0] !== 900 && Math.abs(app.doc.node('vae').pos[0] - oldX) < 300, 'tidy layout repositioned nodes');

	// Bypass/Mute execution check + History + Lightbox + Use as input.
	const dir = `${llm.root}/tests/out/ui_studio`;
	globalThis.__llm.makeDir(dir);
	const imgA = makePattern(`${dir}/a.png`, 192, 128, 0);
	const imgB = makePattern(`${dir}/b.png`, 192, 128, 1);

	app.doc = new Doc({
		nodes: [
			{ id: 'load', type: 'core.load_image', params: { path: imgA }, pos: [60, 100] },
			{ id: 'res', type: 'core.resize', params: { image: { from: 'load.image' }, width: 64, height: 64, mode: 'exact' }, pos: [360, 100], muted: true },
			{ id: 'save', type: 'core.save_image', params: { image: { from: 'res.image' }, path: `${dir}/bypass-#.png` }, pos: [680, 100] },
		],
	});
	app.widgets.canvas.frame();
	app.refresh();
	await frames(3);
	await run();
	await frames(3);
	const savedIm = app.images.save;
	check(!!savedIm && savedIm.width === 192 && savedIm.height === 128,
		`muted resize bypassed cleanly (output ${savedIm?.width}x${savedIm?.height})`);
	check(app.history.length >= 1, `output recorded in history (${app.history.length})`);

	// Add second image to history for A/B compare and capture History+Inspector screenshot.
	recordOutput({ nodeId: 'save', nodeTitle: 'Save image', img: image.load(imgB), localPath: imgB, elapsedMs: 1420, docSnapshot: app.doc.toJSON() });
	app.drawerTab = 'history';
	app.inspectorOpen = true;
	app.select('save');
	app.widgets.chrome.relayout();
	app.widgets.canvas.frame();
	await frames(5);
	three.ui.flush();
	const histShot = three.screenshot('tests/out/ui_studio_history_insp.png');
	llm.print(`ui_studio: wrote ${histShot.path}`);

	// Open Lightbox with A/B compare active and screenshot it.
	openLightbox(app.history[0]);
	app.lightbox.compareId = app.history[1]?.id ?? null;
	app.lightbox.comparing = true;
	app.lightbox.split = 0.5;
	app.widgets.lightbox.update();
	await frames(5);
	three.ui.flush();
	const lbShot = three.screenshot('tests/out/ui_studio_lightbox.png');
	llm.print(`ui_studio: wrote ${lbShot.path}`);

	// 1-click "Use as input".
	await sendOutputToInput(app.history[0]);
	await frames(3);
	check(app.doc.node('load').params.path === imgB && !app.lightbox.open,
		`Use as input updated load.path -> ${app.doc.node('load').params.path}`);
	closeLightbox();

	three.clipboard.write(savedClip);
	await frames(2);
	llm.print(`ui_studio: ${fails.length ? `FAILED ${fails.length}` : 'all ok'}`);
	three.quit();
})().catch((e) => { llm.print(`ui_studio: FAILED - ${e.stack ?? e}`); three.quit(); });
