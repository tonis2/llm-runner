// Remote Studio UI smoke test against a live TLS `llm-runner serve`.
//
//   ./build/llm-runner ui --ip 127.0.0.1:PORT --pin sha256:... --token ... --entry llm/tests/ui_remote.js

import { llm, image } from '/core/llm.js';
import { makeDirFor } from '/core/graph/output.js';
import { app, run } from '/apps/studio/app.js';
import { Doc } from '/apps/studio/doc.js';
import { addToQueue, runQueue, clearDone } from '/apps/studio/queue.js';
import { readKnownHosts, hostKeyOf } from '/apps/studio/known_hosts.js';
import '/apps/studio/main.js';

const frames = async (n) => { for (let i = 0; i < n; i++) await three.nextFrame(); };
const fails = [];
const check = (ok, what) => {
	llm.print(`ui_remote: ${ok ? 'ok  ' : 'FAIL'} ${what}`);
	if (!ok) fails.push(what);
};

const dir = 'build/test_ui_remote';
makeDirFor(`${dir}/x`);
const localSrc = `${dir}/src.png`;
const localOut = `${dir}/saved_local.png`;
const serverOut = `${dir}/saved_server.png`;

const w = 48, h = 32;
const f = new Float32Array(3 * w * h);
for (let i = 0; i < w * h; i++) {
	f[i] = (i % w) / w;
	f[w * h + i] = 0.7;
	f[2 * w * h + i] = 0.3;
}
image.savePng(localSrc, image.fromTensor(f, w, h, 3));

(async () => {
	while (!app.widgets.chrome) await frames(1);
	let tries = 0;
	while (!app.backend.connected && tries < 200) { await frames(2); tries++; }
	check(app.backend.isRemote && app.backend.connected, `connected to ${app.backend.url}`);

	const known = readKnownHosts();
	const key = hostKeyOf(app.backend.url);
	check(!!known[key]?.sha256, `known_hosts persisted ${key}`);

	// Upload local image through remote backend and build a graph using save_to=local.
	const up = await app.backend.uploadFile(localSrc);
	check(up.path.startsWith('uploads/'), `uploaded local image -> ${up.path}`);

	app.doc = new Doc({
		nodes: [
			{ id: 'load', type: 'core.load_image', params: { path: up.path }, pos: [60, 80] },
			{ id: 'res', type: 'core.resize', params: { image: { from: 'load.image' }, width: 32, height: 32, mode: 'exact' }, pos: [380, 80] },
			{ id: 'save', type: 'core.save_image', params: { image: { from: 'res.image' }, path: localOut, save_to: 'local' }, pos: [700, 80] },
		],
	});
	app.widgets.canvas.frame();
	app.refresh();
	await frames(4);

	await run();
	await frames(4);
	check(llm.exists(localOut), `save_to=local wrote ${localOut} on client`);
	check(!!app.images.save, 'Studio received output preview texture from server');
	check(app.nodeOutputs.save?.localPath === localOut && !app.nodeOutputs.save?.remotePath, 'nodeOutputs tracks local-only save');

	// Switch to save_to=server and run client-side queue.
	app.doc.setParam('save', 'path', serverOut);
	app.doc.setParam('save', 'save_to', 'server');
	app.leftTab = 'queue';
	app.refresh();
	addToQueue();
	await runQueue();
	await frames(4);
	check(app.queue[0]?.status === 'done', 'client-side queue ran remotely');
	check(app.nodeOutputs.save?.remotePath === serverOut, 'nodeOutputs tracks server save path');
	clearDone();

	// Exercise remote file browser listing.
	app.select('load');
	app.widgets.dialogs.pickFile('load', { name: 'path', type: 'PATH', kind: 'image' });
	let browseTries = 0;
	while (app.widgets.dialogs.remoteLoading && browseTries < 100) { await frames(2); browseTries++; }
	check(!app.widgets.dialogs.remoteError && app.widgets.dialogs.remoteEntries.length > 0,
		`remote file browser listed ${app.widgets.dialogs.remoteEntries.length} entries`);
	app.widgets.dialogs.pick = null;

	await frames(4);
	three.ui.flush();
	const shot = three.screenshot('tests/out/ui_remote/ui_remote.png');
	llm.print(`ui_remote: ${fails.length ? `FAILED ${fails.length}` : 'all ok'}; wrote ${shot.path}`);
	three.quit();
})().catch((e) => { llm.print(`ui_remote: ${e.stack ?? e}`); three.quit(); });
