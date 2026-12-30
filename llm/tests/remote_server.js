// End-to-end model-free test of `llm-runner serve` over TLS 1.3 with SHA-256
// pin verification, Bearer auth, uploads, thumbnails, save_to=server|local|both,
// executor caching, cache clear, and legacy blocking POST /graph.
//
// Run against a started server:
//   ./build/llm-runner tests/remote_server.js url=https://127.0.0.1:PORT pin=sha256:... token=...

import { llm, image } from '/core/llm.js';
import { httpJson, httpBytes, encodeQueryComponent } from '/core/http.js';
import { numberedPath, makeDirFor } from '/core/graph/output.js';

const cfg = globalThis.__llm_config ?? {};
const url = String(cfg.url ?? '').replace(/\/+$/, '');
const pin = String(cfg.pin ?? '');
const token = String(cfg.token ?? '');
if (!url || !pin || !token) throw new Error('pass url=... pin=sha256:... token=...');

const authHeaders = { Authorization: `Bearer ${token}` };
const tls = { pinSha256: pin };
const fails = [];
const check = (ok, what) => {
	llm.print(`remote_server: ${ok ? 'ok  ' : 'FAIL'} ${what}`);
	if (!ok) fails.push(what);
};

async function pollDone(jobId) {
	while (true) {
		const { data: snap } = await httpJson(`${url}/jobs/${jobId}`, { headers: authHeaders, tls });
		if (snap.status === 'done') return snap;
		if (snap.status === 'error' || snap.status === 'cancelled') throw new Error(`job ${jobId} ${snap.status}: ${snap.error}`);
	}
}

const work = 'build/test_remote_server';
makeDirFor(`${work}/x`);

// 1. Wrong pin must fail before talking HTTP.
let wrongPinFailed = false;
try {
	await httpJson(`${url}/info`, {
		headers: authHeaders,
		tls: { pinSha256: 'sha256:' + '0'.repeat(64) },
	});
} catch (e) {
	wrongPinFailed = String(e.message).includes('mismatch');
}
check(wrongPinFailed, 'wrong SHA-256 pin rejected before HTTP request');

// 2. Missing token must return 401.
let got401 = false;
try {
	await httpJson(`${url}/info`, { tls });
} catch (e) {
	got401 = e.status === 401;
}
check(got401, 'missing Bearer token returns 401');

// 3. Health check bypasses auth.
const health = await httpJson(`${url}/health`, { tls });
check(health.status === 200 && health.data.ok === true, 'GET /health succeeds without auth');

// 4. Info, nodes, plugins, templates, fs/list.
const info = await httpJson(`${url}/info`, { headers: authHeaders, tls });
check(info.status === 200 && info.data.tls === true && info.data.fingerprint === pin, `GET /info ok (${info.data.gpu})`);
const nodes = await httpJson(`${url}/nodes`, { headers: authHeaders, tls });
check(!!nodes.data['core.save_image'] && nodes.data['core.save_image'].inputs.some((i) => i.name === 'save_to'), 'GET /nodes includes core.save_image.save_to');
const plugins = await httpJson(`${url}/plugins`, { headers: authHeaders, tls });
check(Array.isArray(plugins.data) && plugins.data.length > 0, `GET /plugins ok (${plugins.data.length})`);
const templates = await httpJson(`${url}/templates`, { headers: authHeaders, tls });
check(Array.isArray(templates.data) && templates.data.length > 0, `GET /templates ok (${templates.data.length})`);
const fsList = await httpJson(`${url}/fs/list?path=.`, { headers: authHeaders, tls });
check(Array.isArray(fsList.data.entries), 'GET /fs/list ok');

// 5. Upload a tiny PNG and fetch its thumbnail.
const w = 32, h = 24;
const f = new Float32Array(3 * w * h);
for (let i = 0; i < w * h; i++) {
	f[i] = 0.9;
	f[w * h + i] = (i % w) / w;
	f[2 * w * h + i] = 0.2;
}
const srcPng = image.encodePng(image.fromTensor(f, w, h, 3));
const uploaded = await httpJson(`${url}/uploads?name=src.png`, {
	method: 'POST',
	headers: { ...authHeaders, 'Content-Type': 'application/octet-stream' },
	body: srcPng,
	tls,
});
check(uploaded.status === 200 && uploaded.data.path.startsWith('uploads/'), `POST /uploads -> ${uploaded.data.path}`);

const thumb = await httpBytes(`${url}/fs/thumb?path=${encodeQueryComponent(uploaded.data.path)}&size=16`, {
	headers: authHeaders, tls,
});
const thumbImg = image.decode(thumb.bytes);
check(thumbImg.width === 16 && thumbImg.height === 12, `GET /fs/thumb ${thumbImg.width}x${thumbImg.height}`);

// 6. Async job with save_to=local: must NOT write server file, must return downloadable artifact.
const localOutPath = `${work}/local_only.png`;
const serverOutPath = `${work}/server_only.png`;
const bothOutPath = `${work}/both.png`;
const graphBase = (saveTo, outPath) => ({
	nodes: [
		{ id: 'load', type: 'core.load_image', params: { path: uploaded.data.path } },
		{ id: 'res', type: 'core.resize', params: { image: { from: 'load.image' }, width: 16, height: 16, mode: 'exact' } },
		{ id: 'save', type: 'core.save_image', params: { image: { from: 'res.image' }, path: outPath, save_to: saveTo } },
	],
});

const jLocal = await httpJson(`${url}/jobs`, {
	method: 'POST', headers: authHeaders, tls, body: { graph: graphBase('local', localOutPath) },
});
check(jLocal.status === 202, `POST /jobs local -> ${jLocal.data.id}`);
const sLocal = await pollDone(jLocal.data.id);
check(!llm.exists(localOutPath), 'save_to=local did not write on server');
check(sLocal.artifacts.length === 1 && sLocal.artifacts[0].saveLocal === true, 'save_to=local returned downloadable artifact');
const artBytes = await httpBytes(`${url}/jobs/${jLocal.data.id}/artifact/0`, { headers: authHeaders, tls });
const artImg = image.decode(artBytes.bytes);
check(artImg.width === 16 && artImg.height === 16, `downloaded local artifact ${artImg.width}x${artImg.height}`);
const imgBytes = await httpBytes(`${url}/jobs/${jLocal.data.id}/image/save`, { headers: authHeaders, tls });
check(image.decode(imgBytes.bytes).width === 16, 'GET /jobs/:id/image/save returns preview PNG');

// 7. save_to=server hits executor cache for load + res!
const jServer = await httpJson(`${url}/jobs`, {
	method: 'POST', headers: authHeaders, tls, body: { graph: graphBase('server', serverOutPath) },
});
const sServer = await pollDone(jServer.data.id);
check(llm.exists(serverOutPath), `save_to=server wrote ${serverOutPath}`);
check(sServer.cached.includes('load') && sServer.cached.includes('res'), `cache reused: ${sServer.cached.join(',')}`);
check(sServer.artifacts.length === 0, 'save_to=server emitted no local artifact');

// 8. save_to=both writes server file AND provides artifact.
const jBoth = await httpJson(`${url}/jobs`, {
	method: 'POST', headers: authHeaders, tls, body: { graph: graphBase('both', bothOutPath) },
});
const sBoth = await pollDone(jBoth.data.id);
check(llm.exists(bothOutPath) && sBoth.artifacts.length === 1, 'save_to=both wrote server and queued artifact');

// 9. Clear cache, re-run, verify load & res re-run.
await httpJson(`${url}/cache/clear`, { method: 'POST', headers: authHeaders, tls });
const jAfterClear = await httpJson(`${url}/jobs`, {
	method: 'POST', headers: authHeaders, tls, body: { graph: graphBase('local', numberedPath(`${work}/after-#.png`)) },
});
const sAfterClear = await pollDone(jAfterClear.data.id);
check(sAfterClear.cached.length === 0 && sAfterClear.ran.includes('load'), `cache cleared (ran: ${sAfterClear.ran.join(',')})`);

// 10. Legacy blocking POST /graph still works.
const legacy = await httpJson(`${url}/graph`, {
	method: 'POST',
	headers: authHeaders,
	tls,
	body: {
		graph: {
			nodes: [
				{ id: 'load', type: 'core.load_image', params: { path: uploaded.data.path } },
				{ id: 'prev', type: 'core.preview', params: { image: { from: 'load.image' } } },
			],
		},
	},
});
check(legacy.status === 200 && !!legacy.data.results.prev.image.png, 'legacy POST /graph returns base64 PNG');

if (fails.length) throw new Error(`remote_server FAILED (${fails.length}): ${fails.join('; ')}`);
llm.print('remote_server: all ok');
