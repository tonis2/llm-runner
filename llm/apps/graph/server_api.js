// Async HTTP/HTTPS API backing `llm-runner serve` and remote Studio clients.
// Uses the runner's C3 mailbox (`__llm.serverPump / serverRespond`) so polls,
// cancels, previews, and remote file browsing stay responsive while a GPU job
// is running inside `setBreather()`.

import { llm, image } from '/core/llm.js';
import { decodeQueryComponent } from '/core/http.js';
import * as op from '/core/ops.js';
import { setBreather } from '/core/gpu.js';
import { Executor, Cancelled } from '/core/graph/executor.js';
import { catalogue } from '/core/graph/registry.js';
import {
	writeSettings, listPlugins, loadPlugin, listTemplates as discoverTemplates,
	fetchRegistry, installPlugin, uninstallPlugin,
} from '/core/graph/plugins.js';
import { decodeLatent, FORMATS, vaeKind, KIND_FORMAT } from '/core/vae/latents.js';

const H = globalThis.__llm;
const MAX_KEPT_JOBS = 20;
const MAX_BINARY_JOBS = 5;

function parseQuery(qs) {
	const out = {};
	if (!qs) return out;
	for (const part of String(qs).split('&')) {
		if (!part) continue;
		const eq = part.indexOf('=');
		const k = eq >= 0 ? part.slice(0, eq) : part;
		const v = eq >= 0 ? part.slice(eq + 1) : '';
		try {
			out[decodeQueryComponent(k)] = decodeQueryComponent(v);
		} catch {
			out[k] = v;
		}
	}
	return out;
}

function hashBytesHex(bytes) {
	let h = 0x811c9dc5;
	for (let i = 0; i < bytes.length; i++) h = Math.imul(h ^ bytes[i], 16777619);
	return (h >>> 0).toString(16).padStart(8, '0');
}

function sanitizeFilename(raw) {
	const base = String(raw || 'upload.bin').replace(/\\/g, '/').split('/').pop() || 'upload.bin';
	const clean = base.replace(/[^a-zA-Z0-9._-]/g, '_').replace(/^\.+/, '');
	return clean || 'upload.bin';
}

function mimeForPath(path) {
	const lower = String(path).toLowerCase();
	if (lower.endsWith('.png')) return 'image/png';
	if (lower.endsWith('.jpg') || lower.endsWith('.jpeg')) return 'image/jpeg';
	if (lower.endsWith('.glb')) return 'model/gltf-binary';
	if (lower.endsWith('.json')) return 'application/json';
	if (lower.endsWith('.bvh') || lower.endsWith('.txt')) return 'text/plain; charset=utf-8';
	if (lower.endsWith('.mp4')) return 'video/mp4';
	if (lower.endsWith('.wav')) return 'audio/wav';
	return 'application/octet-stream';
}

function parentDir(dir) {
	let d = String(dir || '').replace(/\/+$/, '');
	if (!d || d === '.') return '.';
	if (d === '/') return '/';
	const slash = d.lastIndexOf('/');
	if (slash < 0) return '.';
	if (slash === 0) return '/';
	return d.slice(0, slash);
}

function coreVersion() {
	try {
		return JSON.parse(llm.readText(`${llm.root}/core/core.json`)).version ?? 0;
	} catch {
		return 0;
	}
}

export function createServerApi(state, { readGraph, describe }) {
	const jobs = new Map();
	const jobOrder = [];
	const vaeFormats = new Map();
	let nextJobId = 1;
	let activeJobId = null;
	let pendingJobId = null;
	let previewDecoder = null;
	let pumping = false;
	const loadedModules = new Set(state.plugins.filter((p) => p.loaded).map((p) => p.name));

	function sendJson(id, status, data) {
		H.serverRespond(id, status, 'application/json', JSON.stringify(data));
	}

	function sendBytes(id, status, mime, bytes) {
		H.serverRespond(id, status, mime, bytes);
	}

	function ensureExecutor() {
		state.server = state.server ?? new Executor({ keep: true });
		return state.server;
	}

	function listTemplates() {
		return discoverTemplates(state.plugins, llm.root);
	}

	function publicSettings() {
		return {
			disabled_plugins: state.settings.disabled_plugins ?? [],
			preview_vae: state.settings.preview_vae ?? '',
			matrix_cores: state.settings.matrix_cores ?? true,
			plugin_registry: state.settings.plugin_registry ?? '',
			model_dir: state.settings.model_dir ?? '',
		};
	}

	function refreshPluginsState() {
		state.plugins = listPlugins(llm.root, state.settings);
		for (const p of state.plugins) {
			if (loadedModules.has(p.name) && !p.error && p.enabled !== false) p.loaded = true;
		}
		return state.plugins;
	}

	async function previewFor(latent) {
		const path = state.settings.preview_vae;
		if (!path) return null;
		if (!previewDecoder || previewDecoder.path !== path) {
			let format = null;
			try {
				const m = llm.open(path);
				format = KIND_FORMAT[vaeKind(m)];
				m.close();
			} catch { format = null; }
			previewDecoder = { path, format };
		}
		if (previewDecoder.format !== latent.format) return null;
		const f = FORMATS[latent.format].factor;
		const w = latent.w * f, h = latent.h * f;
		const pixels = await decodeLatent(path, latent);
		return image.encodePng(image.fromTensor(pixels, w, h, pixels.length / (w * h)));
	}

	function jobSnapshot(job, sinceSeq = 0) {
		const events = job.events.filter((e) => e.seq >= sinceSeq);
		const artifacts = job.artifacts.map((a, index) => ({
			index,
			node: a.node,
			path: a.path,
			mime: a.mime,
			numberHash: !!a.numberHash,
			saveLocal: !!a.saveLocal,
			size: a.bytes ? a.bytes.length : 0,
		}));
		return {
			id: job.id,
			status: job.status,
			nodeState: job.nodeState,
			progress: job.progress,
			previewSeq: job.previewSeq,
			events,
			nextSeq: job.nextSeq,
			ran: job.ran,
			cached: job.cached,
			outputs: job.outputs,
			nodeOutputs: job.nodeOutputs,
			images: job.imageMeta,
			artifacts,
			error: job.error,
			errorNode: job.errorNode,
			ms: job.ms,
		};
	}

	function evictOldJobs() {
		const finished = jobOrder.filter((id) => {
			const j = jobs.get(id);
			return j && j.status !== 'pending' && j.status !== 'running';
		});
		const dropBin = Math.max(0, finished.length - MAX_BINARY_JOBS);
		for (let i = 0; i < dropBin; i++) {
			const j = jobs.get(finished[i]);
			if (!j) continue;
			j.previewBytes = {};
			j.imageBytes = {};
			j.artifacts = j.artifacts.map((a) => ({ ...a, bytes: null }));
		}
		while (jobOrder.length > MAX_KEPT_JOBS) {
			const oldest = jobOrder[0];
			const j = jobs.get(oldest);
			if (j && (j.status === 'pending' || j.status === 'running')) break;
			jobOrder.shift();
			jobs.delete(oldest);
		}
	}

	function pushEvent(job, ev) {
		job.events.push({ seq: job.nextSeq++, ...ev });
		if (job.events.length > 500) job.events.splice(0, job.events.length - 500);
	}

	async function handleRequest(req) {
		const id = req.id;
		const method = req.method;
		const path = req.path;
		const q = parseQuery(req.query);

		try {
			if (method === 'GET' && path === '/info') {
				const sInfo = H.serverInfo();
				return sendJson(id, 200, {
					gpu: sInfo.gpu,
					hostApi: sInfo.hostApi,
					coreVersion: coreVersion(),
					homeDir: H.homeDir(),
					tls: sInfo.tls,
					fingerprint: sInfo.fingerprint,
					activeJobId: activeJobId ?? pendingJobId,
					settings: publicSettings(),
				});
			}
			if (method === 'GET' && path === '/nodes') return sendJson(id, 200, catalogue());
			if (method === 'GET' && path === '/plugins') return sendJson(id, 200, state.plugins);
			if (method === 'GET' && path === '/plugins/registry') {
				if (activeJobId !== null || pendingJobId !== null) {
					return sendJson(id, 409, { error: 'cannot manage plugins while a job is running' });
				}
				const reg = await fetchRegistry(q.url || '', state.settings);
				return sendJson(id, 200, reg);
			}
			if (method === 'POST' && path === '/plugins/install') {
				if (activeJobId !== null || pendingJobId !== null) {
					return sendJson(id, 409, { error: 'cannot manage plugins while a job is running' });
				}
				const body = req.body ? JSON.parse(req.body) : {};
				const wantId = String(body.id || body.name || '').trim();
				if (!wantId) return sendJson(id, 400, { error: 'missing plugin id' });
				const reg = await fetchRegistry(body.url || '', state.settings);
				const entry = reg.plugins.find((e) => (e.id || e.name) === wantId || e.name === wantId);
				if (!entry) return sendJson(id, 404, { error: `plugin '${wantId}' not found in registry` });
				const res = await installPlugin(entry, { root: llm.root, baseUrl: reg.baseUrl, registryUrl: reg.url });
				if (Array.isArray(state.settings.disabled_plugins) && state.settings.disabled_plugins.includes(res.id)) {
					state.settings.disabled_plugins = state.settings.disabled_plugins.filter((n) => n !== res.id);
					writeSettings(state.settings);
				}
				let needsRestart = loadedModules.has(res.id);
				refreshPluginsState();
				if (!needsRestart) {
					const installed = state.plugins.find((p) => p.name === res.id);
					if (installed && installed.nodes) {
						const ok = await loadPlugin(installed, llm.root);
						if (ok) loadedModules.add(installed.name);
					}
				}
				return sendJson(id, 200, {
					ok: true,
					id: res.id,
					version: res.version,
					needsRestart,
					plugins: state.plugins,
					types: catalogue(),
					templates: listTemplates(),
				});
			}
			if (method === 'POST' && path === '/plugins/uninstall') {
				if (activeJobId !== null || pendingJobId !== null) {
					return sendJson(id, 409, { error: 'cannot manage plugins while a job is running' });
				}
				const body = req.body ? JSON.parse(req.body) : {};
				const wantName = String(body.name || body.id || '').trim();
				if (!wantName) return sendJson(id, 400, { error: 'missing plugin name' });
				const res = uninstallPlugin(wantName, { root: llm.root });
				loadedModules.delete(res.id);
				if (Array.isArray(state.settings.disabled_plugins) && state.settings.disabled_plugins.includes(res.id)) {
					state.settings.disabled_plugins = state.settings.disabled_plugins.filter((n) => n !== res.id);
					writeSettings(state.settings);
				}
				refreshPluginsState();
				return sendJson(id, 200, {
					ok: true,
					name: res.id,
					plugins: state.plugins,
					types: catalogue(),
					templates: listTemplates(),
				});
			}
			if (method === 'GET' && path === '/templates') return sendJson(id, 200, listTemplates());
			if (method === 'GET' && path.startsWith('/templates/')) {
				const rawName = path.slice('/templates/'.length).split('/').map(decodeQueryComponent).join('/');
				const clean = rawName.replace(/\.json$/, '');
				if (!clean || clean.includes('..') || clean.includes('\\') || clean.startsWith('/')) {
					return sendJson(id, 400, { error: 'invalid template name' });
				}
				const all = listTemplates();
				const tpl = all.find((t) => t.id === clean) ?? all.find((t) => t.name === clean);
				if (!tpl || !llm.exists(tpl.path)) return sendJson(id, 404, { error: `no template '${clean}'` });
				return sendJson(id, 200, JSON.parse(llm.readText(tpl.path)));
			}
			if (method === 'GET' && path === '/settings') {
				return sendJson(id, 200, publicSettings());
			}
			if (method === 'POST' && path === '/settings') {
				const patch = req.body ? JSON.parse(req.body) : {};
				if (Array.isArray(patch.disabled_plugins)) state.settings.disabled_plugins = patch.disabled_plugins;
				if (typeof patch.preview_vae === 'string') {
					state.settings.preview_vae = patch.preview_vae.trim() || undefined;
					previewDecoder = null;
				}
				if (typeof patch.plugin_registry === 'string') {
					state.settings.plugin_registry = patch.plugin_registry.trim() || undefined;
				}
				if (typeof patch.model_dir === 'string') {
					state.settings.model_dir = patch.model_dir.trim() || undefined;
				}
				if (typeof patch.matrix_cores === 'boolean') {
					state.settings.matrix_cores = patch.matrix_cores;
					op.useMatrixCores(patch.matrix_cores);
				}
				writeSettings(state.settings);
				return sendJson(id, 200, {
					ok: true,
					settings: publicSettings(),
				});
			}
			if (method === 'POST' && path === '/jobs') {
				if (activeJobId !== null || pendingJobId !== null) {
					return sendJson(id, 409, { error: 'a job is already running', activeJobId: activeJobId ?? pendingJobId });
				}
				const body = req.body ? JSON.parse(req.body) : {};
				const graph = readGraph(body);
				const jobId = String(nextJobId++);
				const job = {
					id: jobId,
					graph,
					targets: Array.isArray(body.targets) ? body.targets : null,
					status: 'pending',
					nodeState: {},
					progress: null,
					previewSeq: {},
					previewBytes: {},
					imageBytes: {},
					imageMeta: {},
					artifacts: [],
					events: [],
					nextSeq: 0,
					ran: [],
					cached: [],
					outputs: [],
					nodeOutputs: {},
					error: null,
					errorNode: null,
					ms: 0,
					cancelRequested: false,
				};
				jobs.set(jobId, job);
				jobOrder.push(jobId);
				pendingJobId = jobId;
				H.serverSetPendingJob(true);
				return sendJson(id, 202, { id: jobId });
			}
			if (path.startsWith('/jobs/')) {
				const rest = path.slice('/jobs/'.length).split('/');
				const job = jobs.get(rest[0]);
				if (!job) return sendJson(id, 404, { error: `no job '${rest[0]}'` });
				if (method === 'GET' && rest.length === 1) {
					const since = Number(q.since ?? 0) || 0;
					return sendJson(id, 200, jobSnapshot(job, since));
				}
				if (method === 'POST' && rest.length === 2 && rest[1] === 'cancel') {
					job.cancelRequested = true;
					return sendJson(id, 200, { ok: true });
				}
				if (method === 'GET' && rest.length === 3 && rest[1] === 'preview') {
					const node = decodeQueryComponent(rest[2]);
					const bytes = job.previewBytes[node];
					if (!bytes) return sendJson(id, 404, { error: 'no preview' });
					return sendBytes(id, 200, 'image/png', bytes);
				}
				if (method === 'GET' && rest.length === 3 && rest[1] === 'image') {
					const node = decodeQueryComponent(rest[2]);
					const bytes = job.imageBytes[node];
					if (!bytes) return sendJson(id, 404, { error: 'no image' });
					return sendBytes(id, 200, 'image/png', bytes);
				}
				if (method === 'GET' && rest.length === 3 && rest[1] === 'artifact') {
					const idx = Number(rest[2]);
					const art = job.artifacts[idx];
					if (!art || !art.bytes) return sendJson(id, 404, { error: 'no artifact' });
					return sendBytes(id, 200, art.mime || 'application/octet-stream', art.bytes);
				}
			}
			if (method === 'POST' && path === '/cache/clear') {
				if (activeJobId !== null || pendingJobId !== null) {
					return sendJson(id, 409, { error: 'cannot clear cache while a job is running' });
				}
				if (state.server) state.server.clear();
				return sendJson(id, 200, { ok: true });
			}
			if (method === 'GET' && path === '/fs/list') {
				const dir = (q.path && q.path.length > 0) ? q.path : (H.homeDir() || '.');
				const entries = H.listDir(dir);
				return sendJson(id, 200, { dir, parent: parentDir(dir), entries });
			}
			if (method === 'GET' && path === '/fs/vae-format') {
				const p = q.path ?? '';
				if (!p) return sendJson(id, 200, { format: null });
				if (vaeFormats.has(p)) return sendJson(id, 200, { format: vaeFormats.get(p) });
				let format = null;
				try {
					if (llm.exists(p)) {
						const m = llm.open(p);
						format = KIND_FORMAT[vaeKind(m)] ?? null;
						m.close();
					}
				} catch { format = null; }
				vaeFormats.set(p, format);
				return sendJson(id, 200, { format });
			}
			if (method === 'GET' && path === '/fs/file') {
				const p = q.path ?? '';
				if (!p || !llm.exists(p)) return sendJson(id, 404, { error: `no file '${p}'` });
				return sendBytes(id, 200, mimeForPath(p), llm.readBytes(p));
			}
			if (method === 'GET' && path === '/fs/thumb') {
				const p = q.path ?? '';
				const maxSide = Math.max(16, Math.min(256, Number(q.size ?? 56) || 56));
				if (!p || !llm.exists(p)) return sendJson(id, 404, { error: `no image '${p}'` });
				const img = image.load(p);
				const s = maxSide / Math.max(img.width, img.height);
				const w = Math.max(1, Math.round(img.width * s));
				const h = Math.max(1, Math.round(img.height * s));
				const small = image.resize(img, w, h);
				return sendBytes(id, 200, 'image/png', image.encodePng(small));
			}
			if (method === 'POST' && path === '/uploads') {
				const bytes = req.bodyBytes;
				if (!bytes || bytes.length === 0) return sendJson(id, 400, { error: 'empty upload' });
				const name = sanitizeFilename(q.name || 'upload.bin');
				const dir = 'uploads';
				H.makeDir(dir);
				const out = `${dir}/${hashBytesHex(bytes)}-${name}`;
				llm.writeBytes(out, bytes);
				return sendJson(id, 200, { path: out, size: bytes.length });
			}
			if (method === 'POST' && path === '/graph') {
				if (activeJobId !== null || pendingJobId !== null) {
					return sendJson(id, 409, { error: 'a job is already running', activeJobId: activeJobId ?? pendingJobId });
				}
				const body = req.body ? JSON.parse(req.body) : {};
				const graph = readGraph(body);
				pendingJobId = `legacy-${nextJobId++}`;
				const job = {
					id: pendingJobId,
					legacyReqId: id,
					graph,
					targets: null,
					status: 'pending',
					nodeState: {},
					progress: null,
					previewSeq: {},
					previewBytes: {},
					imageBytes: {},
					imageMeta: {},
					artifacts: [],
					events: [],
					nextSeq: 0,
					ran: [],
					cached: [],
					outputs: [],
					nodeOutputs: {},
					error: null,
					errorNode: null,
					ms: 0,
					cancelRequested: false,
				};
				jobs.set(job.id, job);
				jobOrder.push(job.id);
				H.serverSetPendingJob(true);
				return;
			}
			sendJson(id, 404, { error: `unknown route ${method} ${path}` });
		} catch (e) {
			sendJson(id, 500, { error: e && e.message ? e.message : String(e) });
		}
	}

	async function drainPending() {
		const queued = globalThis.__llm_pending_reqs ?? [];
		if (queued.length) {
			globalThis.__llm_pending_reqs = [];
			for (const req of queued) await handleRequest(req);
		}
		const polled = H.serverPump();
		for (const req of polled) await handleRequest(req);
	}

	async function pumpAsync() {
		if (pumping) return;
		pumping = true;
		try {
			await drainPending();
		} finally {
			pumping = false;
		}
	}

	async function runNextJob() {
		if (pendingJobId === null) return;
		const job = jobs.get(pendingJobId);
		pendingJobId = null;
		if (!job) return;
		activeJobId = job.id;
		job.status = 'running';
		const executor = ensureExecutor();
		const isLegacy = job.legacyReqId !== undefined;
		let currentNode = null;
		const t0 = llm.now();

		setBreather(() => pumpAsync());
		executor.yieldFrame = async () => { await pumpAsync(); };

		try {
			const { results, ran, cached } = await executor.run(job.graph, {
				targets: job.targets,
				cancelled: () => job.cancelRequested,
				ctxExtra: isLegacy ? null : {
					remoteJob: true,
					addArtifact: (art) => {
						job.artifacts.push({ node: currentNode, ...art });
					},
				},
				async onProgress(e) {
					if (e.start) {
						currentNode = e.node;
						job.nodeState[e.node] = 'running';
						job.progress = { node: e.node, step: 0, total: 0, ...(e.seed !== undefined ? { seed: e.seed } : {}) };
						pushEvent(job, { type: 'start', node: e.node, ...(e.seed !== undefined ? { seed: e.seed } : {}) });
					} else if (e.done) {
						job.nodeState[e.node] = 'done';
						job.progress = null;
						pushEvent(job, { type: 'done', node: e.node, ms: e.ms });
						llm.print(`  [node] ${e.node}: ${(e.ms / 1000).toFixed(2)}s`);
					} else {
						job.progress = { node: e.node, step: e.step, total: e.total };
						pushEvent(job, { type: 'step', node: e.node, step: e.step, total: e.total });
						if (!isLegacy && e.latent) {
							try {
								const png = await previewFor(e.latent());
								if (png) {
									job.previewBytes[e.node] = png;
									job.previewSeq[e.node] = (job.previewSeq[e.node] ?? 0) + 1;
								}
							} catch { /* preview failure must not stop generation */ }
						}
					}
					await pumpAsync();
				},
			});

			job.ms = llm.now() - t0;
			job.ran = ran;
			job.cached = cached;
			for (const cid of cached) job.nodeState[cid] = 'cached';
			if (isLegacy) {
				job.status = 'done';
				sendJson(job.legacyReqId, 200, { results: describe(results, true), ran, cached });
			} else {
				for (const [nodeId, r] of Object.entries(results)) {
					if (r && r.image && r.image.pixels) {
						job.imageBytes[nodeId] = image.encodePng(r.image);
						job.imageMeta[nodeId] = { width: r.image.width, height: r.image.height };
					} else if (r && typeof r.output === 'string' && /\.(png|jpe?g)$/i.test(r.output) && llm.exists(r.output)) {
						const img = image.load(r.output);
						job.imageBytes[nodeId] = image.encodePng(img);
						job.imageMeta[nodeId] = { width: img.width, height: img.height };
					}
					if (r && (typeof r.output === 'string' || typeof r.localTarget === 'string')) {
						job.nodeOutputs[nodeId] = {
							...(typeof r.output === 'string' ? { remotePath: r.output } : {}),
							...(typeof r.localTarget === 'string' ? { localTarget: r.localTarget } : {}),
						};
						if (typeof r.output === 'string') job.outputs.push(r.output);
					}
				}
				job.status = 'done';
			}
			llm.print(`=== graph done in ${llm.since(t0)}: ${ran.length} ran${cached.length ? `, ${cached.length} cached` : ''} ===`);
		} catch (e) {
			job.ms = llm.now() - t0;
			if (e instanceof Cancelled) {
				if (currentNode) delete job.nodeState[currentNode];
				job.status = 'cancelled';
				job.error = 'cancelled';
				if (isLegacy) sendJson(job.legacyReqId, 499, { error: 'cancelled' });
			} else {
				const at = e && e.node ? e.node : currentNode;
				const msg = e && e.message ? e.message : String(e);
				if (at) job.nodeState[at] = 'error';
				job.status = 'error';
				job.error = msg;
				job.errorNode = at;
				if (isLegacy) sendJson(job.legacyReqId, 500, { error: msg, node: at });
			}
		} finally {
			setBreather(null);
			executor.yieldFrame = null;
			activeJobId = null;
			evictOldJobs();
			await pumpAsync();
		}
	}

	return { pumpAsync, runNextJob };
}
