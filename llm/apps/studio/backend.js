// Execution backend abstraction for Studio: `LocalBackend` runs graphs in-process
// via `Executor`, while `RemoteBackend` talks to `llm-runner serve` over TLS 1.3
// HTTP/1.1 without blocking the UI frame loop.

import { llm, image } from '/core/llm.js';
import * as op from '/core/ops.js';
import { httpJson, httpBytes, encodeQueryComponent } from '/core/http.js';
import { Executor } from '/core/graph/executor.js';
import {
	listPlugins, loadPlugin, loadPlugins, listTemplates,
	fetchRegistry, installPlugin, uninstallPlugin,
} from '/core/graph/plugins.js';
import { numberedPath, makeDirFor } from '/core/graph/output.js';
import { decodeLatent, FORMATS, vaeKind, KIND_FORMAT } from '/core/vae/latents.js';
import { resolveTlsOptions, rememberHost, hostKeyOf } from './known_hosts.js';

const H = globalThis.__llm;

async function sleepFrames(ms) {
	const t0 = llm.now();
	while (llm.now() - t0 < ms) {
		await three.nextFrame();
	}
}

function baseName(path) {
	return String(path || '').replace(/\\/g, '/').split('/').pop() || 'file';
}

export class LocalBackend {
	constructor() {
		this.isRemote = false;
		this.label = 'local';
		this.gpuName = '';
		this.plugins = [];
		this.loadedModules = new Set();
		this.settings = {};
		this.executor = null;
		this.previewDecoder = null;
		this.templates = [];
	}

	refreshLocalState() {
		this.plugins = listPlugins(llm.root, this.settings);
		for (const p of this.plugins) {
			if (this.loadedModules.has(p.name) && !p.error && p.enabled !== false) p.loaded = true;
		}
		this.templates = listTemplates(this.plugins, llm.root);
	}

	async connect(settings) {
		this.settings = settings ?? {};
		op.useMatrixCores(this.settings.matrix_cores ?? true);
		this.plugins = await loadPlugins(llm.root, this.settings);
		this.loadedModules = new Set(this.plugins.filter((p) => p.loaded).map((p) => p.name));
		this.templates = listTemplates(this.plugins, llm.root);
		return { plugins: this.plugins, types: null, templates: this.templates, activeJobId: null };
	}

	async fetchRegistry(url = '') {
		return fetchRegistry(url, this.settings);
	}

	async installPlugin(entry, { baseUrl = '', registryUrl = '', onProgress = null } = {}) {
		const res = await installPlugin(entry, { root: llm.root, baseUrl, registryUrl, onProgress });
		const needsRestart = this.loadedModules.has(res.id);
		if (Array.isArray(this.settings.disabled_plugins)) {
			this.settings.disabled_plugins = this.settings.disabled_plugins.filter((n) => n !== res.id);
		}
		this.refreshLocalState();
		if (!needsRestart) {
			const installed = this.plugins.find((p) => p.name === res.id);
			if (installed && installed.nodes) {
				const ok = await loadPlugin(installed, llm.root);
				if (ok) this.loadedModules.add(installed.name);
			}
			this.templates = listTemplates(this.plugins, llm.root);
		}
		return { plugins: this.plugins, types: null, templates: this.templates, needsRestart, id: res.id, version: res.version };
	}

	async uninstallPlugin(name) {
		const res = uninstallPlugin(name, { root: llm.root });
		this.loadedModules.delete(res.id);
		if (Array.isArray(this.settings.disabled_plugins)) {
			this.settings.disabled_plugins = this.settings.disabled_plugins.filter((n) => n !== res.id);
		}
		this.refreshLocalState();
		return { plugins: this.plugins, types: null, templates: this.templates, name: res.id };
	}

	async readTemplate(tpl) {
		return JSON.parse(llm.readText(tpl.path));
	}

	async previewFor(latent, settings) {
		const path = settings.preview_vae;
		if (!path) return null;
		if (!this.previewDecoder || this.previewDecoder.path !== path) {
			let format = null;
			try {
				const m = llm.open(path);
				format = KIND_FORMAT[vaeKind(m)];
				m.close();
			} catch { format = null; }
			this.previewDecoder = { path, format };
		}
		if (this.previewDecoder.format !== latent.format) return null;
		const f = FORMATS[latent.format].factor;
		const w = latent.w * f, h = latent.h * f;
		const pixels = await decodeLatent(path, latent);
		return image.fromTensor(pixels, w, h, pixels.length / (w * h));
	}

	async run(graph, { targets = null, onProgress = null, cancelled = null } = {}) {
		this.executor ??= new Executor({ keep: true, yieldFrame: () => three.nextFrame() });
		return this.executor.run(graph, { targets, onProgress, cancelled });
	}

	clearCache() {
		if (this.executor) this.executor.clear();
	}

	async saveServerSettings(_patch) {
		return null;
	}
}

export class RemoteBackend {
	constructor(remote) {
		this.isRemote = true;
		this.remote = remote;
		this.url = String(remote.url || '').replace(/\/+$/, '');
		this.hostKey = hostKeyOf(this.url);
		this.isHttps = this.url.toLowerCase().startsWith('https://');
		this.label = `${this.isHttps ? 'HTTPS' : 'HTTP'} · ${this.hostKey}`;
		this.token = remote.token || '';
		this.tls = null;
		this.connected = false;
		this.gpuName = '';
		this.homeDir = '';
		this.fingerprint = '';
		this.serverSettings = {};
		this.plugins = [];
		this.types = {};
		this.templates = [];
		this.activeJobId = null;
		this.vaeFormats = new Map();
		this.vaeInFlight = new Set();
	}

	headers(extra = {}) {
		const h = { ...extra };
		if (this.token) h.Authorization = `Bearer ${this.token}`;
		return h;
	}

	reqOpts(extra = {}) {
		return {
			...extra,
			headers: this.headers(extra.headers),
			tls: this.tls,
		};
	}

	async connect() {
		this.tls = resolveTlsOptions(this.remote);
		const infoRes = await httpJson(`${this.url}/info`, this.reqOpts({ timeoutMs: 15000 }));
		if (this.remote.pin && infoRes.peerSha256) {
			rememberHost(this.remote, infoRes.peerSha256);
		}
		const info = infoRes.data;
		this.gpuName = info.gpu || '';
		this.homeDir = info.homeDir || '';
		this.fingerprint = info.fingerprint || infoRes.peerSha256 || '';
		this.serverSettings = info.settings || {};
		this.activeJobId = info.activeJobId || null;

		const [nodesRes, pluginsRes, templatesRes] = await Promise.all([
			httpJson(`${this.url}/nodes`, this.reqOpts({ timeoutMs: 15000 })),
			httpJson(`${this.url}/plugins`, this.reqOpts({ timeoutMs: 15000 })),
			httpJson(`${this.url}/templates`, this.reqOpts({ timeoutMs: 15000 })),
		]);
		this.types = nodesRes.data || {};
		this.plugins = pluginsRes.data || [];
		this.templates = this.mapTemplates(templatesRes.data || []);
		this.connected = true;
		return {
			plugins: this.plugins,
			types: this.types,
			templates: this.templates,
			activeJobId: this.activeJobId,
			serverSettings: this.serverSettings,
		};
	}

	mapTemplates(list) {
		return (list || []).map((t) => {
			const id = t.id || t.name;
			return {
				...t,
				id,
				plugin: t.plugin || 'other',
				title: t.title || t.name,
				description: t.description || '',
				requires: Array.isArray(t.requires) ? t.requires : [],
				missingPlugins: Array.isArray(t.missingPlugins) ? t.missingPlugins : [],
				path: `/templates/${String(id).split('/').map(encodeQueryComponent).join('/')}`,
			};
		});
	}

	async fetchRegistry(url = '') {
		const q = url ? `?url=${encodeQueryComponent(url)}` : '';
		const res = await httpJson(`${this.url}/plugins/registry${q}`, this.reqOpts({ timeoutMs: 25000 }));
		return res.data;
	}

	async installPlugin(entry, { registryUrl = '' } = {}) {
		const res = await httpJson(`${this.url}/plugins/install`, this.reqOpts({
			method: 'POST',
			body: { id: entry.id || entry.name, ...(registryUrl ? { url: registryUrl } : {}) },
			timeoutMs: 120000,
		}));
		const d = res.data || {};
		this.plugins = d.plugins || this.plugins;
		this.types = d.types || this.types;
		this.templates = this.mapTemplates(d.templates || []);
		return { plugins: this.plugins, types: this.types, templates: this.templates, needsRestart: !!d.needsRestart, id: d.id, version: d.version };
	}

	async uninstallPlugin(name) {
		const res = await httpJson(`${this.url}/plugins/uninstall`, this.reqOpts({
			method: 'POST',
			body: { name },
			timeoutMs: 30000,
		}));
		const d = res.data || {};
		this.plugins = d.plugins || this.plugins;
		this.types = d.types || this.types;
		this.templates = this.mapTemplates(d.templates || []);
		return { plugins: this.plugins, types: this.types, templates: this.templates, name: d.name || name };
	}

	async readTemplate(tpl) {
		const res = await httpJson(`${this.url}${tpl.path}`, this.reqOpts({ timeoutMs: 15000 }));
		return res.data;
	}

	async startAndPoll(jobId, { onProgress = null, cancelled = null } = {}) {
		const seenEvents = new Set();
		const previewSeq = {};
		let since = 0;
		let cancelSent = false;
		let netErrors = 0;

		while (true) {
			if (cancelled && cancelled() && !cancelSent) {
				cancelSent = true;
				try {
					await httpJson(`${this.url}/jobs/${encodeQueryComponent(jobId)}/cancel`, this.reqOpts({ method: 'POST', timeoutMs: 10000 }));
				} catch { /* retry isn't needed; poll loop handles termination */ }
			}

			let snap;
			try {
				const res = await httpJson(`${this.url}/jobs/${encodeQueryComponent(jobId)}?since=${since}`, this.reqOpts({ timeoutMs: 15000 }));
				snap = res.data;
				netErrors = 0;
			} catch (e) {
				if (++netErrors >= 5) throw e;
				await sleepFrames(250);
				continue;
			}

			since = snap.nextSeq ?? since;
			if (onProgress) {
				for (const ev of snap.events ?? []) {
					if (seenEvents.has(ev.seq)) continue;
					seenEvents.add(ev.seq);
					if (ev.type === 'start') {
						await onProgress({ node: ev.node, start: true, ...(ev.seed !== undefined ? { seed: ev.seed } : {}) });
					} else if (ev.type === 'done') {
						await onProgress({ node: ev.node, done: true, ms: ev.ms });
					} else if (ev.type === 'step') {
						await onProgress({ node: ev.node, step: ev.step, total: ev.total });
					}
				}
			}

			// Fetch any updated step previews.
			for (const [node, seq] of Object.entries(snap.previewSeq ?? {})) {
				if ((previewSeq[node] ?? 0) >= seq) continue;
				previewSeq[node] = seq;
				if (onProgress) {
					try {
						const pRes = await httpBytes(`${this.url}/jobs/${encodeQueryComponent(jobId)}/preview/${encodeQueryComponent(node)}`, this.reqOpts({ timeoutMs: 15000 }));
						const img = image.decode(pRes.bytes);
						await onProgress({ node, previewImage: img });
					} catch { /* ignore transient preview miss */ }
				}
			}

			if (snap.status === 'done') {
				const results = {};
				const nodeOutputs = { ...(snap.nodeOutputs ?? {}) };
				for (const [nodeId, meta] of Object.entries(snap.images ?? {})) {
					const iRes = await httpBytes(`${this.url}/jobs/${encodeQueryComponent(jobId)}/image/${encodeQueryComponent(nodeId)}`, this.reqOpts({ timeoutMs: 60000 }));
					results[nodeId] = { ...(results[nodeId] ?? {}), image: image.decode(iRes.bytes), width: meta.width, height: meta.height };
				}
				const outputs = [...(snap.outputs ?? [])];
				for (const art of snap.artifacts ?? []) {
					if (!art.saveLocal) continue;
					const aRes = await httpBytes(`${this.url}/jobs/${encodeQueryComponent(jobId)}/artifact/${art.index}`, this.reqOpts({ timeoutMs: 120000 }));
					const localPath = art.numberHash ? numberedPath(art.path) : art.path;
					makeDirFor(localPath);
					llm.writeBytes(localPath, aRes.bytes);
					outputs.push(localPath);
					if (art.node) {
						nodeOutputs[art.node] = { ...(nodeOutputs[art.node] ?? {}), localPath };
					}
					results[art.node || localPath] = { ...(results[art.node || localPath] ?? {}), output: localPath };
				}
				return { results, ran: snap.ran ?? [], cached: snap.cached ?? [], outputs, nodeOutputs };
			}
			if (snap.status === 'cancelled') {
				const err = new Error('cancelled');
				err.cancelled = true;
				throw err;
			}
			if (snap.status === 'error') {
				const err = new Error(snap.error || 'remote job failed');
				if (snap.errorNode) err.node = snap.errorNode;
				throw err;
			}

			await sleepFrames(100);
		}
	}

	async run(graph, { targets = null, onProgress = null, cancelled = null } = {}) {
		const res = await httpJson(`${this.url}/jobs`, this.reqOpts({
			method: 'POST',
			body: { graph, ...(targets ? { targets } : {}) },
			timeoutMs: 30000,
		}));
		return this.startAndPoll(res.data.id, { onProgress, cancelled });
	}

	async attach(jobId, opts = {}) {
		return this.startAndPoll(jobId, opts);
	}

	async clearCache() {
		await httpJson(`${this.url}/cache/clear`, this.reqOpts({ method: 'POST', timeoutMs: 15000 }));
	}

	async listDir(path = '') {
		const q = path ? `?path=${encodeQueryComponent(path)}` : '';
		const res = await httpJson(`${this.url}/fs/list${q}`, this.reqOpts({ timeoutMs: 15000 }));
		return res.data;
	}

	cachedVaeFormat(path) {
		return this.vaeFormats.has(path) ? this.vaeFormats.get(path) : undefined;
	}

	async fetchVaeFormat(path, onResolved) {
		if (!path || this.vaeFormats.has(path) || this.vaeInFlight.has(path)) return;
		this.vaeInFlight.add(path);
		try {
			const res = await httpJson(`${this.url}/fs/vae-format?path=${encodeQueryComponent(path)}`, this.reqOpts({ timeoutMs: 15000 }));
			this.vaeFormats.set(path, res.data?.format ?? null);
			if (onResolved) onResolved();
		} catch {
			this.vaeFormats.set(path, null);
		} finally {
			this.vaeInFlight.delete(path);
		}
	}

	async thumb(path, size = 56) {
		const res = await httpBytes(`${this.url}/fs/thumb?path=${encodeQueryComponent(path)}&size=${size}`, this.reqOpts({ timeoutMs: 20000 }));
		return image.decode(res.bytes);
	}

	async uploadFile(localPath) {
		const bytes = llm.readBytes(localPath);
		const name = baseName(localPath);
		const res = await httpJson(`${this.url}/uploads?name=${encodeQueryComponent(name)}`, this.reqOpts({
			method: 'POST',
			headers: { 'Content-Type': 'application/octet-stream' },
			body: bytes,
			timeoutMs: 120000,
		}));
		return res.data;
	}

	async downloadFile(remotePath, localPath) {
		const res = await httpBytes(`${this.url}/fs/file?path=${encodeQueryComponent(remotePath)}`, this.reqOpts({ timeoutMs: 120000 }));
		makeDirFor(localPath);
		llm.writeBytes(localPath, res.bytes);
		return localPath;
	}

	async saveServerSettings(patch) {
		const res = await httpJson(`${this.url}/settings`, this.reqOpts({
			method: 'POST',
			body: patch,
			timeoutMs: 15000,
		}));
		this.serverSettings = res.data?.settings ?? this.serverSettings;
		return this.serverSettings;
	}
}
