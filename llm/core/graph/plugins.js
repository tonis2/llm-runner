// Finding plugins, loading their nodes/kernels, discovering plugin-scoped
// templates, and installing/removing/linking plugins from a registry.
//
// A plugin is a directory under the llm folder's `plugins/` with a `plugin.json`
// (`core/` has one too, for the nodes every graph uses):
//
//   { "name": "flux", "version": "1.0", "description": "...",
//     "requires_core": 1, "nodes": "nodes.js", "main": "main.js",
//     "templates": [{ "file": "templates/flux-t2i.json", "title": "..." }],
//     "models": [{ "name": "...", "url": "...", "size": "...", "optional": false }] }
//
// `nodes` registers its node types (and must not call llm.plugin); `main` is
// the optional CLI/server plugin. User settings live in
// ~/.config/llm-runner/settings.json.

import { llm } from '/core/llm.js';
import { httpJson, httpBytes } from '/core/http.js';
import { registerKernelDir } from '/core/gpu.js';
import { unregisterPlugin } from '/core/graph/registry.js';

const H = globalThis.__llm;
const SAFE_PLUGIN_ID = /^[a-z0-9][a-z0-9_-]*$/;

export const DEFAULT_REGISTRY_URL = 'https://raw.githubusercontent.com/tonis/llm-runner-plugins/main/registry.json';

export function settingsPath() {
	const home = H.homeDir();
	return home ? `${home}/.config/llm-runner/settings.json` : '';
}

export function readSettings() {
	const path = settingsPath();
	if (!path || !llm.exists(path)) return {};
	try {
		return JSON.parse(llm.readText(path));
	} catch (e) {
		llm.print(`llm-runner: ${path} is not JSON (${e.message}); using the defaults`);
		return {};
	}
}

export function writeSettings(settings) {
	const path = settingsPath();
	if (!path) throw new Error('no home directory to keep settings in');
	H.makeDir(path.slice(0, path.lastIndexOf('/')));
	writeText(path, JSON.stringify(settings, null, '\t') + '\n');
}

// A text file, as UTF-8. fastjs has no TextEncoder.
export function writeText(path, text) {
	llm.writeBytes(path, utf8(text));
}

export function utf8(text) {
	const bytes = [];
	for (const ch of text) {
		const c = ch.codePointAt(0);
		if (c < 0x80) bytes.push(c);
		else if (c < 0x800) bytes.push(0xc0 | (c >> 6), 0x80 | (c & 63));
		else if (c < 0x10000) bytes.push(0xe0 | (c >> 12), 0x80 | ((c >> 6) & 63), 0x80 | (c & 63));
		else bytes.push(0xf0 | (c >> 18), 0x80 | ((c >> 12) & 63), 0x80 | ((c >> 6) & 63), 0x80 | (c & 63));
	}
	return new Uint8Array(bytes);
}

export function coreVersion(root = llm.root) {
	try {
		const p = `${root}/core/core.json`;
		if (!llm.exists(p)) return 0;
		return JSON.parse(llm.readText(p)).version ?? 0;
	} catch {
		return 0;
	}
}

function isSafeRelPath(rel) {
	if (typeof rel !== 'string' || !rel.length) return false;
	if (rel.startsWith('/') || rel.includes('\\') || rel.includes('\0')) return false;
	const parts = rel.split('/');
	for (const part of parts) {
		if (!part || part === '.' || part === '..') return false;
	}
	return true;
}

function validatePluginId(name) {
	if (typeof name !== 'string' || !SAFE_PLUGIN_ID.test(name)) {
		throw new Error(`invalid plugin name '${name}'`);
	}
	if (name === 'core') {
		throw new Error("cannot modify the built-in 'core' plugin");
	}
	return name;
}

function isHttpUrl(url) {
	return /^https?:\/\//i.test(String(url || ''));
}

function stripTrailingSlash(s) {
	return String(s || '').replace(/\/+$/, '');
}

function parentDirOf(path) {
	const slash = path.lastIndexOf('/');
	return slash > 0 ? path.slice(0, slash) : '';
}

function timestampText() {
	try { return new Date().toISOString(); } catch { return String(Math.floor(llm.now())); }
}

// Every plugin's manifest, core's first. Skips dotfiles (including .tmp-*/.old-*).
export function listPlugins(root = llm.root, settings = readSettings()) {
	const disabled = new Set(settings.disabled_plugins ?? []);
	const out = [];
	const read = (dir, path) => {
		const full = `${root}/${path}`;
		const manifest = `${full}/plugin.json`;
		if (!llm.exists(manifest)) return;
		let m;
		try {
			m = JSON.parse(llm.readText(manifest));
		} catch (e) {
			out.push({
				name: dir,
				dir,
				path,
				error: `plugin.json: ${e.message}`,
				enabled: false,
				linked: H.isLink ? !!H.isLink(full) : false,
				core: dir === 'core',
				managed: llm.exists(`${full}/.installed.json`),
				requires_core: 0,
				models: [],
				templates: [],
			});
			return;
		}
		const name = m.name ?? dir;
		out.push({
			...m,
			name,
			dir,
			path,
			enabled: name === 'core' ? true : !disabled.has(name),
			linked: H.isLink ? !!H.isLink(full) : false,
			core: name === 'core',
			managed: llm.exists(`${full}/.installed.json`),
			requires_core: m.requires_core ?? 0,
			models: Array.isArray(m.models) ? m.models : [],
			templates: Array.isArray(m.templates) ? m.templates : [],
		});
	};
	read('core', 'core');
	for (const entry of H.listDir(`${root}/plugins`)) {
		if (entry.dir && !entry.name.startsWith('.')) read(entry.name, `plugins/${entry.name}`);
	}
	return out;
}

// Load a single plugin's node definitions (and optional plugin-local kernels/).
export async function loadPlugin(p, root = llm.root) {
	if (!p || !p.enabled || !p.nodes || p.error) return false;
	const cv = coreVersion(root);
	if ((p.requires_core ?? 0) > cv) {
		p.error = `requires core version ${p.requires_core} (have ${cv})`;
		return false;
	}
	try {
		const kernelDir = `${root}/${p.path}/kernels`;
		if (llm.exists(kernelDir)) registerKernelDir(kernelDir);
		await import(`/${p.path}/${p.nodes}`);
		p.loaded = true;
		return true;
	} catch (e) {
		p.error = e.message ?? String(e);
		llm.print(`llm-runner: plugin ${p.name} did not load: ${p.error}`);
		return false;
	}
}

// Import the nodes of every enabled plugin. A plugin that fails to load is
// reported and skipped; the rest still load.
export async function loadPlugins(root = llm.root, settings = readSettings()) {
	const plugins = listPlugins(root, settings);
	for (const p of plugins) {
		await loadPlugin(p, root);
	}
	return plugins;
}

function inferTemplateRequires(filePath, ownerPlugin) {
	const req = new Set();
	if (ownerPlugin && ownerPlugin !== 'core') req.add(ownerPlugin);
	try {
		const g = JSON.parse(llm.readText(filePath));
		const list = Array.isArray(g.nodes) ? g.nodes : Object.values(g.nodes ?? {});
		for (const n of list) {
			if (typeof n?.type !== 'string') continue;
			const dot = n.type.indexOf('.');
			if (dot <= 0) continue;
			const prefix = n.type.slice(0, dot);
			if (prefix && prefix !== 'core') req.add(prefix);
		}
	} catch { /* ignore malformed template during listing */ }
	return [...req].sort();
}

function matchTemplateMeta(list, fileName, stem) {
	for (const item of list ?? []) {
		if (!item || typeof item !== 'object') continue;
		const f = String(item.file ?? '').replace(/\\/g, '/');
		if (f === `templates/${fileName}` || f === fileName || f === `${stem}.json` || item.name === stem) {
			return item;
		}
	}
	return null;
}

// Discover templates from every enabled plugin's `templates/` directory, with a
// backwards-compatible fallback for any leftover JSON in `apps/graph/templates/`.
export function listTemplates(plugins = [], root = llm.root) {
	const enabled = new Set(
		plugins
			.filter((p) => p.enabled !== false && !p.error)
			.map((p) => p.name),
	);
	const out = [];
	const seenStems = new Set();

	for (const p of plugins) {
		if (p.core || p.enabled === false || p.error) continue;
		const dir = `${root}/${p.path}/templates`;
		for (const entry of H.listDir(dir)) {
			if (entry.dir || !entry.name.endsWith('.json') || entry.name.startsWith('.')) continue;
			const stem = entry.name.slice(0, -5);
			const filePath = `${dir}/${entry.name}`;
			const meta = matchTemplateMeta(p.templates, entry.name, stem);
			const requires = Array.isArray(meta?.requires)
				? [...new Set(meta.requires.filter((r) => typeof r === 'string' && r && r !== 'core'))]
				: inferTemplateRequires(filePath, p.name);
			const missingPlugins = requires.filter((r) => !enabled.has(r));
			seenStems.add(stem);
			out.push({
				id: `${p.name}/${stem}`,
				plugin: p.name,
				name: stem,
				title: meta?.title || stem,
				description: meta?.description || '',
				path: filePath,
				requires,
				missingPlugins,
			});
		}
	}

	const legacyDir = `${root}/apps/graph/templates`;
	for (const entry of H.listDir(legacyDir)) {
		if (entry.dir || !entry.name.endsWith('.json') || entry.name.startsWith('.')) continue;
		const stem = entry.name.slice(0, -5);
		if (seenStems.has(stem)) continue;
		const filePath = `${legacyDir}/${entry.name}`;
		const requires = inferTemplateRequires(filePath, null);
		const missingPlugins = requires.filter((r) => !enabled.has(r));
		out.push({
			id: `legacy/${stem}`,
			plugin: 'legacy',
			name: stem,
			title: stem,
			description: '',
			path: filePath,
			requires,
			missingPlugins,
		});
	}

	out.sort((a, b) => a.plugin.localeCompare(b.plugin) || a.title.localeCompare(b.title));
	return out;
}

export function registryUrlOf(settings = null, override = '') {
	const raw = String(override || settings?.plugin_registry || DEFAULT_REGISTRY_URL).trim();
	return raw || DEFAULT_REGISTRY_URL;
}

export async function fetchRegistry(url = '', settings = readSettings()) {
	const resolved = registryUrlOf(settings, url);
	let data;
	if (isHttpUrl(resolved)) {
		const res = await httpJson(resolved, { timeoutMs: 20000 });
		data = res.data;
	} else {
		const localPath = resolved.replace(/^file:\/\//i, '');
		if (!llm.exists(localPath)) throw new Error(`registry not found at ${localPath}`);
		data = JSON.parse(llm.readText(localPath));
	}
	if (!data || typeof data !== 'object') throw new Error('registry JSON must be an object');
	const slash = resolved.lastIndexOf('/');
	const fallbackBase = slash > 0 ? resolved.slice(0, slash) : resolved;
	const baseUrl = stripTrailingSlash(data.base_url || fallbackBase);
	return {
		url: resolved,
		baseUrl,
		coreVersion: coreVersion(),
		plugins: Array.isArray(data.plugins) ? data.plugins : [],
	};
}

export async function installPlugin(entry, { root = llm.root, baseUrl = '', registryUrl = '', onProgress = null } = {}) {
	if (!entry || typeof entry !== 'object') throw new Error('invalid plugin entry');
	const id = validatePluginId(entry.id || entry.name);
	const cv = coreVersion(root);
	if ((entry.requires_core ?? 0) > cv) {
		throw new Error(`plugin '${id}' requires core version ${entry.requires_core} (have ${cv})`);
	}
	const pluginsDir = `${root}/plugins`;
	const targetDir = `${pluginsDir}/${id}`;
	if (H.isLink && H.isLink(targetDir)) {
		throw new Error(`plugin '${id}' is a symlinked dev plugin; unlink it before installing from registry`);
	}
	const files = entry.files;
	if (!Array.isArray(files) || files.length === 0) {
		throw new Error(`plugin '${id}' has no file list in registry`);
	}
	for (const f of files) {
		const rel = typeof f === 'string' ? f : f?.path;
		if (!isSafeRelPath(rel)) throw new Error(`unsafe file path '${rel}' in plugin '${id}'`);
	}

	const cleanBase = stripTrailingSlash(baseUrl);
	const stagingDir = `${pluginsDir}/.tmp-${id}`;
	const backupDir = `${pluginsDir}/.old-${id}`;
	H.makeDir(pluginsDir);
	if (llm.exists(stagingDir)) H.removePath(stagingDir);
	if (llm.exists(backupDir)) H.removePath(backupDir);
	H.makeDir(stagingDir);

	try {
		for (let i = 0; i < files.length; i++) {
			const spec = files[i];
			const rel = typeof spec === 'string' ? spec : spec.path;
			const expectedSha = typeof spec === 'object' && spec.sha256 ? String(spec.sha256).toLowerCase() : '';
			const url = `${cleanBase}/${id}/${rel}`;
			let bytes;
			if (isHttpUrl(url)) {
				const res = await httpBytes(url, { timeoutMs: 60000 });
				bytes = res.bytes;
			} else {
				const srcPath = url.replace(/^file:\/\//i, '');
				if (!llm.exists(srcPath)) throw new Error(`missing registry file ${srcPath}`);
				bytes = llm.readBytes(srcPath);
			}
			if (expectedSha) {
				const actualSha = String(H.sha256Hex(bytes)).toLowerCase();
				if (actualSha !== expectedSha) {
					throw new Error(`SHA-256 mismatch for ${id}/${rel} (expected ${expectedSha.slice(0, 12)}, got ${actualSha.slice(0, 12)})`);
				}
			}
			const dstPath = `${stagingDir}/${rel}`;
			const dstParent = parentDirOf(dstPath);
			if (dstParent) H.makeDir(dstParent);
			llm.writeBytes(dstPath, bytes);
			if (onProgress) onProgress({ step: i + 1, total: files.length, file: rel });
		}
		if (!llm.exists(`${stagingDir}/plugin.json`)) {
			throw new Error(`plugin '${id}' is missing plugin.json`);
		}
		writeText(`${stagingDir}/.installed.json`, JSON.stringify({
			id,
			version: entry.version || '',
			registry: registryUrl,
			installedAt: timestampText(),
		}, null, '\t') + '\n');

		const hadOld = llm.exists(targetDir);
		if (hadOld) H.renamePath(targetDir, backupDir);
		try {
			H.renamePath(stagingDir, targetDir);
		} catch (e) {
			if (hadOld && llm.exists(backupDir)) {
				try { H.renamePath(backupDir, targetDir); } catch { /* preserve backup */ }
			}
			throw e;
		}
		if (hadOld && llm.exists(backupDir)) H.removePath(backupDir);
		return { id, path: targetDir, version: entry.version || '' };
	} catch (e) {
		if (llm.exists(stagingDir)) {
			try { H.removePath(stagingDir); } catch { /* best-effort cleanup */ }
		}
		throw e;
	}
}

export function uninstallPlugin(name, { root = llm.root } = {}) {
	const id = validatePluginId(name);
	const targetDir = `${root}/plugins/${id}`;
	if (H.isLink && H.isLink(targetDir)) {
		throw new Error(`plugin '${id}' is a symlink; use unlink instead of uninstall`);
	}
	if (!llm.exists(targetDir)) {
		throw new Error(`plugin '${id}' is not installed`);
	}
	H.removePath(targetDir);
	unregisterPlugin(id);
	return { id };
}

export function linkPluginDir(dir, root = llm.root) {
	const source = stripTrailingSlash(String(dir || ''));
	if (!source) throw new Error('missing plugin directory');
	if (!llm.exists(`${source}/plugin.json`)) throw new Error(`${source} has no plugin.json`);
	if (!llm.exists(`${source}/main.js`) && !llm.exists(`${source}/nodes.js`)) {
		throw new Error(`${source} has neither main.js nor nodes.js`);
	}
	const slash = source.lastIndexOf('/');
	const name = validatePluginId(slash >= 0 ? source.slice(slash + 1) : source);
	const pluginsDir = `${root}/plugins`;
	const entry = `${pluginsDir}/${name}`;
	if (llm.exists(entry) || (H.isLink && H.isLink(entry))) {
		throw new Error(`plugins/${name} already exists`);
	}
	H.makeDir(pluginsDir);
	const ok = H.linkPath(source, entry);
	if (!ok) throw new Error('symlinks are not supported on this platform');
	return { id: name, path: entry, target: source };
}

export function unlinkPluginName(name, root = llm.root) {
	const id = validatePluginId(name);
	const entry = `${root}/plugins/${id}`;
	if (!H.isLink || !H.isLink(entry)) {
		throw new Error(`plugins/${id} is not a symlink`);
	}
	H.removePath(entry);
	unregisterPlugin(id);
	return { id };
}
