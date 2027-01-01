// End-to-end check for plugin registry fetch, SHA-256 verification, atomic
// install, hot-loading, plugin-scoped template discovery, and uninstall.
//
// Expects registry exported into /tmp/test_plugins_repo (or config.registry).

import { llm } from '/core/llm.js';
import {
	fetchRegistry, installPlugin, loadPlugin, listPlugins,
	listTemplates, uninstallPlugin,
} from '/core/graph/plugins.js';
import { hasNodeType } from '/core/graph/registry.js';

const H = globalThis.__llm;
const fails = [];
const check = (ok, msg) => {
	llm.print(`plugins_registry: ${ok ? 'ok  ' : 'FAIL'} ${msg}`);
	if (!ok) fails.push(msg);
};

const cfg = globalThis.__llm_config ?? {};
const regUrl = cfg.registry || '/tmp/test_plugins_repo/registry.json';
const testRoot = cfg.test_root || '/tmp/test_llm_root';

(async () => {
	// Prepare clean isolated llm root with core/core.json.
	if (llm.exists(testRoot)) H.removePath(testRoot);
	H.makeDir(`${testRoot}/core`);
	H.makeDir(`${testRoot}/plugins`);
	llm.writeBytes(`${testRoot}/core/core.json`, new Uint8Array([...'{"version":1,"host":7}\n'].map((c) => c.charCodeAt(0))));
	llm.writeBytes(`${testRoot}/core/plugin.json`, new Uint8Array([...'{"name":"core","nodes":"nodes.js"}\n'].map((c) => c.charCodeAt(0))));

	const reg = await fetchRegistry(regUrl, {});
	check(reg.plugins.length >= 10, `fetched registry (${reg.plugins.length} plugins from ${reg.url})`);

	const zEntry = reg.plugins.find((p) => p.id === 'zimage');
	check(!!zEntry && zEntry.files.length > 0 && zEntry.templates.length === 1, 'registry contains zimage with files & template');

	// 1. Tampered SHA-256 must be rejected before committing to plugins/.
	const badEntry = JSON.parse(JSON.stringify(zEntry));
	badEntry.files[0].sha256 = '0'.repeat(64);
	let rejected = false;
	try {
		await installPlugin(badEntry, { root: testRoot, baseUrl: reg.baseUrl, registryUrl: reg.url });
	} catch (e) {
		rejected = String(e.message).includes('SHA-256');
	}
	check(rejected && !llm.exists(`${testRoot}/plugins/zimage`), 'tampered SHA-256 rejected cleanly');

	// 2. Real install into isolated root.
	const inst = await installPlugin(zEntry, { root: testRoot, baseUrl: reg.baseUrl, registryUrl: reg.url });
	check(inst.id === 'zimage' && llm.exists(`${testRoot}/plugins/zimage/.installed.json`), 'installed zimage with .installed.json');

	// 3. Discovery sees zimage and its bundled template (with core.note & empty model paths).
	const plugins = listPlugins(testRoot, {});
	const tpls = listTemplates(plugins, testRoot);
	check(tpls.length === 1 && tpls[0].id === 'zimage/zimage-t2i', `listTemplates discovered zimage/zimage-t2i (${tpls.length})`);
	const tplJson = JSON.parse(llm.readText(tpls[0].path));
	check(tplJson.nodes.some((n) => n.type === 'core.note'), 'template includes core.note setup card');
	check(tplJson.nodes.filter((n) => ['core.vae', 'core.text_encoder', 'zimage.load'].includes(n.type)).every((n) => n.params.path === ''), 'template loader paths are empty');

	// 4. Uninstall removes plugin cleanly (and unregisters nodes).
	uninstallPlugin('zimage', { root: testRoot });
	check(!llm.exists(`${testRoot}/plugins/zimage`), 'uninstallPlugin removed zimage directory');
	check(!hasNodeType('zimage.load'), 'unregisterPlugin cleared zimage.load');

	// 5. Verify hot-load from real llm.root works with core.note present.
	const loaded = await loadPlugin({ ...listPlugins(llm.root, {}).find((p) => p.name === 'zimage'), enabled: true }, llm.root);
	check(loaded && hasNodeType('zimage.load'), 'loadPlugin hot-loads zimage.load');

	H.removePath(testRoot);
	if (fails.length) throw new Error(`plugins_registry FAILED: ${fails.join('; ')}`);
	llm.print('=== plugins_registry: all ok ===');
})().catch((e) => {
	llm.print(`plugins_registry ERROR: ${e.stack ?? e}`);
	throw e;
});
