// Screenshot & smoke check for the new plugin-scoped Templates drawer,
// core.note setup card, empty-path warning pill + run preflight, and
// 3-tab Plugin Manager dialog (Browse & Download tab).

import { llm } from '/core/llm.js';
import { app, run } from '/apps/studio/app.js';
import '/apps/studio/main.js';

const frames = async (n) => { for (let i = 0; i < n; i++) await three.nextFrame(); };
const fails = [];
const check = (ok, msg) => {
	llm.print(`ui_plugins_shot: ${ok ? 'ok  ' : 'FAIL'} ${msg}`);
	if (!ok) fails.push(msg);
};

(async () => {
	while (!app.widgets.canvas || !app.widgets.chrome) await frames(1);
	await frames(6);

	// 1. Open Templates drawer and load minimax/minimax-t2v.
	app.drawerTab = 'templates';
	app.widgets.chrome.relayout();
	const mmTpl = app.backend.templates.find((t) => t.id === 'minimax/minimax-t2v');
	check(!!mmTpl, 'found minimax/minimax-t2v template in backend.templates');
	if (mmTpl) {
		await app.actions.openTemplate(mmTpl);
		await frames(6);
		check(!!app.doc.node('setup_note'), 'minimax-t2v has setup_note core.note node');
		await run();
		await frames(4);
		check(app.statusError && app.status.includes('Select a'), `preflight blocked empty path run (${app.status})`);
		three.ui.flush();
		const s1 = three.screenshot('tests/out/ui_minimax_template.png');
		llm.print(`ui_plugins_shot: wrote ${s1.path}`);
	}

	// 2. Open Plugin Manager dialog on Browse & Download tab using local registry.
	const regUrl = globalThis.__llm_config?.registry || '/tmp/test_plugins_repo/registry.json';
	app.actions.openPlugins('browse');
	app.widgets.dialogs.settingsRegistry = regUrl;
	await app.widgets.dialogs.loadRegistry(regUrl);
	await frames(6);
	check(app.widgets.dialogs.registryPlugins.length >= 10, `loaded ${app.widgets.dialogs.registryPlugins.length} registry plugins`);
	three.ui.flush();
	const s2 = three.screenshot('tests/out/ui_plugins_browse.png');
	llm.print(`ui_plugins_shot: wrote ${s2.path}`);

	if (fails.length) throw new Error(`ui_plugins_shot FAILED: ${fails.join('; ')}`);
	llm.print('=== ui_plugins_shot: all ok ===');
	three.quit();
})().catch((e) => {
	llm.print(`ui_plugins_shot ERROR: ${e.stack ?? e}`);
	three.quit();
});
