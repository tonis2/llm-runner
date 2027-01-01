// CLI plugin manager:
//   llm-runner plugins list
//   llm-runner plugins available [--registry url]
//   llm-runner plugins install <name> [--registry url]
//   llm-runner plugins remove <name>
//   llm-runner plugins link <dir>
//   llm-runner plugins unlink <name>

import { llm } from '/core/llm.js';
import {
	listPlugins, listTemplates, readSettings, writeSettings,
	fetchRegistry, installPlugin, uninstallPlugin,
	linkPluginDir, unlinkPluginName, coreVersion,
} from '/core/graph/plugins.js';

llm.plugin({
	name: 'plugins',
	async generate(config) {
		const cmd = String(config.cmd || 'list').toLowerCase();
		const arg = config.arg ? String(config.arg) : '';
		const settings = readSettings();

		switch (cmd) {
			case 'list': {
				const plugins = listPlugins(llm.root, settings);
				const tpls = listTemplates(plugins, llm.root);
				const counts = new Map();
				for (const t of tpls) counts.set(t.plugin, (counts.get(t.plugin) ?? 0) + 1);
				llm.print(`llm-runner plugins (${llm.root}/plugins, core v${coreVersion()}):`);
				for (const p of plugins) {
					if (p.core) continue;
					const tags = [];
					if (p.error) tags.push(`error: ${p.error}`);
					else if (p.enabled === false) tags.push('disabled');
					if (p.linked) tags.push('linked');
					if (p.managed) tags.push('registry');
					const tc = counts.get(p.name) ?? 0;
					if (tc > 0) tags.push(`${tc} template${tc === 1 ? '' : 's'}`);
					const ver = p.version ? `v${p.version}` : '';
					const desc = p.description ? ` — ${p.description}` : '';
					llm.print(`  ${p.name.padEnd(14)} ${ver.padEnd(6)} ${tags.length ? `[${tags.join(', ')}]` : ''}${desc}`);
				}
				return { count: plugins.filter((p) => !p.core).length };
			}
			case 'available': {
				const reg = await fetchRegistry(config.registry || '', settings);
				const installed = new Map(listPlugins(llm.root, settings).map((p) => [p.name, p]));
				llm.print(`Registry: ${reg.url} (core v${reg.coreVersion})`);
				for (const e of reg.plugins) {
					const id = e.id || e.name;
					const cur = installed.get(id);
					let status = 'available';
					if ((e.requires_core ?? 0) > reg.coreVersion) status = `needs core v${e.requires_core}`;
					else if (cur && cur.version === e.version) status = 'installed';
					else if (cur) status = `update ${cur.version || '?'} -> ${e.version || '?'}`;
					const models = Array.isArray(e.models) ? `${e.models.length} model${e.models.length === 1 ? '' : 's'}` : '';
					const tpls = Array.isArray(e.templates) ? `${e.templates.length} tpl` : '';
					const meta = [status, tpls, models].filter(Boolean).join(', ');
					llm.print(`  ${id.padEnd(14)} ${(`v${e.version || '?'}`).padEnd(6)} [${meta}]${e.description ? ` — ${e.description}` : ''}`);
				}
				return { count: reg.plugins.length, url: reg.url };
			}
			case 'install': {
				if (!arg) throw new Error('usage: llm-runner plugins install <name> [--registry url]');
				const reg = await fetchRegistry(config.registry || '', settings);
				const entry = reg.plugins.find((e) => (e.id || e.name) === arg || e.name === arg);
				if (!entry) throw new Error(`plugin '${arg}' not found in ${reg.url}`);
				const id = entry.id || entry.name;
				llm.print(`Installing ${id} v${entry.version || '?'} from ${reg.baseUrl}...`);
				const res = await installPlugin(entry, {
					root: llm.root,
					baseUrl: reg.baseUrl,
					registryUrl: reg.url,
					onProgress({ step, total, file }) {
						llm.print(`  [${step}/${total}] ${file}`);
					},
				});
				if (Array.isArray(settings.disabled_plugins) && settings.disabled_plugins.includes(id)) {
					settings.disabled_plugins = settings.disabled_plugins.filter((n) => n !== id);
					writeSettings(settings);
				}
				llm.print(`Installed ${res.id} -> ${res.path}`);
				if (Array.isArray(entry.templates) && entry.templates.length > 0) {
					llm.print(`Templates: ${entry.templates.map((t) => t.title || t.file).join(', ')}`);
				}
				if (Array.isArray(entry.models) && entry.models.length > 0) {
					llm.print('Models needed:');
					for (const m of entry.models) {
						llm.print(`  - ${m.name}${m.size ? ` (${m.size})` : ''}${m.optional ? ' [optional]' : ''}${m.url ? `: ${m.url}` : ''}`);
					}
				}
				return res;
			}
			case 'remove':
			case 'uninstall': {
				if (!arg) throw new Error('usage: llm-runner plugins remove <name>');
				const res = uninstallPlugin(arg, { root: llm.root });
				if (Array.isArray(settings.disabled_plugins) && settings.disabled_plugins.includes(res.id)) {
					settings.disabled_plugins = settings.disabled_plugins.filter((n) => n !== res.id);
					writeSettings(settings);
				}
				llm.print(`Removed plugin ${res.id}`);
				return res;
			}
			case 'link': {
				if (!arg) throw new Error('usage: llm-runner plugins link <dir>');
				const res = linkPluginDir(arg, llm.root);
				llm.print(`Linked ${res.path} -> ${res.target}`);
				return res;
			}
			case 'unlink': {
				if (!arg) throw new Error('usage: llm-runner plugins unlink <name>');
				const res = unlinkPluginName(arg, llm.root);
				llm.print(`Unlinked plugin ${res.id}`);
				return res;
			}
			default:
				throw new Error(`unknown plugins subcommand '${cmd}' (expected list, available, install, remove, link, unlink)`);
		}
	},
});
