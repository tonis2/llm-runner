// Local SSH-style TLS fingerprint store (`~/.config/llm-runner/known_hosts.json`)
// for raw IP servers using self-signed certificates.

import { llm } from '/core/llm.js';
import { writeText } from '/core/graph/plugins.js';

const H = globalThis.__llm;

export function knownHostsPath() {
	const home = H.homeDir();
	return home ? `${home}/.config/llm-runner/known_hosts.json` : '';
}

export function hostKeyOf(url) {
	const s = String(url || '').replace(/\/+$/, '');
	const schemeEnd = s.indexOf('://');
	const rest = schemeEnd >= 0 ? s.slice(schemeEnd + 3) : s;
	const slash = rest.indexOf('/');
	const authority = slash >= 0 ? rest.slice(0, slash) : rest;
	const isHttps = s.toLowerCase().startsWith('https://') || schemeEnd < 0;
	if (authority.startsWith('[')) {
		const close = authority.indexOf(']');
		if (close >= 0 && authority.slice(close + 1).startsWith(':')) return authority.toLowerCase();
		return `${authority.toLowerCase()}:${isHttps ? 443 : 80}`;
	}
	return authority.includes(':') ? authority.toLowerCase() : `${authority.toLowerCase()}:${isHttps ? 443 : 80}`;
}

export function readKnownHosts() {
	const path = knownHostsPath();
	if (!path || !llm.exists(path)) return {};
	try {
		const parsed = JSON.parse(llm.readText(path));
		return (parsed && typeof parsed === 'object') ? parsed : {};
	} catch {
		return {};
	}
}

export function saveKnownHosts(hosts) {
	const path = knownHostsPath();
	if (!path) return;
	H.makeDir(path.slice(0, path.lastIndexOf('/')));
	writeText(path, JSON.stringify(hosts, null, '\t') + '\n');
}

export function resolveTlsOptions(remote) {
	if (!remote || !String(remote.url || '').toLowerCase().startsWith('https://')) {
		return null;
	}
	if (remote.ca) {
		return { caPem: llm.readText(remote.ca) };
	}
	if (remote.pin) {
		return { pinSha256: remote.pin };
	}
	const known = readKnownHosts()[hostKeyOf(remote.url)];
	if (known && known.sha256) {
		return { pinSha256: known.sha256, fromKnownHosts: true };
	}
	if (remote.insecure) {
		return { insecureSkipVerify: true };
	}
	return {};
}

export function rememberHost(remote, peerSha256) {
	if (!remote || !peerSha256 || !remote.pin) return;
	const key = hostKeyOf(remote.url);
	const hosts = readKnownHosts();
	hosts[key] = { sha256: peerSha256, updated: new Date().toISOString() };
	saveKnownHosts(hosts);
}
