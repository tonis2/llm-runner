// Shared output-saving helper so sink nodes work identically locally and on a
// remote `llm-runner serve` instance with `save_to` = server | local | both.

import { llm } from '/core/llm.js';

export function numberedPath(path) {
	if (!path.includes('#')) return path;
	for (let n = 1; ; n++) {
		const p = path.replace('#', String(n));
		if (!llm.exists(p)) return p;
	}
}

export function makeDirFor(path) {
	const slash = path.lastIndexOf('/');
	if (slash > 0) globalThis.__llm.makeDir(path.slice(0, slash));
}

// Write `bytes` to `path` on the server, queue it for local download by the
// Studio client, or both. When run outside a remote job, always writes locally.
export function saveNodeOutput(ctx, { path, bytes, saveTo = 'server', mime = 'application/octet-stream', numberHash = true }) {
	const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	const mode = ctx?.remoteJob ? (saveTo || 'server') : 'local';
	const result = {};
	if (!ctx?.remoteJob || mode === 'server' || mode === 'both') {
		const out = numberHash ? numberedPath(path) : path;
		makeDirFor(out);
		llm.writeBytes(out, u8);
		result.output = out;
	}
	if (ctx?.remoteJob && (mode === 'local' || mode === 'both') && typeof ctx.addArtifact === 'function') {
		ctx.addArtifact({ path, bytes: u8, mime, numberHash, saveLocal: true });
		result.localTarget = path;
	}
	return result;
}
