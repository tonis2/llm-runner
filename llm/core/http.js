// Non-blocking HTTP/HTTPS client over `__llm.httpStart / httpPoll / httpCancel`.
// Polls via `three.nextFrame()` inside Studio so the window stays live while
// talking to a remote `llm-runner serve` instance, and sleeps on the native
// condition variable when running headless.

const H = globalThis.__llm;

export function encodeQueryComponent(text) {
	const s = String(text ?? '');
	let out = '';
	for (const ch of s) {
		const c = ch.codePointAt(0);
		if ((c >= 0x30 && c <= 0x39) || (c >= 0x41 && c <= 0x5a) || (c >= 0x61 && c <= 0x7a)
			|| c === 0x2d || c === 0x5f || c === 0x2e || c === 0x7e) {
			out += ch;
		} else {
			let bytes;
			if (c < 0x80) bytes = [c];
			else if (c < 0x800) bytes = [0xc0 | (c >> 6), 0x80 | (c & 0x3f)];
			else if (c < 0x10000) bytes = [0xe0 | (c >> 12), 0x80 | ((c >> 6) & 0x3f), 0x80 | (c & 0x3f)];
			else bytes = [0xf0 | (c >> 18), 0x80 | ((c >> 12) & 0x3f), 0x80 | ((c >> 6) & 0x3f), 0x80 | (c & 0x3f)];
			for (const b of bytes) out += `%${b.toString(16).toUpperCase().padStart(2, '0')}`;
		}
	}
	return out;
}

export function decodeQueryComponent(text) {
	const s = String(text ?? '').replace(/\+/g, ' ');
	const bytes = [];
	for (let i = 0; i < s.length; i++) {
		if (s[i] === '%' && i + 2 < s.length) {
			const h = s.slice(i + 1, i + 3);
			if (/^[0-9a-fA-F]{2}$/.test(h)) {
				bytes.push(parseInt(h, 16));
				i += 2;
				continue;
			}
		}
		const c = s.codePointAt(i);
		if (c >= 0x10000) i++;
		if (c < 0x80) bytes.push(c);
		else if (c < 0x800) bytes.push(0xc0 | (c >> 6), 0x80 | (c & 0x3f));
		else if (c < 0x10000) bytes.push(0xe0 | (c >> 12), 0x80 | ((c >> 6) & 0x3f), 0x80 | (c & 0x3f));
		else bytes.push(0xf0 | (c >> 18), 0x80 | ((c >> 12) & 0x3f), 0x80 | ((c >> 6) & 0x3f), 0x80 | (c & 0x3f));
	}
	return decodeUtf8(new Uint8Array(bytes));
}

export function decodeUtf8(bytes) {
	if (!bytes || bytes.length === 0) return '';
	const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
	let out = '';
	for (let i = 0; i < u8.length;) {
		const b = u8[i++];
		if (b < 0x80) {
			out += String.fromCharCode(b);
		} else if ((b & 0xe0) === 0xc0 && i < u8.length) {
			const c = ((b & 0x1f) << 6) | (u8[i++] & 0x3f);
			out += String.fromCharCode(c);
		} else if ((b & 0xf0) === 0xe0 && i + 1 < u8.length) {
			const c = ((b & 0x0f) << 12) | ((u8[i++] & 0x3f) << 6) | (u8[i++] & 0x3f);
			out += String.fromCharCode(c);
		} else if ((b & 0xf8) === 0xf0 && i + 2 < u8.length) {
			const c = ((b & 0x07) << 18) | ((u8[i++] & 0x3f) << 12) | ((u8[i++] & 0x3f) << 6) | (u8[i++] & 0x3f);
			out += String.fromCodePoint(c);
		} else {
			out += '\ufffd';
		}
	}
	return out;
}

function hasFrameLoop() {
	return globalThis.__llm_ui === true && typeof three !== 'undefined' && typeof three.nextFrame === 'function';
}

export async function httpRequest({ method = 'GET', url, headers = {}, body = null, timeoutMs = 60000, tls = null, signal = null }) {
	const id = H.httpStart({ method, url, headers, body, timeoutMs, tls });
	const useFrames = hasFrameLoop();
	try {
		while (true) {
			if (signal && signal.aborted) {
				H.httpCancel(id);
				const err = new Error('request aborted');
				err.aborted = true;
				throw err;
			}
			const r = H.httpPoll(id, useFrames ? 0 : 20);
			if (r) {
				if (!r.ok) {
					const err = new Error(r.error || `HTTP request failed: ${url}`);
					err.peerSha256 = r.peerSha256 || '';
					err.network = true;
					throw err;
				}
				return r;
			}
			if (useFrames) await three.nextFrame();
		}
	} catch (e) {
		if (!e.network && !e.aborted) H.httpCancel(id);
		throw e;
	}
}

export async function httpJson(url, opts = {}) {
	const headers = { ...(opts.headers ?? {}) };
	let body = opts.body ?? null;
	if (body !== null && typeof body === 'object' && !ArrayBuffer.isView(body)) {
		body = JSON.stringify(body);
		if (!Object.keys(headers).some((k) => k.toLowerCase() === 'content-type')) {
			headers['Content-Type'] = 'application/json';
		}
	}
	const r = await httpRequest({ ...opts, url, headers, body });
	const text = decodeUtf8(r.body);
	let data = null;
	if (text.length > 0) {
		try {
			data = JSON.parse(text);
		} catch {
			if (r.status >= 200 && r.status < 300) {
				throw new Error(`invalid JSON from ${url}`);
			}
		}
	}
	if (r.status < 200 || r.status >= 300) {
		const msg = (data && data.error) ? data.error : (text || `HTTP ${r.status}`);
		const err = new Error(msg);
		err.status = r.status;
		err.data = data;
		err.peerSha256 = r.peerSha256 || '';
		throw err;
	}
	return { status: r.status, headers: r.headers, data, peerSha256: r.peerSha256 };
}

export async function httpBytes(url, opts = {}) {
	const r = await httpRequest({ ...opts, url });
	if (r.status < 200 || r.status >= 300) {
		let msg = `HTTP ${r.status}`;
		try {
			const text = decodeUtf8(r.body);
			const parsed = JSON.parse(text);
			if (parsed && parsed.error) msg = parsed.error;
			else if (text) msg = text;
		} catch { /* binary error body */ }
		const err = new Error(msg);
		err.status = r.status;
		err.peerSha256 = r.peerSha256 || '';
		throw err;
	}
	return { status: r.status, headers: r.headers, bytes: r.body, peerSha256: r.peerSha256 };
}
