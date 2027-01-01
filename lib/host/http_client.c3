<*
 Non-blocking HTTP/1.1 + HTTPS (TLS 1.3 / 1.2) client worker pool for `__llm`.

 Requests run on a small background worker pool so the Studio UI keeps drawing
 while polling jobs or uploading/downloading assets. All cross-thread state is
 allocated with `allocators::LIBC_ALLOCATOR`.
*>
module llm::host;

import fastjs::js;
import fastjs::js::opt;
import grpc::transport;
import server::http;
import server::tls_util;
import std::collections::list;
import std::core::mem::allocators;
import std::io;
import std::net::url;
import std::thread;
import std::time;
import std::time::clock;

const usz HTTP_CLIENT_WORKERS = 4;
const usz MAX_RESP_HEADERS = 64 * 1024;
const usz MAX_RESP_BODY = 512 * 1024 * 1024;

struct HttpHeaderKV
{
	String name;
	String value;
}

fn void HttpHeaderKV.free_with(&self, Allocator a)
{
	if (self.name.len > 0) alloc::free(a, self.name.ptr);
	if (self.value.len > 0) alloc::free(a, self.value.ptr);
}

struct HttpJob
{
	ulong id;
	String method;
	String url;
	List {HttpHeaderKV} headers;
	char[] body;
	long timeout_ms;
	String ca_pem;
	String pin_sha256;
	String server_name;
	bool insecure_skip_verify;
	bool cancelled;
}

fn void HttpJob.free_with(&self, Allocator a)
{
	if (self.method.len > 0) alloc::free(a, self.method.ptr);
	if (self.url.len > 0) alloc::free(a, self.url.ptr);
	foreach (&h : self.headers) h.free_with(a);
	self.headers.free();
	if (self.body.len > 0) alloc::free(a, self.body.ptr);
	if (self.ca_pem.len > 0) alloc::free(a, self.ca_pem.ptr);
	if (self.pin_sha256.len > 0) alloc::free(a, self.pin_sha256.ptr);
	if (self.server_name.len > 0) alloc::free(a, self.server_name.ptr);
	*self = {};
}

struct HttpResult
{
	ulong id;
	bool done;
	bool ok;
	bool cancelled;
	int status;
	List {HttpHeaderKV} headers;
	char[] body;
	String error;
	String peer_sha256;
}

fn void HttpResult.free_with(&self, Allocator a)
{
	foreach (&h : self.headers) h.free_with(a);
	self.headers.free();
	if (self.body.len > 0) alloc::free(a, self.body.ptr);
	if (self.error.len > 0) alloc::free(a, self.error.ptr);
	if (self.peer_sha256.len > 0) alloc::free(a, self.peer_sha256.ptr);
	*self = {};
}

struct HttpClientPool
{
	Allocator wire;
	Mutex mu;
	ConditionVariable work_cv;
	ConditionVariable done_cv;
	List {HttpJob*} queue;
	List {HttpResult*} results;
	Thread[HTTP_CLIENT_WORKERS] workers;
	ulong next_id;
	bool started;
	bool stopping;
}

HttpClientPool http_pool;

fn bool http_header_eq(String a, String lower_b) @local
{
	if (a.len != lower_b.len) return false;
	foreach (i, c : a)
	{
		char lc = (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
		if (lc != lower_b[i]) return false;
	}
	return true;
}

fn String http_trim(String s) @local
{
	usz start = 0;
	while (start < s.len && (s[start] == ' ' || s[start] == '\t' || s[start] == '\r')) start++;
	usz end = s.len;
	while (end > start && (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\r')) end--;
	return s[start:end - start];
}

struct BufferedReader @local
{
	transport::Transport t;
	char[8192] buf;
	usz pos;
	usz len;
	Clock started;
	long timeout_ms;
}

fn long BufferedReader.remain(&self)
{
	long r = self.timeout_ms - self.started.to_now().to_ms();
	return r > 0 ? r : 0;
}

fn sz? BufferedReader.fill(&self)
{
	long r = self.remain();
	if (r <= 0) return http::TIMEOUT~;
	sz n = http::transport_read_wait(self.t, self.buf[..], r)!;
	if (n <= 0) return http::READ_ERROR~;
	self.pos = 0;
	self.len = (usz)n;
	return n;
}

fn char? BufferedReader.read_byte(&self)
{
	if (self.pos >= self.len) self.fill()!;
	return self.buf[self.pos++];
}

fn sz? BufferedReader.read_some(&self, char[] dst)
{
	if (self.pos < self.len)
	{
		usz avail = self.len - self.pos;
		usz take = dst.len < avail ? dst.len : avail;
		mem::copy(dst.ptr, &self.buf[self.pos], (sz)take);
		self.pos += take;
		return (sz)take;
	}
	long r = self.remain();
	if (r <= 0) return http::TIMEOUT~;
	return http::transport_read_wait(self.t, dst, r);
}

fn void? BufferedReader.read_exact(&self, char[] dst)
{
	usz off = 0;
	while (off < dst.len)
	{
		sz n = self.read_some(dst[off..])!;
		if (n <= 0) return http::READ_ERROR~;
		off += (usz)n;
	}
}

fn String? BufferedReader.read_line(&self, Allocator a, usz max_len)
{
	DString out;
	out.init(a, 64);
	defer catch out.free();
	while (true)
	{
		char c = self.read_byte()!;
		if (c == '\n') break;
		if ((usz)out.len() >= max_len) return http::REQUEST_TOO_LARGE~;
		if (c != '\r') out.append_char(c);
	}
	return out.str_view();
}

fn void? read_chunked_body(BufferedReader* br, Allocator a, char[]* out_body) @local
{
	DString acc;
	acc.init(a, 4096);
	defer catch acc.free();
	while (true)
	{
		String line = br.read_line(tmem, 4096)!;
		usz size_end = line.len;
		for (usz i = 0; i < line.len; i++)
		{
			if (line[i] == ';' || line[i] == ' ' || line[i] == '\t') { size_end = i; break; }
		}
		String hex = line[:size_end].trim();
		if (hex.len == 0) return http::BAD_REQUEST~;
		usz chunk_len = 0;
		foreach (c : hex)
		{
			usz digit;
			switch
			{
				case c >= '0' && c <= '9': digit = (usz)(c - '0');
				case c >= 'a' && c <= 'f': digit = (usz)(c - 'a' + 10);
				case c >= 'A' && c <= 'F': digit = (usz)(c - 'A' + 10);
				default: return http::BAD_REQUEST~;
			}
			if (chunk_len > (MAX_RESP_BODY - digit) / 16) return http::REQUEST_TOO_LARGE~;
			chunk_len = chunk_len * 16 + digit;
		}
		if (chunk_len == 0)
		{
			// Drain optional trailing headers up to the empty line.
			while (true)
			{
				String trailer = br.read_line(tmem, 4096)!;
				if (trailer.len == 0) break;
			}
			break;
		}
		if ((usz)acc.len() + chunk_len > MAX_RESP_BODY) return http::REQUEST_TOO_LARGE~;
		char[] chunk = alloc::new_array(a, char, (sz)chunk_len);
		defer alloc::free(a, chunk.ptr);
		br.read_exact(chunk)!;
		acc.append((String)chunk);
		char[2] crlf;
		br.read_exact(&crlf)!;
	}
	if (acc.len() == 0)
	{
		acc.free();
		*out_body = {};
		return;
	}
	char[] out = alloc::new_array(a, char, acc.len());
	mem::copy(out.ptr, acc.str_view().ptr, acc.len());
	acc.free();
	*out_body = out;
}

fn void fail_result(HttpResult* res, Allocator a, String msg) @local
{
	if (res.error.len > 0) alloc::free(a, res.error.ptr);
	res.error = msg.copy(a);
	res.ok = false;
}

fn String resolve_redirect_url(Allocator a, String current_url, String location) @local
{
	String loc = http_trim(location);
	if (loc.contains("://")) return loc.copy(a);
	url::Url? cur = url::parse(tmem, current_url);
	if (catch cur) return loc.copy(a);
	String scheme = cur.scheme.len > 0 ? cur.scheme : "https";
	bool is_https = scheme == "https";
	int default_port = is_https ? 443 : 80;
	int port = cur.port > 0 ? cur.port : default_port;
	bool ipv6 = cur.host.contains(":") && !cur.host.starts_with("[");
	DString origin;
	origin.tinit(128);
	origin.appendf("%s://", scheme);
	if (ipv6) { origin.appendf("[%s]", cur.host); }
	else { origin.append(cur.host); }
	if (port != default_port) origin.appendf(":%d", port);

	if (loc.starts_with("//")) return string::format(a, "%s:%s", scheme, loc);
	if (loc.starts_with("/")) return string::format(a, "%s%s", origin.str_view(), loc);
	String base_path = cur.path.len > 0 ? cur.path : "/";
	sz cut = base_path.len;
	while (cut > 0 && base_path[cut - 1] != '/') cut--;
	return string::format(a, "%s%s%s", origin.str_view(), base_path[:cut], loc);
}

fn bool same_origin(String a_url, String b_url) @local
{
	url::Url? a = url::parse(tmem, a_url);
	url::Url? b = url::parse(tmem, b_url);
	if (catch a) return false;
	if (catch b) return false;
	String sa = a.scheme.len > 0 ? a.scheme : "https";
	String sb = b.scheme.len > 0 ? b.scheme : "https";
	if (!http_header_eq(sa, sb)) return false;
	if (a.host.len != b.host.len) return false;
	foreach (i, c : a.host)
	{
		char lc = (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
		char rc = (b.host[i] >= 'A' && b.host[i] <= 'Z') ? (char)(b.host[i] + 32) : b.host[i];
		if (lc != rc) return false;
	}
	int def_p = sa == "https" ? 443 : 80;
	int pa = a.port > 0 ? a.port : def_p;
	int pb = b.port > 0 ? b.port : def_p;
	return pa == pb;
}

fn void execute_http_job(HttpJob* job, HttpResult* res, Allocator a) @local => @pool()
{
	long timeout_ms = job.timeout_ms > 0 ? job.timeout_ms : 60_000;
	Clock started = clock::now();
	String cur_url = job.url.tcopy();
	String cur_method = job.method.tcopy();
	bool send_body = job.body.len > 0;
	bool strip_auth = false;

	for (int hop = 0; hop <= 5; hop++)
	{
		execute_http_once(job, cur_url, cur_method, send_body, strip_auth, res, a, timeout_ms, started);
		if (!res.ok) return;
		bool is_redirect = res.status == 301 || res.status == 302 || res.status == 303 || res.status == 307 || res.status == 308;
		if (!is_redirect || job.pin_sha256.len > 0) return;

		String location = "";
		foreach (h : res.headers)
		{
			if (http_header_eq(h.name, "location"))
			{
				location = h.value.tcopy();
				break;
			}
		}
		if (location.len == 0) return;
		if (hop == 5)
		{
			fail_result(res, a, "too many HTTP redirects");
			return;
		}
		String next_url = resolve_redirect_url(tmem, cur_url, location);
		if (!same_origin(cur_url, next_url)) strip_auth = true;
		if (res.status == 303 || ((res.status == 301 || res.status == 302) && cur_method == "POST"))
		{
			cur_method = "GET";
			send_body = false;
		}
		// Reset intermediate response before issuing the next hop.
		foreach (&h : res.headers) h.free_with(a);
		res.headers.clear();
		if (res.body.len > 0)
		{
			alloc::free(a, res.body.ptr);
			res.body = {};
		}
		if (res.peer_sha256.len > 0)
		{
			alloc::free(a, res.peer_sha256.ptr);
			res.peer_sha256 = "";
		}
		res.status = 0;
		res.ok = false;
		cur_url = next_url;
	}
}

<*
 Run a single HTTP/HTTPS GET synchronously for tests and internal callers.

 @param [&inout] a : "Allocator for response buffers"
 @param [in] url_str : "HTTP or HTTPS URL"
 @param [inout] res : "Populated response; caller frees via res.free_with(a)"
*>
fn void http_fetch_sync(Allocator a, String url_str, HttpResult* res)
{
	HttpJob job = {
		.method = "GET",
		.url = url_str,
		.timeout_ms = 10_000,
	};
	execute_http_job(&job, res, a);
}

fn void execute_http_once(HttpJob* job, String url_str, String method, bool send_body, bool strip_auth, HttpResult* res, Allocator a, long timeout_ms, Clock started) @local => @pool()
{
	url::Url? parsed = url::parse(tmem, url_str);
	if (catch err = parsed)
	{
		fail_result(res, a, string::tformat("invalid URL '%s': %s", url_str, err));
		return;
	}
	String scheme = parsed.scheme.len > 0 ? parsed.scheme : "https";
	bool is_https = scheme == "https";
	if (!is_https && scheme != "http")
	{
		fail_result(res, a, string::tformat("unsupported URL scheme '%s'", scheme));
		return;
	}
	if (parsed.host.len == 0)
	{
		fail_result(res, a, string::tformat("URL '%s' has no host", url_str));
		return;
	}
	int port = parsed.port > 0 ? parsed.port : (is_https ? 443 : 80);

	// Validate pin syntax before opening a socket.
	bool has_pin = job.pin_sha256.len > 0;
	char[32] expected_pin;
	if (has_pin)
	{
		char[32]? p = tls_util::parse_sha256_pin(job.pin_sha256);
		if (catch p)
		{
			fail_result(res, a, string::tformat("invalid TLS pin '%s'", job.pin_sha256));
			return;
		}
		expected_pin = p;
	}

	transport::TcpTransport? tcp_res = transport::tcp_connect(parsed.host, port, timeout_ms < 15_000 ? timeout_ms : 15_000);
	if (catch err = tcp_res)
	{
		fail_result(res, a, string::tformat("could not connect to %s:%d (%s)", parsed.host, port, err));
		return;
	}
	transport::TcpTransport* tcp = alloc::new(a, transport::TcpTransport);
	*tcp = tcp_res;
	transport::TlsConfig* tls_cfg = null;
	transport::TlsTransport* tls = null;
	defer
	{
		if (tls != null) { tls.free(); alloc::free(a, tls); }
		else { tcp.close(); }
		alloc::free(a, tcp);
		if (tls_cfg != null) { tls_cfg.free(); alloc::free(a, tls_cfg); }
	}

	transport::Transport wire_t = (transport::Transport)tcp;
	if (is_https)
	{
		tls_cfg = alloc::new(a, transport::TlsConfig);
		transport::TlsClientOptions tls_opts = {
			.alpn = "http/1.1",
		};
		if (has_pin)
		{
			tls_opts.insecure_skip_verify = true;
		}
		else if (job.ca_pem.len > 0)
		{
			tls_opts.ca_pem = job.ca_pem;
		}
		else if (job.insecure_skip_verify)
		{
			tls_opts.insecure_skip_verify = true;
		}
		if (catch err = tls_cfg.init_client(tls_opts))
		{
			String why = tls_cfg.last_error();
			fail_result(res, a, why.len > 0 ? why : string::tformat("TLS config failed (%s)", err));
			return;
		}
		tls = alloc::new(a, transport::TlsTransport);
		String sni = job.server_name.len > 0 ? job.server_name : parsed.host;
		if (catch err = tls.init(tls_cfg, tcp, sni))
		{
			String why = tls.last_error();
			fail_result(res, a, why.len > 0 ? why : string::tformat("TLS session failed (%s)", err));
			return;
		}
		long remain = timeout_ms - started.to_now().to_ms();
		if (remain <= 0)
		{
			fail_result(res, a, "TLS handshake timed out");
			return;
		}
		if (catch err = tls.handshake(remain))
		{
			String why = tls.last_error();
			if (try peer = tls.peer_cert_sha256())
			{
				String hex = tls_util::format_sha256_hex(tmem, peer);
				res.peer_sha256 = string::format(a, "sha256:%s", hex);
			}
			fail_result(res, a, why.len > 0 ? why : string::tformat("TLS handshake failed (%s)", err));
			return;
		}
		char[32]? peer_opt = tls.peer_cert_sha256();
		if (catch err = peer_opt)
		{
			fail_result(res, a, string::tformat("could not read server certificate fingerprint (%s)", err));
			return;
		}
		String peer_hex = tls_util::format_sha256_hex(tmem, peer_opt);
		res.peer_sha256 = string::format(a, "sha256:%s", peer_hex);

		// Strict pin verification before any HTTP header or Bearer token leaves the client.
		if (has_pin && !tls_util::constant_time_eq(&peer_opt, &expected_pin))
		{
			String exp_hex = tls_util::format_sha256_hex(tmem, expected_pin);
			fail_result(res, a, string::tformat("TLS fingerprint mismatch: expected sha256:%s, got sha256:%s", exp_hex, peer_hex));
			return;
		}
		wire_t = (transport::Transport)tls;
	}

	// Build HTTP/1.1 request head.
	DString req_head;
	req_head.tinit(512);
	String target_path = parsed.path.len > 0 ? parsed.path : "/";
	if (parsed.query.len > 0)
	{
		req_head.appendf("%s %s?%s HTTP/1.1\r\n", method, target_path, parsed.query);
	}
	else
	{
		req_head.appendf("%s %s HTTP/1.1\r\n", method, target_path);
	}

	bool has_host = false;
	bool has_cl = false;
	bool has_conn = false;
	foreach (h : job.headers)
	{
		if (strip_auth && http_header_eq(h.name, "authorization")) continue;
		if (http_header_eq(h.name, "host")) has_host = true;
		if (http_header_eq(h.name, "content-length")) has_cl = true;
		if (http_header_eq(h.name, "connection")) has_conn = true;
	}
	if (!has_host)
	{
		bool ipv6 = parsed.host.contains(":") && !parsed.host.starts_with("[");
		int default_port = is_https ? 443 : 80;
		if (port != default_port)
		{
			if (ipv6) { req_head.appendf("Host: [%s]:%d\r\n", parsed.host, port); }
			else { req_head.appendf("Host: %s:%d\r\n", parsed.host, port); }
		}
		else
		{
			if (ipv6) { req_head.appendf("Host: [%s]\r\n", parsed.host); }
			else { req_head.appendf("Host: %s\r\n", parsed.host); }
		}
	}
	foreach (h : job.headers)
	{
		if (strip_auth && http_header_eq(h.name, "authorization")) continue;
		req_head.appendf("%s: %s\r\n", h.name, h.value);
	}
	usz body_len = send_body ? job.body.len : 0;
	if (!has_cl && (body_len > 0 || method == "POST" || method == "PUT" || method == "PATCH"))
	{
		req_head.appendf("Content-Length: %d\r\n", body_len);
	}
	if (!has_conn) req_head.append("Connection: close\r\n");
	req_head.append("\r\n");

	long w_remain = timeout_ms - started.to_now().to_ms();
	if (w_remain <= 0)
	{
		fail_result(res, a, "failed to send HTTP request");
		return;
	}
	if (catch err = http::transport_write_all(wire_t, (char[])req_head.str_view(), w_remain))
	{
		fail_result(res, a, "failed to send HTTP request");
		return;
	}
	if (body_len > 0)
	{
		w_remain = timeout_ms - started.to_now().to_ms();
		if (w_remain <= 0)
		{
			fail_result(res, a, "failed to send HTTP request body");
			return;
		}
		if (catch err = http::transport_write_all(wire_t, job.body, w_remain))
		{
			fail_result(res, a, "failed to send HTTP request body");
			return;
		}
	}

	BufferedReader br = { .t = wire_t, .started = started, .timeout_ms = timeout_ms };
	String? status_line = br.read_line(tmem, 4096);
	if (catch err = status_line)
	{
		fail_result(res, a, string::tformat("failed reading HTTP response status (%s)", err));
		return;
	}
	if (try sp1 = status_line.index_of(" "))
	{
		String rest = status_line[sp1 + 1..].trim();
		int code = 0;
		for (usz i = 0; i < rest.len && i < 3; i++)
		{
			char c = rest[i];
			if (c < '0' || c > '9') break;
			code = code * 10 + (int)(c - '0');
		}
		if (code == 0)
		{
			fail_result(res, a, string::tformat("invalid HTTP status line '%s'", status_line));
			return;
		}
		res.status = code;
	}
	else
	{
		fail_result(res, a, string::tformat("invalid HTTP status line '%s'", status_line));
		return;
	}

	usz hdr_bytes = 0;
	bool has_length = false;
	usz content_length = 0;
	bool chunked = false;
	while (true)
	{
		String? line = br.read_line(tmem, 8192);
		if (catch err = line)
		{
			fail_result(res, a, string::tformat("failed reading HTTP response headers (%s)", err));
			return;
		}
		if (line.len == 0) break;
		hdr_bytes += line.len + 2;
		if (hdr_bytes > MAX_RESP_HEADERS)
		{
			fail_result(res, a, "HTTP response headers too large");
			return;
		}
		if (try colon = line.index_of(":"))
		{
			String name = http_trim(line[:colon]);
			String val = http_trim(line[colon + 1..]);
			res.headers.push({ .name = name.copy(a), .value = val.copy(a) });
			if (http_header_eq(name, "content-length"))
			{
				usz cl = 0;
				bool valid = val.len > 0;
				foreach (c : val)
				{
					if (c < '0' || c > '9') { valid = false; break; }
					if (cl > (MAX_RESP_BODY - (usz)(c - '0')) / 10)
					{
						fail_result(res, a, "HTTP response body too large");
						return;
					}
					cl = cl * 10 + (usz)(c - '0');
				}
				if (valid) { has_length = true; content_length = cl; }
			}
			else if (http_header_eq(name, "transfer-encoding") && val.contains("chunked"))
			{
				chunked = true;
			}
		}
	}

	if (method == "HEAD" || res.status == 204 || res.status == 304)
	{
		res.ok = true;
		return;
	}
	if (chunked)
	{
		if (catch err = read_chunked_body(&br, a, &res.body))
		{
			fail_result(res, a, string::tformat("failed reading chunked HTTP body (%s)", err));
			return;
		}
	}
	else if (has_length)
	{
		if (content_length > 0)
		{
			char[] buf = alloc::new_array(a, char, (sz)content_length);
			if (catch err = br.read_exact(buf))
			{
				alloc::free(a, buf.ptr);
				fail_result(res, a, string::tformat("failed reading HTTP body (%s)", err));
				return;
			}
			res.body = buf;
		}
	}
	else
	{
		// Read until clean EOF (Connection: close with no Content-Length).
		DString acc;
		acc.init(a, 4096);
		char[4096] tmp;
		while (true)
		{
			sz? n = br.read_some(&tmp);
			if (catch n) break;
			if (n <= 0) break;
			if ((usz)acc.len() + (usz)n > MAX_RESP_BODY)
			{
				acc.free();
				fail_result(res, a, "HTTP response body too large");
				return;
			}
			acc.append((String)tmp[:(usz)n]);
		}
		if (acc.len() > 0)
		{
			char[] out = alloc::new_array(a, char, acc.len());
			mem::copy(out.ptr, acc.str_view().ptr, acc.len());
			res.body = out;
		}
		acc.free();
	}
	res.ok = true;
}

fn int http_worker_loop(void* arg) @local
{
	HttpClientPool* p = (HttpClientPool*)arg;
	@pool_init(mem, 64 * 1024)
	{
		while (true)
		{
			HttpJob* job = null;
			p.mu.lock();
			while (p.queue.len() == 0 && !p.stopping)
			{
				p.work_cv.wait(&p.mu);
			}
			if (p.queue.len() == 0 && p.stopping)
			{
				p.mu.unlock();
				break;
			}
			job = p.queue[0];
			p.queue.remove_at(0);
			bool cancelled = job.cancelled;
			ulong id = job.id;
			p.mu.unlock();

			if (!cancelled)
			{
				HttpResult* res = alloc::new(p.wire, HttpResult);
				res.id = id;
				res.headers.init(p.wire, 8);
				execute_http_job(job, res, p.wire);

				p.mu.lock();
				bool dropped = false;
				for (sz i = 0; i < p.results.len(); i++)
				{
					if (p.results[i].id == id)
					{
						if (p.results[i].cancelled)
						{
							dropped = true;
							HttpResult* old = p.results[i];
							p.results.remove_at(i);
							old.free_with(p.wire);
							alloc::free(p.wire, old);
						}
						else
						{
							HttpResult* slot = p.results[i];
							res.done = true;
							p.results[i] = res;
							slot.free_with(p.wire);
							alloc::free(p.wire, slot);
						}
						break;
					}
				}
				if (dropped)
				{
					res.free_with(p.wire);
					alloc::free(p.wire, res);
				}
				p.done_cv.broadcast();
				p.mu.unlock();
			}
			job.free_with(p.wire);
			alloc::free(p.wire, job);
		}
	};
	return 0;
}

fn void ensure_http_client() @local
{
	if (http_pool.started) return;
	http_pool = {};
	http_pool.wire = &allocators::LIBC_ALLOCATOR;
	http_pool.queue.init(http_pool.wire, 16);
	http_pool.results.init(http_pool.wire, 16);
	http_pool.mu.init()!!;
	http_pool.work_cv.init()!!;
	http_pool.done_cv.init()!!;
	http_pool.started = true;
	for (usz i = 0; i < HTTP_CLIENT_WORKERS; i++)
	{
		http_pool.workers[i].create(&http_worker_loop, &http_pool)!!;
	}
}

fn void http_client_shutdown()
{
	if (!http_pool.started) return;
	http_pool.mu.lock();
	http_pool.stopping = true;
	http_pool.work_cv.broadcast();
	http_pool.done_cv.broadcast();
	http_pool.mu.unlock();

	for (usz i = 0; i < HTTP_CLIENT_WORKERS; i++) (void)http_pool.workers[i].join();

	foreach (job : http_pool.queue)
	{
		job.free_with(http_pool.wire);
		alloc::free(http_pool.wire, job);
	}
	http_pool.queue.free();
	foreach (res : http_pool.results)
	{
		res.free_with(http_pool.wire);
		alloc::free(http_pool.wire, res);
	}
	http_pool.results.free();
	http_pool.mu.destroy();
	http_pool.work_cv.destroy();
	http_pool.done_cv.destroy();
	http_pool = {};
}

fn String js_opt_str(js::Engine* js, js::Value obj, String key) @local
{
	js::Value? v = js.get(obj, key);
	if (catch v) return "";
	if (v.is_undefined() || v.is_null()) return "";
	return js.text(v, tmem);
}

<*
 `httpStart(opts)` - queue an async HTTP/HTTPS request and return its request id.
 `opts`: `{ method?, url, headers?, body?, timeoutMs?, tls?: { caPem?, pinSha256?, serverName?, insecureSkipVerify? } }`.
*>
fn double? js_http_start(js::Engine* js, js::Value opts)
{
	if (!opts.is_object()) return js.fail("httpStart wants an options object")~;
	ensure_http_client();
	Allocator a = http_pool.wire;

	String url_str = js_opt_str(js, opts, "url");
	if (url_str.len == 0) return js.fail("httpStart needs a url")~;
	String method = js_opt_str(js, opts, "method");
	if (method.len == 0) method = "GET";

	HttpJob* job = alloc::new(a, HttpJob);
	defer catch { job.free_with(a); alloc::free(a, job); }
	job.method = method.copy(a);
	job.url = url_str.copy(a);
	job.headers.init(a, 8);
	job.timeout_ms = 60_000;

	js::Value timeout_val = js.get(opts, "timeoutMs") ?? js::UNDEFINED;
	if (!timeout_val.is_undefined() && !timeout_val.is_null())
	{
		double ms = js.number(timeout_val) ?? 60_000;
		if (ms > 0) job.timeout_ms = (long)ms;
	}

	js::Value headers_val = js.get(opts, "headers") ?? js::UNDEFINED;
	if (headers_val.is_object())
	{
		js.@each(headers_val; String k, Value v)
		{
			String val_text = js.text(v, tmem);
			job.headers.push({ .name = k.copy(a), .value = val_text.copy(a) });
		}!;
	}

	js::Value body_val = js.get(opts, "body") ?? js::UNDEFINED;
	if (!body_val.is_undefined() && !body_val.is_null())
	{
		char[] raw = js::bytes(body_val);
		if (raw.len > 0)
		{
			job.body = alloc::new_array(a, char, (sz)raw.len);
			mem::copy(job.body.ptr, raw.ptr, (sz)raw.len);
		}
		else if (body_val.is_string())
		{
			String text = js.text(body_val, tmem);
			if (text.len > 0)
			{
				job.body = alloc::new_array(a, char, (sz)text.len);
				mem::copy(job.body.ptr, text.ptr, (sz)text.len);
			}
		}
	}

	js::Value tls_val = js.get(opts, "tls") ?? js::UNDEFINED;
	if (tls_val.is_object())
	{
		String ca = js_opt_str(js, tls_val, "caPem");
		if (ca.len > 0) job.ca_pem = ca.copy(a);
		String pin = js_opt_str(js, tls_val, "pinSha256");
		if (pin.len > 0) job.pin_sha256 = pin.copy(a);
		String sni = js_opt_str(js, tls_val, "serverName");
		if (sni.len > 0) job.server_name = sni.copy(a);
		js::Value insec = js.get(tls_val, "insecureSkipVerify") ?? js::UNDEFINED;
		if (!insec.is_undefined() && insec.is_bool()) job.insecure_skip_verify = insec.as_bool();
	}

	HttpResult* placeholder = alloc::new(a, HttpResult);
	placeholder.headers.init(a, 0);

	http_pool.mu.lock();
	ulong id = ++http_pool.next_id;
	job.id = id;
	placeholder.id = id;
	http_pool.results.push(placeholder);
	http_pool.queue.push(job);
	http_pool.work_cv.signal();
	http_pool.mu.unlock();
	return (double)id;
}

<*
 `httpPoll(id, waitMs?)` - return `null` while in flight, or the completed response
 `{ ok, status, headers, body: Uint8Array, error, peerSha256 }` (consuming the slot).
*>
fn js::Value? js_http_poll(js::Engine* js, double id_num, Opt {double} wait_arg)
{
	if (!http_pool.started) return js::NULL;
	ulong id = (ulong)id_num;
	long wait_ms = (long)wait_arg.or(0);

	HttpResult* done = null;
	http_pool.mu.lock();
	while (true)
	{
		sz found = -1;
		for (sz i = 0; i < http_pool.results.len(); i++)
		{
			if (http_pool.results[i].id == id) { found = i; break; }
		}
		if (found < 0)
		{
			http_pool.mu.unlock();
			return js::NULL;
		}
		if (http_pool.results[found].done)
		{
			done = http_pool.results[found];
			http_pool.results.remove_at(found);
			break;
		}
		if (wait_ms <= 0 || http_pool.stopping)
		{
			http_pool.mu.unlock();
			return js::NULL;
		}
		(void)http_pool.done_cv.wait_timeout(&http_pool.mu, (ulong)wait_ms);
		wait_ms = 0;
	}
	http_pool.mu.unlock();

	defer { done.free_with(http_pool.wire); alloc::free(http_pool.wire, done); }

	js::Value obj = js.object()!;
	js.set(obj, "ok", js::boolean(done.ok))!;
	js.set(obj, "status", js::integer(done.status))!;
	js::Value hdrs = js.object()!;
	foreach (h : done.headers)
	{
		DString lower;
		lower.tinit(h.name.len);
		foreach (c : h.name) lower.append_char((c >= 'A' && c <= 'Z') ? (char)(c + 32) : c);
		js.set(hdrs, lower.str_view(), js.string(h.value)!)!;
	}
	js.set(obj, "headers", hdrs)!;
	js.set(obj, "body", js.typed_copy(UINT8, done.body)!)!;
	js.set(obj, "error", js.string(done.error)!)!;
	js.set(obj, "peerSha256", js.string(done.peer_sha256)!)!;
	return obj;
}

<* `httpCancel(id)` - mark an in-flight request cancelled or discard its finished result. *>
fn void js_http_cancel(double id_num)
{
	if (!http_pool.started) return;
	ulong id = (ulong)id_num;
	http_pool.mu.lock();
	for (sz i = 0; i < http_pool.queue.len(); i++)
	{
		if (http_pool.queue[i].id == id)
		{
			http_pool.queue[i].cancelled = true;
			break;
		}
	}
	for (sz i = 0; i < http_pool.results.len(); i++)
	{
		if (http_pool.results[i].id == id)
		{
			if (http_pool.results[i].done)
			{
				HttpResult* old = http_pool.results[i];
				http_pool.results.remove_at(i);
				old.free_with(http_pool.wire);
				alloc::free(http_pool.wire, old);
			}
			else
			{
				http_pool.results[i].cancelled = true;
			}
			break;
		}
	}
	http_pool.mu.unlock();
}
