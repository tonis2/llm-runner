<*
 Unit and loopback integration tests for `server::http`, `server::tls_util`,
 and `server::async` (TLS 1.3, SHA-256 fingerprint pinning, Bearer auth,
 binary bodies, and concurrent `/health`).

     c3c test --test-noleak --test-filter http
*>
module server::http_test @test;

import grpc::transport;
import llm::host;
import server::async;
import server::http;
import server::tls_util;
import std::core::mem;
import std::core::test;
import std::io::file;
import std::io::path;
import std::net;
import std::thread;

const String TEST_DIR = "build/test_http_tls";
const String TEST_CERT = "build/test_http_tls/cert.pem";
const String TEST_KEY = "build/test_http_tls/key.pem";

macro String send_raw_tls(ushort port, String raw, String pin_hex, bool* pin_ok_out)
{
	*pin_ok_out = true;
	transport::TcpTransport tcp = transport::tcp_connect("127.0.0.1", (int)port, 3000)!!;
	defer tcp.close();
	transport::TlsConfig cfg;
	cfg.init_client({ .insecure_skip_verify = true, .alpn = "http/1.1" })!!;
	defer cfg.free();
	transport::TlsTransport tls;
	tls.init(&cfg, &tcp, "127.0.0.1")!!;
	defer tls.free();
	tls.handshake(3000)!!;
	test::eq(tls.version(), "TLSv1.3");
	char[32] peer = tls.peer_cert_sha256()!!;
	char[32] expected = tls_util::parse_sha256_pin(pin_hex)!!;
	if (!tls_util::constant_time_eq(&peer, &expected))
	{
		*pin_ok_out = false;
		return "";
	}
	http::transport_write_all(&tls, (char[])raw, 3000)!!;
	DString resp;
	resp.tinit(256);
	char[1024] buf;
	while (true)
	{
		sz? n = http::transport_read_wait(&tls, &buf, 2000);
		if (catch n) break;
		if (n <= 0) break;
		resp.append((String)buf[:(usz)n]);
	}
	return resp.str_view();
}

fn void test_http_tls_pin_and_token_utils()
{
	String tok = tls_util::generate_random_token(mem);
	defer free(tok);
	test::eq(tok.len, (sz)64);
	test::eq(tls_util::constant_time_eq((char[])"abc", (char[])"abc"), true);
	test::eq(tls_util::constant_time_eq((char[])"abc", (char[])"abd"), false);
	test::eq(tls_util::constant_time_eq((char[])"abc", (char[])"ab"), false);

	char[32] digest;
	foreach (i, &b : digest) *b = (char)i;
	String hex = tls_util::format_sha256_hex(mem, digest);
	defer free(hex);
	char[32] parsed = tls_util::parse_sha256_pin(string::tformat("sha256:%s", hex))!!;
	test::eq((String)parsed[..], (String)digest[..]);
	test::@error(tls_util::parse_sha256_pin("sha256:bad"), tls_util::INVALID_PIN);
}

fn void test_http_async_tls_auth_pin_binary_and_health()
{
	(void)path::rmtree((path::Path)TEST_DIR);
	defer (void)path::rmtree((path::Path)TEST_DIR);
	tls_util::ensure_self_signed_cert(TEST_CERT, TEST_KEY, { "127.0.0.1" })!!;
	String fp = tls_util::cert_file_fingerprint(tmem, TEST_CERT)!!;
	char[] cert_pem = file::load(tmem, TEST_CERT)!!;
	char[] key_pem = file::load(tmem, TEST_KEY)!!;

	async::AsyncServer srv;
	srv.start({
		.bind = "127.0.0.1",
		.port = 0,
		.use_tls = true,
		.cert_pem = (String)cert_pem,
		.key_pem = (String)key_pem,
		.auth_token = "secret123",
	})!!;
	defer srv.stop();
	ushort port = srv.local_port()!!;

	bool pin_ok = false;

	// 1. Wrong pin must fail before any HTTP bytes hit the server.
	String bad_pin = "sha256:0000000000000000000000000000000000000000000000000000000000000000";
	(void)send_raw_tls(port, "GET /info HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret123\r\nConnection: close\r\n\r\n", bad_pin, &pin_ok);
	test::eq(pin_ok, false);
	test::@error(srv.pop_request(100), async::EMPTY);

	// 2. Missing Bearer token returns 401 without reaching main thread.
	String unauth = send_raw_tls(port, "GET /info HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", fp, &pin_ok);
	test::eq(pin_ok, true);
	test::eq(unauth.starts_with("HTTP/1.1 401 Unauthorized"), true);
	test::@error(srv.pop_request(100), async::EMPTY);

	// 3. Valid token + binary payload with NUL bytes + query string.
	char[4] bin = { 0x00, 0x01, 0x7f, 0xff };
	DString raw_req;
	raw_req.tinit(256);
	raw_req.append("POST /uploads?name=a.bin HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret123\r\nContent-Type: application/octet-stream\r\nContent-Length: 4\r\nConnection: close\r\n\r\n");
	raw_req.append((String)bin[..]);

	// Open client, send, hold request unanswered, and verify /health still answers 200.
	transport::TcpTransport tcp = transport::tcp_connect("127.0.0.1", (int)port, 3000)!!;
	defer tcp.close();
	transport::TlsConfig cfg;
	cfg.init_client({ .insecure_skip_verify = true, .alpn = "http/1.1" })!!;
	defer cfg.free();
	transport::TlsTransport tls;
	tls.init(&cfg, &tcp, "127.0.0.1")!!;
	defer tls.free();
	tls.handshake(3000)!!;
	http::transport_write_all(&tls, (char[])raw_req.str_view(), 3000)!!;

	async::PendingReq pending = srv.pop_request(2000)!!;
	test::eq(pending.req.method, "POST");
	test::eq(pending.req.path, "/uploads");
	test::eq(pending.req.query, "name=a.bin");
	test::eq(pending.req.content_type, "application/octet-stream");
	test::eq((String)pending.req.body, (String)bin[..]);
	pending.req.free_with(srv.wire);

	String health = send_raw_tls(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", fp, &pin_ok);
	test::eq(pin_ok, true);
	test::eq(health.starts_with("HTTP/1.1 200 OK"), true);
	test::eq(health.contains(`{"ok":true}`), true);

	srv.respond(pending.id, 202, "application/json", (char[])`{"id":"1"}`);
	DString resp;
	resp.tinit(256);
	char[1024] rbuf;
	while (true)
	{
		sz? n = http::transport_read_wait(&tls, &rbuf, 2000);
		if (catch n) break;
		if (n <= 0) break;
		resp.append((String)rbuf[:(usz)n]);
	}
	test::eq(resp.str_view().starts_with("HTTP/1.1 202 Accepted"), true);
	test::eq(resp.str_view().contains(`{"id":"1"}`), true);
}

struct RedirectServerState
{
	transport::TcpListener* ln;
	bool saw_new;
}

fn void test_http_client_follows_relative_redirect()
{
	transport::TcpListener ln = transport::tcp_listen("127.0.0.1", 0, 8)!!;
	defer ln.close();
	ushort port = ln.local_port()!!;

	RedirectServerState state = { .ln = &ln };
	thread::Thread worker;
	worker.create(fn int(void* arg) {
		@pool_init(mem, 16 * 1024)
		{
			RedirectServerState* s = (RedirectServerState*)arg;
			char[512] buf;
			for (int hop = 0; hop < 2; hop++)
			{
				Poll[1] p = { { .socket = s.ln.native_fd(), .events = PollSubscribe.ANY_READ } };
				bool got = false;
				for (int tries = 0; tries < 40; tries++)
				{
					ulong ready = net::poll_ms(&p, 50) ?? 0;
					if (ready > 0) { got = true; break; }
				}
				if (!got) break;
				if (try cli = s.ln.accept())
				{
					sz n = http::transport_read_wait(&cli, &buf, 2000) ?? 0;
					String req = n > 0 ? (String)buf[:(usz)n] : "";
					if (hop == 0)
					{
						String r1 = "HTTP/1.1 302 Found\r\nLocation: /new\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
						(void)http::transport_write_all(&cli, (char[])r1, 2000);
					}
					else
					{
						s.saw_new = req.starts_with("GET /new HTTP/1.1");
						String r2 = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
						(void)http::transport_write_all(&cli, (char[])r2, 2000);
					}
					cli.close();
				}
			}
		};
		return 0;
	}, &state)!!;

	llm::host::HttpResult res;
	res.headers.init(mem);
	defer res.free_with(mem);
	llm::host::http_fetch_sync(mem, string::tformat("http://127.0.0.1:%d/old", (int)port), &res);
	(void)worker.join();
	test::eq(res.ok, true);
	test::eq(res.status, 200);
	test::eq(state.saw_new, true);
	test::eq((String)res.body, "ok");
}
