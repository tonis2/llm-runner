<*
 Non-blocking HTTP/HTTPS server mailbox.

 One accept thread pushes sockets into a bounded queue, a small reader pool
 performs TLS handshakes, parses HTTP/1.1 requests, handles Bearer auth and
 `GET /health` without blocking the GPU thread, and enqueues work for the main
 thread. A single reply thread streams responses back so slow clients never
 stall compute. All cross-thread allocations use `allocators::LIBC_ALLOCATOR`.
*>
module server::async;

import grpc::transport;
import server::http;
import server::tls_util;
import std::collections::list;
import std::core::mem::allocators;
import std::io;
import std::net;
import std::thread;

excuse EMPTY, START_FAILED;

const usz MAX_ACCEPTED = 64;
const usz MAX_PENDING  = 64;
const usz MAX_REPLIES  = 64;
const usz READER_THREADS = 4;

const String UNAUTHORIZED_JSON @local = `{"error":"unauthorized"}`;
const String HEALTH_JSON @local = `{"ok":true}`;
const String BUSY_JSON @local = `{"error":"server busy"}`;

<*
 Heap-allocated connection so `TlsTransport`'s `&self.inner` BIO pointer never moves.
*>
struct Conn @local
{
	transport::TcpTransport tcp;
	transport::TlsTransport tls;
	bool use_tls;
	bool tls_init;
}

fn transport::Transport Conn.transport(&self)
{
	return self.use_tls ? (transport::Transport)&self.tls : (transport::Transport)&self.tcp;
}

fn void Conn.close_and_free(&self, Allocator wire)
{
	if (self.tls_init)
	{
		self.tls.free();
		self.tls_init = false;
	}
	else
	{
		self.tcp.close();
	}
	alloc::free(wire, self);
}

<* Startup options for `AsyncServer`. *>
struct AsyncConfig
{
	String bind;
	uint port;
	bool use_tls;
	String cert_pem;
	String key_pem;
	String auth_token;
}

<* One parsed HTTP request handed to the main thread; answer via `AsyncServer.respond`. *>
struct PendingReq
{
	ulong id;
	http::HttpRequest req;
}

struct InFlightEntry @local
{
	ulong id;
	Conn* conn;
}

struct OutboundReply @local
{
	Conn* conn;
	int status;
	String content_type;
	char[] body;
}

<*
 Threaded HTTP/HTTPS mailbox server. Must stay at a fixed address between
 `start()` and `stop()`.
*>
struct AsyncServer
{
	Allocator wire;
	transport::TcpListener listener;
	transport::TlsConfig tls_cfg;
	bool use_tls;
	String auth_token;
	bool stopping;
	bool started;
	ulong next_id;

	Mutex accepted_mu;
	ConditionVariable accepted_cv;
	transport::TcpTransport[MAX_ACCEPTED] accepted_q;
	usz accepted_head;
	usz accepted_count;

	Mutex incoming_mu;
	ConditionVariable incoming_cv;
	PendingReq[MAX_PENDING] incoming_q;
	usz incoming_head;
	usz incoming_count;

	Mutex in_flight_mu;
	List {InFlightEntry} in_flight;

	Mutex reply_mu;
	ConditionVariable reply_cv;
	OutboundReply[MAX_REPLIES] reply_q;
	usz reply_head;
	usz reply_count;

	Thread accept_thread;
	Thread[READER_THREADS] reader_threads;
	Thread reply_thread;
}

fn void AsyncServer.enqueue_reply(&self, Conn* conn, int status, String content_type, char[] body)
{
	String ct_copy = content_type.len > 0 ? content_type.copy(self.wire) : "".copy(self.wire);
	char[] body_copy = {};
	if (body.len > 0)
	{
		body_copy = alloc::new_array(self.wire, char, (sz)body.len);
		mem::copy(body_copy.ptr, body.ptr, (sz)body.len);
	}
	self.reply_mu.lock();
	if (self.reply_count >= MAX_REPLIES)
	{
		self.reply_mu.unlock();
		// Drop reply cleanly rather than blocking a reader/main thread on a stuck client.
		if (ct_copy.len > 0) alloc::free(self.wire, ct_copy.ptr);
		if (body_copy.len > 0) alloc::free(self.wire, body_copy.ptr);
		conn.close_and_free(self.wire);
		return;
	}
	usz tail = (self.reply_head + self.reply_count) % MAX_REPLIES;
	self.reply_q[tail] = {
		.conn = conn,
		.status = status,
		.content_type = ct_copy,
		.body = body_copy,
	};
	self.reply_count++;
	self.reply_cv.signal();
	self.reply_mu.unlock();
}

fn void AsyncServer.free_reply(&self, OutboundReply* rep)
{
	if (rep.content_type.len > 0) alloc::free(self.wire, rep.content_type.ptr);
	if (rep.body.len > 0) alloc::free(self.wire, rep.body.ptr);
	if (rep.conn != null) rep.conn.close_and_free(self.wire);
	*rep = {};
}

fn bool AsyncServer.check_auth(&self, http::HttpRequest* req)
{
	if (self.auth_token.len == 0) return true;
	String auth = req.authorization;
	if (auth.len < 7) return false;
	String prefix = auth[:7];
	String want = "bearer ";
	foreach (i, c : prefix)
	{
		char lower = (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
		if (lower != want[i]) return false;
	}
	String token = auth[7..].trim();
	return tls_util::constant_time_eq((char[])token, (char[])self.auth_token);
}

fn int accept_loop(void* arg) @local
{
	AsyncServer* s = (AsyncServer*)arg;
	@pool_init(mem, 64 * 1024)
	{
		while (true)
		{
			if (@atomic_load(s.stopping)) break;
			Poll[1] p = { { .socket = s.listener.native_fd(), .events = PollSubscribe.ANY_READ } };
			ulong? ready = net::poll_ms(&p, 50);
			if (catch ready) continue;
			if (ready == 0) continue;

			while (!@atomic_load(s.stopping))
			{
				transport::TcpTransport? cli = s.listener.accept();
				if (catch err = cli)
				{
					break;
				}
				s.accepted_mu.lock();
				if (s.stopping || s.accepted_count >= MAX_ACCEPTED)
				{
					s.accepted_mu.unlock();
					cli.close();
					continue;
				}
				usz tail = (s.accepted_head + s.accepted_count) % MAX_ACCEPTED;
				s.accepted_q[tail] = cli;
				s.accepted_count++;
				s.accepted_cv.signal();
				s.accepted_mu.unlock();
			}
		}
	};
	return 0;
}

fn int reader_loop(void* arg) @local
{
	AsyncServer* s = (AsyncServer*)arg;
	@pool_init(mem, 64 * 1024)
	{
		while (true)
		{
			transport::TcpTransport tcp;
			s.accepted_mu.lock();
			while (s.accepted_count == 0 && !s.stopping)
			{
				s.accepted_cv.wait(&s.accepted_mu);
			}
			if (s.accepted_count == 0 && s.stopping)
			{
				s.accepted_mu.unlock();
				break;
			}
			tcp = s.accepted_q[s.accepted_head];
			s.accepted_head = (s.accepted_head + 1) % MAX_ACCEPTED;
			s.accepted_count--;
			s.accepted_mu.unlock();

			Conn* conn = alloc::new(s.wire, Conn);
			*conn = { .tcp = tcp, .use_tls = s.use_tls };

			if (s.use_tls)
			{
				if (catch err = conn.tls.init(&s.tls_cfg, &conn.tcp))
				{
					conn.close_and_free(s.wire);
					continue;
				}
				conn.tls_init = true;
				if (catch err = conn.tls.handshake(10_000))
				{
					conn.close_and_free(s.wire);
					continue;
				}
			}

			http::HttpRequest? parsed = http::read_request_transport(conn.transport(), s.wire, 60_000);
			if (catch parsed)
			{
				conn.close_and_free(s.wire);
				continue;
			}
			http::HttpRequest req = parsed;

			// Health checks bypass auth and main-thread queueing so probes stay instant.
			if (req.method == "GET" && req.path == "/health")
			{
				req.free_with(s.wire);
				s.enqueue_reply(conn, 200, "application/json", (char[])HEALTH_JSON);
				continue;
			}
			if (!s.check_auth(&req))
			{
				req.free_with(s.wire);
				s.enqueue_reply(conn, 401, "application/json", (char[])UNAUTHORIZED_JSON);
				continue;
			}

			s.incoming_mu.lock();
			if (s.stopping || s.incoming_count >= MAX_PENDING)
			{
				s.incoming_mu.unlock();
				req.free_with(s.wire);
				s.enqueue_reply(conn, 503, "application/json", (char[])BUSY_JSON);
				continue;
			}
			ulong req_id = ++s.next_id;
			s.in_flight_mu.lock();
			s.in_flight.push({ .id = req_id, .conn = conn });
			s.in_flight_mu.unlock();

			usz tail = (s.incoming_head + s.incoming_count) % MAX_PENDING;
			s.incoming_q[tail] = { .id = req_id, .req = req };
			s.incoming_count++;
			s.incoming_cv.signal();
			s.incoming_mu.unlock();
		}
	};
	return 0;
}

fn int reply_loop(void* arg) @local
{
	AsyncServer* s = (AsyncServer*)arg;
	@pool_init(mem, 64 * 1024)
	{
		while (true)
		{
			OutboundReply rep;
			s.reply_mu.lock();
			while (s.reply_count == 0 && !s.stopping)
			{
				s.reply_cv.wait(&s.reply_mu);
			}
			if (s.reply_count == 0 && s.stopping)
			{
				s.reply_mu.unlock();
				break;
			}
			rep = s.reply_q[s.reply_head];
			s.reply_head = (s.reply_head + 1) % MAX_REPLIES;
			s.reply_count--;
			s.reply_mu.unlock();

			http::write_response_transport(rep.conn.transport(), rep.status, rep.content_type, rep.body, 60_000);
			s.free_reply(&rep);
		}
	};
	return 0;
}

<*
 Bind the listening socket, initialize optional TLS, and start accept/reader/reply threads.

 @param cfg : "Bind address, port, optional TLS PEM pair, and optional Bearer token"
 @require cfg.bind.len > 0 : "Bind address must not be empty"

 @return? START_FAILED
*>
fn void? AsyncServer.start(&self, AsyncConfig cfg)
{
	*self = {};
	self.wire = &allocators::LIBC_ALLOCATOR;
	self.use_tls = cfg.use_tls;
	self.in_flight.init(self.wire, 16);

	if (cfg.auth_token.len > 0)
	{
		self.auth_token = cfg.auth_token.copy(self.wire);
	}
	if (cfg.use_tls)
	{
		if (cfg.cert_pem.len == 0 || cfg.key_pem.len == 0)
		{
			self.cleanup_partial();
			return START_FAILED~;
		}
		if (catch err = self.tls_cfg.init_server({
			.cert_pem = cfg.cert_pem,
			.key_pem = cfg.key_pem,
			.alpn = "http/1.1",
		}))
		{
			io::printfn("[server] TLS config failed: %s", self.tls_cfg.last_error());
			self.cleanup_partial();
			return START_FAILED~;
		}
	}

	transport::TcpListener? ln = transport::tcp_listen(cfg.bind, (int)cfg.port, 64);
	if (catch err = ln)
	{
		io::printfn("[server] listen on %s:%d failed: %s", cfg.bind, cfg.port, err);
		self.cleanup_partial();
		return START_FAILED~;
	}
	self.listener = ln;

	if (catch self.accepted_mu.init()) { self.cleanup_partial(); return START_FAILED~; }
	if (catch self.accepted_cv.init()) { self.accepted_mu.destroy(); self.cleanup_partial(); return START_FAILED~; }
	if (catch self.incoming_mu.init()) { self.accepted_cv.destroy(); self.accepted_mu.destroy(); self.cleanup_partial(); return START_FAILED~; }
	if (catch self.incoming_cv.init()) { self.incoming_mu.destroy(); self.accepted_cv.destroy(); self.accepted_mu.destroy(); self.cleanup_partial(); return START_FAILED~; }
	if (catch self.in_flight_mu.init()) { self.incoming_cv.destroy(); self.incoming_mu.destroy(); self.accepted_cv.destroy(); self.accepted_mu.destroy(); self.cleanup_partial(); return START_FAILED~; }
	if (catch self.reply_mu.init()) { self.in_flight_mu.destroy(); self.incoming_cv.destroy(); self.incoming_mu.destroy(); self.accepted_cv.destroy(); self.accepted_mu.destroy(); self.cleanup_partial(); return START_FAILED~; }
	if (catch self.reply_cv.init()) { self.reply_mu.destroy(); self.in_flight_mu.destroy(); self.incoming_cv.destroy(); self.incoming_mu.destroy(); self.accepted_cv.destroy(); self.accepted_mu.destroy(); self.cleanup_partial(); return START_FAILED~; }

	self.started = true;
	if (catch self.reply_thread.create(&reply_loop, self))
	{
		self.stop();
		return START_FAILED~;
	}
	for (usz i = 0; i < READER_THREADS; i++)
	{
		if (catch self.reader_threads[i].create(&reader_loop, self))
		{
			self.stop();
			return START_FAILED~;
		}
	}
	if (catch self.accept_thread.create(&accept_loop, self))
	{
		self.stop();
		return START_FAILED~;
	}
}

fn void AsyncServer.cleanup_partial(&self)
{
	self.listener.close();
	self.tls_cfg.free();
	self.in_flight.free();
	if (self.auth_token.len > 0)
	{
		alloc::free(self.wire, self.auth_token.ptr);
		self.auth_token = "";
	}
}

<* Return the actual bound TCP port (useful when binding to port 0). *>
fn ushort? AsyncServer.local_port(&self) => self.listener.local_port();

<*
 Pop the next parsed request from the mailbox. Caller owns `req` and frees it
 with `req.free_with(self.wire)` after handling, then calls `respond(id, ...)`.

 @param wait_ms : "0 to poll without blocking; > 0 to wait up to wait_ms ms"

 @return "Next pending request"
 @return? EMPTY
*>
fn PendingReq? AsyncServer.pop_request(&self, long wait_ms)
{
	self.incoming_mu.lock();
	defer self.incoming_mu.unlock();
	if (self.incoming_count == 0 && wait_ms > 0 && !self.stopping)
	{
		(void)self.incoming_cv.wait_timeout(&self.incoming_mu, (ulong)wait_ms);
	}
	if (self.incoming_count == 0) return EMPTY~;
	PendingReq out = self.incoming_q[self.incoming_head];
	self.incoming_head = (self.incoming_head + 1) % MAX_PENDING;
	self.incoming_count--;
	return out;
}

<*
 Queue an HTTP response for a request returned by `pop_request`.

 @param id : "Request ID from `PendingReq.id`"
 @param status : "HTTP status code"
 @param [in] content_type : "MIME type header value"
 @param [in] body : "Response payload bytes (copied before returning)"
*>
fn void AsyncServer.respond(&self, ulong id, int status, String content_type, char[] body)
{
	Conn* conn = null;
	self.in_flight_mu.lock();
	for (sz i = 0; i < self.in_flight.len(); i++)
	{
		if (self.in_flight[i].id == id)
		{
			conn = self.in_flight[i].conn;
			self.in_flight.remove_at(i);
			break;
		}
	}
	self.in_flight_mu.unlock();
	if (conn == null) return;
	self.enqueue_reply(conn, status, content_type, body);
}

<* Stop all threads, close open sockets, and release server resources. Safe to call twice. *>
fn void AsyncServer.stop(&self)
{
	if (!self.started) return;
	self.started = false;

	@atomic_store(self.stopping, true);
	self.accepted_mu.lock();
	self.stopping = true;
	self.accepted_cv.broadcast();
	self.accepted_mu.unlock();

	self.incoming_mu.lock();
	self.incoming_cv.broadcast();
	self.incoming_mu.unlock();

	self.reply_mu.lock();
	self.reply_cv.broadcast();
	self.reply_mu.unlock();

	self.listener.close();
	(void)self.accept_thread.join();
	for (usz i = 0; i < READER_THREADS; i++) (void)self.reader_threads[i].join();
	(void)self.reply_thread.join();

	while (self.accepted_count > 0)
	{
		self.accepted_q[self.accepted_head].close();
		self.accepted_head = (self.accepted_head + 1) % MAX_ACCEPTED;
		self.accepted_count--;
	}
	while (self.incoming_count > 0)
	{
		self.incoming_q[self.incoming_head].req.free_with(self.wire);
		self.incoming_head = (self.incoming_head + 1) % MAX_PENDING;
		self.incoming_count--;
	}
	while (self.reply_count > 0)
	{
		self.free_reply(&self.reply_q[self.reply_head]);
		self.reply_head = (self.reply_head + 1) % MAX_REPLIES;
		self.reply_count--;
	}
	foreach (entry : self.in_flight)
	{
		entry.conn.close_and_free(self.wire);
	}
	self.in_flight.free();
	self.tls_cfg.free();
	if (self.auth_token.len > 0)
	{
		alloc::free(self.wire, self.auth_token.ptr);
		self.auth_token = "";
	}
	self.accepted_mu.destroy();
	self.accepted_cv.destroy();
	self.incoming_mu.destroy();
	self.incoming_cv.destroy();
	self.in_flight_mu.destroy();
	self.reply_mu.destroy();
	self.reply_cv.destroy();
}
