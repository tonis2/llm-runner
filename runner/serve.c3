<*
The runner's HTTP mode: every request goes to the plugin.

 Blocking mode (`serve`) hands requests directly to `plugin.handle` or
 `plugin.generate` for single-request plugins (flux, creature).

 Async mode (`serve_async`) uses `server::async::AsyncServer` over TCP or TLS
 1.3 (`alpn = "http/1.1"`) with Bearer token auth. The outer accept/dispatch
 loop stays in C3 so headless runs never hit `JS_MAX_JOBS`; while a job is
 executing, the plugin pumps incoming requests synchronously via
 `__llm.serverPump()` and answers via `__llm.serverRespond(...)`.
*>
module runner;

import three;
import llm::host;
import server;
import server::async;
import server::http;
import std::io;
import std::net;
import std::core::mem;
import fastjs::js;

three::JsRuntime* serving;
http::HttpRequest* current;

// What the plugin answered with, collected by `respond`.
int reply_status;
DString reply_type;
DString reply_body;
bool replied;

// Async server state.
async::AsyncServer async_srv;
bool async_has_pending_job;
String async_gpu_name;
String async_bind;
uint async_port;
bool async_use_tls;
String async_fingerprint;

struct AsyncServeOptions
{
	String bind;
	uint port;
	bool use_tls;
	String cert_pem;
	String key_pem;
	String auth_token;
	String fingerprint;
	String gpu_name;
}

fn bool serve(three::JsRuntime* runtime, String bind, uint port)
{
	serving = runtime;
	reply_type.init(mem, 64);
	reply_body.init(mem, 4096);
	defer { reply_type.free(); reply_body.free(); }

	js::Engine* js = runtime.js;
	if (catch bind_verbs(js))
	{
		io::printfn("llm-runner: could not install the server verbs: %s", js.take_error(tmem));
		return false;
	}

	if (catch err = server::serve(bind, port, &handle))
	{
		io::printfn("llm-runner: could not serve on %s:%d (%s)", bind, port, err);
		return false;
	}
	return true;
}

fn bool serve_async(three::JsRuntime* runtime, AsyncServeOptions opts)
{
	serving = runtime;
	async_has_pending_job = false;
	async_gpu_name = opts.gpu_name;
	async_bind = opts.bind;
	async_port = opts.port;
	async_use_tls = opts.use_tls;
	async_fingerprint = opts.fingerprint;

	if (catch err = async_srv.start({
		.bind = opts.bind,
		.port = opts.port,
		.use_tls = opts.use_tls,
		.cert_pem = opts.cert_pem,
		.key_pem = opts.key_pem,
		.auth_token = opts.auth_token,
	}))
	{
		io::printfn("llm-runner: could not serve on %s:%d (%s)", opts.bind, opts.port, err);
		return false;
	}
	defer async_srv.stop();

	if (try bound = async_srv.local_port()) async_port = (uint)bound;

	js::Engine* js = runtime.js;
	if (catch bind_async_verbs(js))
	{
		io::printfn("llm-runner: could not install the async server verbs: %s", js.take_error(tmem));
		return false;
	}

	String scheme = opts.use_tls ? "https" : "http";
	io::printfn("[server] listening on %s://%s:%d (%s)", scheme, opts.bind, async_port, opts.gpu_name);
	if (opts.use_tls && opts.fingerprint.len > 0)
	{
		io::printfn("[server] TLS fingerprint: %s", opts.fingerprint);
	}
	(void)io::stdout().flush();

	while (true)
	{
		if (try req = async_srv.pop_request(async_has_pending_job ? 0 : 100))
		{
			dispatch_async_req(&req);
			pump_async_js();
		}
		if (async_has_pending_job)
		{
			async_has_pending_job = false;
			three::RunResult r = runtime.run("await globalThis.__llm_plugin.runNextJob();", "job");
			if (r.log.len > 0) io::printn(r.log);
			if (!r.ok) io::printfn("llm-runner: job runner failed:\n%s", r.error);
			r.free();
		}
	}
}

fn void dispatch_async_req(async::PendingReq* req) @local
{
	js::Engine* js = serving.js;
	js::Value obj = js_build_async_req(js, req) ?? js::NULL;
	req.req.free_with(async_srv.wire);
	if (obj.is_null())
	{
		async_srv.respond(req.id, 500, "application/json", (char[])`{"error":"failed to allocate request"}`);
		return;
	}
	js::Value[1] call_args = { obj };
	if (catch js.call(js.get(js.global(), "__llm_push_req") ?? js::UNDEFINED, js::UNDEFINED, &call_args))
	{
		js.take_exception();
		// Fall back to keeping it on a C3 queue? Not needed: bootstrap installs __llm_push_req via plugin.
		async_srv.respond(req.id, 500, "application/json", (char[])`{"error":"server queue not initialized"}`);
	}
}

fn void pump_async_js() @local
{
	three::RunResult r = serving.run("await globalThis.__llm_plugin.pumpAsync();", "request");
	if (r.log.len > 0) io::printn(r.log);
	if (!r.ok) io::printfn("llm-runner: async request failed:\n%s", r.error);
	r.free();
}

fn js::Value? js_build_async_req(js::Engine* js, async::PendingReq* pending) @local
{
	js::Value obj = js.object()!;
	js.set(obj, "id", js::number((double)pending.id))!;
	js.set(obj, "method", js.string(pending.req.method)!)!;
	js.set(obj, "path", js.string(pending.req.path)!)!;
	js.set(obj, "query", js.string(pending.req.query)!)!;
	js.set(obj, "contentType", js.string(pending.req.content_type)!)!;
	js.set(obj, "bodyBytes", js.typed_copy(UINT8, pending.req.body)!)!;
	if (is_text_content_type(pending.req.content_type))
	{
		js.set(obj, "body", js.string((String)pending.req.body)!)!;
	}
	else
	{
		js.set(obj, "body", js.string("")!)!;
	}
	return obj;
}

fn bool is_text_content_type(String ct) @local
{
	if (ct.len == 0) return true;
	if (ct.starts_with("application/json") || ct.starts_with("text/")) return true;
	// Case-insensitive check for common JSON/text types.
	DString lower;
	lower.tinit(ct.len);
	foreach (c : ct) lower.append_char((c >= 'A' && c <= 'Z') ? (char)(c + 32) : c);
	String s = lower.str_view();
	return s.starts_with("application/json") || s.starts_with("text/") || s.starts_with("application/x-www-form-urlencoded");
}

fn void? bind_verbs(js::Engine* js) @local
{
	js::Value host = js.get(js.global(), "__llm")!;
	js.@bind(host, "request", &js_request)!;
	js.@bind(host, "respond", &js_respond)!;
}

fn void? bind_async_verbs(js::Engine* js) @local
{
	js::Value host = js.get(js.global(), "__llm")!;
	js.@bind(host, "serverPump", &js_server_pump)!;
	js.@bind(host, "serverRespond", &js_server_respond)!;
	js.@bind(host, "serverInfo", &js_server_info)!;
	js.@bind(host, "serverSetPendingJob", &js_server_set_pending_job)!;
	three::RunResult init_res = serving.run(`globalThis.__llm_pending_reqs = []; globalThis.__llm_push_req = (r) => { globalThis.__llm_pending_reqs.push(r); };`, "server_init");
	defer init_res.free();
	if (!init_res.ok) return js.fail("server_init failed: %s", init_res.error)~;
}

fn js::Value? js_server_pump(js::Engine* js)
{
	js::Value list = js.array()!;
	while (try req = async_srv.pop_request(0))
	{
		js::Value? built = js_build_async_req(js, &req);
		req.req.free_with(async_srv.wire);
		if (try v = built)
		{
			js.push(list, v);
		}
		else
		{
			async_srv.respond(req.id, 500, "application/json", (char[])`{"error":"failed to allocate request"}`);
		}
	}
	return list;
}

fn void js_server_respond(js::Engine* js, double id_num, int status, String content_type, js::Value body)
{
	ulong id = (ulong)id_num;
	char[] bytes = js::bytes(body);
	if (bytes.len > 0)
	{
		async_srv.respond(id, status, content_type, bytes);
		return;
	}
	if (!body.is_undefined() && !body.is_null())
	{
		String text = js.text(body, tmem);
		async_srv.respond(id, status, content_type, (char[])text);
		return;
	}
	async_srv.respond(id, status, content_type, {});
}

fn js::Value? js_server_info(js::Engine* js)
{
	js::Value info = js.object()!;
	js.set(info, "gpu", js.string(async_gpu_name)!)!;
	js.set(info, "bind", js.string(async_bind)!)!;
	js.set(info, "port", js::integer((int)async_port))!;
	js.set(info, "tls", js::boolean(async_use_tls))!;
	js.set(info, "fingerprint", js.string(async_fingerprint)!)!;
	js.set(info, "hostApi", js::integer(host::API))!;
	return info;
}

fn void js_server_set_pending_job(bool pending)
{
	async_has_pending_job = pending;
}

fn void handle(net::Socket* sock, http::HttpRequest* req)
{
	current = req;
	defer current = null;
	replied = false;
	reply_status = 200;
	reply_type.clear();
	reply_body.clear();

	three::RunResult r = serving.run(`
const p = globalThis.__llm_plugin;
const req = __llm.request();
if (p.handle) {
	await p.handle(req);
} else {
	let body = {};
	try { body = req.body.length ? JSON.parse(req.body) : {}; } catch (e) { __llm.respond(400, 'application/json', JSON.stringify({ error: 'invalid json body' })); return; }
	const result = await p.generate({ ...globalThis.__llm_config, ...body });
	__llm.respond(200, 'application/json', JSON.stringify(result ?? {}));
}
`, "request");
	defer r.free();
	if (r.log.len > 0) io::printn(r.log);

	if (!r.ok)
	{
		io::printfn("llm-runner: request failed:\n%s", r.error);
		DString err;
		err.tinit(256);
		err.appendf(`{"error":%s}`, js_quote(r.error));
		http::write_response(sock, 500, "application/json", err.str_view());
		return;
	}
	if (!replied)
	{
		http::write_response(sock, 204, "application/json", {});
		return;
	}
	http::write_response(sock, reply_status, reply_type.str_view(), reply_body.str_view());
}

<*
 `request()` - the request being answered: `{ method, path, body }`, the body
 as text.
*>
fn js::Value? js_request(js::Engine* js)
{
	if (current == null) return js::NULL;
	js::Value r = js.object()!;
	js.set(r, "method", js.string(current.method)!)!;
	js.set(r, "path", js.string(current.path)!)!;
	js.set(r, "body", js.string((String)current.body)!)!;
	return r;
}

<*
 `respond(status, contentType, body)` - what goes back. `body` is text or bytes.
*>
fn void js_respond(js::Engine* js, int status, String content_type, js::Value body)
{
	reply_status = status;
	reply_type.clear();
	reply_type.append(content_type);
	reply_body.clear();
	char[] bytes = js::bytes(body);
	if (bytes.len > 0)
	{
		reply_body.append((String)bytes);
	}
	else if (!body.is_undefined())
	{
		reply_body.append(js.text(body, tmem));
	}
	replied = true;
}
