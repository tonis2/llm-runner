<*
llm-runner: one binary, pipelines as JavaScript plugins.

 A plugin is a directory under the llm folder's `plugins/` with a `main.js` that
 registers itself with `llm.plugin({ load, generate })` - see `llm/core/llm.js`. This
 program brings up a headless GPU, opens the engine's JS runtime with the
 `__llm` host verbs beside `three.compute`, evaluates the plugin, and calls it:

	llm-runner flux --config flux-t2i.json
	llm-runner flux --config flux-t2i.json prompt="a lighthouse at dusk" seed=7
	llm-runner flux --config flux-t2i.json --server --port 7860
	llm-runner run flux-t2i.graph.json sample.seed=7
	llm-runner ui
	llm-runner tests/kernels.js

 A name is an app (`apps/<name>`: graph, studio) or a plugin
 (`plugins/<name>`); a path ending in `.js` is a script run once as a module,
 which is how the kernel checks run. Imports are resolved against the llm
 folder, so anything imports core rooted, as `/core/llm.js`. The folder is
 `--plugins` when given; else `llm` beside the executable, which is where a
 release ships it; else `./llm`, a checkout's. A plugin is read from there when
 it runs - see `lib/pipeline/plugins.c3`.

 `ui` is the one mode with a window: the engine's own frame loop runs
 `apps/studio/main.js` as a game, with the same `__llm` verbs and settings, and a
 generation awaits `three.nextFrame()` between steps so the window keeps
 drawing.
*>
module runner;

import three;
import vk;
import llm::host;
import llm::pipeline;
import server::tls_util;
import std::io;
import std::io::file;
import std::io::path;
import std::core::mem;
import std::collections::list;
import std::encoding::json;
import std::collections::object;
import std::net::url;
import std::os::env;

three::Renderer heap_renderer;

struct Options
{
	String target;          // plugin name, or a script path ending in .js
	String plugins;         // the llm folder: core/, apps/, plugins/
	String config;          // a JSON file of settings
	List{String} overrides; // key=value, applied over the file
	bool server;
	bool is_serve_cmd;
	String bind;
	bool bind_set;
	uint port;
	bool port_set;
	String ip;
	String token;
	String cert;
	String key;
	String ca;
	String pin;
	List {String} sans;
	bool tls_flag;
	bool no_tls;
	bool no_auth;
	bool insecure;
	bool validate;
	uint width;
	uint height;
	String entry;           // ui: the module to boot, default <llm>/apps/studio/main.js
}

// The options `ui_setup` reads: the loop calls it with nothing but the runtime.
Options ui_options;

fn void usage()
{
	io::printn("usage: llm-runner <plugin | script.js> [--config file.json] [key=value ...]");
	io::printn("       llm-runner run graph.json [node.input=value ...]");
	io::printn("       llm-runner plugins <list | available | install <name> | remove <name> | link <dir> | unlink <name>> [--registry url]");
	io::printn("       llm-runner serve [--bind addr] [--port n] [--token secret | --no-auth]");
	io::printn("                        [--cert cert.pem --key key.pem | --no-tls] [--san host]");
	io::printn("       llm-runner ui [--ip host[:port]] [--port n] [--token secret]");
	io::printn("                     [--pin sha256:...] [--ca cert.pem] [--insecure]");
	io::printn("                     [--size WxH] [--entry llm/tests/x.js]");
	io::printn("                  [--plugins dir] [--server [--bind addr] [--port n]] [--validate]");
}

fn Options? parse_args(String[] args)
{
	Options o = { .bind = "127.0.0.1", .port = 7860, .width = 1600, .height = 1000 };
	int plugin_args = 0;
	o.overrides.init(mem, 4);
	o.sans.init(mem, 2);
	for (usz i = 1; i < args.len; i++)
	{
		String a = args[i];
		switch
		{
			case a == "--plugins" && i + 1 < args.len: o.plugins = args[++i];
			case a == "--registry" && i + 1 < args.len: o.overrides.push(string::format(mem, "registry=%s", args[++i]));
			case a == "--config" && i + 1 < args.len: o.config = args[++i];
			case a == "--server": o.server = true;
			case a == "--bind" && i + 1 < args.len: o.bind = args[++i]; o.bind_set = true;
			case a == "--port" && i + 1 < args.len: o.port = args[++i].to_uint() ?? 7860; o.port_set = true;
			case a == "--ip" && i + 1 < args.len: o.ip = args[++i];
			case a == "--token" && i + 1 < args.len: o.token = args[++i];
			case a == "--cert" && i + 1 < args.len: o.cert = args[++i];
			case a == "--key" && i + 1 < args.len: o.key = args[++i];
			case a == "--ca" && i + 1 < args.len: o.ca = args[++i];
			case a == "--pin" && i + 1 < args.len: o.pin = args[++i];
			case a == "--san" && i + 1 < args.len: o.sans.push(args[++i]);
			case a == "--tls": o.tls_flag = true;
			case a == "--no-tls": o.no_tls = true;
			case a == "--no-auth": o.no_auth = true;
			case a == "--insecure": o.insecure = true;
			case a == "--validate": o.validate = true;
			case a == "--entry" && i + 1 < args.len: o.entry = args[++i];
			case a == "--size" && i + 1 < args.len:
				String[] wh = args[++i].tsplit("x");
				if (wh.len == 2)
				{
					o.width = wh[0].to_uint() ?? o.width;
					o.height = wh[1].to_uint() ?? o.height;
				}
			case a == "--help" || a == "-h":
				usage();
				return io::EOF~;
			case a.contains("=") && !a.starts_with("-"): o.overrides.push(a);
			case o.target.len == 0 && !a.starts_with("-"): o.target = a;
			// `run file.json` is the graph app with that file.
			case o.target == "run" && !a.starts_with("-"):
				o.target = "graph";
				o.overrides.push(string::format(mem, "graph=%s", a));
			case o.target == "plugins" && plugin_args == 0 && !a.starts_with("-"):
				o.overrides.push(string::format(mem, "cmd=%s", a));
				plugin_args++;
			case o.target == "plugins" && plugin_args == 1 && !a.starts_with("-"):
				o.overrides.push(string::format(mem, "arg=%s", a));
				plugin_args++;
			default:
				io::printfn("llm-runner: unexpected argument %s", a);
				usage();
				return io::EOF~;
		}
	}
	if (o.target == "serve")
	{
		o.target = "graph";
		o.server = true;
		o.is_serve_cmd = true;
		if (!o.bind_set) o.bind = "0.0.0.0";
	}
	if (o.token.len == 0 && !o.no_auth)
	{
		if (try env_tok = env::get_var(mem, "LLM_RUNNER_TOKEN"))
		{
			if (env_tok.len > 0) o.token = env_tok;
		}
	}
	if (o.target == "run")
	{
		io::printn("llm-runner: run takes a graph file: llm-runner run graph.json");
		return io::EOF~;
	}
	if (o.target.len == 0)
	{
		usage();
		return io::EOF~;
	}
	o.plugins = pipeline::plugins_root(mem, o.plugins, "llm");
	return o;
}

fn String normalize_remote_url(String raw, uint port, bool port_set)
{
	String s = raw.trim();
	bool has_scheme = s.contains("://");
	String candidate = has_scheme ? s : string::tformat("https://%s", s);
	url::Url? parsed = url::parse(tmem, candidate);
	if (catch parsed) return candidate;

	String scheme = parsed.scheme.len > 0 ? parsed.scheme : "https";
	int eff_port = parsed.port;
	if (port_set) { eff_port = (int)port; }
	else if (eff_port == 0 && !has_scheme) { eff_port = (int)port; }

	bool ipv6 = parsed.host.contains(":") && !parsed.host.starts_with("[");
	String host = ipv6 ? string::tformat("[%s]", parsed.host) : parsed.host;
	if (eff_port > 0)
	{
		return string::tformat("%s://%s:%d", scheme, host, eff_port);
	}
	return string::tformat("%s://%s", scheme, host);
}

fn String load_or_create_server_token()
{
	path::Path? home = path::home_directory(tmem);
	if (catch home) return tls_util::generate_random_token(mem);
	String dir = string::tformat("%s/.config/llm-runner", (String)home);
	String tok_path = string::tformat("%s/server_token", dir);
	if (file::is_file(tok_path))
	{
		if (try bytes = file::load(tmem, tok_path))
		{
			String existing = ((String)bytes).trim();
			if (existing.len > 0) return existing.copy(mem);
		}
	}
	(void)path::mkdir(dir, recursive: true);
	String tok = tls_util::generate_random_token(mem);
	(void)file::save(tok_path, (char[])tok);
	(void)file::chmod(tok_path, USER_READ | USER_WRITE);
	return tok;
}

<*
 A JSON string literal for `text`, for splicing a value into a script.
*>
fn String js_quote(String text)
{
	DString out;
	out.tinit(text.len + 16);
	out.append_char('"');
	foreach (c : text)
	{
		switch (c)
		{
			case '"': out.append_string("\\\"");
			case '\\': out.append_string("\\\\");
			case '\n': out.append_string("\\n");
			case '\r': out.append_string("\\r");
			case '\t': out.append_string("\\t");
			default:
				if (c < 0x20)
				{
					out.appendf("\\u%04x", (uint)c);
				}
				else
				{
					out.append_char(c);
				}
		}
	}
	out.append_char('"');
	return out.copy_str(tmem);
}

<*
 The settings a plugin gets: the config file's JSON, then every `key=value`
 on top of it. A value that reads as JSON (a number, `true`, a quoted string,
 an array) is taken as that; anything else is a string.
*>
fn String config_script(Options* o)
{
	DString s;
	s.tinit(4096);
	if (o.config.len > 0)
	{
		char[]? text = file::load(tmem, o.config);
		if (catch err = text)
		{
			io::printfn("llm-runner: could not read %s (%s)", o.config, err);
			s.append("const c = {};\n");
		}
		else
		{
			s.appendf("const c = JSON.parse(%s);\n", js_quote((String)text));
		}
	}
	else
	{
		s.append("const c = {};\n");
	}
	foreach (kv : o.overrides)
	{
		sz eq = kv.index_of("=")!!;
		String key = kv[:eq];
		String value = kv[eq + 1..];
		s.appendf("try { c[%s] = JSON.parse(%s); } catch (e) { c[%s] = %s; }\n",
			js_quote(key), js_quote(value), js_quote(key), js_quote(value));
	}
	s.appendf("globalThis.__llm_config = c;\nglobalThis.__llm_root = %s;\n", js_quote(o.plugins));
	if (o.ip.len > 0)
	{
		String remote_url = normalize_remote_url(o.ip, o.port, o.port_set);
		s.appendf("globalThis.__llm_remote = { url: %s, token: %s, ca: %s, pin: %s, insecure: %s };\n",
			js_quote(remote_url),
			js_quote(o.token),
			js_quote(o.ca),
			js_quote(o.pin),
			o.insecure ? "true" : "false");
	}
	else
	{
		s.append("globalThis.__llm_remote = null;\n");
	}
	return s.str_view();
}

fn void report(three::RunResult* r, String what)
{
	if (r.log.len > 0) io::printn(r.log);
	if (!r.ok)
	{
		io::printfn("llm-runner: %s failed:\n%s", what, r.error);
	}
}

fn void set_module_root(three::JsRuntime* runtime, String root)
{
	@pool()
	{
		String abs = three::from_working_directory(root, tmem) ?? root;
		runtime.modules.set_root(abs);
	};
}

<*
 The studio: a window, the engine's frame loop, and `apps/studio/main.js` booted in it
 as a game. What the headless modes do by hand - the verbs, the settings, no
 budget - `ui_setup` does to the loop's runtime, on the first boot and on every
 reload.
*>
fn int run_ui(Options* o)
{
	ui_options = *o;
	three::debugging = o.validate;
	three::Engine* engine = mem::new(three::Engine);
	defer mem::free(engine);
	defer engine.close();
	if (catch err = engine.open(o.width, o.height))
	{
		io::printfn("llm-runner: could not open a window (%s)", err);
		return 1;
	}
	io::printfn("llm-runner: %s", ((ZString)&engine.renderer.gpu.limits.device_name).str_view());
	defer host::shutdown();

	String entry = string::tformat("%s/apps/studio/main.js", o.plugins);
	if (o.entry.len > 0)
	{
		String rel = string::tformat("%s/%s", o.plugins, o.entry);
		entry = !file::is_file(o.entry) && file::is_file(rel) ? rel : o.entry;
	}
	if (catch err = three::live(
		&engine.renderer,
		engine.viewer(),
		0,
		scripts: { entry },
		setup: &ui_setup,
		memory_limit: 0))
	{
		io::printfn("llm-runner: the studio stopped (%s)", err);
		return 1;
	}
	return 0;
}

fn void ui_setup(three::JsRuntime* runtime)
{
	runtime.script_budget_ns = 0;
	set_module_root(runtime, ui_options.plugins);
	host::shutdown();
	if (catch host::install(runtime))
	{
		io::printfn("llm-runner: could not install the host verbs: %s", runtime.js.take_error(tmem));
		return;
	}
	three::RunResult setup = runtime.run(config_script(&ui_options), "config");
	defer setup.free();
	report(&setup, "reading the config");
	three::RunResult ui_flag = runtime.run("globalThis.__llm_ui = true;", "ui_flag");
	ui_flag.free();
}

fn int main(String[] args)
{
	Options? parsed = parse_args(args);
	if (catch parsed) return 1;
	Options o = parsed;
	if (o.target == "ui") return run_ui(&o);
	if (!o.target.ends_with(".js") && !pipeline::is_app(o.plugins, o.target))
	{
		String unfit = pipeline::check_plugin(o.plugins, o.target);
		if (unfit.len > 0)
		{
			io::printfn("llm-runner: %s", unfit);
			return 1;
		}
	}

	vk::Instance instance = three::create_instance(o.validate, headless: true)!!;
	defer instance.free();

	three::Renderer* renderer = &heap_renderer;
	renderer.init(instance, (vk::SurfaceKHR)null, 64, 64, validate: o.validate)!!;
	defer renderer.free();
	renderer.pass.init(&renderer.gpu, &renderer.target)!!;
	defer renderer.pass.free(&renderer.gpu);
	renderer.pass.camera = three::default_camera();

	// No heap ceiling and no time budget: a plugin holds token lists and reads
	// back tensors, and a generation runs for minutes.
	three::JsRuntime runtime;
	runtime.open(&renderer.pass, renderer, memory_limit: 0)!!;
	defer runtime.close();
	runtime.script_budget_ns = 0;
	host::install(&runtime)!!;
	defer host::shutdown();

	io::printfn("llm-runner: %s", ((ZString)&renderer.gpu.limits.device_name).str_view());

	// A script: run it as a module and stop.
	if (o.target.ends_with(".js"))
	{
		String root = o.plugins;
		String specifier = o.target;
		String prefix = string::tformat("%s/", o.plugins);
		if (o.target.starts_with(prefix))
		{
			specifier = o.target[prefix.len..];
		}
		else if (!file::exists(string::tformat("%s/%s", o.plugins, o.target)))
		{
			// Outside the plugins root: its own directory is the root.
			sz? slash = o.target.rindex_of("/");
			if (try slash)
			{
				root = o.target[:slash];
				specifier = o.target[slash + 1..];
			}
			else
			{
				root = ".";
			}
		}
		set_module_root(&runtime, root);
		three::RunResult setup = runtime.run(config_script(&o), "config");
		defer setup.free();
		three::RunResult result = runtime.run_module(specifier);
		defer result.free();
		report(&result, specifier);
		if (result.value.len > 0) io::printfn("=> %s", result.value);
		return result.ok ? 0 : 1;
	}

	set_module_root(&runtime, o.plugins);
	three::RunResult setup = runtime.run(config_script(&o), "config");
	defer setup.free();
	if (!setup.ok)
	{
		report(&setup, "reading the config");
		return 1;
	}

	String entry = pipeline::entry_of(o.plugins, o.target);
	three::RunResult loaded = runtime.run_module(entry);
	defer loaded.free();
	report(&loaded, entry);
	if (!loaded.ok) return 1;

	three::RunResult prepared = runtime.run(`
const p = globalThis.__llm_plugin;
if (!p) throw new Error('the plugin did not register itself - its main.js calls llm.plugin({ ... })');
if (p.load) await p.load(globalThis.__llm_config);
return p.name || 'plugin';
`, "load");
	defer prepared.free();
	report(&prepared, "load");
	if (!prepared.ok) return 1;

	if (o.server)
	{
		three::RunResult has_async = runtime.run("return typeof globalThis.__llm_plugin?.handleAsync === 'function';", "check_async");
		bool use_async = has_async.ok && has_async.value == "true";
		has_async.free();
		if (!use_async)
		{
			return serve(&runtime, o.bind, o.port) ? 0 : 1;
		}

		bool use_tls = o.is_serve_cmd ? !o.no_tls : (o.tls_flag || o.cert.len > 0 || o.key.len > 0);
		String cert_pem = "";
		String key_pem = "";
		String fingerprint = "";
		if (use_tls)
		{
			String cert_path = o.cert;
			String key_path = o.key;
			if (cert_path.len == 0 || key_path.len == 0)
			{
				if (cert_path.len != key_path.len)
				{
					io::printn("llm-runner: pass both --cert and --key (or neither to auto-generate)");
					return 1;
				}
				path::Path? home = path::home_directory(tmem);
				if (catch home)
				{
					io::printn("llm-runner: no home directory for auto-generated TLS cert; pass --cert and --key");
					return 1;
				}
				String tls_dir = string::tformat("%s/.config/llm-runner/tls", (String)home);
				cert_path = string::tformat("%s/cert.pem", tls_dir);
				key_path = string::tformat("%s/key.pem", tls_dir);
				List {String} extra_sans;
				extra_sans.tinit(o.sans.len() + 1);
				extra_sans.push(o.bind);
				foreach (san : o.sans) extra_sans.push(san);
				if (catch err = tls_util::ensure_self_signed_cert(cert_path, key_path, extra_sans.array_view()))
				{
					io::printfn("llm-runner: could not generate self-signed TLS certificate (%s); install openssl or pass --cert/--key", err);
					return 1;
				}
			}
			char[]? c_bytes = file::load(tmem, cert_path);
			if (catch err = c_bytes)
			{
				io::printfn("llm-runner: could not read TLS cert %s (%s)", cert_path, err);
				return 1;
			}
			char[]? k_bytes = file::load(tmem, key_path);
			if (catch err = k_bytes)
			{
				io::printfn("llm-runner: could not read TLS key %s (%s)", key_path, err);
				return 1;
			}
			cert_pem = (String)c_bytes;
			key_pem = (String)k_bytes;
			if (try fp = tls_util::cert_file_fingerprint(tmem, cert_path))
			{
				fingerprint = fp;
			}
		}

		String auth_token = o.token;
		if (o.is_serve_cmd && !o.no_auth && auth_token.len == 0)
		{
			auth_token = load_or_create_server_token();
		}
		if (o.is_serve_cmd && o.no_auth)
		{
			io::printn("[server] WARNING: authentication disabled (--no-auth)");
		}
		if (o.is_serve_cmd && !use_tls)
		{
			io::printn("[server] WARNING: TLS disabled (--no-tls); traffic is unencrypted");
		}
		String gpu_name = ((ZString)&renderer.gpu.limits.device_name).str_view();
		String connect_host = (o.bind == "0.0.0.0" || o.bind == "::")
			? (o.sans.len() > 0 ? o.sans[0] : "<server-ip>")
			: o.bind;
		if (use_tls && fingerprint.len > 0)
		{
			if (auth_token.len > 0)
			{
				io::printfn("[server] connect: llm-runner ui --ip %s:%d --pin %s --token %s",
					connect_host, o.port, fingerprint, auth_token);
			}
			else
			{
				io::printfn("[server] connect: llm-runner ui --ip %s:%d --pin %s",
					connect_host, o.port, fingerprint);
			}
		}
		else if (!use_tls && auth_token.len > 0)
		{
			io::printfn("[server] connect: llm-runner ui --ip http://%s:%d --token %s",
				connect_host, o.port, auth_token);
		}
		else if (auth_token.len > 0)
		{
			io::printfn("[server] auth token: %s", auth_token);
		}

		return serve_async(&runtime, {
			.bind = o.bind,
			.port = o.port,
			.use_tls = use_tls,
			.cert_pem = cert_pem,
			.key_pem = key_pem,
			.auth_token = auth_token,
			.fingerprint = fingerprint,
			.gpu_name = gpu_name,
		}) ? 0 : 1;
	}

	three::RunResult generated = runtime.run(`
return await globalThis.__llm_plugin.generate(globalThis.__llm_config);
`, "generate");
	defer generated.free();
	report(&generated, "generate");
	if (generated.value.len > 0) io::printfn("=> %s", generated.value);
	return generated.ok ? 0 : 1;
}
