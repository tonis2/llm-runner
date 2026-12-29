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
import std::io;
import std::io::file;
import std::io::path;
import std::core::mem;
import std::collections::list;
import std::encoding::json;
import std::collections::object;

three::Renderer heap_renderer;

struct Options
{
	String target;          // plugin name, or a script path ending in .js
	String plugins;         // the llm folder: core/, apps/, plugins/
	String config;          // a JSON file of settings
	List{String} overrides; // key=value, applied over the file
	bool server;
	String bind;
	uint port;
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
	io::printn("       llm-runner ui [--size WxH] [--entry llm/tests/x.js]");
	io::printn("                  [--plugins dir] [--server [--bind addr] [--port n]] [--validate]");
}

fn Options? parse_args(String[] args)
{
	Options o = { .bind = "127.0.0.1", .port = 7860, .width = 1600, .height = 1000 };
	o.overrides.init(mem, 4);
	for (usz i = 1; i < args.len; i++)
	{
		String a = args[i];
		switch
		{
			case a == "--plugins" && i + 1 < args.len: o.plugins = args[++i];
			case a == "--config" && i + 1 < args.len: o.config = args[++i];
			case a == "--server": o.server = true;
			case a == "--bind" && i + 1 < args.len: o.bind = args[++i];
			case a == "--port" && i + 1 < args.len: o.port = args[++i].to_uint() ?? 7860;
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
			default:
				io::printfn("llm-runner: unexpected argument %s", a);
				usage();
				return io::EOF~;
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
		return serve(&runtime, o.bind, o.port) ? 0 : 1;
	}

	three::RunResult generated = runtime.run(`
return await globalThis.__llm_plugin.generate(globalThis.__llm_config);
`, "generate");
	defer generated.free();
	report(&generated, "generate");
	if (generated.value.len > 0) io::printfn("=> %s", generated.value);
	return generated.ok ? 0 : 1;
}
