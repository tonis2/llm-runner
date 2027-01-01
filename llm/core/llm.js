// llm-runner — the host API a pipeline plugin is written against.
//
// `three.compute` is the GPU: buffers, kernels, dispatches. This is everything
// around it that a model needs: files, the weights inside them, a tokenizer,
// seeded noise and images. The host verbs are `globalThis.__llm` (see
// runner/host.c3); what is here is the part that reads well.
//
//   import { llm, GGML } from './llm.js';
//
//   const model = llm.open(config.model);
//   const w = model.upload('img_in.weight');          // a Tensor on the GPU
//   const tok = llm.open(config.text_model).tokenizer();
//
//   llm.plugin({ name: 'flux', load(config) { ... }, generate(config) { ... } });

const H = globalThis.__llm;
const C = three.compute;

// GGML tensor types, as GGUF numbers them. F8_E4M3 is not a GGUF type: it is
// a safetensors one, numbered here out of GGUF's way.
export const GGML = {
	F32: 0, F16: 1, Q4_0: 2, Q4_1: 3, Q5_0: 6, Q5_1: 7, Q8_0: 8, Q8_1: 9,
	Q2_K: 10, Q3_K: 11, Q4_K: 12, Q5_K: 13, Q6_K: 14, I8: 24, BF16: 30,
	F8_E4M3: 1000, U8: 1001,
};
export const GGML_NAME = Object.fromEntries(Object.entries(GGML).map(([k, v]) => [v, k]));

// A tensor on the GPU: the buffer a kernel binds, plus what it holds.
//
// `type` is a GGML number for whatever the bytes are *now* — an upload `as:
// 'f32'` of a Q8_0 weight is F32 — and `shape` is GGUF order, fastest-varying
// dimension first, whichever file it came from.
export class Tensor {
	constructor(buffer, type, shape, name = '') {
		this.buffer = buffer;
		this.type = type;
		this.shape = shape;
		this.name = name;
	}
	get bytes() { return this.buffer.byteLength; }
	get elements() { return this.shape.reduce((a, b) => a * b, 1); }
	get typeName() { return GGML_NAME[this.type] ?? String(this.type); }
	view(byteOffset, byteSize) { return this.buffer.view(byteOffset, byteSize); }
	get _binding() { return this.buffer._binding; }
	dispose() {
		this.buffer.dispose();
		// Unmerged LoRAs on a weight (`core/weights/lora.js`) go with it.
		for (const ad of this.adapters ?? []) ad.dispose();
		this.adapters = null;
	}
}

// A float32 scratch tensor of `count` elements.
export function f32(count, shape = [count], name = '') {
	return new Tensor(C.f32(count), GGML.F32, shape, name);
}

// Weight types `ops.matmul` has a kernel for, uploaded as they are.
export const NATIVE_TYPES = new Set([GGML.F32, GGML.Q8_0, GGML.F8_E4M3]);

const SAFETENSORS_TYPE = {
	F32: GGML.F32, F16: GGML.F16, BF16: GGML.BF16,
	F8_E4M3: GGML.F8_E4M3, I8: GGML.I8, U8: GGML.U8,
};

// A model file, mapped: its metadata and its tensor table. The bytes stay in the
// mapping until something is uploaded.
export class Model {
	constructor(path, info) {
		this.path = path;
		this.handle = info.handle;
		this.format = info.format;
		this.metadata = info.metadata;
		this.tensors = new Map();
		for (const t of info.tensors) this.tensors.set(t.name, t);
	}

	has(name) { return this.tensors.has(name); }

	// The tensor's description, or a thrown error naming what is missing.
	info(name) {
		const t = this.tensors.get(name);
		if (!t) throw new Error(`${this.path} has no tensor named ${name}`);
		return t;
	}

	// GGUF-order shape, whatever the file's own order is.
	shape(name) {
		const t = this.info(name);
		return this.format === 'gguf' ? t.shape.slice() : t.shape.slice().reverse();
	}

	// The file's own type of a tensor, as a GGML number (a safetensors dtype
	// with no number comes back as its string).
	type(name) {
		const t = this.info(name);
		return this.format === 'gguf' ? t.type : (SAFETENSORS_TYPE[t.type] ?? t.type);
	}

	meta(key, fallback) {
		const v = this.metadata[key];
		return v === undefined ? fallback : v;
	}

	// A metadata array in full: strings, a Float32Array or a Uint32Array.
	array(key) { return H.modelArray(this.handle, key); }

	// Put a tensor on the GPU.
	//
	//   as: 'raw'  — the bytes as they are in the file (quantised stays quantised)
	//       'f32'  — dequantised / widened to float
	//       'conv' — f32, and a [out, in, kh, kw] conv weight laid out [kh, kw, in, out]
	//       'q8'   — f32, re-quantised to Q8_0
	//       'auto' — 'raw' for a type the matmul kernels read natively
	//                (NATIVE_TYPES), 'f32' for anything else
	upload(name, as = 'raw') {
		if (as === 'auto') as = NATIVE_TYPES.has(this.type(name)) ? 'raw' : 'f32';
		const shape = this.shape(name);
		const r = H.tensorUpload(this.handle, name, as);
		let type;
		if (as === 'raw') type = this.type(name);
		else if (as === 'q8') type = GGML.Q8_0;
		else if (as === 'f16') type = GGML.F16;
		else if (as === 'nvfp4_scale') type = GGML.F8_E4M3;
		else type = GGML.F32;
		let tshape = shape;
		if (as === 'conv' && shape.length === 4) tshape = shape; // [kw, kh, in, out] fastest-first
		return new Tensor(C.adopt(r.buffer, 'bytes', r.bytes), type, tshape, name);
	}

	// A small tensor on the host, as a Float32Array.
	floats(name) { return H.tensorFloats(this.handle, name); }

	// Rows of an embedding table, looked up on the host and written into `into`
	// (a Tensor or ComputeBuffer) from its start as [ids.length, dim] floats.
	embedRows(name, ids, into, scaleName = '') {
		const u32 = ids instanceof Uint32Array ? ids : Uint32Array.from(ids);
		const buffer = into instanceof Tensor ? into.buffer : into;
		if (scaleName) {
			H.embedRows(this.handle, name, new Uint8Array(u32.buffer, u32.byteOffset, u32.byteLength), buffer._h, scaleName);
		} else {
			H.embedRows(this.handle, name, new Uint8Array(u32.buffer, u32.byteOffset, u32.byteLength), buffer._h);
		}
	}

	tokenizer() { return new Tokenizer(H.tokenizerOpen(this.handle)); }

	close() { H.modelClose(this.handle); }
}

export class Tokenizer {
	constructor(info) {
		this.handle = info.handle;
		this.vocab = info.vocab;
		this.bos = info.bos;
		this.eos = info.eos;
		this.pad = info.pad;
	}
	// Token ids as a Uint32Array. `specials` reads `<|im_start|>`-style markers
	// as the single tokens they are.
	encode(text, specials = true) { return H.tokenize(this.handle, text, specials); }
	// The id of one special token's text, or 0 when there is none.
	find(text) { return H.tokenFind(this.handle, text); }
	decode(ids) {
		const u32 = ids instanceof Uint32Array ? ids : Uint32Array.from(ids);
		return H.detokenize(this.handle, new Uint8Array(u32.buffer, u32.byteOffset, u32.byteLength));
	}
}

function asBytes(floats) {
	return new Uint8Array(floats.buffer, floats.byteOffset, floats.byteLength);
}

export const video = {
	// { width, height, frames, fps } of an H.264 .mp4/.mov.
	info(path) { return H.videoInfo(path); },
	// Frame k as an image; frames read in order decode one each.
	frame(path, k) { return H.videoFrame(path, k); },
	// Encode packed RGB8 frames (+ optional interleaved Float32Array audio) to MP4 bytes.
	encodeMp4({ width, height, fps = 24, frames, audio = null, sampleRate = 32000, channels = 2 }) {
		const rgb = frames instanceof Uint8Array ? frames : asBytes(frames);
		if (audio && audio.length > 0) {
			const pcm = audio instanceof Uint8Array ? audio : asBytes(audio);
			return H.videoEncode(width, height, fps, rgb, pcm, sampleRate, channels);
		}
		return H.videoEncode(width, height, fps, rgb);
	},
};

export const image = {
	// { width, height, channels, pixels: Uint8Array }
	load(path) { return H.imageLoad(path); },
	decode(bytes) { return H.imageDecode(bytes); },
	savePng(path, img) { H.imageSavePng(path, img); },
	encodePng(img) { return H.imageEncodePng(img); },
	// Resize the short side to cover w x h and centre-crop to exactly that.
	cropTo(img, w, h) { return H.imageResize(img, 'crop', w, h); },
	// Long side to `longSide`, both sides rounded down to a multiple of 16.
	fit16(img, longSide) { return H.imageResize(img, 'fit16', longSide, 0); },
	// To exactly w x h, aspect not kept.
	resize(img, w, h) { return H.imageResize(img, 'exact', w, h); },
	// [3, h, w] floats, in [-1, 1] or, with range 'unit', [0, 1].
	toTensor(img, range = 'signed') { return H.imageToTensor(img, range); },
	// [c, h, w] floats in [0, 1] to an 8-bit image.
	fromTensor(floats, width, height, channels = 3) {
		return H.tensorToImage(asBytes(floats), width, height, channels);
	},
};

export const llm = {
	// The llm folder (core/, apps/, plugins/), as the runner was pointed at it.
	root: globalThis.__llm_root ?? 'llm',

	// A line on stdout, now — console.log is collected and shown when the run ends.
	print(...parts) { H.print(parts.map((p) => (typeof p === 'string' ? p : JSON.stringify(p))).join(' ')); },
	// Milliseconds since the runner started.
	now() { return H.now(); },

	readText(path) { return H.readText(path); },
	readBytes(path) { return H.readBytes(path); },
	writeBytes(path, bytes) { H.writeBytes(path, bytes instanceof Uint8Array ? bytes : asBytes(bytes)); },
	// Hand bytes to the program running this job in-process (llm::pipeline::Job,
	// read back with job.output(name)) instead of writing a file. Only there: the
	// runner executable has nobody to hand them to.
	canOutput() { return typeof globalThis.__llm_job_output === 'function'; },
	output(name, bytes) {
		if (!this.canOutput()) throw new Error(`output('${name}') needs a program running the job in-process; write a file instead`);
		globalThis.__llm_job_output(name, bytes instanceof Uint8Array ? bytes : asBytes(bytes));
	},
	exists(path) { return H.exists(path); },
	fileStamp(path) { return H.fileStamp(path); },
	// A directory's entries, [{ name, dir }], sorted by name (none when it is missing).
	listDir(path) { return H.listDir(path); },
	makeDir(path) { H.makeDir(path); },
	base64Encode(bytes) { return H.base64Encode(bytes); },
	base64Decode(text) { return H.base64Decode(text); },

	// A path under the llm folder: llm.path("core/kernels/x.shady").
	path(relative) { return `${this.root}/${relative}`; },

	open(path) { return new Model(path, H.modelOpen(path)); },
	openTokenizer(vocabPath, mergesPath, configPath = '', extraSpecials = null) {
		const extraJson = extraSpecials ? (typeof extraSpecials === 'string' ? extraSpecials : JSON.stringify(extraSpecials)) : '';
		return new Tokenizer(H.tokenizerOpenFiles(vocabPath, mergesPath, configPath, extraJson));
	},

	// Gaussian noise for a seed — the same numbers the C3 pipelines drew.
	randomNormal(count, seed) { return H.randomNormal(count, seed); },
	randomSeed() { return H.randomSeed(); },

	image,
	video,

	// The creature plugin's rig fit in native code (lib/host/rig_fit.c3), when
	// this host has it: RigFit.native's packing, the params changed in place.
	rigFitNative: typeof H.rigFitSteps === 'function',
	rigFitEvaluate(...args) { return H.rigFitEvaluate(...args); },
	rigFitSteps(...args) { return H.rigFitSteps(...args); },

	// The joint-finder trainer's host loops in native code (lib/host/finder_train.c3),
	// when this host has them; train.js keeps the JavaScript as the reference.
	trainNative: typeof H.orthonormalRows === 'function',
	orthonormalRows(z, n, d) { H.orthonormalRows(z, n, d); return z; },
	imageComposite(...args) { H.imageComposite(...args); },
	imageCropNearest(...args) { H.imageCropNearest(...args); },
	imageBackdrop(...args) { H.imageBackdrop(...args); },

	// Dense meshes cleaned up and decimated in native code
	// (lib/host/mesh_simplify.c3; core/mesh/simplify.js wraps it).
	meshNative: typeof H.meshSimplify === 'function',
	meshSimplify(positions, indices, params) { return H.meshSimplify(positions, indices, params); },
	meshShellSurface(...args) { return H.meshShellSurface(...args); },
	meshVoxelize(positions, indices, params) { return H.meshVoxelize(positions, indices, params); },
	meshFlexiCubes(...args) { return H.meshFlexiCubes(...args); },

	// Register the plugin this file is. The runner calls `load(config)` once and
	// then `generate(config)` — or, as a server, `handle(request)` per request
	// (or `generate` with the request's JSON over the config, when there is no
	// `handle`).
	plugin(definition) { globalThis.__llm_plugin = definition; },

	// Server mode: the request being answered, and the answer.
	request() { return H.request(); },
	respond(status, contentType, body) { H.respond(status, contentType, body); },

	// Seconds, to one decimal, since `start` (an llm.now()).
	since(start) { return ((H.now() - start) / 1000).toFixed(2) + 's'; },
};
