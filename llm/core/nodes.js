// The nodes every graph uses, whatever the model: images in and out, the
// shared loaders (text encoder, VAE, LoRA), and the VAE encode/decode that any
// denoiser's latent goes through.

import { llm, image } from './llm.js';
import { defineNodes } from '/core/graph/registry.js';
import { saveNodeOutput } from '/core/graph/output.js';
import { vaeKind, KIND_FORMAT, FORMATS, encodeImage, decodeLatent } from '/core/vae/latents.js';
import { readMeshGlb, meshGlb, vertexNormals } from '/core/mesh/glb.js';

defineNodes('core', {
	'core.note': {
		title: 'Note',
		category: 'notes',
		description: 'Sticky note / setup instructions on the canvas. Ignored when running the graph.',
		inputs: { title: 'STRING=Note', text: 'STRING*=' },
		outputs: {},
		run() { return {}; },
	},

	'core.load_image': {
		title: 'Load image',
		category: 'image',
		inputs: { path: 'PATH(image)' },
		outputs: { image: 'IMAGE' },
		run({ path }) {
			// An image may also arrive already decoded (the server's init_images).
			return { image: typeof path === 'string' ? image.load(path) : path };
		},
	},

	'core.resize': {
		title: 'Resize image',
		category: 'image',
		description: 'crop: cover width x height and centre-crop. exact: stretch. fit16: long side to `width`, sides rounded to 16.',
		inputs: { image: 'IMAGE', width: 'INT=1024', height: 'INT=1024', mode: 'ENUM(crop|exact|fit16)=crop' },
		outputs: { image: 'IMAGE' },
		run({ image: img, width, height, mode }) {
			if (mode === 'exact') return { image: image.resize(img, width, height) };
			if (mode === 'fit16') return { image: image.fit16(img, width) };
			return { image: image.cropTo(img, width, height) };
		},
	},

	'core.save_image': {
		title: 'Save image',
		category: 'image',
		description: 'Writes a PNG. A # in the name becomes the next free number. When connected to a remote server, `save_to` chooses server, local, or both.',
		output: true,
		inputs: { image: 'IMAGE', path: 'STRING=output/image-#.png', save_to: 'ENUM(server|local|both)=server' },
		outputs: {},
		run({ image: img, path, save_to }, ctx) {
			const png = image.encodePng(img);
			const saved = saveNodeOutput(ctx, { path, bytes: png, saveTo: save_to, mime: 'image/png', numberHash: true });
			if (saved.output) llm.print(`  saved ${saved.output} (${img.width}x${img.height})`);
			if (saved.localTarget) llm.print(`  queued local save ${saved.localTarget} (${img.width}x${img.height})`);
			return { ...saved, ...(ctx?.remoteJob ? { image: img } : {}), width: img.width, height: img.height };
		},
	},

	'core.preview': {
		title: 'Preview',
		category: 'image',
		description: 'Hands the image back to whoever ran the graph (the editor, a server request) without saving it.',
		output: true,
		inputs: { image: 'IMAGE' },
		outputs: {},
		run({ image: img }) { return { image: img, width: img.width, height: img.height }; },
	},

	'core.load_mesh': {
		title: 'Load mesh',
		category: '3d',
		description: 'A .glb\'s first mesh: its positions and faces.',
		inputs: { path: 'PATH(mesh)' },
		outputs: { mesh: 'MESH' },
		run({ path }) {
			if (!llm.exists(path)) throw new Error(`no mesh at ${path}`);
			return { mesh: readMeshGlb(path) };
		},
	},

	'core.save_mesh': {
		title: 'Save mesh',
		category: '3d',
		description: 'Writes a .glb. A # in the name becomes the next free number. When connected to a remote server, `save_to` chooses server, local, or both.',
		output: true,
		inputs: { mesh: 'MESH', path: 'STRING=output/mesh-#.glb', save_to: 'ENUM(server|local|both)=server' },
		outputs: {},
		run({ mesh, path, save_to }, ctx) {
			const { positions, indices } = mesh;
			const bytes = meshGlb({
				name: mesh.name ?? 'mesh', positions, indices, normals: mesh.normals ?? vertexNormals(positions, indices),
				generator: 'llm-runner', extras: mesh.stats ?? null,
			});
			const saved = saveNodeOutput(ctx, { path, bytes, saveTo: save_to, mime: 'model/gltf-binary', numberHash: true });
			const vertices = positions.length / 3, faces = indices.length / 3;
			if (saved.output) llm.print(`  saved ${saved.output} (${vertices} vertices, ${faces} faces)`);
			return { ...saved, vertices, faces };
		},
	},

	'core.text_encoder': {
		title: 'Text encoder',
		category: 'loaders',
		description: 'A Qwen3 GGUF. Its layers stream through VRAM one at a time while it runs.',
		inputs: { path: 'PATH(text_encoder)' },
		outputs: { encoder: 'TEXT_ENCODER' },
		run({ path }) {
			if (!llm.exists(path)) throw new Error(`no text encoder at ${path}`);
			return { encoder: { kind: 'qwen3', path } };
		},
	},

	'core.vae': {
		title: 'VAE',
		category: 'loaders',
		description: 'A Flux 2 VAE, the Flux 1 VAE (ae.safetensors) or taef1; the kind is read from the file.',
		inputs: { path: 'PATH(vae)' },
		outputs: { vae: 'VAE' },
		run({ path }) {
			const m = llm.open(path);
			const kind = vaeKind(m);
			m.close();
			return { vae: { kind, format: KIND_FORMAT[kind], path } };
		},
	},

	'core.lora': {
		title: 'LoRA',
		category: 'loaders',
		description: 'An adapter to fold into a model. Chain them: each adds to the list it is given.',
		inputs: { path: 'PATH(lora)', strength: 'FLOAT=1', lora: 'LORA?' },
		outputs: { lora: 'LORA' },
		run({ path, strength, lora }) { return { lora: [...(lora ?? []), { path, strength }] }; },
	},

	'core.vae_encode': {
		title: 'VAE encode',
		category: 'latent',
		description: 'An image into the VAE\'s latent space, cropped to width x height first (0 keeps the image\'s size, rounded down to 16).',
		inputs: { vae: 'VAE', image: 'IMAGE', width: 'INT=0', height: 'INT=0' },
		outputs: { latent: 'LATENT' },
		async run({ vae, image: img, width, height }) {
			const w = Math.floor((width || img.width) / 16) * 16;
			const h = Math.floor((height || img.height) / 16) * 16;
			const t0 = llm.now();
			const latent = await encodeImage(vae.path, image.cropTo(img, w, h));
			llm.print(`  [vae] encoded ${w}x${h} to ${latent.format} [${latent.channels}, ${latent.h}, ${latent.w}] in ${llm.since(t0)}`);
			return { latent };
		},
	},

	'core.vae_decode': {
		title: 'VAE decode',
		category: 'latent',
		inputs: { vae: 'VAE', latent: 'LATENT' },
		outputs: { image: 'IMAGE' },
		async run({ vae, latent }) {
			const t0 = llm.now();
			const factor = FORMATS[latent.format].factor;
			const width = latent.w * factor, height = latent.h * factor;
			const pixels = await decodeLatent(vae.path, latent);
			const img = image.fromTensor(pixels, width, height, pixels.length / (width * height));
			llm.print(`  [phase] vae_decode: ${llm.since(t0)}`);
			return { image: img };
		},
	},
});
