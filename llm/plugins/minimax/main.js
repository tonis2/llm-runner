// MiniMax H3 audio-video plugin entry point.
//
//   llm-runner minimax --config minimax.json

import { llm } from '/core/llm.js';
import { useMatrixCores } from '/core/ops.js';
import { loraList } from '/core/weights/lora.js';
import { Executor, link } from '/core/graph/executor.js';
import '/core/nodes.js';
import './nodes.js';
import { FPS, secondsToFrames } from './sched.js';

export function minimaxGraph(config) {
	const nodes = [];
	const add = (id, type, params) => nodes.push({ id, type, params });
	const width = config.width ?? 768;
	const height = config.height ?? 512;
	const seconds = config.seconds ?? (config.length != null ? Number(config.length) / FPS : 1.0);
	const steps = config.steps ?? 8;
	const mode = config.mode ?? 'fl2v';

	add('te', 'minimax.text_encoder', {
		path: config.text_model,
		tokenizer_dir: config.tokenizer_dir ?? '',
	});
	add('vvae', 'minimax.video_vae', { path: config.video_vae });
	add('avae', 'minimax.audio_vae', { path: config.audio_vae });

	const condParams = {
		encoder: link('te', 'encoder'),
		vae: link('vvae', 'vae'),
		prompt: config.prompt ?? '',
		width,
		height,
		seconds,
		mode,
	};
	if (config.first_frame) {
		add('first_frame', 'core.load_image', { path: config.first_frame });
		condParams.first_frame = link('first_frame', 'image');
	}
	if (config.last_frame) {
		add('last_frame', 'core.load_image', { path: config.last_frame });
		condParams.last_frame = link('last_frame', 'image');
	}
	if (config.ref_image_1) {
		add('ref_image_1', 'core.load_image', { path: config.ref_image_1 });
		condParams.ref_image_1 = link('ref_image_1', 'image');
	}
	if (config.ref_image_2) {
		add('ref_image_2', 'core.load_image', { path: config.ref_image_2 });
		condParams.ref_image_2 = link('ref_image_2', 'image');
	}
	add('cond', 'minimax.condition', condParams);

	let lora = null;
	loraList(config).forEach((l, i) => {
		add(`lora${i}`, 'core.lora', { path: l.path, strength: l.strength, ...(lora ? { lora } : {}) });
		lora = link(`lora${i}`, 'lora');
	});
	add('dit', 'minimax.load', { path: config.model, ...(lora ? { lora } : {}) });
	add('sample', 'minimax.sample', {
		positive: link('cond', 'cond'),
		model: link('dit', 'model'),
		steps,
		seed: config.seed ?? 42,
		shift_video: config.shift_video ?? 12.0,
		shift_audio: config.shift_audio ?? 3.0,
		sampler: config.sampler ?? 'res_multistep',
	});
	add('dec_v', 'minimax.decode_video', { vae: link('vvae', 'vae'), latent: link('sample', 'video_latent') });
	add('dec_a', 'minimax.decode_audio', { vae: link('avae', 'vae'), latent: link('sample', 'audio_latent') });
	add('save', 'minimax.save_video', {
		video: link('dec_v', 'video'),
		audio: link('dec_a', 'audio'),
		path: config.output ?? 'output/minimax-#.mp4',
		save_to: config.save_to ?? 'server',
	});
	return { nodes };
}

llm.plugin({
	name: 'minimax',
	async generate(config) {
		const start = llm.now();
		useMatrixCores(config.matrix_cores ?? true);
		const seconds = config.seconds ?? (config.length != null ? Number(config.length) / FPS : 1.0);
		llm.print(`\n=== MiniMax H3: ${config.width ?? 768}x${config.height ?? 512}, ${seconds}s (${secondsToFrames(seconds)}f), ${config.steps ?? 8} steps, seed ${config.seed ?? 42} ===`);
		const { results } = await new Executor().run(minimaxGraph(config));
		llm.print(`=== done in ${llm.since(start)} ===`);
		return results.save;
	},
});
