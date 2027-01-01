// MiniMax H3 audio-video graph nodes: loaders, conditioning (T2V/FL2V/Ref2V),
// packed AV DiT sampler (res_multistep/euler), Video/Audio VAE decoders, and MP4 output.

import { llm, image, video } from '/core/llm.js';
import { defineNodes } from '/core/graph/registry.js';
import { saveNodeOutput } from '/core/graph/output.js';
import { encodeMiniMaxPrompt } from './text.js';
import { MiniMaxDiT, VIDEO_LATENT_DIM, AUDIO_LATENT_DIM } from './dit.js';
import { MiniMaxVideoVAE, decodeVideoLatents, encodeImageLatent } from './video_vae.js';
import { decodeAudioLatents } from './audio_vae.js';
import {
	FPS, temporalShapeFromSeconds, simpleSigmas, resMultistepUpdate, eulerUpdate,
	DEFAULT_SHIFT_VIDEO, DEFAULT_SHIFT_AUDIO,
} from './sched.js';

function middleFrameImage(vid) {
	const mid = Math.floor(vid.frames / 2);
	const frameBytes = vid.width * vid.height * 3;
	const pixels = vid.rgb.slice(mid * frameBytes, (mid + 1) * frameBytes);
	return { width: vid.width, height: vid.height, channels: 3, pixels };
}

defineNodes('minimax', {
	'minimax.text_encoder': {
		title: 'MiniMax text encoder',
		category: 'loaders',
		description: 'Qwen3-VL-32B NVFP4+AWQ safetensors for MiniMax H3. Reads visual.* from the same file; streams LM layers one at a time.',
		inputs: { path: 'PATH(text_encoder)', tokenizer_dir: 'STRING=' },
		outputs: { encoder: 'TEXT_ENCODER' },
		run({ path, tokenizer_dir }) {
			if (!llm.exists(path)) throw new Error(`no text encoder at ${path}`);
			return { encoder: { kind: 'minimax_qwen3vl', path, tokenizerDir: tokenizer_dir || '' } };
		},
	},

	'minimax.video_vae': {
		title: 'MiniMax video VAE',
		category: 'loaders',
		description: 'MiniMax H3 ViT3DDecoder + EncoderFCN3D safetensors.',
		inputs: { path: 'PATH(vae)' },
		outputs: { vae: 'VAE' },
		run({ path }) {
			if (!llm.exists(path)) throw new Error(`no video VAE at ${path}`);
			const handle = new MiniMaxVideoVAE(path);
			return { vae: { kind: 'minimax_video', format: 'minimax_video', path, handle, dispose() { handle.dispose(); } } };
		},
	},

	'minimax.audio_vae': {
		title: 'MiniMax audio VAE',
		category: 'loaders',
		description: 'MiniMax H3 BigVGAN 32 kHz stereo audio VAE safetensors.',
		inputs: { path: 'PATH(vae)' },
		outputs: { vae: 'VAE' },
		run({ path }) {
			if (!llm.exists(path)) throw new Error(`no audio VAE at ${path}`);
			return { vae: { kind: 'minimax_audio', format: 'minimax_audio', path } };
		},
	},

	'minimax.load': {
		title: 'MiniMax H3 DiT',
		category: 'loaders',
		description: 'MiniMax H3 INT8 ConvRot AV DiT (fl2va or ref2va), with optional Turbo/custom BF16 LoRA(s) applied to unrotated activations.',
		inputs: { path: 'PATH(dit)', lora: 'LORA+?' },
		outputs: { model: 'MODEL' },
		async run({ path, lora }) {
			if (!llm.exists(path)) throw new Error(`no DiT at ${path}`);
			const dit = new MiniMaxDiT(path);
			const loras = (lora ?? []).flat();
			await dit.load(loras);
			return {
				model: {
					family: 'minimax',
					dit,
					dispose() { dit.dispose(); },
				},
			};
		},
	},

	'minimax.condition': {
		title: 'MiniMax H3 prompt',
		category: 'conditioning',
		description: 'Encodes raw prompt (no chat template) plus optional keyframes (fl2v) or reference images (ref2v) via Qwen3-VL-32B and the Video VAE. Duration is in seconds, auto-aligned to 24 fps (17k + 5 frames).',
		inputs: {
			encoder: 'TEXT_ENCODER',
			vae: 'VAE?',
			prompt: 'STRING*=',
			width: 'INT=1344',
			height: 'INT=768',
			seconds: 'FLOAT=3.0',
			mode: 'ENUM(fl2v|ref2v)=fl2v',
			first_frame: 'IMAGE?',
			last_frame: 'IMAGE?',
			ref_image_1: 'IMAGE?',
			ref_image_2: 'IMAGE?',
		},
		outputs: { cond: 'CONDITIONING' },
		async run({ encoder, vae, prompt, width, height, seconds, mode, first_frame, last_frame, ref_image_1, ref_image_2 }) {
			if (encoder.kind !== 'minimax_qwen3vl') throw new Error(`minimax.condition needs minimax.text_encoder, not ${encoder.kind}`);
			const W = Math.max(32, Math.round(width / 32) * 32);
			const H = Math.max(32, Math.round(height / 32) * 32);
			const { frameCount, latentT, audioT } = temporalShapeFromSeconds(seconds);
			llm.print(`  [minimax/cond] ${W}x${H}, ${seconds}s -> ${frameCount}f (${(frameCount / FPS).toFixed(2)}s @ ${FPS}fps)`);

			const images = [];
			const keyframes = [];
			const refs = [];
			let refItems = null;

			if (mode === 'ref2v') {
				refItems = [];
				for (const img of [ref_image_1, ref_image_2]) {
					if (!img) continue;
					const scale = Math.min(1.0, Math.sqrt((W * H) / (img.width * img.height)));
					const tw = Math.max(32, Math.round((img.width * scale) / 32) * 32);
					const th = Math.max(32, Math.round((img.height * scale) / 32) * 32);
					const resized = (img.width === tw && img.height === th) ? img : image.resize(img, tw, th);
					images.push(resized);
					refItems.push({ type: 'image' });
					if (vae) {
						const enc = encodeImageLatent(vae.handle ?? vae.path, resized);
						refs.push({ kind: 'image', h: enc.h, w: enc.w, latent: enc.data });
					}
				}
			} else {
				if (first_frame) {
					const img = (first_frame.width === W && first_frame.height === H) ? first_frame : image.resize(first_frame, W, H);
					images.push(img);
					keyframes.push({ resolvedFrameIndex: 0, img });
				}
				if (last_frame) {
					const img = (last_frame.width === W && last_frame.height === H) ? last_frame : image.cropTo(last_frame, W, H);
					images.push(img);
					keyframes.push({ resolvedFrameIndex: frameCount - 1, img });
				}
				if (keyframes.length > 0 && !vae) {
					throw new Error('fl2v keyframe conditioning needs minimax.video_vae wired into `vae`');
				}
				for (const kf of keyframes) {
					const enc = encodeImageLatent(vae.handle ?? vae.path, kf.img);
					kf.latent = enc.data;
					kf.t = enc.t;
					delete kf.img;
				}
			}

			const encOut = await encodeMiniMaxPrompt(encoder.path, prompt || '', {
				tokenizerDir: encoder.tokenizerDir,
				images,
				refItems,
			});
			return {
				cond: {
					family: 'minimax',
					...encOut,
					width: W,
					height: H,
					frameCount,
					latentT,
					latentH: H / 16,
					latentW: W / 16,
					audioT,
					keyframes: keyframes.length > 0 ? keyframes : null,
					refs: refs.length > 0 ? refs : null,
				},
			};
		},
	},

	'minimax.sample': {
		title: 'MiniMax H3 sampler',
		category: 'sampling',
		description: 'Guidance-free packed audio-video denoising using ModelSamplingAV carry scaling and res_multistep (eta=0) or euler.',
		inputs: {
			positive: 'CONDITIONING',
			model: 'MODEL',
			steps: 'INT=8',
			seed: 'INT=42',
			shift_video: `FLOAT=${DEFAULT_SHIFT_VIDEO}`,
			shift_audio: `FLOAT=${DEFAULT_SHIFT_AUDIO}`,
			sampler: 'ENUM(res_multistep|euler)=res_multistep',
		},
		outputs: { video_latent: 'LATENT(minimax_video)', audio_latent: 'LATENT(minimax_audio)' },
		async run({ positive, model, steps, seed, shift_video, shift_audio, sampler }, ctx) {
			if (positive.family !== 'minimax') throw new Error(`minimax.sample needs minimax conditioning, not ${positive.family}`);
			if (model.family !== 'minimax') throw new Error(`minimax.sample needs minimax.load model, not ${model.family}`);
			const dit = model.dit;
			const { latentT, latentH, latentW, audioT } = positive;
			const actualSeed = seed < 0 ? llm.randomSeed() : seed;
			const videoLen = VIDEO_LATENT_DIM * latentT * latentH * latentW;
			const audioLen = AUDIO_LATENT_DIM * 2 * audioT;
			const videoX = llm.randomNormal(videoLen, actualSeed);
			const audioX = llm.randomNormal(audioLen, actualSeed + 1);
			const sigmas = simpleSigmas(steps, shift_video);
			const audioScale = shift_video / shift_audio;

			const t0 = llm.now();
			const refinedText = await dit.preprocessText(positive.tensor, positive.dim, positive.n);
			let oldDenoisedV = null;
			let oldDenoisedA = null;
			try {
				for (let s = 0; s < steps; s++) {
					const ts = llm.now();
					const sigma = sigmas[s];
					const sigmaNext = sigmas[s + 1];
					const sigmaPrev = s > 0 ? sigmas[s - 1] : sigma;
					const { videoVel, audioVel } = await dit.forward(
						videoX, audioX, refinedText, positive.n, positive.tokenTags,
						latentT, latentH, latentW, audioT, sigma,
						{ shiftVideo: shift_video, shiftAudio: shift_audio, audioScale, keyframes: positive.keyframes, refs: positive.refs, seed: actualSeed },
					);
					if (sampler === 'euler') {
						const dt = sigmaNext - sigma;
						eulerUpdate(videoX, videoVel, dt);
						eulerUpdate(audioX, audioVel, dt);
					} else {
						const denV = new Float32Array(videoLen);
						const denA = new Float32Array(audioLen);
						for (let i = 0; i < videoLen; i++) denV[i] = videoX[i] - videoVel[i] * sigma;
						for (let i = 0; i < audioLen; i++) denA[i] = audioX[i] - audioVel[i] * sigma;
						resMultistepUpdate(videoX, denV, oldDenoisedV, sigma, sigmaNext, sigmaPrev);
						resMultistepUpdate(audioX, denA, oldDenoisedA, sigma, sigmaNext, sigmaPrev);
						oldDenoisedV = denV;
						oldDenoisedA = denA;
					}
					llm.print(`  step ${s + 1}/${steps}: sigma ${sigma.toFixed(4)} -> ${sigmaNext.toFixed(4)}  ${(llm.now() - ts).toFixed(0)}ms`);
					await ctx.progress(s + 1, steps, {});
				}
			} finally {
				refinedText.dispose();
				dit.releaseWork();
			}

			// Undo ModelSamplingAV carry scale before handing audio latents to Audio VAE.
			if (audioScale !== 1.0) {
				const inv = 1.0 / audioScale;
				for (let i = 0; i < audioLen; i++) audioX[i] *= inv;
			}
			llm.print(`  [minimax/sample] ${steps} steps [${latentT}x${latentH}x${latentW} + audio ${audioT}] in ${llm.since(t0)}`);
			return {
				video_latent: { format: 'minimax_video', data: videoX, channels: VIDEO_LATENT_DIM, t: latentT, h: latentH, w: latentW },
				audio_latent: { format: 'minimax_audio', data: audioX, channels: AUDIO_LATENT_DIM, t: audioT, h: 2, w: audioT },
			};
		},
	},

	'minimax.decode_video': {
		title: 'MiniMax decode video',
		category: 'latent',
		inputs: { vae: 'VAE', latent: 'LATENT(minimax_video)' },
		outputs: { video: 'VIDEO', preview: 'IMAGE' },
		async run({ vae, latent }) {
			if (vae.kind !== 'minimax_video') throw new Error(`minimax.decode_video needs minimax.video_vae, not ${vae.kind}`);
			const vid = await decodeVideoLatents(vae.handle ?? vae.path, latent.data, latent.t, latent.h, latent.w);
			return { video: vid, preview: middleFrameImage(vid) };
		},
	},

	'minimax.decode_audio': {
		title: 'MiniMax decode audio',
		category: 'latent',
		inputs: { vae: 'VAE', latent: 'LATENT(minimax_audio)' },
		outputs: { audio: 'AUDIO' },
		async run({ vae, latent }) {
			if (vae.kind !== 'minimax_audio') throw new Error(`minimax.decode_audio needs minimax.audio_vae, not ${vae.kind}`);
			const audio = await decodeAudioLatents(vae.path, latent.data, latent.t);
			return { audio };
		},
	},

	'minimax.save_video': {
		title: 'Save MiniMax video',
		category: 'image',
		description: 'Muxes RGB frames + optional stereo PCM into an H.264/AAC MP4. When connected to a remote server, `save_to` chooses server, local, or both.',
		output: true,
		inputs: {
			video: 'VIDEO',
			audio: 'AUDIO?',
			path: 'STRING=output/minimax-#.mp4',
			save_to: 'ENUM(server|local|both)=server',
		},
		outputs: {},
		run({ video: vid, audio: aud, path, save_to }, ctx) {
			const mp4 = video.encodeMp4({
				width: vid.width,
				height: vid.height,
				fps: vid.fps,
				frames: vid.rgb,
				audio: aud ? aud.samples : null,
				sampleRate: aud?.sampleRate ?? 32000,
				channels: aud?.channels ?? 2,
			});
			const saved = saveNodeOutput(ctx, { path, bytes: mp4, saveTo: save_to, mime: 'video/mp4', numberHash: true });
			if (saved.output) llm.print(`  saved ${saved.output} (${vid.width}x${vid.height}, ${vid.frames}f @ ${vid.fps}fps${aud ? ', audio' : ''}, ${mp4.length} bytes)`);
			if (saved.localTarget) llm.print(`  queued local save ${saved.localTarget} (${mp4.length} bytes)`);
			return {
				...saved,
				...(ctx?.remoteJob ? { image: middleFrameImage(vid) } : {}),
				width: vid.width,
				height: vid.height,
				frames: vid.frames,
				fps: vid.fps,
			};
		},
	},
});
