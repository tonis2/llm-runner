// GVHMR (World-Grounded Human Motion Recovery) as an llm-runner CLI plugin.
//
//   llm-runner gvhmr model="/run/media/tonis/extra/AI models/gvhmr" video=clip.mp4 \
//       [glb=motion.glb] [bvh=motion.bvh] [output=gvhmr.json] [preview=kp2d.png] \
//       [static_cam=false] [f_mm=0] [focal=0] [bbox=x1,y1,x2,y2] \
//       [first=0] [count=0] [stride=1] [fps=0] [postproc=true] [facing=forward] \
//       [linear=q8] [repose=gvhmr.json] [tracker=yolo|keypoint]

import { llm } from '/core/llm.js';
import * as op from '/core/ops.js';
import { writeText, utf8 } from '/core/graph/plugins.js';
import { resolveCheckpoints } from './weights.js';
import {
	parseBox, runGvhmrPipeline, solveFromPreproc,
	serializePreproc, deserializePreproc, gvhmrClipGlb, gvhmrClipBvh,
} from './pipeline.js';

const flag = (v, otherwise) => (v === undefined || v === null || v === '' ? otherwise : v === true || v === 'true' || v === '1');

llm.plugin({
	name: 'gvhmr',
	async generate(config) {
		const t0 = llm.now();
		if (!config.model) throw new Error('model= is the GVHMR checkpoints folder');
		op.useMatrixCores(flag(config.matrix_cores, true));

		const staticCam = flag(config.static_cam, false);
		const postproc = flag(config.postproc, true);
		const facing = config.facing ?? 'forward';
		let clip, preproc, preview;

		if (config.repose) {
			llm.print(`=== GVHMR repose: ${config.repose} ===`);
			const ckpts = resolveCheckpoints(config.model, { needYolo: false });
			preproc = deserializePreproc(llm.readText(config.repose));
			if (config.fps && Number(config.fps) > 0) preproc.fps = Number(config.fps);
			clip = await solveFromPreproc(ckpts.gvhmr, preproc, { staticCam, postproc, facing });
		} else {
			const src = config.video ?? config.frames;
			if (!src) throw new Error('video= (mp4/mov), frames= (folder), or repose= (gvhmr.json) is required');
			llm.print(`=== GVHMR: ${src} ===`);
			const res = await runGvhmrPipeline({
				modelPath: config.model,
				videoPath: src,
				linear: config.linear ?? 'q8',
				tracker: config.tracker ?? 'yolo',
				staticCam,
				fMm: Number(config.f_mm ?? 0),
				focal: Number(config.focal ?? 0),
				bbox: parseBox(config.bbox),
				first: Number(config.first ?? 0),
				count: Number(config.count ?? 0),
				stride: Number(config.stride ?? 1),
				fps: Number(config.fps ?? 0),
				postproc,
				facing,
				flipTest: flag(config.flip_test, true),
			});
			clip = res.clip;
			preproc = res.preproc;
			preview = res.preview;
		}

		const glbBytes = gvhmrClipGlb(clip);
		const glbPath = config.glb ?? (config.bvh ? null : 'motion.glb');
		if (glbPath) {
			llm.writeBytes(glbPath, glbBytes);
			llm.print(`  wrote ${glbPath}`);
		}
		if (config.bvh) {
			writeText(config.bvh, gvhmrClipBvh(clip));
			llm.print(`  wrote ${config.bvh}`);
		}
		if (config.output) {
			writeText(config.output, serializePreproc(preproc));
			llm.print(`  wrote ${config.output}`);
		}
		if (config.preview && preview) {
			llm.image.savePng(config.preview, preview);
			llm.print(`  wrote ${config.preview}`);
		}
		if (llm.canOutput()) {
			llm.output('glb', glbBytes);
			if (config.output) llm.output('gvhmr.json', utf8(serializePreproc(preproc)));
		}
		llm.print(`=== done in ${llm.since(t0)} (${clip.frames} frames @ ${clip.fps.toFixed(2)} fps) ===`);
		return glbPath ?? config.bvh;
	},
});
