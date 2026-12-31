// GVHMR as Studio v2 graph nodes.
//
//   gvhmr.load -> MODEL (lightweight handle; GPU weights stream sequentially per run)
//   gvhmr.pose_video (MODEL, video path) -> MOTION, IMAGE (frame-0 kp2d preview)

import * as op from '/core/ops.js';
import { defineNodes } from '/core/graph/registry.js';
import { resolveCheckpoints } from './weights.js';
import { parseBox, runGvhmrPipeline } from './pipeline.js';

defineNodes('gvhmr', {
	'gvhmr.load': {
		title: 'Load GVHMR',
		category: 'motion',
		description: 'GVHMR checkpoints folder containing gvhmr/, hmr2/, vitpose/, and yolo/. Stages load sequentially so peak VRAM stays low.',
		inputs: {
			path: 'PATH(gvhmr)',
			linear: 'ENUM(q8|f32)=q8',
			tracker: 'ENUM(yolo|keypoint)=yolo',
			matrix_cores: 'BOOL=true',
		},
		outputs: { model: 'MODEL' },
		run(i) {
			op.useMatrixCores(i.matrix_cores);
			const ckpts = resolveCheckpoints(i.path, { needYolo: i.tracker !== 'keypoint' });
			return {
				model: {
					family: 'gvhmr',
					path: i.path,
					ckpts,
					linear: i.linear,
					tracker: i.tracker,
					matrixCores: i.matrix_cores,
					dispose() {},
				},
			};
		},
	},

	'gvhmr.pose_video': {
		title: 'GVHMR pose video',
		category: 'motion',
		description: 'Recovers world-grounded 3D SMPL-X 22-joint motion from an .mp4/.mov video or folder of PNG/JPEG frames. Plugs into motion.save_glb / motion.save_bvh.',
		inputs: {
			model: 'MODEL',
			video: 'PATH(video)',
			static_cam: 'BOOL=false',
			f_mm: 'FLOAT=0',
			focal: 'FLOAT=0',
			bbox: 'STRING=',
			first: 'INT=0',
			count: 'INT=0',
			stride: 'INT=1',
			fps: 'FLOAT=0',
			postproc: 'BOOL=true',
			facing: 'ENUM(forward|camera)=forward',
		},
		outputs: { motion: 'MOTION', preview: 'IMAGE' },
		async run(i, ctx) {
			op.useMatrixCores(i.model.matrixCores ?? true);
			const res = await runGvhmrPipeline({
				modelPath: i.model.path,
				videoPath: i.video,
				linear: i.model.linear ?? 'q8',
				tracker: i.model.tracker ?? 'yolo',
				staticCam: i.static_cam,
				fMm: i.f_mm,
				focal: i.focal,
				bbox: parseBox(i.bbox),
				first: i.first,
				count: i.count,
				stride: i.stride,
				fps: i.fps,
				postproc: i.postproc,
				facing: i.facing,
				onProgress: (cur, total) => ctx?.progress(cur, total),
			});
			return { motion: res.clip, preview: res.preview };
		},
	},
});
