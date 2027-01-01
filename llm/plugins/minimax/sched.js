// MiniMax H3 temporal grid helpers, flow shift math, simple scheduler, and
// deterministic res_multistep (eta = 0) / euler updates.
// Exact port of ComfyUI comfy_extras/nodes_minimax_h3.py,
// comfy/ldm/minimax/model.py, and comfy/k_diffusion/sampling.py.

export const FPS = 24;
export const AUDIO_LATENT_FPS = 40;
export const FRAME_PER_TOKEN = [1, 4, 4, 4, 4];
export const FRAME_RESCALE = 5.0 / 3.0;
export const DEFAULT_SHIFT_VIDEO = 12.0;
export const DEFAULT_SHIFT_AUDIO = 3.0;

export function alignFrameCount(n) {
	let f = Math.max(5, Math.trunc(n));
	while (f % 17 !== 5) f++;
	return f;
}

export function videoLatentT(frameCount) {
	return frameCount <= 5 ? 2 : Math.floor((frameCount - 5) / 17) * 5 + 2;
}

export function temporalShape(length) {
	const frameCount = alignFrameCount(length);
	const latentT = videoLatentT(frameCount);
	const audioT = Math.round((frameCount / FPS) * AUDIO_LATENT_FPS);
	return { frameCount, latentT, audioT };
}

export function secondsToFrames(seconds) {
	const raw = Math.max(0, Number(seconds) || 0) * FPS;
	const k = Math.max(0, Math.round((raw - 5) / 17));
	return k * 17 + 5;
}

export function temporalShapeFromSeconds(seconds) {
	return temporalShape(secondsToFrames(seconds));
}

export function timeSnrShift(shift, t) {
	return (shift * t) / (1.0 + (shift - 1.0) * t);
}

export function timeShiftSigma(sigma, fromShift, toShift) {
	const base = sigma / (fromShift + sigma * (1.0 - fromShift));
	return (toShift * base) / (1.0 + (toShift - 1.0) * base);
}

// ComfyUI simple_scheduler over 1000-entry ModelSamplingDiscreteFlow table.
export function simpleSigmas(steps, shift = DEFAULT_SHIFT_VIDEO, timesteps = 1000) {
	const table = new Float32Array(timesteps);
	for (let k = 0; k < timesteps; k++) {
		table[k] = timeSnrShift(shift, (k + 1) / timesteps);
	}
	const sigs = new Float32Array(steps + 1);
	const ss = timesteps / steps;
	for (let x = 0; x < steps; x++) {
		sigs[x] = table[timesteps - (1 + Math.floor(x * ss))];
	}
	sigs[steps] = 0.0;
	return sigs;
}

// Deterministic res_multistep update (eta = 0, cfg_pp = false) in place on x.
// Matches comfy/k_diffusion/sampling.py::res_multistep with CONST denoised = x - v * sigma.
export function resMultistepUpdate(x, denoised, oldDenoised, sigma, sigmaNext, sigmaPrev) {
	const n = x.length;
	if (sigmaNext === 0) {
		for (let i = 0; i < n; i++) x[i] = denoised[i];
		return;
	}
	if (!oldDenoised) {
		const dt = sigmaNext - sigma;
		const invS = 1.0 / sigma;
		for (let i = 0; i < n; i++) {
			const d = (x[i] - denoised[i]) * invS;
			x[i] = x[i] + d * dt;
		}
		return;
	}
	const t = -Math.log(sigma);
	const tNext = -Math.log(sigmaNext);
	const tPrev = -Math.log(sigmaPrev);
	const h = tNext - t;
	const c2 = (tPrev - t) / h;
	const nh = -h;
	const phi1 = Math.expm1(nh) / nh;
	const phi2 = (phi1 - 1.0) / nh;
	let b1 = phi1 - phi2 / c2;
	let b2 = phi2 / c2;
	if (!Number.isFinite(b1)) b1 = 0.0;
	if (!Number.isFinite(b2)) b2 = 0.0;
	const eNegH = Math.exp(nh);
	const hb1 = h * b1;
	const hb2 = h * b2;
	for (let i = 0; i < n; i++) {
		x[i] = eNegH * x[i] + hb1 * denoised[i] + hb2 * oldDenoised[i];
	}
}

// Plain Euler update for CONST flow prediction: x0 = x - v * sigma => d = v.
export function eulerUpdate(x, velocity, dt) {
	const n = x.length;
	for (let i = 0; i < n; i++) x[i] = x[i] + velocity[i] * dt;
}
