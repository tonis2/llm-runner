// Golden check for MiniMax H3 Qwen3-VL-32B NVFP4+AWQ text & vision encoder
// against ComfyUI MiniMaxH3TEModel outputs in /tmp/minimax_ref_text.

import { llm, image } from '/core/llm.js';
import { submit } from '/core/gpu.js';
import { encodeMiniMaxPrompt } from '/plugins/minimax/text.js';

const DIR = '/tmp/minimax_ref_text';
const TE = '/workspace/ComfyUI/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors';
const TOK_DIR = '/workspace/ComfyUI/comfy/text_encoders/qwen25_tokenizer';

function readF32(name) {
	const b = llm.readBytes(`${DIR}/${name}`);
	return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
}
function compare(label, got, ref) {
	if (got.length !== ref.length) throw new Error(`${label}: len mismatch ${got.length} vs ${ref.length}`);
	let dot = 0, ng = 0, nr = 0, sq = 0, maxAbs = 0;
	for (let i = 0; i < got.length; i++) {
		const g = got[i], r = ref[i];
		dot += g * r; ng += g * g; nr += r * r;
		const d = g - r;
		sq += d * d;
		const ad = Math.abs(d);
		if (ad > maxAbs) maxAbs = ad;
	}
	const cos = dot / (Math.sqrt(ng) * Math.sqrt(nr) + 1e-12);
	const relL2 = Math.sqrt(sq / (nr + 1e-12));
	llm.print(`  ${label}: cos=${cos.toFixed(6)} relL2=${relL2.toExponential(3)} maxAbs=${maxAbs.toExponential(3)}`);
	return { cos, relL2, maxAbs };
}

const meta = JSON.parse(llm.readText(`${DIR}/meta.json`));
const fails = [];

for (const tc of meta.cases) {
	const imgs = tc.image ? [image.load(`${DIR}/${tc.image}`)] : [];
	const out = await encodeMiniMaxPrompt(TE, tc.prompt, { tokenizerDir: TOK_DIR, images: imgs });
	submit();
	const bytes = out.tensor.buffer.readBytes();
	const got = new Float32Array(bytes.buffer, bytes.byteOffset, out.n * out.dim);
	const ref = readF32(tc.ref);
	const refTags = tc.tags;
	out.dispose();

	const tagsOk = out.n === tc.seq && out.tokenTags.length === refTags.length && refTags.every((v, i) => v === out.tokenTags[i]);
	llm.print(`[${tc.name}] seq=${out.n} (want ${tc.seq}) tagsOk=${tagsOk}`);
	if (!tagsOk) {
		fails.push(`${tc.name}: seq/tags mismatch (${out.n} vs ${tc.seq})`);
		continue;
	}
	const st = compare(tc.name, got, ref);
	if (st.cos < 0.999 || st.relL2 > 0.02) {
		fails.push(`${tc.name}: cos=${st.cos.toFixed(5)} relL2=${st.relL2.toExponential(2)}`);
	}
}

if (fails.length) throw new Error(`minimax_verify_text FAILED: ${fails.join('; ')}`);
llm.print('=== minimax_verify_text: all ok ===');
