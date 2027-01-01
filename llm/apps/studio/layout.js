// Card height and field-position estimates matching Studio v2's compact
// single-line node cards (used for framing, auto-layout, groups, drop targets,
// minimap, and UI tests).

import { Doc, defOf, isSetting, isWired } from './doc.js';
import { visibleCardInputs } from './fields.js';
import { NODE_HEAD, NODE_ROW, NODE_PAD, FIELD_H, PROMPT_H, FIELD_GAP, NOTE_MIN_H, NOTE_MAX_H, nodeWidthOf } from './theme.js';

export function noteTextHeight(n) {
	const text = String(n?.params?.text ?? '');
	const lines = text.split('\n');
	let total = 0;
	for (const line of lines) total += Math.max(1, Math.ceil(line.length / 54));
	return Math.max(NOTE_MIN_H, Math.min(NOTE_MAX_H, total * 15 + 24));
}

export function layoutOf(n, image, { showAdvanced = false, isRemote = false } = {}) {
	const def = defOf(n.type);
	const w = nodeWidthOf(def);
	if (n.collapsed) return { def, w, h: NODE_HEAD, fields: [] };
	if (n.type === 'core.note') {
		const box = noteTextHeight(n);
		const textInput = def.inputs?.find((i) => i.name === 'text');
		return {
			def,
			w,
			h: NODE_HEAD + NODE_PAD / 2 + box + NODE_PAD,
			fields: textInput ? [{ input: textInput, x: NODE_PAD, y: NODE_HEAD + NODE_PAD / 2, w: w - 2 * NODE_PAD, h: box }] : [],
		};
	}

	let sockets = 0;
	for (const input of def.inputs) {
		if (!isSetting(input) || isWired(n.params[input.name])) sockets++;
	}
	const { shown, hiddenCount } = visibleCardInputs(n, def, showAdvanced, isRemote);
	const rowsH = Math.max(sockets, def.outputs.length) * NODE_ROW;
	let y = NODE_HEAD + NODE_PAD / 2 + rowsH;
	const fields = [];
	const inner = w - 2 * NODE_PAD;

	for (const input of shown) {
		const box = input.multiline ? PROMPT_H : FIELD_H;
		fields.push({ input, x: NODE_PAD, y, w: inner, h: box });
		y += box + FIELD_GAP;
	}
	if (hiddenCount > 0 || showAdvanced) {
		const hasHidden = visibleCardInputs(n, def, false, isRemote).hiddenCount > 0;
		if (hasHidden) y += 20 + FIELD_GAP;
	}
	if (image) {
		y += Math.min(inner * image.height / image.width, 220) + FIELD_GAP;
	}
	return { def, w, h: y + (shown.length || rowsH || image ? NODE_PAD : NODE_PAD / 2), fields };
}

Doc.heightOf = (n) => layoutOf(n).h;
