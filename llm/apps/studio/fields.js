// The editor for one setting, built the same way inside a node card and in the
// inspector: a switch for BOOL, a dropdown for ENUM, a number field (with a new
// random seed beside `seed`), a path with a file picker, and text - a box of
// lines when the input is multi-line.

import { llm } from '/core/llm.js';
import { app, safe } from './app.js';
import { THEME } from './theme.js';

const { Row, TextField, Select, Checkbox, Button } = three.ui;

// Text typed into a number field that does not read back as the number it
// holds ("-", "0.", "1.50"), by node and input, with the value it held then,
// so the field keeps showing it until the value changes.
const drafts = new Map();
const lastFixedSeeds = new Map();

function draftText(draftKey, v) {
	const d = drafts.get(draftKey);
	if (d && Object.is(d.value, v)) return d.text;
	drafts.delete(draftKey);
	return v === undefined ? '' : String(v);
}

// `width` and `height` are in points on screen; `textSize` scales the whole
// editor, which is how a node's editors follow the zoom.
export function editor(n, input, { key, width, height = 0, textSize = 12 }) {
	const v = n.params[input.name] ?? input.default;
	const set = (value) => { app.doc.setParam(n.id, input.name, value); app.changed(); };
	const draftKey = `${n.id}:${input.name}`;
	const side = Math.round(textSize * 2.1); // a square button beside a field
	const gap = Math.max(2, Math.round(textSize / 3));
	const button = (label, onClick, extra = {}) => new Button(label, safe(onClick), {
		key: `${key}:button`, size: [side, height || side], textSize, ...extra,
	});

	switch (input.type) {
		case 'BOOL':
			return new Checkbox(input.name, !!v, safe(set), { key, textSize });
		case 'ENUM': {
			const options = input.options ?? [];
			return new Select(options, Math.max(0, options.indexOf(String(v))), safe((i) => set(options[i])), {
				key, size: [width, 0], textSize,
			});
		}
		case 'INT':
		case 'FLOAT': {
			const seed = input.name === 'seed';
			const auto = seed && typeof v === 'number' && v < 0;
			const autoW = Math.round(textSize * 3.8);
			const field = new TextField({
				key,
				text: draftText(draftKey, v),
				size: [seed ? width - side - autoW - 2 * gap : width, 0],
				textSize,
				onChange: safe((t) => {
					const x = Number(t);
					if (t.trim() !== '' && Number.isFinite(x)) {
						const value = input.type === 'INT' ? Math.trunc(x) : x;
						if (String(value) === t) drafts.delete(draftKey);
						else drafts.set(draftKey, { text: t, value });
						set(value);
					} else {
						drafts.set(draftKey, { text: t, value: v });
						app.changed();
					}
				}),
			});
			if (!seed) return field;
			return new Row({ gap, cross: 'center' }, field,
				button('↻', () => {
					drafts.delete(draftKey);
					const next = llm.randomSeed();
					lastFixedSeeds.set(draftKey, next);
					set(next);
				}),
				button('Auto', () => {
					drafts.delete(draftKey);
					if (auto) {
						set(lastFixedSeeds.get(draftKey) ?? llm.randomSeed());
					} else {
						lastFixedSeeds.set(draftKey, v);
						set(-1);
					}
				}, {
					key: `${key}:auto`,
					size: [autoW, height || side],
					...(auto ? { color: THEME.accent } : {}),
				}),
			);
		}
		case 'PATH':
			return new Row({ gap, cross: 'center' },
				new TextField({
					key, text: v ?? '', size: [width - side - gap, 0], textSize, placeholder: input.kind ?? 'path',
					onChange: safe((t) => set(t || undefined)),
				}),
				button('…', () => app.widgets.dialogs.pickFile(n.id, input)),
			);
		default:
			return new TextField({
				key, text: v ?? '', size: [width, input.multiline ? height : 0], textSize,
				multiline: !!input.multiline, placeholder: input.name,
				onChange: safe((t) => set(t)),
			});
	}
}
