// Compact single-line editors for Studio v2: scrubbable DragFloat for numbers,
// basename-only file pills on cards (full editable path in Inspector), inline
// labelled ENUM selects on cards, and advanced-param visibility helpers.

import { llm } from '/core/llm.js';
import { app, safe } from './app.js';
import { THEME } from './theme.js';

const { Row, TextField, Select, Checkbox, Button, Label, DragFloat, Tooltip } = three.ui;

const PRIMARY_INPUTS = new Set([
	'prompt', 'path', 'weights', 'width', 'height', 'seconds', 'steps', 'seed', 'cfg',
	'strength', 'resolution', 'mode', 'vertices', 'lora', 'positive', 'negative',
]);

const FORCE_ADVANCED = new Set(['cfg_rescale', 'merge_lora', 'text_pad']);

export function baseName(path) {
	if (!path) return '';
	return String(path).replace(/\\/g, '/').split('/').pop() || String(path);
}

export function isAdvancedInput(def, input, isRemote = false) {
	if (input.name === 'save_to') return !isRemote;
	if (FORCE_ADVANCED.has(input.name)) return true;
	if (!input.optional) return false;
	return !PRIMARY_INPUTS.has(input.name);
}

export function visibleCardInputs(n, def, showAdvanced = false, isRemote = false) {
	if (n.type === 'core.note') {
		return { shown: (def.inputs ?? []).filter((i) => i.name === 'text'), hiddenCount: 0 };
	}
	const shown = [];
	let hiddenCount = 0;
	for (const input of def.inputs ?? []) {
		if (!['STRING', 'INT', 'FLOAT', 'BOOL', 'ENUM', 'PATH'].includes(input.type)) continue;
		const v = n.params?.[input.name];
		if (v !== null && typeof v === 'object' && !Array.isArray(v) && typeof v.from === 'string') continue;
		if (Array.isArray(v) && v.length > 0 && v.every((x) => x && typeof x.from === 'string')) continue;
		const isDefault = v === undefined || v === input.default;
		const adv = isAdvancedInput(def, input, isRemote);
		if (adv && isDefault && !showAdvanced) {
			hiddenCount++;
			continue;
		}
		shown.push(input);
	}
	return { shown, hiddenCount };
}

export function paramRange(input) {
	const name = input.name;
	if (name === 'steps') return { min: 1, max: 150, step: 1, decimals: 0, speed: 0.25 };
	if (name === 'width' || name === 'height') return { min: 0, max: 4096, step: 16, decimals: 0, speed: 2.0 };
	if (name === 'seconds') return { min: 0.2, max: 30, step: 0.1, decimals: 1, speed: 0.05, suffix: 's' };
	if (name === 'resolution') return { min: 256, max: 2048, step: 32, decimals: 0, speed: 2.0 };
	if (name === 'cfg') return { min: 0, max: 20, step: 0.1, decimals: 2, speed: 0.05 };
	if (name === 'strength') return { min: 0, max: 1, step: 0.01, decimals: 2, speed: 0.005 };
	if (name === 'seed') return { min: 0, max: 0, step: 1, decimals: 0, speed: 1.0 };
	if (name === 'vertices') return { min: 100, max: 50000, step: 100, decimals: 0, speed: 20.0 };
	if (input.type === 'INT') return { min: input.min ?? 0, max: input.max ?? 0, step: 1, decimals: 0, speed: 0.5 };
	return { min: input.min ?? 0, max: input.max ?? 0, step: 0.05, decimals: 2, speed: 0.02 };
}

const lastFixedSeeds = new Map();

export function editor(n, input, { key, width, height = 0, textSize = 12, compact = false }) {
	const v = n.params[input.name] ?? input.default;
	const setLive = (value) => { app.doc.setParam(n.id, input.name, value); app.changed(); };
	const setDiscrete = (value) => {
		app.doc.checkpoint(`edit ${n.id}.${input.name}`);
		app.doc.setParam(n.id, input.name, value);
		app.changed();
	};
	const draftKey = `${n.id}:${input.name}`;
	const btnH = height || 24;
	const side = 24;
	const gap = 4;

	switch (input.type) {
		case 'BOOL':
			return new Checkbox(input.name, !!v, safe(setDiscrete), { key, textSize });
		case 'ENUM': {
			const options = input.options ?? [];
			const selected = Math.max(0, options.indexOf(String(v)));
			if (!compact) {
				return new Select(options, selected, safe((i) => setDiscrete(options[i])), {
					key, size: [width, 0], textSize,
				});
			}
			const labelW = Math.round(width * 0.38);
			const selectW = Math.max(60, width - labelW - gap);
			return new Row({ gap, cross: 'center', size: [width, 24] },
				new Label(input.name, { textSize: 11, color: THEME.dim, size: [labelW, 18] }),
				new Select(options, selected, safe((i) => setDiscrete(options[i])), {
					key, size: [selectW, 0], textSize: 11,
				}),
			);
		}
		case 'INT':
		case 'FLOAT': {
			const range = paramRange(input);
			const seed = input.name === 'seed';
			const auto = seed && typeof v === 'number' && v < 0;
			const autoW = 38;
			const fieldW = seed ? Math.max(72, width - side - autoW - 2 * gap) : width;
			const numVal = Number.isFinite(Number(v)) ? Number(v) : 0;
			const coerceNum = (val) => (input.type === 'INT' ? Math.round(val) : Math.round(val * 1000) / 1000);
			const drag = new DragFloat({
				key,
				label: input.name,
				...(range.suffix ? { suffix: range.suffix } : {}),
				value: numVal,
				min: range.min,
				max: range.max,
				speed: range.speed,
				step: range.step,
				decimals: range.decimals,
				size: [fieldW, btnH],
				textSize,
				onChange: safe((val) => {
					app.doc.beginFieldEdit();
					setLive(coerceNum(val));
				}),
				onCommit: safe((val) => {
					setLive(coerceNum(val));
					app.doc.endFieldEdit(`edit ${n.id}.${input.name}`);
				}),
			});
			if (!seed) return drag;
			return new Row({ gap, cross: 'center' },
				drag,
				new Tooltip('Random seed', new Button('↻', safe(() => {
					const next = llm.randomSeed();
					lastFixedSeeds.set(draftKey, next);
					setDiscrete(next);
				}), { key: `${key}:rand`, size: [side, btnH], textSize })),
				new Tooltip('Toggle random seed per run (-1)', new Button('Auto', safe(() => {
					if (auto) {
						setDiscrete(lastFixedSeeds.get(draftKey) ?? llm.randomSeed());
					} else {
						lastFixedSeeds.set(draftKey, v);
						setDiscrete(-1);
					}
				}), {
					key: `${key}:auto`,
					size: [autoW, btnH],
					textSize: 10,
					...(auto ? { color: THEME.accent } : {}),
				})),
			);
		}
		case 'PATH': {
			const pick = () => app.widgets.dialogs.pickFile(n.id, input);
			const missingReq = !input.optional && !v;
			if (compact) {
				const shown = v ? baseName(v) : `Choose ${input.kind || 'file'}…`;
				const maxChars = Math.max(12, Math.floor((width - side - gap - 14) / 6.3));
				const clipped = shown.length > maxChars ? `${shown.slice(0, maxChars - 1)}…` : shown;
				const tip = missingReq ? `Required: choose ${input.kind || 'file'} (see Setup Note)` : (v || `Choose ${input.kind || 'file'}`);
				return new Tooltip(tip,
					new Row({ gap, cross: 'center' },
						new Button(clipped, safe(pick), {
							key: `${key}:pill`,
							size: [width - side - gap, btnH],
							textSize: 11,
							textColor: missingReq ? THEME.warning : (v ? THEME.text : THEME.dim),
						}),
						new Button('…', safe(pick), { key: `${key}:button`, size: [side, btnH], textSize }),
					),
				);
			}
			return new Row({ gap, cross: 'center' },
				new TextField({
					key, text: v ?? '', size: [width - side - gap, 0], textSize, placeholder: input.kind ?? 'path',
					onChange: safe((t) => { app.doc.beginFieldEdit(); setLive(t || undefined); }),
					onSubmit: safe(() => app.doc.endFieldEdit(`edit ${n.id}.${input.name}`)),
				}),
				new Button('…', safe(pick), { key: `${key}:button`, size: [side, btnH], textSize }),
			);
		}
		default:
			return new TextField({
				key,
				text: v ?? '',
				size: [width, input.multiline ? height : 0],
				textSize,
				multiline: !!input.multiline,
				placeholder: n.type === 'core.note' ? 'Write notes or setup instructions…' : (input.multiline ? 'Enter prompt…' : input.name),
				onChange: safe((t) => { app.doc.beginFieldEdit(); setLive(t); }),
				onSubmit: safe(() => app.doc.endFieldEdit(`edit ${n.id}.${input.name}`)),
			});
	}
}
