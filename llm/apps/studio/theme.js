// Colours, typography, category tints, and shell dimensions for Studio v2
// (Modern ComfyUI v2 / Linear dark slate). three.c3l renders CUI into an _SRGB
// target, so hex colors are linearized to match true sRGB appearance on screen.

function srgbToLinear(c) {
	return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

export function hex(h, a = 1) {
	const r = srgbToLinear(((h >> 16) & 255) / 255);
	const g = srgbToLinear(((h >> 8) & 255) / 255);
	const b = srgbToLinear((h & 255) / 255);
	return [r, g, b, a];
}

export const CUI_THEME = {
	surface: hex(0x151820),
	panel: hex(0x181c24),
	control: hex(0x232936),
	hover: hex(0x2d3444),
	active: hex(0x262d3c),
	border: [1.0, 1.0, 1.0, 0.07],
	accent: hex(0x4f8cff),
	accentHover: hex(0x689eff),
	onAccent: hex(0xf8fafc),
	text: hex(0xeef0f6),
	muted: hex(0x8e98ab),
	danger: hex(0xf87171),
	dangerBg: hex(0x471c22),
	success: hex(0x34d399),
	shadow: [0.0, 0.0, 0.0, 0.55],
	textSize: 12,
	radius: 6,
};

export const THEME = {
	surface: CUI_THEME.surface,
	panel: CUI_THEME.panel,
	control: CUI_THEME.control,
	header: hex(0x151820),
	body: hex(0x12151b),
	rail: hex(0x12151b),
	canvas: hex(0x0f1116),
	grid: [1.0, 1.0, 1.0, 0.055],
	accent: CUI_THEME.accent,
	accentHover: CUI_THEME.accentHover,
	text: CUI_THEME.text,
	dim: CUI_THEME.muted,
	border: CUI_THEME.border,
	hover: CUI_THEME.hover,
	active: CUI_THEME.active,
	pill: hex(0x1a1e28, 0.96),
	node: hex(0x1d212b),
	nodeHeader: hex(0x252b38),
	nodeBorder: [1.0, 1.0, 1.0, 0.09],
	running: CUI_THEME.success,
	error: CUI_THEME.danger,
	warning: hex(0xfbbf24),
	cached: hex(0x748096),
	radius: 6,
	nodeRadius: 8,
};

// Muted dark-slate header tints keyed by category.
export const CATEGORY_COLOR = {
	loaders: hex(0x222c42),
	conditioning: hex(0x3d2c1c),
	sampling: hex(0x2e2444),
	latent: hex(0x3d2233),
	image: hex(0x1d3442),
	'3d': hex(0x1b3831),
	motion: hex(0x332440),
	pose: hex(0x3f291e),
	creature: hex(0x283622),
	notes: hex(0x3a321c),
	output: hex(0x1a382c),
	missing: hex(0x521d20),
};

// Brighter dot colors for the Nodes palette and Minimap.
export const CATEGORY_ACCENT = {
	loaders: hex(0x6ba3fa),
	conditioning: hex(0xf2ab4c),
	sampling: hex(0xb88cfa),
	latent: hex(0xf28cc7),
	image: hex(0x59c2f5),
	'3d': hex(0x59d9b8),
	motion: hex(0xc280f5),
	pose: hex(0xf59952),
	creature: hex(0x8fd673),
	notes: hex(0xe8be5a),
	output: hex(0x40d694),
	missing: hex(0xf56b6b),
};

export function categoryColor(def) {
	if (!def) return THEME.nodeHeader;
	if (def.missing) return CATEGORY_COLOR.missing;
	if (def.output) return CATEGORY_COLOR.output;
	return CATEGORY_COLOR[def.category] ?? THEME.nodeHeader;
}

export function categoryAccent(def) {
	if (!def) return THEME.accent;
	if (def.missing) return CATEGORY_ACCENT.missing;
	if (def.output) return CATEGORY_ACCENT.output;
	return CATEGORY_ACCENT[def.category] ?? THEME.accent;
}

export const GROUP_PALETTE = [
	{ name: 'Blue', color: hex(0x4f8cff) },
	{ name: 'Violet', color: hex(0xa375f5) },
	{ name: 'Amber', color: hex(0xf0a838) },
	{ name: 'Emerald', color: hex(0x33cc8f) },
	{ name: 'Rose', color: hex(0xf06b8f) },
	{ name: 'Slate', color: hex(0x8c99b3) },
];

// Port colours by type, so a wire says what it carries at a glance.
export const TYPE_COLOR = {
	IMAGE: hex(0x61baf9),
	LATENT: hex(0xf999cc),
	CONDITIONING: hex(0xf9ab3d),
	MODEL: hex(0xb399f5),
	TEXT_ENCODER: hex(0xf9d140),
	VAE: hex(0xf97575),
	LORA: hex(0x75db94),
	REFERENCES: hex(0x4dd1e0),
	POSE: hex(0xf58f42),
	MOTION: hex(0xc27af5),
	MESH: hex(0x7adbcc),
	VIDEO: hex(0x52d6a0),
	AUDIO: hex(0xf285b8),
	ANY: hex(0xccd1db),
};
export const PRIMITIVE_COLOR = hex(0x949eb3);

export function typeColor(type) { return TYPE_COLOR[type] ?? PRIMITIVE_COLOR; }

// Shell dimensions (in points).
export const TOP_BAR_H = 34;
export const FOOTER_H = 24;
export const RAIL_W = 44;
export const SPLITTER_W = 4;
export const DEFAULT_DRAWER_W = 264;
export const DEFAULT_INSPECTOR_W = 310;

// Compatibility aliases for older helpers/tests.
export const BAR_H = TOP_BAR_H;
export const STATUS_H = FOOTER_H;
export const TAB_H = 36;
export const PALETTE_W = RAIL_W + DEFAULT_DRAWER_W;
export const INSPECTOR_W = DEFAULT_INSPECTOR_W;

// Node geometry, in graph units (one unit is one point at zoom 1).
export const NODE_W = 256;
export const NODE_HEAD = 26;
export const NODE_ROW = 22;
export const NODE_PAD = 8;

export const FIELD_H = 24;
export const LABEL_H = 14;
export const PROMPT_H = 84;
export const FIELD_GAP = 5;
export const NOTE_MIN_H = 120;
export const NOTE_MAX_H = 340;

const COMPACT_CATEGORIES = new Set(['loaders', 'latent']);

export function nodeWidthOf(def) {
	if (!def) return NODE_W;
	if (def.category === 'notes') return 392;
	if (def.inputs?.some((i) => i.multiline)) return 300;
	if (def.output || COMPACT_CATEGORIES.has(def.category)) return 232;
	return NODE_W;
}
