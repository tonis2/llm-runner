// Remote directory browser for Studio when connected to `llm-runner serve`.
// Uses `backend.listDir(path)` and optionally offers a `[Server | Local (upload)]`
// switch for `PATH(image)` and `PATH(mesh)` inputs.

import { THEME } from './theme.js';

const { Column, Row, Scroll, Tree, TextField, Button, Label, FileBrowser } = three.ui;

function matchMask(name, mask) {
	if (!mask || mask.length === 0) return true;
	const lower = name.toLowerCase();
	return mask.some((m) => {
		if (m.startsWith('*.')) return lower.endsWith(m.slice(1).toLowerCase());
		return lower === m.toLowerCase();
	});
}

function joinPath(dir, name) {
	if (!dir || dir === '/') return `/${name}`;
	return `${dir.replace(/\/+$/, '')}/${name}`;
}

export function renderRemotePicker({
	dialogs,
	pick,
	backend,
	mask,
	folder,
	allowLocalUpload,
	safe,
	onChoose,
	onCancel,
}) {
	const tabButton = (id, label) => new Button(label, safe(() => {
		dialogs.pickMode = id;
		dialogs.update();
	}), {
		key: `pickTab:${id}`,
		size: [140, 26],
		color: dialogs.pickMode === id ? THEME.accent : THEME.header,
	});

	const header = allowLocalUpload
		? new Row({ gap: 6 }, tabButton('server', 'Server'), tabButton('local', 'Local (upload)'))
		: new Label('Server filesystem', { color: THEME.dim, textSize: 11 });

	if (allowLocalUpload && dialogs.pickMode === 'local') {
		return new Column({ gap: 8 },
			header,
			new Scroll({ key: `pickLocalScroll:${pick.node}:${pick.input}`, size: [496, 290] },
				new FileBrowser({
					key: `pickLocalBrowser:${pick.node}:${pick.input}`,
					start: '.',
					mask,
					onChoose: safe(async (localPath) => {
						dialogs.remoteError = '';
						dialogs.remoteLoading = true;
						dialogs.update();
						try {
							const up = await backend.uploadFile(localPath);
							onChoose(up.path, localPath);
						} catch (e) {
							dialogs.remoteError = e.message || String(e);
						} finally {
							dialogs.remoteLoading = false;
							dialogs.update();
						}
					}),
				})),
			...(dialogs.remoteLoading ? [new Label('uploading…', { color: THEME.dim, textSize: 11 })] : []),
			...(dialogs.remoteError ? [new Label(dialogs.remoteError, { color: THEME.error, textSize: 11 })] : []),
			new Row({ gap: 8 }, new Button('Cancel', safe(onCancel))),
		);
	}

	const entries = (dialogs.remoteEntries ?? []).filter((e) => e.dir || (!folder && matchMask(e.name, mask)));
	const rows = entries.map((e) => ({
		label: e.dir ? `${e.name}/` : e.name,
		trailing: e.dir ? 'dir' : '',
		depth: 0,
		entry: e,
	}));

	return new Column({ gap: 8 },
		header,
		new Row({ gap: 6, cross: 'center' },
			new TextField({
				key: `remotePath:${pick.node}:${pick.input}`,
				text: dialogs.remotePathInput,
				size: [370, 0],
				onChange: (t) => { dialogs.remotePathInput = t; },
			}),
			new Button('Go', safe(() => dialogs.browseRemote(dialogs.remotePathInput)), { size: [54, 26] }),
			new Button('Up', safe(() => dialogs.browseRemote(dialogs.remoteParent || '/')), { size: [54, 26] }),
		),
		...(dialogs.remoteLoading ? [new Label('loading…', { color: THEME.dim, textSize: 11 })] : []),
		...(dialogs.remoteError ? [new Label(dialogs.remoteError, { color: THEME.error, textSize: 11 })] : []),
		new Scroll({ key: `remoteScroll:${pick.node}:${pick.input}`, size: [496, 250] },
			new Tree({
				key: `remoteTree:${pick.node}:${pick.input}`,
				rows,
				selected: -1,
				onSelect: safe((i) => {
					const row = rows[i];
					if (!row) return;
					const full = joinPath(dialogs.remoteDir, row.entry.name);
					if (row.entry.dir) {
						dialogs.browseRemote(full);
					} else {
						onChoose(full, null);
					}
				}),
			})),
		new Row({ gap: 8 },
			new Button('Cancel', safe(onCancel)),
			...(folder ? [new Button('Use this folder', safe(() => onChoose(dialogs.remoteDir, null)))] : []),
		),
	);
}
