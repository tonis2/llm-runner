#!/usr/bin/env python3
"""Build a standalone plugin registry.json (and optional exported repo tree).

Usage:
  python3 tools/build_registry.py --exclude creature --export ../llm-runner-plugins
  python3 tools/build_registry.py --plugins-dir llm/plugins --base-url https://raw.githubusercontent.com/user/llm-runner-plugins/main --out registry.json
"""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

INCLUDE_EXTS = {".js", ".json", ".shady", ".md"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_plugin_files(plugin_dir: Path) -> list[dict]:
    files = []
    for root, dirs, names in os.walk(plugin_dir):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__pycache__")
        for name in sorted(names):
            if name.startswith(".") or name == ".installed.json":
                continue
            p = Path(root) / name
            if p.suffix.lower() not in INCLUDE_EXTS:
                continue
            rel = p.relative_to(plugin_dir).as_posix()
            files.append({
                "path": rel,
                "sha256": sha256_file(p),
                "size": p.stat().st_size,
            })
    return files


def build_registry(plugins_dir: Path, excludes: set[str], base_url: str, export_dir: Path | None) -> dict:
    entries = []
    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)

    for child in sorted(plugins_dir.iterdir()):
        if not child.is_dir() or child.name.startswith(".") or child.name in excludes:
            continue
        manifest_path = child / "plugin.json"
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        pid = child.name
        files = collect_plugin_files(child)
        if not files:
            continue

        if export_dir is not None:
            dst_plugin = export_dir / pid
            if dst_plugin.exists():
                shutil.rmtree(dst_plugin)
            for f in files:
                src = child / f["path"]
                dst = dst_plugin / f["path"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)

        templates = []
        raw_tpls = manifest.get("templates")
        if isinstance(raw_tpls, list):
            templates = raw_tpls
        else:
            tpl_dir = child / "templates"
            if tpl_dir.is_dir():
                for tf in sorted(tpl_dir.glob("*.json")):
                    templates.append({
                        "file": f"templates/{tf.name}",
                        "title": tf.stem,
                        "description": "",
                    })

        entries.append({
            "id": pid,
            "name": manifest.get("name", pid),
            "version": str(manifest.get("version", "0.1")),
            "description": manifest.get("description", ""),
            "requires_core": int(manifest.get("requires_core", 1)),
            "nodes": manifest.get("nodes"),
            "main": manifest.get("main"),
            "templates": templates,
            "models": manifest.get("models", []),
            "files": files,
        })

    registry = {
        "schema": 1,
        "plugins": entries,
    }
    if base_url:
        registry["base_url"] = base_url.rstrip("/")
    return registry


def main() -> None:
    ap = argparse.ArgumentParser(description="Build llm-runner plugin registry.json")
    ap.add_argument("--plugins-dir", default="llm/plugins", help="Source plugins folder")
    ap.add_argument("--exclude", action="append", default=[], help="Plugin folder name to exclude (repeatable)")
    ap.add_argument("--base-url", default="", help="Optional base URL recorded in registry.json")
    ap.add_argument("--out", default="", help="Output registry.json path")
    ap.add_argument("--export", default="", help="Optional directory to copy plugin folders + registry.json into")
    args = ap.parse_args()

    plugins_dir = Path(args.plugins_dir)
    if not plugins_dir.is_dir():
        raise SystemExit(f"plugins directory not found: {plugins_dir}")

    export_dir = Path(args.export) if args.export else None
    registry = build_registry(plugins_dir, set(args.exclude), args.base_url, export_dir)

    out_path = Path(args.out) if args.out else ((export_dir / "registry.json") if export_dir else Path("registry.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(registry['plugins'])} plugins)")


if __name__ == "__main__":
    main()
