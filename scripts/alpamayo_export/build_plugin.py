"""build_plugin.py: builds the AlpaSim plugin wheel pai_alpamayo_edge-<version>-py3-none-any.whl
(docs/design/alpamayo-export.md D7).

  build_plugin.py --src DIR --export FILE --tree-digest FILE --out DIR
      Makes one pure-Python wheel from the .py files and configs/driver/*.yaml of pai_alpamayo_edge/ in --src
      (scripts/alpamayo_export/plugin), plus --tree-digest (tree_digest.py: the side that makes a tree and the side
      that checks it use the same function, D11) and --export (the export.json of this run). export.json must have
      the status passed, a built native build, trees (the digests of engines/sm120 and runtime), x86 (TensorRT and
      SM), action_space, loop (noise_seed), alpasim_ref and edge_llm. The sha256 of the wheel (DRIVER_PLUGIN_SHA256)
      pins these values too.
      The wheel version is the Edge-LLM version. The wheel declares no dependencies: it goes into the AlpaSim driver
      venv with --no-deps, and the native parts are in runtime/. The entries have a fixed order and a fixed time, so
      the same input gives the same sha256. Prints the wheel path and its sha256.
Standard library only. Exit codes: 0 = built, 1 = not built (the reason is on stderr).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

DIST = "pai_alpamayo_edge"
TAG = "py3-none-any"
ENTRY_POINTS = (
    "[alpasim.models]\nalpamayo_edge = pai_alpamayo_edge.model:AlpamayoEdgeModel\n\n"
    "[alpasim.configs]\nalpamayo_edge = pai_alpamayo_edge.configs\n"
)
REQUIRED = ("trees", "x86", "action_space", "loop", "alpasim_ref", "edge_llm")
SUMMARY = "AlpaSim driver for an Alpamayo (1) export run with TensorRT Edge-LLM engines (Physical AI Toolchain for Autonomous Vehicles on AWS)"
_DATE = (1980, 1, 1, 0, 0, 0)


class PluginError(ValueError):
    pass


def _record_hash(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def check_export(doc) -> list[str]:
    if not isinstance(doc, dict):
        return ["export.json is not an object"]
    err = [f"export.json has no {k}" for k in REQUIRED if not doc.get(k)]
    if doc.get("status") != "passed":
        err.append(f"export.json status is {doc.get('status')!r}, not passed")
    if (doc.get("native") or {}).get("status") != "built":
        err.append("the native build did not complete (export.json native)")
    trees = doc.get("trees") or {}
    for k in ("engines/sm120", "runtime"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(trees.get(k) or "")):
            err.append(f"export.json trees has no digest for {k}")
    x86 = doc.get("x86") or {}
    if not isinstance(x86.get("sm"), int) or not re.fullmatch(r"\d+(\.\d+){2,3}", str(x86.get("tensorrt") or "")):
        err.append("export.json x86 needs sm and tensorrt")
    seed = (doc.get("loop") or {}).get("noise_seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**31 - 1:
        err.append("export.json loop.noise_seed must be 0..2147483647")
    if not re.fullmatch(r"[0-9a-f]{40}", str(doc.get("alpasim_ref") or "")):
        err.append("export.json alpasim_ref must be a 40-hex commit")
    return err


def files(src: str, export: dict, tree_digest: str) -> dict[str, bytes]:
    """Path in the wheel -> content (without the dist-info files)."""
    pkg = Path(src) / DIST
    out: dict[str, bytes] = {}
    for p in sorted(pkg.rglob("*")):
        rel = p.relative_to(src).as_posix()
        if "__pycache__" in rel.split("/") or p.is_dir():
            continue
        if p.is_symlink() or not p.is_file():
            raise PluginError(f"{rel}: not a regular file")
        if not (rel.endswith(".py") or (rel.startswith(f"{DIST}/configs/driver/") and rel.endswith(".yaml"))):
            raise PluginError(f"{rel}: only .py files and configs/driver/*.yaml go into the wheel")
        out[rel] = p.read_bytes()
    for name in ("tree_digest.py", "export.json"):
        if f"{DIST}/{name}" in out:
            raise PluginError(f"{DIST}/{name} must not be in the source tree (the build adds it)")
    out[f"{DIST}/tree_digest.py"] = Path(tree_digest).read_bytes()
    out[f"{DIST}/export.json"] = (json.dumps(export, indent=1, sort_keys=True) + "\n").encode("utf-8")
    return out


def build(src: str, export_path: str, tree_digest: str, out_dir: str) -> tuple[Path, str]:
    export = json.loads(Path(export_path).read_text(encoding="utf-8"))
    err = check_export(export)
    if err:
        raise PluginError("; ".join(err))
    version = str((export.get("edge_llm") or {}).get("version") or "")
    if not re.fullmatch(r"\d+(\.\d+)*", version):
        raise PluginError(f"export.json edge_llm.version {version!r} is not a plain release version")
    content = files(src, export, tree_digest)
    distinfo = f"{DIST}-{version}.dist-info"
    content[f"{distinfo}/METADATA"] = (
        f"Metadata-Version: 2.4\nName: {DIST}\nVersion: {version}\nSummary: {SUMMARY}\nLicense-Expression: Apache-2.0\n"
        "Requires-Python: >=3.12,<3.13\n"
    ).encode()
    content[f"{distinfo}/WHEEL"] = (
        f"Wheel-Version: 1.0\nGenerator: build_plugin.py\nRoot-Is-Purelib: true\nTag: {TAG}\n"
    ).encode()
    content[f"{distinfo}/entry_points.txt"] = ENTRY_POINTS.encode()
    record = "".join(f"{n},{_record_hash(d)},{len(d)}\n" for n, d in sorted(content.items()))
    content[f"{distinfo}/RECORD"] = (record + f"{distinfo}/RECORD,,\n").encode()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    whl = out / f"{DIST}-{version}-{TAG}.whl"
    with zipfile.ZipFile(whl, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(content):
            zi = zipfile.ZipInfo(name, date_time=_DATE)
            zi.external_attr = 0o644 << 16
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, content[name])
    return whl, hashlib.sha256(whl.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("src", "export", "tree-digest", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args(argv)
    try:
        whl, sha = build(a.src, a.export, a.tree_digest, a.out)
    except (PluginError, OSError, ValueError) as e:
        print(f"build_plugin: {e}", file=sys.stderr)
        return 1
    print(whl, sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
