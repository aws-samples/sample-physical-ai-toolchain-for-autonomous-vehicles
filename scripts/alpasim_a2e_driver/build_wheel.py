#!/usr/bin/env python3
"""build_wheel.py — the plugin wheel <dist>-<VERSION>-py3-none-any.whl of a built-in AlpaSim driver: pai_alpamayo2_edge
(alpamayo2_edge, alpamayo2_edge_1cam; docs/design/alpamayo2-edge.md D13) or pai_a2e_robotics (a2e_robotics_1cam;
scripts/alpasim_a2er_driver/README.md).

  build_wheel.py --src <plugin dir> --out <dir> [--dist pai_alpamayo2_edge|pai_a2e_robotics]

One pure-Python wheel from the .py files and configs/driver/*.yaml of <dist>/ in --src
(scripts/alpasim_a2e_driver/plugin, scripts/alpasim_a2er_driver/plugin). It declares no dependencies:
driver_plugin.sh installs it into AlpaSim's driver venv with --no-deps, and the model runs in worker.py with its own
venv. Fixed entry order and time, so the same source gives the same sha256. Prints the wheel path and its sha256.
Standard library only (the runner's python3). Exit codes: 0 built, 1 not built (the reason on stderr).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import sys
import zipfile
from pathlib import Path

DIST = "pai_alpamayo2_edge"  # the default --dist
VERSION = "1.0.0"
TAG = "py3-none-any"
# dist -> (wizard config names, model name, its class in <dist>.model, summary). The pinned AlpaSim has its own
# alpamayo2_edge, so DRIVER=alpamayo2_edge has the config pai_alpamayo2_edge (scripts/driver_plugin.py).
WHEELS = {
    "pai_alpamayo2_edge": (
        ("pai_alpamayo2_edge", "alpamayo2_edge_1cam"),
        "pai_alpamayo2_edge",
        "Alpamayo2EdgeModel",
        "AlpaSim driver for Alpamayo 2 Edge in its own venv (Physical AI Toolchain for Autonomous Vehicles on AWS)",
    ),
    "pai_a2e_robotics": (
        ("a2e_robotics_1cam",),
        "pai_a2e_robotics",
        "A2eRoboticsModel",
        "AlpaSim driver for Alpamayo 2 Edge for Robotics in its own venv, research or evaluation only "
        "(Physical AI Toolchain for Autonomous Vehicles on AWS)",
    ),
}
_DATE = (1980, 1, 1, 0, 0, 0)


def entry_points(dist: str) -> str:
    _, model, cls, _ = WHEELS[dist]
    return f"[alpasim.models]\n{model} = {dist}.model:{cls}\n\n[alpasim.configs]\n{model} = {dist}.configs\n"


class WheelError(ValueError):
    pass


def _record_hash(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def files(src: str, dist: str = DIST) -> dict[str, bytes]:
    """Path in the wheel -> content (without the dist-info files)."""
    pkg = Path(src) / dist
    if not pkg.is_dir():
        raise WheelError(f"{pkg}: no package folder")
    out: dict[str, bytes] = {}
    for p in sorted(pkg.rglob("*")):
        rel = p.relative_to(src).as_posix()
        if "__pycache__" in rel.split("/") or p.is_dir():
            continue
        if p.is_symlink() or not p.is_file():
            raise WheelError(f"{rel}: not a regular file")
        if not (rel.endswith(".py") or (rel.startswith(f"{dist}/configs/driver/") and rel.endswith(".yaml"))):
            raise WheelError(f"{rel}: only .py files and configs/driver/*.yaml go into the wheel")
        out[rel] = p.read_bytes()
    for d in WHEELS[dist][0]:
        if f"{dist}/configs/driver/{d}.yaml" not in out:
            raise WheelError(f"no configs/driver/{d}.yaml")
    return out


def build(src: str, out_dir: str, dist: str = DIST) -> tuple[Path, str]:
    if dist not in WHEELS:
        raise WheelError(f"--dist {dist!r} is not one of {sorted(WHEELS)}")
    content = files(src, dist)
    summary = WHEELS[dist][3]
    distinfo = f"{dist}-{VERSION}.dist-info"
    content[f"{distinfo}/METADATA"] = (
        f"Metadata-Version: 2.4\nName: {dist}\nVersion: {VERSION}\nSummary: {summary}\nLicense-Expression: Apache-2.0\n"
        "Requires-Python: >=3.12,<3.13\n"
    ).encode()
    content[f"{distinfo}/WHEEL"] = (
        f"Wheel-Version: 1.0\nGenerator: build_wheel.py\nRoot-Is-Purelib: true\nTag: {TAG}\n"
    ).encode()
    content[f"{distinfo}/entry_points.txt"] = entry_points(dist).encode()
    record = "".join(f"{n},{_record_hash(d)},{len(d)}\n" for n, d in sorted(content.items()))
    content[f"{distinfo}/RECORD"] = (record + f"{distinfo}/RECORD,,\n").encode()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    whl = out / f"{dist}-{VERSION}-{TAG}.whl"
    with zipfile.ZipFile(whl, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(content):
            zi = zipfile.ZipInfo(name, date_time=_DATE)
            zi.external_attr = 0o644 << 16
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, content[name])
    return whl, hashlib.sha256(whl.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dist", default=DIST, choices=sorted(WHEELS))
    a = ap.parse_args(argv)
    try:
        whl, sha = build(a.src, a.out, a.dist)
    except (WheelError, OSError) as e:
        print(f"build_wheel: {e}", file=sys.stderr)
        return 1
    print(whl, sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
