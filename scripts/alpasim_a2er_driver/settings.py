#!/usr/bin/env python3
"""settings.py — settings.json of the AlpaSim driver a2e_robotics_1cam (research or evaluation only;
scripts/alpasim_a2er_driver/README.md).

  settings.py --out <file> --python <venv python> --src <upstream src> --worker <worker.py> --mode indoor|offroad
              --instruction <text or ""> --default-instruction <text> --usdz <scene.usdz> --ref <A2ER_REF>
              --rev <A2ER_REV>

a2er_driver.sh runs it at prepare time with the runner's python3; the driver reads the file at
PAI_DRIVER_DATA_DIR/a2er/settings.json (plugin/pai_a2e_robotics/model.py). The scale is the one that the run's own
scene states (data_info.json generic_meta_data.<source>.scale, the rule of stated_scale in
scripts/omnidreams_renderer/scene.py): the scene's lengths are that many times the real ones. Without an own scene or
a stated scale it is 1.0, with a WARNING. Prints "<scale>\t<where from>" for the run record. Standard library only.
Exit codes: 0 written, 1 not written (the reason on stderr).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import zipfile
from pathlib import Path

MODES = ("indoor", "offroad")
# The least indoor speed (real m/s) when the recorded speed is lower (steps.py: indoor waypoint times)
SPEED_FLOOR_MPS = 0.2


def stated_scale(usdz: str) -> tuple[float, str]:
    """(scale, where from) of a scene file; (1.0, "none") when it has none or is not there."""
    try:
        with zipfile.ZipFile(usdz) as z:
            meta = json.loads(z.read("data_info.json")).get("generic_meta_data")
    except (OSError, KeyError, ValueError, AttributeError, zipfile.BadZipFile):
        return 1.0, "none"
    for k, v in (meta or {}).items() if isinstance(meta, dict) else ():
        if isinstance(v, dict) and isinstance(v.get("scale"), (int, float)) and not isinstance(v["scale"], bool):
            # The key goes into the run record: word characters, dots and dashes only
            key = re.sub(r"[^\w.-]", "_", str(k), flags=re.ASCII)[:64]
            return float(v["scale"]), f"data_info.json generic_meta_data.{key}.scale"
    return 1.0, "none"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    for k in ("out", "python", "src", "worker", "mode", "instruction", "default-instruction", "usdz", "ref", "rev"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args(argv)
    if a.mode not in MODES:
        print(f"settings.py: --mode {a.mode!r} is not one of {MODES}", file=sys.stderr)
        return 1
    if a.mode == "offroad" and a.instruction:
        print("settings.py: the offroad mode takes a goal point from the route, not an instruction", file=sys.stderr)
        return 1
    scale, scale_from = stated_scale(a.usdz)
    if not (math.isfinite(scale) and scale > 0):
        print(f"settings.py: {a.usdz} states the scale {scale} ({scale_from}), not a positive number", file=sys.stderr)
        return 1
    if scale_from == "none":
        print(f"WARNING: {a.usdz} states no scale; the driver takes scene metres as real metres", file=sys.stderr)
    indoor = a.mode == "indoor"
    doc = {
        "python": a.python,
        "worker": a.worker,
        "src": a.src,
        "mode": a.mode,
        "instruction": (a.instruction or a.default_instruction) if indoor else None,
        "instruction_source": ("launch" if a.instruction else "default") if indoor else None,
        "scale": scale,
        "scale_from": scale_from,
        "speed_floor_mps": SPEED_FLOOR_MPS,
        "pins": {"a2er_ref": a.ref, "a2er_rev": a.rev},
    }
    try:
        Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    except OSError as e:
        print(f"settings.py: {e}", file=sys.stderr)
        return 1
    print(f"{scale:g}\t{scale_from}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
