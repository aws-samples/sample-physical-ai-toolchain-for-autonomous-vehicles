#!/usr/bin/env python3
"""ncore_lidars.py — the plan check of the LiDAR of your own NCore sequence (NCORE_S3) for a LiDAR depth control.

  python3 -I bin/lib/ncore_lidars.py <cli> <stage> <NCORE_S3 folder> [<NCORE_LIDAR>]

The rule is pick_lidar of scripts/transfer_ncore/ncore_plan.py, which the runner applies again: NCORE_LIDAR, else the
only LiDAR. A refusal exits 1 with its fix on stdout. Else exit 0 and a line on stderr. An unreadable folder only
warns: the runner stops the run after the GPU setup. A PhysicalAI-AV clip is not read: it has one LiDAR. Standard
library only.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TIMEOUT = 60  # seconds of one AWS CLI call
# The LiDAR control option of each stage, and the option without a LiDAR
CONTROL = {
    "transfer": ("--ncore-control lidar|both", "--ncore-control preset"),
    "cosmos3-transfer": ("--ncore-control lidar|both", "--ncore-control preset"),
    "transfer-mv": ("--mv-control lidar", "--mv-control s3 --mv-control-s3 <control videos>"),
}


def ncore_plan():
    """The runner's rule, loaded by path."""
    spec = importlib.util.spec_from_file_location("ncore_plan", ROOT / "scripts/transfer_ncore/ncore_plan.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def aws(*args: str) -> str | None:
    """The stdout of one AWS CLI call, or None when it fails."""
    try:
        r = subprocess.run(["aws", *args], capture_output=True, text=True, timeout=TIMEOUT)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def sequence_lidars(folder: str, plan) -> list[str] | None:
    """The LiDAR IDs of the folder's sequence JSON files, or None when none can be read."""
    listing = aws("s3", "ls", folder)
    if listing is None:
        return None
    rows = (line.split(None, 3) for line in listing.splitlines())  # date, time, size, name
    names = [p[3] for p in rows if len(p) == 4 and p[3].endswith(".json")]
    ids: list[str] | None = None
    for name in names:
        text = aws("s3", "cp", folder + name, "-")
        try:
            meta = json.loads(text) if text is not None else None
        except ValueError:
            meta = None
        if isinstance(meta, dict) and "component_stores" in meta:  # a sequence JSON, not another file
            ids = (ids or []) + [i for i in plan.lidar_ids(meta) if i not in (ids or [])]
    return ids


def main(argv: list[str]) -> int:
    if len(argv) not in (3, 4) or argv[1] not in CONTROL:
        print(f"usage: ncore_lidars.py <cli> <{'|'.join(CONTROL)}> <NCORE_S3 folder> [<NCORE_LIDAR>]", file=sys.stderr)
        return 2
    cli, stage, folder = argv[:3]
    requested = argv[3] if len(argv) == 4 else ""
    folder = folder.rstrip("/") + "/"
    control, without = CONTROL[stage]
    plan = ncore_plan()
    ids = sequence_lidars(folder, plan)
    if ids is None:
        print(
            f"WARNING: cannot read the sequence JSON of {folder}: its LiDARs are not checked (the runner checks them "
            "after the GPU setup)",
            file=sys.stderr,
        )
        return 0
    try:
        lidar = plan.pick_lidar(ids, requested or None)
    except ValueError:
        if requested:
            have = ", ".join(ids) or "none"
            print(f"--ncore-lidar {requested} is not a LiDAR of the NCore sequence {folder} (it has: {have})")
        elif not ids:
            print(f"the NCore sequence {folder} has no LiDAR for the depth control of {control}: use {without}")
        else:
            print(
                f"the NCore sequence {folder} has the LiDARs {', '.join(ids)}: name the one for the depth control, "
                f"for example {cli} launch {stage} … --ncore-lidar {ids[0]}"
            )
        return 1
    print(f"ncore: the LiDAR depth control renders {lidar} of {folder}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
