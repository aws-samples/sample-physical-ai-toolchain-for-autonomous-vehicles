#!/usr/bin/env python3
"""render_tools.py: the host-side checks and file handling of launch nurec-render (standard library only;
scripts/run_nurec_render.sh uses it).

  render_tools.py rig <rig.json>                    checks the target rig (an NDAS rig JSON) and prints one camera ID
                                                    per line. The shape that NuRec's export-custom-rig-trajectory
                                                    --rig-json reads: "camera:..." in rig.sensors, with
                                                    properties.Model = ftheta and nominalSensor2Rig_FLU
  render_tools.py scene <scene.usdz> <out>          copies the scene's rig and tracks (rig_trajectories.json,
                                                    sequence_tracks.json) to <out>/ (a USDZ is a zip; a missing file
                                                    is skipped)
  render_tools.py collect <render> <raw> <ts.json>  turns the NuRec render output (the PNGs and timestamps.json in
                                                    <render>/color/<camera>/ or <render>/<camera>/) into
                                                    <raw>/<camera>/NNNNNN.png (in name order) and one timestamps.json
                                                    (per camera: the original frame names, the renderer's record and
                                                    the fps). It prints one JSON line {"cameras": {camera: frames}}
"""

from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import sys
import zipfile

MAX_RIG_BYTES = 4 << 20
SCENE_FILES = ("rig_trajectories.json", "sequence_tracks.json")
CAMERA_ID = re.compile(r"camera_[A-Za-z0-9_]{1,96}")
# A camera ID or a rig trajectory key (<camera ID>@<sequence_id>). The output uses the camera ID.
CAMERA_DIR = re.compile(r"(camera_[A-Za-z0-9_]{1,96})(@[A-Za-z0-9._-]{1,128})?")
DEFAULT_FPS = 30.0


class ToolError(Exception):
    pass


def rig_cameras(path: str) -> list[str]:
    """The camera IDs of an NDAS rig JSON (camera:front:wide:120fov -> camera_front_wide_120fov). ToolError on a
    wrong shape."""
    if os.path.getsize(path) > MAX_RIG_BYTES:
        raise ToolError(f"{path}: larger than {MAX_RIG_BYTES} bytes")
    try:
        with open(path, encoding="utf-8") as f:
            sensors = json.load(f)["rig"]["sensors"]
    except (ValueError, KeyError, TypeError) as e:
        raise ToolError(f"{path}: not an NDAS rig JSON with rig.sensors ({type(e).__name__})") from e
    if not isinstance(sensors, list):
        raise ToolError(f"{path}: rig.sensors is not a list")
    cams, err = [], []
    for s in sensors:
        name = s.get("name", "") if isinstance(s, dict) else ""
        if not name.startswith("camera:"):
            continue
        cid = name.replace(":", "_")
        props = s.get("properties") or {}
        nominal = s.get("nominalSensor2Rig_FLU") or {}
        if props.get("Model") != "ftheta":
            err.append(f"{cid}: properties.Model must be ftheta (export-custom-rig-trajectory skips other models)")
        elif not (isinstance(nominal.get("roll-pitch-yaw"), list) and isinstance(nominal.get("t"), list)):
            err.append(f"{cid}: nominalSensor2Rig_FLU needs roll-pitch-yaw and t")
        elif not CAMERA_ID.fullmatch(cid):
            err.append(f"{cid}: camera names are camera:<a>:<b>… with letters, digits and '_'")
        else:
            cams.append(cid)
    if err:
        raise ToolError(f"{path}: " + "; ".join(err))
    if not cams:
        raise ToolError(f'{path}: no camera sensor ("camera:…") in rig.sensors')
    if len(set(cams)) != len(cams):
        raise ToolError(f"{path}: camera names repeat")
    return cams


def scene_files(usdz: str, out: str) -> list[str]:
    os.makedirs(out, exist_ok=True)
    got = []
    with zipfile.ZipFile(usdz) as z:
        names = set(z.namelist())
        for n in SCENE_FILES:
            if n in names:
                with z.open(n) as src, open(os.path.join(out, n), "wb") as dst:
                    shutil.copyfileobj(src, dst)
                got.append(n)
    if "rig_trajectories.json" not in got:
        raise ToolError(f"{usdz}: no rig_trajectories.json (not a NuRec scene)")
    return got


def _microseconds(v) -> list[int]:
    """The µs integers of the renderer's timestamps.json, in order. The shape differs between versions, so take only
    the values."""
    if isinstance(v, bool):
        return []
    if isinstance(v, int):
        return [v] if v > 10**9 else []
    if isinstance(v, list):
        return [x for i in v for x in _microseconds(i)]
    if isinstance(v, dict):
        return [x for i in v.values() for x in _microseconds(i)]
    return []


def fps_of(record) -> float:
    ts = sorted(set(_microseconds(record)))
    steps = [b - a for a, b in zip(ts, ts[1:]) if b > a]
    return round(1e6 / statistics.median(steps), 3) if steps else DEFAULT_FPS


def camera_dirs(render: str) -> dict[str, str]:
    """Camera ID -> the folder with its PNGs. NuRec 26.06 and later write color/<camera>/, earlier versions
    <camera>/ (both can end in @<sequence_id>). A folder that ends in -extra is skipped."""
    found: dict[str, str] = {}
    for root, dirs, files in os.walk(render):
        dirs[:] = sorted(d for d in dirs if not d.endswith("-extra"))
        m = CAMERA_DIR.fullmatch(os.path.basename(root))
        if m and any(f.endswith(".png") for f in files):
            name = m.group(1)
            if name in found:
                raise ToolError(f"camera {name} under both {found[name]} and {root}")
            found[name] = root
    return found


def collect(render: str, raw: str, ts_out: str) -> dict[str, int]:
    # The container makes render too, and os.walk follows a link at the top level.
    if os.path.islink(render):
        raise ToolError(f"{render}: a symbolic link in the render output, not copied")
    dirs = camera_dirs(render)
    if not dirs:
        raise ToolError(f"{render}: no rendered PNG frames under <camera>/ or color/<camera>/")
    out: dict[str, int] = {}
    record: dict[str, dict] = {}
    for cam, d in sorted(dirs.items()):
        frames = sorted(f for f in os.listdir(d) if f.endswith(".png"))
        # The container wrote it: a copy of a link would send the host file at its target to S3.
        links = [f for f in frames + ["timestamps.json"] if os.path.islink(os.path.join(d, f))]
        if links:
            raise ToolError(f"{d}: symbolic links in the render output, not copied: {links[:3]}")
        dst = os.path.join(raw, cam)
        os.makedirs(dst, exist_ok=True)
        for i, f in enumerate(frames):
            shutil.copyfile(os.path.join(d, f), os.path.join(dst, f"{i:06d}.png"))
        rendered = None
        if os.path.isfile(os.path.join(d, "timestamps.json")):
            with open(os.path.join(d, "timestamps.json"), encoding="utf-8") as f:
                rendered = json.load(f)
        record[cam] = {
            "frames": len(frames),
            "source_names": frames,
            "fps": fps_of(rendered),
            "renderer_timestamps": rendered,
        }
        out[cam] = len(frames)
    with open(ts_out, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1)
    return out


def main(argv: list[str]) -> int:
    try:
        if len(argv) == 3 and argv[1] == "rig":
            print("\n".join(rig_cameras(argv[2])))
            return 0
        if len(argv) == 4 and argv[1] == "scene":
            print(" ".join(scene_files(argv[2], argv[3])))
            return 0
        if len(argv) == 5 and argv[1] == "collect":
            print(json.dumps({"cameras": collect(argv[2], argv[3], argv[4])}))
            return 0
    except (ToolError, OSError, zipfile.BadZipFile) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
