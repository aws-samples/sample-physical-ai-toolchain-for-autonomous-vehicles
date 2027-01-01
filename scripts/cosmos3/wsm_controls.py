#!/usr/bin/env python3
"""wsm_controls.py: helpers of the WSM renderer (Ray listener check, control video names and shapes, LiDAR control).

It also writes summary.json, and uses the standard library only. See docs/design/cosmos3.md D6. The render step of
run_cosmos3.sh MODE=wsm calls it:

  wsm_controls.py listeners --save FILE         Writes the current TCP listeners (ss -Htln) to FILE (the baseline
                                                before Ray starts)
  wsm_controls.py listeners --baseline FILE     Prints each listener that is not in the baseline and not on loopback,
                                                and exits 3 if there is one (1 if ss fails; both stop the render)
  wsm_controls.py collect --render DIR --cameras cam,… --out OUT
      Checks the mp4 of each camera in DIR (the one file whose path holds the camera name) with ffprobe (1280 x 720,
      30 fps, 297 frames), and puts it at OUT/<camera>.mp4. Exit code 1 if a file is missing, if there are two or
      more, or if the shape is wrong
  wsm_controls.py lidar --render DIR --out OUT  Copies the one *.safetensors in DIR (with a readable header) to
                                                OUT/lidar_control.safetensors
  wsm_controls.py summary --scene SCENE --validation validation.json --controls CONTROLS --out summary.json

The renderer's output names and locations come from the pinned commit (the "Upstream interface" table of the design):
cosmos-auto-wm writes <output_root>/world_scenario/ftheta_<camera>/<clip_id>_0.mp4, and
cosmos-auto-lidar-rangemap --export-control writes <output_root>/controls/<clip_id>/lidar_control.safetensors. Check 8
of the design's "Checks after deployment" confirms them on a real run.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

WIDTH, HEIGHT, FPS = 1280, 720, 30
FRAMES = 297  # as wsm_scene.py WSM_FRAMES
LIDAR_NAME = "lidar_control.safetensors"
MAX_HEADER = 100 << 20  # the header cap of the safetensors format
LISTENER_STOP = 3


# --- Listeners (Ray on 127.0.0.1 only; design D6) ------------------------------------------------------------
def listeners(ss_out: str) -> set[str]:
    """The output of ss -Htln (State Recv-Q Send-Q Local Peer …) -> {"<address>:<port>"}."""
    return {f[3] for f in (line.split() for line in ss_out.splitlines()) if len(f) >= 4}


def _loopback(local: str) -> bool:
    host = local.rsplit(":", 1)[0].strip("[]").split("%", 1)[0]
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:  # * or empty = every address
        return False
    return (ip.ipv4_mapped or ip).is_loopback if ip.version == 6 else ip.is_loopback


def exposed(before: set[str], now: set[str]) -> list[str]:
    """The listeners that opened after the baseline and are not on loopback."""
    return sorted(x for x in now - before if not _loopback(x))


def cmd_listeners(a) -> int:
    try:
        now = listeners(subprocess.run(["ss", "-Htln"], check=True, capture_output=True, text=True, timeout=30).stdout)
    except (OSError, subprocess.SubprocessError) as e:
        print(f"ERROR: ss -Htln: {e}", file=sys.stderr)
        return 1
    if a.save:
        a.save.write_text("".join(f"{x}\n" for x in sorted(now)))
        return 0
    bad = exposed(set(a.baseline.read_text().splitlines()), now)
    for x in bad:
        print(f"listener beyond loopback: {x}")
    return LISTENER_STOP if bad else 0


# --- Control videos ---------------------------------------------------------------------------------------------
def probe(path: Path) -> dict:
    """ffprobe -> {"width", "height", "fps", "frames"} (frames is the counted value)."""
    r = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_read_frames",
            "-of",
            "json",
            # Files and the MP4 demuxer only: the offline runtime wrote the video
            "-protocol_whitelist",
            "file",
            "-f",
            "mov,mp4,m4a,3gp,3g2,mj2",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=600,
    )
    s = (json.loads(r.stdout).get("streams") or [{}])[0]
    num, _, den = str(s.get("r_frame_rate", "0/1")).partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    return {
        "width": int(s.get("width", 0)),
        "height": int(s.get("height", 0)),
        "fps": round(fps, 3),
        "frames": int(s.get("nb_read_frames", 0) or 0),
    }


def shape_errors(shape: dict) -> list[str]:
    want = {"width": WIDTH, "height": HEIGHT, "fps": FPS, "frames": FRAMES}
    return [f"{k} {shape.get(k)} (expected {v})" for k, v in want.items() if shape.get(k) != v]


def find_one(root: Path, pattern: str, key: str = "") -> Path:
    hits = sorted(p for p in root.rglob(pattern) if p.is_file() and key in p.relative_to(root).as_posix())
    if len(hits) != 1:
        raise ValueError(
            f"{len(hits)} {pattern} file(s) for '{key or pattern}' under {root} (expected one): "
            f"{[p.relative_to(root).as_posix() for p in hits][:5]}"
        )
    return hits[0]


def cmd_collect(a) -> int:
    a.out.mkdir(parents=True, exist_ok=True)
    errors = []
    for cam in [c for c in a.cameras.split(",") if c]:
        try:
            src = find_one(a.render, "*.mp4", cam)
            bad = shape_errors(probe(src))
            if bad:
                raise ValueError(f"{src.name}: " + ", ".join(bad))
            shutil.copyfile(src, a.out / f"{cam}.mp4")
        except (ValueError, subprocess.SubprocessError, OSError) as e:
            errors.append(f"{cam}: {e}")
    for e in errors:
        print(f"ERROR: {e}", file=sys.stderr)
    return 1 if errors else 0


# --- LiDAR control ----------------------------------------------------------------------------------------------
def safetensors_header(path: Path) -> dict:
    """The start of a safetensors file (8-byte length + JSON). Raises ValueError if it does not match the format."""
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise ValueError(f"{path.name}: shorter than a safetensors header")
        (n,) = struct.unpack("<Q", head)
        if not 2 <= n <= MAX_HEADER:
            raise ValueError(f"{path.name}: header length {n}")
        doc = json.loads(f.read(n))
    tensors = {k: v for k, v in doc.items() if k != "__metadata__"} if isinstance(doc, dict) else {}
    if not tensors or not all(
        isinstance(v, dict) and {"dtype", "shape", "data_offsets"} <= v.keys() for v in tensors.values()
    ):
        raise ValueError(f"{path.name}: no tensors in the header")
    return {k: {"dtype": v["dtype"], "shape": v["shape"]} for k, v in sorted(tensors.items())}


def cmd_lidar(a) -> int:
    try:
        src = find_one(a.render, "*.safetensors")
        safetensors_header(src)
    except (ValueError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    a.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, a.out / LIDAR_NAME)
    return 0


# --- summary.json ------------------------------------------------------------------------------------------------
def cmd_summary(a) -> int:
    scene = json.loads((a.scene / "scene.json").read_text())
    validation = json.loads(a.validation.read_text())
    controls = {}
    for d in sorted(p for p in a.controls.iterdir() if p.is_dir() and p.name.startswith("wsm")):
        controls[d.name] = {p.stem: probe(p) for p in sorted(d.glob("*.mp4"))}
    lidar = a.controls / "lidar" / LIDAR_NAME
    if lidar.is_file():
        controls["lidar"] = {LIDAR_NAME: safetensors_header(lidar)}
    cams = sorted(scene["cameras"])
    ok = (
        bool(validation.get("ok"))
        and "lidar" in controls
        and all(
            set(v) == set(cams) and not any(shape_errors(s) for s in v.values())
            for k, v in controls.items()
            if k.startswith("wsm")
        )
        and "wsm4" in controls
    )
    out = {
        "mode": "wsm",
        "ok": ok,
        "clip": scene["clip"],
        "start_s": scene["start_s"],
        "frames": scene["frames"],
        "fps": scene["fps"],
        "cameras": cams,
        "classes": scene["classes"],
        "objects": len(scene["objects"]),
        "validation": {k: validation.get(k) for k in ("ok", "problems")},
        "controls": controls,
    }
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({"ok": ok, "controls": {k: len(v) for k, v in controls.items()}}))
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("listeners")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--save", type=Path)
    g.add_argument("--baseline", type=Path)
    p = sp.add_parser("collect")
    p.add_argument("--render", required=True, type=Path)
    p.add_argument("--cameras", required=True)
    p.add_argument("--out", required=True, type=Path)
    p = sp.add_parser("lidar")
    p.add_argument("--render", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p = sp.add_parser("summary")
    p.add_argument("--scene", required=True, type=Path)
    p.add_argument("--validation", required=True, type=Path)
    p.add_argument("--controls", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    return {"listeners": cmd_listeners, "collect": cmd_collect, "lidar": cmd_lidar, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
