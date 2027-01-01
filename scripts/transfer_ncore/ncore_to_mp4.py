#!/usr/bin/env python3
"""ncore_to_mp4.py: an NCore clip (*.zarr.itar) -> the input videos of Cosmos (Transfer 2.5) (720p H.264 MP4).

How it works:
  - The input is a local directory only (run_transfer.sh gets it at the pinned HF revision or from NCORE_S3).
    It does not upload: only the runner's aws s3 sync writes to S3, so the only write target is
    runs/transfer/<id>/.
  - Frames are selected by time (ncore_plan.plan_timeline), so the video plays back at the real speed.
  - It writes several cameras on the same time sequence (multi-view). The time sequence goes to --timeline as
    JSON, and ncore_lidar_render.py draws the LiDAR control video for the same frames.
  - The ffmpeg encode: pipe input, scale + pad, libx264 crf 18.

  python ncore_to_mp4.py --ncore-dir DIR --cameras camera_front_wide_120fov[,...] --out-dir OUT \
      --fps 16 --seconds 10 [--start 0] [--min-frames N] [--width 1280 --height 720] --timeline OUT/timeline.json

Output: OUT/<camera>.mp4 (one per camera) and timeline.json (fps, times, the frame numbers per camera).
Needs: nvidia-ncore (run_transfer.sh installs the pinned version into a separate venv), numpy, ffmpeg.
Note: videos from PhysicalAI-AV are confidential under the terms of the gated dataset. They must not leave the
(private) artifacts bucket and the desktop.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ncore_plan  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("ncore_to_mp4")


def load_ncore_clip(clip_dir: Path):
    """An NCore (V4) loader that reads all *.zarr.itar files."""
    from ncore.impl.data.v4.compat import SequenceLoaderV4
    from ncore.impl.data.v4.components import SequenceComponentGroupsReader

    zarr_files = sorted(clip_dir.glob("*.zarr.itar"))
    if not zarr_files:
        raise FileNotFoundError(f"no .zarr.itar files in {clip_dir}")
    log.info("loading %d zarr archive(s) from %s", len(zarr_files), clip_dir)
    loader = SequenceLoaderV4(SequenceComponentGroupsReader(zarr_files))
    log.info("  cameras: %s", loader.camera_ids)
    log.info("  lidars:  %s", loader.lidar_ids)
    return loader


def camera_timestamps(loader, camera_id: str) -> list[int]:
    """The exposure end time of each frame of the camera (microseconds)."""
    from ncore.impl.data import types

    if camera_id not in loader.camera_ids:
        raise ValueError(f"camera {camera_id!r} not in the clip (have: {', '.join(loader.camera_ids)})")
    cam = loader.get_camera_sensor(camera_id)
    return [int(cam.get_frame_timestamp_us(i, types.FrameTimepoint.END)) for i in range(cam.frames_count)]


def ffmpeg_args(src_w: int, src_h: int, fps: float, width: int, height: int, out: Path) -> list[str]:
    """The arguments of ffmpeg: take RGB24 frames on stdin and encode H.264 (keep the aspect ratio and pad)."""
    return [
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{src_w}x{src_h}",
        "-r",
        f"{fps:g}",
        "-i",
        "-",
        "-vf",
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out),
    ]


def encode_frames(frames, fps: float, width: int, height: int, out: Path) -> None:
    """Encode frames (an iterable of (H, W, 3) uint8) to MP4. The size of the first frame sets the input size."""
    it = iter(frames)
    first = next(it)
    src_h, src_w = first.shape[:2]
    # a list of arguments (no shell); only numbers and paths that this script makes
    proc = subprocess.Popen(
        ["ffmpeg", *ffmpeg_args(src_w, src_h, fps, width, height, out)],  # nosec B603
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    n = 0
    try:
        for f in itertools.chain([first], it):  # never all frames in memory
            if f.shape[:2] != (src_h, src_w):
                raise ValueError(f"frame {n}: size {f.shape[:2]} differs from {(src_h, src_w)}")
            proc.stdin.write(f.tobytes())
            n += 1
        proc.stdin.close()
    except BrokenPipeError:
        pass  # ffmpeg stopped first (the exit code is checked below)
    proc.wait()
    err = proc.stderr.read().decode(errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {err[-2000:]}")
    log.info(
        "  %s: %d frames %dx%d -> %dx%d @ %g fps (%.1f MB)",
        out.name,
        n,
        src_w,
        src_h,
        width,
        height,
        fps,
        out.stat().st_size / 2**20,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ncore-dir", required=True, type=Path)
    ap.add_argument("--cameras", default=ncore_plan.DEFAULT_CAMERA, help="comma-separated NCore camera IDs")
    ap.add_argument("--ref-camera", default="", help="time origin (default: the first of --cameras)")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--timeline", required=True, type=Path)
    ap.add_argument("--fps", type=float, default=ncore_plan.SV_FPS)
    ap.add_argument("--start", type=float, default=0.0, help="seconds after the first reference frame")
    ap.add_argument("--seconds", type=float, default=ncore_plan.SV_SECONDS)
    ap.add_argument("--min-frames", type=int, default=1)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    a = ap.parse_args(argv)

    cams = [c for c in a.cameras.split(",") if c]
    bad = [c for c in cams if not ncore_plan.CAMERA_RE.match(c)]
    if not cams or bad:
        ap.error(f"invalid --cameras {a.cameras!r}")
    loader = load_ncore_clip(a.ncore_dir)
    plan = ncore_plan.plan_timeline(
        {c: camera_timestamps(loader, c) for c in cams},
        a.ref_camera or cams[0],
        a.fps,
        a.start,
        a.seconds,
        a.min_frames,
    )
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for c in cams:
        cam = loader.get_camera_sensor(c)
        idx = plan["cameras"][c]
        log.info("camera %s: %d frame(s), source frames %d..%d of %d", c, len(idx), idx[0], idx[-1], cam.frames_count)
        encode_frames((cam.get_frame_image_array(i) for i in idx), a.fps, a.width, a.height, a.out_dir / f"{c}.mp4")
    plan.update(width=a.width, height=a.height, ref_camera=a.ref_camera or cams[0])
    a.timeline.write_text(json.dumps(plan, indent=1))
    print(f"frames={len(plan['times_us'])} fps={a.fps:g} seconds={len(plan['times_us']) / a.fps:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
