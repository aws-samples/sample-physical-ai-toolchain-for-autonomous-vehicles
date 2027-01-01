#!/usr/bin/env python3
"""render_overlays.py: frames.json (from extract_frames.py) -> one video per camera with the 2D boxes drawn, and one
of the lidar from above with the same boxes (launch annotation).

It draws the 2D boxes on each frame (overlay.draw_boxes) and makes an H.264 mp4 with ffmpeg (10 fps = the lidar
period, yuv420p, crf 23). A frame without an image becomes a black image. With the frames' point clouds, bev.mp4 shows
each frame's points from above with the footprints of the same boxes in the same colours (overlay.bev_image; crf
BEV_CRF): the same frames and rate as the camera videos, so frame N of each video is frames[N] of frames.json and of
overlays.json. One runner (scripts/run_annotation.sh) reads the clip once and draws the cameras in turn.

  python render_overlays.py --frames <dir>/frames.json --out <dir> [--sources autolabel,ground_truth] [--fps 10]
Output: <camera>.mp4, bev.mp4 (with point clouds), overlays.json (the 2D boxes per camera and frame) and render.json
(the summary; bev: its video, frames, fps and the cameras whose videos it matches, or null without point clouds or
when it fails: warnings bev:<error>).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import overlay  # noqa: E402

log = logging.getLogger("annotation")
CAMERA_CRF = 23
BEV_CRF = 30  # a dense lidar's rings from above cost many bits: at 30 they still read, at about half the size of 23


def boxes_for(cam_rec: dict, sources: set) -> list:
    return [b for b in cam_rec.get("boxes") or [] if b.get("source") in sources]


def encode(ffmpeg: str, pattern: Path, fps: int, out: Path, crf: int, what: str) -> None:
    """The numbered images of pattern -> an H.264 yuv420p mp4 at fps, its index first."""
    # ffmpeg: the path that main checked (the runner's static FFmpeg of the pinned wheel, or apt's), not a name
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-i",
        str(pattern),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-preset",
        "fast",
        # yuv420p fails on an odd width or height: crop to even
        "-vf",
        "crop=trunc(iw/2)*2:trunc(ih/2)*2",
        # the index (moov) first, so that a browser plays the file while it loads
        "-movflags",
        "+faststart",
        str(out),
    ]
    # nosemgrep: dangerous-subprocess-use-audit - the FFmpeg path that main checked, an argument list (no shell)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {what}: {r.stderr[-500:]}")


def render_camera(frames_dir: Path, doc: dict, cam: str, sources: set, out: Path, fps: int, ffmpeg: str) -> dict:
    from PIL import Image

    res = tuple(doc["cameras"][cam]["resolution"])
    n_boxes = 0
    with tempfile.TemporaryDirectory(prefix=f"render-{cam}-") as tmp:
        for n, f in enumerate(doc["frames"]):
            rec = f["cameras"].get(cam)
            dst = Path(tmp) / f"{n:06d}.jpg"
            if not rec or not (frames_dir / rec["image"]).exists():
                Image.new("RGB", res, (0, 0, 0)).save(dst, quality=90)  # a missing frame
                continue
            img = Image.open(frames_dir / rec["image"]).convert("RGB")
            dets = boxes_for(rec, sources)
            n_boxes += len(dets)
            overlay.draw_boxes(img, dets).save(dst, quality=90)
        encode(ffmpeg, Path(tmp) / "%06d.jpg", fps, out, CAMERA_CRF, cam)
    return {
        "camera": cam,
        "video": out.name,
        "frames": len(doc["frames"]),
        "boxes": n_boxes,
        "bytes": out.stat().st_size,
    }


def render_bev(frames_dir: Path, doc: dict, sources: set, out: Path, fps: int, ffmpeg: str) -> dict | None:
    """bev.mp4: each frame's point cloud from above with its 3D boxes of the sources (overlay.bev_image), one image
    for each frame of frames.json, as the camera videos; a frame without a point cloud shows its boxes only. The
    colours of the heights start at the ground of the first point cloud. None when frames.json has no point cloud."""
    import numpy as np

    if not any(f.get("lidar") for f in doc["frames"]):
        return None
    ground, n_boxes, empty, t0 = None, 0, 0, doc["frames"][0]["timestamp_us"]
    with tempfile.TemporaryDirectory(prefix="render-bev-") as tmp:
        for n, f in enumerate(doc["frames"]):
            pts = overlay.read_pcd(frames_dir / f["lidar"])[:, :3] if f.get("lidar") else np.zeros((0, 3))
            if ground is None and len(pts):
                ground = float(np.percentile(pts[:, 2], 2))
            empty += not len(pts)
            boxes = [b for s in sorted(sources) for b in f["boxes"].get(s) or []]
            n_boxes += len(boxes)
            t_s = (f["timestamp_us"] - t0) / 1e6
            overlay.bev_image(pts, boxes, 0.0 if ground is None else ground, t_s).save(Path(tmp) / f"{n:06d}.png")
        encode(ffmpeg, Path(tmp) / "%06d.png", fps, out, BEV_CRF, "bev")
    return {
        "video": out.name,
        "frames": len(doc["frames"]),
        "fps": fps,
        # the camera videos (<camera>.mp4) whose frame N is the same moment as its frame N
        "cameras": list(doc["cameras"]),
        "lidar_id": doc.get("lidar_id"),
        "reference_frame_id": doc.get("reference_frame_id"),
        "range_m": overlay.BEV_RANGE_M,
        "boxes": n_boxes,
        "frames_without_points": empty,
        "bytes": out.stat().st_size,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=Path, required=True, help="frames.json written by extract_frames.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--sources",
        default=f"{overlay.AUTOLABEL},{overlay.GROUND_TRUTH}",
        help=f"comma list of {', '.join(overlay.SOURCES)}",
    )
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sources = {s for s in a.sources.split(",") if s}
    if not sources or not sources <= set(overlay.SOURCES) or not 1 <= a.fps <= 60:
        ap.error(f"--sources must be a subset of {overlay.SOURCES}; --fps in [1, 60]")
    # The program of the videos: an executable file at an absolute path (run_annotation.sh passes one)
    ffmpeg = shutil.which(a.ffmpeg)
    if not ffmpeg or not os.path.isabs(ffmpeg):
        ap.error(f"--ffmpeg {a.ffmpeg!r}: not an executable file")
    doc = json.loads(a.frames.read_text())
    if doc.get("schema") != overlay.FRAMES_SCHEMA:
        raise SystemExit(f"{a.frames}: not an annotation frames file")
    if not doc["cameras"]:
        raise SystemExit("no cameras in frames.json")
    a.out.mkdir(parents=True, exist_ok=True)
    videos = []
    for cam in doc["cameras"]:
        log.info("render %s (%d frames)", cam, len(doc["frames"]))
        videos.append(render_camera(a.frames.parent, doc, cam, sources, a.out / f"{cam}.mp4", a.fps, ffmpeg))
    log.info("render the lidar from above (%d frames)", len(doc["frames"]))
    warnings = []
    try:
        bev = render_bev(a.frames.parent, doc, sources, a.out / "bev.mp4", a.fps, ffmpeg)
    except Exception as e:  # the camera videos stay: the view from above only adds to them
        log.warning("no bev.mp4: %s: %s", type(e).__name__, e)
        (a.out / "bev.mp4").unlink(missing_ok=True)
        bev, warnings = None, [f"bev:{type(e).__name__}"]
    # the 2D boxes, one entry per frame and camera
    (a.out / "overlays.json").write_text(
        json.dumps(
            {
                "sequence_id": doc.get("sequence_id"),
                "reference_frame_id": doc.get("reference_frame_id"),
                "sources": sorted(sources),
                "fps": a.fps,
                "frames": [
                    {
                        "timestamp_us": f["timestamp_us"],
                        "frame_index": f.get("frame_index"),
                        "boxes_3d": {s: f["boxes"].get(s, []) for s in sorted(sources)},
                        "boxes_2d": {c: boxes_for(r, sources) for c, r in f["cameras"].items()},
                    }
                    for f in doc["frames"]
                ],
            }
        )
    )
    summary = {
        "sequence_id": doc.get("sequence_id"),
        "sources": sorted(sources),
        "fps": a.fps,
        "frames": len(doc["frames"]),
        "videos": videos,
        "bev": bev,
        "warnings": warnings,
    }
    (a.out / "render.json").write_text(json.dumps(summary, indent=1))
    log.info("done: %s", json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
