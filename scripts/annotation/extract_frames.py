#!/usr/bin/env python3
"""extract_frames.py — a launch autolabel run + an NCore clip -> per-frame point clouds, camera images, 2D boxes.

  python extract_frames.py --run-dir <copy of runs/autolabel/<id>> --meta <clip>/pai_<clip>.json --out <dir>
      [--cameras all|default|cam1,cam2] [--frame-step N] [--max-frames N] [--min-score S]
      [--no-lidar] [--no-ground-truth]

Without --run-dir, it reads only the clip: no auto-label boxes, and ground truth boxes if the clip has them.
Outputs (--out):
  frames.json            {"schema": "physical-ai/annotation-frames/v1", "sequence_id", "reference_frame_id",
                          "cameras": {<id>: {"resolution": [w, h]}}, "frames": [{"timestamp_us", "frame_index",
                          "lidar": "lidar/<n>.pcd", "boxes": {"autolabel": [...], "autolabel_raw": [...],
                          "ground_truth": [...]}, "cameras": {<id>: {"image": "<id>/<n>.jpg", "timestamp_us",
                          "boxes": [{"source", "label", "track_id", "score", "bbox": [x1, y1, x2, y2]}]}}}]}
  lidar/<n>.pcd          point cloud in reference_frame_id coordinates (binary PCD)
  <camera>/<n>.<ext>     the camera frame nearest to the lidar frame (as encoded, not decoded)
Readers: scripts/annotation/render_overlays.py (the launch annotation videos) and scripts/desktop/lib/fo_dataset.py
(FiftyOne).
2D boxes use the rules of overlay.bbox_from_projection: the bounding rectangle of the 8 projected corners, at least 4
visible corners, at least 5 px.
⚠️ Outputs made from PhysicalAI-AV clips fall under the NVIDIA AV Dataset License. Keep them in the private bucket and on the
desktop.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import overlay  # noqa: E402

log = logging.getLogger("annotation")
GT_TOLERANCE_US = 50_000  # tolerance to assign a ground truth observation to a lidar frame (10 Hz)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--run-dir", type=Path, help="local copy of runs/autolabel/<run-id>/ (cuboids.json, detections.jsonl)"
    )
    ap.add_argument("--meta", type=Path, required=True, help="NCore (V4) sequence meta JSON (pai_<clip>.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cameras", default="all")
    ap.add_argument("--lidar-id", default="lidar_top_360fov")
    ap.add_argument("--frame-step", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--no-lidar", action="store_true", help="skip the point clouds (render only needs the cameras)")
    ap.add_argument("--no-ground-truth", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.frame_step < 1 or (a.max_frames is not None and a.max_frames < 1) or not 0.0 <= a.min_score <= 1.0:
        ap.error("--frame-step / --max-frames must be >= 1, --min-score in [0, 1]")

    import ncore_frames

    clip = ncore_frames.Clip(a.meta, a.lidar_id)
    frames = []
    if a.run_dir:
        frames = overlay.frames_from_run(
            overlay.read_cuboids(a.run_dir / "cuboids.json"),
            overlay.read_detections(a.run_dir / "detections.jsonl"),
            min_score=a.min_score,
        )
        if not frames:
            raise SystemExit(f"{a.run_dir}: no cuboids.json / detections.jsonl frames")
    elif clip.lidar_id is not None:
        # Clip only: use the lidar frames (the only boxes are the ground truth)
        frames = [
            {
                "timestamp_us": int(t),
                "frame_index": i,
                "reference_frame_id": "rig",
                overlay.AUTOLABEL: [],
                overlay.AUTOLABEL_RAW: [],
            }
            for i, t in enumerate(clip.lidar_end_ts)
        ]
    else:
        raise SystemExit(f"{a.meta}: no lidar and no --run-dir: nothing to align the cameras to")
    frames = overlay.select_frames(frames, a.frame_step, a.max_frames)
    ref = next((f["reference_frame_id"] for f in frames if f.get("reference_frame_id")), "rig")

    avail = clip.available_cameras()
    if a.cameras == "all":
        want = avail
    elif a.cameras == "default":
        want = overlay.default_cameras(avail)
        log.info("cameras: %s (the default of this clip; available: %s)", want, avail)
    else:
        want = [c for c in a.cameras.split(",") if c]
    missing = [c for c in want if c not in avail]
    if missing:
        log.warning("cameras not in the downloaded clip (skipped): %s (available: %s)", missing, avail)
    cams = [c for c in want if c in avail]
    if not cams and a.no_lidar:
        raise SystemExit(f"no usable camera (asked {a.cameras}, available {avail})")

    gt_by_ts = {}
    if not a.no_ground_truth:
        gt = clip.ground_truth()
        if gt:
            gt_dicts = [{"timestamp_us": int(o.timestamp_us), "_obj": o} for o in gt]
            m = overlay.match_observations(gt_dicts, [f["timestamp_us"] for f in frames], GT_TOLERANCE_US)
            gt_by_ts = {t: [d["_obj"] for d in v] for t, v in m.items()}
            log.info("ground truth: %d observations", len(gt))

    a.out.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema": overlay.FRAMES_SCHEMA,
        "sequence_id": clip.sequence_id,
        "reference_frame_id": ref,
        "lidar_id": clip.lidar_id,
        "cameras": {c: {"resolution": clip.camera(c).resolution} for c in cams},
        "frames": [],
    }
    n_2d = 0
    for n, f in enumerate(frames):
        ts = int(f["timestamp_us"])
        boxes = {
            overlay.AUTOLABEL: f[overlay.AUTOLABEL],
            overlay.AUTOLABEL_RAW: f[overlay.AUTOLABEL_RAW],
            overlay.GROUND_TRUTH: clip.ground_truth_in(gt_by_ts.get(ts, []), ref, ts),
        }
        rec = {"timestamp_us": ts, "frame_index": f.get("frame_index"), "lidar": None, "boxes": boxes, "cameras": {}}
        if not a.no_lidar:
            pts = clip.lidar_points(ts, ref)
            if pts is not None:
                rel = f"lidar/{n:06d}.pcd"
                overlay.write_pcd(a.out / rel, pts)
                rec["lidar"] = rel
        for c in cams:
            cam = clip.camera(c)
            j = cam.nearest_frame(ts)
            t_cam = int(cam.timestamps[j])
            T = clip.ref_to_camera(ref, c, ts, t_cam)
            data, fmt = cam.encoded_image(j)
            ext = {"jpeg": "jpg", "jpg": "jpg", "png": "png"}.get(fmt, fmt or "img")
            rel = f"{c}/{n:06d}.{ext}"
            (a.out / c).mkdir(parents=True, exist_ok=True)
            (a.out / rel).write_bytes(data)
            b2d = []
            if T is not None:
                for src in overlay.SOURCES:
                    b2d += overlay.project_boxes(boxes[src], T, cam.project, cam.resolution)
            n_2d += len(b2d)
            rec["cameras"][c] = {"image": rel, "timestamp_us": t_cam, "frame": j, "boxes": b2d}
        doc["frames"].append(rec)
        if n % 25 == 0:
            log.info("frame %d/%d ts=%d", n + 1, len(frames), ts)
    (a.out / "frames.json").write_text(json.dumps(doc))
    log.info("done: %d frames, %d cameras, %d projected boxes -> %s", len(frames), len(cams), n_2d, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
