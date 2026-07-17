#!/usr/bin/env python3
"""
infer_clip.py — Run CenterPoint inference on any NCore clip.

Takes a NCore V4 clip directory, runs fine-tuned CenterPoint on every LiDAR frame,
outputs predictions in JSON and/or KITTI format.

Usage:
    source ~/.benchmark_env
    python3 infer_clip.py /data/ncore-v4/pai_0f5ecc6b-... \
        --weights /data/weights/centerpoint_pai_finetuned_v3.pth \
        --output /data/predictions/clip_0f5ecc6b/

Output formats (--format):
    json   → one JSON file per frame: {boxes, scores, labels, class_names}
    kitti  → KITTI-style .txt (one line per object)
    both   → both formats

Prerequisites:
    - OpenPCDet installed at /data/openpcdet
    - nvidia-ncore installed
    - Fine-tuned weights available
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

# numpy compat
if not hasattr(np, "int"):
    np.int = int
if not hasattr(np, "float"):
    np.float = float

sys.path.insert(0, "/data/openpcdet")
sys.path.insert(0, str(Path(__file__).parent))
os.chdir("/data/openpcdet/tools")

import torch

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_CFG = "/data/configs/centerpoint_pai_finetune.yaml"
DEFAULT_WEIGHTS = "/data/weights/centerpoint_pai_finetuned_v3.pth"
SCORE_THRESH = 0.3

# NuScenes class index → human-readable name
NUSCENES_CLASSES = [
    "car", "truck", "construction_vehicle", "bus", "trailer",
    "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone",
]

# NuScenes index → benchmark taxonomy
NUSCENES_TO_BENCH = {
    0: "Vehicle", 1: "Vehicle", 2: "Vehicle", 3: "Vehicle", 4: "Vehicle",
    5: None, 6: "Cyclist", 7: "Cyclist", 8: "Pedestrian", 9: None,
}


def load_model(cfg_path: str, weights_path: str):
    """Load fine-tuned CenterPoint model."""
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import build_dataloader
    from pcdet.models import build_network
    from pcdet.utils import common_utils

    cfg_from_yaml_file(cfg_path, cfg)
    logger = common_utils.create_logger()

    dataset, _, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=1, dist=False, workers=4,
        logger=logger, training=False,
    )

    model = build_network(
        model_cfg=cfg.MODEL,
        num_class=len(cfg.CLASS_NAMES),
        dataset=dataset,
    )
    model.load_params_from_file(filename=weights_path, to_cpu=False, logger=log)
    model.cuda()
    model.eval()

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    log.info(f"Model loaded: {n_params:.1f}M params from {Path(weights_path).name}")
    return model, cfg, dataset


def infer_frame(model, dataset, points: np.ndarray):
    """Run inference on a single frame. points: [N, 5] (x,y,z,intensity,timestamp)."""
    from pcdet.datasets import DatasetTemplate
    from pcdet.models import load_data_to_gpu

    data_dict = dataset.prepare_data({"points": points, "frame_id": 0})
    data_dict = DatasetTemplate.collate_batch([data_dict])
    load_data_to_gpu(data_dict)

    with torch.no_grad():
        t0 = time.time()
        pred_dicts, _ = model(data_dict)
        torch.cuda.synchronize()
        latency_ms = (time.time() - t0) * 1000

    pred = pred_dicts[0]
    return {
        "boxes": pred["pred_boxes"].cpu().numpy(),       # [M, 7]
        "scores": pred["pred_scores"].cpu().numpy(),     # [M]
        "labels": pred["pred_labels"].cpu().numpy() - 1, # 0-indexed
        "latency_ms": latency_ms,
    }


def save_json(pred: dict, out_path: Path, score_thresh: float):
    """Save predictions as JSON."""
    mask = pred["scores"] >= score_thresh
    boxes = pred["boxes"][mask]
    scores = pred["scores"][mask]
    labels = pred["labels"][mask]

    objects = []
    for i in range(len(boxes)):
        cls_idx = int(labels[i])
        bench_cls = NUSCENES_TO_BENCH.get(cls_idx)
        if bench_cls is None:
            continue
        objects.append({
            "class": bench_cls,
            "class_nuscenes": NUSCENES_CLASSES[cls_idx],
            "score": round(float(scores[i]), 4),
            "box": {
                "x": round(float(boxes[i, 0]), 3),
                "y": round(float(boxes[i, 1]), 3),
                "z": round(float(boxes[i, 2]), 3),
                "dx": round(float(boxes[i, 3]), 3),
                "dy": round(float(boxes[i, 4]), 3),
                "dz": round(float(boxes[i, 5]), 3),
                "heading": round(float(boxes[i, 6]), 4),
            },
        })

    with open(out_path, "w") as f:
        json.dump({"n_objects": len(objects), "objects": objects}, f, indent=2)


def save_kitti(pred: dict, out_path: Path, score_thresh: float):
    """Save predictions in KITTI-style format (one line per object)."""
    mask = pred["scores"] >= score_thresh
    boxes = pred["boxes"][mask]
    scores = pred["scores"][mask]
    labels = pred["labels"][mask]

    lines = []
    for i in range(len(boxes)):
        cls_idx = int(labels[i])
        bench_cls = NUSCENES_TO_BENCH.get(cls_idx)
        if bench_cls is None:
            continue
        # KITTI format: class truncated occluded alpha bbox(4) dimensions(3) location(3) rotation_y score
        x, y, z, dx, dy, dz, heading = boxes[i, :7]
        line = (
            f"{bench_cls} 0.0 0 0.0 "
            f"0.0 0.0 0.0 0.0 "
            f"{dz:.2f} {dy:.2f} {dx:.2f} "
            f"{x:.2f} {y:.2f} {z:.2f} "
            f"{heading:.4f} {scores[i]:.4f}"
        )
        lines.append(line)

    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n" if lines else "")


def main():
    parser = argparse.ArgumentParser(description="Run CenterPoint on NCore clip")
    parser.add_argument("clip_dir", type=str, help="Path to NCore V4 clip directory")
    parser.add_argument("--weights", type=str, default=DEFAULT_WEIGHTS, help="Model weights")
    parser.add_argument("--config", type=str, default=DEFAULT_CFG, help="Model config")
    parser.add_argument("--output", type=str, default=None, help="Output directory (default: <clip_dir>/predictions/)")
    parser.add_argument("--format", type=str, default="json", choices=["json", "kitti", "both"])
    parser.add_argument("--score-thresh", type=float, default=SCORE_THRESH)
    parser.add_argument("--max-frames", type=int, default=None, help="Limit number of frames")
    args = parser.parse_args()

    clip_dir = Path(args.clip_dir)
    if not clip_dir.exists():
        log.error(f"Clip directory not found: {clip_dir}")
        sys.exit(1)

    out_dir = Path(args.output) if args.output else clip_dir / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    model, cfg, dataset = load_model(args.config, args.weights)

    # Load NCore clip
    from ncore_to_openpcdet import NCoreLiDARConverter

    json_path = list(clip_dir.glob("*.json"))[0]
    lidar_conv = NCoreLiDARConverter(json_path)
    sensor_id = "lidar_top_360fov"
    n_frames = lidar_conv.frames_count(sensor_id)
    if args.max_frames:
        n_frames = min(n_frames, args.max_frames)

    clip_id = clip_dir.name.split("_")[1][:8]
    log.info(f"Clip: {clip_id} | {n_frames} frames | output: {out_dir}")

    latencies = []
    total_objects = 0

    for frame_idx, points, ts_start, ts_end in lidar_conv.iter_frames(sensor_id):
        if frame_idx >= n_frames:
            break

        # Add timestamp column (zeros for single-frame)
        timestamps = np.zeros((points.shape[0], 1), dtype=np.float32)
        points_5 = np.hstack([points, timestamps]).astype(np.float32)

        # Inference
        pred = infer_frame(model, dataset, points_5)
        latencies.append(pred["latency_ms"])

        n_obj = (pred["scores"] >= args.score_thresh).sum()
        total_objects += n_obj

        # Save
        frame_tag = f"{clip_id}_{frame_idx:06d}"
        if args.format in ("json", "both"):
            save_json(pred, out_dir / f"{frame_tag}.json", args.score_thresh)
        if args.format in ("kitti", "both"):
            save_kitti(pred, out_dir / f"{frame_tag}.txt", args.score_thresh)

        if frame_idx % 50 == 0:
            log.info(f"  Frame {frame_idx}/{n_frames}: {n_obj} objects, {pred['latency_ms']:.1f}ms")

    # Summary
    lats = np.array(latencies)
    summary = {
        "clip_id": clip_dir.name,
        "n_frames": len(latencies),
        "total_objects": int(total_objects),
        "avg_objects_per_frame": round(total_objects / max(len(latencies), 1), 1),
        "score_threshold": args.score_thresh,
        "latency_ms": {
            "mean": round(float(lats.mean()), 1),
            "median": round(float(np.median(lats)), 1),
            "p95": round(float(np.percentile(lats, 95)), 1),
        },
        "model": Path(args.weights).name,
    }

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    log.info(f"\nDone: {len(latencies)} frames, {total_objects} objects, "
             f"mean {lats.mean():.1f}ms/frame")
    log.info(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
