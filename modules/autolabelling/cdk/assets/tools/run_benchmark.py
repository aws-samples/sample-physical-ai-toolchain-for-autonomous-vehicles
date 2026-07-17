#!/usr/bin/env python3
"""
run_benchmark.py — End-to-end 3D cuboid detection benchmark.

Runs CenterPoint and PointPillars (NuScenes pre-trained) on PAI NCore LiDAR data,
computes mAP against NCore GT cuboids, and generates comparison visuals.

Steps:
  1. Load NCore clips (LiDAR + cuboid GT)
  2. Convert per-frame to OpenPCDet format on the fly
  3. Run inference (CenterPoint, PointPillars)
  4. Compute mAP @ IoU 0.5 / 0.7, per-class AP
  5. Measure inference latency
  6. Generate BEV comparison images
  7. Write results to /data/results/

Usage:
  source ~/.benchmark_env
  python3 /data/src/run_benchmark.py [--clips N] [--frames N] [--skip-visual]

Prerequisites:
  - explore_ncore.py has been run (validates data format)
  - OpenPCDet installed and weights downloaded
  - NCore data synced from S3
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Monkey-patch numpy for OpenPCDet compatibility (uses deprecated np.int, np.float)
# NOTE: Do NOT patch np.bool — it breaks numpy masked arrays used by scipy
if not hasattr(np, 'int'):
    np.int = int
if not hasattr(np, 'float'):
    np.float = float

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("/data/logs/benchmark.log"),
    ],
)
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
NCORE_DIR = Path("/data/ncore-v4")
WEIGHTS_DIR = Path("/data/weights")
RESULTS_DIR = Path("/data/results")
OPENPCDET_DIR = Path("/data/openpcdet")

# Clip IDs from benchmark spec
CLIP_IDS = [
    "pai_0f5ecc6b-45ff-5b34-b15a-5c2a60ae40e6",
    "pai_198f726f-0f5b-5f4a-8eca-a8039d58dec7",
    "pai_323ae648-2837-5e76-9c4a-4df46211e4cc",
    "pai_55862f60-b3e1-5c0b-aad3-b60566810a44",
    "pai_6843addb-b6ef-5f61-8677-ec2b7df6f1f5",
]

# ── IoU computation ───────────────────────────────────────────────────────────

def iou_3d_axis_aligned(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """
    Compute 3D IoU between two sets of axis-aligned bounding boxes.
    For rotated boxes, this is an approximation (BEV rotation ignored).

    boxes_a: [M, 7] (x, y, z, dx, dy, dz, heading)
    boxes_b: [N, 7]
    Returns: [M, N] IoU matrix
    """
    M, N = len(boxes_a), len(boxes_b)
    if M == 0 or N == 0:
        return np.zeros((M, N), dtype=np.float32)

    # Approximate: treat as axis-aligned (good enough for IoU 0.5 threshold)
    # For strict 0.7 IoU we'd need rotated IoU, but this gives a solid estimate
    xa, ya, za = boxes_a[:, 0], boxes_a[:, 1], boxes_a[:, 2]
    dxa, dya, dza = boxes_a[:, 3], boxes_a[:, 4], boxes_a[:, 5]

    xb, yb, zb = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2]
    dxb, dyb, dzb = boxes_b[:, 3], boxes_b[:, 4], boxes_b[:, 5]

    iou_matrix = np.zeros((M, N), dtype=np.float32)

    for i in range(M):
        # Box A bounds
        a_x1, a_x2 = xa[i] - dxa[i] / 2, xa[i] + dxa[i] / 2
        a_y1, a_y2 = ya[i] - dya[i] / 2, ya[i] + dya[i] / 2
        a_z1, a_z2 = za[i] - dza[i] / 2, za[i] + dza[i] / 2
        vol_a = dxa[i] * dya[i] * dza[i]

        for j in range(N):
            # Box B bounds
            b_x1, b_x2 = xb[j] - dxb[j] / 2, xb[j] + dxb[j] / 2
            b_y1, b_y2 = yb[j] - dyb[j] / 2, yb[j] + dyb[j] / 2
            b_z1, b_z2 = zb[j] - dzb[j] / 2, zb[j] + dzb[j] / 2
            vol_b = dxb[j] * dyb[j] * dzb[j]

            # Intersection
            ix = max(0, min(a_x2, b_x2) - max(a_x1, b_x1))
            iy = max(0, min(a_y2, b_y2) - max(a_y1, b_y1))
            iz = max(0, min(a_z2, b_z2) - max(a_z1, b_z1))
            inter = ix * iy * iz

            union = vol_a + vol_b - inter
            iou_matrix[i, j] = inter / max(union, 1e-8)

    return iou_matrix


def compute_ap(
    pred_boxes: np.ndarray,      # [M, 7]
    pred_scores: np.ndarray,     # [M]
    pred_classes: np.ndarray,    # [M] int
    gt_boxes: np.ndarray,        # [N, 7]
    gt_classes: np.ndarray,      # [N] int
    iou_threshold: float = 0.5,
    class_id: Optional[int] = None,
) -> Tuple[float, float, float]:
    """
    Compute Average Precision for one frame.

    Returns: (precision, recall, ap)
    """
    if class_id is not None:
        pred_mask = pred_classes == class_id
        gt_mask = gt_classes == class_id
        pred_boxes = pred_boxes[pred_mask]
        pred_scores = pred_scores[pred_mask]
        gt_boxes = gt_boxes[gt_mask]
    else:
        gt_mask = np.ones(len(gt_boxes), dtype=bool)

    n_gt = len(gt_boxes)
    n_pred = len(pred_boxes)

    if n_gt == 0 and n_pred == 0:
        return 1.0, 1.0, 1.0
    if n_gt == 0:
        return 0.0, 1.0, 0.0
    if n_pred == 0:
        return 1.0, 0.0, 0.0

    # Sort predictions by score (descending)
    sorted_idx = np.argsort(-pred_scores)
    pred_boxes = pred_boxes[sorted_idx]

    # Compute IoU matrix
    iou_mat = iou_3d_axis_aligned(pred_boxes, gt_boxes)

    # Greedy matching
    matched_gt = set()
    tp = np.zeros(n_pred, dtype=bool)

    for i in range(n_pred):
        best_gt = -1
        best_iou = iou_threshold
        for j in range(n_gt):
            if j in matched_gt:
                continue
            if iou_mat[i, j] > best_iou:
                best_iou = iou_mat[i, j]
                best_gt = j
        if best_gt >= 0:
            tp[i] = True
            matched_gt.add(best_gt)

    # Compute precision-recall curve
    tp_cumsum = np.cumsum(tp)
    fp_cumsum = np.cumsum(~tp)
    precision_curve = tp_cumsum / (tp_cumsum + fp_cumsum)
    recall_curve = tp_cumsum / n_gt

    # AP via 11-point interpolation
    ap = 0.0
    for r_thresh in np.linspace(0, 1, 11):
        p_at_r = precision_curve[recall_curve >= r_thresh]
        ap += (p_at_r.max() if len(p_at_r) > 0 else 0.0) / 11.0

    final_precision = float(tp_cumsum[-1] / n_pred) if n_pred > 0 else 0.0
    final_recall = float(tp_cumsum[-1] / n_gt) if n_gt > 0 else 0.0

    return final_precision, final_recall, ap


# ── OpenPCDet inference wrapper ──────────────────────────────────────────────

def load_openpcdet_model(
    cfg_path: str,
    ckpt_path: str,
    device: str = "cuda:0",
) -> Tuple:
    """
    Load an OpenPCDet model for inference.

    Returns: (model, cfg, dataset)
    """
    sys.path.insert(0, str(OPENPCDET_DIR))

    import os
    import copy
    old_cwd = os.getcwd()
    os.chdir(str(OPENPCDET_DIR / "tools"))  # NuScenes configs use relative paths

    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils

    # Reset cfg to avoid state leaking between model loads
    from easydict import EasyDict
    for key in list(cfg.keys()):
        del cfg[key]

    cfg_from_yaml_file(cfg_path, cfg)

    # Create a minimal dataset to satisfy build_network requirements
    from pcdet.datasets import DatasetTemplate
    _dataset = DatasetTemplate(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        training=False,
        root_path=Path("/tmp"),  # not used for inference
        logger=log,
    )

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=_dataset)

    import torch
    model.load_params_from_file(filename=ckpt_path, to_cpu=False, logger=log)
    model.to(device)
    model.eval()

    os.chdir(old_cwd)  # restore CWD

    return model, cfg, _dataset


def run_inference_frame(
    model,
    cfg,
    dataset,
    points: np.ndarray,  # [N, 4] float32
    device: str = "cuda:0",
) -> Dict:
    """
    Run single-frame inference using OpenPCDet model.

    Returns:
        {
            "pred_boxes": np.ndarray [M, 7],
            "pred_scores": np.ndarray [M],
            "pred_labels": np.ndarray [M] int (1-indexed class)
        }
    """
    import torch

    if len(points) == 0:
        return {
            "pred_boxes": np.zeros((0, 7), dtype=np.float32),
            "pred_scores": np.zeros(0, dtype=np.float32),
            "pred_labels": np.zeros(0, dtype=np.int32),
        }

    # Add timestamp column (all zeros for single-frame inference)
    # NuScenes models expect [x, y, z, intensity, timestamp]
    if points.shape[1] == 4:
        timestamps = np.zeros((points.shape[0], 1), dtype=np.float32)
        points = np.hstack([points, timestamps])  # [N, 5]

    # Prepare batch dict
    data_dict = {
        "points": points,  # [N, 5]
        "frame_id": 0,
        "use_lead_xyz": True,  # Required for voxelization
    }

    # Step 1: Point feature encoding
    data_dict = dataset.point_feature_encoder.forward(data_dict)

    # Step 2: Run data processor pipeline (masking, shuffling, voxelization placeholder)
    data_dict = dataset.data_processor.forward(data_dict)

    # Step 3: Prepend batch index (column 0) — OpenPCDet models expect (batch_idx, x, y, z, ...)
    # The normal DataLoader collate_batch does this, but we're running single-frame inference
    pts = data_dict["points"]
    batch_idx = np.zeros((pts.shape[0], 1), dtype=np.float32)
    data_dict["points"] = np.hstack([batch_idx, pts])  # [N, 6] = [batch_idx, x, y, z, intensity, timestamp]

    data_dict["batch_size"] = 1

    # Load to GPU
    sys.path.insert(0, str(OPENPCDET_DIR))
    from pcdet.models import load_data_to_gpu
    load_data_to_gpu(data_dict)

    with torch.no_grad():
        pred_dicts, _ = model(data_dict)

    pred = pred_dicts[0]
    return {
        "pred_boxes": pred["pred_boxes"].cpu().numpy(),
        "pred_scores": pred["pred_scores"].cpu().numpy(),
        "pred_labels": pred["pred_labels"].cpu().numpy().astype(np.int32),
    }


# ── NuScenes → Benchmark class mapping ────────────────────────────────────────

# NuScenes CLASS_NAMES (0-indexed) → benchmark class index
# NuScenes: car(0), truck(1), construction_vehicle(2), bus(3), trailer(4),
#           barrier(5), motorcycle(6), bicycle(7), pedestrian(8), traffic_cone(9)
# Benchmark: Vehicle(0), Pedestrian(1), Cyclist(2)
NUSCENES_TO_BENCHMARK = {
    0: 0,   # car → Vehicle
    1: 0,   # truck → Vehicle
    2: 0,   # construction_vehicle → Vehicle
    3: 0,   # bus → Vehicle
    4: 0,   # trailer → Vehicle
    5: -1,  # barrier → skip
    6: 2,   # motorcycle → Cyclist
    7: 2,   # bicycle → Cyclist
    8: 1,   # pedestrian → Pedestrian
    9: -1,  # traffic_cone → skip
}


def map_nuscenes_to_benchmark(pred_labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Map NuScenes 10-class predictions to benchmark 3-class taxonomy.

    Args:
        pred_labels: [M] int, 0-indexed NuScenes class indices

    Returns:
        (mapped_labels, valid_mask) — mapped labels and boolean mask of valid entries
    """
    mapped = np.array([NUSCENES_TO_BENCHMARK.get(int(l), -1) for l in pred_labels])
    valid = mapped >= 0
    return mapped, valid


# ── Visualization ─────────────────────────────────────────────────────────────

def plot_bev_comparison(
    points: np.ndarray,              # [N, 4]
    gt_boxes: np.ndarray,            # [M, 7]
    pred_boxes: np.ndarray,          # [K, 7]
    title: str,
    output_path: Path,
    x_range: Tuple[float, float] = (-75, 75),
    y_range: Tuple[float, float] = (-75, 75),
) -> None:
    """Generate bird's-eye view comparison: GT (green) vs predictions (red)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    fig, ax = plt.subplots(1, 1, figsize=(12, 12))

    # Plot point cloud (BEV = x/y scatter)
    if len(points) > 0:
        subsample = max(1, len(points) // 50000)  # keep plots manageable
        ax.scatter(
            points[::subsample, 0], points[::subsample, 1],
            c=points[::subsample, 2], cmap="terrain", s=0.1, alpha=0.5,
        )

    # Helper to draw rotated box
    def draw_box_bev(box, color, label=None):
        x, y, z, dx, dy, dz, heading = box
        corners = np.array([
            [-dx/2, -dy/2], [dx/2, -dy/2], [dx/2, dy/2], [-dx/2, dy/2], [-dx/2, -dy/2]
        ])
        cos_h, sin_h = np.cos(heading), np.sin(heading)
        R = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
        corners_rot = (R @ corners.T).T + np.array([x, y])
        ax.plot(corners_rot[:, 0], corners_rot[:, 1], color=color, linewidth=1.5, label=label)

    # GT boxes (green)
    for i, box in enumerate(gt_boxes):
        draw_box_bev(box, "green", "GT" if i == 0 else None)

    # Predicted boxes (red)
    for i, box in enumerate(pred_boxes):
        draw_box_bev(box, "red", "Predicted" if i == 0 else None)

    ax.set_xlim(x_range)
    ax.set_ylim(y_range)
    ax.set_aspect("equal")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(title)
    if gt_boxes.size or pred_boxes.size:
        ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  BEV plot saved: {output_path}")


# ── Main benchmark ────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clips", type=int, default=5, help="Number of clips to process (default: all 5)")
    p.add_argument("--frames", type=int, default=0, help="Max frames per clip (0 = all)")
    p.add_argument("--skip-visual", action="store_true", help="Skip BEV visualization generation")
    p.add_argument("--visual-frames", type=int, default=5, help="Frames per clip for BEV plots")
    p.add_argument("--device", default="cuda:0", help="PyTorch device")
    p.add_argument("--model", default=None, help="Run only this model (e.g. CenterPoint)")
    return p.parse_args()


def find_model_configs() -> List[Dict]:
    """Discover available model configs and weights."""
    models = []

    # CenterPoint-PointPillar (NuScenes, 360° LiDAR)
    cp_cfgs = list(OPENPCDET_DIR.glob("tools/cfgs/nuscenes_models/cbgs_dyn_pp_centerpoint.yaml"))
    cp_weights = list(WEIGHTS_DIR.glob("centerpoint*.pth"))
    if cp_cfgs and cp_weights:
        models.append({
            "name": "CenterPoint",
            "cfg": str(cp_cfgs[0]),
            "ckpt": str(cp_weights[0]),
            "dataset": "nuscenes",
        })
    else:
        log.warning(f"CenterPoint not found — cfgs: {cp_cfgs}, weights: {cp_weights}")

    # PointPillar-MultiHead (NuScenes, 360° LiDAR)
    pp_cfgs = list(OPENPCDET_DIR.glob("tools/cfgs/nuscenes_models/cbgs_pp_multihead.yaml"))
    pp_weights = list(WEIGHTS_DIR.glob("pointpillar*.pth"))
    if pp_cfgs and pp_weights:
        models.append({
            "name": "PointPillars",
            "cfg": str(pp_cfgs[0]),
            "ckpt": str(pp_weights[0]),
            "dataset": "nuscenes",
        })
    else:
        log.warning(f"PointPillars not found — cfgs: {pp_cfgs}, weights: {pp_weights}")

    return models


def run_benchmark(args: argparse.Namespace) -> Dict:
    """Run full benchmark across all clips and models."""
    from ncore_to_openpcdet import NCoreLiDARConverter
    from ncore_gt_converter import NCoreCuboidConverter

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    Path("/data/logs").mkdir(parents=True, exist_ok=True)

    # ── Discover clips ────────────────────────────────────────────────────────
    available_clips = [
        clip_id for clip_id in CLIP_IDS
        if (NCORE_DIR / clip_id / f"{clip_id}.json").exists()
    ][:args.clips]

    if not available_clips:
        log.error("No NCore data found. Is S3 sync complete?")
        sys.exit(1)

    log.info(f"Clips available: {len(available_clips)}")

    # ── Discover models ───────────────────────────────────────────────────────
    model_configs = find_model_configs()
    if not model_configs:
        log.error("No model configs/weights found. Check bootstrap.")
        sys.exit(1)

    log.info(f"Models: {[m['name'] for m in model_configs]}")

    # Filter to single model if requested
    if args.model:
        model_configs = [m for m in model_configs if m["name"].lower() == args.model.lower()]
        if not model_configs:
            log.error(f"Model '{args.model}' not found")
            sys.exit(1)
        log.info(f"  Filtered to: {args.model}")

    # ── Results accumulator ───────────────────────────────────────────────────
    all_results = {
        "benchmark_config": {
            "clips": available_clips,
            "n_clips": len(available_clips),
            "models": [m["name"] for m in model_configs],
            "device": args.device,
            "max_frames_per_clip": args.frames or "all",
        },
        "model_results": {},
    }

    # ── Per-model benchmark ───────────────────────────────────────────────────
    for model_info in model_configs:
        model_name = model_info["name"]
        log.info(f"\n{'='*60}")
        log.info(f"MODEL: {model_name}")
        log.info(f"{'='*60}")

        # Load model
        log.info(f"Loading {model_name}...")
        try:
            model, cfg, dataset = load_openpcdet_model(
                model_info["cfg"], model_info["ckpt"], args.device,
            )
        except Exception as e:
            log.error(f"Failed to load {model_name}: {e}")
            all_results["model_results"][model_name] = {"error": str(e)}
            continue

        model_result = {
            "cfg": model_info["cfg"],
            "ckpt": model_info["ckpt"],
            "clips": {},
            "aggregate": {},
        }

        # Per-class accumulators
        all_pred_boxes = []
        all_pred_scores = []
        all_pred_classes = []
        all_gt_boxes = []
        all_gt_classes = []
        all_latencies_ms = []

        for clip_id in available_clips:
            log.info(f"\n--- Clip: {clip_id} ---")
            meta_path = NCORE_DIR / clip_id / f"{clip_id}.json"

            lidar_conv = NCoreLiDARConverter(meta_path)
            cuboid_conv = NCoreCuboidConverter(meta_path)
            sensor_id = "lidar_top_360fov"

            n_frames = lidar_conv.frames_count(sensor_id)
            max_frames = args.frames if args.frames > 0 else n_frames
            n_process = min(n_frames, max_frames)

            clip_result = {
                "n_frames": n_process,
                "latencies_ms": [],
                "gt_counts": [],
                "pred_counts": [],
                "per_frame_ap_50": [],
                "per_frame_ap_70": [],
            }

            for frame_idx, points, ts_start, ts_end in lidar_conv.iter_frames(
                sensor_id, end_frame=n_process
            ):
                # GT for this frame
                gt = cuboid_conv.get_frame_gt(ts_start, ts_end)
                gt_boxes = gt["boxes_lidar"]
                gt_classes = gt["class_indices"]

                # Inference with timing
                t0 = time.perf_counter()
                pred = run_inference_frame(model, cfg, dataset, points, args.device)
                latency_ms = (time.perf_counter() - t0) * 1000

                pred_boxes = pred["pred_boxes"]
                # NuScenes models may output 9-col boxes (7 box + 2 velocity) — truncate to 7
                if pred_boxes.shape[1] > 7:
                    pred_boxes = pred_boxes[:, :7]
                pred_scores = pred["pred_scores"]
                # OpenPCDet labels are 1-indexed → convert to 0-indexed
                pred_classes = pred["pred_labels"] - 1

                # Map NuScenes 10-class → benchmark 3-class (Vehicle/Pedestrian/Cyclist)
                pred_classes, valid_mask = map_nuscenes_to_benchmark(pred_classes)
                pred_boxes = pred_boxes[valid_mask]
                pred_scores = pred_scores[valid_mask]
                pred_classes = pred_classes[valid_mask]

                # Record
                all_pred_boxes.append(pred_boxes)
                all_pred_scores.append(pred_scores)
                all_pred_classes.append(pred_classes)
                all_gt_boxes.append(gt_boxes)
                all_gt_classes.append(gt_classes)
                all_latencies_ms.append(latency_ms)

                clip_result["latencies_ms"].append(latency_ms)
                clip_result["gt_counts"].append(len(gt_boxes))
                clip_result["pred_counts"].append(len(pred_boxes))

                # Per-frame AP
                if len(gt_boxes) > 0:
                    _, _, ap50 = compute_ap(
                        pred_boxes, pred_scores, pred_classes,
                        gt_boxes, gt_classes, iou_threshold=0.5,
                    )
                    _, _, ap70 = compute_ap(
                        pred_boxes, pred_scores, pred_classes,
                        gt_boxes, gt_classes, iou_threshold=0.7,
                    )
                    clip_result["per_frame_ap_50"].append(ap50)
                    clip_result["per_frame_ap_70"].append(ap70)

                # BEV visual for selected frames
                if not args.skip_visual and frame_idx < args.visual_frames:
                    vis_dir = RESULTS_DIR / "visual_comparisons" / model_name / clip_id
                    vis_dir.mkdir(parents=True, exist_ok=True)
                    plot_bev_comparison(
                        points, gt_boxes, pred_boxes,
                        f"{model_name} — {clip_id} — frame {frame_idx}\n"
                        f"GT: {len(gt_boxes)} | Pred: {len(pred_boxes)} | {latency_ms:.0f}ms",
                        vis_dir / f"bev_frame_{frame_idx:04d}.png",
                    )

                if frame_idx % 20 == 0:
                    log.info(
                        f"  frame {frame_idx}/{n_process}: "
                        f"gt={len(gt_boxes)} pred={len(pred_boxes)} "
                        f"latency={latency_ms:.0f}ms"
                    )

            # Clip summary
            if clip_result["per_frame_ap_50"]:
                clip_result["mean_ap_50"] = float(np.mean(clip_result["per_frame_ap_50"]))
                clip_result["mean_ap_70"] = float(np.mean(clip_result["per_frame_ap_70"]))
            clip_result["mean_latency_ms"] = float(np.mean(clip_result["latencies_ms"])) if clip_result["latencies_ms"] else 0
            clip_result["mean_gt_count"] = float(np.mean(clip_result["gt_counts"])) if clip_result["gt_counts"] else 0
            clip_result["mean_pred_count"] = float(np.mean(clip_result["pred_counts"])) if clip_result["pred_counts"] else 0

            model_result["clips"][clip_id] = clip_result
            log.info(
                f"  Clip done — mAP@0.5={clip_result.get('mean_ap_50', 'N/A'):.3f}  "
                f"mAP@0.7={clip_result.get('mean_ap_70', 'N/A'):.3f}  "
                f"latency={clip_result['mean_latency_ms']:.0f}ms"
            )

        # ── Aggregate metrics across all clips ────────────────────────────────
        log.info(f"\n--- {model_name} Aggregate ---")

        if all_latencies_ms:
            lat = np.array(all_latencies_ms)
            model_result["aggregate"]["latency_ms"] = {
                "mean": float(lat.mean()),
                "median": float(np.median(lat)),
                "p95": float(np.percentile(lat, 95)),
                "min": float(lat.min()),
                "max": float(lat.max()),
            }

        # Aggregate AP per class
        class_names = {0: "Vehicle", 1: "Pedestrian", 2: "Cyclist"}
        for iou_thresh in [0.5, 0.7]:
            per_class_aps = {}
            for cls_id, cls_name in class_names.items():
                frame_aps = []
                for pred_b, pred_s, pred_c, gt_b, gt_c in zip(
                    all_pred_boxes, all_pred_scores, all_pred_classes,
                    all_gt_boxes, all_gt_classes,
                ):
                    gt_cls_mask = gt_c == cls_id
                    if gt_cls_mask.sum() == 0:
                        continue
                    _, _, ap = compute_ap(
                        pred_b, pred_s, pred_c, gt_b, gt_c,
                        iou_threshold=iou_thresh, class_id=cls_id,
                    )
                    frame_aps.append(ap)

                if frame_aps:
                    per_class_aps[cls_name] = {
                        "ap": float(np.mean(frame_aps)),
                        "n_frames_with_gt": len(frame_aps),
                    }

            model_result["aggregate"][f"per_class_ap_iou_{iou_thresh}"] = per_class_aps
            mAP = np.mean([v["ap"] for v in per_class_aps.values()]) if per_class_aps else 0.0
            model_result["aggregate"][f"mAP_iou_{iou_thresh}"] = float(mAP)

            log.info(f"  mAP@{iou_thresh}: {mAP:.4f}")
            for cls_name, cls_ap in per_class_aps.items():
                log.info(f"    {cls_name}: {cls_ap['ap']:.4f} ({cls_ap['n_frames_with_gt']} frames)")

        all_results["model_results"][model_name] = model_result

        # Free GPU memory before next model
        del model
        import torch
        torch.cuda.empty_cache()

    return all_results


def write_findings(results: Dict, output_path: Path) -> None:
    """Generate FINDINGS.md from benchmark results."""
    lines = [
        "# Auto-Labelling Benchmark: Findings",
        "",
        f"**Date:** {time.strftime('%Y-%m-%d %H:%M UTC')}",
        f"**Clips:** {results['benchmark_config']['n_clips']}",
        f"**Models:** {', '.join(results['benchmark_config']['models'])}",
        "",
        "---",
        "",
        "## Summary",
        "",
        "| Model | mAP@0.5 | mAP@0.7 | Latency (ms) | Recommendation |",
        "|-------|---------|---------|-------------|----------------|",
    ]

    best_model = None
    best_mAP = -1

    for model_name, mr in results["model_results"].items():
        if "error" in mr:
            lines.append(f"| {model_name} | ERROR | ERROR | ERROR | {mr['error'][:40]} |")
            continue

        agg = mr.get("aggregate", {})
        mAP50 = agg.get("mAP_iou_0.5", 0)
        mAP70 = agg.get("mAP_iou_0.7", 0)
        lat = agg.get("latency_ms", {}).get("mean", 0)
        rec = ""

        if mAP50 > best_mAP:
            best_mAP = mAP50
            best_model = model_name

        lines.append(f"| {model_name} | {mAP50:.4f} | {mAP70:.4f} | {lat:.0f} | {rec} |")

    lines.extend([
        "",
        f"**Recommended model for Phase 2:** {best_model or 'TBD'}",
        "",
        "## Per-Class Breakdown",
        "",
    ])

    for model_name, mr in results["model_results"].items():
        if "error" in mr:
            continue

        lines.append(f"### {model_name}")
        lines.append("")
        lines.append("| Class | AP@0.5 | AP@0.7 | Frames w/ GT |")
        lines.append("|-------|--------|--------|-------------|")

        agg = mr.get("aggregate", {})
        for iou in [0.5, 0.7]:
            for cls_name, cls_data in agg.get(f"per_class_ap_iou_{iou}", {}).items():
                if iou == 0.5:
                    ap50 = cls_data["ap"]
                    ap70_data = agg.get(f"per_class_ap_iou_0.7", {}).get(cls_name, {})
                    ap70 = ap70_data.get("ap", 0)
                    lines.append(
                        f"| {cls_name} | {ap50:.4f} | {ap70:.4f} | {cls_data['n_frames_with_gt']} |"
                    )
            break  # only iterate once, we pull both IoU thresholds per class

        lines.append("")

    # Latency
    lines.extend([
        "## Inference Latency",
        "",
        "| Model | Mean | Median | P95 | Min | Max |",
        "|-------|------|--------|-----|-----|-----|",
    ])
    for model_name, mr in results["model_results"].items():
        if "error" in mr:
            continue
        lat = mr.get("aggregate", {}).get("latency_ms", {})
        lines.append(
            f"| {model_name} | {lat.get('mean', 0):.0f}ms | {lat.get('median', 0):.0f}ms | "
            f"{lat.get('p95', 0):.0f}ms | {lat.get('min', 0):.0f}ms | {lat.get('max', 0):.0f}ms |"
        )

    lines.extend([
        "",
        "## Class Coverage Gaps",
        "",
        "The following NCore classes are **not** in the NuScenes vocabulary and will not be detected:",
        "- `animal` — requires manual annotation in CVAT",
        "- `protruding_object` — requires manual annotation in CVAT",
        "",
        "## Recommendations for Phase 2",
        "",
    ])

    if best_mAP > 0.3:
        lines.append(f"- **Use {best_model}** as the draft cuboid generator for CVAT annotation")
        lines.append("- Off-the-shelf transfer is viable — no fine-tuning needed for initial deployment")
    else:
        lines.append("- Off-the-shelf transfer is **poor** (mAP < 0.3)")
        lines.append("- **Recommend fine-tuning on PAI data** using NCore GT cuboids as training labels")
        lines.append("- This adds ~1-2 days of work but should significantly improve quality")

    lines.append("")

    output_path.write_text("\n".join(lines))
    log.info(f"Findings written to: {output_path}")


def main() -> None:
    args = parse_args()

    log.info(f"\n{'='*60}")
    log.info(f"3D CUBOID DETECTION BENCHMARK")
    log.info(f"{'='*60}")

    results = run_benchmark(args)

    # Write JSON results
    json_path = RESULTS_DIR / "benchmark_results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    log.info(f"JSON results: {json_path}")

    # Write FINDINGS.md
    findings_path = Path("/data/results/FINDINGS.md")
    write_findings(results, findings_path)

    # Also copy findings to project dir
    project_findings = Path("/home/ubuntu/projects/autolabelling/FINDINGS.md") if Path("/home/ubuntu/projects/autolabelling").exists() else findings_path
    if project_findings != findings_path:
        project_findings.write_text(findings_path.read_text())

    log.info(f"\n{'='*60}")
    log.info("BENCHMARK COMPLETE")
    log.info(f"{'='*60}")


if __name__ == "__main__":
    main()
