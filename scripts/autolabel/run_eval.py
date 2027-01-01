#!/usr/bin/env python3
"""run_eval.py — compare the initial checkpoint and the fine-tuned checkpoint on the evaluation frames (metrics.json).

The evaluation:
  - Classes Vehicle / Pedestrian / Cyclist (ncore_gt_converter.NUSCENES_TO_BENCH maps the 10 nuScenes classes;
    barrier and traffic_cone do not count)
  - IoU is the axis-aligned 3D IoU (an approximation that ignores heading). AP is 11-point interpolated at IoU 0.3 /
    0.5 / 0.7, and mAP is the mean of the 3 classes
  - Inference uses the same path as the CLI's launch autolabel (autolabel_infer.load_model / infer: load with
    weights_only=True, crop to the point cloud range, column 5 = 0). This also checks that inference can read the
    fine-tune output as it is
  - Only GT and predicted boxes with the centre inside POINT_CLOUD_RANGE count (the model cannot see GT outside it)
  - A class without GT is not in mAP (it does not count as 0 in the mean). per_class keeps it as null
  - The input is the output of prepare_training_data.py (eval_frames.txt / points/ / labels/). The GT class names are
    the nuScenes names
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ncore_gt_converter import BENCH_CLASSES, NUSCENES_TO_BENCH  # noqa: E402

IOU_THRESHOLDS = (0.3, 0.5, 0.7)
IOU_METHOD = "axis-aligned 3D IoU (heading ignored), 11-point interpolated AP"
SCHEMA = "pai-auto/autolabel-train-metrics/v1"


def iou_3d_axis_aligned(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The axis-aligned 3D IoU [M, N] of [M, >=6] and [N, >=6] (x y z dx dy dz …), vectorised"""
    a, b = (np.asarray(x, dtype=np.float64) for x in (a, b))
    a, b = (x.reshape(0, 7) if x.size == 0 else np.atleast_2d(x) for x in (a, b))
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lo_a, hi_a = a[:, None, :3] - a[:, None, 3:6] / 2, a[:, None, :3] + a[:, None, 3:6] / 2
    lo_b, hi_b = b[None, :, :3] - b[None, :, 3:6] / 2, b[None, :, :3] + b[None, :, 3:6] / 2
    inter = np.clip(np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b), 0, None).prod(axis=2)
    va, vb = a[:, 3:6].prod(axis=1), b[:, 3:6].prod(axis=1)
    return inter / np.maximum(va[:, None] + vb[None, :] - inter, 1e-8)


def compute_ap(
    pred_boxes: Sequence[np.ndarray],
    pred_scores: Sequence[np.ndarray],
    gt_boxes: Sequence[np.ndarray],
    iou_thresh: float,
) -> Optional[float]:
    """The AP of one class (lists per frame). None if there is no GT"""
    total_gt = sum(len(g) for g in gt_boxes)
    if total_gt == 0:
        return None
    scores: List[float] = []
    tps: List[bool] = []
    for preds, sc, gts in zip(pred_boxes, pred_scores, gt_boxes):
        if len(preds) == 0:
            continue
        sc = np.asarray(sc, dtype=np.float64)
        if len(gts) == 0:
            scores += sc.tolist()
            tps += [False] * len(sc)
            continue
        ious = iou_3d_axis_aligned(preds, gts)
        matched: set = set()
        for k in np.argsort(-sc, kind="stable"):
            scores.append(float(sc[k]))
            j = int(np.argmax(ious[k]))
            if ious[k, j] >= iou_thresh and j not in matched:
                tps.append(True)
                matched.add(j)
            else:
                tps.append(False)
    if not scores:
        return 0.0
    order = np.argsort(-np.asarray(scores), kind="stable")
    tp = np.asarray(tps, dtype=float)[order]
    cum_tp, cum_fp = np.cumsum(tp), np.cumsum(1 - tp)
    precision = cum_tp / (cum_tp + cum_fp)
    recall = cum_tp / total_gt
    ap = 0.0
    for r in np.linspace(0.0, 1.0, 11):
        p = precision[recall >= r - 1e-12]
        ap += (float(p.max()) if len(p) else 0.0) / 11.0
    return ap


def evaluate(
    preds: Sequence[Mapping],
    gts: Sequence[Mapping],
    *,
    ious: Sequence[float] = IOU_THRESHOLDS,
    class_names: Sequence[str] = BENCH_CLASSES,
) -> Dict:
    """preds[i] = {"boxes", "scores", "labels"}, gts[i] = {"boxes", "labels"} (labels = indexes into class_names)."""
    out: Dict = {"per_iou": {}, "gt_counts": {}, "pred_counts": {}}
    for ci, cn in enumerate(class_names):
        out["gt_counts"][cn] = int(sum(int((np.asarray(g["labels"]) == ci).sum()) for g in gts))
        out["pred_counts"][cn] = int(sum(int((np.asarray(p["labels"]) == ci).sum()) for p in preds))
    for t in ious:
        per_class: Dict[str, Optional[float]] = {}
        for ci, cn in enumerate(class_names):
            pb, ps, gb = [], [], []
            for p, g in zip(preds, gts):
                pm, gm = np.asarray(p["labels"]) == ci, np.asarray(g["labels"]) == ci
                pb.append(np.asarray(p["boxes"]).reshape(-1, 7)[pm])
                ps.append(np.asarray(p["scores"]).reshape(-1)[pm])
                gb.append(np.asarray(g["boxes"]).reshape(-1, 7)[gm])
            ap = compute_ap(pb, ps, gb, t)
            per_class[cn] = None if ap is None else round(float(ap), 4)
        vals = [v for v in per_class.values() if v is not None]
        out["per_iou"][str(t)] = {"per_class": per_class, "mAP": round(float(np.mean(vals)), 4) if vals else None}
    return out


def in_range(boxes: np.ndarray, r: Sequence[float]) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
    rr = np.asarray(r, dtype=np.float64)
    return np.all((b[:, :3] >= rr[:3]) & (b[:, :3] <= rr[3:6]), axis=1)


def read_label(path: Path) -> tuple[np.ndarray, List[str]]:
    """The format of prepare_training_data.write_label (x y z dx dy dz heading name)"""
    boxes, names = [], []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 8:
            continue
        boxes.append([float(v) for v in parts[:7]])
        names.append(parts[-1])
    return np.array(boxes, dtype=np.float32).reshape(-1, 7), names


def gt_frame(path: Path, pc_range: Sequence[float]) -> Dict:
    boxes, names = read_label(path)
    labels = np.array([NUSCENES_TO_BENCH.get(n, -1) for n in names], dtype=int)
    keep = (labels >= 0) & in_range(boxes, pc_range)
    return {"boxes": boxes[keep], "labels": labels[keep]}


def pred_frame(
    boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, model_classes: Sequence[str], pc_range: Sequence[float]
) -> Dict:
    """Model output (labels = 0-based indexes into model_classes) -> the evaluation classes"""
    bench = np.array(
        [NUSCENES_TO_BENCH.get(model_classes[int(i)], -1) if 0 <= int(i) < len(model_classes) else -1 for i in labels],
        dtype=int,
    )
    b = (
        np.asarray(boxes, dtype=np.float32).reshape(len(bench), -1)[:, :7]
        if len(bench)
        else np.zeros((0, 7), np.float32)
    )
    keep = (bench >= 0) & in_range(b, pc_range)
    return {"boxes": b[keep], "scores": np.asarray(scores, dtype=np.float32).reshape(-1)[keep], "labels": bench[keep]}


def eval_checkpoint(cfg_path: Path, ckpt: Path, data: Path, frames: List[str], allow_pickle: bool) -> Dict:
    import torch
    import autolabel_infer as ai

    model, ds, cfg = ai.load_model(cfg_path, ckpt, allow_pickle)
    rng = [float(v) for v in cfg.DATA_CONFIG.POINT_CLOUD_RANGE]
    preds, gts, lat = [], [], []
    for fid in frames:
        pts = np.load(data / "points" / f"{fid}.npy", allow_pickle=False)[:, :4]
        t0 = time.time()
        boxes, scores, labels, _n = ai.infer(model, ds, pts)
        lat.append((time.time() - t0) * 1000)
        preds.append(pred_frame(boxes, scores, labels, ai.CENTERPOINT_CLASSES, rng))
        gts.append(gt_frame(data / "labels" / f"{fid}.txt", rng))
    res = evaluate(preds, gts)
    la = np.asarray(lat) if lat else np.zeros(1)
    res["latency_ms"] = {"mean": round(float(la.mean()), 1), "p95": round(float(np.percentile(la, 95)), 1)}
    res["checkpoint_sha256"] = ai.sha256_file(ckpt)
    del model
    torch.cuda.empty_cache()
    return res


def delta(base: Dict, tuned: Dict) -> Dict[str, Optional[float]]:
    out = {}
    for t, v in tuned["per_iou"].items():
        a, b = base["per_iou"].get(t, {}).get("mAP"), v.get("mAP")
        out[t] = None if a is None or b is None else round(b - a, 4)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="model config used for inference")
    ap.add_argument("--data", type=Path, required=True, help="prepare_training_data.py --output")
    ap.add_argument("--baseline", type=Path, required=True, help="initial checkpoint ({'model_state': …})")
    ap.add_argument("--finetuned", type=Path, required=True, help="exported checkpoint")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--provenance", type=Path, help="JSON from run_autolabel_train.sh (pins, inputs)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--allow-pickle", action="store_true")
    a = ap.parse_args(argv)
    frames = [f for f in (a.data / "eval_frames.txt").read_text().split() if f]
    if a.max_frames:
        frames = frames[: a.max_frames]
    if not frames:
        sys.exit("no evaluation frames (eval_frames.txt is empty)")
    base = eval_checkpoint(a.config, a.baseline, a.data, frames, a.allow_pickle)
    # The exported checkpoint must always load with weights_only.
    tuned = eval_checkpoint(a.config, a.finetuned, a.data, frames, False)
    prov = json.loads(a.provenance.read_text()) if a.provenance else {}
    m = {
        "schema": SCHEMA,
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **prov,
        "iou_method": IOU_METHOD,
        "classes": BENCH_CLASSES,
        "eval_frames": len(frames),
        "baseline": base,
        "finetuned": tuned,
        "delta_mAP": delta(base, tuned),
    }
    a.out.write_text(json.dumps(m, indent=1))
    print(
        json.dumps(
            {
                "eval_frames": len(frames),
                "baseline_mAP": {t: v["mAP"] for t, v in base["per_iou"].items()},
                "finetuned_mAP": {t: v["mAP"] for t, v in tuned["per_iou"].items()},
                "delta_mAP": m["delta_mAP"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
