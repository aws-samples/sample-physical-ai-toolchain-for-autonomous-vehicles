#!/usr/bin/env python3
"""params.py — the parameter checks of launch autolabel and launch autolabel-train (standard library only).

`python3 params.py [train]` exits 1 with the reasons on an invalid value. stacks/sfn_runner/stages.py has a copy of the
rules, because this file is not in the Lambda asset: the tests compare the two.
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Dict, List, Mapping, Optional

# The CenterPoint label order: pred_labels starts at 1 in this order.
CENTERPOINT_CLASSES = [
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
]

_INT = re.compile(r"[1-9][0-9]*")
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
# The clip limits keep one run in the 500 GB EBS volume and the 10-hour billing guard.
MAX_TRAIN_CLIPS, MAX_EVAL_CLIPS = 200, 50
POINTS_MODES = ("motion-compensated", "rays")
# A CVAT-reviewed label set, only under datasets/labels/<set>/, where the operator copies it
_LABELS_S3 = re.compile(r"s3://[^/\s]+/datasets/labels/[A-Za-z0-9._-]{1,128}/?")  # the caller checks the bucket
_NUM = re.compile(r"-?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?")  # signed: each key has its range
_COMMIT = re.compile(r"[0-9a-f]{40}")


def check_class_map(override) -> Dict[str, Optional[str]]:
    """The parsed CLASS_MAP, checked: {model class: NCore class_id | null}."""
    if not isinstance(override, dict):
        raise ValueError(f"CLASS_MAP must be a JSON object, got {type(override).__name__}")
    for k, v in override.items():
        if k not in CENTERPOINT_CLASSES:
            raise ValueError(f"CLASS_MAP: unknown model class '{k}' (known: {', '.join(CENTERPOINT_CLASSES)})")
        if v is not None and (not isinstance(v, str) or not v):
            raise ValueError(f"CLASS_MAP: value for '{k}' must be a non-empty string or null")
    return override


def _getter(env: Mapping[str, str]):
    return lambda k: env.get(k, "") or ""


def _ranges_and_flags(g, ints, nums) -> List[str]:
    """Integer and number ranges and the 0/1 flags. Same texts and order as stages.py."""
    err: List[str] = []
    for k, lo, hi in ints:
        v = g(k)
        if v and not (_INT.fullmatch(v) and lo <= int(v) <= hi):
            err.append(f"{k}={v!r} must be an integer in [{lo}, {hi}]")
    for k, lo, hi in nums:
        v = g(k)
        if v and not (_NUM.fullmatch(v) and lo <= float(v) <= hi):
            err.append(f"{k}={v!r} must be a number in [{lo}, {hi}]")
    for k in ("ALLOW_PICKLE", "ALLOW_UNPINNED", "OPENPCDET_BUILD_CACHE"):
        if g(k) not in ("", "0", "1"):
            err.append(f"{k}={g(k)!r} must be 0 or 1")
    return err


def _revision_errors(g) -> List[str]:
    """HF_REVISION, as HF_DATASET_REV: a branch or tag can move, so only a 40-hex commit (or ALLOW_UNPINNED=1)."""
    v = g("HF_REVISION")
    if not v or _COMMIT.fullmatch(v) or (g("ALLOW_UNPINNED") == "1" and re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", v)):
        return []
    return ["HF_REVISION must be a 40-hex commit of the dataset (a branch or tag only with ALLOW_UNPINNED=1)"]


def _sha256_errors(g) -> List[str]:
    sha = g("CHECKPOINT_SHA256").strip().lower()
    return ["CHECKPOINT_SHA256 must be 64 hex characters"] if sha and not re.fullmatch(r"[0-9a-f]{64}", sha) else []


def validate(env: Mapping[str, str]) -> List[str]:
    """Checks of launch autolabel. An empty value means the runner's default."""
    g = _getter(env)
    err = _ranges_and_flags(
        g,
        (("FRAME_STEP", 1, 10**6), ("MAX_FRAMES", 1, 10**9), ("MIN_TRACK_LEN", 1, 10**6), ("POINT_DIMS", 4, 64)),
        (("SCORE_THRESH", 0.0, 1.0), ("INTENSITY_SCALE", 1e-9, 1e9), ("INPUT_Z_OFFSET", -10.0, 10.0)),
    )
    if g("CLIP_ID") and not re.fullmatch(r"[0-9a-f-]+", g("CLIP_ID")):
        err.append("CLIP_ID must be a PhysicalAI-AV clip UUID")
    for k in ("LIDAR_ID", "FRAME_ID"):
        if g(k) and not re.fullmatch(r"[A-Za-z0-9_.-]+", g(k)):
            err.append(f"{k}={g(k)!r} may only contain letters, digits, '_', '.', '-'")
    err += _revision_errors(g)
    err += _sha256_errors(g)
    if g("CLASS_MAP"):
        try:
            check_class_map(json.loads(g("CLASS_MAP")))
        except (ValueError, json.JSONDecodeError) as e:
            err.append(str(e))
    if sum(1 for k in ("CLIP_ID", "DATASET_S3", "POINTS_S3") if g(k)) > 1:
        err.append("set only one of CLIP_ID, DATASET_S3, POINTS_S3")
    return err


def clip_list(v: str) -> List[str]:
    """Space- or comma-separated clips -> a list in the same order, without duplicates."""
    out: List[str] = []
    for c in re.split(r"[\s,]+", v.strip()):
        if c and c not in out:
            out.append(c)
    return out


def check_train_class_map(override) -> Dict[str, Optional[str]]:
    """TRAIN_CLASS_MAP, the rule of ncore_gt_converter.merge_class_map."""
    if not isinstance(override, dict):
        raise ValueError(f"TRAIN_CLASS_MAP must be a JSON object, got {type(override).__name__}")
    for k, v in override.items():
        if not isinstance(k, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", k):
            raise ValueError(f"TRAIN_CLASS_MAP: key {k!r} must be an NCore class_id")
        if v is not None and v not in CENTERPOINT_CLASSES:
            raise ValueError(f"TRAIN_CLASS_MAP: '{k}' -> {v!r} is not a model class ({', '.join(CENTERPOINT_CLASSES)})")
    return override


def validate_train(env: Mapping[str, str]) -> List[str]:
    """Checks of launch autolabel-train. An empty value means the runner's default."""
    g = _getter(env)
    err = _ranges_and_flags(
        g,
        (
            ("EPOCHS", 1, 200),
            ("BATCH_SIZE", 1, 64),
            ("FRAME_STEP", 1, 10**6),
            ("MAX_FRAMES", 1, 10**6),
            ("EVAL_MAX_FRAMES", 1, 10**6),
            ("WORKERS", 1, 64),
        ),
        (("LR", 1e-9, 1.0), ("INTENSITY_SCALE", 1e-9, 1e9)),
    )
    if g("POINTS_MODE") and g("POINTS_MODE") not in POINTS_MODES:
        err.append(f"POINTS_MODE must be one of {', '.join(POINTS_MODES)}")
    if g("LIDAR_ID") and not re.fullmatch(r"[A-Za-z0-9_.-]+", g("LIDAR_ID")):
        err.append(f"LIDAR_ID={g('LIDAR_ID')!r} may only contain letters, digits, '_', '.', '-'")
    err += _revision_errors(g)
    err += _sha256_errors(g)
    if g("TRAIN_CLASS_MAP"):
        try:
            check_train_class_map(json.loads(g("TRAIN_CLASS_MAP")))
        except (ValueError, json.JSONDecodeError) as e:
            err.append(str(e))
    train, ev = clip_list(g("TRAIN_CLIPS")), clip_list(g("EVAL_CLIPS"))
    for name, clips, cap in (("TRAIN_CLIPS", train, MAX_TRAIN_CLIPS), ("EVAL_CLIPS", ev, MAX_EVAL_CLIPS)):
        bad = [c for c in clips if not _UUID.fullmatch(c)]
        if bad:
            err.append(f"{name}: not PhysicalAI-AV clip UUIDs: {', '.join(bad[:5])}")
        if len(clips) > cap:
            err.append(f"{name}: {len(clips)} clips (max {cap} per run)")
    if set(train) & set(ev):
        err.append(f"TRAIN_CLIPS and EVAL_CLIPS overlap: {', '.join(sorted(set(train) & set(ev))[:5])}")
    if bool(train) != bool(ev):
        err.append("set both TRAIN_CLIPS and EVAL_CLIPS (or neither for the default lists)")
    if g("DATASET_S3") and (train or ev):
        err.append("set only one of DATASET_S3 and TRAIN_CLIPS / EVAL_CLIPS")
    labels = g("LABELS_S3")
    if labels and (not _LABELS_S3.fullmatch(labels) or set(labels.rstrip("/").rsplit("/", 1)[1]) == {"."}):
        err.append(
            "LABELS_S3 must be s3://<artifacts-bucket>/datasets/labels/<set>/ (copy the set there from runs/desktop/labels/<set>/)"
        )
    if labels and (g("DATASET_S3") or train or ev):
        err.append("set only one of LABELS_S3, DATASET_S3 and TRAIN_CLIPS / EVAL_CLIPS")
    return err


if __name__ == "__main__":
    train_mode = sys.argv[1:] == ["train"]
    errors = validate_train(os.environ) if train_mode else validate(os.environ)
    if errors:
        sys.exit(f"invalid autolabel{'-train' if train_mode else ''} parameters:\n  " + "\n  ".join(errors))
