#!/usr/bin/env python3
"""prepare_training_data.py — NCore (V4) sequences -> training data for the OpenPCDet CustomDataset.

Input (--input):  <dir>/train/<seq>/ and <dir>/eval/<seq>/ (each <seq>/ holds one NCore (V4) sequence .json and
                  its .zarr.itar)
Outputs (--output):
  points/<frame>.npy        [N, 5] float32 (x y z intensity 0). Column 5 is the sweep time offset: 0 for a single
                            sweep, as in inference.
  labels/<frame>.txt        "x y z dx dy dz heading class_name" (the CustomDataset.get_label format: class name last)
  ImageSets/train.txt       training frames with at least one GT box inside POINT_CLOUD_RANGE. An empty frame makes
                            the dataset draw another sample recursively, so the list leaves it out.
  ImageSets/val.txt         the evaluation frames with GT (for custom_infos_val.pkl of create_infos.py)
  eval_frames.txt           all evaluation frames, also those without GT (run_eval.py also counts false positives)
  preparation_stats.json    per clip: frames, class counts, dropped classes, GT that could not change coordinate frame
--labels <dir> (launch autolabel-train --labels-s3 …, a label set of scripts/autolabel/reviewed_labels.py): the GT of
  each sequence is the set's observations (reviewed in CVAT). Only the reviewed frames are used. A frame that nobody
  reviewed goes into neither training nor evaluation, so that the model does not learn "no object" from it.
  The name of a sequence directory is the set's sequence_id.
Frame name: <the letters, digits and '-' of the sequence directory name>_<lidar frame index, 6 digits>

Rules: the same points for training and inference (motion-compensated, rig coordinates, ncore_to_openpcdet.py), GT
moved to the points' coordinate frame (ncore_gt_converter.py), a frame with GT only out of range counts as empty,
empty frames are not in the training list, TRAIN_CLASS_MAP, FRAME_STEP / MAX_FRAMES (per clip).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ncore_gt_converter import merge_class_map  # noqa: E402
from ncore_to_openpcdet import POINTS_MODES, to_training_points  # noqa: E402
from params import CENTERPOINT_CLASSES as MODEL_CLASSES  # noqa: E402

log = logging.getLogger("prepare")

DEFAULT_RANGE = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]  # POINT_CLOUD_RANGE of centerpoint_pai_finetune_v3.yaml
SPLITS = (("train", "train"), ("eval", "val"))


def sequence_dirs(split_dir: Path) -> List[Path]:
    """The sequences under split_dir (directories with exactly one .json), sorted by name."""
    if not split_dir.is_dir():
        return []
    out = []
    for d in sorted(p for p in split_dir.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        metas = sorted(d.glob("*.json"))
        if len(metas) != 1:
            log.warning("skip %s: expected exactly one sequence .json, found %d", d, len(metas))
            continue
        out.append(d)
    return out


def frame_prefix(seq_dir_name: str) -> str:
    """pai_000da9de-0ee5-… -> 000da9de-0ee5-… (only characters that are safe in a file name)."""
    name = seq_dir_name[4:] if seq_dir_name.startswith("pai_") else seq_dir_name
    s = re.sub(r"[^A-Za-z0-9-]", "-", name).strip("-")
    if not s:
        raise ValueError(f"cannot build a frame name from {seq_dir_name!r}")
    return s


def in_range(boxes: np.ndarray, pc_range: Sequence[float]) -> np.ndarray:
    """True where the box centre is inside POINT_CLOUD_RANGE.

    It uses the x/y/z test of OpenPCDet mask_points_and_boxes_outside_range.
    """
    r = np.asarray(pc_range, dtype=np.float32)
    if len(boxes) == 0:
        return np.zeros((0,), dtype=bool)
    c = boxes[:, :3]
    return np.all((c >= r[:3]) & (c <= r[3:6]), axis=1)


def write_label(path: Path, boxes: np.ndarray, names: Sequence[str]) -> int:
    """Write the labels of one frame (x y z dx dy dz heading class_name) and return the line count."""
    with open(path, "w") as f:
        for b, n in zip(boxes, names):
            f.write(" ".join(f"{float(v):.4f}" for v in b[:7]) + f" {n}\n")
    return len(names)


def process_sequence(
    seq_dir: Path,
    split: str,
    out: Path,
    *,
    lidar,
    cuboids,
    class_map: Dict[str, Optional[str]],
    frame_step: int,
    max_frames: Optional[int],
    pc_range: Sequence[float],
    reviewed: Optional[set] = None,
) -> Dict:
    """Write the points and labels of one sequence and return {"frames": [(frame_id, n_in_range)], …statistics}.

    It writes all frames. With reviewed, it writes only the frames whose [t0, t1] holds a reviewed timestamp.
    """
    prefix = frame_prefix(seq_dir.name)
    frames: List[tuple] = []
    counts: Counter = Counter()
    skipped: Counter = Counter()
    mismatch = tilted = n_points = not_reviewed = 0
    for i, pts, t0, t1, ref in lidar.iter_frames(frame_step, max_frames):
        if reviewed is not None and not any(t0 <= t <= t1 for t in reviewed):
            not_reviewed += 1
            continue
        gt = cuboids.get_frame_gt(t0, t1, class_map=class_map, target_frame_id=ref)
        fid = f"{prefix}_{i:06d}"
        np.save(out / "points" / f"{fid}.npy", to_training_points(pts))
        write_label(out / "labels" / f"{fid}.txt", gt["boxes"], list(gt["names"]))
        keep = in_range(gt["boxes"], pc_range)
        frames.append((fid, int(keep.sum())))
        counts.update(str(n) for n in gt["names"][keep])
        skipped.update(gt["skipped"])
        mismatch += gt["frame_mismatch"]
        tilted += gt["tilted"]
        n_points += len(pts)
    return {
        "split": split,
        "sequence_id": getattr(lidar, "sequence_id", None),
        "lidar_id": getattr(lidar, "lidar_id", None),
        "frames": frames,
        "class_counts": dict(counts),
        "skipped_classes": dict(skipped),
        "gt_frame_mismatch": mismatch,
        "gt_tilted": tilted,
        "frames_not_reviewed": not_reviewed,
        "mean_points": round(n_points / len(frames), 1) if frames else 0,
    }


def prepare(
    input_dir: Path,
    output_dir: Path,
    *,
    make_lidar: Callable,
    make_cuboids: Callable,
    class_map: Dict[str, Optional[str]],
    frame_step: int = 1,
    max_frames: Optional[int] = None,
    pc_range: Sequence[float] = DEFAULT_RANGE,
    reviewed: Optional[Dict[str, dict]] = None,
) -> Dict:
    """make_lidar(meta_path) returns an NCoreLiDARConverter equivalent; make_cuboids(meta_path, lidar) an
    NCoreCuboidConverter equivalent.

    reviewed: a label set ({sequence_id: {"split", "frames"}}, from reviewed_labels.load). If it is given, each sequence
    must be in it with the same split, and only its reviewed frames are used.
    """
    for d in ("points", "labels", "ImageSets"):
        (output_dir / d).mkdir(parents=True, exist_ok=True)
    seqs = {s: sequence_dirs(input_dir / s) for s, _ in SPLITS}
    if not seqs["train"]:
        raise RuntimeError(f"no training sequences under {input_dir}/train/")
    if not seqs["eval"]:
        raise RuntimeError(f"no evaluation sequences under {input_dir}/eval/")
    lists: Dict[str, List[str]] = {"train": [], "val": [], "eval_all": []}
    per_seq: Dict[str, Dict] = {}
    total: Counter = Counter()
    for split, imageset in SPLITS:
        for d in seqs[split]:
            rv = None
            if reviewed is not None:
                if (reviewed.get(d.name) or {}).get("split") != split:
                    raise RuntimeError(f"{split}/{d.name} is not in the label set's {split} split")
                rv = reviewed[d.name]["frames"]
            meta = next(d.glob("*.json"))
            lidar = make_lidar(meta)
            cub = make_cuboids(meta, lidar)
            st = process_sequence(
                d,
                split,
                output_dir,
                lidar=lidar,
                cuboids=cub,
                class_map=class_map,
                frame_step=frame_step,
                max_frames=max_frames,
                pc_range=pc_range,
                reviewed=rv,
            )
            fids = st.pop("frames")
            if rv is not None and not fids:
                raise RuntimeError(
                    f"{split}/{d.name}: no lidar frame matches its reviewed frames (LIDAR_ID, "
                    "FRAME_STEP / MAX_FRAMES, or a set reviewed on other frames)"
                )
            lists[imageset] += [f for f, n in fids if n > 0]
            if split == "eval":
                lists["eval_all"] += [f for f, _ in fids]
            st.update(n_frames=len(fids), n_frames_with_gt=sum(1 for _, n in fids if n > 0))
            per_seq[d.name] = st
            total.update(st["class_counts"])
            log.info(
                "%s %s: %d frames (%d with GT in range), classes %s",
                split,
                d.name,
                st["n_frames"],
                st["n_frames_with_gt"],
                st["class_counts"],
            )
    if not lists["train"]:
        raise RuntimeError(
            "no training frame has a ground-truth box inside POINT_CLOUD_RANGE "
            "(check the clips' CuboidsComponent, LIDAR_ID and TRAIN_CLASS_MAP)"
        )
    (output_dir / "ImageSets" / "train.txt").write_text("".join(f + "\n" for f in lists["train"]))
    (output_dir / "ImageSets" / "val.txt").write_text("".join(f + "\n" for f in lists["val"]))
    (output_dir / "eval_frames.txt").write_text("".join(f + "\n" for f in lists["eval_all"]))
    stats = {
        "train_frames": len(lists["train"]),
        "val_frames_with_gt": len(lists["val"]),
        "eval_frames": len(lists["eval_all"]),
        "train_sequences": len(seqs["train"]),
        "eval_sequences": len(seqs["eval"]),
        "class_distribution": dict(total),
        "class_map": class_map,
        "point_cloud_range": list(pc_range),
        "frame_step": frame_step,
        "max_frames_per_sequence": max_frames,
        "per_sequence": per_seq,
    }
    (output_dir / "preparation_stats.json").write_text(json.dumps(stats, indent=1, sort_keys=True))
    return stats


def _config_range(path: Optional[Path]) -> List[float]:
    if not path:
        return list(DEFAULT_RANGE)
    import yaml

    cfg = yaml.safe_load(path.read_text())
    return [float(v) for v in cfg["DATA_CONFIG"]["POINT_CLOUD_RANGE"]]


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--config", type=Path, help="model config (POINT_CLOUD_RANGE); default the V3 range")
    ap.add_argument("--lidar-id", default="lidar_top_360fov")
    ap.add_argument("--frame-step", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=None, help="per sequence")
    ap.add_argument("--class-map", default="", help="JSON {NCore class_id: model class | null} over the defaults")
    ap.add_argument("--points-mode", choices=POINTS_MODES, default="motion-compensated")
    ap.add_argument("--intensity-scale", type=float, default=1.0)
    ap.add_argument("--labels", type=Path, help="label set directory (labels.json): GT and frames from it")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.frame_step < 1 or (a.max_frames is not None and a.max_frames < 1) or a.intensity_scale <= 0:
        ap.error("invalid --frame-step / --max-frames / --intensity-scale")
    class_map = merge_class_map(json.loads(a.class_map) if a.class_map else None, model_classes=MODEL_CLASSES)

    from ncore_gt_converter import NCoreCuboidConverter
    from ncore_to_openpcdet import NCoreLiDARConverter

    def make_lidar(meta: Path):
        return NCoreLiDARConverter(meta, a.lidar_id, mode=a.points_mode, intensity_scale=a.intensity_scale)

    reviewed = None
    if a.labels:
        from reviewed_labels import load

        _doc, reviewed, err = load(a.labels)
        if err:
            raise SystemExit("label set: " + "; ".join(err[:10]))

    def make_cuboids(meta: Path, lidar):
        if reviewed is None:
            return NCoreCuboidConverter(meta, pose_graph=lidar.pose_graph)
        # The label set replaces the clip's CuboidsComponent. Its NCore observations get the same coordinate conversion.
        from ncore.data import CuboidTrackObservation

        obs = [CuboidTrackObservation.from_dict(o) for o in reviewed[meta.parent.name]["observations"]]
        return NCoreCuboidConverter(observations=obs, pose_graph=lidar.pose_graph)

    stats = prepare(
        a.input,
        a.output,
        make_lidar=make_lidar,
        make_cuboids=make_cuboids,
        class_map=class_map,
        frame_step=a.frame_step,
        max_frames=a.max_frames,
        pc_range=_config_range(a.config),
        reviewed=reviewed,
    )
    print(
        json.dumps({k: stats[k] for k in ("train_frames", "val_frames_with_gt", "eval_frames", "class_distribution")})
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
