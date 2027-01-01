#!/usr/bin/env python3
"""autolabel_infer.py — add 3D cuboids to lidar point clouds with CenterPoint (OpenPCDet), track them and write them.

run_autolabel.sh calls it in the venv. OpenPCDet must be cloned at the pinned commit with its CUDA extensions built.
It runs once in a runner that terminates itself: there is no resident API server and no listening port.

Input (one of):
  --ncore-meta <seq>.json    An NCore (V4) sequence (for example a PhysicalAI-AV clip). The lidar points go into rig
                             coordinates, and tracking uses the ego pose in world.
  --points-dir <dir>         Point cloud files (*.npy / *.bin, float32, x y z intensity [...]). For the format, see
                             docs/autolabel.md "Input formats".
Output (--out):
  cuboids.json      {"cuboid_track_observations": [...]} (the form that NCore CuboidsComponent stores as is)
  tracks.json       a summary per track
  detections.jsonl  raw detections per frame (above the threshold, all classes, with velocity and score)
  manifest.json     the input, the model (checkpoint sha256, OpenPCDet commit), the parameters and the output sha256
  ncore/            (NCore input only) a component store with CuboidsComponent "autolabel". You can read it together
                    with the .json of the source clip.
On failure, it exits non-zero. A run with 0 detections is not a failure.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcdet_compat  # noqa: E402
from cuboid_tracks import (  # noqa: E402
    CENTERPOINT_CLASSES,
    DEFAULT_MAX_DIST,
    Detection,
    GreedyTracker,
    build_outputs,
    merge_class_map,
    to_tracking_frame,
)

log = logging.getLogger("autolabel")


def self_check() -> int:
    """The post-build check of run_autolabel.sh: can the OpenPCDet models and CUDA extensions be imported?

    A failure logs its reason.
    """
    pcdet_compat.install()  # shims that run the pinned OpenPCDet unchanged (torch_scatter, argo2, np.int, …)
    import torch
    import pcdet
    import pcdet.models  # noqa: F401
    from pcdet.ops.iou3d_nms import iou3d_nms_cuda  # noqa: F401

    print(
        f"pcdet {getattr(pcdet, '__version__', '?')} ok; torch {torch.__version__} cuda {torch.version.cuda} "
        f"available={torch.cuda.is_available()}"
    )
    return 0


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- Model --------------------------------------------------------------------------------------------
class _DatasetStub:
    """Build from the config only the dataset attributes that build_network reads. Inference needs no real dataset."""

    def __init__(self, cfg):
        from easydict import EasyDict

        dc = cfg.DATA_CONFIG
        self.class_names = list(cfg.CLASS_NAMES)
        self.point_cloud_range = np.array(dc.POINT_CLOUD_RANGE, dtype=np.float32)
        vox = next((p.VOXEL_SIZE for p in dc.DATA_PROCESSOR if "VOXEL_SIZE" in p), None)
        if vox is None:
            raise ValueError("config has no DATA_PROCESSOR entry with VOXEL_SIZE")
        self.voxel_size = np.array(vox, dtype=np.float32)
        self.grid_size = np.round((self.point_cloud_range[3:6] - self.point_cloud_range[0:3]) / self.voxel_size).astype(
            np.int64
        )
        self.depth_downsample_factor = None
        self.point_feature_encoder = EasyDict({"num_point_features": len(dc.POINT_FEATURE_ENCODING.used_feature_list)})


def load_model(cfg_path: Path, ckpt_path: Path, allow_pickle: bool):
    import torch

    pcdet_compat.install()
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.models import build_network

    cfg_from_yaml_file(str(cfg_path), cfg)
    if list(cfg.CLASS_NAMES) != CENTERPOINT_CLASSES:
        raise ValueError(f"config CLASS_NAMES {list(cfg.CLASS_NAMES)} != expected {CENTERPOINT_CLASSES}")
    ds = _DatasetStub(cfg)
    model = build_network(model_cfg=cfg.MODEL, num_class=len(ds.class_names), dataset=ds)

    # The checkpoint is sha256-pinned. A training checkpoint (optimizer state) fails with weights_only=True: convert it
    # to a state_dict, or set ALLOW_PICKLE=1 only for a trusted one.
    try:
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    except Exception as e:
        if not allow_pickle:
            raise RuntimeError(
                f"checkpoint is not loadable with weights_only=True ({type(e).__name__}: {e}). "
                "Re-save it as {'model_state': state_dict} or set ALLOW_PICKLE=1 for a trusted checkpoint"
            ) from e
        log.warning("loading checkpoint with weights_only=False (ALLOW_PICKLE=1)")
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)  # nosec B614  # only with ALLOW_PICKLE=1, the operator's opt-in for a trusted checkpoint
    state = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else None
    if not isinstance(state, dict) or not state:
        raise RuntimeError("checkpoint has no model_state / state_dict")
    res = model.load_state_dict(state, strict=False)
    if res.missing_keys:
        raise RuntimeError(
            f"checkpoint does not match the config: {len(res.missing_keys)} missing keys, e.g. {res.missing_keys[:5]}"
        )
    if res.unexpected_keys:
        log.warning(
            "ignoring %d unexpected checkpoint keys, e.g. %s", len(res.unexpected_keys), res.unexpected_keys[:5]
        )
    model.cuda().eval()
    return model, ds, cfg


def infer(model, ds: _DatasetStub, points: np.ndarray):
    """points: (N, 4) x y z intensity (model frame) -> boxes (M, 9), scores (M,), labels (M,) from 0."""
    import torch

    r = ds.point_cloud_range
    keep = np.all((points[:, :3] >= r[:3]) & (points[:, :3] < r[3:6]), axis=1)
    p = points[keep]
    # The model fails on an empty input (an empty file, a wrong frame or unit)
    if len(p) == 0:
        return np.zeros((0, 9), np.float32), np.zeros((0,), np.float32), np.zeros((0,), int), 0
    nfeat = ds.point_feature_encoder.num_point_features
    feats = np.zeros((len(p), nfeat), dtype=np.float32)
    feats[:, :4] = p[:, :4]  # column 5 (timestamp = sweep time offset) is 0 for a single sweep
    batch = np.hstack([np.zeros((len(p), 1), dtype=np.float32), feats])  # column 0 = batch index
    with torch.no_grad():
        pred, _ = model(
            {"points": torch.from_numpy(batch).cuda(), "batch_size": 1, "frame_id": np.array(["autolabel"])}
        )
    pd = pred[0]
    boxes = pd["pred_boxes"].float().cpu().numpy()
    if boxes.shape[1] < 9:  # a config without a velocity head
        boxes = np.hstack([boxes, np.zeros((len(boxes), 9 - boxes.shape[1]), dtype=np.float32)])
    return (
        boxes,
        pd["pred_scores"].float().cpu().numpy(),
        pd["pred_labels"].cpu().numpy().astype(int) - 1,
        int(keep.sum()),
    )


def scale_intensity(inten, scale: float) -> np.ndarray:
    """Intensity times scale, in [0, max(1, scale)]: a scale below 1 maps 0-255 to [0, 1]; a scale above 1 maps an
    NCore intensity in [0, 1] to [0, scale] (255 for a checkpoint trained on raw nuScenes intensity)."""
    return np.clip(np.nan_to_num(np.asarray(inten, np.float32)) * scale, 0.0, max(1.0, scale)).astype(np.float32)


def shift_z(points: np.ndarray, z_offset: float) -> np.ndarray:
    """The points in the model's frame: z plus z_offset (for example -1.84 for a checkpoint trained in the nuScenes
    lidar frame, its origin 1.84 m above the ground, on points of a rig frame whose origin is on the ground)."""
    out = points.copy()
    out[:, 2] += z_offset
    return out


def unshift_boxes(boxes: np.ndarray, z_offset: float) -> np.ndarray:
    """The boxes of shift_z points back in the input frame: their centre z minus z_offset."""
    out = boxes.copy()
    out[:, 2] -= z_offset
    return out


# --- Input --------------------------------------------------------------------------------------------
def _pick(readers: dict, preferred: str, what: str) -> str:
    if preferred in readers:
        return preferred
    if len(readers) == 1:
        return next(iter(readers))
    raise RuntimeError(f"{what}: '{preferred}' not found, available: {sorted(readers)}")


class NCoreInput:
    """The lidar frames (motion-compensated) of an NCore (V4) sequence, in rig coordinates."""

    def __init__(self, meta: Path, lidar_id: str, motion_comp: bool, intensity_scale: float = 1.0):
        from ncore.data.v4 import IntrinsicsComponent, PosesComponent, SequenceComponentGroupsReader, SequenceLoaderV4

        # Only the stores on disk: the camera stores are not downloaded.
        stores = SequenceComponentGroupsReader.expand_component_group_paths([meta])
        present = [p for p in stores if p.exists()]
        if not present:
            raise RuntimeError(f"none of the component stores referenced by {meta} exist")
        skipped = [p.name for p in stores if not p.exists()]
        if skipped:
            log.info("component stores not downloaded (not needed): %s", ", ".join(skipped))
        self.reader = SequenceComponentGroupsReader(present)
        poses = _pick(self.reader.open_component_readers(PosesComponent.Reader), "default", "poses group")
        intr = _pick(self.reader.open_component_readers(IntrinsicsComponent.Reader), "default", "intrinsics group")
        self.loader = SequenceLoaderV4(
            self.reader,
            poses_component_group_name=poses,
            intrinsics_component_group_name=intr,
            masks_component_group_name=None,
            cuboids_component_group_name=None,
        )
        ids = self.loader.lidar_ids
        if not ids:
            raise RuntimeError(f"no lidar in {meta}")
        if lidar_id not in ids:
            if len(ids) != 1:
                raise RuntimeError(f"LIDAR_ID={lidar_id} not in sequence, available: {ids}")
            log.warning("LIDAR_ID=%s not in sequence, using the only lidar %s", lidar_id, ids[0])
            lidar_id = ids[0]
        self.lidar_id = lidar_id
        self.sensor = self.loader.get_lidar_sensor(lidar_id)
        self.motion_comp = motion_comp
        self.intensity_scale = intensity_scale
        self.sequence_id = self.reader.sequence_id
        self.skipped: list = []  # unreadable frames (in the manifest)
        pg = self.loader.pose_graph
        # The middle frame: the first and last can be out of the pose interpolation range.
        n = int(self.sensor.frames_count)
        if n == 0:
            raise RuntimeError(f"{lidar_id} has no frames")
        ts0 = np.array(int(self.sensor.frames_timestamps_us[n // 2, 1]), dtype=np.uint64)

        def has_pose(src: str, dst: str) -> bool:
            # KeyError for an unknown node or no path, also when src and dst are the same
            try:
                pg.evaluate_poses(src, dst, ts0)
                return True
            except (KeyError, ValueError):
                return False

        self.lidar_in_graph = has_pose(lidar_id, lidar_id)
        if not self.lidar_in_graph:
            log.warning("%s is not in the pose graph; boxes stay in the lidar frame, no motion compensation", lidar_id)
            self.motion_comp = False
        if self.lidar_in_graph and has_pose(lidar_id, "rig"):
            self.ref_frame = "rig"
        else:
            if self.lidar_in_graph:
                log.warning("no %s -> rig pose; boxes stay in the lidar frame", lidar_id)
            self.ref_frame = lidar_id
        self.has_world = self.lidar_in_graph and has_pose(self.ref_frame, "world")
        if not self.has_world:
            # NCore motion compensation always goes through world
            log.warning(
                "no %s -> world pose; no motion compensation, tracking without ego-motion compensation", self.ref_frame
            )
            self.motion_comp = False

    def describe(self) -> dict:
        iv = self.reader.sequence_timestamp_interval_us
        return {
            "type": "ncore-v4",
            "sequence_id": self.sequence_id,
            "lidar_id": self.lidar_id,
            "reference_frame_id": self.ref_frame,
            "motion_compensation": self.motion_comp,
            "tracking_frame": "world" if self.has_world else self.ref_frame,
            "frames_total": int(self.sensor.frames_count),
            "intensity_scale": self.intensity_scale,
            "frames_skipped": self.skipped,
            "sequence_timestamp_interval_us": [int(iv.start), int(iv.stop)],
        }

    def frames(self, step: int, max_frames: int | None):
        pg = self.loader.pose_graph
        n = int(self.sensor.frames_count)
        done = 0
        for i in range(0, n, step):
            if max_frames is not None and done >= max_frames:
                return
            ts = int(self.sensor.frames_timestamps_us[i, 1])  # frame end time (the reference of motion compensation)
            tsa = np.array(ts, dtype=np.uint64)
            try:
                pc = self.sensor.get_frame_point_cloud(i, motion_compensation=self.motion_comp, with_start_points=False)
                xyz = np.asarray(pc.xyz_m_end, dtype=np.float64)
                inten = np.asarray(self.sensor.get_frame_ray_bundle_return_intensity(i), dtype=np.float32)
                valid = np.asarray(self.sensor.get_frame_ray_bundle_return_valid_mask(i), dtype=bool)
                if self.ref_frame != self.lidar_id:
                    T = pg.evaluate_poses(self.lidar_id, self.ref_frame, tsa)
                    xyz = xyz @ T[:3, :3].T + T[:3, 3]
                Tw = pg.evaluate_poses(self.ref_frame, "world", tsa) if self.has_world else None
            except (ValueError, AssertionError, IndexError) as e:
                # for example the first or last frame, out of the ego-pose range
                log.warning("frame %d (ts=%d) skipped: %s: %s", i, ts, type(e).__name__, e)
                self.skipped.append({"frame_index": i, "timestamp_us": ts, "error": f"{type(e).__name__}: {e}"[:200]})
                continue
            valid &= np.all(np.isfinite(xyz), axis=1)
            xyz, inten = xyz[valid], inten[valid]
            inten = scale_intensity(inten, self.intensity_scale)
            pts = np.column_stack([xyz, inten]).astype(np.float32)
            done += 1
            yield i, ts, self.ref_frame, pts, Tw


class PointsInput:
    """Point cloud files in file-name order. Times come from the file names (integer µs) or timestamps.json.

    Poses come from poses.json (optional).
    """

    def __init__(self, d: Path, point_dims: int, frame_id: str, intensity_scale: float, period_us: int):
        self.dir = d
        files = [p for p in d.iterdir() if p.suffix in (".npy", ".bin")]
        if not files:
            raise RuntimeError(f"no *.npy / *.bin point clouds in {d}")
        numeric = all(p.stem.isdigit() for p in files)
        # Digit-only names sort as numbers (10.bin after 9.bin, µs times of different lengths)
        self.files = sorted(files, key=(lambda p: (int(p.stem), p.name)) if numeric else (lambda p: p.name))
        self.point_dims = point_dims
        self.ref_frame = frame_id
        self.intensity_scale = intensity_scale
        ts_file, pose_file = d / "timestamps.json", d / "poses.json"
        tsm = json.loads(ts_file.read_text()) if ts_file.exists() else {}
        if tsm:
            missing = [p.name for p in self.files if p.name not in tsm]
            if missing:
                raise RuntimeError(f"timestamps.json has no entry for {missing[:5]}")
            self.ts = [int(tsm[p.name]) for p in self.files]
            self.ts_source = "timestamps.json"
        elif numeric and (
            len(self.files) < 2 or min(int(b.stem) - int(a.stem) for a, b in zip(self.files, self.files[1:])) >= 1000
        ):
            # Numeric names 1 ms or more apart are µs times.
            self.ts = [int(p.stem) for p in self.files]
            self.ts_source = "filename (us)"
        elif numeric:
            # KITTI-style frame numbers (000000.bin, …)
            self.ts = [int(p.stem) * period_us for p in self.files]
            self.ts_source = f"filename frame index x {period_us} us"
            log.warning("numeric file names look like frame indices: timestamp = index x %d us", period_us)
        else:
            self.ts = [i * period_us for i in range(len(self.files))]
            self.ts_source = f"synthetic ({period_us} us period)"
            log.warning(
                "no timestamps (timestamps.json / numeric file names): assuming a %d us frame period", period_us
            )
        if any(b <= a for a, b in zip(self.ts, self.ts[1:])):
            raise RuntimeError("frame timestamps must be strictly increasing in file-name order")
        self.poses = {}
        if pose_file.exists():
            raw = json.loads(pose_file.read_text())
            for p in self.files:
                if p.name not in raw:
                    raise RuntimeError(f"poses.json has no entry for {p.name}")
                T = np.asarray(raw[p.name], dtype=np.float64).reshape(4, 4)
                self.poses[p.name] = T

    def describe(self) -> dict:
        return {
            "type": "points",
            "files_total": len(self.files),
            "point_dims": self.point_dims,
            "reference_frame_id": self.ref_frame,
            "intensity_scale": self.intensity_scale,
            "timestamps": self.ts_source,
            "tracking_frame": "world" if self.poses else self.ref_frame,
        }

    def _load(self, p: Path) -> np.ndarray:
        if p.suffix == ".npy":
            a = np.load(p, allow_pickle=False)
        else:
            a = np.fromfile(p, dtype=np.float32)
            if a.size % self.point_dims:
                raise RuntimeError(f"{p.name}: {a.size} floats is not a multiple of POINT_DIMS={self.point_dims}")
            a = a.reshape(-1, self.point_dims)
        if a.ndim != 2 or a.shape[1] < 4:
            raise RuntimeError(f"{p.name}: expected an (N, >=4) array, got {a.shape}")
        a = a[:, :4].astype(np.float32)
        a[:, 3] = scale_intensity(a[:, 3], self.intensity_scale)
        return a[np.all(np.isfinite(a[:, :3]), axis=1)]

    def frames(self, step: int, max_frames: int | None):
        idx = list(range(0, len(self.files), step))
        if max_frames is not None:
            idx = idx[:max_frames]
        for i in idx:
            p = self.files[i]
            yield i, self.ts[i], self.ref_frame, self._load(p), self.poses.get(p.name)


# --- Output -------------------------------------------------------------------------------------------
def write_ncore_store(inp: NCoreInput, observations: list, out_dir: Path) -> list:
    """Write a component store with only a CuboidsComponent (instance name "autolabel").

    SequenceComponentGroupsReader([meta, store]) reads it together with the .json of the source clip.
    """
    from ncore.data import CuboidTrackObservation
    from ncore.data.v4 import CuboidsComponent, SequenceComponentGroupsWriter
    from upath import UPath

    out_dir.mkdir(parents=True, exist_ok=True)
    w = SequenceComponentGroupsWriter.from_reader(UPath(out_dir), f"{inp.sequence_id}.autolabel", inp.reader)
    cw = w.register_component_writer(CuboidsComponent.Writer, "autolabel", group_name="autolabel")
    cw.store_observations([CuboidTrackObservation.from_dict(o) for o in observations])
    return [str(p) for p in w.finalize()]


def validate_observations(observations: list) -> bool:
    """If ncore is available, check the form of every observation with CuboidTrackObservation.from_dict.

    Return False without ncore.
    """
    try:
        from ncore.data import CuboidTrackObservation
    except Exception:
        return False
    for o in observations:
        CuboidTrackObservation.from_dict(o)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ncore-meta", type=Path)
    src.add_argument("--points-dir", type=Path)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lidar-id", default="lidar_top_360fov")
    ap.add_argument("--no-motion-comp", action="store_true")
    ap.add_argument("--point-dims", type=int, default=4)
    ap.add_argument("--frame-id", default="lidar")
    ap.add_argument("--intensity-scale", type=float, default=1.0)
    ap.add_argument(
        "--input-z-offset",
        type=float,
        default=0.0,
        help="m added to the points' z for the model (scale_intensity, shift_z)",
    )
    ap.add_argument("--frame-period-us", type=int, default=100_000)
    ap.add_argument("--score-thresh", type=float, default=0.3)
    ap.add_argument("--frame-step", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--min-track-len", type=int, default=1)
    ap.add_argument("--max-misses", type=int, default=3)
    ap.add_argument(
        "--class-map", default="", help="JSON object overriding model class -> NCore class_id (null = drop)"
    )
    ap.add_argument("--allow-pickle", action="store_true")
    ap.add_argument("--no-ncore-store", action="store_true")
    ap.add_argument("--provenance", type=Path, help="JSON written by run_autolabel.sh (S3 URIs, pins)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if (
        not 0.0 <= a.score_thresh <= 1.0
        or a.frame_step < 1
        or a.min_track_len < 1
        or a.point_dims < 4
        or (a.max_frames is not None and a.max_frames < 1)
        or a.max_misses < 0
        or a.frame_period_us < 1
        or a.intensity_scale <= 0
        or not abs(a.input_z_offset) <= 10
    ):
        ap.error(
            "invalid --score-thresh / --frame-step / --max-frames / --min-track-len / --max-misses / "
            "--point-dims / --frame-period-us / --intensity-scale / --input-z-offset"
        )
    class_map = merge_class_map(json.loads(a.class_map) if a.class_map else None)
    prov = json.loads(a.provenance.read_text()) if a.provenance else {}
    a.out.mkdir(parents=True, exist_ok=True)

    ckpt_sha = sha256_file(a.checkpoint)
    expected = (prov.get("model") or {}).get("checkpoint_sha256")
    if expected and expected.lower() != ckpt_sha:
        raise RuntimeError(f"checkpoint sha256 {ckpt_sha} != pinned {expected}")
    source_version = f"centerpoint-openpcdet@{(prov.get('model') or {}).get('openpcdet_commit', 'unknown')[:12]}+ckpt-{ckpt_sha[:12]}"

    inp = (
        NCoreInput(a.ncore_meta, a.lidar_id, not a.no_motion_comp, a.intensity_scale)
        if a.ncore_meta
        else PointsInput(a.points_dir, a.point_dims, a.frame_id, a.intensity_scale, a.frame_period_us)
    )
    log.info("input: %s", json.dumps(inp.describe()))

    import torch

    model, ds, cfg = load_model(a.config, a.checkpoint, a.allow_pickle)
    # OpenPCDet cuts at the config's SCORE_THRESH first: a lower --score-thresh has no effect.
    model_thresh = float(cfg.MODEL.DENSE_HEAD.get("POST_PROCESSING", {}).get("SCORE_THRESH", 0.0))
    effective_thresh = max(a.score_thresh, model_thresh)
    if a.score_thresh < model_thresh:
        log.warning(
            "SCORE_THRESH %.3f is below the config's POST_PROCESSING.SCORE_THRESH %.3f; effective %.3f",
            a.score_thresh,
            model_thresh,
            effective_thresh,
        )
    log.info("model loaded on %s", torch.cuda.get_device_name(0))

    tracker = GreedyTracker(max_dist=dict(DEFAULT_MAX_DIST), max_misses=a.max_misses)
    frames, lat = [], []
    n_det = 0
    with open(a.out / "detections.jsonl", "w") as det_f:
        for i, ts, ref, pts, Tw in inp.frames(a.frame_step, a.max_frames):
            t0 = time.time()
            boxes, scores, labels, n_in = infer(model, ds, shift_z(pts, a.input_z_offset))
            boxes = unshift_boxes(boxes, a.input_z_offset)
            lat.append((time.time() - t0) * 1000)
            dets = []
            for b, s, lab in zip(boxes, scores, labels):
                if s < a.score_thresh or not 0 <= lab < len(CENTERPOINT_CLASSES):
                    continue
                tc, tv = to_tracking_frame(b, b[7:9], Tw)
                dets.append(
                    Detection(
                        box=b[:7].astype(np.float64),
                        velocity=b[7:9].astype(np.float64),
                        score=float(s),
                        label=CENTERPOINT_CLASSES[lab],
                        track_center=tc,
                        track_velocity=tv,
                    )
                )
            tracker.step(ts, dets)
            frames.append((ts, ref, dets))
            n_det += len(dets)
            det_f.write(
                json.dumps(
                    {
                        "frame_index": i,
                        "timestamp_us": ts,
                        "reference_frame_id": ref,
                        "points_in_range": n_in,
                        "detections": [
                            {
                                "track_id": d.track_id,
                                "model_class": d.label,
                                "score": round(d.score, 4),
                                "box": [round(float(v), 4) for v in d.box],
                                "velocity": [round(float(v), 4) for v in d.velocity],
                            }
                            for d in dets
                        ],
                    }
                )
                + "\n"
            )
            if len(frames) % 50 == 1:
                log.info("frame %d ts=%d points=%d detections=%d (%.0f ms)", i, ts, n_in, len(dets), lat[-1])
    if not frames:
        raise RuntimeError("no frames processed")

    observations, tracks = build_outputs(frames, class_map, source_version, a.min_track_len)
    validated = validate_observations(observations)
    (a.out / "cuboids.json").write_text(json.dumps({"cuboid_track_observations": observations}))
    (a.out / "tracks.json").write_text(json.dumps({"tracks": tracks}, indent=1))

    store_paths, store_error = [], None
    if isinstance(inp, NCoreInput) and not a.no_ncore_store:
        try:
            store_paths = write_ncore_store(inp, observations, a.out / "ncore")
        except Exception as e:  # cuboids.json is the main output: the store error goes to the manifest
            store_error = f"{type(e).__name__}: {e}"
            log.warning("NCore component store not written: %s", store_error)

    by_class: dict = {}
    for o in observations:
        by_class[o["class_id"]] = by_class.get(o["class_id"], 0) + 1
    outputs = {}
    for p in sorted(a.out.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            outputs[str(p.relative_to(a.out))] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    lat_a = np.array(lat)
    manifest = {
        "schema": "physical-ai/autolabel-manifest/v1",
        "status": "SUCCESS",
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **{k: v for k, v in prov.items() if k not in ("model",)},
        "input": {**prov.get("input", {}), **inp.describe()},
        "model": {
            **prov.get("model", {}),
            "architecture": "CenterPoint (OpenPCDet, DynPillarVFE)",
            "checkpoint_sha256": ckpt_sha,
            "config_sha256": sha256_file(a.config),
            "class_names": CENTERPOINT_CLASSES,
            "source_version": source_version,
        },
        "runtime": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "python": sys.version.split()[0],
        },
        "params": {
            "score_thresh": a.score_thresh,
            "effective_score_thresh": effective_thresh,
            "frame_step": a.frame_step,
            "max_frames": a.max_frames,
            "min_track_len": a.min_track_len,
            "max_misses": a.max_misses,
            "intensity_scale": a.intensity_scale,
            "input_z_offset_m": a.input_z_offset,
            "class_map": class_map,
            "tracker": "greedy center distance (CenterPoint), per-class max distance",
            "max_dist_m": DEFAULT_MAX_DIST,
        },
        "counts": {
            "frames": len(frames),
            "detections": n_det,
            "observations": len(observations),
            "tracks": len(tracks),
            "observations_by_class": by_class,
        },
        "latency_ms": {"mean": round(float(lat_a.mean()), 1), "p95": round(float(np.percentile(lat_a, 95)), 1)},
        "ncore": {
            "observations_validated": validated,
            "component_store": store_paths,
            "component_store_error": store_error,
            "cuboids_component_instance": "autolabel",
        },
        "outputs": outputs,
    }
    from importlib.metadata import PackageNotFoundError, version

    for dist in (os.environ.get("SPCONV_DIST", "spconv-cu126"), "nvidia-ncore", "numpy"):
        try:
            manifest["runtime"][dist] = version(dist)
        except PackageNotFoundError:
            pass
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    log.info(
        "done: %d frames, %d detections, %d observations in %d tracks -> %s",
        len(frames),
        n_det,
        len(observations),
        len(tracks),
        a.out,
    )
    if n_det == 0:
        log.warning(
            "no detections above score %.2f — check the checkpoint / point frame / intensity scale", a.score_thresh
        )
    return 0


if __name__ == "__main__":
    sys.exit(self_check() if sys.argv[1:] == ["--self-check"] else main())
