#!/usr/bin/env python3
"""The NCore (V4) sequence of a nuScenes scene: NVIDIA NCore's own converter at the pinned commit, run as plain
Python, then the checks after the conversion. No NCore code is copied into the repository, and the radars are not
converted. Standard library at import (docs/design/datasets.md D2).
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import adapter_ncore as NC
import dataset_adapters as A
import dataset_origin as O

HERE = os.path.dirname(os.path.abspath(__file__))
# (the path at NCORE_NUSCENES_REF, the pin of its sha256)
SOURCES = (
    ("tools/data_converter/cli.py", "NCORE_NUSCENES_CLI_SHA256"),
    ("tools/data_converter/structured_lidar_model.py", "NCORE_NUSCENES_LIDAR_MODEL_SHA256"),
    ("tools/data_converter/nuscenes/converter.py", "NCORE_NUSCENES_CONVERTER_SHA256"),
    ("tools/data_converter/nuscenes/utils.py", "NCORE_NUSCENES_UTILS_SHA256"),
)
PINS = ("NCORE_NUSCENES_REF", *(name for _, name in SOURCES))
PACKAGES = ("tools", "tools/data_converter", "tools/data_converter/nuscenes")
VERSION = "v1.0-mini"
LIDARS = ("lidar_top",)
CHANNELS = {"lidar_top": "LIDAR_TOP"}
NUREC_LIDAR_COLUMNS_MAX = NC.NUREC_LIDAR_COLUMNS_MAX
# The converter's defaults, but 3 x the columns: 4 x the HDL-32E's 1085 is 4340, over NUREC_LIDAR_COLUMNS_MAX
SETTINGS = {
    "store_type": "itar",
    "component_group_profile": "separate-sensors",
    "lidar_model_source": "empirical",
    "lidar_model_resolution": 3,
    "lidar_model_optimization_passes": 1,
}
# A Renault Zoe from its public specifications (the provider gives no box): 4.08 x 1.73 x 1.56 m, the rear end 0.65 m
# behind the rear axle. Rig frame: x forward, y left, z up, origin at the rear axle centre on the ground. NuRec writes
# it as AlpaSim's ego box (rig_bbox).
VEHICLE_BBOX = {"centroid": [1.39, 0.0, 0.78], "dim": [4.08, 1.73, 1.56], "rot": [0.0, 0.0, 0.0]}
CHECKS_SCHEMA = NC.CHECKS_SCHEMA
_CONVERTER = None


class _Refused(Exception):
    """A scene that the import refused before the conversion (its reason is in checks.json)."""


def pins_of(path: str = "") -> dict:
    """The converter's pins from pins.env next to this file. Refused when one has no value."""
    pins = O.read_pins(Path(path or os.path.join(HERE, "pins.env")).read_text(encoding="utf-8"))
    missing = [n for n in PINS if not pins.get(n)]
    if missing:
        raise O.Refused(f"pins.env has no {', '.join(missing)} (pins/pins.toml; a deploy of PhysicalAiAutoIngest)")
    return pins


def prepare(pins: dict, root: Path, get=None) -> Path:
    """The converter's package tools/ in root (a new, empty folder): each file only at its pinned sha256."""
    for rel, name in SOURCES:
        NC.fetch(
            NC.RAW_URL.format(ref=pins["NCORE_NUSCENES_REF"], path=rel), pins[name], NC.SOURCE_MAX, root / rel, get
        )
    for pkg in PACKAGES:
        (root / pkg / "__init__.py").write_text("")
    return root


def _converter(pins: dict):
    """NCore's converter module, loaded once per process. A failed load fails each later scene without a second
    download."""
    global _CONVERTER
    if isinstance(_CONVERTER, Exception):
        raise RuntimeError(f"the converter did not load ({type(_CONVERTER).__name__})")
    if _CONVERTER is None:
        try:
            if "tools" in sys.modules:
                raise RuntimeError("a module named tools is loaded already")
            root = prepare(pins, Path(tempfile.mkdtemp(prefix="pai-ncore-nuscenes-")))
            os.environ.setdefault("TQDM_DISABLE", "1")
            os.environ.setdefault("MPLBACKEND", "Agg")  # the devkit imports matplotlib, and the job has no display
            sys.path.insert(0, str(root))
            pkg = importlib.import_module("tools")
            if Path(pkg.__file__).parent != root / "tools":
                raise RuntimeError("the package tools is not the converter's")
            sys.modules["tools.debug"] = pkg.debug = NC._debug_stub()
            conv = importlib.import_module("tools.data_converter.nuscenes.converter")
            # The name that the converter's module imports: the sequence meta also holds the ego box
            conv.SequenceComponentGroupsWriter = NC.with_meta(
                conv.SequenceComponentGroupsWriter, {"vehicle-bbox": VEHICLE_BBOX}
            )
        except Exception as e:
            _CONVERTER = e
            raise
        _CONVERTER = conv
    return _CONVERTER


def convert(root: Path, token: str, out: Path, cameras) -> dict:
    """Convert one scene of the archive in root to out/<scene name>/. Returns the pins and settings for checks.json."""
    pins = pins_of()
    conv = _converter(pins)
    conv.IdealPinholeCameraModelParameters = NC.opencv_pinhole  # the name that the converter's module imports
    config = conv.NuScenesConverter4Config(
        root_dir=str(root),
        output_dir=str(out),
        no_cameras=False,
        camera_ids=tuple(cameras),
        no_lidars=False,
        lidar_ids=LIDARS,
        no_radars=True,
        radar_ids=None,
        verbose=False,
        debug=False,
        debug_port=0,
        version=VERSION,
        scene_token=token,
        scene_name=None,
        store_sequence_meta=True,
        **SETTINGS,
    )
    conv.NuScenesConverter4(config).convert_sequence(token)
    for meta in sorted(Path(out).glob("*/*.json")):
        NC.default_cuboids(meta)  # a scene without annotations gets the empty group too
    return {"tool": "NVIDIA NCore tools/data_converter/nuscenes", "ref": pins["NCORE_NUSCENES_REF"], **SETTINGS}


# --- the checks (docs/design/multi-sensor-ingest.md D9) ---------------------------------------------------------------
def read_back(meta: Path) -> dict:
    """The sequence as nvidia-ncore reads it (SequenceLoaderV4, default arguments). finite: the rig and sensor poses
    at both ends of the interval."""
    import numpy as np
    from ncore.data.v4 import SequenceComponentGroupsReader, SequenceLoaderV4

    reader = SequenceComponentGroupsReader([meta])
    loader = SequenceLoaderV4(reader)
    cams, lids = list(loader.camera_ids), list(loader.lidar_ids)
    frames = {s: int(loader.get_camera_sensor(s).frames_count) for s in cams}
    frames.update({s: int(loader.get_lidar_sensor(s).frames_count) for s in lids})
    iv = loader.sequence_timestamp_interval_us
    ends = np.array([iv.start, iv.stop - 1], np.uint64)
    finite = all(
        bool(np.isfinite(loader.pose_graph.evaluate_poses(n, "world", ends)).all()) for n in ("rig", *cams, *lids)
    )
    obs = list(loader.get_cuboid_track_observations())
    return {
        "cameras": cams,
        "lidars": lids,
        "frames": frames,
        "lidar_models": {s: loader.get_lidar_sensor(s).model_parameters is not None for s in lids},
        "lidar_columns": {
            s: int(getattr(loader.get_lidar_sensor(s).model_parameters, "n_columns", 0) or 0) for s in lids
        },
        "finite": finite,
        "cuboids": {"observations": len(obs), "tracks": len({o.track_id for o in obs})},
        "vehicle_bbox": (reader.generic_meta_data or {}).get("vehicle-bbox"),
    }


def verify(read: dict, index: dict, cameras: dict) -> tuple:
    """(reasons, warnings) of a read-back against the scene's tables: each camera has one frame per table frame from
    the channel's first keyframe on, where the converter starts. cameras: {camera ID: its channel}."""
    reasons, warnings = [], []
    if sorted(read["cameras"]) != sorted(cameras):
        reasons.append("read_back:camera_ids")
    if sorted(read["lidars"]) != sorted(LIDARS):
        reasons.append("read_back:lidar_ids")
    counts = index.get("counts") or {}
    reasons += [f"read_back:frames:{c}" for c, ch in cameras.items() if read["frames"].get(c) != counts.get(ch)]
    for lid in LIDARS:
        got, want = read["frames"].get(lid, 0), counts.get(CHANNELS[lid], 0)
        if not got:
            reasons.append(f"read_back:frames:{lid}")
        elif got != want:
            warnings.append(f"lidar_frames:{got}_of_{want}")
        if lid in read["lidars"] and not read["lidar_models"].get(lid):
            reasons.append(f"read_back:lidar_model:{lid}")
        elif (read.get("lidar_columns") or {}).get(lid, 0) > NUREC_LIDAR_COLUMNS_MAX:
            reasons.append(f"read_back:lidar_columns:{lid}")
    if not read["finite"]:
        reasons.append("read_back:pose")
    if not read.get("vehicle_bbox"):
        reasons.append("read_back:vehicle_bbox")  # the import requires the ego box
    if read["cuboids"]["tracks"] != index.get("tracks"):
        warnings.append(f"cuboids:{read['cuboids']['tracks']}_tracks_not_the_{index.get('tracks')}_annotated_instances")
    return reasons, warnings


def to_ncore(index: dict, scene: str, out: Path, cameras: dict, licence: dict) -> dict:
    """out/sequence/ and out/checks/checks.json of one scene (out: an empty folder). index: its scene.json. A refusal
    or an error is a FAIL with its reason."""
    seq, made = out / "sequence", out / "_converted"
    doc = {
        "schema": CHECKS_SCHEMA,
        "schema_version": 1,
        "verdict": "FAIL",
        "reasons": [],
        "warnings": [],
        "drive": A.drive_id("nuscenes", scene),
        "sequence_id": scene,
        "converter": {},
        "sensors": {},
        "cuboids": {},
        "files": [],
        "bev_video": None,
        "licence": {
            **licence,
            "modification": (
                "converted to NCore V4 by NVIDIA NCore's nuScenes converter: the six cameras' JPEG frames, the "
                "LIDAR_TOP scans with the motion compensation undone and a lidar model derived from them, the ego "
                "poses and the cuboids of the annotations; the radars are not converted; an ego box from the "
                "vehicle's public specifications (vehicle-bbox)"
            ),
        },
    }
    step = "convert"
    try:
        if index.get("problem"):  # a refused scene: checks.json says why, and no sequence is written
            doc["reasons"].append(str(index["problem"])[:200])
            raise _Refused
        doc["converter"] = convert(Path(index["root"]), index["token"], made, tuple(cameras))
        if not (made / scene / f"{scene}.json").is_file():
            raise RuntimeError("the converter wrote no sequence meta")
        os.replace(made / scene, seq)
        names = sorted(p.relative_to(seq).as_posix() for p in seq.rglob("*") if p.is_file())
        bad = [n for n in names if not A.L.payload_name_ok("sequence/" + n)]
        if bad:
            shutil.rmtree(seq)
            doc["reasons"] += [f"store_name:{n[:100]}" for n in bad]
        else:
            step = "read_back"
            read = read_back(seq / f"{scene}.json")
            reasons, warnings = verify(read, index, cameras)
            doc["reasons"] += reasons
            doc["warnings"] += warnings
            doc.update(sensors=read["frames"], cuboids=read["cuboids"])
            doc["files"] = [f"sequence/{n}" for n in names]
            if not reasons:
                NC.check_videos(doc, seq / f"{scene}.json", out, next(iter(cameras), None))  # camera_front first
    except _Refused:
        pass
    except Exception as e:  # noqa: BLE001  any error of upstream code fails this scene only, with its reason
        doc["reasons"].append(f"{step}:{type(e).__name__}")
        print(f"warning: {scene}: the NCore {step} failed: {str(e)[:300]}", file=sys.stderr)
    finally:
        shutil.rmtree(made, ignore_errors=True)
    doc["verdict"] = "FAIL" if doc["reasons"] else "PASS"
    (out / "checks").mkdir(parents=True, exist_ok=True)
    (out / "checks" / "checks.json").write_text(json.dumps(doc, indent=1, sort_keys=True))
    return {"verdict": doc["verdict"], "reasons": doc["reasons"]}
