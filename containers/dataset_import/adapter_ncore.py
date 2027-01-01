#!/usr/bin/env python3
"""Shared code of the adapters that run one of NVIDIA NCore's own converters, and the check videos of the
PhysicalAI-AV copy. fetch() writes an upstream file only at its pinned sha256: no NCore code is copied into the
repository. Standard library at import (docs/design/datasets.md D2).
"""

from __future__ import annotations

import hashlib
import json
import types
import urllib.request
from pathlib import Path

import dataset_origin as O

RAW_URL = "https://raw.githubusercontent.com/NVIDIA/ncore/{ref}/{path}"
SOURCE_MAX = 1 << 20  # one converter file (each is under 100 KB)
TIMEOUT_S = 120
CHECKS_SCHEMA = "physical-ai/ncore-checks"
# The import's checks fail a structured lidar model with more columns
NUREC_LIDAR_COLUMNS_MAX = 4096
# The camera model that the import writes as opencv_pinhole instead (the same projection)
NUREC_REFUSED_CAMERA_MODEL = "IdealPinholeCameraModelParameters"
# (instance name, component group) of the cuboids that every sequence has (default_cuboids)
CUBOIDS = ("default", "cuboids")


# --- the converter's code ---------------------------------------------------------------------------------------------
def _https_opener() -> urllib.request.OpenerDirector:
    """urlopen's handlers for https only: UnknownHandler refuses a URL or a redirect of any other scheme."""
    opener = urllib.request.OpenerDirector()
    for h in (
        urllib.request.ProxyHandler(),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPSHandler(),
        urllib.request.HTTPRedirectHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
    ):
        opener.add_handler(h)
    return opener


def _get(url: str, limit: int) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "pai-dataset-import"})
    with _https_opener().open(req, timeout=TIMEOUT_S) as r:
        data = r.read(limit + 1)
    if len(data) > limit:
        raise O.Refused(f"{url}: more than {limit} bytes")
    return data


def fetch(url: str, sha256: str, limit: int, dest: Path, get=None) -> None:
    """One upstream file into dest, written only when its sha256 is the pinned one."""
    data = (get or _get)(url, limit)
    if hashlib.sha256(data).hexdigest() != sha256:
        raise O.Refused(f"{url}: not the bytes of its pin (sha256)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)


def _debug_stub() -> types.ModuleType:
    mod = types.ModuleType("tools.debug", "A stub of NCore's tools/debug.py: no debug session in the import job.")

    def breakpoint(*_args, **_kw):
        raise RuntimeError("no debug session in the dataset import job")

    mod.breakpoint = breakpoint
    return mod


def default_cuboids(meta: Path) -> bool:
    """Add an empty CuboidsComponent "default" to the sequence of meta when it has none: NuRec's aux data step opens
    that group, and `--autolabel-run` writes its tracks into it (scripts/nurec_tracks.py). True if it added it."""
    from ncore.data.v4 import CuboidsComponent, SequenceComponentGroupsReader, SequenceComponentGroupsWriter
    from upath import UPath

    meta = Path(meta)
    reader = SequenceComponentGroupsReader([meta])
    if CUBOIDS[0] in reader.open_component_readers(CuboidsComponent.Reader):
        return False
    stores = SequenceComponentGroupsReader.expand_component_group_paths([meta])
    if (meta.parent / f"{reader.sequence_id}.ncore4-{CUBOIDS[1]}.zarr.itar").exists():
        raise RuntimeError(f"the store of the group {CUBOIDS[1]} exists without the cuboids {CUBOIDS[0]}")
    writer = SequenceComponentGroupsWriter.from_reader(UPath(meta.parent), reader.sequence_id, reader)
    writer.register_component_writer(CuboidsComponent.Writer, CUBOIDS[0], group_name=CUBOIDS[1]).store_observations([])
    full = SequenceComponentGroupsReader([*stores, *writer.finalize()])
    meta.write_text(json.dumps(full.get_sequence_meta().to_dict(), indent=2))
    return True


def opencv_pinhole(**kw):
    """A converter's ideal pinhole as an OpenCV pinhole with zero distortion: the same projection, in a model that
    the import writes (scripts/ncore_write.py)."""
    import ncore.data as nd
    import numpy as np
    from ncore_write import OPENCV_PINHOLE_COEFFS  # deployed next to this module (stacks/ingest_stack.py)

    return nd.OpenCVPinholeCameraModelParameters(
        **kw, **{k: np.zeros(n, np.float32) for k, n in OPENCV_PINHOLE_COEFFS.items()}
    )


def with_meta(writer, meta: dict):
    """The converter's SequenceComponentGroupsWriter with meta (the ego box) in the generic_meta_data of every store."""

    def write(*args, generic_meta_data=None, **kw):
        return writer(*args, generic_meta_data={**(generic_meta_data or {}), **meta}, **kw)

    return write


# --- the checks (docs/design/multi-sensor-ingest.md D9) ---------------------------------------------------------------
def check_videos(doc: dict, meta: Path, out: Path, front: str | None = None) -> None:
    """The check videos of a sequence that passed its read-back, into out/checks/. An error is only a warning: the
    videos help the check and never fail the sequence."""
    try:
        import dataset_ncore as D  # numpy at import: the job has it

        warnings, doc["bev_video"] = D.check_videos(meta, out, front)
    except Exception as e:  # noqa: BLE001
        warnings = [f"bev_video:{type(e).__name__}"]
    doc["warnings"] += warnings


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
        "camera_models": {s: type(loader.get_camera_sensor(s).model_parameters).__name__ for s in cams},
        "lidar_columns": {
            s: int(getattr(loader.get_lidar_sensor(s).model_parameters, "n_columns", 0) or 0) for s in lids
        },
        "finite": finite,
        "cuboids": {"observations": len(obs), "tracks": len({o.track_id for o in obs})},
        "vehicle_bbox": (reader.generic_meta_data or {}).get("vehicle-bbox"),
    }
