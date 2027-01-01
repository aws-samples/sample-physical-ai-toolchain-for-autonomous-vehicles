#!/usr/bin/env python3
"""The NCore (V4) sequence of an Argoverse 2 log: NVIDIA NCore's own converter at the pinned commit, run as plain
Python, then the checks after the conversion. Its files are fetched and checked against their pins: no NCore code is
copied into the repository. Standard library at import (docs/design/datasets.md D2).
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import dataset_adapters as A
import dataset_origin as O
import adapter_ncore as NC  # next to this module

HERE = os.path.dirname(os.path.abspath(__file__))
# (the path in github.com/NVIDIA/ncore at NCORE_AV2_REF, the pin of its sha256)
SOURCES = (
    ("tools/data_converter/cli.py", "NCORE_AV2_CLI_SHA256"),
    ("tools/data_converter/structured_lidar_model.py", "NCORE_AV2_LIDAR_MODEL_SHA256"),
    ("tools/data_converter/argoverse2/converter.py", "NCORE_AV2_CONVERTER_SHA256"),
    ("tools/data_converter/argoverse2/utils.py", "NCORE_AV2_UTILS_SHA256"),
)
PINS = ("NCORE_AV2_REF", *(name for _, name in SOURCES))
PACKAGES = ("tools", "tools/data_converter", "tools/data_converter/argoverse2")
SOURCE_MAX = 1 << 20  # one converter file (each is under 100 KB)
SETTINGS = {
    "store_type": "itar",
    "component_group_profile": "separate-sensors",
    "lidar_model_source": "empirical",
    "store_sequence_meta": True,
}
# The converter's default VLP-32C model has 4 x 1808 = 7232 columns, over NC.NUREC_LIDAR_COLUMNS_MAX
LIDAR_MODEL_RESOLUTION = 2
# A Ford Fusion Hybrid from its public specifications (the provider gives no box): 4.87 x 1.85 x 1.48 m, the rear end
# 1.07 m behind the rear axle. Rig frame: x forward, y left, z up, origin at the rear axle centre 0.33 m over the
# ground (the tyre radius), so the box spans z -0.33 to the roof. NuRec writes it as AlpaSim's ego box (rig_bbox).
VEHICLE_BBOX = {"centroid": [1.365, 0.0, 0.41], "dim": [4.87, 1.85, 1.48], "rot": [0.0, 0.0, 0.0]}
CHECKS_SCHEMA = NC.CHECKS_SCHEMA
_CONVERTER = None


def pins_of(path: str = "") -> dict:
    """The converter's pins from pins.env next to this file. Refused when one has no value."""
    pins = O.read_pins(Path(path or os.path.join(HERE, "pins.env")).read_text(encoding="utf-8"))
    missing = [n for n in PINS if not pins.get(n)]
    if missing:
        raise O.Refused(f"pins.env has no {', '.join(missing)} (pins/pins.toml; a deploy of PhysicalAiAutoIngest)")
    return pins


def prepare(pins: dict, root: Path, get=None) -> Path:
    """The converter's package tools/ in root (a new, empty folder): each file only with the sha256 of its pin."""
    for rel, name in SOURCES:
        NC.fetch(NC.RAW_URL.format(ref=pins["NCORE_AV2_REF"], path=rel), pins[name], SOURCE_MAX, root / rel, get)
    for pkg in PACKAGES:
        (root / pkg / "__init__.py").write_text("")
    return root


def _converter(pins: dict):
    """NCore's converter module, loaded once per process. A failed load fails each later log without a second
    download."""
    global _CONVERTER
    if isinstance(_CONVERTER, Exception):
        raise RuntimeError(f"the converter did not load ({type(_CONVERTER).__name__})")
    if _CONVERTER is None:
        try:
            if "tools" in sys.modules:
                raise RuntimeError("a module named tools is loaded already")
            root = prepare(pins, Path(tempfile.mkdtemp(prefix="pai-ncore-av2-")))
            os.environ.setdefault("TQDM_DISABLE", "1")
            sys.path.insert(0, str(root))
            pkg = importlib.import_module("tools")
            if Path(pkg.__file__).parent != root / "tools":
                raise RuntimeError("the package tools is not the converter's")
            sys.modules["tools.debug"] = pkg.debug = NC._debug_stub()
            conv = importlib.import_module("tools.data_converter.argoverse2.converter")
            derive = getattr(conv, "derive_vlp32c_geometry", None)
            if not callable(derive) or "resolution_factor" not in inspect.signature(derive).parameters:
                raise RuntimeError("the converter has no derive_vlp32c_geometry(resolution_factor)")
            conv.derive_vlp32c_geometry = _at_resolution(conv.derive_vlp32c_geometry)
            # The name that the converter's module imports: the sequence meta also holds the ego box
            conv.SequenceComponentGroupsWriter = NC.with_meta(
                conv.SequenceComponentGroupsWriter, {"vehicle-bbox": VEHICLE_BBOX}
            )
            utils = importlib.import_module("tools.data_converter.argoverse2.utils")
            if not hasattr(utils, "IdealPinholeCameraModelParameters"):
                raise RuntimeError("the converter's utils have no IdealPinholeCameraModelParameters")
            # A zero-distortion OpenCV pinhole: the same projection of the provider's undistorted images
            # (read_intrinsics calls the name that its module imports)
            utils.IdealPinholeCameraModelParameters = NC.opencv_pinhole
        except Exception as e:
            _CONVERTER = e
            raise
        _CONVERTER = conv
    return _CONVERTER


def _at_resolution(derive):
    """derive_vlp32c_geometry at LIDAR_MODEL_RESOLUTION (the converter calls it with its default)."""

    def derive_at(*args, **kw):
        kw["resolution_factor"] = LIDAR_MODEL_RESOLUTION
        return derive(*args, **kw)

    return derive_at


def convert(root: Path, split: str, log: str, out: Path) -> dict:
    """Convert root/<split>/<log>/ to out/<log>/. Returns the pins and settings for checks.json."""
    pins = pins_of()
    conv = _converter(pins)
    config = conv.Argoverse2Converter4Config(
        root_dir=str(root),
        output_dir=str(out),
        split=split,
        log_id=log,
        no_cameras=False,
        camera_ids=None,
        no_lidars=False,
        lidar_ids=None,
        no_radars=True,
        radar_ids=None,
        verbose=False,
        debug=False,
        debug_port=0,
        **SETTINGS,
    )
    conv.Argoverse2Converter4(config).convert_sequence(log)
    for meta in sorted(Path(out).glob("*/*.json")):
        NC.default_cuboids(meta)  # a log without annotations gets the empty group too
    return {
        "tool": "NVIDIA NCore tools/data_converter/argoverse2",
        "ref": pins["NCORE_AV2_REF"],
        **SETTINGS,
        "lidar_model_resolution": LIDAR_MODEL_RESOLUTION,
        "camera_model": "opencv_pinhole",
    }


def read_back(meta: Path) -> dict:
    """The sequence as nvidia-ncore reads it (adapter_ncore.read_back)."""
    return NC.read_back(meta)


def verify(read: dict, log: dict) -> tuple:
    """(reasons, warnings) of a read-back against log ({"cameras", "lidars": {id: frame count}, "cuboids"}): every
    frame, camera and lidar models that NuRec takes, finite poses and the ego box."""
    reasons, warnings = [], []
    if sorted(read["cameras"]) != sorted(log["cameras"]):
        reasons.append("read_back:camera_ids")
    if sorted(read["lidars"]) != sorted(log["lidars"]):
        reasons.append("read_back:lidar_ids")
    want = {**log["cameras"], **log["lidars"]}
    reasons += [f"read_back:frames:{s}" for s, n in want.items() if read["frames"].get(s) != n]
    models = read["camera_models"]
    reasons += [f"read_back:camera_model:{c}" for c in sorted(models) if models[c] == NC.NUREC_REFUSED_CAMERA_MODEL]
    columns = read.get("lidar_columns") or {}
    for lid in sorted(read["lidars"]):
        if not columns.get(lid):
            reasons.append(f"read_back:lidar_model:{lid}")  # a unit without returns in the first sweep gets none
        elif columns[lid] > NC.NUREC_LIDAR_COLUMNS_MAX:
            reasons.append(f"read_back:lidar_columns:{lid}")
    if not read["finite"]:
        reasons.append("read_back:pose")
    if not read.get("vehicle_bbox"):
        reasons.append("read_back:vehicle_bbox")  # the import requires the ego box
    if log.get("cuboids") and not read["cuboids"]["observations"]:
        warnings.append("cuboids:none_of_the_annotations")
    return reasons, warnings


def checks_doc(drive: str, log: str, run, licence: dict) -> dict:
    """checks.json before the conversion. licence: the outputs' values, with the statement of the changes."""
    return {
        "schema": CHECKS_SCHEMA,
        "schema_version": 1,
        "verdict": "FAIL",
        "reasons": [],
        "warnings": [],
        "drive": drive,
        "sequence_id": log,
        "run": run,
        "recording": {},
        "converter": {},
        "sensors": {},
        "cuboids": {},
        "files": [],
        "bev_video": None,
        "licence": licence,
    }


def finish(out: Path, doc: dict, reasons=()) -> dict:
    """checks/checks.json with the verdict (FAIL with a reason); returns {"verdict", "reasons"}."""
    doc["reasons"] += [r for r in reasons if r not in doc["reasons"]]
    doc["verdict"] = "FAIL" if doc["reasons"] else "PASS"
    (Path(out) / "checks").mkdir(parents=True, exist_ok=True)
    (Path(out) / "checks" / "checks.json").write_text(json.dumps(doc, indent=1, sort_keys=True))
    return {"verdict": doc["verdict"], "reasons": doc["reasons"]}


def convert_and_check(root: Path, split: str, log: str, sensors: dict, out: Path, doc: dict) -> dict:
    """out/sequence/ and out/checks/checks.json of one log (out: an empty folder). A file that is not a payload name
    removes the sequence. An error is a FAIL with its reason (docs/design/multi-sensor-ingest.md D9)."""
    seq, made = Path(out) / "sequence", Path(out) / "_converted"
    step = "convert"
    try:
        doc["converter"] = convert(root, split, log, made)
        if not (made / log / f"{log}.json").is_file():
            raise RuntimeError("the converter wrote no sequence meta")
        os.replace(made / log, seq)
        names = sorted(p.relative_to(seq).as_posix() for p in seq.rglob("*") if p.is_file())
        bad = [n for n in names if not A.L.payload_name_ok("sequence/" + n)]
        if bad:
            shutil.rmtree(seq)
            doc["reasons"] += [f"store_name:{n[:100]}" for n in bad]
        else:
            step = "read_back"
            read = read_back(seq / f"{log}.json")
            reasons, warnings = verify(read, sensors)
            doc["reasons"] += reasons
            doc["warnings"] += warnings
            doc.update(sensors=read["frames"], cuboids=read["cuboids"])
            doc["files"] = [f"sequence/{n}" for n in names]
            if not reasons:
                # ring_front_center (the adapter's front camera), not the more forward-looking grey stereo_front_left
                NC.check_videos(doc, seq / f"{log}.json", out, next(iter(sensors["cameras"]), None))
    except Exception as e:  # noqa: BLE001  any error of upstream code fails this log only, with its reason
        doc["reasons"].append(f"{step}:{type(e).__name__}")
        print(f"warning: {log}: the NCore {step} failed: {str(e)[:300]}", file=sys.stderr)
    finally:
        shutil.rmtree(made, ignore_errors=True)
    return finish(out, doc)
