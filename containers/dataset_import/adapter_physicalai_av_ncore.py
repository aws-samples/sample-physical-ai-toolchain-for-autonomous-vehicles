#!/usr/bin/env python3
"""The NCore (V4) sequence of a PhysicalAI-AV clip without an NCore copy, from NCore's own converter at a pinned commit.
No NCore code is copied into the repository. Stubs replace its Hugging Face download (this import reads the Hub with
its own checks) and PyNvVideoCodec, which needs a GPU. Standard library at import (docs/design/datasets.md D2).
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import sys
import tempfile
import types
import zipfile
from pathlib import Path

import dataset_adapters as A
import dataset_origin as O
import adapter_ncore as NC  # next to this module

HERE = os.path.dirname(os.path.abspath(__file__))
# (the path at NCORE_PAI_REF, the pin of its sha256)
SOURCES = (
    ("tools/data_converter/cli.py", "NCORE_PAI_CLI_SHA256"),
    ("tools/data_converter/pai/converter.py", "NCORE_PAI_CONVERTER_SHA256"),
    ("tools/data_converter/pai/data_provider.py", "NCORE_PAI_DATA_PROVIDER_SHA256"),
    ("tools/data_converter/pai/utils.py", "NCORE_PAI_UTILS_SHA256"),
)
PINS = ("NCORE_PAI_REF", *(name for _, name in SOURCES))
PACKAGES = ("tools", "tools/data_converter", "tools/data_converter/pai")
SETTINGS = {"store_type": "itar", "component_group_profile": "separate-sensors", "store_sequence_meta": True}
LIDAR = "lidar_top_360fov"
# The statement of the changes in the licence values of a converted sequence (checks.json)
MODIFICATION = (
    "converted from the raw dataset to an NCore (V4) sequence by NVIDIA NCore's PhysicalAI-AV converter: the camera "
    "videos decoded and stored as JPEG frames, the lidar points inside the vehicle box removed, the poses relative to "
    "the first pose, the frames outside the interval of the poses left out, and the radars not converted"
)
# The raw features that the converter reads
CALIBRATION = (
    "camera_intrinsics.offline",
    "lidar_intrinsics.offline",
    "sensor_extrinsics.offline",
    "vehicle_dimensions",
)
METADATA = ("feature_presence", "data_collection")
CHUNK = "{folder}/{feature}/{feature}.chunk_{chunk:04d}.{ext}"
# Size caps (limits, not measured sizes)
MEMBER_MAX = 2 << 30  # one clip's member of a chunk zip (the lidar: about 300 MB)
CHUNK_PARQUET_MAX = 256 << 20  # a calibration parquet of about 100 clips (about 5 MB)
_CONVERTER = None


class Unfit(ValueError):
    """The clip's raw data lack a part that the converter needs: camera clips only."""


# --- the clip's raw files ---------------------------------------------------------------------------------------------
def _cut(src: Path, uuid: str, dest: Path, what: str) -> None:
    """Cut a parquet to the clip's rows. pandas stores an index clip_id as a column, and the schema metadata, which
    stays, makes it the index again."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    t = pq.read_table(src)
    if "clip_id" not in t.column_names:
        raise O.Refused(f"{what}: no clip_id")
    t = t.filter(pc.equal(t["clip_id"], uuid))
    if not t.num_rows:
        raise Unfit(f"{what} has no row of the clip")
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t, dest)


def _members(feature: str, uuid: str, camera: bool = False) -> dict:
    """{member of the feature's chunk zip: is it needed?} of one clip."""
    if not camera:
        return {f"{uuid}.{feature}.parquet": True}
    return {
        f"{uuid}.{feature}.mp4": True,
        f"{uuid}.{feature}.timestamps.parquet": True,
        f"{uuid}.{feature}.blurred_boxes.parquet": False,
    }


def fetch_raw(origin, uuid: str, chunk: int, cameras, dest: Path) -> dict:
    """The clip's raw files in the layout of NCore's download tool, under dest/<uuid>/: {"root": dest}. Unfit says
    what is missing. The radars are not read."""
    import adapter_physicalai_av as P  # its checked zip index and reads

    root = dest / uuid
    tmp = dest / "chunks"
    for feature in CALIBRATION:
        path = CHUNK.format(folder="calibration", feature=feature, chunk=chunk, ext="parquet")
        _cut(_file(origin, path, tmp), uuid, root / "calibration" / f"{feature}.parquet", path)
    for name in METADATA:
        path = f"metadata/{name}.parquet"
        _cut(_file(origin, path, tmp), uuid, root / "metadata" / f"{name}.parquet", path)
    shutil.rmtree(tmp, ignore_errors=True)
    source = {"clip_id": uuid, "repo_id": P.REPOS["raw"], "commit_sha": origin.pins["raw"]}
    (root / "metadata" / "provenance.json").write_text(json.dumps(source))  # the sequence's source_* values
    zips = [
        ("labels", "egomotion.offline", _members("egomotion.offline", uuid)),
        ("labels", "obstacle.offline", {f"{uuid}.obstacle.offline.parquet": False}),
        ("lidar", LIDAR, _members(LIDAR, uuid)),
        *(("camera", c, _members(c, uuid, camera=True)) for c in cameras),
    ]
    for folder, feature, members in zips:
        path = CHUNK.format(folder=folder, feature=feature, chunk=chunk, ext="zip")
        try:
            opened = origin.ranged("raw", path)
        except O.Missing:
            if not any(members.values()):
                continue  # no cuboids for this chunk: the converter does without them
            raise Unfit(f"no {path}") from None
        with opened as f, zipfile.ZipFile(f) as z:
            index = P._index(z, path)
            for name, needed in members.items():
                info = P._one(index, name, path)
                if info:
                    sha, n = P._extract(z, info, root / folder / name, MEMBER_MAX)
                    origin.member("raw", path, name, n, sha)
                elif needed:
                    raise Unfit(f"{path} holds no {name}")
    return {"root": str(dest)}


def _file(origin, path: str, tmp: Path) -> Path:
    """One whole file of the raw dataset, checked against the tree at the pin."""
    try:
        e = origin.entry("raw", path)
    except O.Missing:
        raise Unfit(f"no {path}") from None
    if e["size"] > CHUNK_PARQUET_MAX:
        raise O.Refused(f"{path}: more than {CHUNK_PARQUET_MAX >> 20} MiB")
    return origin.download("raw", path, tmp / Path(path).name, e)


# --- the converter ----------------------------------------------------------------------------------------------------
def pins_of(path: str = "") -> dict:
    """The converter's pins from pins.env next to this file. Refused when one has no value."""
    pins = O.read_pins(Path(path or os.path.join(HERE, "pins.env")).read_text(encoding="utf-8"))
    missing = [n for n in PINS if not pins.get(n)]
    if missing:
        raise O.Refused(f"pins.env has no {', '.join(missing)} (pins/pins.toml; a deploy of PhysicalAiAutoIngest)")
    return pins


class Decoder:
    """PyNvVideoCodec's SimpleDecoder as the converter uses it: a video's frames in order, as RGB arrays, on the CPU.
    A video that names no colour matrix is read as BT.709, the HD default."""

    def __init__(self, path: str, **_kw):
        import av

        self._box = av.open(path)
        stream = self._box.streams.video[0]
        stream.thread_type = "AUTO"
        self._frames, self._next = self._box.decode(stream), 0

    def __getitem__(self, i: int):
        if i != self._next:
            raise IndexError(f"frame {i} after frame {self._next - 1}: this decoder reads a video in order")
        try:
            frame = next(self._frames)
        except StopIteration:
            raise IndexError(f"the video ends before frame {i}") from None
        self._next += 1
        matrix = {} if int(frame.colorspace) not in (0, 2) else {"src_colorspace": "ITU709"}
        return frame.reformat(format="rgb24", **matrix).to_ndarray()


def _refuser(what: str):
    class Refuses:
        def __init__(self, *_a, **_kw):
            raise RuntimeError(f"{what} is not used in the dataset import job")

    return Refuses


def _stubs() -> dict:
    """{module name: module} of what the converter imports and this job does not have or use."""
    nvc = types.ModuleType("PyNvVideoCodec", "A CPU decoder in place of NVIDIA's GPU decoder.")
    nvc.SimpleDecoder, nvc.OutputColorType = Decoder, types.SimpleNamespace(RGB="rgb24")
    remote = "tools.data_converter.pai.pai_remote"
    out = {"PyNvVideoCodec": nvc, "tools.debug": NC._debug_stub(), remote: types.ModuleType(remote)}
    out[remote].__path__ = []
    for name, attrs in (
        ("config", {"DEFAULT_REVISION": "", "Config": _refuser("the converter's download")}),
        ("index", {"ClipIndex": _refuser("the converter's download")}),
        ("remote", {"HFRemote": _refuser("the converter's download")}),
        ("streaming", {"StreamingZipAccess": _refuser("the converter's download")}),
    ):
        mod = out[f"{remote}.{name}"] = types.ModuleType(f"{remote}.{name}")
        for k, v in attrs.items():
            setattr(mod, k, v)
    return out


def prepare(pins: dict, root: Path, get=None) -> Path:
    """The converter's package tools/ in root (a new, empty folder): each file only with the sha256 of its pin."""
    for rel, name in SOURCES:
        NC.fetch(NC.RAW_URL.format(ref=pins["NCORE_PAI_REF"], path=rel), pins[name], NC.SOURCE_MAX, root / rel, get)
    for pkg in PACKAGES:
        (root / pkg / "__init__.py").write_text("")
    return root


def _converter(pins: dict):
    """NCore's converter module, loaded once per process. A failed load fails each later clip without a second
    download."""
    global _CONVERTER
    if isinstance(_CONVERTER, Exception):
        raise RuntimeError(f"the converter did not load ({type(_CONVERTER).__name__})")
    if _CONVERTER is None:
        try:
            if "tools" in sys.modules:
                raise RuntimeError("a module named tools is loaded already")
            root = prepare(pins, Path(tempfile.mkdtemp(prefix="pai-ncore-pai-")))
            os.environ.setdefault("TQDM_DISABLE", "1")
            sys.path.insert(0, str(root))
            pkg = importlib.import_module("tools")
            if Path(pkg.__file__).parent != root / "tools":
                raise RuntimeError("the package tools is not the converter's")
            stubs = _stubs()
            sys.modules.update(stubs)
            pkg.debug = stubs["tools.debug"]
            _CONVERTER = importlib.import_module("tools.data_converter.pai.converter")
        except Exception as e:
            _CONVERTER = e
            raise
    return _CONVERTER


def convert(raw: Path, uuid: str, out: Path) -> dict:
    """Convert raw/<uuid>/ to out/pai_<uuid>/. Returns the pins and settings for checks.json."""
    pins = pins_of()
    conv = _converter(pins)
    config = conv.PaiLocalConverterConfig(
        root_dir=str(raw),
        output_dir=str(out),
        clip_id=[uuid],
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
    conv.PaiConverter(config).convert_sequence(uuid)
    return {
        "tool": "NVIDIA NCore tools/data_converter/pai",
        "ref": pins["NCORE_PAI_REF"],
        **SETTINGS,
        "video_decoder": "PyAV on the CPU",
        "radars": "not converted",
    }


def verify(read: dict, cameras) -> tuple:
    """(reasons, warnings) of a read-back: the cameras and the lidar with frames, finite poses, the lidar model (for
    NuRec's lidar recipe) and the ego box."""
    reasons, warnings = [], []
    if sorted(read["cameras"]) != sorted(cameras):
        reasons.append("read_back:camera_ids")
    if read["lidars"] != [LIDAR]:
        reasons.append("read_back:lidar_ids")
    reasons += [f"read_back:frames:{s}" for s in (*cameras, LIDAR) if not read["frames"].get(s)]
    if not (read.get("lidar_columns") or {}).get(LIDAR):
        reasons.append(f"read_back:lidar_model:{LIDAR}")
    if not read["finite"]:
        reasons.append("read_back:pose")
    if not read.get("vehicle_bbox"):
        reasons.append("read_back:vehicle_bbox")
    if not read["cuboids"]["observations"]:
        warnings.append("cuboids:none")
    return reasons, warnings


def to_ncore(raw: Path, uuid: str, cameras, front: str, out: Path, doc: dict) -> dict:
    """out/sequence/ and out/checks/checks.json of one clip (out: an empty folder). doc: the adapter's checks.json
    values. An error is a FAIL with its reason."""
    seq_id = f"pai_{uuid}"
    seq, made = Path(out) / "sequence", Path(out) / "_converted"
    doc = {
        "schema": NC.CHECKS_SCHEMA,
        "schema_version": 1,
        "verdict": "FAIL",
        "reasons": [],
        "warnings": [],
        "sequence_id": seq_id,
        "converter": {},
        "sensors": {},
        "cuboids": {},
        "files": [],
        "bev_video": None,
        **doc,
    }
    step = "convert"
    try:
        doc["converter"] = convert(raw, uuid, made)
        if not (made / seq_id / f"{seq_id}.json").is_file():
            raise RuntimeError("the converter wrote no sequence meta")
        os.replace(made / seq_id, seq)
        names = sorted(p.relative_to(seq).as_posix() for p in seq.rglob("*") if p.is_file())
        bad = [n for n in names if not A.L.payload_name_ok("sequence/" + n)]
        if bad:
            shutil.rmtree(seq)
            doc["reasons"] += [f"store_name:{n[:100]}" for n in bad]
        else:
            step = "read_back"
            read = NC.read_back(seq / f"{seq_id}.json")
            reasons, warnings = verify(read, cameras)
            doc["reasons"] += reasons
            doc["warnings"] += warnings
            doc.update(sensors=read["frames"], cuboids=read["cuboids"], files=[f"sequence/{n}" for n in names])
            if not reasons:
                NC.check_videos(doc, seq / f"{seq_id}.json", Path(out), front)
    except Exception as e:  # noqa: BLE001  any error of upstream code fails this clip only, with its reason
        doc["reasons"].append(f"{step}:{type(e).__name__}")
        print(f"warning: {uuid}: the NCore {step} failed: {str(e)[:300]}", file=sys.stderr)
    finally:
        shutil.rmtree(made, ignore_errors=True)
    doc["verdict"] = "FAIL" if doc["reasons"] else "PASS"
    (Path(out) / "checks").mkdir(parents=True, exist_ok=True)
    (Path(out) / "checks" / "checks.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return {"verdict": doc["verdict"], "reasons": doc["reasons"]}
