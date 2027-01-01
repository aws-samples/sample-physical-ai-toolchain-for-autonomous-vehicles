#!/usr/bin/env python3
"""dataset_adapters.py: the adapter interface of the dataset import, its registry and the drive ID rule
(docs/design/datasets.md D2).

An adapter knows one public dataset: its origin (staged by the operator in the provider's layout, or fetched by the
repository from a pinned upstream; dataset_origin.py), which scenes are in it, how to get one shard of scenes into a
local folder, and which camera streams (and, optionally, which NCore (V4) sequence) a scene gives. The rest is
shared: the source and licence record checks, the drive records, the clip writer (dataset_clips.py), the run records
and the copies are the job's (dataset_import.py).

- An adapter is the module containers/dataset_import/adapter_<source>.py with a module-level ADAPTER (an instance of a
  subclass of Adapter), and its line in ADAPTERS. get(source) loads it by path from this folder. The module takes the
  interface with `import dataset_adapters`: while get() loads it, that name is this module, also when a launcher
  loaded this file by path under another name (else ADAPTER would subclass another copy of Adapter).
- The module imports only the standard library at module level: the operator's plan and staging
  (bin/data_import.py, bin/data_stage.py) load it with python3 -I. numpy, PIL and ncore are imported inside the
  methods that the job runs (Fargate, pins/pip/dataset-import; --ncore adds the ncore-torch and ingest-ncore sets).
- It never runs code that came with a download, and it reads each file with a type check (a JPEG or PNG through PIL
  with formats=["JPEG"] or ["PNG"], an .npy with allow_pickle=False, JSON with a size limit). In the job its paths come from the
  dataset's own index files or the plan's scene IDs, never from a listing, and stay inside its work folder.
- A fetched origin can pin its release, not each scene: a release time (an upstream that keeps every object
  version), or a release index (index: pins/datasets/<source>.json, the sha256 of each scene's manifest; the role
  index of origin_pins is the index's sha256). revision() gives the origin revision of a run of some scenes: the
  release pins and the pins of those scenes only, so that no record carries the whole index.
- A fetched origin on the Hugging Face Hub (upstream hf://datasets/<repo>) names a repository for each pin (repos);
  an origin too large to list gives scene_pattern, so that the plan takes any scene ID of that form (scene_problem()
  names one that the origin does not hold, and the plan refuses it), and withdrawn names the scenes that the provider
  removed (the plan refuses them).
- A fetched origin that only a host in the VPC reaches can make its own pins in the job (pin() and pinnable; the pin
  mode of D13): the job writes the pins.toml lines to its run folder, and the operator adds them to pins/.
- drive_id(source, scene) is the D2 rule: <source>-<scene ID in lower case> when that fits a drive ID, else
  <source>-<the first 12 hex of the sha256 of the scene ID>. The sidecars keep the dataset's own scene ID.
- profile is what the source holds, in the vocabulary of stacks/modalities.py (D10): only the facts of the provider's
  documented format; a field that it leaves out is unknown. get() refuses a profile that breaks the vocabulary.
- A map is never discarded (D11): maps() gives a scene's map, the source's own files unchanged and, where the adapter
  can convert them, an OpenDRIVE map in the scene frame (dataset_maps.py writes and checks them). get() refuses an
  adapter whose profile states a native map and that does not implement maps(); the job refuses a scene of such a
  source for which maps() gives no native file.

Standard library only (Python 3.9 syntax). It loads stacks/layout.py and stacks/modalities.py by path, from this folder
(the job's /tmp) or the checkout.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import NamedTuple, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
# The input forms of D2 (frames and mp4 are built)
FORMS = ("frames", "mp4", "ncore")
# fetched: the job checks each file of a pinned upstream against its pin. staged: the operator's copy at
# raw/source=<source>/origin/, with no pin (run.json lists each file read).
ORIGINS = ("fetched", "staged")
# The most pins of one shard's origin revision that the plan check takes: origin_pins and, with a release index, one
# for each scene
REVISION_MAX = 16
# source ID -> adapter module (stacks/ingest_stack.py ships each one to the job)
ADAPTERS: dict = {
    "zod": "adapter_zod.py",
    "boreas": "adapter_boreas.py",
    "physicalai-av": "adapter_physicalai_av.py",
    "tartan": "adapter_tartan.py",
    "nuscenes": "adapter_nuscenes.py",
    "argoverse2": "adapter_argoverse2.py",
    "truckscenes": "adapter_truckscenes.py",
}
_LOADED: dict = {}


def _stacks(name: str):
    """stacks/<name> by path: next to this file (the job's /tmp), else in the checkout."""
    for p in (os.path.join(HERE, name), os.path.join(HERE, "..", "..", "stacks", name)):
        if os.path.isfile(p):
            spec = importlib.util.spec_from_file_location(f"_pai_{name[:-3]}_dataset", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError(name)


L = _stacks("layout.py")
M = _stacks("modalities.py")


class NoAdapter(Exception):
    """A source without a registered adapter: nothing is imported."""


class Scene(NamedTuple):
    """One scene of a dataset: one drive of its source."""

    id: str  # the dataset's own scene or sequence ID (drive_id() makes the key)
    bytes: Optional[int] = None  # its bytes in the origin, if the dataset says (the plan's estimate)


class Frame(NamedTuple):
    """One image of a camera."""

    t_ns: int  # nanoseconds after the scene's time base
    path: str  # a local JPEG or PNG file in the work folder


class Camera(NamedTuple):
    """One camera stream of a scene: an image sequence (form frames) or a video (form mp4)."""

    frames: tuple = ()  # in time order; the clip writer keeps their own times
    video: str = ""  # or a local .mp4 file
    t0_ns: int = 0  # the video's first frame after the time base (video only)


class Fetched(NamedTuple):
    """One scene in the work folder, after every origin read of its shard passed its pin."""

    scene: Scene
    dir: str
    time_base_ns: Optional[int]  # the scene's time base: UTC nanoseconds after the epoch (None: unknown)
    meta: dict = {}  # values for the sidecars' origin: no exact time, no position (identifying data)


class SceneMap(NamedTuple):
    """The map of one scene (D11), every file a regular file in the job's work folder."""

    # (name, local path) of each of the source's own map files, kept byte for byte at native/<name>. name: a data path
    # of stacks/layout.py
    native: tuple = ()
    # An OpenDRIVE map.xodr in the frame of the NCore sequence's rig poses (NuRec keeps it as the USDZ's world frame),
    # or "" where no conversion is possible (docs/nurec-alpasim-extras.md)
    xodr: str = ""
    # With xodr: those rig poses in the form of the USDZ's rig_trajectories.json. The map check matches the map to them.
    rig: dict = {}


class Adapter:
    """The interface. A subclass sets the class values and implements scenes, fetch and streams; to_ncore and maps
    are optional (maps is not when the profile states a native map)."""

    source = ""  # catalog/sources/<source>.json
    form = "frames"  # one of FORMS
    origin = "staged"  # one of ORIGINS
    # staged: the layout that raw/source=<source>/origin/ must hold, as the plan and pai data stage state it
    layout = ""
    # fetched: role -> its pin in pins/. upstream: the origin's URI for the records (hf://datasets/<repo>: the Hub,
    # with repos: role -> repository)
    origin_pins: dict = {}
    upstream = ""
    repos: dict = {}
    # fetched: a release index pins/datasets/<source>.json that pins each scene; origin_pins then has the role index,
    # its sha256
    index = ""
    # A regex of scene IDs, for an origin too large to list: --scenes and --manifest take any ID of that form
    scene_pattern = ""
    # Scene IDs that the provider withdrew (its licence asks for the updated version): the plan refuses them
    withdrawn: frozenset = frozenset()
    cameras: tuple = ()  # the <camera> of the clip keys, the front one first
    shard_scenes = 10  # scenes per array child: an origin that only streams whole (a tar.gz) wants large shards
    ncore = False
    # True when to_ncore takes each camera from meta["videos"]. Else --ncore is refused on the raw/ route with
    # -c anonymise=true: the sequence would hold frames that EgoBlur never saw
    ncore_blurred = False
    # The pip set (pins/pip/<set>) that to_ncore needs beside the NCore job's sets, "" for none
    # (stacks/ingest_stack.py DATASET_IMPORT_NCORE_SETS)
    ncore_pip = ""
    # How the import changes the material (CC BY-SA's statement of the changes). The clip writer adds the windows
    modification = "re-encoded to MP4 (H.264)"
    # stacks/modalities.py DECLARED: only the facts of the provider's documented format
    profile: dict = {}

    def scenes(self, origin) -> tuple:
        """The operator's side (the plans of pai data import and pai data stage, python3 -I): ([Scene], [problem
        lines]) of the origin, read without running code from it. staged: origin is a dataset_origin.Listing of the
        staged origin (names and sizes; the operator's credentials never read the payload): the scenes in it, and each
        thing that is missing or wrong against layout. fetched: origin is a dataset_origin.Pinned with the pin values:
        the scenes of the pinned upstream."""
        raise NotImplementedError

    def fetch(self, origin, scenes: list, work: Path) -> list:
        """The job's side: the Fetched value of each scene of one shard, in a folder of work (a new, empty folder).
        origin: dataset_origin.Staged (open(path) and download(path, dest) read one staged file) or
        dataset_origin.Pinned (verify(uri, body, sha256, size) checks one upstream file against its pinned values),
        the only ways to the origin's bytes. Return only after every read of the shard: the job writes nothing before.
        A scene that the origin does not hold is left out of the result (the job records it as failed); a file that a
        scene lacks can also fail that scene in streams()."""
        raise NotImplementedError

    # The scene IDs that the pin mode takes (D13)
    pinnable: tuple = ()

    def pin(self, origin, scenes: list, work: Path) -> dict:
        """Optional, the pin mode (pai data import <source> --pin; D13), for a fetched origin whose pins only a host in
        the VPC can make: {"lines": the pins.toml lines of the scenes (their sha256 values and a comment line each),
        "failed": {scene ID: why}}. origin: dataset_origin.Pinned with the pins that are not scene pins; it reads every
        file that a pin covers, so that a pin that the import cannot check fails here. The job writes the lines to
        pins.txt of its run folder and nothing else."""
        raise NotImplementedError

    def shard_bytes(self, origin) -> Optional[int]:
        """Optional: the bytes of the origin that each shard reads whatever its scenes (an origin that streams whole,
        one archive), read as scenes() reads the origin; None: the plan sums the scenes' own bytes."""
        return None

    def revision(self, origin, scene_ids) -> dict:
        """The origin revision of a run of these scenes (plan.json, run.json, each sidecar): the release pins and the
        pins of these scenes only. Default: the origin's pins."""
        return dict(origin.revision)

    def plan_lines(self, origin, scene_ids: list) -> list:
        """Optional lines of the plan about the chosen scenes (which of them have an NCore copy or a map at the pin),
        read as scenes() reads the origin."""
        return []

    def scene_problem(self, origin, scene_id: str) -> str:
        """Optional, with scene_pattern: why the origin does not hold a scene ID of that form, read as scenes() reads
        the origin ("": it holds it); the plan refuses such a scene. Default: ""."""
        return ""

    def streams(self, fetched: Fetched, cameras: list) -> dict:
        """{camera ID: Camera} of the cameras (a subset of self.cameras) that the scene has. The job calls it before it
        writes anything of the scene: a ValueError (a frame that fails its type check) refuses that scene only."""
        raise NotImplementedError

    def to_ncore(self, fetched: Fetched, out_dir: Path, meta: dict) -> Optional[dict]:
        """With ncore: one NCore (V4) sequence of the scene in out_dir (an empty folder): dataset_ncore.write puts it
        through scripts/ncore_write.py write_sequence into sequence/ and runs the checks after conversion into checks/
        (docs/design/multi-sensor-ingest.md D8, D9), or NCore's own converter of the dataset writes sequence/ with that
        converter's sequence ID, and the adapter writes checks/checks.json. meta: the job's values, {"run": the run ID,
        "drive": the drive ID, "licence": the licence values of the sidecars (the sequence and its checks carry them),
        "camera_source": origin (the scene's own frames) or anonymised (the raw/ route with -c anonymise=true),
        "videos": {camera: the local copy of its blurred video} with anonymised, "origin": the fetch's origin, the only
        way to more files of the origin}. The job copies every file of out_dir, keeping its relative path, to
        ncore/source=<source>/drive_id=<id>/run_id=<run>/ of the artifacts bucket, checks/checks.json last. Returns
        {"verdict": "PASS"|"FAIL", "reasons": [...], "measured": the drive's facts of the conversion (optional;
        stacks/modalities.py MEASURED)} for run.json, or None when it writes nothing."""
        return None

    def measure(self, fetched: Fetched) -> dict:
        """The drive's measured facts that its camera streams do not give (stacks/modalities.py MEASURED: distance_m,
        ego_pose, trajectory, actors), read from the fetched folder after streams(); {} when the adapter measures
        none. The job's own facts (windows, cameras, map) win over a key of the same name."""
        return {}

    def maps(self, fetched: Fetched, out_dir: Path) -> Optional[SceneMap]:
        """The scene's map (D11), or None when the scene has none: the source's own map files of the scene (in the
        fetched folder, read through the origin like every other file) and, where the adapter can convert them, a
        map.xodr that it writes into out_dir (an empty folder). The job calls it before it writes anything of the scene:
        a ValueError refuses that scene only. The job keeps every native file unchanged and checks the map.xodr
        against the rig poses (dataset_maps.py)."""
        return None


def register(adapter: Adapter) -> None:
    """Puts an adapter instance into the registry (the tests, and an adapter module's own import)."""
    _LOADED[adapter.source] = adapter


def _as_imported():
    """This module as `import dataset_adapters` gives it to an adapter: itself when the job or a test imported it under
    that name, else a module that holds the same objects (bin/data_stage.py and bin/data_import.py load this file by
    path under another name)."""
    mod = sys.modules.get(__name__)
    if mod is None or mod.__dict__ is not globals():
        mod = types.ModuleType("dataset_adapters", __doc__)
        mod.__dict__.update({k: v for k, v in globals().items() if not k.startswith("__")})
    return mod


def get(source: str) -> Adapter:
    """The adapter of a source, loaded once by path from this folder. NoAdapter without one."""
    if source in _LOADED:
        return _LOADED[source]
    name = ADAPTERS.get(source)
    path = os.path.join(HERE, name) if name else ""
    if not name or not os.path.isfile(path):
        raise NoAdapter(f"{source}: no dataset adapter (containers/dataset_import/dataset_adapters.py ADAPTERS)")
    spec = importlib.util.spec_from_file_location(f"_pai_adapter_{source.replace('-', '_')}", path)
    mod = importlib.util.module_from_spec(spec)
    before = sys.modules.get("dataset_adapters")
    sys.modules["dataset_adapters"] = _as_imported()
    try:
        spec.loader.exec_module(mod)
    finally:
        if before is None:
            sys.modules.pop("dataset_adapters", None)
        else:
            sys.modules["dataset_adapters"] = before
    adapter = getattr(mod, "ADAPTER", None)
    if (
        not isinstance(adapter, Adapter)
        or adapter.source != source
        or adapter.form not in FORMS
        or adapter.origin not in ORIGINS
        or not adapter.cameras
        or not (adapter.layout if adapter.origin == "staged" else adapter.origin_pins and adapter.upstream)
        or (adapter.upstream.startswith("hf://") and set(adapter.repos) != set(adapter.origin_pins))
        or (adapter.index and "index" not in adapter.origin_pins)
    ):
        raise NoAdapter(
            f"{name}: ADAPTER is no Adapter of {source} with a form, an origin (staged: its layout; "
            "fetched: its pins and upstream, on the Hub a repository for each pin, with a release index the pin "
            "of the role index) and its cameras"
        )
    pins = len(adapter.origin_pins) + (adapter.shard_scenes if adapter.index else 0)
    if pins > REVISION_MAX:
        raise NoAdapter(
            f"{name}: the origin revision of a shard has {pins} pins (origin_pins"
            + (", and one for each of shard_scenes with a release index" if adapter.index else "")
            + f"), more than the {REVISION_MAX} that the plan takes: every plan of it would be refused"
        )
    errors = M.declared_errors(adapter.profile)
    if errors:
        raise NoAdapter(f"{name}: its profile breaks the vocabulary of stacks/modalities.py: {'; '.join(errors[:3])}")
    if declares_map(adapter) and not writes_maps(adapter):
        raise NoAdapter(
            f"{name}: its profile states a native map and it has no maps(): a map is never discarded "
            "(docs/design/datasets.md D11)"
        )
    _LOADED[source] = adapter
    return adapter


def writes_maps(adapter: Adapter) -> bool:
    """True if the adapter implements maps() (its scenes' maps go to maps/ of the artifacts bucket)."""
    return type(adapter).maps is not Adapter.maps


def writes_pins(adapter: Adapter) -> bool:
    """True if the adapter implements pin() (the pin mode, D13)."""
    return type(adapter).pin is not Adapter.pin and bool(adapter.pinnable)


def declares_map(adapter: Adapter) -> bool:
    """True if the adapter's profile states that its source holds a native map."""
    section = adapter.profile.get("map") if isinstance(adapter.profile, dict) else None
    return isinstance(section, dict) and section.get("native") is True


def profile_of(adapter: Adapter) -> dict:
    """The source's declared profile (every field, unknown where the adapter states nothing) and what the import makes
    of it: camera clips, and NCore (V4) sequences when the adapter writes them."""
    return {
        "schema": M.SCHEMA,
        "schema_version": M.SCHEMA_VERSION,
        "declared": M.declared(adapter.profile),
        "derives": {"camera_clips": True, "ncore_v4": bool(adapter.ncore)},
    }


def drive_id(source: str, scene_id: str) -> str:
    """The D2 rule: <source>-<scene ID in lower case> if that is a drive ID of stacks/layout.py, else
    <source>-<sha256 of the scene ID, 12 hex>. The source prefix keeps the IDs of two datasets apart (a drive record's
    key has no source)."""
    if not L.SOURCE_RE.fullmatch(source or ""):
        raise ValueError(f"source={str(source)[:40]!r}: not a source ID")
    if not isinstance(scene_id, str) or not scene_id:
        raise ValueError("a scene ID is text")
    own = f"{source}-{scene_id.lower()}"
    if L.DRIVE_ID_RE.fullmatch(own) and not L.vin_like(own):
        return own
    return f"{source}-{hashlib.sha256(scene_id.encode('utf-8')).hexdigest()[:12]}"


def cameras_of(adapter: Adapter, spec: str) -> list:
    """--cameras: front (the adapter's first camera; the default), all, or camera IDs separated by commas. ValueError
    for a camera that the adapter does not have."""
    spec = (spec or "front").strip()
    if spec == "front":
        return [adapter.cameras[0]]
    if spec == "all":
        return list(adapter.cameras)
    want = [c.strip() for c in spec.split(",") if c.strip()]
    bad = [c for c in want if c not in adapter.cameras]
    if bad or not want:
        raise ValueError(f"--cameras {spec[:80]!r}: front, all, or of {', '.join(adapter.cameras)}")
    return list(dict.fromkeys(want))
