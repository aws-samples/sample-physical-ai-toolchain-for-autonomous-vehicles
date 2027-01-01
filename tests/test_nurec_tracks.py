"""scripts/nurec_tracks.py: auto-label tracks into NuRec scenes, and a label set's boxes into a scaled sequence
(docs/design/external-labelling.md D8)."""

import ast
import hashlib
import io
import json
import re
import sys
import tarfile

import pytest
from click.testing import CliRunner

from aws_fakes import sample_aws
from helpers import ROOT, load_module, run_bash
from pipeline_cli import cli
from pipeline_cli.core import aws as core_aws, repo

NT = load_module("nurec_tracks", ROOT / "scripts/nurec_tracks.py")
RUN = repo.layout().new_run_id(ms=1793354400000, rnd=7)


def _obs(track: str, cls: str, ts: int = 1_000_000) -> dict:
    return {
        "track_id": track,
        "class_id": cls,
        "timestamp_us": ts,
        "reference_frame_id": "rig",
        "reference_frame_timestamp_us": ts,
        "bbox3": {"centroid": [1, 2, 0], "dim": [4, 2, 1.5], "rot": [0, 0, 0]},
        "source": "AUTOLABEL",
        "source_version": "centerpoint",
    }


def test_the_class_map_keeps_exact_strings_and_counts_the_unmatched():
    classes = NT.load_classes()
    obs = [
        _obs("a", "Car"),
        _obs("a", "Car", 1_100_000),
        _obs("b", "car"),
        _obs("c", "automobile"),
        _obs("d", "person"),
        _obs("e", "PERSON"),
        _obs("f", "barrier"),
    ]
    new = NT.relabel(obs, classes, RUN)
    assert [o["class_id"] for o in new] == ["Car", "Car", "automobile", "automobile", "person", "PERSON", "barrier"]
    assert {(o["source"], o["source_version"]) for o in new} == {("AUTOLABEL", RUN)}
    c = NT.counts(NT.tracks_of(obs), len(obs), classes)
    assert NT.counts_line(c) == (
        "observations=7 tracks=6 by_class=Car:1,automobile:2,person:1 unmatched=2 unmatched_classes=PERSON:1,barrier:1"
    ), c
    # the auto-labeller's DEFAULT_CLASS_MAP names only layer classes
    tree = ast.parse((ROOT / "scripts/autolabel/cuboid_tracks.py").read_text())
    default = next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "DEFAULT_CLASS_MAP"
    )
    assert {v for v in default.values() if v} <= classes["known"], default


def test_the_plan_refuses_an_auto_label_run_of_another_sequence(monkeypatch, cli_calls):
    fake = sample_aws()
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: fake)
    seq, other = "s3://gpu-bucket/datasets/ncore/drive-a/", "s3://gpu-bucket/datasets/ncore/drive-b/"
    run_doc = {
        "stage": "autolabel",
        "run_id": RUN,
        "status": "SUCCEEDED",
        "inputs": [{"uri": seq, "name": "ncore"}, {"uri": "s3://gpu-bucket/datasets/m.pth", "name": "checkpoint"}],
    }
    base = repo.layout().run_prefix("autolabel", RUN, "artifacts")
    fake.s3["gpu"].objects.update(
        {
            base + "run.json": json.dumps(run_doc).encode(),
            base + "tracks.json": json.dumps(
                {
                    "tracks": [
                        {"track_id": "al-000001", "class_id": "automobile", "n_observations": 30},
                        {"track_id": "al-000002", "class_id": "person", "n_observations": 12},
                        {"track_id": "al-000003", "class_id": "barrier", "n_observations": 5},
                    ]
                }
            ).encode(),
        }
    )

    def plan(dataset: str):
        return CliRunner().invoke(
            cli.root,
            [
                "launch",
                "nurec",
                "--dataset-s3",
                dataset,
                "--autolabel-run",
                f"autolabel/{RUN}",
                "--region",
                "us-east-2",
            ],
        )

    r = plan(other)
    assert r.exit_code != 0 and "another sequence" in r.output and cli_calls == [], r.output
    r = plan(seq)
    assert r.exit_code == 0 and cli_calls[-1]["options"]["AUTOLABEL_RUN"] == RUN, r.output
    assert (
        f"tracks     autolabel/{RUN}: 47 observations, 3 tracks; classes automobile 1, person 1; unmatched 1 "
        "(barrier 1)"
    ) in r.output, r.output
    # a sha256 that both runs record decides: a copy of the same bytes is the same sequence
    sha = "a" * 64
    assert NT.same_sequence({**run_doc, "inputs": [{"uri": other, "name": "ncore", "sha256": sha}]}, seq, sha) is None
    assert "another sequence" in NT.same_sequence(
        {**run_doc, "inputs": [{"uri": seq, "name": "ncore", "sha256": "b" * 64}]}, seq, sha
    )


# The NCore SDK parts that merge calls (the SDK runs on the GPU host). An itar store is a tar of zarr keys, each
# written once.
_SDK = {
    "ncore/__init__.py": "",
    "ncore/impl/__init__.py": "",
    "ncore/impl/data/__init__.py": "",
    "ncore/data/__init__.py": """
class CuboidTrackObservation:
    def __init__(self, d):
        self.d = d
    @classmethod
    def from_dict(cls, d):
        assert set(d["bbox3"]) == {"centroid", "dim", "rot"}
        assert d["source"] in ("AUTOLABEL", "EXTERNAL", "GT_SYNTHETIC", "GT_ANNOTATION")  # NCore's LabelSource
        return cls(dict(d))
    def to_dict(self):
        return dict(self.d)
""",
    "ncore/impl/data/stores.py": """
import io, tarfile
class IndexedTarStore:
    def __init__(self, path, mode="r"):
        self.mode, self.t = mode, tarfile.open(path, mode + ":")
        self.k = {} if mode == "w" else {m.name: self.t.extractfile(m).read() for m in self.t}
    def __iter__(self):
        return iter(list(self.k))
    def __getitem__(self, key):
        return self.k[key]
    def __setitem__(self, key, value):
        assert self.mode == "w" and key not in self.k
        self.k[key] = value
        info = tarfile.TarInfo(key)
        info.size = len(value)
        self.t.addfile(info, io.BytesIO(value))
    def close(self):
        self.t.close()
def consolidate_compressed_metadata(store):
    store[".zmetadata.cbor.xz"] = b"consolidated"
""",
    "ncore/data/v4/__init__.py": """
import json, tarfile
from pathlib import Path
class CuboidsComponent:
    class Reader:
        pass
class _Group:
    def __init__(self, obs):
        self.obs = obs
    def get_observations(self):
        return iter(self.obs)
class SequenceComponentGroupsReader:
    def __init__(self, paths):
        meta, self.groups = json.loads(Path(paths[0]).read_text()), {}
        for s in meta["component_stores"]:
            with tarfile.open(Path(paths[0]).parent / s["path"]) as t:
                if "cuboids/default/cuboids/.zattrs" in t.getnames():
                    doc = json.loads(t.extractfile("cuboids/default/cuboids/.zattrs").read())
                    self.groups["default"] = _Group(doc["cuboid_track_observations"])
    def open_component_readers(self, _type):
        return self.groups
""",
}


def _store(path, keys: dict[str, bytes]) -> None:
    with tarfile.open(path, "w:") as t:
        for k, v in keys.items():
            info = tarfile.TarInfo(k)
            info.size = len(v)
            t.addfile(info, io.BytesIO(v))
        t.fileobj.write(b"\0" * 1024 + b"an index after the end blocks")  # the itar index that tarfile never reads


@pytest.fixture
def sdk(tmp_path, monkeypatch):
    for rel, text in _SDK.items():
        (tmp_path / "sdk" / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "sdk" / rel).write_text(text)
    monkeypatch.syspath_prepend(str(tmp_path / "sdk"))
    yield
    for k in [k for k in sys.modules if k == "ncore" or k.startswith("ncore.")]:
        del sys.modules[k]


_KEYS = {
    ".zgroup": b'{"zarr_format": 2}',
    "poses/default/.zattrs": b'{"poses": 1}',
    "cuboids/default/.zattrs": b'{"component_name": "cuboids"}',
    NT.OBS_KEY: b'{"cuboid_track_observations": []}',
    NT.META_KEY: b"stale",
}


def _sequence(folder, start: int = 0, stop: int = 20_000_000, **meta) -> None:
    """An NCore sequence: the default store with an empty cuboid group, and a camera store."""
    folder.mkdir(parents=True, exist_ok=True)
    _store(folder / "seq.ncore4.zarr.itar", _KEYS)
    _store(folder / "seq.ncore4-cam.zarr.itar", {"cameras/cam/.zattrs": b"{}"})
    doc = {
        "sequence_id": "seq",
        "sequence_timestamp_interval_us": {"start": start, "stop": stop},
        "component_stores": [
            {
                "path": "seq.ncore4.zarr.itar",
                "md5": "old",
                "components": {"poses": {"default": {}}, "cuboids": {"default": {}}},
            },
            {"path": "seq.ncore4-cam.zarr.itar", "md5": "cam", "components": {"cameras": {"cam": {}}}},
        ],
        **meta,
    }
    (folder / "seq.json").write_text(json.dumps(doc))


def test_the_merge_puts_the_tracks_into_the_default_cuboid_group_and_keeps_the_rest(tmp_path, sdk, capsys):
    keys = _KEYS
    _sequence(tmp_path)
    (tmp_path / "cuboids.json").write_text(
        json.dumps(
            {
                "cuboid_track_observations": [
                    _obs("al-000001", "car"),
                    _obs("al-000001", "car", 1_100_000),
                    _obs("al-000002", "barrier"),
                ]
            }
        )
    )
    words = ["--sequence", str(tmp_path / "seq.json")]
    assert NT.main(["merge", *words, "--observations", str(tmp_path / "cuboids.json"), "--run-id", RUN]) == 0
    line = "observations=3 tracks=2 by_class=automobile:1 unmatched=1 unmatched_classes=barrier:1"
    assert capsys.readouterr().out.strip() == line
    with tarfile.open(tmp_path / "seq.ncore4.zarr.itar") as t:
        got = {m.name: t.extractfile(m).read() for m in t}
    assert {k: got[k] for k in keys if k not in (NT.OBS_KEY, NT.META_KEY)} == {
        k: v for k, v in keys.items() if k not in (NT.OBS_KEY, NT.META_KEY)
    } and got[NT.META_KEY] == b"consolidated"
    new = json.loads(got[NT.OBS_KEY])["cuboid_track_observations"]
    assert [(o["class_id"], o["source"], o["source_version"]) for o in new] == [
        ("automobile", "AUTOLABEL", RUN)
    ] * 2 + [("barrier", "AUTOLABEL", RUN)]
    stores = {s["path"]: s["md5"] for s in json.loads((tmp_path / "seq.json").read_text())["component_stores"]}
    assert stores == {
        "seq.ncore4.zarr.itar": hashlib.md5(
            (tmp_path / "seq.ncore4.zarr.itar").read_bytes(), usedforsecurity=False
        ).hexdigest(),
        "seq.ncore4-cam.zarr.itar": "cam",
    }
    # count uses only the standard library (imported sequences, PhysicalAI-AV clips)
    assert NT.main(["count", *words]) == 0
    assert capsys.readouterr().out.strip() == f"{line} sources=AUTOLABEL renamed=0"
    assert NT.main(["merge", *words, "--observations", str(tmp_path / "cuboids.json"), "--run-id", RUN]) == 1
    assert "3 cuboid observations of its own" in capsys.readouterr().out
    _store(tmp_path / "seq.ncore4.zarr.itar", keys)
    with pytest.raises(ValueError, match="outside the sequence's time range"):
        NT.merge(tmp_path / "seq.json", [_obs("x", "car", 30_000_000)], RUN, NT.load_classes())


def test_an_imported_sequence_gets_the_class_strings_that_nurec_reads(tmp_path, sdk, capsys):
    """NCore's nuScenes and Argoverse 2 converters write car and truck with the source EXTERNAL."""
    own = [
        {**_obs(f"t{i}", c), "source": "EXTERNAL", "source_version": None}
        for i, c in enumerate(("car", "truck", "emergency_vehicle", "bicyclist", "pedestrian", "bollard"))
    ]
    _sequence(tmp_path)
    keys = {**_KEYS, NT.OBS_KEY: json.dumps({"cuboid_track_observations": own}).encode()}
    _store(tmp_path / "seq.ncore4.zarr.itar", keys)
    words = ["--sequence", str(tmp_path / "seq.json")]
    assert NT.main(["count", *words]) == 0 and capsys.readouterr().out.strip().endswith("sources=EXTERNAL renamed=4")
    assert NT.main(["classes", *words]) == 0
    out = capsys.readouterr().out
    assert "automobile:1" in out and out.strip().endswith("unmatched_classes=bollard:1 sources=EXTERNAL renamed=0"), out
    got = NT.sequence_observations(tmp_path / "seq.json")[1]
    known = NT.load_classes()["known"]
    want = ["automobile", "heavy_truck", "Emergency Vehicle", "cyclist", "pedestrian", "bollard"]
    assert [o["class_id"] for o in got] == want and set(want[:-1]) <= known
    assert {o["source"] for o in got} == {"EXTERNAL"} and [o["track_id"] for o in got] == [o["track_id"] for o in own]


def test_a_label_set_goes_into_a_copy_of_a_scaled_scene_at_its_scale(tmp_path, sdk, capsys, monkeypatch):
    """Boxes in robot metres, rig frame. The scale is never guessed, and a failed write leaves no folder that looks
    like a sequence."""
    scaled = {"generic_meta_data": {"robot": {"scale": 10.5, "units": "metres x 10.5"}}}
    _sequence(tmp_path / "scene", start=1_000_000, stop=5_000_000, **scaled)

    def toy(track: str, cls: str, ts: int) -> dict:
        box = {"centroid": [0.5, -0.25, 0.06], "dim": [0.3, 0.15, 0.12], "rot": [0.0, 0.0, 0.3]}
        return {**_obs(track, cls, ts), "bbox3": box, "source": "GT_ANNOTATION", "source_version": "labelling-tool:v1"}

    obs = [toy("x-7", "automobile", 1_000_000), toy("x-7", "automobile", 2_000_000), toy("x-8", "animal", 2_000_000)]
    (tmp_path / "cuboids.json").write_text(
        json.dumps({"cuboid_track_observations": [*obs, toy("x-9", "bus", 9_000_000)]})
    )
    words = ["labels", "--sequence", str(tmp_path / "scene/seq.json"), "--observations", str(tmp_path / "cuboids.json")]
    out_words = [*words, "--out", str(tmp_path / "out")]
    # --scale is needed: the labels can be of the recorded drive or of the scaled sequence
    assert NT.main(out_words) == 1 and "--scale 10.5" in capsys.readouterr().out

    # no NCore SDK, or a failed write, leaves neither the copy nor its temporary folder
    def read_back_fails(sequence, new):
        raise ValueError("the group 'default' reads back 0 observations")

    with monkeypatch.context() as m:
        m.setitem(sys.modules, "ncore", None)
        assert NT.main([*out_words, "--scale", "10.5"]) == 1
    with monkeypatch.context() as m:
        m.setattr(NT, "write_group", read_back_fails)
        assert NT.main([*out_words, "--scale", "10.5"]) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cuboids.json", "scene", "sdk"]
    capsys.readouterr()
    assert NT.main([*out_words, "--scale", "10.5"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == (
        "observations=3 tracks=2 by_class=animal:1,automobile:1 unmatched=0 unmatched_classes= outside=1 scale=10.5"
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cuboids.json", "out", "scene", "sdk"]
    _, new = NT.sequence_observations(tmp_path / "out/seq.json")
    assert [(o["track_id"], o["class_id"], o["source"], o["source_version"]) for o in new] == [
        ("x-7", "automobile", "GT_ANNOTATION", "labelling-tool:v1"),
        ("x-7", "automobile", "GT_ANNOTATION", "labelling-tool:v1"),
        ("x-8", "animal", "GT_ANNOTATION", "labelling-tool:v1"),
    ]
    assert new[0]["bbox3"] == {"centroid": [5.25, -2.625, 0.63], "dim": [3.15, 1.575, 1.26], "rot": [0.0, 0.0, 0.3]}
    assert NT.sequence_observations(tmp_path / "scene/seq.json")[1] == []
    cam = "seq.ncore4-cam.zarr.itar"
    assert (tmp_path / "out" / cam).read_bytes() == (tmp_path / "scene" / cam).read_bytes()
    # --scale 1: labels of the scaled sequence itself
    assert NT.main([*words, "--out", str(tmp_path / "out1"), "--scale", "1"]) == 0
    assert NT.sequence_observations(tmp_path / "out1/seq.json")[1][0]["bbox3"]["dim"] == [0.3, 0.15, 0.12]
    capsys.readouterr()
    assert NT.main([*out_words, "--scale", "10.5"]) == 1 and "a new or empty folder" in capsys.readouterr().out
    # labels of another window or time base: nothing to write
    with pytest.raises(ValueError, match="none of the 1 observations"):
        NT.labels(tmp_path / "scene/seq.json", [toy("x-9", "bus", 9_000_000)], tmp_path / "out2", NT.load_classes(), 1)


def test_the_runner_records_the_counts_and_warns_about_unmatched_tracks():
    func = re.search(r"^nurec_tracks_record\(\) \{.*?^\}", (ROOT / "scripts/run_nurec.sh").read_text(), re.S | re.M)
    script = (
        'run_record() { echo "record $*"; }; phase() { echo "phase $*"; }\n'
        + func.group(0)
        + '\nTRK_ARGS=(); nurec_tracks_record "$1" || exit 1; echo "args ${TRK_ARGS[*]-}"\n'
    )
    r = run_bash(
        script,
        "observations=3 tracks=2 by_class=automobile:1 unmatched=1 unmatched_classes=barrier:1",
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.returncode == 0 and [x for x in r.stdout.splitlines() if x.startswith("record")] == [
        "record param tracks_by_class automobile:1",
        "record param tracks_unmatched 1",
    ], r.stdout + r.stderr
    assert "phase WARNING: 1 track(s) of a class that no NuRec layer lists (barrier:1)" in r.stdout, r.stdout
    r = run_bash(
        script,
        "observations=0 tracks=0 by_class= unmatched=0 unmatched_classes=",
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.returncode == 0 and "record param tracks_unmatched 0" in r.stdout and "WARNING" not in r.stdout, r.stdout
    assert run_bash(script, "FAIL: x", capture_output=True, text=True, timeout=30).returncode == 1
    # NuRec's preset takes AUTOLABEL tracks only: a sequence without them names its own sources
    line = "observations=1 tracks=1 by_class=automobile:1 unmatched=0 unmatched_classes= sources="
    key = "dataset.cuboid_tracks_params.track_label_sources"
    for sources, args in (
        ("EXTERNAL", f"args {key}=[EXTERNAL]"),
        ("EXTERNAL,GT_ANNOTATION", f"args {key}=[EXTERNAL,GT_ANNOTATION]"),
        ("AUTOLABEL", "args "),
        ("AUTOLABEL,EXTERNAL", "args "),
        ("", "args "),
    ):
        r = run_bash(script, line + sources, capture_output=True, text=True, timeout=30)
        assert r.returncode == 0 and args in r.stdout.splitlines(), (sources, r.stdout)
        assert (f"record param tracks_label_sources {sources}" in r.stdout) == bool(sources)
