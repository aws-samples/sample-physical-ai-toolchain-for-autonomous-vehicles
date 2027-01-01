"""`pai scenario preview` and `pai scenario show`, offline (docs/scenario-builder.md).

show passes only a run whose files all parse, and prints no measured value of a PhysicalAI-AV preview.
"""

from __future__ import annotations

import io
import json
import types

import pytest
from click.testing import CliRunner

import cfn
from aws_fakes import ClientError, FakeAws, run_json, run_key, ulid_run
from helpers import load_module
from pipeline_cli import cli
from pipeline_cli.core import aws as core_aws
from pipeline_cli.core import hints, kinds
from pipeline_cli.lib import bench as lib_bench

ROOT = cfn.REPO_ROOT
B = load_module("bin_scenario", ROOT / "bin/scenario.py")
SPEC = ROOT / "scripts/scenario/examples/cut_in.yaml"
FILES, _, _ = B.SP.compile_spec(SPEC.read_text())
KEY = B.SP.folder_key(FILES, "cut_in")
CONTRACT = {
    ("artifacts", "bucket"): "my-artifacts",
    ("datalake", "bucket"): "my-lake",
    ("scenario", "job-queue"): "pai-auto-scenario",
    ("scenario", "job-definition"): "pai-auto-scenario",
    ("scenario", "code-sha256"): B.RC.stages().scenario_job_sha256(ROOT),
    ("scenario", "image-tag"): "t1",
}
RID = "01mcc5rm0000000000000000fm"


class Clients:
    """The launcher's S3, ECR and Batch calls on a dict. ECR holds the image tag t1."""

    def __init__(self, objects=None):
        self.objects, self.puts, self.jobs, self.submit_fails = dict(objects or {}), [], [], False

    def __call__(self, service, region):
        return self

    def list_objects_v2(self, Bucket, Prefix, MaxKeys=1000, **_):
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        return {"Contents": [{"Key": k, "Size": len(self.objects[k])} for k in keys[:MaxKeys]]}

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key])}

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            raise ClientError("404")
        return {"ContentLength": len(self.objects[Key])}

    def put_object(self, Bucket, Key, Body, **kw):
        self.objects[Key] = Body
        self.puts.append((Key, kw["Tagging"], kw["ChecksumAlgorithm"]))

    def describe_images(self, repositoryName, imageIds):
        assert repositoryName == "pai-auto/cache/scenario"
        if imageIds != [{"imageTag": "t1"}]:
            raise ClientError("ImageNotFoundException")
        return {"imageDetails": [{"imageTags": ["t1"]}]}

    def submit_job(self, **kw):
        if self.submit_fails:
            raise ClientError("ServerException")
        self.jobs.append(kw)
        return {"jobId": "j-1"}


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "contract", lambda c, k, region: CONTRACT.get((c, k), ""))
    monkeypatch.setattr(B, "OUT", tmp_path / "build")
    allocated = []

    def allocate(store, **kw):
        allocated.append((store.bucket, kw))
        return types.SimpleNamespace(run_id=RID)

    monkeypatch.setattr(B.RC, "allocate", allocate)
    return allocated


def _env(**over) -> dict:
    return {"SCENARIO": str(SPEC), "REGION": "us-east-2", "SRC_REGION": "us-east-1", **over}


def test_the_plan_writes_nothing_and_the_start_uploads_once_allocates_and_submits(launcher, tmp_path, capsys):
    s3 = Clients()
    assert B.main(["preview"], _env(DRY_RUN="1"), s3) == 0
    out = capsys.readouterr().out
    assert f"upload 4 files to s3://my-artifacts/{KEY}" in out and "submit the scenario job (pai-auto-scenario" in out
    assert "nothing written" in out and not s3.puts and not s3.jobs and not launcher
    assert not (tmp_path / "build").exists()

    assert B.main(["preview"], _env(), s3) == 0
    assert [k for k, _, _ in s3.puts] == [
        KEY + n for n in ("scenario.yaml", "scenario.xosc", "map.xodr", "scenario.json")
    ]
    assert {(t, c) for _, t, c in s3.puts} == {("pai-pii=none", "SHA256")}
    assert (tmp_path / "build/cut_in/scenario.json").read_bytes() == FILES["scenario.json"]
    [(lake, kw)] = launcher
    assert (lake, kw["stage"], kw["backend"], kw["params"]) == (
        "my-lake",
        "scenario",
        "batch",
        {"SCENARIO_S3": f"s3://my-artifacts/{KEY}"},
    )
    [job] = s3.jobs
    assert job["containerOverrides"]["environment"] == [
        {"name": "RUN_ID", "value": RID},
        {"name": "SCENARIO_S3", "value": f"s3://my-artifacts/{KEY}"},
    ]
    out = capsys.readouterr().out
    # RUN_URI= gives the start its ref (prefixes.started_ref): the --json result and the next hint
    assert f"RUN_ID={RID}" in out and f"RUN_URI=s3://my-artifacts/{B.L.run_prefix('scenario', RID)}" in out

    s3.puts.clear()
    assert B.main(["preview"], _env(), s3) == 0 and not s3.puts  # the same files are there


@pytest.mark.parametrize(
    "env, objects, deployed, needle",
    [
        ({"NUREC_RUN": RID}, {}, {}, "NUREC_RUN is set, but the spec's map is template"),
        ({}, {KEY + "extra.txt": b"x"}, {}, "holds a file that the compile does not make"),
        # no scenario job in the region: the stack's gate
        ({}, {}, {("scenario", "job-queue"): ""}, "set [stages.scenario] enabled = true in pai.toml, then deploy"),
        # a job of other code would judge the folder by other rules than the plan
        ({}, {}, {("scenario", "code-sha256"): "0" * 64}, "code (stages.scenario_job_files) is not the checkout's"),
        # a job definition of an image that the cache fill did not push never starts
        ({}, {}, {("scenario", "image-tag"): "t2"}, "pai-auto/cache/scenario:t2, the preview job's image, is not in"),
    ],
)
def test_the_launcher_refuses_before_it_writes(launcher, monkeypatch, capsys, env, objects, deployed, needle):
    monkeypatch.setattr(B, "contract", lambda c, k, r: {**CONTRACT, **deployed}.get((c, k), ""))
    s3 = Clients(objects)
    assert B.main(["preview"], _env(**env), s3) == 2
    assert needle in capsys.readouterr().err and not s3.puts and not s3.jobs and not launcher


def test_the_plan_of_a_scene_preview_needs_a_track_for_each_actor(launcher, tmp_path, capsys):
    """The job prepares a scene's preview as route a."""
    spec = tmp_path / "scene.yaml"
    spec.write_text(SPEC.read_text().replace("  template: straight_2lane\n", f"  scene: {RID}\n"))
    s3 = Clients()
    assert B.main(["preview"], _env(SCENARIO=str(spec), DRY_RUN="1"), s3) == 2
    assert "does not bind" in capsys.readouterr().err and not s3.puts and not s3.jobs and not launcher


def test_the_plan_of_a_spec_of_map_xodr_checks_the_map_and_the_compile_folder(launcher, tmp_path, capsys):
    """A build/scenarios/<name>/ folder with a map that no compile wrote fails in the plan as in the start."""
    spec = tmp_path / "road.yaml"
    spec.write_text(SPEC.read_text().replace("template: straight_2lane", "xodr: s3://my-artifacts/datasets/r/map.xodr"))
    s3 = Clients()
    assert B.main(["preview"], _env(SCENARIO=str(spec), DRY_RUN="1"), s3) == 2
    assert "map.xodr: no object at s3://my-artifacts/datasets/r/map.xodr" in capsys.readouterr().err
    s3.objects["datasets/r/map.xodr"] = FILES["map.xodr"]
    (tmp_path / "build/cut_in").mkdir(parents=True)
    (tmp_path / "build/cut_in/map.xodr").write_bytes(b"<OpenDRIVE/>")  # a scene's own map, say
    assert B.main(["preview"], _env(SCENARIO=str(spec), DRY_RUN="1"), s3) == 2
    assert "holds a map.xodr that no compile of this folder wrote" in capsys.readouterr().err
    (tmp_path / "build/cut_in/map.xodr").unlink()
    assert B.main(["preview"], _env(SCENARIO=str(spec), DRY_RUN="1"), s3) == 0
    assert "map: s3://my-artifacts/datasets/r/map.xodr" in capsys.readouterr().out and not launcher


def test_a_submit_that_fails_cancels_the_run_it_allocated(launcher, monkeypatch, capsys):
    cancelled = []
    monkeypatch.setattr(B.RC, "cancel_unstarted", lambda store, runs, reason: cancelled.append((runs, reason)))
    s3 = Clients()
    s3.submit_fails = True
    assert B.main(["preview"], _env(), s3) == 1
    assert cancelled == [
        ([{"stage": "scenario", "run_id": RID, "job": "scenario"}], "scenario preview: the submit failed")
    ]


# --- show -------------------------------------------------------------------------------------------------------
RUN = ulid_run(41)
VERDICT = {
    "schema": 1,
    "label": "met",
    "keep": True,
    "reason": "the cut-in happened",
    "kind": "cut_in",
    "min_gap_m": 14.4,
    "min_ttc_s": 5.8,
    "t_min_ttc_s": 6.0,
    "event_starts": {"CutterCutsIn": 3.0},
    "missed_events": [],
    "fps": 16,
    "window_s": [0, 14],
    "sha256": {},
    # the videos' run (preview.py brake_run): its Ego brakes and meets nobody
    "shown": {
        "t_brake_s": 5.2,
        "collision": None,
        "t_collision_s": None,
        "min_gap_m": 16.3,
        "min_ttc_s": 7.1,
        "t_min_ttc_s": 6.4,
    },
}


def _folder(**over) -> dict[str, bytes]:
    """A preview run folder: every file of the contract, small and parseable."""
    mp4 = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 16
    files = {
        "input/scenario.yaml": b"scenario: {}\n",
        "input/scenario.xosc": b"<OpenSCENARIO/>",
        "input/map.xodr": b"<OpenDRIVE/>",
        "input/scenario.json": json.dumps(
            {
                "name": "cut_in",
                "route": "b",
                "sha256": {"xodr": "ab" * 32},
                "map": {"kind": "template", "ref": "straight_2lane"},
            }
        ).encode(),
        "resolved.xosc": b"<OpenSCENARIO/>",
        "esmini.csv": b"Index, TimeStamp\n",
        "esmini.log": b"log\n",
        "preview/tracks.json": b"{}",
        **{f"preview/{n}.mp4": mp4 for n in ("front", "front_depth", "front_seg", "bev")},
        "preview/poster.png": b"\x89PNG\r\n\x1a\n" + b"\x00" * 8,
        "preview/verdict.json": json.dumps(VERDICT).encode(),
        "run.json": json.dumps(
            {
                "stage": "scenario",
                "run_id": RUN,
                "status": "SUCCEEDED",
                "inputs": [{"uri": "s3://gpu-bucket/datasets/scenarios/cut_in/0123456789ab/", "name": "scenario"}],
                "parents": [],
            }
        ).encode(),
        **over,
    }
    return {run_key("scenario", RUN, k): v for k, v in files.items() if v is not None}


def _show(monkeypatch, objects, confidential=False, *args):
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: FakeAws(gpu=objects))
    monkeypatch.setattr(lib_bench, "lineage_confidential", lambda _r, stage, rid, doc=None: confidential)
    return CliRunner().invoke(cli.root, ["scenario", "show", RUN, *args, "--region", "us-east-2"])


def test_show_passes_a_run_whose_files_parse_and_withholds_the_values_of_physicalai_av(monkeypatch):
    """Route b comes only for a route b preview, whose check proved the length of the Cosmos 3 window. PhysicalAI-AV
    data shows the label and the crash flag only."""
    r = _show(monkeypatch, _folder())
    assert r.exit_code == 0, r.output
    assert "verdict: met (kept), kind cut_in" in r.stdout and "min gap 14.4 m, min TTC 5.8 s at 6 s" in r.stdout
    assert "videos: the Ego brakes at 5.2 s; min gap 16.3 m, no crash" in r.stdout
    assert "files: 15 of 15 parse" in r.stdout
    assert f"next (Transfer): {hints.prog()} launch transfer --scenario-run {RUN}" in r.stdout
    assert (
        f"next (Route b): {hints.prog()} launch cosmos3-wsm --scenario-run {RUN}" in r.stdout
        and "--yes" not in r.output
    )

    preview = json.dumps({"name": "cut_in", "route": "preview", "sha256": {}, "map": {"kind": "road"}}).encode()
    r = _show(monkeypatch, _folder(**{"input/map.xodr": None, "input/scenario.json": preview}))
    assert r.exit_code == 0 and "next (Transfer)" in r.stdout and "Route b" not in r.stdout

    r = _show(monkeypatch, _folder(), True)
    assert r.exit_code == 0 and "1 events started; PhysicalAI-AV data" in r.stdout and "videos: no crash" in r.stdout
    assert not any(str(x) in r.stdout for x in (14.4, 5.8, 5.2, 16.3, "the cut-in happened"))

    crash = {**VERDICT, "shown": {**VERDICT["shown"], "collision": "Cutter", "t_collision_s": 9.5}}
    r = _show(monkeypatch, _folder(**{"preview/verdict.json": json.dumps(crash).encode()}))
    assert r.exit_code == 0 and "and still meets Cutter at 9.5 s: Transfer and route b refuse" in r.stdout
    assert "next (" not in r.stdout

    missed = {**VERDICT, "label": "missed", "keep": False}
    r = _show(monkeypatch, _folder(**{"preview/verdict.json": json.dumps(missed).encode()}))
    assert r.exit_code == 0 and "WARN Transfer: the verdict is missed, not kept" in r.stderr

    r = _show(monkeypatch, _folder(**{"preview/bev.mp4": None, "resolved.xosc": b"<Open"}))
    assert r.exit_code == 1 and "files: 13 of 15 parse" in r.stdout and "next (" not in r.stdout
    assert "FAIL preview/bev.mp4: missing" in r.stdout and "FAIL resolved.xosc: does not parse" in r.stdout

    walked = dict(kinds.walk(cli.root))
    assert (walked[("scenario", "preview")].kind, walked[("scenario", "show")].kind) == (kinds.RUN, kinds.READ)


def test_show_decides_confidentiality_by_the_walk_of_the_nurec_parent(monkeypatch):
    """R-CONF, fail closed: a scene's preview is PhysicalAI-AV data unless its NuRec parent names the operator's
    dataset (lib/bench.py nurec_confidential)."""
    nurec = ulid_run(42)
    scene = {"name": "cut_in", "sha256": {"xodr": None}, "map": {"kind": "scene", "ref": nurec}}
    record = json.loads(run_json("scenario", RUN, parents=[("nurec", nurec)]))
    record["inputs"] = [{"uri": "s3://gpu-bucket/datasets/scenarios/cut_in/0123456789ab/", "name": "scenario"}]
    objects = _folder(
        **{
            "input/map.xodr": None,
            "input/scenario.json": json.dumps(scene).encode(),
            "run.json": json.dumps(record).encode(),
        }
    )

    def show(nurec_inputs):
        objects[run_key("nurec", nurec, "run.json")] = json.dumps(
            {**json.loads(run_json("nurec", nurec)), "inputs": nurec_inputs}
        ).encode()
        monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: FakeAws(gpu=objects))
        r = CliRunner().invoke(cli.root, ["scenario", "show", RUN, "--region", "us-east-2"])
        assert r.exit_code == 0 and "files: 14 of 14 parse" in r.stdout, r.output
        return r.stdout

    assert "PhysicalAI-AV data" in (out := show([])) and "14.4" not in out
    own = [{"name": "dataset", "uri": "s3://gpu-bucket/datasets/own/scene_a/"}]
    assert "min gap 14.4 m, min TTC 5.8 s at 6 s" in show(own)
    record["parents"] = []
    objects[run_key("scenario", RUN, "run.json")] = json.dumps(record).encode()
    assert "PhysicalAI-AV data" in show(own)
