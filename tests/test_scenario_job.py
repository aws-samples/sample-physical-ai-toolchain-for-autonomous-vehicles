"""The preview's Batch job (scripts/scenario/job.py), offline: a fake S3 and a stub esmini of the HEADER layout."""

from __future__ import annotations

import io
import json
import re
import sys

import pytest

import cfn
from helpers import load_module, run_python
from test_openscenario import _scene
from test_scenario_preview import _csv

ROOT = cfn.REPO_ROOT
J = load_module("scenario_job", ROOT / "scripts/scenario/job.py")
SP, L = J.SP, J.L
RUN = "01mcc5rm0000000000000000fm"  # the preview run
NUREC = "01mcc5rm0000000000000001fm"  # a nurec run
BUCKET = "my-artifacts"
# the contract's run folder (docs/scenario-builder.md)
RUN_FILES = {
    "input/scenario.yaml",
    "input/scenario.xosc",
    "input/map.xodr",
    "input/scenario.json",
    "resolved.xosc",
    "esmini.csv",
    "esmini.log",
    *(f"preview/{f}" for f in ("tracks.json", "front.mp4", "front_depth.mp4", "front_seg.mp4", "bev.mp4")),
    "preview/poster.png",
    "preview/verdict.json",
}


def _rows(speed: float) -> list:
    """2 s of a cut-in (_spec): Ego 15 m/s in lane 1 (y = -5.25) from x = 50, the Cutter at speed from 25 m ahead in
    the left lane (y = -1.75), into the Ego lane from 0.5 s to 1.5 s."""
    return [
        (t, (15, 50 + 15 * t, -5.25, 0, 0), (speed, 75 + speed * t, -1.75 - 3.5 * min(max(t - 0.5, 0.0), 1.0), 0, 0))
        for t in (k / 20 for k in range(41))
    ]


ROWS = _rows(12)  # 3 m/s slower: its TTC stays above preview.BRAKE_TTC_S, so the Ego of the videos does not brake
LOG = (
    "0.500: CutterCutsIn standbyState -> startTransition -> runningState\n"
    "0.500: CutterMatchesSpeed standbyState -> startTransition -> runningState\n"
    "1.550: CutterSlows standbyState -> startTransition -> runningState\n"
)


class S3:
    """The S3 calls of the job on a dict of objects."""

    def __init__(self, objects: dict[str, bytes]):
        self.objects, self.puts, self.tags = dict(objects), [], set()

    def list_objects_v2(self, Bucket, Prefix, MaxKeys=1000, **_):
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        rows = [{"Key": k, "Size": len(self.objects[k])} for k in keys[:MaxKeys]]
        return {"Contents": rows, "IsTruncated": len(keys) > MaxKeys}

    def get_paginator(self, _op):
        return type("P", (), {"paginate": lambda _s, **kw: [self.list_objects_v2(**kw)]})()

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key])}

    def put_object(self, Bucket, Key, Body, **kw):
        assert Bucket == BUCKET and kw["Metadata"] == {L.RUN_META: RUN}
        self.objects[Key] = Body
        self.puts.append(Key)
        self.tags.add(kw["Tagging"])


def _folder(text: str) -> tuple[str, dict]:
    """The compiled folder of a spec on S3: (its key, {key: bytes})."""
    files, _, _ = SP.compile_spec(text)
    key = SP.folder_key(files, "cut_in")
    return key, {key + name: body for name, body in files.items()}


def _spec(**over) -> str:
    """The cut-in example as the 2 s of _rows(). Each edit must find its text, so a changed example fails here, not
    in a verdict."""
    text = (ROOT / "scripts/scenario/examples/cut_in.yaml").read_text()
    edits = {
        "length_s: 14": "length_s: 2",
        "time_s: 4": "time_s: 0.5",
        "duration_s: 5": "duration_s: 1",
        "ahead_m: -1.5": "ahead_m: 25",
        "speed_rel_mps: 2\n": "speed_rel_mps: -3\n",
        **over,
    }
    for old, new in edits.items():
        assert old in text, old
        text = text.replace(old, new)
    return text


def _stub(tmp_path, rc: int = 0, rows: list = ROWS):
    """A stand-in for esmini that records its argv, environment and folder, and exits rc."""
    (tmp_path / "rows.csv").write_text(_csv("Cutter", rows))
    (tmp_path / "rows.log").write_text(LOG)
    stub = tmp_path / "esmini"
    stub.write_text(
        f"#!{sys.executable} -I\n"
        "import json, os, shutil, sys\n"
        "a = sys.argv[1:]\n"
        f"json.dump({{'argv': a, 'env': sorted(os.environ), 'files': sorted(os.listdir('.'))}}, "
        f"open({str(tmp_path / 'seen.json')!r}, 'w'))\n"
        f"shutil.copyfile({str(tmp_path / 'rows.csv')!r}, a[a.index('--csv_logger') + 1])\n"
        f"shutil.copyfile({str(tmp_path / 'rows.log')!r}, a[a.index('--logfile_path') + 1])\n"
        f"sys.exit({rc})\n"
    )
    stub.chmod(0o755)
    return lambda resolved, xodr: J.run_esmini(resolved, xodr, esmini=str(stub), own_uid=True)


def _run(monkeypatch, s3, runner, key, **env) -> tuple[int, dict]:
    """The job with the claim and the finish recorded: (exit code, run.json)."""
    done = {}
    monkeypatch.setattr(J.RC, "claim", lambda store, stage, rid, compute: ({"attempt": 1}, "etag"))

    def finish(store, run_store, stage, rid, *, attempt, run_json):
        assert (stage, rid, attempt, run_store.bucket) == ("scenario", RUN, 1, BUCKET)
        done["run.json"] = run_json

    monkeypatch.setattr(J.RC, "finish", finish)
    base = {
        "RUN_ID": RUN,
        "SCENARIO_S3": f"s3://{BUCKET}/{key}",
        "BUCKET": BUCKET,
        "REGION": "us-east-1",
        "CATALOG_BUCKET": "my-lake",
        "CATALOG_REGION": "us-east-1",
        "AWS_BATCH_JOB_ID": "job-1",
    }
    rc = J.run_job({**base, **env}, s3=s3, lake=object(), runner=runner)
    return rc, done.get("run.json")


def test_the_job_previews_a_compiled_folder_with_esmini_in_its_sandbox(tmp_path, monkeypatch):
    """verdict.json goes last. esmini runs in a folder of resolved.xosc and map.xodr only, with an empty environment.
    run.json holds the label and no measured number."""
    pytest.importorskip("av")
    key, objects = _folder(_spec())
    s3 = S3(objects)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "not-for-esmini")
    rc, doc = _run(monkeypatch, s3, _stub(tmp_path), key)
    assert rc == 0, doc.get("failure")
    prefix = L.run_prefix("scenario", RUN)
    assert {k.removeprefix(prefix) for k in s3.puts} == RUN_FILES and s3.puts[-1] == prefix + "preview/verdict.json"
    assert s3.tags == {f"{L.PII_TAG}=none"}  # a template road: no person, no place
    seen = json.loads((tmp_path / "seen.json").read_text())
    assert seen["argv"] == J.esmini_argv()[1:] and seen["files"] == ["map.xodr", "resolved.xosc"]
    assert not [k for k in seen["env"] if k.startswith("AWS")]
    verdict = json.loads(s3.objects[prefix + "preview/verdict.json"])
    starts = {"CutterCutsIn": 0.5, "CutterMatchesSpeed": 0.5, "CutterSlows": 1.55}
    assert verdict["label"] == "met" and verdict["event_starts"] == starts
    shown, block = _videos_run(s3, prefix)
    assert verdict["shown"] == block and block["t_brake_s"] is None and block["collision"] is None
    assert json.loads(s3.objects[prefix + "preview/tracks.json"]) == shown
    assert (doc["status"], doc["parents"], doc["params"]["label"]) == ("SUCCEEDED", [], "met")
    assert doc["inputs"] == [{"uri": f"s3://{BUCKET}/{key}", "name": "scenario"}]
    assert [t["phase"] for t in doc["timings"]] == ["input", "esmini", "render"]  # run_manifest.build's record
    assert not re.search(r"min_gap|min_ttc|t_min", json.dumps(doc))


def _videos_run(s3, prefix: str) -> tuple[dict, dict]:
    """preview.brake_run() of esmini's run of the run folder: (the videos' tracks.json, verdict.json shown)."""
    doc = json.loads(s3.objects[prefix + "input/scenario.json"])
    esmini = J.PV.tracks_json(s3.objects[prefix + "esmini.csv"].decode(), doc, s3.objects[prefix + "resolved.xosc"])
    return J.PV.brake_run(esmini, doc)


def test_the_videos_show_an_ego_that_brakes_and_the_verdict_one_that_does_not(tmp_path, monkeypatch):
    """The verdict measures esmini's Ego, which keeps its speed."""
    pytest.importorskip("av")
    key, objects = _folder(_spec())
    s3 = S3(objects)
    rc, doc = _run(monkeypatch, s3, _stub(tmp_path, rows=_rows(5)), key)
    assert rc == 0, doc.get("failure")
    prefix = L.run_prefix("scenario", RUN)
    verdict = json.loads(s3.objects[prefix + "preview/verdict.json"])
    shown = json.loads(s3.objects[prefix + "preview/tracks.json"])
    assert (shown, verdict["shown"]) == _videos_run(s3, prefix)
    t_brake = verdict["shown"]["t_brake_s"]
    assert t_brake is not None and verdict["shown"]["min_ttc_s"] > verdict["min_ttc_s"]
    ego = shown["poses"]["Ego"]
    assert all(r[4] == 15 for t, r in zip(shown["t"], ego) if t <= t_brake) and ego[-1][4] < 15
    assert shown["poses"]["Cutter"][-1][4] == 5


def test_the_job_previews_a_spec_of_map_xodr_on_that_map(tmp_path, monkeypatch):
    """A map in another bucket is refused before esmini."""
    pytest.importorskip("av")
    road = SP.compile_spec(_spec())[0]["map.xodr"]
    map_key = "datasets/maps/road/map.xodr"
    key, objects = _folder(_spec(**{"  template: straight_2lane\n": f"  xodr: s3://{BUCKET}/{map_key}\n"}))
    s3 = S3({**objects, map_key: road})
    rc, doc = _run(monkeypatch, s3, _stub(tmp_path), key)
    assert rc == 0, doc.get("failure")
    prefix = L.run_prefix("scenario", RUN)
    assert {k.removeprefix(prefix) for k in s3.puts} == RUN_FILES - {"input/map.xodr"}
    assert s3.tags == {f"{L.PII_TAG}=unredacted"}  # a map of S3 keeps the class of its place (fail closed)
    assert doc["inputs"][1] == {
        "uri": f"s3://{BUCKET}/{map_key}",
        "name": "map",
        "revision": "sha256:" + J._sha(road),
        "sha256": J._sha(road),
    }

    (tmp_path / "seen.json").unlink()
    key, objects = _folder(_spec(**{"  template: straight_2lane\n": f"  xodr: s3://other-bucket/{map_key}\n"}))
    rc, doc = _run(monkeypatch, S3(objects), _stub(tmp_path), key)
    assert rc == 1 and "MAP: map.xodr: give a map under s3://my-artifacts/datasets/" in doc["failure"]["phase"]
    assert not (tmp_path / "seen.json").exists()


def test_the_job_fails_closed_and_records_the_scene_as_a_parent(tmp_path, monkeypatch):
    """A scene's preview names the NuRec run as its parent, also when esmini fails."""
    key, objects = _folder(_spec())
    tampered = S3({**objects, key + "map.xodr": objects[key + "map.xodr"] + b"\n"})
    rc, doc = _run(monkeypatch, tampered, _stub(tmp_path), key)
    assert rc == 1 and doc["status"] == "FAILED" and "map.xodr is missing or its sha256" in doc["failure"]["phase"]
    assert not (tmp_path / "seen.json").exists() and [o["name"] for o in doc["outputs"]] == ["run_prefix"]

    rc, doc = _run(monkeypatch, S3(objects), _stub(tmp_path), key, NUREC_RUN=NUREC)
    assert rc == 1 and "NUREC_RUN is set, but the spec's map is template" in doc["failure"]["phase"]
    assert doc["parents"][0]["run_id"] == NUREC

    # a scene's preview runs 3 s at least (AlpaSim's shortest track: openscenario.prepare)
    route_a = _spec(**{"  template: straight_2lane\n": f"  scene: {NUREC}\n", "length_s: 2\n": "length_s: 4\n"})
    route_a += "bind:\n  Cutter: 4\n"
    key, objects = _folder(route_a)
    usdz = L.run_prefix("nurec", NUREC) + "output/nre/artifacts/last.usdz"
    s3 = S3({**objects, usdz: _scene(tmp_path / "scene.usdz").read_bytes()})
    rc, doc = _run(monkeypatch, s3, _stub(tmp_path, rc=3), key, NUREC_RUN=NUREC)
    assert rc == 1 and "ESMINI: esmini exited with 3" in doc["failure"]["phase"]
    assert doc["parents"] == [
        {"stage": "nurec", "run_id": NUREC, "run_uri": f"s3://{BUCKET}/{L.run_prefix('nurec', NUREC)}"}
    ]
    assert doc["inputs"][1] == {"uri": f"s3://{BUCKET}/{usdz}", "name": "scene_usdz"}
    prefix = L.run_prefix("scenario", RUN)
    assert prefix + "esmini.log" in s3.puts and prefix + "preview/verdict.json" not in s3.puts
    assert s3.tags == {f"{L.PII_TAG}=unredacted"}  # a scene of a drive

    assert _run(monkeypatch, S3(objects), _stub(tmp_path), "datasets/scenarios/cut_in/x/")[0] == 2

    # esmini runs only as uid 65534, which needs a job that runs as root: never as the job's own uid
    (tmp_path / "seen.json").unlink()
    monkeypatch.setattr(J.os, "geteuid", lambda: 1000)
    with pytest.raises(J.O.Refused, match="runs as uid 1000, not root"):
        J.run_esmini(b"<OpenSCENARIO/>", b"<OpenDRIVE/>", esmini=str(tmp_path / "esmini"))
    assert not (tmp_path / "seen.json").exists()


def test_esmini_runs_with_the_flags_and_limits_of_openscenario_sh():
    """One sandbox: also the time step, timeout, memory and process limits of openscenario.sh's docker run."""
    sh = (ROOT / "scripts/openscenario.sh").read_text()
    run = sh[sh.index('"$ESMINI_IMAGE" --headless') : sh.index("> /dev/null 2>&1; rc=$?")]
    words = [w.removeprefix("/work/") for w in run.replace("\\\n", " ").split()[1:]]
    assert words == [w if w != "0.05" else '"$ESMINI_STEP_S"' for w in J.esmini_argv()[1:]]
    values = dict(re.findall(r"^(ESMINI_\w+)=(\S+)", sh, re.M))
    assert float(values["ESMINI_STEP_S"]) == J.ESMINI_STEP_S
    assert values["ESMINI_RUN_TIMEOUT"] == f"{J.ESMINI_TIMEOUT_S // 60}m"
    assert values["ESMINI_MEMORY"] == f"{J.ESMINI_MEMORY_BYTES >> 30}g" and int(values["ESMINI_PIDS"]) == J.ESMINI_PIDS


def test_the_job_files_hold_what_it_loads(tmp_path):
    """stages.scenario_job_files is the job's code asset."""
    for rel in J.RC.stages().scenario_job_files(ROOT):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes((ROOT / rel).read_bytes())
    code = (
        "import importlib.util as u, sys\n"
        "s = u.spec_from_file_location('job', sys.argv[1]); j = u.module_from_spec(s); s.loader.exec_module(j)\n"
        "j._render().load_depth_tool(); j.SP.compile_spec(open(sys.argv[2]).read()); print('ok')\n"
    )
    spec = ROOT / "scripts/scenario/examples/cut_in.yaml"
    r = run_python(
        "-I", "-c", code, tmp_path / "scripts/scenario/job.py", spec, capture_output=True, text=True, cwd=tmp_path
    )
    assert r.returncode == 0 and r.stdout == "ok\n", r.stderr
