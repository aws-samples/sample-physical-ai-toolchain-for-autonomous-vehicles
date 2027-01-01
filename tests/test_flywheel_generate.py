"""Variants of a reviewed failure set (scripts/flywheel/generate.py, bin/flywheel.py generate): a Transfer job on the
NCore window of each kept failure. Offline, with a stand-in of bin/pipeline-run.sh, on made-up records."""

import hashlib
import json
import time

import pytest

from aws_fakes import FakeAws, ulid_run
from helpers import ROOT, load_module
from test_run_catalog import FakeStore, rc

from pipeline_cli.lib import flywheel as lib_fw
from pipeline_cli.lib.reader import Reader
from stacks import layout as L

REGION, BUCKET = "us-east-2", "gpu-bucket"
NUREC, NCORE, LAUNCH, MINE, REVIEW = (ulid_run(n) for n in (70, 71, 72, 73, 74))
NV_UUID = "a1b2c3d4-0000-4000-8000-000000000000"
NV, FILE_SCENE = f"clipgt-{NV_UUID}", "datasets/own/scene.usdz"
SEQ = f"s3://{BUCKET}/ncore/source=own/drive_id=drive-one/run_id={NCORE}/sequence/"
PAV_DRIVE = "physicalai-av-b1b2c3d4-0000-4000-8000-000000000000"  # an imported PhysicalAI-AV clip
PAV_SEQ = f"s3://{BUCKET}/ncore/source=physicalai-av/drive_id={PAV_DRIVE}/run_id={NCORE}/sequence/"
CAM = "camera_front_wide_120fov"


def _put(store, key: str, doc) -> None:
    store.objects[key] = (json.dumps(doc).encode(), '"x"', None)


CAPTION = "A pedestrian waits at the corner while a cyclist rides past."


def _caption(text: str) -> dict:
    """A <camera>.captions.json whose caption passed the text check."""
    return {"clips": [{"name": f"{CAM}.mp4", "caption": text, "text_guardrail": {"verdict": L.TEXT_VERDICTS[0]}}]}


def _scene(key: str, failures: list) -> dict:
    return {
        "scene": key,
        "key": key,
        "uuid": None,
        "odd": [],
        "drivers": ["alpamayo1_5"],
        "scenarios": [],
        "metrics": ["collision_at_fault"],
        "groups": [],
        "sources": [],
        "drives": [],
        "training": True,
        "held_out": [],
        "failures": failures,
    }


def _failure(video_s: float | None, facts: bool = True) -> dict:
    return {
        "launch": f"alpasim/{LAUNCH}",
        "scenario": None,
        "driver": "alpamayo1_5",
        "repeat": 1,
        "rollout": 0,
        "metrics": {"collision_at_fault": 1.0},
        **({"facts": True} if facts else {}),
        **({"at_s": video_s - 1, "video_s": video_s} if video_s else {}),
    }


def _store(seq: str = SEQ, own: tuple = (5.2, 7.0), nv: list | None = None) -> FakeStore:
    """Three kept scenes: NuRec on an NCore copy 100 s into its drive, an NVIDIA scene, a file without an NCore source.

    The drive's clip 26 has tags at the front camera."""
    store = FakeStore(server_time=time.time())
    _put(
        store,
        L.run_prefix("nurec", NUREC) + "run.json",
        {
            "stage": "nurec",
            "run_id": NUREC,
            "inputs": [{"name": "dataset", "uri": seq}],
            "params": {"scene_tracks_by_class": "automobile:2"},
        },
    )
    _put(
        store,
        L.ncore_checks_key("own", "drive-one", NCORE),
        {"verdict": "PASS", "window": {"start_s": 100, "duration_s": 30, "poses_s": 30.0}},
    )
    _put(
        store,
        L.ncore_checks_key("physicalai-av", PAV_DRIVE, NCORE),
        {"verdict": "PASS", "sequence_id": f"pai_{PAV_DRIVE.removeprefix('physicalai-av-')}"},
    )
    _put(
        store,
        L.run_prefix("alpasim", LAUNCH) + "run.json",
        {"stage": "alpasim", "run_id": LAUNCH, "params": {"start_offset_us": "2000000"}},
    )
    _put(
        store,
        L.clip_dir("own", "drive-one", 26) + f"{CAM}.tags.json",
        {"clips": {f"{CAM}.mp4": {"tags": {"tag_critical_objects": ["pedestrian"], "tag_has_cyclists": True}}}},
    )
    # tags count only beside a caption that passed
    _put(store, L.clip_dir("own", "drive-one", 26) + f"{CAM}.captions.json", _caption(CAPTION))
    failures = {
        "v": 1,
        "source": {"run": f"alpasim-batch/{ulid_run(75)}"},
        "rules": {"source": "default"},
        "split": {"checked": False},
        "counts": {},
        "not_read": [],
        "scenes": [
            _scene(f"nurec:{NUREC}", [_failure(v) for v in own]),
            _scene(NV, nv or [_failure(14.0), _failure(None)]),
            _scene(FILE_SCENE, [_failure(3.0)]),
        ],
    }
    body = json.dumps(failures).encode()
    store.objects[L.run_prefix("flywheel-mine", MINE) + "failures.json"] = (body, '"x"', None)
    _put(
        store,
        L.run_prefix("flywheel-review", REVIEW) + "review.json",
        {
            "v": 1,
            "mine_run": f"flywheel-mine/{MINE}",
            "failures_sha256": hashlib.sha256(body).hexdigest(),
            "kept": [{"scene": k, "key": k} for k in (f"nurec:{NUREC}", NV, FILE_SCENE)],
            "dropped": [],
            "undecided": [],
            "held_out": [],
            "complete": True,
        },
    )
    return store


@pytest.fixture
def launcher(monkeypatch):
    mod = load_module("flywheel_generate_launcher_test", ROOT / "bin/flywheel.py")
    mod.RC = rc  # so that the store's exceptions match
    monkeypatch.setattr(mod, "contract", lambda component, key, region: BUCKET)
    calls = []

    def stage(env):  # bin/pipeline-run.sh stage transfer
        calls.append(env)
        return 0, ({} if env.get("DRY_RUN") == "1" else {"run_id": ulid_run(80 + len(calls))}), "input: …"

    monkeypatch.setattr(mod, "transfer_stage", stage)
    return mod, calls


def _run(mod, store, env: dict, capsys) -> tuple:
    code = mod.main(
        ["generate"],
        {"REGION": REGION, "REVIEW_RUN": f"flywheel-review/{REVIEW}", "PRESET": "real2real_rain", **env},
        lambda bucket, region: store,
    )
    out = capsys.readouterr()
    return code, out.out + out.err


def test_the_plan_maps_each_kept_failure_to_its_ncore_window_with_the_classes_of_its_tags(launcher, capsys):
    mod, calls = launcher
    store = _store()
    n = len(store.puts)
    code, out = _run(mod, store, {"DRY_RUN": "1"}, capsys)
    assert code == 0 and len(store.puts) == n, out
    nv, own = calls  # by scene: the NVIDIA scene first
    # 2 s offset + 5.2 s = 7.2 s: a 10 s window from 2 s. The event at 9 s is in its middle half, so it shares the job
    want = {
        "INPUT": "ncore",
        "NCORE_S3": SEQ,
        "NCORE_START_S": "2",
        "NCORE_SECONDS": "10",
        "PRESET": "real2real_rain",
        "KEEP_CLASSES": "pedestrian,cyclist",
        "NCORE_OUT": "1",
        "ORCH": "1",
        "WAIT": "0",
        "RESERVATION": "none",  # the jobs start in sequence: a reservation would take only the first
        "DRY_RUN": "1",
    }
    assert {k: own.get(k) for k in want} == want and "REVIEW_RUN" not in own
    # an NVIDIA clip: outputs stay in runs/, and without tags or tracks it keeps no class
    assert (nv["CLIP_ID"], nv["NCORE_START_S"], "KEEP_CLASSES" in nv, "NCORE_OUT" in nv) == (NV_UUID, "9", False, False)
    assert f"nurec:{NUREC}  ncore {SEQ}  start 2 s, 10 s  2 failure(s)  keep pedestrian,cyclist (tags" in out
    # R-CONF: the plan prints the window (the run's input), never the event time
    assert f"{NV}  clip {NV_UUID}  start 9 s, 10 s  1 failure(s)" in out and "14" not in out.replace(NV_UUID, "")
    assert f"left out {FILE_SCENE}: no NCore source" in out and "safety-evidence.md, Limits" in out


def test_a_kept_class_comes_only_from_tags_beside_a_caption_that_counts(launcher, capsys):
    """The search index's rule (layout.tags_count)."""
    mod, calls = launcher
    store = _store()
    del store.objects[L.clip_dir("own", "drive-one", 26) + f"{CAM}.captions.json"]
    code, out = _run(mod, store, {"DRY_RUN": "1"}, capsys)
    kept = calls[-1].get("KEEP_CLASSES", "").split(",")
    assert code == 0 and "pedestrian" not in kept and "cyclist" not in kept, out


def test_a_kept_scene_without_an_event_time_is_left_out_with_its_cause(launcher, capsys):
    """No event time: the mine run read no facts, or the facts hold no event (a progress rule such as fell_behind)."""
    mod, _ = launcher
    code, out = _run(mod, _store(nv=[_failure(None), _failure(None, facts=False)]), {"DRY_RUN": "1"}, capsys)
    why = (
        f"left out {NV}: no failure with an event time: 1 without rollout facts (its mine run read none: mine the "
        "batch again; if its launch wrote no rollout-facts.json, mine a batch of the deployed runner); 1 whose "
        "rollout facts hold no event"
    )
    assert code == 0 and why in out, out


def test_a_review_label_gives_a_failure_its_event_time_and_a_rollout_labelled_pass_no_job(launcher, capsys):
    """A failure of a progress rule has no event time of its own."""
    mod, calls = launcher
    store = _store(own=(5.2,), nv=[_failure(None)])
    key = L.run_prefix("flywheel-review", REVIEW) + "review.json"
    review = json.loads(store.objects[key][0])
    at = {"launch": f"alpasim/{LAUNCH}", "rollout": 0, "mode": None, "fault": None, "note": None, "trigger": None}
    review["labels"] = [
        {**at, "key": NV, "outcome": "fail", "mode": "stall", "video_s": 6.0},
        {**at, "key": f"nurec:{NUREC}", "outcome": "pass", "video_s": None},
    ]
    _put(store, key, review)
    code, out = _run(mod, store, {"DRY_RUN": "1"}, capsys)
    assert code == 0 and [c.get("CLIP_ID") for c in calls] == [NV_UUID], out
    assert f"{NV}  clip {NV_UUID}  start 1 s, 10 s  1 failure(s) (1 at the review's event time)" in out
    assert f"left out nurec:{NUREC}: the review's labels leave no failure" in out and "pass" not in out


def test_the_start_records_each_job_s_transfer_run_and_cycle_close_takes_them(launcher, capsys):
    mod, calls = launcher
    store = _store()
    code, out = _run(mod, store, {}, capsys)
    gid = out.split("RUN_ID=", 1)[1].split()[0]
    doc = json.loads(store.objects[L.run_prefix("flywheel-generate", gid) + "generate.json"][0])
    t1, t2 = (f"transfer/{ulid_run(80 + i)}" for i in (1, 2))
    assert code == 0 and [(j["scene"], j["run"], j["started"]) for j in doc["jobs"]] == [
        (NV, t1, True),
        (f"nurec:{NUREC}", t2, True),
    ], out
    assert {c["RUN_TAG"] for c in calls} == {f"flywheel-generate:{gid}"} and doc["refused"][0]["scene"] == FILE_SCENE
    rj = json.loads(store.objects[L.run_prefix("flywheel-generate", gid) + "run.json"][0])
    assert {p["run_id"] for p in rj["parents"]} >= {REVIEW, MINE}
    view = lib_fw.generate_view(
        Reader(FakeAws(gpu={k: v[0] for k, v in store.objects.items()})), f"flywheel-generate/{gid}"
    )
    assert (
        view["transfer_runs"] == [j["run"] for j in doc["jobs"]] and view["review_run"] == f"flywheel-review/{REVIEW}"
    )

    for ref in view["transfer_runs"]:  # the jobs ended
        rid = ref.split("/")[1]
        _put(
            store,
            L.run_prefix("transfer", rid) + "run.json",
            {"stage": "transfer", "run_id": rid, "request": {"params": {"KEEP_CLASSES": "pedestrian"}}},
        )
        _put(
            store,
            L.run_prefix("transfer", rid) + "summary.json",
            {
                "samples": [
                    {
                        "clip_id": "c",
                        "preset": "real2real_rain",
                        "ok": True,
                        "verdict": "accept",
                        "lost_object": False,
                        "odd": {"match": True},
                    }
                ]
            },
        )
    code = mod.main(
        ["cycle"],
        {"REGION": REGION, "CYCLE_RUNS": f"flywheel-generate/{gid}", "DRY_RUN": "1"},
        lambda bucket, region: store,
    )
    out = capsys.readouterr().out
    assert code == 0 and f"generation  flywheel-generate/{gid}: 2 Transfer run(s)" in out, out
    built = mod.CY.build(
        [
            mod.read_run(mod.Bucket(store, BUCKET), mod.Bucket(store, BUCKET), r)
            for r in (f"flywheel-generate/{gid}", *view["transfer_runs"])
        ]
    )
    assert {g["generate"] for g in built["generation"]} == {f"flywheel-generate/{gid}"}


def test_a_physicalai_av_copy_keeps_its_clip_bound_and_never_becomes_an_ncore_sequence(launcher, capsys):
    mod, calls = launcher
    # 2 s + 16 s = 18 s in a 20 s clip: the 10 s window ends at the clip's end (start 10, not 13)
    code, out = _run(mod, _store(seq=PAV_SEQ, own=(16.0,)), {}, capsys)
    own = calls[1]
    assert code == 0 and (own["NCORE_S3"], own["NCORE_START_S"], "NCORE_OUT" in own) == (PAV_SEQ, "10", False), out
    # R-CONF here too
    assert f"nurec:{NUREC}  ncore {PAV_SEQ}  start 10 s, 10 s  1 failure(s)" in out, out
    assert not any(t in out for t in ("15.0", "16.0", "18.0", " 18 s"))
    assert "sync-ncore" not in out  # no job wrote an NCore sequence


def test_the_request_refuses_a_preset_that_is_not_there():
    assert lib_fw.generate_request(f"flywheel-review/{REVIEW}", "real2real_rain,real2real_rain", 8) == {
        "REVIEW_RUN": f"flywheel-review/{REVIEW}",
        "PRESET": "real2real_rain",
        "NCORE_SECONDS": "8",
    }
    with pytest.raises(lib_fw.BadKey, match="no scripts/transfer_presets/nope.json"):
        lib_fw.generate_request(f"flywheel-review/{REVIEW}", "nope")
