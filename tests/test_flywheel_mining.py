"""Failure mining and its review (scripts/flywheel/mining.py, bin/flywheel.py mine and review, `pai flywheel library
new`). Offline, on made-up records."""

import hashlib
import json
import re
import subprocess
import time

import pytest
import yaml
from click.testing import CliRunner

from aws_fakes import FakeAws, ulid_run
from helpers import ALPASIM_PIN, ROOT, alpasim_clone, load_module, run_python
from test_run_catalog import FakeStore, rc

from pipeline_cli import cli
from pipeline_cli.core import aws as core_aws
from pipeline_cli.lib import flywheel as lib_fw
from pipeline_cli.lib.reader import Reader
from stacks import layout as L

MINING = load_module("fw_mining_test", ROOT / "scripts/flywheel/mining.py")
REGION, BUCKET = "us-east-2", "gpu-bucket"
NV, NV_UUID = "clipgt-a1b2c3d4-0000-0000-0000-000000000000", "5e6f7a8b-0000-0000-0000-000000000000"
NUREC, LIB, PLAIN = ulid_run(40), ulid_run(41), ulid_run(42)
SPLIT = f"drive,set,scene\ndrive-c,gold,{NV}\ndrive-d,gold,nurec:{NUREC}\ndrive-a,train,nurec:{ulid_run(43)}\n"


def _put(store, key: str, doc) -> None:
    store.objects[key] = ((doc if isinstance(doc, bytes) else json.dumps(doc).encode()), '"x"', None)


def _launch(n: int, scenario: str, scene: str, status: str, rows: list, has_map=None) -> dict:
    """A launch of runs.json as scripts/alpasim_batch.py writes it; a row {"error": True} is a failed rollout."""
    rid = ulid_run(50 + n)
    return {
        "n": n,
        "scenario": scenario,
        "scene": scene,
        "driver": "alpamayo1_5",
        "repeat": 1,
        "status": status,
        "run_id": rid,
        "s3": f"s3://{BUCKET}/{L.run_prefix('alpasim', rid)}",
        "scene_env": {},
        "record": {"scene_has_map": has_map},
        "per_rollout": [
            {"metrics": {k: v for k, v in r.items() if k != "error"}, "error": bool(r.get("error"))} for r in rows
        ],
    }


def _store() -> FakeStore:
    """A gold library batch (an NVIDIA scene, a NuRec scene without a map, a failed launch) and a plain batch."""
    store = FakeStore(server_time=time.time())
    split = MINING.AL.load_split(ROOT / "split.csv", SPLIT.encode())
    lib = [
        _launch(1, "ped", NV, "OK", [{"collision_at_fault": 1.0, "progress": 0.123}, {"collision_at_fault": 0.0}]),
        _launch(
            2,
            "own",
            f"nurec:{NUREC}",
            "OK",
            [{"offroad": 1.0, "collision_at_fault": 0.0}, {"error": True}],
            has_map="0",
        ),
        _launch(3, "own", f"nurec:{NUREC}", "FAIL", []),
    ]
    folder = L.run_prefix("alpasim-batch", LIB)
    _put(
        store,
        folder + "run.json",
        {
            "stage": "alpasim-batch",
            "run_id": LIB,
            "params": {
                "library": "core",
                "library_version": "1",
                "library_sha256": "a" * 64,
                "split_sha256": split["sha256"],
                "split_set": "gold",
                "split_seal": split["seals"]["gold"],
            },
            "scenarios": [
                {"key": "core@1/ped", "odd": ["weather=rain", "weather=nope"]},
                {"key": "core@1/own", "odd": []},
            ],
        },
    )
    _put(store, folder + "runs.json", lib)
    _put(store, folder + "split.csv", SPLIT.encode())
    # the loaded NVIDIA scene (scripts/run_alpasim.sh record_nvidia_scenes) and the NuRec scene's source
    _put(
        store,
        L.run_prefix("alpasim", lib[0]["run_id"]) + "run.json",
        {"stage": "alpasim", "run_id": lib[0]["run_id"], "inputs": [{"name": f"scene:{NV}", "uuid": NV_UUID}]},
    )
    _put(
        store,
        L.run_prefix("nurec", NUREC) + "run.json",
        {"stage": "nurec", "run_id": NUREC, "inputs": [{"name": "dataset", "uri": f"s3://{BUCKET}/datasets/drive-d"}]},
    )
    folder = L.run_prefix("alpasim-batch", PLAIN)
    _put(store, folder + "run.json", {"stage": "alpasim-batch", "run_id": PLAIN, "params": {}})
    _put(
        store,
        folder + "runs.json",
        [
            _launch(4, "", "clipgt-b", "OK", [{"collision_front": 1.0, "collision_at_fault": 1.0}]),
            _launch(5, "", "clipgt-c", "OK", [{"wrong_lane": 1.0}]),
        ],
    )
    return store


@pytest.fixture
def launcher(monkeypatch):
    mod = load_module("flywheel_mining_launcher_test", ROOT / "bin/flywheel.py")
    mod.RC = rc  # so that the store's exceptions match
    monkeypatch.setattr(mod, "contract", lambda component, key, region: BUCKET)
    return mod


def _run(launcher, store, verb: str, env: dict, capsys) -> tuple[int, str, str | None]:
    """(exit code, output, RUN_ID or None); the data lake and the artifacts bucket are one store."""
    code = launcher.main([verb], {"REGION": REGION, **env}, lambda bucket, region: store)
    out = capsys.readouterr()
    rid = out.out.split("RUN_ID=", 1)[1].split()[0] if "RUN_ID=" in out.out else None
    return code, out.out + out.err, rid


def test_the_rules_come_from_the_metric_contract_and_a_rules_file_changes_them(tmp_path):
    rules = MINING.default_rules()
    assert all(MINING.CONTRACT["metrics"][m]["kind"] == "event" for m in MINING.EGO_TRIGGERS)
    row = lambda **m: {"metrics": m, "error": False}
    hits = lambda r, has_map, rs: MINING._hits(r, has_map, rs)[0]
    # a map metric fires only on a scene with a map; a failed rollout is a failure of its own
    assert hits(row(collision_at_fault=1.0, offroad=1.0), False, rules) == {"collision_at_fault": 1.0}
    assert hits({"metrics": {}, "error": True}, True, rules) == {MINING.FAILED: None}
    # a collision needs another road user in the scored window: a null obstacle distance (results-summary.json) or
    # actors_seen false (runs.json) means none
    alone = MINING._rows(
        [{"metrics": {"collision_at_fault": 1.0, "safety_monitor_triggered": 1.0, "min_distance_to_obstacle_m": None}}]
    )[0]
    assert alone["actors_seen"] is False and hits(alone, True, rules) == {"safety_monitor_triggered": 1.0}
    f = tmp_path / "rules.yaml"
    f.write_text(
        "mine_rules:\n  version: 2\n  failed_rollouts: false\n  metrics:\n    wrong_lane: {skip: true}\n"
        "    progress: {worse_than: 0.5}\n"
    )
    got = MINING.load_rules(f)
    assert "wrong_lane" not in got["metrics"] and got["metrics"]["progress"] == {"worse_than": 0.5}
    assert hits(row(progress=0.2, wrong_lane=1.0), True, got) == {"progress": 0.2}
    assert hits({"metrics": {}, "error": True}, True, got) == {}
    for bad, why in (
        ("    nope: {worse_than: 1}\n", "not a metric"),
        ("    collision_any: {worse_than: 1}\n", "below 1"),
        ("    progress: {max: 1}\n", "worse_than"),
        ("    progress: {worse_than: x}\n", "finite"),
    ):
        f.write_text("mine_rules:\n  version: 2\n  metrics:\n" + bad)
        with pytest.raises(MINING.Refused, match=why):
            MINING.load_rules(f)
    # only version 2 is read
    for version in ("  version: 1\n", "  version: 3\n", "  version: true\n", '  version: "2"\n', ""):
        f.write_text(f"mine_rules:\n{version}  metrics:\n    progress: {{worse_than: 0.5}}\n")
        with pytest.raises(MINING.Refused, match=re.escape("only version 2 is read; set version: 2")):
            MINING.load_rules(f)
    # the template of docs/flywheel-ops.md
    assert MINING.load_rules(ROOT / "scripts/flywheel/mine.example.yaml")["metrics"]


def test_default_mining_triggers_on_the_ego_s_own_events_and_keeps_other_contacts_as_context(tmp_path):
    """fell_behind needs a logged drive of MIN_GT_DISTANCE_M. The plan prints no value."""
    rules, example = MINING.default_rules(), MINING.load_rules(ROOT / "scripts/flywheel/mine.example.yaml")
    rear = {
        "metrics": {
            "collision_any": 1.0,
            "collision_rear": 1.0,
            "collision_front": 0.0,
            "collision_lateral": 0.0,
            "collision_at_fault": 0.0,
            "progress_clipped_rel": 0.123,
            "min_distance_to_obstacle_m": 0.0,
        },
        "error": False,
        "actors_seen": True,
    }
    assert MINING._hits(rear, True, rules) == (
        {},
        {"metrics": {"collision_any": 1.0, "collision_rear": 1.0}, "cut_short_by": "collision_rear"},
        [MINING.REAR_ONLY],
        [],
    )
    assert MINING._hits(rear, True, example)[0] == {}
    f = tmp_path / "rules.yaml"
    f.write_text("mine_rules:\n  version: 2\n  metrics:\n    collision_rear: {worse_than: 0}\n")
    assert MINING._hits(rear, True, MINING.load_rules(f))[0] == {"collision_rear": 1.0}
    # "not at fault" only when the rear contact alone made the failure
    ego = {**rear["metrics"], "safety_monitor_triggered": 1.0}
    for m, got_rules, said in ((rear["metrics"], MINING.load_rules(f), True), (ego, rules, False)):
        doc = MINING.mine(MINING.batch_launches([_launch(1, "", "clipgt-b", "OK", [m])]), got_rules)
        MINING.seal(doc, None, None)
        assert MINING.rear_contact_only(doc["scenes"][0]["failures"][0]) is said
        assert ("rear contact only, not at fault" in "\n".join(MINING.lines(doc))) is said
    front = {"collision_any": 1.0, "collision_front": 1.0, "collision_at_fault": 1.0}
    doc = MINING.mine(MINING.batch_launches([_launch(1, "", "clipgt-b", "OK", [front, rear["metrics"]])]), rules)
    MINING.seal(doc, None, None)
    (s,) = doc["scenes"]
    assert s["metrics"] == ["collision_at_fault"] and len(s["failures"]) == 1 and doc["counts"]["context_only"] == 1
    out = "\n".join(MINING.lines(doc))
    assert (
        "triggers: collision_at_fault, offroad, left_corridor_laterally, wrong_lane, safety_monitor_triggered, "
        "left_logged_path, failed_rollout"
    ) in out
    assert "off the logged path): 1 rollout(s)" in out and "0.123" not in out
    near = MINING.AL.MIN_GT_DISTANCE_M
    behind = {"metrics": {"progress_rel": 0.3, "gt_dist_traveled_m": near}, "error": False}
    still = {"metrics": {"progress_rel": 0.3, "gt_dist_traveled_m": near - 1.0}, "error": False}
    assert MINING._hits(behind, True, rules)[0] == {}
    got, _, classes, _ = MINING._hits(behind, True, example)
    assert (got, classes) == ({MINING.FELL_BEHIND: 0.3}, [MINING.FELL_BEHIND])
    assert MINING._hits(still, True, example)[0] == {}
    for bad, why in (("{progress_rel_below: 0}", "above 0"), ("{below: 0.5}", "progress_rel_below")):
        f.write_text(f"mine_rules:\n  version: 2\n  fell_behind: {bad}\n")
        with pytest.raises(MINING.Refused, match=why):
            MINING.load_rules(f)


def test_a_rollout_whose_scoring_stopped_off_the_logged_path_is_mined_for_review(tmp_path):
    """Scoring stops MAX_DIST_TO_GT_M off the logged path. With the rule off, the cut is context."""
    mc = MINING.MC
    cut = {"dist_to_gt_trajectory": 6.0, "duration_frac_20s": 0.3, "collision_at_fault": 0.0}
    near = {**cut, "dist_to_gt_trajectory": mc.MAX_DIST_TO_GT_M - 0.1}
    assert [mc.scoring_cut(m) for m in (cut, near, {}, {"dist_to_gt_trajectory": True})] == [True, False, None, None]
    assert (mc.scored_s(cut), mc.scored_s({})) == (6.0, None)

    def row(m: dict, facts=None) -> dict:
        return {"metrics": m, "error": False, "actors_seen": True, **({"facts": facts} if facts else {})}

    rules = MINING.default_rules()
    assert MINING._hits(row(cut), True, rules) == (
        {MINING.LEFT_PATH: 6.0},
        {"cut_short_by": "dist_to_gt_trajectory"},
        [MINING.LEFT_PATH],
        [],
    )
    assert MINING._hits(row(near), True, rules)[0] == {}
    facts = {"events": {"first_us": 0, "handover_us": 1_700_000, "last_us": 7_700_000, "step_us": 100_000}}
    assert MINING._cue(row(cut, facts), {MINING.LEFT_PATH: 6.0}, None) == {
        "times": {MINING.LEFT_PATH: {"at_s": 6.0, "video_s": 7.7}},
        "at_s": 6.0,
        "video_s": 7.7,
    }
    # a batch row holds its facts in the checked form (alpasim_batch.read_results)
    ev = {**facts["events"], "v": 2, "metrics": {}, "n_frames": 120, "spans": {}}
    one = MINING.RF.entry({"clipgt_id": "clipgt-z", "rollout_id": "r0", "events": ev, "motion": None})
    (got,) = MINING._rows([{"metrics": cut, "clipgt_id": "clipgt-z", "rollout_id": "r0", "facts": one}])
    assert MINING._cue(got, {MINING.LEFT_PATH: 6.0}, None)["times"] == {MINING.LEFT_PATH: {"at_s": 6.0, "video_s": 7.7}}
    # a crash after the cut is context, but the review starts there
    crash = [[90, 95, False]]
    ev2 = {**ev, "v": 2, "n_frames": 120, "spans": {"collision_front": crash, "collision_at_fault": crash}}
    late = MINING.RF.entry({"clipgt_id": "clipgt-z", "rollout_id": "r0", "events": ev2, "motion": None})
    (got,) = MINING._rows([{"metrics": cut, "clipgt_id": "clipgt-z", "rollout_id": "r0", "facts": late}])
    at = {"at_s": 7.3, "video_s": 9.0}
    assert MINING._hits(got, True, rules)[1]["after_cut"] == {"collision_front": at, "collision_at_fault": at}
    cue = MINING._cue(got, {MINING.LEFT_PATH: 6.0}, None)
    assert (cue["at_s"], cue["video_s"], cue["times"][MINING.LEFT_PATH]) == (7.3, 9.0, {"at_s": 6.0, "video_s": 7.7})
    assert lib_fw._cue_of(cue)["metric"] == "collision_at_fault"
    launch = _launch(1, "", "clipgt-z", "OK", [cut])
    launch["per_rollout"][0].update({"clipgt_id": "clipgt-z", "rollout_id": "r0", "facts": late})
    doc = MINING.mine(MINING.batch_launches([launch]), rules)
    MINING.seal(doc, None, None)
    out = "\n".join(MINING.lines(doc))
    assert "not scored, after the scoring stopped: collision_at_fault, collision_front" in out and "7.3" not in out
    f = tmp_path / "rules.yaml"
    for text, on in (
        ("left_logged_path: false\n", False),
        ("defaults: false\n", False),
        ("defaults: false\n  left_logged_path: true\n", True),
    ):
        f.write_text(f"mine_rules:\n  version: 2\n  {text}")
        got = MINING.load_rules(f)
        assert (MINING.LEFT_PATH in MINING.triggers(got)) is on
    hits, context, _, _ = MINING._hits(row(cut), True, got)
    assert hits == {MINING.LEFT_PATH: 6.0} and context == {"cut_short_by": "dist_to_gt_trajectory"}
    f.write_text("mine_rules:\n  version: 2\n  left_logged_path: false\n")
    assert MINING._hits(row(cut), True, MINING.load_rules(f))[:2] == ({}, {"cut_short_by": "dist_to_gt_trajectory"})
    f.write_text("mine_rules:\n  version: 2\n  left_logged_path: maybe\n")
    with pytest.raises(MINING.Refused, match="true or false"):
        MINING.load_rules(f)


def test_an_all_of_group_triggers_only_when_every_limit_breaks(tmp_path, monkeypatch):
    """On a rear_only rollout, a progress limit counts only in a group with rear_only: {is: true}."""
    f = tmp_path / "rules.yaml"
    group = (
        "{name: at-fault-behind, limits: {collision_at_fault: {worse_than: 0}, fell_behind: {progress_rel_below: 0.5}}}"
    )
    f.write_text(f"mine_rules:\n  version: 2\n  defaults: false\n  all_of:\n    - {group}\n")
    rules = MINING.load_rules(f)
    both = {
        "collision_any": 1.0,
        "collision_front": 1.0,
        "collision_at_fault": 1.0,
        "progress_rel": 0.25,
        "gt_dist_traveled_m": 20.0,
    }
    rows = [
        both,
        {**both, "progress_rel": 0.9},
        {**both, "collision_any": 0.0, "collision_front": 0.0, "collision_at_fault": 0.0},
    ]
    doc = MINING.mine(MINING.batch_launches([_launch(1, "", "clipgt-b", "OK", rows)]), rules)
    MINING.seal(doc, None, None)
    (s,) = doc["scenes"]
    (fail,) = s["failures"]
    assert (fail["rollout"], fail["groups"], fail["metrics"]) == (
        0,
        ["at-fault-behind"],
        {"collision_at_fault": 1.0, MINING.FELL_BEHIND: 0.25},
    )
    out = "\n".join(MINING.lines(doc))
    assert "all of at-fault-behind (collision_at_fault and fell_behind): 1 failure(s)" in out
    assert "; all of at-fault-behind;" in out and "0.25" not in out
    assert MINING.group_counts(doc) == [("at-fault-behind", ["collision_at_fault", "fell_behind"], 1)]
    assert MINING._hits({"metrics": both, "error": False, "actors_seen": False}, True, rules)[0] == {}
    off_log = "progress_clipped_rel: {worse_than: 0.5}, dist_to_gt_trajectory: {worse_than: 2.0}"
    f.write_text(
        f"mine_rules:\n  version: 2\n  defaults: false\n  all_of:\n"
        f"    - {{name: off-log, limits: {{{off_log}}}}}\n"
        f"    - {{name: rear-off-log, limits: {{{off_log}, rear_only: {{is: true}}}}}}\n"
    )
    rear_rules, late = MINING.load_rules(f), {"progress_clipped_rel": 0.1, "dist_to_gt_trajectory": 5.0}
    rear = {"metrics": {"collision_any": 1.0, "collision_rear": 1.0, **late}, "error": False, "actors_seen": True}
    front = {"metrics": {"collision_any": 1.0, "collision_front": 1.0, **late}, "error": False, "actors_seen": True}
    assert MINING._hits(rear, True, rear_rules)[0::3] == (late, ["rear-off-log"])
    assert MINING._hits(front, True, rear_rules)[0::3] == (late, ["off-log"])
    one = "{name: a, limits: {collision_at_fault: {worse_than: 0}}}"
    unknown = "{name: a, limits: {collision_at_fault: {worse_than: 0}, nope: {worse_than: 1}}}"
    for version, groups, why in (
        (2, [one], "2 to 8 limits"),
        (2, [unknown], "not a metric"),
        (2, [group, group.replace("fell_behind", "offroad").replace("progress_rel_below", "worse_than")], "twice"),
        (2, [group.replace("}}}", "}, rear_only: {is: false}}}")], "give {is: true}"),
        (1, [group], "only version 2 is read; set version: 2"),
    ):
        f.write_text(f"mine_rules:\n  version: {version}\n  all_of:\n" + "".join(f"    - {g}\n" for g in groups))
        with pytest.raises(MINING.Refused, match=re.escape(why)):
            MINING.load_rules(f)
    example = ROOT / "scripts/flywheel/mine.example.yaml"
    with_yaml = MINING.load_rules(example)
    monkeypatch.setattr(MINING.MY, "load", MINING.MY.mini_yaml)  # a CLI without PyYAML
    assert MINING.load_rules(example) == with_yaml and with_yaml["all_of"]


def test_the_default_triggers_and_the_fell_behind_guard_are_alpasim_s():
    clone = alpasim_clone()
    if clone is None:
        pytest.skip(f"no local AlpaSim clone with {ALPASIM_PIN[:12]} (set ALPASIM_CLONE); nothing is fetched")

    def show(p: str) -> str:
        return subprocess.run(
            ["git", "-C", str(clone), "show", f"{ALPASIM_PIN}:{p}"], capture_output=True, text=True, check=True
        ).stdout

    proc = show("src/eval/src/eval/aggregation/processing.py")
    assert re.search(
        r'event=\(pl\.col\("collision_front"\) > 0\.0\) \| \(pl\.col\("collision_lateral"\) > 0\),\s+'
        r'name="collision_at_fault"',
        proc,
    )
    assert re.search(
        r'event=\(pl\.col\("collision_any"\) > 0\.0\) \| \(pl\.col\("offroad"\) > 0\.0\),\s+'
        r'name="offroad_or_collision"',
        proc,
    )
    assert 'RemoveTimestepsAfterEvent(pl.col("offroad_or_collision") > 0.0)' in proc
    base = show("src/wizard/configs/base_config.yaml")
    assert f"min_gt_distance_for_full_score_m: {MINING.AL.MIN_GT_DISTANCE_M}" in base


def test_mine_plans_the_failure_set_without_values_and_never_trains_a_sealed_scene(launcher, tmp_path, capsys):
    store = _store()
    rules = tmp_path / "rules.yaml"  # a continuous rule, so that a value other than 0 or 1 triggers
    rules.write_text("mine_rules:\n  version: 2\n  metrics:\n    progress: {worse_than: 0.5}\n")
    env = {"SOURCE": f"alpasim-batch/{LIB}", "RULES": str(rules)}
    code, out, _ = _run(launcher, store, "mine", {**env, "DRY_RUN": "1"}, capsys)
    assert code == 0 and store.puts == [], out
    assert "2 scene(s) with a failure: 2 of 4 rollout(s) in 2 of 3 launch(es)" in out
    assert f"{NV}  1 failure(s): collision_at_fault, progress; held out" in out
    assert f"nurec:{NUREC}  1 failure(s): {MINING.FAILED}; held out" in out and "not read: alpasim/" in out
    # map rules on a scene without a map are not evaluable, not an empty result
    assert f"nurec:{NUREC}  not evaluable: offroad, wrong_lane (NO_MAP)" in out and f"{NV}  not evaluable" not in out
    assert "0.123" not in out  # R-CONF: names and counts, never a value

    code, out, mid = _run(launcher, store, "mine", env, capsys)
    assert code == 0 and mid, out
    doc = json.loads(store.objects[L.run_prefix("flywheel-mine", mid) + "failures.json"][0])
    nv, own = doc["scenes"]
    assert (nv["uuid"], nv["odd"], nv["training"], nv["drives"]) == (NV_UUID, ["weather=rain"], False, ["drive-c"])
    assert nv["failures"][0]["metrics"] == {"collision_at_fault": 1.0, "progress": 0.123}
    assert nv["failures"][0]["videos"].endswith("/videos/")
    assert (own["sources"], own["training"]) == (["datasets/drive-d"], False)
    rj = json.loads(store.objects[L.run_prefix("flywheel-mine", mid) + "run.json"][0])
    assert rj["status"] == "SUCCEEDED" and [p["run_id"] for p in rj["parents"]] == [LIB]
    assert json.loads(store.objects[L.status_key("flywheel-mine", mid)][0])["status"] == "succeeded"
    assert "0.123" not in out
    # the register lists the drives, so the erase of a drive finds the run
    reg = json.loads(store.objects[L.register_key(mid)][0])
    assert (reg["parents"], reg["drive_ids"]) == ([f"nurec/{NUREC}"], ["drive-c", "drive-d"])
    # a held-out scene is never kept; a drop of it is a judgment that the review keeps
    n = len(store.puts)
    code, out, _ = _run(launcher, store, "review", {"MINE_RUN": f"flywheel-mine/{mid}", "KEEP": NV}, capsys)
    assert code == 2 and "held out" in out and len(store.puts) == n
    code, out, rid = _run(launcher, store, "review", {"MINE_RUN": mid, "DROP": f"{NV}:simulator-artefact"}, capsys)
    assert code == 0 and "complete: every training candidate is decided" in out
    assert json.loads(store.objects[L.register_key(rid)][0])["drive_ids"] == ["drive-c", "drive-d"]


def test_mine_refuses_a_batch_whose_split_lost_its_seal(launcher, capsys):
    """A split.csv that moves a gold scene to train, or none, could make a held-out scene a training candidate."""
    store = _store()
    key = L.run_prefix("alpasim-batch", LIB) + "split.csv"
    _put(store, key, SPLIT.replace("drive-d,gold", "drive-d,train").encode())
    code, out, _ = _run(launcher, store, "mine", {"SOURCE": f"alpasim-batch/{LIB}"}, capsys)
    assert code == 2 and "does not give the seal" in out and store.puts == [], out
    del store.objects[key]
    code, out, _ = _run(launcher, store, "mine", {"SOURCE": f"alpasim-batch/{LIB}"}, capsys)
    assert code == 2 and "no readable split.csv" in out and store.puts == [], out


def test_mine_reads_one_alpasim_run_and_leaves_out_what_is_not_the_drivers(launcher, capsys):
    """A batch's consistency launches and suite items are not read, as the gates leave them out."""
    store, rid = _store(), ulid_run(60)
    folder = L.run_prefix("alpasim", rid)
    record = {
        "stage": "alpasim",
        "run_id": rid,
        "status": "SUCCEEDED",
        "inputs": [{"name": "scene:clipgt-zz", "uuid": NV_UUID}],
        "params": {"scene_ids": "clipgt-zz", "driver": "alpamayo1_5"},
    }
    _put(store, folder + "run.json", record)
    _put(
        store,
        folder + "aggregate/results-summary.json",
        {
            "rollouts": [
                {"metrics": {"collision_at_fault": 1.0}},
                {"metrics": {"error": True}},
                {"metrics": {"collision_at_fault": 0}},
            ]
        },
    )
    code, out, mid = _run(launcher, store, "mine", {"SOURCE": f"alpasim/{rid}"}, capsys)
    assert code == 0 and f"clipgt-zz  2 failure(s): collision_at_fault, {MINING.FAILED}; not checked" in out, out
    (s,) = json.loads(store.objects[L.run_prefix("flywheel-mine", mid) + "failures.json"][0])["scenes"]
    assert (s["uuid"], s["training"], len(s["failures"])) == (NV_UUID, None, 2)
    for params in ({"scene_ids": "clipgt-a clipgt-b"}, {"suite": "public_2507"}):
        _put(store, folder + "run.json", {**record, "params": params})
        code, out, _ = _run(launcher, store, "mine", {"SOURCE": f"alpasim/{rid}"}, capsys)
        assert code == 2 and "an alpasim run of one scene" in out, out
    hit = [{"collision_at_fault": 1.0}]
    doc = MINING.mine(
        MINING.batch_launches(
            [
                {**_launch(1, "rep", f"nurec:{NUREC}", "OK", hit), "consistency": True, "ego": "logged"},
                _launch(2, "", "suite:public_2507", "OK", hit),
                _launch(3, "", "clipgt-b", "OK", hit),
                {**_launch(4, "", "clipgt-c", "OK", hit), "renderer": "omnidreams"},
            ]
        ),
        MINING.default_rules(),
    )
    MINING.seal(doc, None, None)
    assert [s["key"] for s in doc["scenes"]] == ["clipgt-b"]
    assert [x["reason"] for x in doc["not_read"]] == [MINING.LOGGED_SKIP, MINING.SUITE_SKIP, MINING.WORLD_SKIP]
    assert "(the ego replays the log" in "\n".join(MINING.lines(doc))
    # on a world model's frames the events are not the driver's on the scene
    _put(store, folder + "run.json", {**record, "params": {**record["params"], "renderer": "omnidreams"}})
    code, out, _ = _run(launcher, store, "mine", {"SOURCE": f"alpasim/{rid}", "DRY_RUN": "1"}, capsys)
    assert code == 0 and "clipgt-zz  2 failure(s)" not in out and "generated frames" in out, out


def test_each_failure_names_its_rollout_s_video_and_the_time_of_its_event(launcher, tmp_path, capsys):
    """The plan prints only counts, and the review plays only that rollout's folder. The pinned AlpaSim names a
    rollout's scene by its scene_key (<clip>@t0=<start>), in its folders too."""
    key = "clipgt-zz@t0=AUTO"
    store, rid = _store(), ulid_run(61)
    folder = L.run_prefix("alpasim", rid)
    _put(
        store,
        folder + "run.json",
        {
            "stage": "alpasim",
            "run_id": rid,
            "status": "SUCCEEDED",
            "params": {"scene_ids": "clipgt-zz", "driver": "alpamayo1_5"},
        },
    )
    _put(
        store,
        folder + "aggregate/results-summary.json",
        {
            "rollouts": [
                {
                    "scene_key": key,
                    "rollout_id": "r0",
                    "metrics": {"collision_at_fault": 1.0, "collision_front": 1.0},
                },
                {"scene_key": key, "rollout_id": "r1", "metrics": {"progress": 0.1}},
                {
                    "scene_key": key,
                    "rollout_id": "r2",
                    "metrics": {"collision_any": 1.0, "collision_rear": 1.0},
                },
            ]
        },
    )

    def facts(rollout: str, events: dict, no_motion: bool) -> dict:
        return {
            "clipgt_id": key,
            "rollout_id": rollout,
            "events": {
                "v": 2,
                "first_us": 0,
                "handover_us": 1_700_000,
                "last_us": 5_200_000,
                "step_us": 100_000,
                "metrics": events,
                "n_frames": 60,
                "spans": {},
            },
            "motion": {"v": 1, "driven_m": 0.2, "logged_min_m": 9.0, "no_motion": no_motion},
        }

    _put(
        store,
        folder + "rollout-facts.json",
        {
            "v": 1,
            "rollouts": [
                facts("r0", {"collision_at_fault": {"t_us": 5_200_000, "index": 52}}, False),
                facts("r1", {}, True),
                facts("r2", {}, True),
            ],
        },
    )
    rules = tmp_path / "rules.yaml"
    rules.write_text(
        "mine_rules:\n  version: 2\n  all_of:\n"
        "    - {name: stuck, limits: {no_motion: {is: true}, progress: {worse_than: 0.5}}}\n"
        "    - {name: stuck-rear, limits: {rear_only: {is: true}, no_motion: {is: true}}}\n"
    )
    code, out, mid = _run(launcher, store, "mine", {"SOURCE": f"alpasim/{rid}", "RULES": str(rules)}, capsys)
    assert code == 0 and "event times: 1 of 3 failure(s)" in out and "3.5" not in out and "5.2" not in out, out
    (s,) = json.loads(store.objects[L.run_prefix("flywheel-mine", mid) + "failures.json"][0])["scenes"]
    hit, stuck, rear = s["failures"]
    assert (rear["groups"], rear["metrics"], MINING.rear_contact_only(rear)) == (
        ["stuck-rear"],
        {MINING.REAR_ONLY: None, MINING.NO_MOTION: None},
        False,
    )
    rj = json.loads(store.objects[L.run_prefix("flywheel-mine", mid) + "run.json"][0])
    body = store.objects[folder + "rollout-facts.json"][0]
    assert {
        "uri": f"s3://{BUCKET}/{folder}rollout-facts.json",
        "name": "rollout_facts",
        "sha256": hashlib.sha256(body).hexdigest(),
    }.items() <= next(e for e in rj["inputs"] if e["name"] == "rollout_facts").items()
    assert hit["video"] == f"s3://{BUCKET}/{folder}videos/{key}/r0/"
    assert (hit["times"], hit["at_s"], hit["video_s"]) == (
        {"collision_at_fault": {"at_s": 3.5, "video_s": 5.2}},
        3.5,
        5.2,
    )
    # facts without an event: generate names that cause
    assert (stuck["groups"], stuck["classes"], "at_s" in stuck, stuck.get("facts")) == (
        ["stuck"],
        [MINING.NO_MOTION],
        False,
        True,
    )
    gpu = {k: v[0] for k, v in store.objects.items()}
    for r in ("r0", "r1"):
        gpu[f"{folder}videos/{key}/{r}/{key}_{r}_front_default.mp4"] = b"made up"
    reader = Reader(FakeAws(gpu=gpu))
    view = lib_fw.review_view(reader, f"flywheel-mine/{mid}")
    (scene,) = view["scenes"]
    assert {MINING.REAR_ONLY, MINING.NO_MOTION} <= set(scene["metrics"])
    first, second, _ = scene["rollouts"]
    # a label takes the rules that fired (its trigger) and the video's length (events v2)
    assert first == {
        "run": f"alpasim/{rid}",
        "rollout": 0,
        "video": f"{folder}videos/{key}/r0/",
        "metric": "collision_at_fault",
        "at_s": 3.5,
        "video_s": 5.2,
        "fired": ["collision_at_fault"],
        "video_len_s": 6.0,  # 60 frames at 100 ms
    }
    assert (second["rollout"], second["metric"], second["video_s"], "stuck" in second["fired"]) == (1, None, None, True)
    # the rollout judge's closed lists
    assert (view["label_lists"]["outcomes"], view["label_lists"]["faults"]) == (
        ["pass", "fail", "cannot-tell"],
        ["ego", "unclear"],
    )
    assert "collision" in view["label_lists"]["modes"]
    assert lib_fw.rollout_video(reader, first["video"])["key"] == f"{first['video']}{key}_r0_front_default.mp4"
    with pytest.raises(lib_fw.BadKey):
        lib_fw.rollout_video(reader, f"{folder}videos/{key}/../")


def test_a_review_keeps_and_drops_candidates_and_an_undecided_one_blocks_training(launcher, capsys):
    store = _store()
    code, out, mid = _run(launcher, store, "mine", {"SOURCE": f"alpasim-batch/{PLAIN}"}, capsys)
    assert code == 0 and "split: none (training scenes not checked)" in out
    ref = {"MINE_RUN": f"flywheel-mine/{mid}"}
    n = len(store.puts)
    for bad, why in (
        ({"KEEP": "clipgt-z"}, "not a scene of this failure set"),
        ({"KEEP": "clipgt-b", "DROP": "clipgt-b:map-problem"}, "decided twice"),
        ({"DROP": "clipgt-b:other"}, "needs --note"),
        ({"DROP": "clipgt-b:boring"}, "SCENE:REASON"),
        ({}, "at least one scene"),
    ):
        code, out, _ = _run(launcher, store, "review", {**ref, **bad}, capsys)
        assert code == 2 and why in out, out
    assert len(store.puts) == n
    code, out, rid = _run(launcher, store, "review", {**ref, "KEEP": "clipgt-b"}, capsys)
    assert code == 0 and "undecided clipgt-c" in out and "not complete" in out
    doc = json.loads(store.objects[L.run_prefix("flywheel-review", rid) + "review.json"][0])
    assert (doc["kept"], doc["undecided"], doc["complete"]) == (
        [{"scene": "clipgt-b", "key": "clipgt-b"}],
        ["clipgt-c"],
        False,
    )
    code, out, rid = _run(
        launcher,
        store,
        "review",
        {**ref, "KEEP": "clipgt-b", "DROP": "clipgt-c:other", "NOTE": "the lane map is wrong there"},
        capsys,
    )
    doc = json.loads(store.objects[L.run_prefix("flywheel-review", rid) + "review.json"][0])
    assert code == 0 and doc["complete"] and doc["dropped"][0]["reason"] == "other"
    rj = json.loads(store.objects[L.run_prefix("flywheel-review", rid) + "run.json"][0])
    assert [p["run_id"] for p in rj["parents"]] == [mid]


def test_a_review_labels_single_rollouts_and_refuses_a_line_by_its_number(launcher, tmp_path, capsys):
    store = _store()
    _, _, mid = _run(launcher, store, "mine", {"SOURCE": f"alpasim-batch/{PLAIN}"}, capsys)
    key = L.run_prefix("flywheel-mine", mid) + "failures.json"
    failures = json.loads(store.objects[key][0])
    next(s for s in failures["scenes"] if s["key"] == "clipgt-b")["failures"][0]["video_len_s"] = 8.0
    _put(store, key, failures)
    b, c = (f"alpasim/{ulid_run(n)}" for n in (54, 55))
    fail = {"launch": b, "rollout": 0, "outcome": "fail", "mode": "collision", "fault": "ego", "video_s": 2.5}
    fail["note"] = "brakes late"
    wrong = {"launch": c, "rollout": 0, "outcome": "pass", "trigger": "wrong_lane"}
    path = tmp_path / "labels.jsonl"
    env = {"MINE_RUN": f"flywheel-mine/{mid}", "KEEP": "clipgt-b", "LABELS_FILE": str(path)}
    n = len(store.puts)
    for bad, why in (
        ({**fail, "rollout": 3}, f"line 2: {b} rollout 3 is not a failure of this failure set"),
        ({**fail, "video_s": 9.0}, "line 2: video_s is after the end of the rollout's video"),
        ({"launch": b, "rollout": 0, "video_s": 2.5}, "line 2: the outcome is one of"),
        ({**fail, "mode": "nope"}, "line 2: a fail needs its mode"),  # last: review_request reads it below
    ):
        path.write_text(json.dumps(wrong) + "\n" + json.dumps(bad) + "\n")
        code, out, _ = _run(launcher, store, "review", env, capsys)
        assert code == 2 and why in out, out
    assert len(store.puts) == n
    with pytest.raises(lib_fw.BadKey, match="line 2: a fail needs its mode"):  # the CLI checks the form first
        lib_fw.review_request(env["MINE_RUN"], labels_file=str(path))
    path.write_text(json.dumps(fail) + "\n" + json.dumps(wrong) + "\n")
    assert lib_fw.review_request(env["MINE_RUN"], labels_file=str(path))["LABELS_FILE"] == str(path)
    code, out, rid = _run(launcher, store, "review", env, capsys)
    want = "labels 2 rollout(s) of 2 scene(s): 1 with an event time, 1 naming the rule that fired wrongly"
    assert code == 0 and want in out and "brakes late" not in out and "2.5" not in out, out
    doc = json.loads(store.objects[L.run_prefix("flywheel-review", rid) + "review.json"][0])
    assert doc["labels"] == [
        {"key": "clipgt-b", **fail, "trigger": None},
        {"key": "clipgt-c", **wrong, "mode": None, "fault": None, "video_s": None, "note": None},
    ]


def _plan(tmp_path, text: str) -> subprocess.CompletedProcess:
    """`launch alpasim-batch <file> --plan` of a library next to its split, without AWS."""
    (tmp_path / "split.csv").write_text(SPLIT)
    path = tmp_path / "lib.yaml"
    path.write_text(text)
    return run_python(ROOT / "scripts/alpasim_batch.py", path, "--plan", capture_output=True, text=True, timeout=60)


def _library_new(*words: str):
    return CliRunner().invoke(cli.root, ["flywheel", "library", "new", *words, "--region", REGION])


def test_library_new_prints_a_library_that_the_batch_plans(launcher, tmp_path, capsys, monkeypatch):
    store = _store()
    _, _, mid = _run(launcher, store, "mine", {"SOURCE": f"alpasim-batch/{LIB}"}, capsys)
    clip, other = L.clip_file("own", "drive-d", 3, "front"), L.clip_file("own", "drive-x", 1, "front")
    search = ulid_run(44)
    tags = {
        "clips": {
            "front.mp4": {
                "tags": {"tag_weather": "rain", "tag_road_type": "unknown", "tag_critical_objects": ["pedestrian"]}
            }
        }
    }
    aws = FakeAws(
        gpu={k: v[0] for k, v in store.objects.items()},
        lake={
            L.run_prefix("search-query", search) + "result.json": json.dumps(
                {
                    "hits": [
                        {"id": other, "clip_s3": f"s3://lake-bucket/{other}"},
                        {"id": clip, "clip_s3": f"s3://lake-bucket/{clip}"},
                    ]
                }
            ).encode(),
            clip[: -len("mp4")] + "tags.json": json.dumps(tags).encode(),
        },
    )
    monkeypatch.setattr(core_aws, "session", lambda env, *_a, **_k: aws)
    (tmp_path / "split.csv").write_text(SPLIT)

    def new(*words: str):
        r = _library_new(*words, "--split", str(tmp_path / "split.csv"))
        assert r.exit_code == 0, r.output
        return r.stdout, r.stderr

    text, _ = new("--mine-run", f"flywheel-mine/{mid}")
    assert f'uuid: "{NV_UUID}"' in text and "odd: [weather=rain]" in text and "- metric: collision_at_fault" in text
    assert "set: gold" in text and f'"nurec:{NUREC}"' in text
    r = _plan(tmp_path, text)
    assert r.returncode == 0, r.stdout + r.stderr
    text, err = new("--search-run", search, "--name", "rainy")
    assert 'name: "rainy"' in text and f'"nurec:{NUREC}"' in text and NV not in text
    assert "odd: [weather=rain, critical_objects=pedestrian]" in text and "drive drive-x has no NuRec" in err
    r = _plan(tmp_path, text)
    assert r.returncode == 0, r.stdout + r.stderr
    # no scene left: the error keeps the notes on what to reconstruct
    (tmp_path / "split2.csv").write_text(f"drive,set,scene\ndrive-c,gold,{NV}\n")
    r = _library_new("--search-run", search, "--split", str(tmp_path / "split2.csv"))
    assert r.exit_code == 1 and "no scene of" in r.stderr and "drive drive-x has no NuRec" in r.stderr, r.output


def test_library_new_keeps_each_driver_of_the_mined_batch(tmp_path):
    """AlpaGym weights and a Policy candidate's plugin stay driver entries, not driver configs, so that the batch
    reads the same label again."""
    labels = ["vavam", f"alpamayo1_5@alpagym:{ulid_run(47)}", f"my_driver@candidate:{ulid_run(48)}"]
    (tmp_path / "split.csv").write_text(SPLIT)
    text, _ = MINING.skeleton(
        [{"scene": f"nurec:{NUREC}", "uuid": None, "odd": [], "from": "1 failure(s)"}],
        MINING.AL.load_split(tmp_path / "split.csv"),
        name="mined",
        source=f"flywheel-mine/{ulid_run(49)}",
        cli="pai",
        drivers=labels,
    )
    AB = load_module("ab_mining_skeleton_test", ROOT / "scripts/alpasim_batch.py")
    assert AB.driver_entries(yaml.safe_load(text)["defaults"]["drivers"], 0) == labels


def test_library_new_keeps_a_transfer_variant_only_when_it_counts(launcher, tmp_path, capsys, monkeypatch):
    """A Cosmos 3 sequence has no variant checks, so its scene stays."""
    store = _store()
    _, _, mid = _run(launcher, store, "mine", {"SOURCE": f"alpasim-batch/{LIB}"}, capsys)
    xfer, seq = ulid_run(46), "own_seq-snow"
    (tmp_path / "split.csv").write_text(SPLIT)

    def new(match: bool, stage: str = "transfer") -> tuple[str, str]:
        base = L.run_prefix(stage, xfer, L.stage_bucket(stage))
        sample = (
            {
                "clip_id": "own",
                "preset": "snow",
                "ok": True,
                "verdict": "accept",
                "lost_object": False,
                "odd": {
                    "intended": ["weather=snow"],
                    "observed": ["weather=snow" if match else "weather=rain"],
                    "source": "attribute",
                    "match": match,
                },
            }
            if stage == "transfer"
            else {"clip_id": "own", "preset": "snow", "ok": True, "verdict": "accept", "guardrail": "passed"}
        )
        gpu = {
            **{k: v[0] for k, v in store.objects.items()},
            L.run_prefix("nurec", NUREC) + "run.json": json.dumps(
                {"inputs": [{"name": "dataset", "uri": f"s3://{BUCKET}/datasets/ncore/{seq}/{xfer}/"}]}
            ).encode(),
            base + "ncore/snow/own_snow/checks.json": json.dumps(
                {
                    "sequence_id": seq,
                    "preset": "snow",
                    "stem": "own_snow",
                    "verdict": "PASS",
                    "window": {"first_rig_pose_us": 0, "shift_us": 0},
                }
            ).encode(),
            base + "summary.json": json.dumps({"samples": [sample]}).encode(),
            base + "run.json": json.dumps({"stage": stage, "run_id": xfer}).encode(),
        }
        aws = FakeAws(gpu=gpu)
        monkeypatch.setattr(core_aws, "session", lambda env, *_a, **_k: aws)
        r = _library_new("--mine-run", f"flywheel-mine/{mid}", "--split", str(tmp_path / "split.csv"))
        assert r.exit_code == 0, r.output
        return r.stdout, r.stderr

    text, err = new(False)
    assert f'"nurec:{NUREC}"' not in text and NV in text, text
    assert (
        f"nurec:{NUREC}: a Transfer variant that does not count (transfer/{xfer} own_snow: the observed ODD is "
        "not the intended one): left out"
    ) in err and "weather=rain" not in err
    text, err = new(True)
    assert f'"nurec:{NUREC}"' in text and "Transfer variant" not in err, err
    text, err = new(False, "cosmos3")
    assert f'"nurec:{NUREC}"' in text and "Transfer variant" not in err, err


def test_transfer_variants_gives_each_sample_with_the_reason_words():
    """The Transfer run page shows no observed value."""
    s = {
        "clip_id": "own",
        "preset": "snow",
        "ok": True,
        "verdict": "accept",
        "odd": {"intended": ["weather=snow"], "observed": ["weather=snow"], "match": True},
    }
    summary = {"samples": [{**s, "lost_object": False}, {**s, "clip_id": "own2"}]}
    assert lib_fw.transfer_variants(summary, {"params": {}})["counted"] == 2
    v = lib_fw.transfer_variants(summary, {"params": {"keep_classes": "car"}})
    assert (v["counted"], v["total"]) == (1, 2) and "weather=snow" not in json.dumps(v)
    assert v["samples"][1] == {
        "sample": "own2_snow",
        "preset": "snow",
        "counted": False,
        "why": "the kept objects were not checked",
    }
    assert lib_fw.transfer_variants(None, None) == {"counted": 0, "total": 0, "samples": []}
