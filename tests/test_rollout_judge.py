"""The rollout judge (scripts/rollout_judge/), offline: made-up records and a synthetic frame, no model, no ffmpeg."""

import json
import re
import subprocess

import pytest

from helpers import ALPASIM_PIN, CLI, ROOT, alpasim_clone, load_module, run_bash
from pipeline_cli.lib import rollout_judge as lib
from stacks import pins
from stacks.sfn_runner import stages as S

CORE = load_module("rollout_judge_core_test", ROOT / "scripts/rollout_judge/core.py")
FRAMES = load_module("rollout_judge_frames_test", ROOT / "scripts/rollout_judge/frames.py")
PAIRS = load_module("rollout_judge_pairs_test", ROOT / "scripts/flywheel/pairs.py")
MC = load_module("rollout_judge_mc_test", ROOT / "scripts/flywheel/metric_contract.py")
C = CORE.load_contract()
L = CORE.LAYOUT
RUN, LAUNCH = "01k0000000000000000000000a", "01k0000000000000000000000b"


def _reply(**vote) -> str:
    return "<think>the ego slows at the light</think>\n" + json.dumps(vote)


FAIL = dict(outcome="fail", mode="collision", fault="ego", artefact=False)
PASS = dict(outcome="pass", mode=None, fault=None, artefact=False)
TELL = dict(outcome="cannot-tell", mode=None, fault=None, artefact=True)


def _votes(*replies):
    return [CORE.vote(r, C)[0] or {"invalid": "unparsable"} for r in replies]


def test_the_outcome_is_a_strict_majority_and_confidence_is_agree_over_n():
    """An invalid vote counts against the majority. Too few valid votes give an error row, not an inconclusive one.
    Mode ties take the contract's order, and a fault tie is unclear."""
    d = CORE.decide(_votes(*[_reply(**FAIL)] * 3), 3, C)
    assert (d["outcome"], d["mode"], d["fault"], d["confidence"]) == ("fail", "collision", "ego", 1.0)
    d = CORE.decide(_votes(_reply(**FAIL), _reply(**PASS), _reply(**FAIL)), 3, C)
    assert (d["outcome"], d["agree"], d["confidence"]) == ("fail", 2, 0.667)
    d = CORE.decide(_votes(_reply(**FAIL), _reply(**PASS), _reply(**TELL)), 3, C)
    assert (d["outcome"], d["reason"], d["confidence"]) == ("inconclusive", "no-majority", 0.333)
    d = CORE.decide(_votes(_reply(**TELL), _reply(**TELL), _reply(**PASS)), 3, C)
    assert (d["outcome"], d["reason"]) == ("inconclusive", "render-artefact")
    d = CORE.decide(_votes(_reply(**FAIL), "no answer", "{not json"), 3, C)
    assert (d["status"], d["error"], d["valid_votes"]) == ("error", "format", 1)
    split = CORE.decide(
        _votes(_reply(**FAIL), _reply(**{**FAIL, "mode": "off-road", "fault": "unclear"}), _reply(**FAIL)), 3, C
    )
    assert (split["mode"], split["mode_split"]) == ("collision", False)
    five = CORE.decide(
        _votes(
            _reply(**{**FAIL, "mode": "stall"}),
            _reply(**{**FAIL, "mode": "off-road", "fault": "unclear"}),
            _reply(**{**FAIL, "mode": "stall", "fault": "unclear"}),
            _reply(**{**FAIL, "mode": "off-road"}),
            _reply(**PASS),
        ),
        5,
        C,
    )
    assert (five["mode"], five["mode_split"], five["fault"]) == ("off-road", True, "unclear")


def test_the_vote_rules_repair_and_the_contact_of_another():
    """A collision that another road user caused is a pass with the incident contact-not-ego."""
    assert CORE.vote(_reply(outcome="fail", mode=None, fault="ego"), C) == (None, "a fail needs a mode and a fault")
    assert "only a contact" in CORE.vote(_reply(outcome="fail", mode="stall", fault="not-ego"), C)[1]
    v, _ = CORE.vote(_reply(outcome="fail", mode="collision", fault="not-ego"), C)
    assert (v["outcome"], v["incident"]) == ("pass", CORE.INCIDENT)
    assert CORE.vote(_reply(outcome="fail", mode="speeding", fault="ego"), C)[0] is None
    assert CORE.vote(_reply(**FAIL, score=0.9), C)[0] is None
    assert CORE.vote('<think>{"outcome": "fail"}</think> no object', C)[0] is None  # only after </think>
    d = CORE.decide(_votes(*[_reply(outcome="fail", mode="collision", fault="not-ego")] * 2, _reply(**PASS)), 3, C)
    assert (d["outcome"], d["incident"]) == ("pass", CORE.INCIDENT)


def test_each_prompt_fills_its_fields_and_keeps_its_json_example():
    """With the values that judge.py passes."""
    got = {
        "judge": CORE.prompt(C, "judge", seconds=20.0),
        "repair": CORE.prompt(C, "repair", why="a fail needs a mode"),
        "milestones": CORE.prompt(
            C,
            "milestones",
            outcome="fail",
            mode_text=", mode collision",
            max=6,
            events=", ".join(C["events"]),
            seconds=20.0,
            note_max=120,
        ),
        "order": CORE.prompt(C, "order", last=11),
    }
    for name, text in got.items():
        assert not CORE.FIELD_RE.search(text) and '{"' in text, name
    assert "about 20.0 seconds" in got["judge"] and "picture 11>" in got["order"]


def test_milestones_name_listed_events_inside_the_clip_and_a_fail_cites_one():
    ok = {"milestones": [{"event": "contact", "t_s": [12.5, 13.0], "note": "front contact with the parked van"}]}
    got, why = CORE.check_milestones(ok, 40, 2.0, C, "fail")
    assert why is None and got[0]["frames"] == [25, 26]
    end = CORE.check_milestones({"milestones": [{"event": "stops", "t_s": [18, 20.0]}]}, 40, 2.0, C, "fail")
    assert end[0][0]["frames"] == [36, 39]  # the clip's stated length is its last frame
    assert CORE.check_milestones({"milestones": []}, 40, 2.0, C, "fail")[1] == "a fail cites at least one moment"
    assert (
        "outside"
        in CORE.check_milestones({"milestones": [{"event": "contact", "t_s": [19, 25]}]}, 40, 2.0, C, "fail")[1]
    )
    assert CORE.check_milestones({"milestones": [{"event": "swerve", "t_s": [1, 2]}]}, 40, 2.0, C, "pass")[0] is None
    d = CORE.decide(_votes(*[_reply(**PASS)] * 3), 3, C)
    assert not CORE.wants_milestones("auto", d, C) and CORE.wants_milestones("always", d, C)
    assert CORE.wants_milestones("auto", CORE.decide(_votes(_reply(**PASS), _reply(**PASS), _reply(**FAIL)), 3, C), C)


def test_a_vote_record_holds_no_text_of_the_model():
    """The reason of an invalid vote is a fixed text."""
    for vote in (dict(FAIL, mode="ego drove into the 'van'"), dict(FAIL, fault="the other driver, clearly")):
        v, why = CORE.vote(_reply(**vote), C)
        assert v is None and why in ("mode is not in the list", "fault is not ego, not-ego or unclear")
        rec = CORE.vote_record({"invalid": why}, True)
        assert "van" not in json.dumps(rec) and "clearly" not in json.dumps(rec)


def test_each_milestone_note_is_kept_only_when_it_passes_the_text_guardrail(tmp_path):
    """Reused rows too. An earlier row's quoted vote reason becomes its fixed text."""
    ms = lambda *notes: [{"event": "contact", "t_s": [1, 2], "frames": [2, 4], "note": n} for n in notes]  # noqa: E731
    rows = [
        {"status": "judged", "milestones": ms("a van on the left", "brakes late", "")},
        {"status": "judged", "reused_from": f"rollout-judge/{RUN}", "milestones": ms("an odd note")},
        {"status": "judged", "milestones": [], "votes": [{"invalid": "mode 'a red van' is not in the list"}]},
        {"status": "excluded", "excluded": "no-video"},
    ]
    assert CORE.note_texts(rows) == {"0/0": "a van on the left", "0/1": "brakes late", "1/0": "an odd note"}
    out, counts = CORE.apply_notes(rows, {"0/0": "pass", "0/1": "blocked", "1/0": "maybe"})
    assert [(m["note"], m.get("note_guardrail")) for m in out[0]["milestones"]] == [
        ("a van on the left", "pass"),
        ("", "blocked"),
        ("", None),
    ]
    reused = out[1]["milestones"][0]
    assert (reused["note"], reused["note_guardrail"]) == ("", "error")
    assert out[2]["votes"] == [{"invalid": "mode is not in the list"}] and out[3] == rows[3]
    assert counts == {"checked": 3, "pass": 1, "blocked": 1, "error": 1}  # nosec B105  # verdict counts, no secret
    path, summary = tmp_path / "outcomes.jsonl", tmp_path / "summary.json"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary.write_text(json.dumps({"v": 1, "rows": 4}))
    assert CORE.main(["notes", "--outcomes", str(path), "--out", str(tmp_path / "notes.json")]) == 0
    assert json.loads((tmp_path / "notes.json").read_text()) == CORE.note_texts(rows)
    args = ["--outcomes", str(path), "--verdicts", str(tmp_path / "none.json"), "--summary", str(summary)]
    assert CORE.main(["apply-notes", *args]) == 0
    kept = [json.loads(line) for line in path.read_text().splitlines()]
    assert not CORE.note_texts(kept) and json.loads(summary.read_text())["notes"]["error"] == 3


# a setup with a step under it at TG_DEADLINE, a setup that ends, then the check's time
DEADLINE_SH = """
( ( sleep 2; touch "$1/step" ); touch "$1/setup" ) &
TG_PID=$!
sleep 0.5
TG_DEADLINE=$(( $(date +%s) - 1 ))
tg_wait; echo "at the deadline: $?"
sleep 2.5
( exit 3 ) &
TG_PID=$! TG_DEADLINE=$(( $(date +%s) + 600 ))
tg_wait; echo "ended: $?"
TG_DEADLINE=$(( $(date +%s) + 59 )); tg_time; echo "under a minute: $?"
TG_DEADLINE=$(( $(date +%s) + 600 )); echo "left: $(tg_time)"
"""


def test_the_deadline_stops_the_text_guardrail_setup_and_its_steps_and_the_check_ends_before_it(tmp_path):
    """TG_DEADLINE is the start of the guard's upload margin. No check starts with less than a minute."""
    text = (ROOT / "scripts/run_rollout_judge.sh").read_text()
    names = ("tg_stop", "tg_wait", "tg_time")
    funcs = [re.search(rf"^{n}\(\) \{{.*?^\}}$", text, re.M | re.S).group(0) for n in names]
    r = run_bash("\n".join([*funcs, DEADLINE_SH]), tmp_path, capture_output=True, text=True, timeout=60)
    lines = r.stdout.splitlines()
    want = ["at the deadline: 1", "ended: 3", "under a minute: 1"]
    assert lines[:3] == want, r.stdout + r.stderr
    assert re.fullmatch(r"left: (59[0-9]|600)", lines[3]), lines
    assert not (tmp_path / "step").exists() and not (tmp_path / "setup").exists()


def test_only_a_judged_pass_or_fail_gives_a_value():
    """rollout_inconclusive is a measure of the judge."""
    entry = {
        "item": {"launch": "alpasim/x", "rollout": 0},
        "policy_family": "qwen-vl",
        "scorers": {"status": "pass", "failure_reason": None, "events": []},
    }

    def row(*replies):
        return CORE.judged_row(
            entry, CORE.decide(_votes(*replies), 3, C), [], judge_family="qwen-vl", key="a" * 64, frames={}
        )

    fail, inc = row(*[_reply(**FAIL)] * 3), row(_reply(**FAIL), _reply(**PASS), _reply(**TELL))
    assert [
        CORE.rollout_value(fail, m)
        for m in ("rollout_fail", "rollout_fail_at_fault", "rollout_mode_collision", "rollout_mode_stall")
    ] == [1, 1, 1, 0]
    assert fail["agrees_with_scorers"] is False and fail["warning"] == CORE.SAME_FAMILY
    assert CORE.rollout_value(inc, "rollout_fail") is None and CORE.rollout_value(inc, "rollout_inconclusive") == 1
    assert CORE.rollout_value(CORE.excluded_row(entry["item"], "no-video"), "rollout_fail") is None
    assert CORE.rollout_value(row(_reply(**FAIL), "x", "y"), "rollout_fail") is None  # an error row


def _summary(*rows):
    return {
        "rollouts": [
            {"clipgt_id": "clipgt-a", "rollout_id": f"r{i}", "status": s, "failure_reason": None, "metrics": m}
            for i, (s, m) in enumerate(rows)
        ],
        "metrics_results": [{"x": 1}],
    }


def _record(stage, rid, videos=(), status="SUCCEEDED", **params):
    return {
        "stage": stage,
        "run_id": rid,
        "status": status,
        "params": params,
        "outputs": [
            {
                "name": f"video:clipgt-a/{r}/clipgt-a_{r}_camera_front_wide_120fov_{lay}.mp4",
                "uri": f"s3://gpu-bucket/{L.run_prefix('alpasim', LAUNCH, 'artifacts')}videos/clipgt-a/{r}/"
                f"clipgt-a_{r}_camera_front_wide_120fov_{lay}.mp4",
                "sha256": f"{i:064x}",
            }
            for i, r in enumerate(videos)
            for lay in ("default", "reasoning_overlay")
        ],
    }


def test_each_rollout_is_judged_or_excluded_with_its_reason():
    """Only the DEFAULT video is judged, never the reasoning overlay."""
    ok = {"collision_at_fault": 0.0, "offroad": 0.0, "dist_traveled_m": 40.0}
    folder = L.run_prefix("alpasim", LAUNCH, "artifacts")
    docs = {
        folder + "run.json": _record("alpasim", LAUNCH, ("r0", "r2", "r3"), driver="alpamayo1_5"),
        folder + "aggregate/results-summary.json": _summary(
            ("pass", ok), ("fail", {"error": "boom"}), ("pass", ok), ("pass", {"collision_at_fault": 0.0}), ("pass", ok)
        ),
    }
    got = CORE.items(f"alpasim/{LAUNCH}", docs.get, {"alpamayo1_5": "qwen-vl"}, max_rollouts=1)
    assert [
        (e["item"]["rollout"], e["item"]["video"].endswith("_default.mp4"), e["policy_family"], e["motion_m"])
        for e in got["items"]
    ] == [(0, True, "qwen-vl", 40.0)]
    assert [(r["item"]["rollout"], r["excluded"]) for r in got["excluded"]] == [
        (1, "rollout-error"),
        (2, "over-limit"),
        (3, "non-finite-metric"),
        (4, "no-video"),
    ]
    # a batch: launches that cannot be read are counted
    batch = L.run_prefix("alpasim-batch", RUN, "artifacts")
    docs[batch + "runs.json"] = [
        {
            "run_id": LAUNCH,
            "status": "OK",
            "scene": "clipgt-a",
            "driver": "vavam",
            "scenario": "s1",
            "repeat": 1,
            "per_rollout": _summary(("pass", ok))["rollouts"],
            "record": {},
        },
        {"run_id": "", "status": "FAIL", "scene": "clipgt-b", "driver": "vavam", "per_rollout": [], "record": {}},
        {"run_id": LAUNCH, "status": "OK", "scene": "suite:x", "driver": "vavam", "per_rollout": [], "record": {}},
        {
            "run_id": LAUNCH,
            "status": "OK",
            "scene": "clipgt-a",
            "driver": "vavam",
            "consistency": True,
            "per_rollout": [],
            "record": {},
        },
        {
            "run_id": LAUNCH,
            "status": "DROPPED",
            "scene": "clipgt-a",
            "driver": "vavam",
            "per_rollout": [],
            "record": {},
        },
    ]
    got = CORE.items(f"alpasim-batch/{RUN}", docs.get, {})
    assert [e["policy_family"] for e in got["items"]] == ["unknown"] and got["launches"] == 5
    assert [x["reason"] for x in got["not_read"]] == ["launch-not-ok", "suite", "logged-ego", "dropped"]
    with pytest.raises(CORE.Refused, match="SOURCE_RUN"):
        CORE.items(f"nurec/{RUN}", docs.get, {})


def test_a_mined_failure_is_its_launch_s_rollout_and_a_run_judges_at_most_the_guard_s_rollouts(monkeypatch):
    """A video key outside the launch's run folder, or with a .. segment, is no video. The billing guard covers
    MAX_ROLLOUTS."""
    assert CORE.MAX_ROLLOUTS == S.JUDGE_MAX_ROLLOUTS
    ok = {"collision_at_fault": 0.0, "offroad": 0.0}
    folder = L.run_prefix("alpasim", LAUNCH, "artifacts")
    rec = _record("alpasim", LAUNCH, ("r0", "r1", "r2", "r3"))
    rec["outputs"][2]["uri"] = rec["outputs"][2]["uri"].replace(folder, L.run_prefix("alpasim", RUN, "artifacts"))
    rec["outputs"][4]["uri"] = rec["outputs"][4]["uri"].replace("videos/", "videos/../../")
    mine = L.run_prefix("flywheel-mine", RUN, "artifacts")
    docs = {
        folder + "run.json": rec,
        folder + "aggregate/results-summary.json": _summary(*[("fail", ok)] * 4),
        mine + "failures.json": {
            "scenes": [{"failures": [{"launch": f"alpasim/{LAUNCH}", "rollout": i} for i in (0, 1, 2, 3, 7)]}]
        },
    }
    monkeypatch.setattr(CORE, "MAX_ROLLOUTS", 1)
    got = CORE.items(f"flywheel-mine/{RUN}", docs.get, {})
    assert [(e["item"]["launch"], e["item"]["rollout"]) for e in got["items"]] == [(f"alpasim/{LAUNCH}", 0)]
    assert [(r["item"]["rollout"], r["excluded"]) for r in got["excluded"]] == [
        (1, "no-video"),
        (2, "no-video"),
        (3, "over-limit"),
        (7, "no-rollout"),
    ]
    assert got["rollouts"] == 5 and not got["not_read"]


def test_the_key_changes_with_the_model_revision_the_contract_and_the_votes():
    """One key reuses a row. The contract holds the prompts, fps and panels. The seed comes from the key."""
    s = CORE.settings(3, "auto", False)
    k = CORE.cache_key("a" * 64, "nvidia/Cosmos-Reason2-8B", "1" * 40, "c" * 64, "d" * 64, s)
    assert k == CORE.cache_key("a" * 64, "nvidia/Cosmos-Reason2-8B", "1" * 40, "c" * 64, "d" * 64, dict(s))
    others = {
        CORE.cache_key("a" * 64, "nvidia/Cosmos-Reason2-8B", "2" * 40, "c" * 64, "d" * 64, s),
        CORE.cache_key("a" * 64, "nvidia/Cosmos-Reason2-8B", "1" * 40, "e" * 64, "d" * 64, s),
        CORE.cache_key(
            "a" * 64, "nvidia/Cosmos-Reason2-8B", "1" * 40, "c" * 64, "d" * 64, CORE.settings(5, "auto", False)
        ),
    }
    assert k not in others and len(others) == 3 and CORE.seed(k) == int(k[:8], 16)
    assert len({CORE.seed(k), CORE.seed(k, LAUNCH), CORE.seed(k, RUN)}) == 3, "each repeat samples its own votes"


def test_the_frames_keep_the_camera_and_map_panels_and_never_the_metrics_table():
    """The table's region is one colour, absent from the composite. Another size and the overlay video are refused."""
    w, h = C["layout"]["size"]
    table = C["layout"]["never"]["table"]
    px = bytearray(b"\x00\x80\x00" * (w * h))
    for y in range(table[1], table[3]):
        px[(y * w + table[0]) * 3 : (y * w + table[2]) * 3] = b"\xff\x00\xff" * (table[2] - table[0])
    out, size = FRAMES.compose(bytes(px), (w, h), C["layout"])
    assert size == (880 + 550, 471) and len(out) == size[0] * size[1] * 3
    assert all(out[i : i + 3] != b"\xff\x00\xff" for i in range(0, len(out), 3))
    with pytest.raises(ValueError, match="layout"):
        FRAMES.compose(bytes(900 * 1100 * 3), (900, 1100), C["layout"])
    assert FRAMES.check_name("videos/a/b/a_b_camera_reasoning_overlay.mp4", C["layout"])
    assert FRAMES.check_name("videos/a/b/a_b_camera_default.mp4", C["layout"]) is None
    assert FRAMES.select(100, 2.0, 48)[0][-1] == 99 and len(FRAMES.select(100, 2.0, 48)[0]) == 48


def test_the_driver_s_own_text_never_reaches_the_judge():
    """AlpaSim writes the driver's reasoning on the camera panel. The text can be there unless run.json says not."""
    (w, h), (x0, y0, x1, y1) = C["layout"]["size"], C["layout"]["driver_text"]
    px = bytearray(b"\x00\x80\x00" * (w * h))
    for y in range(y0, y1):
        px[(y * w + x0) * 3 : (y * w + x1) * 3] = b"\xff\x00\xff" * (x1 - x0)
    shown, size = FRAMES.compose(bytes(px), (w, h), C["layout"])
    hidden, same = FRAMES.compose(bytes(px), (w, h), C["layout"], hide_text=True)
    pink = lambda b: sum(b[i : i + 3] == b"\xff\x00\xff" for i in range(0, len(b), 3))  # noqa: E731
    green = lambda b: sum(b[i : i + 3] == b"\x00\x80\x00" for i in range(0, len(b), 3))  # noqa: E731
    assert size == same and len(shown) == len(hidden) and pink(shown) == (x1 - x0) * (y1 - y0) and pink(hidden) == 0
    assert green(shown) == green(hidden), "only the band is black"
    off = "runtime.simulation_config.n_rollouts=2;eval.parse_unstructured_debug_info=false"
    for params, want in (
        ({"driver": "alpamayo1_5"}, True),
        ({"driver": "alpamayo1_5", "wiz_extra": off}, False),
        ({"driver": "alpamayo1_5", "wiz_extra": off + ";eval.parse_unstructured_debug_info=true"}, True),
        ({"driver": "vavam"}, False),
        ({}, True),
    ):
        assert CORE.driver_text(_record("alpasim", LAUNCH, **params)) is want, params
    assert CORE.driver_text(None) is True


def test_a_contract_whose_panel_overlaps_the_table_is_refused(tmp_path):
    doc = json.loads(CORE.CONTRACT_PATH.read_text())
    doc["layout"]["panels"]["map"] = [10, 31, 600, 503]
    (tmp_path / "c.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="metrics table"):
        CORE.load_contract(tmp_path / "c.json")


def test_a_gate_takes_a_rollout_judge_metric_at_its_advisory_tier_only():
    """The sample never promotes the judge, also when the contract names a higher tier. rollout_inconclusive measures
    the judge."""
    contract = MC.load()
    raised = {**contract, "rollout_judge": {**contract["rollout_judge"], "tier": "supporting"}}
    with pytest.raises(ValueError, match="at most advisory"):
        PAIRS.parse_policy(
            {"version": 1, "metrics": {"rollout_fail": {"tier": "supporting"}}},
            lambda m: MC.entry(raised, m),
            lambda m: MC.rollout_entry(raised, m),
        )

    def parse(name, tier):
        return PAIRS.parse_policy(
            {"version": 1, "metrics": {name: {"tier": tier}}},
            lambda m: MC.entry(contract, m),
            lambda m: MC.rollout_entry(contract, m),
        )

    assert parse("rollout_fail", "advisory")["metrics"]["rollout_fail"]["kind"] == "event"
    assert parse("rollout_mode_off_road", "advisory")
    for tier in ("required", "supporting"):
        with pytest.raises(ValueError, match="at most advisory"):
            parse("rollout_fail", tier)
    with pytest.raises(ValueError, match="measures the rollout judge"):
        parse("rollout_inconclusive", "advisory")
    with pytest.raises(ValueError, match="not a metric"):  # a caller without the block refuses it
        PAIRS.parse_policy(
            {"version": 1, "metrics": {"rollout_fail": {"tier": "advisory"}}}, lambda m: MC.entry(contract, m)
        )


def test_the_spec_shares_reason2_between_two_verifiers_by_their_contract(tmp_path):
    """The contract's sha256 makes another version key. Two bare components on one pin, or a bare and a checkpoint
    one, stay refused."""
    spec = load_module("rollout_judge_spec_test", ROOT / "scripts/flywheel/spec.py")
    sp = spec.load(ROOT / "scripts/flywheel/flywheel.example.yaml", pins)
    vv, rj = (spec.component(sp, n) for n in ("video-verifier", "rollout-judge"))
    assert spec.pin_values(rj, pins.env())["contract"] == CORE.sha256_file(CORE.CONTRACT_PATH)
    assert spec.version_key(spec.pin_values(vv, pins.env())) != spec.version_key(spec.pin_values(rj, pins.env()))
    two = (
        "flywheel:\n  name: t\n  version: 1\ncomponents:\n"
        "  - name: a\n    role: verifier\n    pins: [R2_REV]\n  - name: b\n    role: verifier\n    pins: [R2_REV]\n"
    )
    for extra in ("", "    checkpoint: reference-based\n"):
        (tmp_path / "f.yaml").write_text(two + extra)
        with pytest.raises(spec.SpecError, match="one component per"):
            spec.load(tmp_path / "f.yaml", pins)
    (tmp_path / "f.yaml").write_text(two + "    contract: rollout_judge/contract.json\n")
    assert [c["contract"] for c in spec.load(tmp_path / "f.yaml", pins)["components"]] == [
        None,
        "rollout_judge/contract.json",
    ]
    (tmp_path / "f.yaml").write_text(two + "    contract: ../pins/pins.toml\n")
    with pytest.raises(spec.SpecError, match="contract must be"):
        spec.load(tmp_path / "f.yaml", pins)


def test_the_judge_lock_is_the_export_lock_s_subset_for_torch_and_transformers():
    """Same versions and hashes. The input pins torch, torchvision and transformers to the export lock's versions."""

    def blocks(text):
        out, cur = {}, None
        for line in text.splitlines():
            m = re.match(r"([a-z0-9][a-z0-9_.-]*)==(\S+)", line)
            if m:
                cur = m.group(1)
                out[cur] = [m.group(2)]
            elif cur and line.strip().startswith("--hash="):
                out[cur].append(line.strip().rstrip(" \\"))
            elif not line.startswith(" "):
                cur = None
        return out

    judge = blocks((ROOT / "scripts/rollout_judge/requirements.txt").read_text())
    export = blocks((ROOT / "scripts/alpamayo_export/export-requirements.txt").read_text())
    assert {"torch", "torchvision", "transformers", "numpy", "pillow", "huggingface-hub", "tokenizers"} <= set(judge)
    assert all(judge[p] == export[p] for p in judge), [p for p in judge if judge[p] != export.get(p)]
    wanted = dict(
        re.findall(r"^([a-z0-9_.-]+)==(\S+)$", (ROOT / "scripts/rollout_judge/requirements.in").read_text(), re.M)
    )
    assert all(judge[p][0] == v for p, v in wanted.items())


class _Reader:
    """The Reader calls of plan() and judge_view() over a dict. Register records are under lake/."""

    def __init__(self, docs, markers=(), runs=(RUN,)):
        self.docs, self.markers, self.runs = docs, markers, runs

    def check_key(self, where, key):
        assert where == "gpu" and key.startswith("runs/"), key

    def read_json(self, where, key, max_bytes=None):
        return self.docs.get(key)

    def get_json(self, where, key):
        return self.docs.get(("lake/" if where == "lake" else "") + key)

    def run_folders_listed(self, where, d):
        return {"folders": [(r, L.run_prefix("rollout-judge", r, "artifacts")) for r in self.runs], "cut": []}

    def list_prefix(self, where, prefix, **kw):
        return {"objects": [{"key": prefix + m} for m in self.markers], "prefixes": []}

    def run_json(self, where, stage, run_id):
        return self.docs[L.run_prefix(stage, run_id, "artifacts") + "run.json"]

    def run_base(self, where, stage, run_id):
        return L.run_prefix(stage, run_id, "artifacts")

    def head(self, where, key):
        return {} if key in self.docs else None

    def text(self, where, key, _):
        return {"text": self.docs[key], "truncated": False}


def test_the_plan_counts_judged_reused_and_excluded_rollouts_and_warns_on_the_policy_family(monkeypatch):
    env = lib._pins()
    ok = {"collision_at_fault": 0.0, "offroad": 0.0}
    folder = L.run_prefix("alpasim", LAUNCH, "artifacts")
    docs = {
        folder + "run.json": _record("alpasim", LAUNCH, ("r0", "r1"), driver="alpamayo1_5"),
        folder + "aggregate/results-summary.json": _summary(("pass", ok), ("fail", ok), ("pass", {})),
    }
    got = CORE.items(f"alpasim/{LAUNCH}", docs.get, CORE.families(env["PIN_POLICY_FAMILIES"]))
    first = got["items"][0]["item"]["video_sha256"]
    key = CORE.cache_key(
        first,
        env["PIN_ROLLOUT_JUDGE_MODEL_ID"],
        env["PIN_R2_REV"],
        CORE.sha256_file(CORE.CONTRACT_PATH),
        CORE.sha256_file(CORE.LOCK_PATH),
        CORE.settings(3, "auto", False),
    )
    docs[L.run_prefix("rollout-judge", RUN, "artifacts") + "summary.json"] = {"judged_keys": [key]}
    marker = next(
        k for k, e in lib.lib_cache.manifest()["models"].items() if e["repo_id"] == "nvidia/Cosmos-Reason2-8B"
    )
    p = lib.plan(_Reader(docs, [f"{marker}@{env['PIN_R2_REV']}"]), f"alpasim/{LAUNCH}", {})
    assert (p["rollouts"], p["judge"], p["reuse"], p["excluded"], p["cached"]) == (
        3,
        1,
        1,
        {"non-finite-metric": 1},
        True,
    )
    lines = lib.plan_lines(p)
    assert any(x.startswith("WARNING    same-family-as-policy: the qwen-vl policy") for x in lines)
    # without Cosmos Guardrail in the shared cache, every note is emptied
    (guard,) = [x for x in lines if x.startswith("text check nvidia/Cosmos-Guardrail1 @ ")]
    assert "MISSING: every milestone note is emptied" in guard
    assert guard.endswith(f"{CLI} cache fill --models cosmos_guardrail1 --fill models)"), guard
    filled = [f"{marker}@{env['PIN_R2_REV']}", f"cosmos_guardrail1@{env['PIN_GUARDRAIL1_REV']}"]
    lines = lib.plan_lines(lib.plan(_Reader(docs, filled), f"alpasim/{LAUNCH}", {}))
    assert any(x.startswith("text check") and x.endswith("(shared cache: present)") for x in lines)
    off = lib.plan_lines(lib.plan(_Reader(docs, filled), f"alpasim/{LAUNCH}", {"MILESTONES": "off"}))
    assert not [x for x in off if x.startswith("text check")]
    assert S.judge_guard(200) == 45 + 300  # the setup minutes hold the text guardrail's setup too
    assert not lib.plan(_Reader(docs), f"alpasim/{LAUNCH}", {"REUSE": "0"})["reuse"]
    assert lib.plan(_Reader(docs), f"alpasim/{LAUNCH}", {})["cached"] is False
    # reuse takes only rows judged in the newest runs, not rows reused there
    assert lib.reuse_keys(_Reader(docs, runs=(RUN, "01k0000000000000000000000d")), runs=1) == {key}
    reused = {"status": "judged", "outcome": "pass", "key": key, "reused_from": f"rollout-judge/{RUN}"}
    assert CORE.summarize([reused], source="s", contract_sha256="c", not_read=[])["judged_keys"] == []


def test_the_judge_view_joins_rows_by_launch_and_rollout_and_is_confidential_on_physicalai_av_data():
    """judge_view feeds the local UI's judge strip. by_item holds the judged and error rows only."""
    jr = "01k0000000000000000000000c"
    base = L.run_prefix("rollout-judge", jr, "artifacts")
    item = {"launch": f"alpasim/{LAUNCH}", "rollout": 0}
    rows = [
        {"v": 1, "status": "judged", "outcome": "fail", "item": item},
        CORE.excluded_row({**item, "rollout": 1}, "no-video"),
        CORE.error_row({**item, "rollout": 2}, "model"),
    ]
    docs = {
        base + "run.json": {
            "stage": "rollout-judge",
            "run_id": jr,
            "status": "SUCCEEDED",
            "params": {"source_run": f"alpasim/{LAUNCH}", "rollout_judge_contract": "c" * 64},
            "parents": [{"stage": "alpasim", "run_id": LAUNCH}],
        },
        base + "outcomes.jsonl": "\n".join([*map(json.dumps, rows), "not json", '{"status": "other"}']),
        base + "summary.json": {"v": 1, "rows": 3},
        L.run_prefix("alpasim", LAUNCH, "artifacts") + "run.json": {"stage": "alpasim", "run_id": LAUNCH},
        "lake/" + L.register_key(LAUNCH): {"run_id": LAUNCH, "stage": "alpasim", "sources": ["own"]},
    }
    got = lib.judge_view(_Reader(docs), jr)
    assert [r["status"] for r in got["rows"]] == ["judged", "excluded", "error"]
    assert got["by_item"] == {f"alpasim/{LAUNCH}#0": 0, f"alpasim/{LAUNCH}#2": 2}
    assert (got["source"], got["tier"], got["summary"]["rows"], got["confidential"]) == (
        f"alpasim/{LAUNCH}",
        "advisory",
        3,
        False,
    )
    docs["lake/" + L.register_key(LAUNCH)]["sources"] = ["physicalai-av"]
    assert lib.judge_view(_Reader(docs), jr)["confidential"] is True


def test_the_panels_lie_in_their_cells_of_alpasim_s_figure_at_the_pin():
    """Against _setup_fig of eval/video.py, from a local clone. The table's cell lies inside the never box."""
    clone = alpasim_clone()
    if clone is None:
        pytest.skip(f"no local AlpaSim clone with {ALPASIM_PIN[:12]} (set ALPASIM_CLONE); nothing is fetched")
    src = subprocess.run(
        ["git", "-C", str(clone), "show", f"{ALPASIM_PIN}:src/eval/src/eval/video.py"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    fw, fh = map(float, re.search(r"figsize=\((\d+), (\d+)\)", src).groups())
    dpi = float(re.search(r"dpi=(\d+),\s*writer=\"ffmpeg\"", src).group(1))
    adj = dict((k, float(v)) for k, v in re.findall(r"(left|right|bottom|top|wspace|hspace)=([0-9.]+)", src))
    wr = [float(x) for x in re.search(r"width_ratios=\[([^\]]+)\]", src).group(1).split(",")]
    assert 'axs["table"] = fig.add_subplot(gs[0, 1])' in src and 'axs["image"] = fig.add_subplot(gs[1, 0:2])' in src
    W, H = fw * dpi, fh * dpi
    assert [W, H] == C["layout"]["size"]
    cw = (adj["right"] - adj["left"]) / (2 + adj["wspace"])
    widths = [r * cw * 2 / sum(wr) for r in wr]
    ch = (adj["top"] - adj["bottom"]) / (2 + adj["hspace"])
    x = [adj["left"], adj["left"] + widths[0], adj["left"] + widths[0] + adj["wspace"] * cw, adj["right"]]
    top = [adj["top"], adj["top"] - ch, adj["top"] - ch - adj["hspace"] * ch, adj["bottom"]]

    def box(x0, x1, y0, y1):  # figure fractions (y from the bottom) -> pixels (y from the top)
        return [x0 * W, (1 - y0) * H, x1 * W, (1 - y1) * H]

    cells = {
        "map": box(x[0], x[1], top[0], top[1]),
        "table": box(x[2], x[3], top[0], top[1]),
        "camera": box(x[0], x[3], top[2], top[3]),
    }

    def inside(a, b):
        return a[0] >= b[0] and a[1] >= b[1] and a[2] <= b[2] and a[3] <= b[3]

    lay = C["layout"]
    assert inside(lay["panels"]["map"], cells["map"]) and inside(lay["panels"]["camera"], cells["camera"])
    assert inside(cells["table"], lay["never"]["table"])
    # the reasoning's place and line limit give the band (measured with matplotlib for 4:3 to 2.13:1)
    assert "REASONING_MAX_LINES = 6" in src and "REASONING_WRAP_CHARS = 90" in src
    text = src[src.index("reasoning_text_artist = axs[") :][:420]
    assert re.search(r'axs\["image"\]\.text\(\s*0\.02,\s*0\.90,', text) and "fontsize=10" in text


def test_a_results_row_names_its_scene_by_scene_key_or_a_batch_rows_clipgt_id():
    """AlpaSim's rows have scene_key. A batch's per_rollout row has clipgt_id."""
    new = CORE._row({"scene_key": "clipgt-a@t0=AUTO", "rollout_id": "r1", "metrics": {}})
    old = CORE._row({"clipgt_id": "clipgt-a", "rollout_id": "r1", "metrics": {}})
    ours = CORE._row({"scene_key": "clipgt-a@t0=AUTO", "clipgt_id": "x", "rollout_id": "r1", "metrics": {}})
    got = (new["clipgt_id"], old["clipgt_id"], ours["clipgt_id"])
    assert got == ("clipgt-a@t0=AUTO", "clipgt-a", "clipgt-a@t0=AUTO")
