"""The run page's Results readers of the pipeline UI (pipeline_cli/ui), offline on the fakes of tests/aws_fakes.py."""

from __future__ import annotations

import ast
import datetime as dt
import inspect
import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import urllib.parse
from unittest import mock

import cfn
import pytest
from aws_fakes import ACCOUNT, HF, P_XFER, R_ANON, R_XFER, T0, ClientError, ru, run_json, run_key, ulid_run
from helpers import cli_command as _cli_words
from helpers import load_module, pins_env, script_default, ui_namespace, ui_source
from ui_fixtures import (
    NC_RUN,
    SQ,
    ck,
    cli,
    facts_of,
    final_record,
    lake_clips,
    request,
    search_hit,
    search_result,
    search_run,
    wait_done,
)

# monkeypatch targets: the module whose code reads the name
from pipeline_cli.core import hints, repo, runner
from pipeline_cli.ui import results as ui_results
from pipeline_cli.ui import results_cosmos as ui_results_cosmos
from pipeline_cli.ui import results_data as ui_results_data
from stacks import config, layout, pins

ROOT = cfn.REPO_ROOT
CLI = hints.prog()  # the CLI's name, as the page's commands to copy start
ui = ui_namespace()
UI_SRC = ui_source()  # pipeline_cli/ui and the library under it


# --- run page: Transfer's quality gate, guardrail evidence and the batch summary ------------------------------------
QG = load_module("quality_gate_ui", ROOT / "scripts/quality_gate.py")
TS = load_module("transfer_spec_ui", ROOT / "scripts/transfer_spec.py")
SNOW = "real2real_snow"
WEATHER = {
    "question": "What is the weather in this video?",
    "options": ["clear", "rain", "snow", "fog"],
    "expected": "snow",
}


def lake_clip(fake, c):
    """A clip in the lake's clips/ (Transfer's INPUT=clips) and its URI."""
    fake.s3["lake"].objects[f"clips/d1/{c}/clip_000.mp4"] = b"clip"
    return f"s3://lake-bucket/clips/d1/{c}/clip_000.mp4"


def hallucination(score):
    """As quality_gate.py check_result writes it (upstream passes at 0.5)."""
    return {"status": "ok", "score": score, "upstream_passed": score >= 0.5, "upstream_threshold": 0.5}


# A sound view's view_integrity result (quality_gate.py integrity)
VI_OK = {
    "status": "ok",
    "structure": 0.9,
    "analysis": QG.VI_ANALYSIS,
    "broken": [],
    "views": {"video": {"class": "ok", "format": []}},
}


def attribute(choice, expected="snow"):
    """As quality_gate.py attribute_result writes it, on WEATHER's options."""
    return {
        "status": "ok",
        "expected": expected,
        "answer": choice,
        "passed": choice == expected,
        "frames": 8,
        "seconds": 2.1,
    }


def transfer_run(
    fake,
    tmp,
    rid,
    samples,
    *,
    thresholds=None,
    enforce_attribute=False,
    attributes=(),
    gate=None,
    errors=(),
    status="SUCCEEDED",
    ncore=False,
    views=(),
    resumed=(),
    compute=None,
    started="2026-10-30T06:00:00Z",
):
    """A Transfer run made by the runner's own steps, uploaded as run_transfer.sh does. samples: [(clip_id, preset,
    how)], how: clip, guardrail (passed, blocked or none), hallucination, attribute. gate: None runs decide, a string
    is the reason of a gate that is off."""
    work = pathlib.Path(tmp) / rid
    rid = ru(rid)  # the run ID is the ULID of the short name
    out, qg, presets = work / "outputs", work / "gate", work / "presets"
    for d in (out, qg, presets):
        d.mkdir(parents=True, exist_ok=True)
    for p in attributes:
        (presets / f"{p}.json").write_text(json.dumps({"name": p, "prompt": "x", "edge": {}, "attribute": WEATHER}))
    s3 = f"s3://gpu-bucket/{run_key('transfer', rid)[:-1]}"
    rows, logs, restored = [], {}, []
    for cid, preset, how in samples:
        clip, name, guard = (
            how.get("clip", "s3://lake-bucket/clips/d1/a/clip_000.mp4"),
            f"{cid}_{preset}",
            how.get("guardrail", "passed"),
        )
        rows.append(f"{clip}\t{cid}\t{preset}\n")
        seg = {
            "passed": "\n".join(TS.GUARDRAIL_RAN),
            "blocked": f"{TS.GUARDRAIL_RAN[0]}\n{TS.GUARDRAIL_BLOCKED}",
            "none": "loading the model",
        }[guard]
        if (cid, preset) in resumed:  # restored from an earlier attempt: its evidence is that attempt's log
            (out / preset).mkdir(exist_ok=True)
            (out / preset / "debug-a1.log").write_text(f"[1/1] Processing sample {name}\n{seg}\n")
            restored.append(f"{preset}/{name}\t{preset}/debug-a1.log\n")
        else:
            logs.setdefault("mv" if views else preset, []).append((name, seg))
        if guard != "blocked":  # the guardrail writes no video for a sample it blocks
            for rel in TS._videos(cid, preset, list(views)):
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                (out / rel).write_bytes(b"mp4")
        checks = {k: how[k] for k in ("hallucination", "attribute") if how.get(k) is not None}
        if gate is None and guard != "blocked":  # integrity runs before the evaluator
            checks = {"view_integrity": how.get("view_integrity", VI_OK), **checks}
        if checks:
            sc = qg / "scores" / preset / f"{name}.json"
            sc.parent.mkdir(parents=True, exist_ok=True)
            sc.write_text(
                json.dumps(
                    {
                        "video": f"outputs/{preset}/{name}.mp4",
                        "original": clip,
                        "preset": preset,
                        "clip_id": cid,
                        "analysis": {"frames": 93, "fps": 16.0},
                        "checks": checks,
                    }
                )
            )
    for d, xs in logs.items():
        (out / d).mkdir(exist_ok=True)
        (out / d / "debug.log").write_text(
            "".join(f"[{i}/{len(xs)}] Processing sample {n}\n{seg}\n" for i, (n, seg) in enumerate(xs, 1))
        )
    man = work / "manifest.tsv"
    man.write_text("".join(rows))
    (work / "resumed.tsv").write_text("".join(restored))
    (qg / "errors.txt").write_text("".join(f"{e}\n" for e in errors))
    if gate is None:
        saved, enforce = dict(QG.THRESHOLDS), QG.ENFORCE_ATTRIBUTE
        QG.THRESHOLDS.update(thresholds or {})
        QG.ENFORCE_ATTRIBUTE = enforce_attribute
        try:
            assert (
                QG.main(
                    [
                        "decide",
                        "--gate",
                        str(qg),
                        "--manifest",
                        str(man),
                        "--outputs",
                        str(out),
                        "--presets",
                        str(presets),
                        *(["--stage", "transfer-mv", "--views", ",".join(views)] if views else []),
                    ]
                )
                == 0
            )
        finally:
            QG.THRESHOLDS.update(saved)
            QG.ENFORCE_ATTRIBUTE = enforce
    else:
        (qg / "status.json").write_text(json.dumps({"status": "off", "reason": gate}))
    assert (
        TS.main(
            [
                "summary",
                "--run-id",
                rid,
                "--s3",
                s3,
                "--manifest",
                str(man),
                "--outputs",
                str(out),
                "--out",
                str(work / "summary.json"),
                "--gate",
                str(qg),
                "--resumed",
                str(work / "resumed.tsv"),
                *(["--views", ",".join(views)] if views else []),
            ]
        )
        == 0
    )
    summary = json.loads((work / "summary.json").read_text())
    params = {
        "presets": ",".join(dict.fromkeys(p for _c, p, _h in samples)),
        "quality_gate": "1",
        "guardrails": summary["guardrails"]["effective"],
        **({"multiview_checkpoint": "nvidia/Cosmos-Transfer2.5-2B/auto/multiview"} if views else {}),
        **({"ncore_camera": "camera_front_wide_120fov", "ncore_seconds": "5"} if ncore else {}),
    }
    # records() names the verifier from pins.env, which the runner loads before it
    with mock.patch.dict(os.environ, pins_env()):
        recs = QG.records(
            json.loads((qg / "status.json").read_text()), s3, QG.PINNED_EVALUATOR, "7d1c0ffee" if attributes else ""
        )
    params.update({r[1]: r[2] for r in recs if r[0] == "param"})
    g = fake.s3["gpu"].objects
    base = run_key("transfer", rid)
    g[base + "run.json"] = json.dumps(
        {
            "stage": "transfer",
            "run_id": rid,
            "status": status,
            "exit_code": 0 if status == "SUCCEEDED" else 1,
            "started": started,
            "finished": (
                dt.datetime.fromisoformat(started.replace("Z", "+00:00")) + dt.timedelta(seconds=4200)
            ).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "duration_s": 4200,
            "params": params,
            "compute": compute or {"instance_type": "g6e.4xlarge", "market": "on-demand"},
            "parents": [],
        }
    ).encode()
    for root, prefix in ((out, "outputs/"), (qg / "rejected", "rejected/"), (qg / "scores", "scores/")):
        for f in sorted(root.rglob("*")) if root.is_dir() else []:
            if f.is_file():
                g[base + prefix + f.relative_to(root).as_posix()] = f.read_bytes()
    g[base + "summary.json"] = (work / "summary.json").read_bytes()
    g[base + "transfer.log"] = b"[PHASE +0s] start\n"
    if gate is None:
        g[base + "quality-gate.log"] = b"setup ok\n"
    if ncore:
        for cid, _p, _h in samples:
            g[base + f"inputs/{cid}.mp4"] = b"mp4"
    return summary


def reads_of(fake, monkeypatch):
    """The keys the page reads with GetObject, in order."""
    keys = []
    for b in fake.s3.values():
        orig = b.get_object

        def get(Bucket, Key, Range=None, _orig=orig):
            keys.append(Key)
            return _orig(Bucket, Key, Range)

        monkeypatch.setattr(b, "get_object", get)
    return keys


def test_a_run_that_succeeded_with_only_its_record_says_no_output(fake):
    g = fake.s3["gpu"].objects
    rid, bad = ru("t-none"), ru("t-none-failed")
    g[run_key("transfer", rid, "run.json")] = run_json("transfer", rid)
    io = ui.App(fake).run("transfer", rid)["io"]
    assert io["say"] == "No output: the run succeeded, but its folder holds only run.json" and io["empty"] is True
    # any other file is a write
    g[run_key("transfer", rid, "outputs/x/x.mp4")] = b"x"
    io = ui.App(fake).run("transfer", rid)["io"]
    assert io["say"] is None and "empty" not in io
    g[run_key("transfer", bad, "run.json")] = run_json("transfer", bad, status="FAILED")
    io = ui.App(fake).run("transfer", bad)["io"]
    assert io["say"] == "Wrote nothing before it failed" and "empty" not in io
    # AlpaSim on a world model: no scores is no result, so no second lamp
    sim = ru("t-none-sim")
    doc = json.loads(run_json("alpasim", sim))
    g[run_key("alpasim", sim, "run.json")] = json.dumps({**doc, "params": {"renderer": "sim-auto"}}).encode()
    got = ui.App(fake).run("alpasim", sim)
    assert got["results"]["status"] == {"kind": "unknown", "word": "No scores recorded"}
    assert got["io"]["empty"] is True and got["io"]["say"].startswith("No output: the run succeeded")
    assert not [x for x in got["io"]["output"] if x.get("lamp") == "unknown"]


def test_transfer_results_show_the_quality_gate_s_verdict_for_each_sample(server, fake, tmp_path, monkeypatch):
    rid = "t-gate"
    a, b, c = (lake_clip(fake, x) for x in "abc")
    summary = transfer_run(
        fake,
        tmp_path,
        rid,
        [
            ("d1_a_clip_000", SNOW, {"clip": a, "hallucination": hallucination(0.9), "attribute": attribute("snow")}),
            ("d1_b_clip_000", SNOW, {"clip": b, "hallucination": hallucination(0.2), "attribute": attribute("rain")}),
            (
                "d1_c_clip_000",
                SNOW,
                {
                    "clip": c,
                    "hallucination": hallucination(0.8),
                    "attribute": {"status": "error", "error": "unparsable", "expected": "snow"},
                },
            ),
        ],
        thresholds={"hallucination": 0.5},
        attributes=[SNOW],
        resumed=[("d1_a_clip_000", SNOW)],
    )
    assert [x["verdict"] for x in summary["samples"]] == ["accept", "reject", "degraded"]
    app = ui.App(fake)
    page = app.run("transfer", ru(rid))
    assert page["info"]["status"] == "SUCCEEDED"  # rejected samples keep ok: the run succeeded
    res = page["results"]
    # a threshold is set: the gate could reject, so its outcome shows
    assert res["status"] == {"kind": "caution", "word": "1 accepted, 1 rejected, 1 degraded"} and res["verdict"] is True
    facts = dict(res["facts"])
    assert facts["Samples"] == "3" and facts["Presets"] == SNOW
    assert facts["Quality gate"] == "Degraded"  # its reason is the warning at the top
    assert facts["Gate mode"] == (
        "Enforced: hallucination score ≥ 0.5; a video that fails an enforced check is rejected "
        "(moved to rejected/), and " + ui.BROKEN_RULE
    )
    # no repository file name in the reason
    assert facts["Checks on"].startswith("hallucination, ") and facts["Checks on"].endswith(", attribute")
    assert facts["Checks off"].startswith("physical plausibility (turn it on only when your legal team ")
    assert ".md" not in facts["Checks off"]
    assert facts["Guardrails"] == "On: every sample's evidence shows the Cosmos guardrail ran"
    assert facts["Resumed"] == "1 sample(s) restored from an earlier attempt"
    assert res["warnings"] == [
        ui._clean(
            "The quality gate is degraded (1 of 3 video(s) not scored by every check): a "
            "degraded video was not scored by every check and is never accepted",
            400,
        )
    ]
    # one preset: a fact, not a column
    assert res["columns"] == ["Clip", "Verdict", "Hallucination (≥\N{NO-BREAK SPACE}0.5)", "Guardrail", "Attribute"]
    acc, rej, deg = res["items"]
    assert acc["cells"] == [
        {"kind": "ok", "word": "Accept"},
        "0.90",
        {"kind": "ok", "word": "Passed"},
        {"kind": "ok", "word": "snow"},
    ]
    assert acc["note"] == "restored from an earlier attempt"
    base = run_key("transfer", ru(rid))
    assert acc["files"] == [
        {
            "key": base + f"outputs/{SNOW}/d1_a_clip_000_{SNOW}.mp4",
            "kind": "video",
            "label": "output",
            "button": "Play output",
        },
        {"b": "lake", "key": "clips/d1/a/clip_000.mp4", "kind": "video", "label": "input clip", "button": "Play input"},
    ]
    # the attribute check only warns: a wrong answer is a caution
    assert rej["cells"] == [
        {"kind": "negative", "word": "Reject"},
        "0.20",
        {"kind": "ok", "word": "Passed"},
        {"kind": "caution", "word": "rain, not snow"},
    ]
    assert rej["note"] == "hallucination: fail; attribute: fail (warning)"
    assert rej["files"][0] == {
        "key": base + f"rejected/{SNOW}/d1_b_clip_000_{SNOW}.mp4",
        "kind": "video",
        "label": "rejected output",
        "button": "Play output",
    }
    assert deg["cells"] == [
        {"kind": "caution", "word": "Degraded"},
        "0.80",
        {"kind": "ok", "word": "Passed"},
        {"kind": "caution", "word": "No answer (unparsable)"},
    ]
    assert deg["note"] == "attribute: error (warning)"
    (logs,) = res["blocks"]
    # the short name starts at the preset, the part that tells logs apart
    assert logs["title"] == "Evidence and logs" and [i["name"] for i in logs["items"]] == [
        f"outputs/{SNOW}/debug-a1.log",
        f"outputs/{SNOW}/debug.log",
        "quality-gate.log",
    ]
    assert [i.get("short") for i in logs["items"]] == [f"{SNOW}/debug-a1.log", f"{SNOW}/debug.log", None]
    assert logs["items"][0]["files"][0]["key"].endswith(f"/outputs/{SNOW}/debug-a1.log")
    assert all(i["files"][0]["kind"] == "text" for i in logs["items"])
    assert res["sources"] == [base + "summary.json"] and page["next"] == []
    # the stage list reads only run.json's params (quality_gate.py records)
    keys = reads_of(fake, monkeypatch)
    rows = {r["run_id"]: r for r in ui.App(fake).runs("transfer")}
    assert rows[ru(rid)]["result"] == {
        "kind": "caution",
        "word": "Some rejected",
        "text": "1 accepted, 1 rejected, 1 degraded",
    }
    assert [k for k in keys if k.startswith(base)] == [base + "run.json"]
    assert "result" not in rows[R_XFER]  # a run without the gate's params has no Result
    aug = ui.App(fake).step("augmentation")
    assert {r["run_id"]: r.get("result") for r in aug["runs"]}[ru(rid)]["word"] == "Some rejected"
    r, body = request(server, "GET", f"/api/run?b=gpu&dir=transfer&id={ru(rid)}")
    assert r.status == 200 and r.getheader("Cache-Control") == "no-store" and ACCOUNT not in body.decode()
    # the verdict is never inferred from ok: a sample without one was not gated
    summary["samples"][0].pop("verdict")
    fake.s3["gpu"].objects[base + "summary.json"] = json.dumps(summary).encode()
    first = ui.App(fake).run("transfer", ru(rid))["results"]["items"][0]
    assert summary["samples"][0]["ok"] is True and first["cells"][0] == {"kind": "idle", "word": "Not gated"}


def test_transfer_results_say_blocked_unverified_all_rejected_warn_only_and_off(fake, tmp_path, monkeypatch):
    ncore = "s3://gpu-bucket/datasets/ncore/0f3c9a1e/"
    transfer_run(
        fake,
        tmp_path,
        "t-fail",
        [
            ("d1_a_clip_000", SNOW, {"guardrail": "blocked"}),
            ("d1_b_clip_000", SNOW, {"guardrail": "none", "hallucination": hallucination(0.9)}),
        ],
        status="FAILED",
    )
    transfer_run(
        fake,
        tmp_path,
        "t-rej",
        [
            ("d1_a_clip_000", SNOW, {"hallucination": hallucination(0.1)}),
            ("d1_b_clip_000", SNOW, {"hallucination": hallucination(0.2)}),
        ],
        thresholds={"hallucination": 0.5},
    )
    transfer_run(
        fake, tmp_path, "t-warn", [("0f3c9a1e", SNOW, {"clip": ncore, "hallucination": hallucination(0.4)})], ncore=True
    )
    transfer_run(fake, tmp_path, "t-off", [("d1_a_clip_000", SNOW, {})], gate="QUALITY_GATE=0")
    left_noise = {
        **VI_OK,
        "structure": None,
        "broken": ["left: noise"],
        "views": {"front": {"class": "ok", "format": []}, "left": {"class": "broken", "reason": "noise"}},
    }
    transfer_run(
        fake, tmp_path, "t-mv", [("d1_a_clip_000", SNOW, {"view_integrity": left_noise})], views=("front", "left")
    )
    # an enforced check with no result fails the gate and the run
    transfer_run(
        fake,
        tmp_path,
        "t-qgf",
        [
            (
                "d1_a_clip_000",
                SNOW,
                {
                    "view_integrity": {"status": "error", "error": "input d1_a_clip_000.mp4: exit 1"},
                    "hallucination": hallucination(0.9),
                },
            ),
            ("d1_b_clip_000", SNOW, {"hallucination": hallucination(0.9)}),
        ],
        thresholds={"hallucination": 0.5},
        status="FAILED",
    )
    app = ui.App(fake)
    fail = app.run("transfer", ru("t-fail"))["results"]
    assert (
        fail["status"]
        == {
            "kind": "failed",
            "word": "0 of 2 usable · 1 blocked by the guardrail · 1 failed",
        }
        and "verdict" not in fail
    )
    assert (
        dict(fail["facts"])["Guardrails"] == "Not verified: some sample has no evidence that the Cosmos guardrail ran"
    )
    assert fail["warnings"][0].startswith("The Cosmos guardrail is not verified on every sample, so the run fails")
    # the warning sends the reader to the evidence logs: their block starts open
    assert [b.get("open") for b in fail["blocks"] if b["title"] == "Evidence and logs"] == [True]
    blocked, unverified = fail["items"]
    # a blocked video has no score. The other's shows (no limit: the gate did not run)
    assert blocked["cells"] == [{"kind": "idle", "word": "Not gated"}, "", {"kind": "caution", "word": "Blocked"}]
    # the log's path leaves the note: Read log opens it
    assert blocked["note"] == "blocked by the Cosmos guardrail"
    assert [f["button"] for f in blocked["files"]] == ["Play input", "Read log"]
    assert blocked["files"][1]["key"] == run_key("transfer", ru("t-fail"), f"outputs/{SNOW}/debug.log")
    assert unverified["cells"][1:] == ["0.90", {"kind": "caution", "word": "Not verified"}]
    assert unverified["note"].startswith("no evidence that the Cosmos guardrail ran")
    # all rejected is a verdict, not a failure
    rej = app.run("transfer", ru("t-rej"))["results"]
    assert rej["status"] == {"kind": "negative", "word": "0 accepted, 2 rejected"} and rej["verdict"] is True
    # warn-only: accept means no enforced check failed, so the outcome is not the run's verdict
    warn = app.run("transfer", ru("t-warn"))["results"]
    assert warn["status"] == {"kind": "ok", "word": "1 accepted"} and "verdict" not in warn
    assert dict(warn["facts"])["Gate mode"].startswith("Warn-only: no threshold is set")
    (item,) = warn["items"]
    assert item["note"] == "hallucination: below upstream default (warning)"
    assert item["files"][1] == {
        "key": run_key("transfer", ru("t-warn"), "inputs/0f3c9a1e.mp4"),
        "kind": "video",
        "label": "input",
        "button": "Play input",
    }  # INPUT=ncore: the converted input under inputs/
    off = app.run("transfer", ru("t-off"))["results"]
    assert dict(off["facts"])["Quality gate"] == "Off: QUALITY_GATE=0" and "Gate mode" not in dict(off["facts"])
    assert off["columns"] == ["Clip", "Guardrail"] and off["status"] == {"kind": "ok", "word": "1 sample"}
    mv = app.run("transfer", ru("t-mv"))["results"]
    assert dict(mv["facts"])["Multiview"] == "2 views: front, left"
    assert mv["items"][0]["cells"][0] == {"kind": "negative", "word": "Reject"}
    assert mv["items"][0]["note"].startswith("view_integrity: broken (left: noise)")
    assert mv["items"][0]["files"][0]["key"] == run_key(
        "transfer", ru("t-mv"), f"rejected/{SNOW}/d1_a_clip_000_{SNOW}_grid.mp4"
    )
    assert any("outputs/<preset>/" in n for n in mv["about"])
    qgf = app.run("transfer", ru("t-qgf"))["results"]
    assert qgf["status"] == {"kind": "failed", "word": "1 accepted, 1 rejected"}
    assert dict(qgf["facts"])["Quality gate"] == ui.GATE_STATES["failed"]
    assert qgf["warnings"][0].startswith(
        f"The quality gate failed (1 enforced check(s) without a result, e.g. d1_a_clip_000_{SNOW}: view_integrity)"
    )
    # a table per preset. Past PRESET_TABLES, one table with a Preset column
    rain = "real2real_rain"
    transfer_run(
        fake,
        tmp_path,
        "t-two",
        [
            ("d1_a_clip_000", SNOW, {"hallucination": hallucination(0.9)}),
            ("d1_b_clip_000", SNOW, {"guardrail": "blocked"}),
            ("d1_a_clip_000", rain, {"hallucination": hallucination(0.2)}),
        ],
        thresholds={"hallucination": 0.5},
        status="FAILED",
    )
    two = app.run("transfer", ru("t-two"))["results"]
    HALL = "Hallucination (≥\N{NO-BREAK SPACE}0.5)"  # the same columns in each preset table
    assert two["items"] == [] and [(b["title"], b["status"], b["columns"]) for b in two["blocks"][:2]] == [
        (
            SNOW,
            {"kind": "caution", "word": "1 accepted, 1 blocked by the guardrail"},
            ["Clip", "Verdict", HALL, "Guardrail"],
        ),
        (rain, {"kind": "negative", "word": "0 accepted, 1 rejected"}, ["Clip", "Verdict", HALL, "Guardrail"]),
    ]
    monkeypatch.setattr(ui_results_cosmos, "PRESET_TABLES", 1)
    one = ui.App(fake).run("transfer", ru("t-two"))["results"]
    assert one["columns"] == ["Clip", "Preset", "Verdict", HALL, "Guardrail"] and len(one["items"]) == 3
    assert [b["title"] for b in one["blocks"]] == ["Evidence and logs"]
    rows = {r["run_id"]: r.get("result") for r in app.runs("transfer")}
    assert rows[ru("t-fail")] is None  # a failed run gets no Result line
    assert rows[ru("t-rej")] == {"kind": "negative", "word": "All rejected", "text": "0 accepted, 2 rejected"}
    assert rows[ru("t-warn")] == {"kind": "ok", "word": "Accepted", "text": "1 accepted, warn-only"}
    assert rows[ru("t-off")] == {"kind": "idle", "word": "Gate off", "text": ""}
    # a broken view rejects without a threshold: not warn-only
    assert rows[ru("t-mv")] == {"kind": "negative", "word": "All rejected", "text": "0 accepted, 1 rejected"}


def test_transfer_scores_are_read_up_to_a_cap_and_a_bad_one_spoils_only_its_row(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(ui_results_cosmos, "SCORES_READ", 2)
    transfer_run(
        fake, tmp_path, "t-cap", [(f"d1_{x}_clip_000", SNOW, {"hallucination": hallucination(0.3)}) for x in "abc"]
    )
    base = run_key("transfer", ru("t-cap"))
    fake.s3["gpu"].objects[base + f"scores/{SNOW}/d1_a_clip_000_{SNOW}.json"] = b"{"
    keys = reads_of(fake, monkeypatch)
    app = ui.App(fake)
    res = app.run("transfer", ru("t-cap"))["results"]
    # read in parallel, so in any order
    assert sorted(k for k in keys if "/scores/" in k) == [
        base + f"scores/{SNOW}/d1_{x}_clip_000_{SNOW}.json" for x in "ab"
    ]
    assert [i.get("note") for i in res["items"]] == [None, "hallucination: below upstream default (warning)", None]
    # Scores opens a file the page did not read (past the cap) or could not read
    assert [[f["button"] for f in i["files"]] for i in res["items"]] == [
        ["Play output", "Play input", "Scores"],
        ["Play output", "Play input"],
        ["Play output", "Play input", "Scores"],
    ]
    assert "Checks and attribute answers are read for the first 2 samples: Scores opens the rest" in res["notes"]
    app.run("transfer", ru("t-cap"))  # kept in memory: nothing is read again
    assert len([k for k in keys if "/scores/" in k]) == 2


def test_the_transfer_reader_shares_the_gate_s_words_and_its_enforced_rule(tmp_path):
    judge = inspect.getsource(QG.judge).rstrip().splitlines()[-1]
    assert set(ui.VERDICT_LAMP) == set(re.findall(r'"(\w+)"', judge)) == {"accept", "reject", "degraded"}
    log = (
        "[1/3] Processing sample a\n" + "\n".join(TS.GUARDRAIL_RAN) + "\n[2/3] Processing sample b\n"
        f"{TS.GUARDRAIL_BLOCKED}\n[3/3] Processing sample c\n"
    )
    assert set(ui.GUARDRAIL_LAMP) == set(TS.guardrail_states(log, ["a", "b", "c"]).values())
    runner = (ROOT / "scripts/run_transfer.sh").read_text()
    statuses = set(re.findall(r'status(?:, reason)? = "(\w+)"', inspect.getsource(QG.cmd_decide))) | set(
        re.findall(r"\bqg_status (\w+)", runner)
    )
    assert set(ui.GATE_STATES) == set(ui.QG_STATUS_LAMP) == statuses == {"ok", "degraded", "off", "failed"}
    assert set(ui.THRESHOLD_TEXT) == set(QG.CHECKS)
    for check, text in ui.THRESHOLD_TEXT.items():
        assert ("≥" in text) == QG.passes(check, 1.0, 0.5) and ("≤" in text) == (not QG.passes(check, 1.0, 0.5))
    # the page, transfer_spec.py aggregate and records() agree on enforced or warn-only
    on = {"hallucination": "on", "attribute": "on"}
    for qg in (
        {"thresholds": {"hallucination": None}, "checks": on, "enforce_attribute": False},
        {"thresholds": {"hallucination": 0.6}, "checks": on, "enforce_attribute": False},
        {"thresholds": {"hallucination": None}, "checks": on, "enforce_attribute": True},
        {
            "thresholds": {"hallucination": None},
            "checks": {**on, "attribute": "off: PROMPT_TEXT set"},
            "enforce_attribute": True,
        },
        {"thresholds": {"hallucination": None}, "checks": on},
    ):  # an older status.json
        status = {"status": "ok", "reason": "", "counts": {"accept": 1, "reject": 0, "degraded": 0}, **qg}
        (tmp_path / "s.json").write_text(
            json.dumps(
                {"total": 1, "succeeded": 1, "quality_gate": status, "samples": [{"ok": True, "verdict": "accept"}]}
            )
        )
        (tmp_path / "jobs.tsv").write_text(f"0\t0\ti-1\t\t{tmp_path / 's.json'}\n")
        assert TS.main(["aggregate", "--jobs", str(tmp_path / "jobs.tsv"), "--out", str(tmp_path / "a.json")]) == 0
        enforced = json.loads((tmp_path / "a.json").read_text())["quality_gate_enforced"]
        params = {r[1]: r[2] for r in QG.records(status, "s3://b/r", "") if r[0] == "param"}
        assert ui.gate_enforced(status) is enforced, qg
        assert ui.line_transfer(params)["text"].endswith(", warn-only") is (not enforced), qg


def test_transfer_input_clips_play_only_from_a_known_bucket_s_clips(fake, tmp_path):
    buckets = {"gpu-bucket": "gpu", "lake-bucket": "lake"}
    assert ui._clip_file("s3://lake-bucket/clips/d1/a/clip_000.mp4", buckets)["b"] == "lake"
    for uri in (
        "s3://other/clips/d1/a.mp4",
        "s3://lake-bucket/raw/d1/a.mp4",
        "s3://lake-bucket/clips/d1/a.json",
        "s3://gpu-bucket/datasets/ncore/x/",
        "https://x/clips/a.mp4",
        None,
    ):
        assert ui._clip_file(uri, buckets) is None, uri
    raw = {
        "items": [
            {
                "name": "x",
                "files": [
                    {"b": "lake", "key": "clips/d1/a/clip_000.mp4"},
                    {"b": "lake", "key": "clips/../raw/d1/a.mp4"},
                    {"b": "lake", "key": "raw/d1/a.mp4"},
                    {"b": "elsewhere", "key": "clips/a.mp4"},
                    {"b": "gpu", "key": "clips/a.txt"},
                    {"b": "lake", "key": "clips/a\x1b.mp4"},
                ],
            }
        ],
        "columns": ["Clip"],
    }
    out = ui.finish_results(raw, "gpu", run_key("transfer", ru("t")), set(), [])
    assert out["items"][0]["files"] == [
        {"b": "lake", "key": "clips/d1/a/clip_000.mp4", "kind": "video", "label": "clip_000.mp4"}
    ]
    # an output or log outside the run's own folder is not offered
    summary = transfer_run(fake, tmp_path, "t-out", [("d1_a_clip_000", SNOW, {})], gate="QUALITY_GATE=0")
    summary["samples"][0]["output"] = f"s3://gpu-bucket/{P_XFER}outputs/x.mp4"
    summary["guardrails"]["evidence"] = ["s3://gpu-bucket/runs/desktop/i-0123456789abcdef0/debug.log"]
    fake.s3["gpu"].objects[run_key("transfer", ru("t-out"), "summary.json")] = json.dumps(summary).encode()
    res = ui.App(fake).run("transfer", ru("t-out"))["results"]
    assert [f["button"] for f in res["items"][0]["files"]] == ["Play input"] and "blocks" not in res


# --- run page and drive page: the operator's recordings converted to NCore (V4) (`data ncore`, `data sync-ncore`) ----
NC_CAMS = ("camera_front_wide_120fov", "camera_rear_tele_30fov")
NC_LIDARS = ("lidar_top_360fov",)


def georef_module():
    """The NCore job's recording_georef.py. It puts its own folder on sys.path, so restore the path."""
    saved = list(sys.path)
    try:
        return load_module("recording_georef_ui", ROOT / "containers/recording/recording_georef.py")
    finally:
        sys.path[:] = saved


def ncore_checks(
    rid=NC_RUN,
    *,
    drive="d1",
    start_s=30,
    duration_s=20,
    cameras=NC_CAMS,
    lidars=NC_LIDARS,
    reasons=(),
    warnings=(),
    source="extracted",
    written=True,
    motion=True,
):
    """checks/checks.json as ncore_convert.py run_job writes it, for a conversion that wrote its sequence."""
    doc = ui.NC._checks(drive, rid, start_s, duration_s, source)
    doc.update(recording_run="r1", reasons=list(reasons), warnings=list(warnings))
    if written:
        seq = doc["sequence_id"]
        stores = [{"path": f"{seq}.ncore4.zarr.itar", "md5": "x", "components": {"poses": {"default": {}}}}]
        stores += [
            {"path": f"{seq}.ncore4-{s}.zarr.itar", "md5": "x", "components": {kind: {s: {}}}}
            for kind, ss in (("cameras", cameras), ("lidars", lidars))
            for s in ss
        ]
        t0 = 1_700_000_000_000_000 + start_s * 10**6
        frame = lambda f, v, n: {"frame": f, "lidar_frame": f // 3, "speed_mps": v, "points": n}  # noqa: E731
        doc.update(
            window={
                "start_s": start_s,
                "duration_s": duration_s,
                "start_us": t0,
                "end_us": t0 + duration_s * 10**6 - 100_000,
            },
            estimate_bytes=1 << 30,
            sequence_meta={"sequence_id": seq, "component_stores": stores},
            sequence_sha256="a" * 64,
            sensors={
                s: {"written": 600 if s in cameras else 200, "outside": 1 if s in cameras else 0}
                for s in (*cameras, *lidars)
            },
            projection={
                c: {"standstill": frame(12, 0.04, 3412), "motion": frame(400, 8.31, 2980) if motion else None}
                for c in cameras
            }
            if lidars
            else {},
            files=["sequence/sequence.sha256", f"sequence/{seq}.json", *(f"sequence/{s['path']}" for s in stores)],
        )
    doc["verdict"] = "FAIL" if doc["reasons"] else "PASS"
    return doc


def test_the_ncore_page_explains_a_path_that_jumps_and_names_the_clean_span():
    doc = {
        **ncore_checks(NC_RUN),
        "warnings": ["poses:jump:5.5-6.5s", "poses:foldback:9s"],
        "pose_path": {"clean": {"start_s": 10.5, "end_s": 29.9}, "start_offset_us": 10500000},
    }
    raw = ui.read_ncore({"checks/checks.json": doc}, {"prefix": "x/", "names": set()})
    assert dict((f[0], f[1]) for f in raw["facts"])["Clean path"] == (
        "10.5–29.9 s after the first pose (AlpaSim --start-offset-us 10500000)"
    )
    said = " ".join(map(str, raw["warnings"])).lower()
    assert "the odometry jumps" in said and "turns back on itself" in said, raw["warnings"]
    quiet = ui.read_ncore({"checks/checks.json": {**doc, "warnings": []}}, {"prefix": "x/", "names": set()})
    assert "Clean path" not in [f[0] for f in quiet["facts"]]


def test_an_ncore_pass_without_a_frame_in_motion_says_timing_is_not_checked_and_how_to_check_it():
    # no frame at 2 m/s or more
    cam = NC_CAMS[0]
    doc = ncore_checks(NC_RUN, cameras=(cam,), motion=False, warnings=(f"projection:{cam}:no_motion",))
    names, prefix = {f"checks/projection_{cam}_standstill.png"}, ui.layout.run_prefix("ncore", NC_RUN, "restricted")
    raw = ui.read_ncore({"checks/checks.json": doc}, {"prefix": prefix, "names": names})
    res = ui.finish_results(raw, "restricted", prefix, names, [])
    (blk,) = [b for b in res["blocks"] if b.get("title_key") == cam]
    assert blk["title"] == "Front wide"
    assert res["status"]["word"] == "Checks passed" and res["headline"] == "Checks passed · timing not checked"
    assert blk["status"] == {"kind": "caution", "word": "No frame in motion"} and "about" not in blk
    assert len(blk["lead"]) == 1 and blk["lead"][0].startswith("No frame of this camera while the rig moved at 2 m/s")
    assert "To check the timing, convert a window in which the rig moves" in blk["lead"][0] and not res.get("warnings")
    # a motion frame that failed to draw is not a window without one
    drew = ncore_checks(NC_RUN, cameras=(cam,), motion=False, warnings=(f"projection:{cam}:motion:RuntimeError",))
    raw = ui.read_ncore({"checks/checks.json": drew}, {"prefix": prefix, "names": names})
    (blk,) = [b for b in raw["blocks"] if b.get("title_key") == cam]
    assert blk["lead"] and not any("convert a window" in t for t in blk["lead"]), blk["lead"]
    names |= {f"checks/projection_{cam}_motion.png"}
    both = ui.read_ncore(
        {"checks/checks.json": ncore_checks(NC_RUN, cameras=(cam,))}, {"prefix": prefix, "names": names}
    )
    assert "headline" not in both and not both["warnings"]  # both frames: nothing left out


def test_an_ncore_run_plays_its_front_camera_beside_its_lidar_from_above():
    # ncore_convert.bev_video. The block plays once the export's copy holds both
    cam, lid = NC_CAMS[0], "lidar_top"
    files = [f"checks/camera_{cam}.mp4", f"checks/lidar_bev_{lid}.mp4"]
    bev = {"camera": cam, "lidar": lid, "camera_video": files[0], "lidar_video": files[1], "fps": 10.0, "frames": 200}
    bev |= {"frame_step": 3, "frames_without_points": 4, "range_m": 50.0}
    prefix = ui.layout.run_prefix("ncore", NC_RUN, "restricted")
    names = {f"checks/projection_{cam}_{k}.png" for k in ("standstill", "motion")} | set(files)

    def blocks(doc, names):
        raw = ui.read_ncore({"checks/checks.json": doc}, {"prefix": prefix, "names": names, "exported": True})
        return raw, ui.finish_results(raw, "gpu", prefix, names, [])["blocks"]

    raw, out = blocks({**ncore_checks(NC_RUN, cameras=(cam,)), "bev_video": bev}, names)
    assert [(b["title"], b.get("title_key")) for b in out[:2]] == [
        ("Front wide", cam),
        ("Camera and lidar from above", None),
    ]
    vids = out[1]["videos"]
    assert [(v["key"], v["label"]) for v in vids] == [(prefix + files[0], cam), (prefix + files[1], f"lidar_bev_{lid}")]
    assert out[1]["facts"][:2] == [["Camera", "Front wide", {"title": cam}], ["Lidar", "Lidar top", {"title": lid}]]
    facts = {f[0]: f[1] for f in out[1]["facts"]}
    assert facts["Frames"] == "200 at 10 fps, 1 of every 3 camera frames" and facts["Frames without points"] == "4"
    assert out[1]["status"] == {"kind": "ok", "word": "Both videos"} and any("from above" in a for a in raw["about"])
    # no points: the block says it, not the top
    doc = ncore_checks(NC_RUN, cameras=(cam,), warnings=("bev_video:no_points",))
    raw, out = blocks({**doc, "bev_video": bev}, names)
    (blk,) = [b for b in out if b.get("videos")]
    assert blk["status"]["word"] == "No lidar points" and blk["lead"] and not raw["warnings"]
    # no player before the copy or for a path not the job's
    assert not any(b.get("videos") for b in blocks({**ncore_checks(NC_RUN), "bev_video": bev}, names - {files[1]})[1])
    odd = {**bev, "lidar_video": "checks/other.mp4"}
    assert not any(b.get("videos") for b in blocks({**ncore_checks(NC_RUN), "bev_video": odd}, names)[1])
    raw, _ = blocks({**ncore_checks(NC_RUN, warnings=("bev_video:RuntimeError",)), "bev_video": None}, names)
    assert raw["warnings"] == [
        "The check videos could not be written; they never fail a conversion (bev_video:RuntimeError)"
    ]


OUTCOME_JS = r"""
import fs from "node:fs";
const {lookKind} = await import(process.argv[3]);
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("function outcomeLamp(res) {"), js.indexOf("// The context line of the head"));
const lamp = new Function("status", "mask", "maskErr", "plural", "lookKind", `${part}; return outcomeLamp;`)(
  (kind, word) => `${kind}: ${word}`, (x) => x, (x) => x, (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`, lookKind);
const ok = {kind: "ok", word: "Checks passed"}, attention = [{title: "cam", kind: "caution", word: "No frame in motion"}];
console.log(JSON.stringify([
  lamp({status: ok, attention, headline: "Checks passed · timing not checked"}),
  lamp({status: ok, attention, headline: "1 warning", warnings: ["w"]}),
  lamp({status: ok, attention}),
  lamp({status: ok}),
]));
console.log(JSON.stringify([
  lamp({status: {kind: "caution", word: "3 of 5 usable · 1 rejected"}}),
  lamp({status: {kind: "ok", word: "GO"}, headline: "GO, 1 warning", warnings: ["the warm-ups differ"]}),
  lamp({status: {kind: "negative", word: "NO-GO"}}),
]));
"""


def _outcomes(tmp_path) -> list[list[str]]:
    script = tmp_path / "outcome.mjs"
    script.write_text(OUTCOME_JS)
    js = ui.STATIC / "js"
    r = subprocess.run(
        ["node", str(script), str(js / "run.js"), (js / "dom.js").as_uri()], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    return [json.loads(x) for x in r.stdout.splitlines()]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_outcome_says_the_reader_s_own_short_form_before_the_count_of_blocks_that_need_a_look(tmp_path):
    # js/run.js outcomeLamp: the count is (i), not △: nothing broke
    assert _outcomes(tmp_path)[0] == [
        "caution: Checks passed · timing not checked",
        "info: 1 check needs a look",
        "info: 1 check needs a look",
        "ok: Checks passed",
    ]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_result_that_needs_a_look_has_the_information_mark_and_a_warning_keeps_the_triangle(tmp_path):
    # a rejected variant broke nothing, so (i)
    assert _outcomes(tmp_path)[1] == ["info: 3 of 5 usable · 1 rejected", "caution: GO, 1 warning", "negative: NO-GO"]


IO_FOLD_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("function ioBlock(io, o) {"), js.indexOf("// The Lineage station's answer"));
const el = (tag, attrs, ...kids) => ({tag, attrs: attrs || {}, kids: kids.flat(9).filter((k) => k !== null && k !== undefined),
  querySelector: () => null, setAttribute() {}, addEventListener() {}});
const ioBlock = new Function("h", "section", "note", "watchFit", "ioRows", "identityRows", "ioData", "none", "status",
  "keyLabel", "isObj", "maskErr", "fitIds", `${part}; return ioBlock;`)(el, (t, o, ...k) => el("section", {id: o.id}, ...k),
  () => null, (x) => x, (rows) => (rows.length ? [el("dl", {})] : []), () => [], () => false, (s) => s, () => null, (k) => k,
  () => false, (x) => x, () => {});
const o = {page: "step", id: "stage-io", key: "stage|search"};
// (a search that asked something: a block with nothing on either side is none)
const io = {subject: {id: "r"}, input: [{k: "Query", v: "“a car”"}], output: []};
const open = ioBlock(io, o);
const fold = ioBlock(io, {...o, fold: "Latest search, not this clip: “a car”"});
const [summary, sec] = fold.kids;
console.log(JSON.stringify({open: [open.tag, open.attrs.id], fold: [fold.tag, fold.attrs.id, fold.attrs.open || false,
  summary.kids.map((k) => k.attrs.text), sec.tag, sec.attrs.id || null]}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_input_and_output_block_of_another_search_draws_closed_under_find_similar(tmp_path):
    # o.fold keeps the block's id, so a search answered on the page replaces it
    script = tmp_path / "io_fold.mjs"
    script.write_text(IO_FOLD_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "run.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == {
        "open": ["section", "stage-io"],
        "fold": [
            "details",
            "stage-io",
            False,
            ["Input and output", "Latest search, not this clip: “a car”"],
            "section",
            None,
        ],
    }


def test_the_ncore_copy_plan_is_data_ncore_export_s_own(fake, tmp_path):
    """What the export refuses gets no copy plan and no hand-off."""
    good = ncore_checks(NC_RUN)
    seq = good["sequence_id"]

    def page(doc, rid=NC_RUN):
        prefix = ui.layout.run_prefix("ncore", rid, "restricted")
        raw = ui.read_ncore({"checks/checks.json": doc}, {"prefix": prefix, "names": set()})
        return ui.finish_results(raw, "restricted", prefix, set(), [])

    files, errors = ui.NC.export_files(good, NC_RUN)
    plan = page(good)["sync"]
    assert not errors and [f"sequence/{f}" for f in plan["files"]] == [f for f in files if f.startswith("sequence/")]
    (nurec, label) = ui.ncore_handoffs(plan, "gpu-bucket")
    printed = dict(x.split("=", 1) for x in ui.NC.launch_values(good, f"s3://gpu-bucket/{plan['dataset']}"))
    assert nurec["params"] == {k: printed[k] for k in ("DATASET_S3", "CAMERAS", "LIDAR")}
    assert label["params"] == {k: printed[k] for k in ("DATASET_S3", "LIDAR_ID")}
    stores = good["sequence_meta"]["component_stores"]
    bad = [
        ({**good, "verdict": "FAIL", "reasons": ["x"]}, NC_RUN),
        (good, ulid_run(99)),
        ({**good, "schema": "someone/else"}, NC_RUN),
        ({**good, "sequence_id": seq + "/.."}, NC_RUN),
        ({**good, "sequence_sha256": None}, NC_RUN),
        (
            {**good, "sequence_meta": {"component_stores": [*stores, {"path": "../evil.itar", "components": {}}]}},
            NC_RUN,
        ),
        (
            {
                **good,
                "sequence_meta": {
                    "component_stores": [
                        *stores,
                        {"path": f"{seq}.ncore4-cam.zarr.itar", "components": {"cameras": {"Bad Id": {}}}},
                    ]
                },
            },
            NC_RUN,
        ),
        ({**good, "sequence_meta": {"component_stores": ["not a store"]}}, NC_RUN),
    ]
    for doc, rid in bad:
        out = page(doc, rid)
        assert "sync" not in out, (doc.get("verdict"), rid)
        try:
            assert ui.NC.export_files(doc, rid)[0] == []
        except AttributeError:  # the export itself stops on a store that is not an object
            pass
        if out["status"]["kind"] == "ok" and doc.get("sequence_sha256") is None:
            # data ncore-export's cause: no sequence_sha256, so convert the window again
            assert any("has no sequence_sha256" in w and "data ncore --drive" in w for w in out["warnings"])
        elif out["status"]["kind"] == "ok":
            assert any("data ncore-export would refuse" in w for w in out["warnings"])
    ds = {"dataset": "datasets/ncore/d1/r1/"}
    assert ui._sync_plan({"drive": "d1", "files": ["a/../b"], "cameras": [], "lidars": [], **ds}) is None
    assert ui._sync_plan({"drive": "d 1", "files": ["a"], "cameras": [], "lidars": [], **ds}) is None
    assert ui._sync_plan({"drive": "d1", "files": ["a"], "cameras": ["X"], "lidars": [], **ds}) is None
    assert ui._sync_plan({"drive": "d1", "files": ["a"], "cameras": [], "lidars": [], "dataset": "ncore/../x/"}) is None
    assert ui._sync_plan({"drive": "d1", "files": ["a"], "cameras": [], "lidars": [], **ds})["files"] == ["a"]


def test_the_ncore_reader_reads_the_fields_and_words_the_job_writes():
    def code(text):  # ignore layout: no whitespace, no trailing comma before a closing bracket
        return re.sub(r",([)\]}])", r"\1", re.sub(r"\s+", "", text))

    src = code((ROOT / "containers/recording/ncore_convert.py").read_text())
    base = ui.NC._checks("d1", "r", 0, 20, "extracted")
    for k in (
        "verdict",
        "reasons",
        "warnings",
        "drive",
        "recording_run",
        "sequence_id",
        "window",
        "camera_source",
        "sensors",
        "sequence_meta",
        "projection",
        "bev_video",
    ):
        assert k in base, k
    assert code('"start_us": interval[0], "end_us": interval[1]') in src
    assert code('{"frame": fi, "lidar_frame": int(li), "speed_mps": round(float(speed[fi]), 2),') in src
    assert code('"points": n}') in src
    assert code('f"projection_{cid}_{kind}.png"') in src and code('{"standstill":') in src and code('"motion":') in src
    assert [k for k, _ in ui.PROJECTION_KINDS] == ["standstill", "motion"]
    # _bev_block takes only these paths
    assert code('[out / f"camera_{cid}.mp4", out / f"lidar_bev_{lid}.mp4"]') in src
    assert code('"camera_video": f"checks/{files[0].name}", "lidar_video": f"checks/{files[1].name}",') in src
    assert code('["bev_video:no_points"] if got["frames_without_points"] == got["frames"]') in src
    assert code('f"bev_video:{type(e).__name__}"') in src
    assert code('{"written": 0, "outside": 0}') in code((ROOT / "scripts/ncore_write.py").read_text())
    assert set(ui.NCORE_VERDICT) == {"PASS", "FAIL"} and code('"FAIL" if doc["reasons"] else "PASS"') in src
    rg = georef_module()
    doc = rg._doc()
    for k in ("status", "reasons", "gnss_sensor", "fixes_used", "sigma_m", "baseline_m", "rms_m", "z_rms_m", "limits"):
        assert k in doc, k
    assert {"georef_min_fixes", "georef_min_baseline_m", "georef_max_rms_m", "georef_max_z_rms_m"} <= set(doc["limits"])
    assert set(ui.GEOREF_LAMP) == {"ok", "no_gnss", doc["status"]}
    for code in (
        "window_outside_poses",
        "window_too_large",
        "no_sensors",
        "poses:missing",
        "anonymised_stale:cam",
        "anonymised_missing:cam",
        "anonymised_frames:cam",
        "no_frames:cam",
        "read_back:camera_ids",
        "read_back:frames:cam",
        "read_back:KeyError",
        "error:ValueError",
        "verdict:FAIL",
        "verdict:missing",
        "not_ncore_ready",
        "lidar_deskewed_skipped:lid",
        "no_T_sensor_rig_skipped:x",
        "no_intrinsics_skipped:c",
        "no_frames_skipped:c",
        "georef:insufficient",
        "projection:no_lidar",
        "projection:cam:no_standstill",
        "projection:cam:no_motion",
        "projection:cam:motion:no_points",
        "projection:cam:standstill:RuntimeError",
        "bev_video:no_points",
        "bev_video:RuntimeError",
        "fixes:4<20",
        "baseline:12.5<30",
        "rms:2.1>1.5",
        "z_rms:4>3",
        "several_gnss_sensors",
        "no_T_sensor_rig:gnss",
    ):
        assert ui.ncore_word(code), code
    for code in re.findall(r'Refused\("([a-z_:]+)"\)|reasons\.append\("([a-z_:]+)"\)', src):
        assert ui.ncore_word("".join(code)), code
    assert ui.ncore_word("something_new") == ""
    # every name the jobs write has words (each f-string field as 1)
    found = []
    for rel, pat in (
        ("containers/recording/ncore_convert.py", r'(?:warnings\.append|reasons\.append|Refused)\(f?"([^"]+)"\)'),
        ("containers/recording/recording_checks.py", r'Finding\(f?"([^"]+)"[^\n]*ncore=True'),
        ("containers/recording/recording_checks.py", r'_warn_ncore\(f"([^"]+)"'),
        ("containers/recording/recording_checks.py", r'Finding\(f"([a-z_]+_skipped:[^"]+)"'),
        *(
            (str(f.relative_to(ROOT)), r'(?:warnings|reasons)\.append\(f?"([^"]+)"\)')
            for f in sorted((ROOT / "containers/dataset_import").glob("*.py"))
            if f.name.endswith("_ncore.py") or f.name == "adapter_physicalai_av.py"
        ),
    ):
        found += [re.sub(r"\{[^}]*\}", "1", c) for c in re.findall(pat, (ROOT / rel).read_text())]
    names = [c for c in found if not c.startswith("projection:")] + ["sensor_offsets:cam:-40"]
    assert len(names) > 40 and "lidar_model_shared:1" in names and "poses:1:gap:1s" in names
    assert [c for c in names if not ui.ncore_word(c)] == []
    assert (
        ui.ncore_word("poses:odom:rate:4.2<10")
        == "the poses of odom come at 4.2 Hz, below the 10 Hz that the conversion needs"
    )
    assert ui.ncore_word("lidar_frames:38_of_40") == "38 of the scene's 40 lidar frames were written"
    assert (
        ui.ncore_said("camera_frame:no_optical_axes")
        == "camera_frame:no_optical_axes (no description: see the run's log)"
    )
    assert ui_results_data._block_words("projection:cam_a:no_motion", "cam_a").startswith("No frame of this camera")
    assert ui_results_data._block_words("projection:cam_a:new", "cam_a") == ui.ncore_said("projection:cam_a:new")
    # the projection speeds the words quote are the job's
    assert (ui.NC.STANDSTILL_MPS, ui.NC.MOTION_MPS) == (0.2, 2.0)


def test_the_ncore_result_links_figures_and_commands_are_checked():
    assert ui._link_of({"drive": "d1"}) == {"drive": "d1"} and ui._link_of({"drive": "../x"}) is None
    assert ui._link_of({"drive": "d1", "b": "gpu"}) is None
    out = ui.finish_results(
        {
            "blocks": [
                {"title": "t", "figures": ["a.png", "b.mp4", "../c.png"], "commands": [f"make x TOKEN={HF}", 3, ""]}
            ]
        },
        "lake",
        run_key("ncore", ru("j")),
        {"a.png", "b.mp4"},
        [],
    )
    (b,) = out["blocks"]
    assert b["figures"] == [{"key": run_key("ncore", ru("j"), "a.png"), "kind": "image", "label": "a.png"}]
    assert b["commands"] == ["make x TOKEN=hf_…(redacted)"]
    assert ui.STEPS[1]["dirs"] == [["restricted", "anonymise"], ["restricted", "ncore"], ["restricted", "ncore-export"]]


# --- Stage 4 search results (data lake runs/stage=search-query/ and runs/stage=search/; neither writes run.json) ----
def test_a_search_takes_its_status_from_its_result_file_or_from_its_instance_and_log(fake):
    # once EC2 forgets the instance, a log older than the billing guard means the runner ended
    now = dt.datetime.now(dt.timezone.utc)
    live, gone, forgot, recent = (ulid_run(60 + n) for n in range(4))
    done, embedded = ulid_run(64), ulid_run(65)
    search_run(fake, SQ, search_result(hits=[search_hit(ck(2, 1), 0.9)]))
    for rid in (live, gone, forgot, recent):
        search_run(fake, rid)
    search_run(fake, done, search_result(hits=[]))
    fake.s3["lake"].objects[run_key("search-query", ru("other-tool"), "run.json")] = run_json(
        "search-query", ru("other-tool"), "FAILED"
    )
    search_run(
        fake,
        embedded,
        {"query": "a vehicle", "hits": [], "timing": {"clips": 3, "embedded": 3}},
        log=b"[PHASE +1s] pins\n",
        d="search",
    )
    mtime = {
        run_key("search-query", live, "query.log"): now - dt.timedelta(minutes=5),
        run_key("search-query", gone, "query.log"): now - dt.timedelta(minutes=20),
        run_key("search-query", recent, "query.log"): now - dt.timedelta(minutes=30),
        run_key("search-query", forgot, "query.log"): now
        - dt.timedelta(minutes=ui.RECORDLESS[("lake", "search-query")][2] + 5),
    }
    head = fake.s3["lake"].head_object
    fake.s3["lake"].head_object = lambda Bucket, Key: {**head(Bucket, Key), "LastModified": mtime.get(Key, T0)}
    states = {live: "running", gone: "terminated", SQ: "terminated"}  # forgot and recent: EC2 has forgotten them
    asked = []

    def describe(Filters):
        asked.extend(Filters[0]["Values"])
        return {
            "Reservations": [
                {
                    "Instances": [
                        {
                            "InstanceId": "i-0" + str(n),
                            "State": {"Name": states[i]},
                            "Tags": [{"Key": "RunId", "Value": i}],
                        }
                        for n, i in enumerate(Filters[0]["Values"])
                        if i in states
                    ]
                }
            ]
        }

    fake.others["ec2"].describe_instances = describe
    app = ui.App(fake)
    runs = {r["run_id"]: r for r in app.runs("search-query", "lake")}
    assert {k: r["status"] for k, r in runs.items()} == {
        SQ: "SUCCEEDED",
        done: "SUCCEEDED",
        live: "RUNNING",
        gone: "NO_RESULT",
        forgot: "NO_RESULT",
        recent: "UNKNOWN",
        ru("other-tool"): "FAILED",
    }
    # one lookup. A log past the guard needs none
    assert sorted(asked) == sorted([live, gone, recent])
    assert runs[SQ]["record"] == "result.json" and runs[SQ]["record_written"] is True
    assert runs[SQ]["finished"] == "2026-10-30T09:00:00Z" and "record_written" not in runs[gone]
    assert runs[SQ]["result"] == {"kind": "ok", "word": "1 hit", "text": "“rainy night pedestrian”", "match": "Both"}
    assert runs[done]["result"] == {
        "kind": "idle",
        "word": "No hits (the search ran)",
        "text": "“rainy night pedestrian”",
        "match": "Both",
    }
    assert (
        runs[ru("other-tool")]["has_run_json"] and "record" not in runs[ru("other-tool")]
    )  # another tool's run.json wins
    assert {ui.state(x) for x in ("NO_RESULT", "NO_RUN_JSON")} == {"caution"}
    # the run page opens the runner's own log (query.log / embed.log), not runs/<dir>/<id>/<dir>.log
    assert app.run("search-query", gone, "lake")["log_key"] == run_key("search-query", gone, "query.log")
    emb = app.run("search", embedded, "lake")
    assert emb["info"]["status"] == "SUCCEEDED" and emb["log_key"] == run_key("search", embedded, "embed.log")
    # the sample query found none of the 3 clips: not a green Indexed
    assert emb["info"]["result"] == {"kind": "caution", "word": "No sample hits", "text": "3 clips"}
    step = app.step("search")
    assert (step["state"], step["latest"]["id"]) == ("running", live) and step["counts"]["running"] == 1
    # reads only. list_executions finds the Transfer batch that a search started
    assert {name for _, name in fake.calls} <= {
        "get_parameter",
        "get_parameters",
        "list_objects_v2",
        "get_object",
        "head_object",
        "describe_instances",
        "get_caller_identity",
        "list_executions",
    }


def test_the_search_status_rule_matches_the_runners_files_and_billing_guards():
    # the guard is the longest shutdown -h +N (user data and runner), so no search instance runs past it
    def guards(*paths):
        return max(int(n) for p in paths for n in re.findall(r"shutdown -h \+(\d+)", (ROOT / p).read_text()))

    query, embed = (
        (ROOT / "containers/search/run_query.sh").read_text(),
        (ROOT / "containers/search/run_embed.sh").read_text(),
    )
    assert ui.RECORDLESS[("lake", "search-query")] == (
        "result.json",
        "query.log",
        guards("bin/search.sh", "containers/search/run_query.sh"),
    )
    assert 'pai_run_dir datalake search-query "$RUN_ID"' in query and 'S3="s3://$BUCKET/${RUN_DIR%/}"' in query
    assert 'aws s3 cp result.json "$S3/result.json"' in query and '"$S3/query.log"' in query
    assert 'OUT_KEY="${RUN_DIR}result.json"' in (ROOT / "bin/search.sh").read_text()
    # the embed runs as a Batch job: its guard is the job timeout, by default
    assert ui.RECORDLESS[("lake", "search")] == (
        "search_result.json",
        "embed.log",
        config.BY_CTX["searchEmbedTimeoutHours"].default * 60,
    )
    assert 'pai_run_dir datalake search "$RUN_ID"' in embed and 'S3="s3://$BUCKET/${RUN_DIR%/}"' in embed
    assert 'aws s3 cp search_result.json "$S3/search_result.json"' in embed and '"$S3/embed.log"' in embed
    # the index file is written only after the indexing succeeded
    assert embed.index("index_step(vector_index.put, v, vb, INDEX, records)") < embed.index(
        'json.dump(out, open("search_result.json", "w")'
    )
    for d in ("search-query", "search"):
        assert ["lake", d] in next(s for s in ui.STEPS if s["id"] == "search")["dirs"] and d in ui.RESULTS


def test_search_results_show_the_query_its_hits_and_the_transfer_plan_to_copy(server, fake, monkeypatch):
    keys = [ck(2, 2, "front"), ck(3, 3, "rear"), ck(2, 4, "front")]
    lake_clips(fake, *keys)
    long = "A wet four-way junction at dusk " * 12
    hits = [
        search_hit(
            keys[0],
            0.912345,
            caption=f"{long} {HF}",
            vector_score=0.88,
            keyword_score=11.2,
            tag_weather="rain",
            tag_has_pedestrians=True,
            tag_has_cyclists=False,
            tag_critical_objects=["fire_truck", "none"],
            tag_scene_complexity=3,
        ),
        search_hit(keys[1], 0.8, caption=None, tag_description_one_line="wet road at night"),
        search_hit(keys[2], 0.71, caption=""),
    ]
    search_run(
        fake,
        SQ,
        search_result(
            f"rainy night {HF} in {ACCOUNT}",
            k=10,
            hits=hits,
            sync={"updated": 3, "unchanged": 41, "not_embedded": 2, "failed": 1},
        ),
    )
    r = ui.App(fake).run("search-query", SQ, "lake")
    res, p = r["results"], run_key("search-query", SQ)
    assert r["info"]["status"] == "SUCCEEDED" and r["next"] == [] and res["sources"] == [p + "result.json"]
    assert res["status"] == {"kind": "ok", "word": "3 hits"} and "verdict" not in res and "files" not in res
    assert dict(res["facts"]) == {
        "Query": f"“rainy night hf_…(redacted) in {ACCOUNT}”",
        "Mode": "Both: meaning and words",
        "Results": "up to 10",
        "Filter": "None",
        "Index": "clips-cosmos-embed1",
        "Sent to a model": "The query text only, to Cosmos Embed (Embed1)",
        "Index sync": "3 clips updated, 41 unchanged, 2 not embedded, 1 failed",
        "Search took": "0.84 s",
        "Attribution": "Built on NVIDIA Cosmos",
    }
    assert res["columns"] == ["Clip", "Rank", "Score", "Drive"]
    assert [(i["name"], i["cells"]) for i in res["items"]] == [
        (keys[0], ["1", "0.9123", "drv2"]),
        (keys[1], ["2", "0.8000", "drv3"]),
        (keys[2], ["3", "0.7100", "drv2"]),
    ]
    assert [(i["match"], i["raw"]) for i in res["items"][:2]] == [
        ("Both", "cosine 0.880 · BM25 11.20"),
        ("Both", "cosine – · BM25 –"),
    ]
    # cut where `search embed` cuts it
    first = res["items"][0]["note"]
    assert len(first) == ui.CAPTION_MAX and first.endswith("…") and HF not in first
    assert res["items"][1]["note"] == "wet road at night" and "note" not in res["items"][2]
    # no chip for a false flag, none or the one-line description
    assert (
        res["grid"] == "hits"
        and res["items"][0]["caption"] == first
        and res["items"][1]["caption"] == "wet road at night"
    )
    assert res["items"][0]["tags"] == ["rain", "fire truck", "pedestrians", "complexity 3/10"]  # the schema's order
    assert res["items"][1]["tags"] == ["rain"] and "caption" not in res["items"][2]
    # the object stream checks the key again, no-store
    assert [i["files"] for i in res["items"]][0] == [
        {"b": "lake", "key": keys[0], "kind": "video", "label": "front.mp4", "button": "Play"}
    ]
    assert res["warnings"] == ["1 index update failed: query.log has the errors ([sync] error)"]
    assert res["notes"] == [f"2 listed clips have no vector in the index yet: {CLI} search embed adds them"]
    # pipeline run starts billed work only after its plan, in the operator's terminal. --k is the default, at most
    # the saved k and the hits
    (nxt,) = res["blocks"]
    assert nxt["title"] == "Transfer variants of the top hits"
    assert nxt["commands"] == [f"{CLI} pipeline run --search-run {SQ} --k 3 --region us-east-2"]
    assert "starts nothing" in nxt["notes"][0]
    resp, body = request(server, "GET", f"/api/run?b=lake&dir=search-query&id={SQ}")
    text = body.decode()
    assert resp.status == 200 and resp.getheader("Cache-Control") == "no-store"
    assert ACCOUNT not in text and HF not in text and "••••••••9012" in text
    resp, body = request(server, "GET", f"/api/object?b=lake&key={urllib.parse.quote(keys[0])}")
    assert resp.status in (200, 206) and resp.getheader("Cache-Control") == "no-store" and body == b"clip"
    # the plan follows the UI's regions and profile, and --k stops at the default
    many = [search_hit(layout.clip_file("own", f"drv{n}", 0, "f"), 1 - n / 10) for n in range(2, 9)]
    lake_clips(fake, *(h["id"] for h in many))
    search_run(fake, ulid_run(101), search_result(k=7, hits=many))
    monkeypatch.setenv("AWS_PROFILE", "ops")
    fake.src_region = "eu-west-1"
    (nxt,) = ui.App(fake).run("search-query", ulid_run(101), "lake")["results"]["blocks"]
    assert nxt["commands"] == [
        f"{CLI} pipeline run --search-run {ulid_run(101)} --k {ui.SEARCH_K} "
        "--region us-east-2 --src-region eu-west-1 --profile ops"
    ]
    assert re.search(rf"^QUERY_K_DEFAULT={ui.SEARCH_K}$", (ROOT / "bin/pipeline-run.sh").read_text(), re.M)


def test_a_v2_hit_card_has_its_edge_case_and_counts_its_interactions_and_events(fake):
    """x_ fields come last, and free text and the timeline get no chip. An event without a time still counts."""
    keys = [ck(2, 2, "front"), ck(3, 3, "rear")]
    lake_clips(fake, *keys)
    timeline = json.dumps(
        {
            "tag_interactions": [{"kind": "cut_in", "actor": "car", "t_start_s": 1.2, "t_end_s": 2.0}],
            "tag_events": [{"kind": "lead_braking", "t_start_s": 0.8}, {"kind": "turn_left"}],
        }
    )
    hits = [
        search_hit(
            keys[0],
            0.9,
            x_site_zone="yard",
            x_site_note="gate open, two cones",
            tag_has_pedestrians=True,
            tag_junction="roundabout",
            tag_edge_case=True,
            tag_edge_case_kind="sensor_artefact",
            tag_edge_case_reason="lens flare",
            tag_interactions=["cut_in"],
            tag_timeline=timeline,
            tag_schema_version="v2",
        ),
        search_hit(keys[1], 0.8, tag_schema_version="v1"),
    ]
    search_run(fake, SQ, search_result("cut in", k=10, hits=hits))
    a, b = ui.App(fake).run("search-query", SQ, "lake")["results"]["items"]
    assert a["tags"] == ["roundabout", "rain", "pedestrians", "yard"] and "v1" not in a and "more" not in a
    assert (a["edge"], a["problem"]) == ("sensor artefact – lens flare", True)
    assert (a["interactions"], a["events"]) == (1, 2) and not {"relations", "cues"} & set(a)
    assert {"cut in", "lead braking", "turn left", "yard"} <= set(a["words"].split(" · "))
    assert b["v1"] is True and b["tags"] == ["rain"] and not {"edge", "interactions", "events"} & set(b)


def test_a_hit_card_shows_six_chips_that_each_say_one_thing_and_links_the_rest(fake):
    """Each word once, and no v1 manoeuvre beside the v2 lateral. `words` holds every chip for the filter."""
    key = ck(4, 1, "front")
    lake_clips(fake, key)
    hit = search_hit(
        key,
        0.9,
        tag_road_type="urban",
        tag_time_of_day="night",
        tag_lighting="night_lit",
        tag_road_users=["car", "pedestrian"],
        tag_critical_objects=["pedestrian"],
        tag_has_pedestrians=True,
        tag_traffic_density="light",
        tag_lane_count="two",
        tag_scene_complexity=6,
        tag_ego_maneuver="lane_change_right",
        tag_ego_lateral="pull_over",
        tag_edge_case=True,
        tag_edge_case_kind="vru_in_ego_path",
        tag_edge_case_reason="A child crosses.",
    )
    search_run(fake, SQ, search_result("a child", hits=[hit]))
    (it,) = ui.App(fake).run("search-query", SQ, "lake")["results"]["items"]
    assert it["tags"] == ["urban", "rain", "night", "lit road", "car", "pedestrian"] and len(it["tags"]) == ui.HIT_TAGS
    rest = ["2 lanes", "light traffic", "pull over", "complexity 6/10"]  # the schema's groups after HIT_FIRST
    assert it["more"] == len(rest) and it["words"].split(" · ") == [*it["tags"], *rest]
    assert "lane change right" not in it["words"] and "pedestrians" not in it["words"]
    assert (it["edge"], it["problem"]) == ("VRU in ego path – A child crosses.", False)
    assert it["caption"] == f"Caption of {key}." and "interactions" not in it


def _clip_window(fake, source="own"):
    """Drive dr-a, two cameras: clip 0 both (front captioned and tagged, rear caption blocked), clip 1 rear only, clip 2
    front with a caption only, clip 3 front with neither."""
    lake, rid = fake.s3["lake"].objects, ru("cap-clip")
    front, rear = "camera_front_wide_120fov", "camera_rear_tele_30fov"
    lake[layout.clips_index_key(source, "dr-a")] = json.dumps(
        {
            "cameras": [front, rear],
            "clips": [
                {"clip": 0, "cameras": [front, rear]},
                {"clip": 1, "cameras": [rear]},
                {"clip": 2, "cameras": [front]},
                {"clip": 3, "cameras": [front]},
            ],
        }
    ).encode()
    lake[layout.drive_key("dr-a")] = json.dumps(
        {"drive_id": "dr-a", "source": source, "vehicle_id": "van01", "mounts": [{"rig_id": "rig1", "rig_rev": 1}]}
    ).encode()
    at = lambda n, cam, kind="mp4": layout.clip_file(source, "dr-a", n, cam, kind)  # noqa: E731
    passed = {"verdict": "pass"}
    doc = lambda cam, e: json.dumps(  # noqa: E731
        {
            "schema_version": layout.CAPTION_SCHEMA,
            "run_id": rid,
            "model": "nvidia/Cosmos-Reason1-7B",
            "prompt": "Describe the scene.",
            "clips": [{"name": f"{cam}.mp4", "start_s": 0.0, "end_s": 4.0, **e}],
        }
    ).encode()
    for n, cam in ((0, front), (0, rear), (1, rear), (2, front), (3, front)):
        lake[at(n, cam)] = b"v"
    lake[at(0, front, "captions.json")] = doc(front, {"caption": "Rain at night.", "text_guardrail": passed})
    lake[at(0, rear, "captions.json")] = doc(
        rear, {"caption": None, "withheld": layout.TEXT_WITHHELD, "text_guardrail": {"verdict": "blocked"}}
    )
    lake[at(2, front, "captions.json")] = doc(front, {"caption": "A dry road.", "text_guardrail": passed})
    tags = {"tag_weather": "rain", "tag_lane_count": "two", "tag_has_cyclists": False}
    lake[at(0, front, "tags.json")] = json.dumps(
        {
            "schema_version": "v2",
            "prompt_version": "v4",
            "model": "us.anthropic.claude-opus-5-5",
            "clips": {f"{front}.mp4": {"tags": tags, "extracted_at": "2026-11-20T10:00:00Z", "text_guardrail": passed}},
        }
    ).encode()
    return at, front, rear, rid


def test_the_clip_page_reads_one_clip_s_cameras_caption_tags_and_files_and_refuses_other_keys(
    server, fake, monkeypatch
):
    """By a camera's video or by the clip's folder (then the first front camera). A withheld caption never has its
    text."""
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    at, front, rear, rid = _clip_window(fake)
    get = lambda key: request(server, "GET", f"/api/clip?key={urllib.parse.quote(key, safe='')}")  # noqa: E731
    r, body = get(at(0, front))
    assert r.status == 200 and r.getheader("Cache-Control") == "no-store"
    d = json.loads(body)
    c, folder = d["clip"], layout.clip_dir("own", "dr-a", 0)
    assert (c["folder"], c["n"], c["drive"], c["source"], c["vehicle"], c["rig"]) == (
        folder,
        0,
        "dr-a",
        "own",
        "van01",
        "rig1-r01",
    )
    assert c["window"] == {"s": 4, "start_s": 0, "end_s": 4} and c["camera"] == front
    assert [(x["camera"], x["state"]) for x in c["cameras"]] == [(front, "tags"), (rear, "withheld")]
    assert d["caption"] == {
        "state": "ok",
        "text": "Rain at night.",
        "model": "nvidia/Cosmos-Reason1-7B",
        "prompt": "Describe the scene.",  # what the model got with the video
        "verdict": "pass",
        "run_id": rid,
    }
    tags = d["tags"]
    assert {k: tags[k] for k in ("state", "model", "schema_version", "prompt_version")} == {
        "state": "ok",
        "model": "us.anthropic.claude-opus-5-5",
        "schema_version": "v2",
        "prompt_version": "v4",
    }
    # grouped by results.tag_view
    stated = [f["value"] for g in tags["groups"] for f in g["fields"]]
    assert tags["values"] > 0 and stated and isinstance(tags["timeline"], list)
    assert d["files"] == {
        "video": at(0, front),
        "captions": at(0, front, "captions.json"),
        "tags": at(0, front, "tags.json"),
    }
    assert (d["before"], d["after"]) == (None, layout.clip_dir("own", "dr-a", 1))  # clip 1 has no front video
    assert d["example"] == at(0, front) and d["confidential"] is False and d["bucket_uri"] == "s3://lake-bucket/"
    app = ui.App(fake)
    held = app.clip(at(0, rear))
    assert held["caption"]["state"] == "withheld" and held["caption"]["verdict"] == "blocked"
    assert "text" not in held["caption"] and held["tags"] == {"state": "held"}
    # clip 1's folder: its one camera. Clip 2 has no rear video, so its folder is next
    one = app.clip(layout.clip_dir("own", "dr-a", 1))
    assert one["clip"]["camera"] == rear and (one["before"], one["after"]) == (
        at(0, rear),
        layout.clip_dir("own", "dr-a", 2),
    )
    assert [x["state"] for x in one["clip"]["cameras"]] == ["absent", "none"] and "key" not in one["clip"]["cameras"][0]
    # with no caption, no tags plan
    tags_plan = hints.cmd("search tags", drive="dr-a", src_region=app.aws.src_region)
    assert app.clip(at(2, front))["tags"] == {"state": "none", "plan": tags_plan}
    bare = app.clip(at(3, front))
    assert bare["caption"] == {
        "state": "none",
        "plan": hints.cmd("launch caption", drive="dr-a", src_region=app.aws.src_region),
    }
    assert bare["tags"] == {"state": "none"} and bare["files"] == {
        "video": at(3, front),
        "captions": None,
        "tags": None,
    }
    assert "--yes" not in tags_plan + bare["caption"]["plan"]
    # a window camera with no video in this clip
    absent = app.clip(at(1, front))
    assert absent["caption"] == {"state": "absent"} and absent["files"]["video"] is None and "example" not in absent
    for bad in (
        "clips/x",
        at(0, front, "captions.json"),
        at(0, "camera_side"),
        folder + "../" + f"{front}.mp4",
        folder + f"x/{front}.mp4",
    ):
        assert get(bad)[0].status == 400, bad
    assert get(layout.clip_dir("own", "dr-a", 9))[0].status == 404
    _clip_window(fake, "physicalai-av")
    assert app.clip(layout.clip_file("physicalai-av", "dr-a", 0, front))["confidential"] is True


def test_the_clip_page_offers_a_nurec_scene_around_the_clip(fake, monkeypatch):
    """An NCore-ready drive gets a 20 s data ncore window, kept inside its clips (16 s here). An import with a passed
    NCore copy gets NuRec's Use in."""
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    at, front, _, _ = _clip_window(fake)
    lake, restricted, gpu = (fake.s3[b].objects for b in ("lake", "restricted", "gpu"))
    run = "01jaaaaaaaaaaaaaaaaaaaaaaa"
    verdict = layout.extracted_record_key("own", "dr-a", run, "verdict.json")
    assert "scene" not in ui.App(fake).clip(at(0, front))  # no recording verdict yet
    restricted[verdict] = json.dumps({"verdict": "PASS", "ncore_ready": True, "drive_id": "dr-a"}).encode()
    app = ui.App(fake)
    scene = app.clip(at(2, front))["scene"]
    assert {k: scene[k] for k in ("start_s", "duration_s", "end_s", "first", "last")} == {
        "start_s": 0,
        "duration_s": 16,
        "end_s": 16,
        "first": 0,
        "last": 3,
    }
    assert scene["plan"] == hints.cmd(
        "data ncore", drive="dr-a", start_s="0", duration_s="16", src_region=app.aws.region_of("lake")
    )
    restricted[verdict] = json.dumps({"verdict": "PASS", "ncore_ready": False, "drive_id": "dr-a"}).encode()
    assert "scene" not in ui.App(fake).clip(at(2, front))
    # an import's NCore copy (data import --ncore) is only in the artifacts bucket
    rec = json.loads(lake[layout.drive_key("dr-a")])
    lake[layout.drive_key("dr-a")] = json.dumps({**rec, "kind": "import"}).encode()
    del restricted[verdict]
    gpu[layout.ncore_checks_key("own", "dr-a", run)] = json.dumps(
        {"verdict": "PASS", "sensors": {"cameras": [front], "lidars": ["lidar_top_360fov"]}}
    ).encode()
    scene = ui.App(fake).clip(at(0, front))["scene"]
    seq = f"s3://gpu-bucket/{layout.drive_prefix('ncore', 'own', 'dr-a', run)}sequence/"
    (row,) = scene["next"]
    assert scene["dataset"] == seq and "plan" not in scene and row["stage"] == "nurec"
    assert row["params"] == {"DATASET_S3": seq, "CAMERAS": front, "LIDAR": "lidar_top_360fov"}
    # a converted sequence gets the step once its meta file is there
    conv = {"verdict": "PASS", "sequence_id": "pai_x", "sensors": {front: 599, "lidar_top_360fov": 199}}
    gpu[layout.ncore_checks_key("own", "dr-a", run)] = json.dumps(conv).encode()
    assert "scene" not in ui.App(fake).clip(at(0, front))
    gpu[seq.removeprefix("s3://gpu-bucket/") + "pai_x.json"] = json.dumps({"component_stores": []}).encode()
    assert ui.App(fake).clip(at(0, front))["scene"]["next"][0]["params"] == row["params"]


def test_the_clip_page_says_withheld_only_for_tags_that_their_text_check_withheld(fake):
    at, front, _rear, _rid = _clip_window(fake)
    key = at(2, front, "tags.json")

    def page(entry):
        fake.s3["lake"].objects[key] = json.dumps({"schema_version": "v2", "clips": {f"{front}.mp4": entry}}).encode()
        d = ui.App(fake).clip(at(2, front))
        return d["tags"]["state"], d["clip"]["cameras"][0]["state"]

    assert page({"tags": {"tag_weather": "rain"}, "text_guardrail": {"verdict": "blocked"}}) == ("withheld", "caption")
    assert page({"tags": ["rain"], "text_guardrail": {"verdict": "pass"}}) == ("unreadable", "caption")
    assert page({"tags": {}, "text_guardrail": {"verdict": "pass"}}) == ("ok", "tags")


FOLDER_WORDS_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("const TOP_WORD = "), js.indexOf("async function viewBrowse("));
const ULID = /^[0-7][0-9a-hjkmnp-tv-z]{25}$/, cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const partWord = new Function("ULID", "cap", `${part}; return partWord;`)(ULID, cap);
console.log(JSON.stringify(process.argv[3].split("/").filter(Boolean).map(partWord)));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_drive_s_ncore_folder_is_titled_in_words_not_by_its_key(tmp_path):
    # js/run.js partWord: a phone must not get a five-line raw prefix as a title
    script = tmp_path / "folder_words.mjs"
    script.write_text(FOLDER_WORDS_JS)
    key = "ncore/source=own/drive_id=dr-a/run_id=01m667evw00000000000000007/sequence/"
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "run.js"), key], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == ["NCore", "Source own", "Drive dr-a", "Run 01m667ev\u2026", "Sequence"]


def test_a_folder_of_an_ncore_sequence_opens_the_drive_s_original_clips_of_its_seconds(fake):
    """A sequence is <drive>_t<start>_d<duration> or <drive>-<start>s-<end>s[-<tag>], the drive in any case."""
    _clip_window(fake)  # dr-a: clips 0-3 of its 4 s window
    lake, gpu = fake.s3["lake"].objects, fake.s3["gpu"].objects
    lake[layout.clips_index_key("own", "dr-a", 10)] = json.dumps({"cameras": [], "clips": [{"clip": 0}]}).encode()
    folder = "datasets/own/dr-a-5s-9s/"
    for name in ("dr-a_t5_d4.json", "dr-a_t5_d4.ncore4.zarr.itar", "sequence.sha256"):
        gpu[folder + name] = b"x"
    app = ui.App(fake)
    w4, w10 = layout.clips_prefix("own", "dr-a"), layout.clips_prefix("own", "dr-a", 10)
    clip = lambda p, n, w: {"clip": n, "start_s": n * w, "end_s": (n + 1) * w, "prefix": f"{p}clip={n:06d}/"}  # noqa: E731
    assert app.browse("gpu", folder)["origin"] == {
        "sequence": "dr-a_t5_d4",
        "drive": "dr-a",
        "start_s": 5,
        "end_s": 9,
        "source": "own",
        "windows": [
            {"window": 4, "prefix": w4, "clips": [clip(w4, 1, 4), clip(w4, 2, 4)], "more": 0},
            {"window": 10, "prefix": w10, "clips": [clip(w10, 0, 10)], "more": 0},
        ],
    }
    own = "datasets/own/dr-a-9s-13s-lidar/"
    for name in ("Dr-A-9s-13s-x12p08.json", "Dr-A-9s-13s-x12p08.ncore4.zarr.itar"):
        gpu[own + name] = b"x"
    got = app.browse("gpu", own)["origin"]
    assert (got["sequence"], got["drive"], got["start_s"], got["end_s"]) == ("Dr-A-9s-13s-x12p08", "dr-a", 9, 13)
    assert got["windows"][0]["clips"] == [clip(w4, 2, 4), clip(w4, 3, 4)]
    gpu["datasets/other/dr-zz_t0_d20.json"] = gpu["datasets/other/dr-zz_t0_d20.ncore4.zarr.itar"] = b"x"
    assert app.browse("gpu", "datasets/other/")["origin"] == {
        "sequence": "dr-zz_t0_d20",
        "drive": "dr-zz",
        "start_s": 0,
        "end_s": 20,
        "windows": [],
    }
    # no clips.json (no clips, or split not finished): no clip links
    lake[layout.drive_key("dr-nc")] = json.dumps({"drive_id": "dr-nc", "source": "own"}).encode()
    gpu["datasets/nc/dr-nc_t264_d32.json"] = gpu["datasets/nc/dr-nc_t264_d32.ncore4.zarr.itar"] = b"x"
    got = app.browse("gpu", "datasets/nc/")["origin"]
    assert (got["drive"], got["source"], got["windows"]) == ("dr-nc", "own", [])
    lake[layout.clips_prefix("own", "dr-nc") + "clip=000066/done/front.json"] = b"{}"
    assert app.browse("gpu", "datasets/nc/")["origin"]["windows"] == []

    # a failed read gives its code, never a none
    def denied(*a, **kw):
        raise ClientError("AccessDenied")

    for name in ("dr-a_t5_d4.json", "dr-a_t5_d4.ncore4.zarr.itar"):
        gpu["datasets/dn/" + name] = b"x"
    with mock.patch.object(fake.s3["lake"], "list_objects_v2", denied):
        got = ui.App(fake).browse("gpu", "datasets/dn/")["origin"]
    assert (got["source"], got["windows"], got["error"]) == ("own", [], "AccessDenied")
    with mock.patch.object(fake.s3["lake"], "get_object", denied):
        got = ui.App(fake).browse("gpu", "datasets/dn/")["origin"]
    assert "source" not in got and (got["windows"], got["error"]) == ([], "AccessDenied")
    for seq in ("dr-a_t0_d4", "dr-a_t4_d4"):
        gpu[f"datasets/two/{seq}.json"] = gpu[f"datasets/two/{seq}.ncore4.zarr.itar"] = b"x"
    assert "origin" not in app.browse("gpu", "datasets/two/")
    gpu["datasets/nostore/dr-a_t0_d4.json"] = b"x"
    gpu["datasets/noname/scene.json"] = gpu["datasets/noname/scene.ncore4.zarr.itar"] = b"x"
    assert "origin" not in app.browse("gpu", "datasets/nostore/")
    assert "origin" not in app.browse("gpu", "datasets/noname/")
    assert "origin" not in app.browse("gpu", layout.drive_prefix("ncore", "own", "dr-a"))


def test_a_clip_window_card_without_the_camera_names_the_cameras_that_the_clip_has(fake):
    """Absent, not No caption. Its button switches to a named camera."""
    at, front, rear, _ = _clip_window(fake)
    items = ui.App(fake).window_clips(layout.clips_prefix("own", "dr-a"), front)["items"]
    assert [x["state"] for x in items] == ["tags", "absent", "caption", "none"]
    assert items[1]["cameras"] == [rear] and items[1]["files"] == [] and "cameras" not in items[0]
    assert items[0]["tags"] == ["rain", "2 lanes"] and "more" not in items[0]


def test_a_caption_run_shows_each_clip_s_tags_and_jumps_from_its_tags_count_to_them(fake):
    """caption_run_captions: a hit card's chips. A withheld caption's row has none."""
    at, front, rear, _ = _clip_window(fake)
    lake, rid = fake.s3["lake"].objects, ru("cap-run-tags")
    doc = json.loads(run_json("caption", rid))
    doc["inputs"] = [{"name": "clip", "uri": f"s3://lake-bucket/{at(n, cam)}"} for n, cam in ((0, front), (0, rear))]
    doc["outputs"] = [
        {"name": "captions", "uri": f"s3://lake-bucket/{at(0, front, 'captions.json')}"},
        {"name": "captions-withheld", "uri": f"s3://lake-bucket/{at(0, rear, 'captions.json')}"},
        {"name": "tags", "uri": f"s3://lake-bucket/{at(0, front, 'tags.json')}"},
    ]
    lake[run_key("caption", rid) + "run.json"] = json.dumps(doc).encode()
    r = ui.App(fake).run("caption", rid, "lake")
    c = r["captions"]
    rows = {x["name"]: x for x in c["clips"]}
    assert rows[f"{front}.mp4"]["tags"] == ["rain", "2 lanes"] and rows[f"{rear}.mp4"]["withheld"] is True
    assert "tags" not in rows[f"{rear}.mp4"] and (c["tag_model"], c["tag_schema"]) == (
        "us.anthropic.claude-opus-5-5",
        "v2",
    )
    assert [f for f in r["results"]["facts"] if f[0] == "Tags"] == [["Tags", "1", {"jump": "run-output"}]]
    assert ui_results._fact_extra({"jump": "elsewhere"}) is None


def test_a_sensor_id_reads_as_its_camera_word_and_two_alike_keep_their_field_of_view():
    # results_words.sensor_word must match cams.js camName
    from pipeline_cli.ui.results_words import sensor_word

    assert sensor_word("camera_front_wide_120fov") == "Front wide" and sensor_word("lidar_top_360fov") == "Lidar top"
    two = ("camera_front_wide_120fov", "camera_front_wide_30fov", "camera_rear_tele_30fov")
    assert [sensor_word(c, two) for c in two] == ["Front wide 120fov", "Front wide 30fov", "Rear tele"]
    assert sensor_word("FRONT") == "FRONT" and sensor_word("ring_front_center") == "ring_front_center"
    assert ui_results._fact_extra({"title": "camera_front_wide_120fov"}) == {"title": "camera_front_wide_120fov"}


def test_the_tags_of_a_clip_read_in_the_schema_s_groups_with_what_says_nothing_apart():
    """unknown and none go on Not stated. An event without a time is last, never dropped."""
    ts = ui.QS.clip_index.tag_schema
    schema = ts.extend(
        ts.load(extension={}),
        {"fields": {"x_site": {"kind": "enum", "description": "The site.", "values": {"yard": "A yard."}}}},
    )
    tags = ts.read(
        schema,
        {
            "x_site": "yard",
            "tag_weather": "rain",
            "tag_lighting": "unknown",
            "tag_junction": "none",
            "tag_infrastructure": ["crosswalk", "lane_markings"],
            "tag_has_cyclists": False,
            "tag_scene_complexity": 6,
            "tag_edge_case": True,
            "tag_edge_case_kind": "vru_in_ego_path",
            "tag_road_type": "urban",
            "tag_events": [{"kind": "stopping"}, {"kind": "decelerating", "t_start_s": 0.6, "t_end_s": 1.8}],
            "tag_interactions": [
                {"kind": "crossing_ego_path", "actor": "pedestrian", "t_start_s": 0.8, "t_end_s": 2.9},
                {"kind": "ego_yields", "actor": "zebra", "t_start_s": 1.2},
            ],
        },
    )
    groups = [g for g, _ in ts.groups_of(schema, tags)]
    assert groups == [
        "scenery",
        "environment",
        "road_users",
        "interactions",
        "edge_case",
        "events",
        "summary",
        "extension",
    ]
    v = ui.tag_view(ts, schema, tags)
    by = {g["group"]: g for g in v["groups"]}
    assert [g["group"] for g in v["groups"]] == [
        "scenery",
        "environment",
        "road_users",
        "edge_case",
        "summary",
        "extension",
    ]
    assert [(f["label"], f["value"]) for f in by["scenery"]["fields"]] == [
        ("Road type", "urban"),
        ("Infrastructure", "crosswalk, lane markings"),
    ]
    assert by["scenery"]["unstated"] == ["Junction"] and by["environment"]["unstated"] == ["Lighting"]
    assert [(f["label"], f["value"]) for f in by["road_users"]["fields"]] == [("Cyclists", "no")]
    assert [f["value"] for f in by["edge_case"]["fields"]] == ["yes", "VRU in ego path"]
    assert [f["value"] for f in by["summary"]["fields"]] == ["6 of 10"] and by["extension"]["fields"][0][
        "value"
    ] == "yard"
    assert [(e["relation"], e["kind"], e["actor"], e["start"], e["end"]) for e in v["timeline"]] == [
        ("event", "decelerating", None, 0.6, 1.8),
        ("interaction", "crossing ego path", "pedestrian", 0.8, 2.9),
        ("interaction", "ego yields", None, 1.2, None),
        ("event", "stopping", None, None, None),
    ]
    assert v["values"] == 13


def test_a_clip_page_value_reads_as_its_card_chip_and_names_the_traffic_density():
    """Traffic light is the signal, so the label is Traffic density."""
    ts = ui.QS.clip_index.tag_schema
    schema = ts.load(extension={})
    raw = {
        "tag_time_of_day": "night",
        "tag_lighting": "night_lit",
        "tag_traffic_density": "light",
        "tag_lane_count": "two",
        "tag_ego_maneuver": "lane_change_right",
        "tag_ego_lateral": "pull_over",
    }
    tags = ts.read(schema, raw)
    v = ui.tag_view(ts, schema, tags)
    said = {f["label"]: f["value"] for g in v["groups"] for f in g["fields"]}
    labels = said.keys() | {x for g in v["groups"] for x in g["unstated"]}
    page = [said["Traffic density"], said["Lanes"], said["Lighting"]]
    assert page == ["light traffic", "2 lanes", "lit road"] and said["Lateral"] == "pull over"
    assert "Manoeuvre (v1)" not in labels and "Traffic" not in labels
    chips = ui._hit_tags(ts.index_values(schema, tags))["words"].split(" · ")
    assert set(page) <= set(chips) and "lane change right" not in chips
    # with no v2 value, the v1 manoeuvre stays
    v1 = ui.tag_view(ts, schema, {"tag_ego_maneuver": "lane_change_right"})
    assert [f["label"] for g in v1["groups"] for f in g["fields"]] == ["Manoeuvre (v1)"]


PLAY_FROM_JS = r"""
import fs from "node:fs";
const hits = fs.readFileSync(process.argv[2], "utf8");
const part = (a, b) => hits.slice(hits.indexOf(a), hits.indexOf(b));
const h = (tag, attrs, ...kids) => ({tag, attrs: attrs || {}, kids: kids.flat(), style: {setProperty() {}}});
const video = () => ({readyState: 4, duration: 4, currentTime: 0, played: false, scrollIntoView() {}, closest: () => null,
  play() { this.played = true; return Promise.resolve(); }});
let live = video();
const $ = (id) => ({querySelector: (s) => (id === "view" && s === ".clip-video video" ? live : null)});
const m = new Function("$", "h", "mask", `${part("function playFrom(", "// The caption of the camera shown")}
return {clipTimeline};`)($, h, (x) => x);
const tl = m.clipTimeline({timeline: [{relation: "event", kind: "stopping", start: 1.2, end: 2}]}, "000000", 4);
const find = (n) => (n && n.attrs ? (n.tag === "button" ? n : n.kids.map(find).find(Boolean)) : null);
const drawn = live;
live = video();   // a redraw put the kept player back in the place of the drawn one
find(tl).attrs.onclick();
console.log(JSON.stringify({live: [live.currentTime, live.played], drawn: [drawn.currentTime, drawn.played]}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_timeline_row_plays_the_video_that_is_on_the_page_at_the_click(tmp_path):
    # js/hits.js: a redraw puts the kept player back (router.js keepMedia), so the row must seek the live video
    script = tmp_path / "play_from.mjs"
    script.write_text(PLAY_FROM_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "hits.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == {"live": [1.2, True], "drawn": [0, False]}


EVENTS_JS = r"""
import fs from "node:fs";
const hits = fs.readFileSync(process.argv[2], "utf8");
const part = (a, b) => hits.slice(hits.indexOf(a), hits.indexOf(b));
const h = (tag, attrs, ...kids) => ({tag, attrs: attrs || {}, kids: kids.flat(9).filter((k) => k !== null && k !== undefined)});
const m = new Function("h", "mask", "infoButton", `${part("const tenths = ", "// The fields that the model left out")}
return {rolloutEvents};`)(h, (x) => x, (label) => h("span", {class: "info-wrap", label}));
const walk = (n, f, out = []) => { if (n && n.attrs) { if (f(n)) out.push(n); n.kids.forEach((k) => walk(k, f, out)); } return out; };
const text = (n) => (typeof n === "string" ? n : n && n.attrs ? (n.attrs.text || "") + n.kids.map(text).join("") : "");
const seeks = [];
const ev = m.rolloutEvents({from: 1.7, to: 9.9, step: 0.1, events: [{at: 3.1, say: "Collision at fault", fail: true}]},
  {label: "Events of s · r1", seek: (t) => seeks.push(t), about: "How"});
const rows = walk(ev, (n) => n.tag === "button");
rows.forEach((b) => b.attrs.onclick());
const none = m.rolloutEvents({from: 1.7, to: null, step: null, events: []}, {label: "x", seek() {}});
console.log(JSON.stringify({
  rows: rows.map((b) => [b.attrs["aria-label"], b.attrs["data-from"], b.attrs["data-to"], b.attrs["data-rel"]]),
  seeks, info: walk(ev, (n) => n.attrs.class === "info-wrap").length,
  none: walk(none, (n) => n.attrs.class === "tl-none").map(text), open: walk(none, (n) => n.tag === "button")[0].attrs["aria-label"]}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_rollout_s_events_are_its_scored_window_and_a_row_per_event_that_puts_the_video_at_its_time(tmp_path):
    # js/hits.js rolloutEvents: an event is a bar of one step
    script = tmp_path / "events.mjs"
    script.write_text(EVENTS_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "hits.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["rows"] == [
        ["Scored from 1.7 s to 9.9 s, after the log replay: show the handover in the video", "1.7", "9.9", "window"],
        ["Collision at fault at 3.1 s: show this moment in the video", "3.1", "3.2", "event"],
    ]
    assert got["seeks"] == [1.7, 3.1] and got["info"] == 1
    assert got["none"] == ["No event in the scored window."] and got["open"].startswith("Scored from 1.7 s, after")


SAVE_JS = r"""
import fs from "node:fs";
const parts = fs.readFileSync(process.argv[2], "utf8");
const body = parts.slice(parts.indexOf("const RATES = ["), parts.indexOf("// One video with its bar under it"));
const el = (tag, a = {}, ...kids) => {
  const e = {tag, cls: a.class || "", hidden: false, dataset: {}, attrs: {}, kids: kids.flat(9).filter(Boolean),
    setAttribute(k, v) { this.attrs[k] = String(v); }, getAttribute(k) { return this.attrs[k] ?? null; },
    replaceChildren(...k) { this.kids = k; }, addEventListener() {}};
  for (const [k, v] of Object.entries(a)) if (k !== "class" && !k.startsWith("on")) e[k] = v;
  return e;
};
const transport = new Function("h", "svg", "document", "location", `${body}; return transport;`)(
  el, el, {fullscreenEnabled: false}, {href: "http://127.0.0.1:8765/"});
const video = (src) => ({currentSrc: "", getAttribute: (k) => (k === "src" ? src : null), dataset: {}, duration: 4,
  currentTime: 0, paused: true, ended: false, playbackRate: 1, muted: false, readyState: 0, addEventListener() {}});
const save = (o) => { const t = transport(o); return t.bar.kids.find((k) => k.cls === "cam-more").kids
  .find((k) => k.cls.includes("cam-save")); };
const src = "/api/object?b=gpu&key=runs%2Fstage%3Dalpasim%2Fdt%3D2026-10-29%2Frun_id%3D01m62sk7w0010h8k2mqfkea16k%2F" +
  "videos%2Fclipgt-a%2Fr1%2Fclipgt-a_r1.mp4";
const one = save({video: () => video(src)});
const clip = save({video: () => video("/api/object?b=lake&key=clips%2Fsource%3Down%2Fdrive_id%3Ddr-a%2Fwindow%3D4s%2F" +
  "clip%3D000000%2Fcamera_front_wide_120fov.mp4")});
console.log(JSON.stringify({
  one: [one.hidden, one.href, one.download, one.attrs["aria-label"]],
  clip: clip.download,
  tiles: save({video: () => video(src), save: () => false}).hidden,
  none: save({video: () => video("")}).hidden,
}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_video_s_bar_downloads_the_file_that_plays(tmp_path):
    # js/parts.js transport: the file name holds its run or clip, so two runs' files stay apart on disk
    script = tmp_path / "save.mjs"
    script.write_text(SAVE_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "parts.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    src = (
        "/api/object?b=gpu&key=runs%2Fstage%3Dalpasim%2Fdt%3D2026-10-29%2Frun_id%3D01m62sk7w0010h8k2mqfkea16k%2F"
        "videos%2Fclipgt-a%2Fr1%2Fclipgt-a_r1.mp4"
    )
    assert json.loads(r.stdout) == {
        "one": [False, src, "alpasim_01m62sk7w0010h8k2mqfkea16k_clipgt-a_r1.mp4", "Download the video"],
        "clip": "dr-a_4s_000000_camera_front_wide_120fov.mp4",
        "tiles": True,
        "none": True,
    }


CLIP_KEYS_JS = r"""
import fs from "node:fs";
const hits = fs.readFileSync(process.argv[2], "utf8");
const body = hits.slice(hits.indexOf("function clipKeys("), hits.indexOf("// After a draw (router.js route)"));
const went = [], focused = [];
const media = {focus() { focused.push("first hit"); }};
const grid = {querySelector: (s) => (s === ":scope > .hit-card .hit-media" ? media : null)};
const at = (nav) => new Function("CLIP_NAV", "location", "clipGo", "$", `${body}; return clipKeys;`)(
  nav, {hash: "#/here"}, (to) => went.push(to), (id) => ({querySelector: (s) => (id === "view" && s === ".hit-grid" ? grid : null)}));
// a key pressed with the focus inside the given parts of the page
const press = (keys, key, inside = [], shiftKey = false) => {
  const e = {key, shiftKey, defaultPrevented: false, preventDefault() { this.defaultPrevented = true; },
    target: {closest: (sel) => (sel.split(",").some((x) => inside.includes(x.trim())) ? {} : null)}};
  keys(e);
  return e.defaultPrevented;
};
const clip = at({hash: "#/here", prev: "#/clip/a", next: "#/clip/c"});
const list = at(null);
console.log(JSON.stringify({
  playerK: [press(clip, "k", ["figure.main-video"]), went.length],
  pageK: [press(clip, "k"), went.at(-1)],
  shiftJ: [press(clip, "J", [], true), went.length],
  listJ: [press(list, "j"), focused.length],
  gridJ: [press(list, "j", [".hit-grid"]), focused.length],
}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_j_and_k_leave_the_player_alone_and_find_the_first_hit(tmp_path):
    # js/hits.js clipKeys: K in the player is the transport's pause. Inside the grid, gridKeys moves
    script = tmp_path / "clip_keys.mjs"
    script.write_text(CLIP_KEYS_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "hits.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == {
        "playerK": [False, 0],
        "pageK": [True, "#/clip/a"],
        "shiftJ": [False, 1],
        "listJ": [True, 1],
        "gridJ": [False, 1],
    }


HIT_ROWS_JS = r"""
import fs from "node:fs";
const hits = fs.readFileSync(process.argv[2], "utf8");
const line = (n) => new RegExp(`^const ${n} = .*$`, "m").exec(hits)[0];
const part = (a, b) => hits.slice(hits.indexOf(a), hits.indexOf(b));
const m = new Function("CONFIG", "indexCamName", "enc", "playable", `${line("gridCams")}\n${line("clipHref")}
${line("HIT_PARTS")}\n${line("camWords")}\n${part("function hitWords(", "// The hits that a card can play")}
${line("plusTags")}\n${part("function hitRows(", "function hitGrid(")}\n${line("CLIP_FROM")}
${part("function clipList(", "// The parts of a line with a middot")}\nreturn {hitRows, clipList, backWord};`)(
  {cameras: []}, (c) => c, encodeURIComponent,
  (res) => (res.items || []).filter((it) => (it.files || []).some((f) => f.kind === "video")));
const [res, from, captions] = JSON.parse(fs.readFileSync(0, "utf8"));
console.log(JSON.stringify({rows: m.hitRows(res, from), hits: m.clipList({results: res}, from),
  caps: m.clipList({captions: {clips: captions}}, {dir: "caption", id: "r"}),
  back: ["#/run/lake/search-query/x", "#/run/lake/caption/x", "#/browse/lake/x", "#/drive/dr-a", "#/x"].map(m.backWord)}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_hit_table_links_each_clip_to_its_page_and_the_clip_page_walks_the_list_that_opened_it(tmp_path):
    # the link names the run, so Previous and Next walk its hits
    key = ck(1, 0, "front")
    res = {
        "columns": ["Clip", "Rank", "Score", "Drive"],
        "items": [
            {
                "name": key,
                "cells": ["1", "0.9", "drv1"],
                "tags": ["urban", "rain"],
                "more": 3,
                "files": [{"b": "lake", "key": key, "kind": "video"}],
            },
            {"name": "s3://elsewhere/x.mp4", "cells": ["2", "0.8", ""], "files": []},
        ],
    }
    captions = [{"key": key}, {"key": key}, {"key": None}, {"key": ck(1, 1, "front")}]
    script = tmp_path / "hit_rows.mjs"
    script.write_text(HIT_ROWS_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "hits.js")],
        input=json.dumps([res, {"dir": "search-query", "id": SQ}, captions]),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    rows = out["rows"]
    assert rows["columns"] == ["Clip", "Rank", "Score", "Drive", "Tags"] and rows["lists"] == ["Tags"]
    first, other = rows["items"]
    assert first["cells"] == ["1", "0.9", "drv1", "urban, rain, +3 tags"]
    assert first["href"] == f"#/clip/{urllib.parse.quote(key, safe='')}/search-query/{SQ}" and "href" not in other
    assert (first["label"], first["name"]) == ("drv1 · clip 000000", key) and "label" not in other
    # its name for a screen reader has the rank and camera, so two cameras of one clip read apart
    assert first["say"] == "rank 1: drv1, clip 000000, front"
    assert other["cells"] == ["2", "0.8", "", ""]
    assert [x["key"] for x in out["hits"]] == [key]
    assert [x["key"] for x in out["caps"]] == [key, ck(1, 1, "front")]
    assert out["back"] == [
        "Back to the hits",
        "Back to the caption run",
        "Back to the clips",
        "Back to the drive",
        "Back",
    ]


def test_query_by_example_shows_the_example_the_rule_on_its_drive_and_what_pipeline_run_refuses(fake):
    ex = ck(1, 5, "front")
    lake_clips(fake, ex, ck(2, 1), ck(3, 6))
    search_run(
        fake,
        SQ,
        search_result(
            example=ex, mode="vector", sync=False, hits=[search_hit(ck(2, 1), 0.88), search_hit(ck(3, 6), 0.81)]
        ),
    )
    app = ui.App(fake)
    res = app.run("search-query", SQ, "lake")["results"]
    facts = {f[0]: f[1:] for f in res["facts"]}
    assert (
        "Query" not in facts
        and facts["Example"] == [ex]
        and facts["Mode"] == ["Meaning (Cosmos Embed, approximate nearest neighbours)"]
    )
    assert facts["Drive left out"] == ["drv1", {"drive": "drv1"}] and facts["Index sync"] == ["Skipped (--no-sync)"]
    assert res["files"] == [{"b": "lake", "key": ex, "kind": "video", "label": "front.mp4", "button": "Play example"}]
    assert res["blocks"][0]["commands"] == [f"{CLI} pipeline run --search-run {SQ} --k 2 --region us-east-2"]
    assert ui.line_search_query(json.loads(fake.s3["lake"].objects[run_key("search-query", SQ, "result.json")])) == {
        "kind": "ok",
        "word": "2 hits",
        "text": "like drv1/clip=000005/front.mp4",
        # Find similar tells its own clip's search from another (pipeline.js stageIo)
        "example": ex,
        "match": "Meaning",
    }
    search_run(
        fake,
        ulid_run(102),
        search_result(example=ex, same_drive=True, mode="vector", hits=[search_hit(ck(1, 7, "front"), 0.9)]),
    )
    lake_clips(fake, ck(1, 7, "front"))
    facts = dict(app.run("search-query", ulid_run(102), "lake")["results"]["facts"])
    assert facts["Drive left out"] == "None: only the example itself (--same-drive)"
    # a hit of the excluded drive: pipeline run refuses it, so no plan
    search_run(fake, ulid_run(103), search_result(example=ex, mode="vector", hits=[search_hit(ck(1, 7, "front"), 0.9)]))
    res = app.run("search-query", ulid_run(103), "lake")["results"]
    assert "blocks" not in res and res["items"][0]["files"]  # a lake clip: it plays
    assert res["warnings"] == [
        f"No Transfer variants from this result: {CLI} pipeline run --search-run {ulid_run(103)} "
        "refuses it (hit 'clips/source=own/drive_id=drv1/window=4s/clip=000007/front.mp4' breaks the saved search (a duplicate, the example "
        "or its drive 'drv1'))"
    ]
    # a hit outside the data lake
    bad = [
        search_hit(ck(2, 1), 0.9),
        search_hit(ck(2, 8), 0.8, lake="gpu-bucket"),
        {**search_hit(ck(2, 9), 0.7), "id": "clips/d2/../../raw/d2/a.mp4"},
        "not a hit",
    ]
    search_run(fake, ulid_run(104), search_result(hits=bad))
    res = app.run("search-query", ulid_run(104), "lake")["results"]
    assert [bool(i["files"]) for i in res["items"]] == [True, False, False, False] and "blocks" not in res
    assert res["items"][1]["note"].startswith("Not a data lake clip, so no Play")
    assert res["warnings"] == [
        "3 of 4 hits are not a data lake clip (clips/source=…/drive_id=<drive>/window=4s/"
        "clip=<NNNNNN>/<camera>.mp4 with clip_s3 in the data lake): no Play, and "
        f"{CLI} pipeline run refuses the whole result"
    ]
    # Meaning is offered for Words only: Both already ran it with the same filter (query.py)
    search_run(fake, ulid_run(105), search_result(hits=[]))
    res = app.run("search-query", ulid_run(105), "lake")["results"]
    assert res["status"] == {"kind": "idle", "word": "No hits (the search ran)"}
    assert dict(res["facts"])["Index sync"] == "1 clip updated, 9 unchanged"  # the first count names its unit
    assert res["items"] == [] and "blocks" not in res
    assert res["notes"] == [] and res["nohits"] == {"meaning": False}
    assert res["search"] == {
        "query": "rainy night pedestrian",
        "example": None,
        "mode": "hybrid",
        "k": 10,
        "same_drive": False,
        "conditions": [],
        "whole": True,
    }
    widen = lambda **kw: (lambda o: (o["nohits"], o["search"]["conditions"], o["search"]["whole"]))(  # noqa: E731
        ui.read_search_query({"result.json": search_result(hits=[], **kw)}, {"buckets": {"lake-bucket": "lake"}})
    )
    assert widen(mode="keyword", filter="tag_weather=rain,x_road_works=true") == (
        {"meaning": True},
        [
            {"field": "weather", "values": ["rain"], "label": "Weather"},
            {"field": "x_road_works", "values": ["true"], "label": "Road works"},
        ],
        True,
    )
    assert widen(mode="vector", filter="tag_weather=rain|snow")[:2] == (
        {"meaning": False},
        [{"field": "weather", "values": ["rain", "snow"], "label": "Weather", "name": "Rain or snow"}],
    )
    assert widen(mode="vector") == ({"meaning": False}, [], True)
    # a quick chip's yes field has the chip's label, so one condition has one name
    assert widen(mode="hybrid", filter="tag_has_cyclists=true,weather=snow|rain")[:2] == (
        {"meaning": False},
        [
            {"field": "has_cyclists", "values": ["true"], "label": "Cyclists", "name": "Cyclists"},
            {"field": "weather", "values": ["snow", "rain"], "label": "Weather", "name": "Rain or snow"},
        ],
    )
    # other yes fields as the hit card names them
    fields = ("has_cyclists", "has_pedestrians", "time_of_day", "has_vulnerable_road_users", "x_has_cones")
    assert [ui.tag_label(f) for f in fields] == [
        "Cyclists",
        "Pedestrians",
        "Time of day",
        "Vulnerable road users",
        "Cones",
    ]
    labels = {f["field"]: f["label"] for f in ui.search_tags()["tags"]}
    assert labels["has_vulnerable_road_users"] == "Vulnerable road users"
    # a part the Search station cannot take back is left out: not whole, so no search again
    assert widen(mode="vector", filter="weather=rain,Bad Field=x")[1:] == (
        [{"field": "weather", "values": ["rain"], "label": "Weather"}],
        False,
    )
    res = ui.finish_results(
        ui.read_search_query(
            {"result.json": search_result(hits=[search_hit(ck(2, 1), 0.9)])},
            {"buckets": {}, "prefix": run_key("search-query", SQ)},
        ),
        "lake",
        run_key("search-query", SQ),
        {"result.json"},
        ["result.json"],
    )
    assert res["items"][0]["files"] == [] and "blocks" not in res
    assert "The data lake bucket could not be read, so the hits get no Play" in res["notes"]
    # a filter alone: clip key order, no score, no match
    alone = search_result(None, mode="filter", hits=[search_hit(ck(2, 1), None)], matched=23, filter="weather=rain")
    res = ui.read_search_query({"result.json": alone}, {"buckets": {"lake-bucket": "lake"}})
    assert res["status"]["word"] == "1 of 23 matching" and facts_of(res)["Matching clips"] == "23"
    assert res["items"][0]["cells"][1] == "" and "match" not in res["items"][0] and res["columns"][1] == "Match"
    # an unreadable result says so instead of failing the page
    fake.s3["lake"].objects[run_key("search-query", SQ, "result.json")] = b"{not json"
    res = ui.App(fake).run("search-query", SQ, "lake")["results"]
    assert res["status"] == {"kind": "unknown", "word": "Not readable"}


def test_search_embed_results_show_the_clips_indexed_and_the_sample_query(fake):
    keys = [ck(1, 10, "a"), ck(2, 11, "b")]
    lake_clips(fake, *keys)
    doc = {
        "query": "a vehicle driving through an urban street",
        "hits": [
            {
                "clip": f"s3://lake-bucket/{keys[0]}",
                "score": 0.4123,
                "caption": "Light rain at dusk.",
                "caption_model": "nvidia/Cosmos-Reason1-7B",
            },
            {"clip": f"s3://lake-bucket/{keys[1]}", "score": 0.39, "caption": "", "caption_model": None},
            {"clip": "s3://other-bucket/clips/d9/x.mp4", "score": 0.2, "caption": "elsewhere"},
        ],
        # embedded = the clips with a vector in the index, new = those that this run embedded
        "timing": {"model_load_s": 52.4, "clips": 24, "embedded": 23, "embed_s": 611.8, "new": 5},
        "attribution": "Built on NVIDIA Cosmos",
    }
    rid = ulid_run(109)
    search_run(fake, rid, doc, log=b"[embed] skip: clips/d3/x.mp4\n", d="search")
    r = ui.App(fake).run("search", rid, "lake")
    res = r["results"]
    assert r["info"]["result"] == {"kind": "caution", "word": "Some skipped", "text": "23 of 24 in the index"}
    assert res["status"] == {"kind": "caution", "word": "1 of 24 clips skipped"}
    # the head's lamp says it: no second line
    assert res["headline"] == res["status"]["word"]
    assert dict(res["facts"]) == {
        "Clips": "23 of 24 in the index",
        "This run": "5 clips embedded",
        "Model load": "52 s",
        "Embedding": "10 min 12 s",
        "Sample query": "“a vehicle driving through an urban street”: 3 hits",
        "Attribution": "Built on NVIDIA Cosmos",
    }
    assert [(i["name"], i["cells"], bool(i["files"])) for i in res["items"]] == [
        (keys[0], ["1", "0.4123", "drv1"], True),
        (keys[1], ["2", "0.3900", "drv2"], True),
        ("s3://other-bucket/clips/d9/x.mp4", ["3", "0.2000", ""], False),
    ]
    assert res["warnings"] == [
        "1 clip is not in the index: embed.log names each one that failed to embed ([embed] skip) and counts the "
        "refused reads (clips whose class is not readable here, for example one that waits for anonymisation)",
        "1 of 3 sample hits is not a data lake clip, so no Play",
    ]
    rid2 = ulid_run(110)
    search_run(fake, rid2, {**doc, "timing": {"clips": 24, "embedded": 24}}, d="search")
    res2 = ui.App(fake).run("search", rid2, "lake")["results"]
    assert res2["status"] == {"kind": "ok", "word": "24 clips in the index"} and "This run" not in dict(res2["facts"])
    assert "headline" not in res2  # a headline turns the Outcome lamp of an ok result to a caution
    # the job's progress.json: the page's bar, with the final counts once the run ended
    assert "embed_progress" not in r
    ep = repo.load("containers/search/embed_progress.py")
    fake.s3["lake"].objects[run_key("search", rid, ep.NAME)] = json.dumps(ep.doc(6, 6, 1, 0, 0, 60)).encode()
    p = ui.App(fake).run("search", rid, "lake")["embed_progress"]
    assert (p["done"], p["total"], p["left"], p["eta"]) == (6, 6, 0, None)
    assert p["say"] == ("6 of 6 new clips done (1 skipped: the next embed tries them again)")
    assert ui.line_search_embed({"query": "q", "hits": []}) == {"kind": "caution", "word": "No sample hits", "text": ""}
    assert ui.line_search_embed({"hits": []}) == {"kind": "ok", "word": "Indexed", "text": ""}
    assert ui.line_search_embed({"_unreadable": True}) is None and ui.line_search_query({"hits": "x"}) is None


def test_a_search_runtime_result_reads_like_an_instance_one_and_says_where_it_ran(fake):
    # the AgentCore runtime: no instance and no log, only the result file
    rid = ulid_run(313, 0)
    keys = [ck(2, 2, "front"), ck(3, 3, "rear")]
    lake_clips(fake, *keys)
    fake.s3["lake"].objects[run_key("search-query", rid, "result.json")] = json.dumps(
        search_result(
            hits=[search_hit(k, 0.9 - n / 10) for n, k in enumerate(keys)], sync=False, run_id=rid, backend="runtime"
        )
    ).encode()
    r = ui.App(fake).run("search-query", rid, "lake")
    res = r["results"]
    assert r["info"]["status"] == "SUCCEEDED" and res["status"] == {"kind": "ok", "word": "2 hits"}
    facts = dict(res["facts"])
    assert facts["Ran on"] == "Search runtime (AgentCore)" and facts["Index sync"] == "Skipped (--no-sync)"
    (nxt,) = res["blocks"]
    assert nxt["commands"] == [f"{CLI} pipeline run --search-run {rid} --k 2 --region us-east-2"]
    assert "ec2" not in r["console"]
    # an instance result has no backend field, so no Ran on
    search_run(fake, SQ, search_result(hits=[search_hit(keys[0], 0.9)]))
    assert "Ran on" not in dict(ui.App(fake).run("search-query", SQ, "lake")["results"]["facts"])


def test_a_hit_offers_search_like_this_only_for_a_clip_search_query_takes(fake):
    # Search like this sends the key as QUERY_CLIP: a data lake clips/ key only
    keys = [ck(2, 2, "front"), ck(3, 14, "c1")]
    lake_clips(fake, *keys)
    search_run(
        fake,
        SQ,
        search_result(hits=[search_hit(k, 0.9) for k in keys] + [search_hit(ck(4, 15, "c2"), 0.5, lake="gpu-bucket")]),
    )
    items = ui.App(fake).run("search-query", SQ, "lake")["results"]["items"]
    assert [i.get("example") for i in items] == [*keys, None]
    for bad in ("raw/d1/a.mp4", "clips/d1/../a.mp4", "clips/a.mp4", 7):
        out = ui.finish_results(
            {"columns": ["Clip"], "items": [{"name": "x", "example": bad}]}, "lake", "runs/x/", set(), []
        )
        assert "example" not in out["items"][0], bad


def test_a_hit_names_its_camera_and_the_facts_its_setup_conditions(fake):
    # a card's camera is its vector's, else its clip key's
    keys = [ck(2, 2, "camera_front_wide_120fov"), ck(3, 3, "front")]
    lake_clips(fake, *keys)
    hits = [search_hit(keys[0], 0.9, camera="camera_front_wide_120fov", source="own"), search_hit(keys[1], 0.8)]
    flt = "camera=camera_front_wide_120fov|camera_cross_left_120fov,camera_set=camera_rear_tele_30fov,rig=rig1-r01"
    setup = {
        "camera": [["camera_front_wide_120fov", "camera_cross_left_120fov"]],
        "camera_set": [["camera_rear_tele_30fov"], ["camera_rear_left_70fov", "camera_rear_right_70fov"]],
        "rig": [["rig1-r01"]],
    }
    search_run(fake, SQ, search_result(hits=hits, filter=flt, setup=setup))
    res = ui.App(fake).run("search-query", SQ, "lake")["results"]
    assert [i.get("camera") for i in res["items"]] == ["camera_front_wide_120fov", "front"]
    facts = dict(res["facts"])
    # a filter of setup fields only repeats the setup facts
    assert "Filter" not in facts
    assert (facts["Camera"], facts["Window cameras"], facts["Rig"]) == (
        "Front wide or Cross left",
        "Rear tele and (Rear left or Rear right)",
        "rig1-r01",
    )
    # another camera is a search again, never a claim
    search_run(fake, SQ, search_result(filter=flt, setup=setup))
    res = ui.App(fake).run("search-query", SQ, "lake")["results"]
    # (a search of Both: no Meaning to offer)
    assert not res.get("blocks") and res["notes"] == [] and res["nohits"] == {"meaning": False}, res
    assert res["search"]["conditions"] == [
        {"field": "camera", "values": ["camera_front_wide_120fov", "camera_cross_left_120fov"]},
        {"field": "camera_set", "values": ["camera_rear_tele_30fov"]},
        {"field": "rig", "values": ["rig1-r01"]},
    ]
    assert res["search"]["whole"] is True


def test_a_search_names_its_tags_in_words_in_its_input_and_its_runs_row(fake):
    # the raw filter goes when every part has words
    flt = "rig=rig1-r01,has_cyclists=true,weather=rain|snow,time_of_day=night_time"
    search_run(fake, SQ, search_result(mode="filter", query=None, filter=flt, setup={"rig": [["rig1-r01"]]}))
    res = ui.App(fake).run("search-query", SQ, "lake")["results"]
    facts = dict(res["facts"])
    assert "Filter" not in facts and "Query" not in facts
    assert (facts["Rig"], facts["Tags"]) == ("rig1-r01", "Cyclists · Rain or snow · Time of day: night time")
    s = ui.App(fake).step("search")
    assert [x["k"] for x in s["io"]["input"]] == ["Mode", "Rig", "Tags", "Results"]
    row = next(r for r in s["runs"] if r["run_id"] == SQ)
    assert row["result"]["conditions"] == res["search"]["conditions"] and row["result"]["whole"] is True
    search_run(fake, SQ, search_result(mode="filter", query=None, filter="weather=fog,Bad=x"))
    res = ui.App(fake).run("search-query", SQ, "lake")["results"]
    assert (dict(res["facts"])["Filter"], dict(res["facts"])["Tags"]) == ("weather=fog,Bad=x", "Weather: fog")
    line = ui.line_search_query(json.loads(fake.s3["lake"].objects[run_key("search-query", SQ, "result.json")]))
    assert line["whole"] is False and [c["field"] for c in line["conditions"]] == ["weather"]


def test_a_hit_carries_its_rig_and_a_physicalai_av_hit_the_confidential_tag(fake):
    # the rig in its form only. The tag is lib.search.confidential
    own, pav = ck(2, 2, "camera_front_wide_120fov"), layout.clip_file("physicalai-av", "physicalai-av-d1", 3, "front")
    lake_clips(fake, own, pav)
    hits = [
        search_hit(own, 0.9, rig="rig1-r01"),
        search_hit(own.replace("clip=000002", "clip=000004"), 0.8, rig="not a rig"),
    ]
    lake_clips(fake, hits[1]["id"])
    search_run(fake, SQ, search_result(hits=hits, setup={}))
    res = ui.App(fake).run("search-query", SQ, "lake")["results"]
    assert [i.get("rig") for i in res["items"]] == ["rig1-r01", None] and "confidential" not in res
    search_run(fake, SQ, search_result(hits=[*hits, search_hit(pav, 0.7)], setup={}))
    res = ui.App(fake).run("search-query", SQ, "lake")["results"]
    assert res["confidential"] is True and len(res["items"]) == 3


def test_the_search_readers_read_only_fields_the_runners_write():
    query = (ROOT / "containers/search/query.py").read_text()
    # the result dict of run()
    written = set(re.findall(r'"(\w+)": ', query[query.index("out = {") : query.index("def main(")]))
    written |= set(re.findall(r'out\["(\w+)"\] =', query))
    # the search runtime sets sync to None
    written |= set(re.findall(r'out\["(\w+)"\] =', (ROOT / "containers/search_runtime/server.py").read_text()))
    # bin/search.sh adds run_id (the folder name) and backend
    search_sh = (ROOT / "bin/search.sh").read_text()
    added = set(re.findall(r"(\w+)=", re.search(r"r\.update\((run_id=[^)]*)\)", search_sh).group(1)))
    assert added == {"run_id", "backend"} and 'backend="runtime"' in search_sh
    written |= added - {"run_id"}
    read = {
        "query",
        "example",
        "excluded_drive",
        "same_drive",
        "k",
        "mode",
        "filter",
        "index",
        "sync",
        "elapsed_s",
        "hits",
        "attribution",
        "backend",
        "setup",
        "matched",
    }
    assert read == written, written ^ read
    assert '"--mode", choices=MODES' in query
    assert set(ui.SEARCH_MODE_WORDS) == set(ast.literal_eval(re.search(r"^MODES = (\([^)]+\))", query, re.M).group(1)))
    vectors = (ROOT / "containers/search/vector_index.py").read_text()
    clips = (ROOT / "containers/search/clip_index.py").read_text()
    assert (
        'return {"updated": updated, "unchanged": same, "not_embedded": len(set(docs) - seen), "failed": 0}' in vectors
    )
    assert '"id": x["key"], "score": score}' in vectors and 'HIT_FIELDS = ["clip_s3", "caption",' in clips
    assert 'TEXT_FIELDS = ["caption", "tag_description_one_line"]' in clips
    embed = (ROOT / "containers/search/run_embed.sh").read_text()
    assert (
        'out = {"query": q, "hits": hits, "timing": timing, "index": INDEX,' in embed
        and 'out["attribution"] =' in embed
    )
    assert 'timing = {"model_load_s": load_s, "clips": len(clips), "embedded": embedded, "embed_s":' in embed
    assert (
        'hits = [{"clip": h.get("clip_s3") or h["id"], "score": h["score"], "caption": (h.get("caption") or "")[:200],'
        in embed
    )
    assert ui.CAPTION_MAX == 200
    # Play and the plan use `pipeline run`'s own hit check, not a copy (bin/lib/search_generate.py)
    ok_key = ck(1, 0)
    for key, ok in (
        (ok_key, True),
        ("clips/d1/a/c.mp4", False),
        ("clips/c.mp4", False),
        (ok_key[:-4] + ".mov", False),
        (ok_key.replace("clip=000000/", "clip=000000/../"), False),
        ("raw/d1/c.mp4", False),
    ):
        assert (ui.search_hit({"id": key, "clip_s3": f"s3://lake-bucket/{key}"}, "lake-bucket") is not None) is ok, key
    src = UI_SRC
    assert "SG.hit_drive(h, lake)" in src and "SG.plan(r, k, lake," in src


def test_the_search_result_files_play_only_clips_of_a_known_bucket():
    out = ui.finish_results(
        {
            "files": [
                {"b": "lake", "key": "clips/d1/a.mp4", "button": "Play example"},
                {"b": "lake", "key": "raw/d1/a.mp4"},
                {"b": "lake", "key": "clips/../raw/a.mp4"},
                {"b": "web", "key": "clips/d1/a.mp4"},
            ]
        },
        "lake",
        run_key("search-query", ru("i")),
        set(),
        [],
    )
    assert out["files"] == [
        {"b": "lake", "key": "clips/d1/a.mp4", "kind": "video", "label": "a.mp4", "button": "Play example"}
    ]
    # the page only shows the start line to copy. The agent guard denies starting it
    guard = load_module("agent_guard_ui", ROOT / "tools/agent_guard.py")
    assert guard.decide(f"{CLI} pipeline run --search-run x --k 3 --yes", cwd=str(ROOT), desktop=False)


def c3(rid):
    return run_key("cosmos3", rid)


# --- run page: Cosmos 3 prediction, WSM controls and Transfer-Auto (runs/cosmos3/, one reader per run.json mode) ------
C3P = load_module("cosmos3_plan_ui", ROOT / "scripts/cosmos3/plan.py")
WCM = load_module("wsm_controls_ui", ROOT / "scripts/cosmos3/wsm_controls.py")
WSC = load_module("wsm_scene_ui", ROOT / "scripts/cosmos3/wsm_scene.py")
RDS = load_module("rds_hq_write_ui", ROOT / "scripts/cosmos3/rds_hq_write.py")
C3_CLIP = "01d3588e-bca7-4a18-8e74-c6cfe9e996db"
C3_CAMS = ("camera_front_wide_120fov", "camera_rear_tele_30fov")  # views front_wide and rear (ncore_plan.VIEWS)
C3_SCENARIO_CLIP = "scenario-cut_in-0123456789ab"  # a scenario's RDS-HQ clip name (stages.SCENARIO_CLIP)
C3_LABELS = ("automobile", "automobile", "person", "heavy_truck", "barrier", "stroller")
JPG = b"\xff\xd8\xff\xe0jpeg"
WORLD_X = 1234.5  # where the USDZ world puts the drive: the page shows residuals, never this


def _c3_run_json(rid, mode, params, status, started="2026-10-30T07:00:00Z", minutes=40, inputs=()):
    """run.json. inputs: (uri, name) or (uri, name, sha256), as run_record input … sha256:<hex> records it."""
    start = dt.datetime.fromisoformat(started.replace("Z", "+00:00"))
    return json.dumps(
        {
            "stage": "cosmos3",
            "run_id": rid,
            "status": status,
            "exit_code": 0 if status == "SUCCEEDED" else 1,
            "started": started,
            "finished": (start + dt.timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "duration_s": minutes * 60,
            "params": {"mode": mode, **params},
            "inputs": [
                {"uri": i[0], "name": i[1], **({"revision": f"sha256:{i[2]}", "sha256": i[2]} if len(i) == 3 else {})}
                for i in inputs
            ],
            "parents": [],
        }
    ).encode()


def _put_tree(fake, base, root, prefix):
    g = fake.s3["gpu"].objects
    for f in sorted(root.rglob("*")) if root.is_dir() else []:
        if f.is_file():
            g[base + prefix + f.relative_to(root).as_posix()] = f.read_bytes()


C3_NEG_IFACE = {"negative_prompt": "assets/negative-prompt.txt"}  # framework-interface.json's negative-prompt file
C3_NEG_URI = "s3://gpu-bucket/datasets/bench/negative.txt"


def _c3_negative(work, mode, presets, negative):
    """run_cosmos3.sh's negative prompt steps. negative: "nvidia" (a stand-in with the clause
    that the rain and fog presets drop) or the override's text. → (plan, params, inputs, extra text verdicts)"""
    pdir = str(ROOT / "scripts/cosmos3_presets" / ("auto" if mode == "auto" else ""))
    if negative == "nvidia":
        clause = json.loads((ROOT / "scripts/cosmos3_presets/auto/night_rain.json").read_text())[
            "negative_prompt_drop"
        ][0]
        (work / "co/assets").mkdir(parents=True, exist_ok=True)
        (work / "co/assets/negative-prompt.txt").write_text(f"Shading drifts. {clause} Edges wobble, and limbs fuse.\n")
        doc = C3P.negative_doc(mode, pdir, presets, C3_NEG_IFACE, str(work / "co"))
        return (
            doc,
            {
                "negative_prompt_source": "nvidia",
                "negative_prompt_dropped": json.dumps(doc["dropped"], separators=(",", ":")),
            },
            [],
            {},
        )
    (work / "negative-override.txt").write_text(negative)
    sha = C3P.read_override(str(work / "negative-override.txt"))[1]
    doc = C3P.negative_doc(mode, pdir, presets, override=str(work / "negative-override.txt"))
    return (
        doc,
        {"negative_prompt_source": "override", "negative_prompt_version_id": "v-0042", "negative_prompt_sha256": sha},
        [(C3_NEG_URI, "negative-prompt", sha)],
        {C3P.NEGATIVE_TEXT_KEY: "pass"},
    )


def cosmos3_predict_run(
    fake,
    tmp,
    rid,
    presets,
    *,
    clips=None,
    text_pass=None,
    made=None,
    coverage=None,
    upload_ok="1",
    quality_gate="1",
    negative=None,
    started="2026-10-30T07:00:00Z",
):
    """A `launch cosmos3` predict run from the runner's own steps. By default one NCore clip, and every text check
    passes."""
    work = pathlib.Path(tmp) / rid
    out, qg = work / "outputs", work / "gate"
    for d in (out, qg):
        d.mkdir(parents=True, exist_ok=True)
    ncore = clips is None
    clips = clips or [(f"hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NCore/clips/{C3_CLIP}/", C3_CLIP)]
    verdicts = {p: (text_pass or {}).get(p, "pass") for p in presets}
    made = set(made if made is not None else [p for p in presets if verdicts[p] == "pass"])
    rows, shapes = [], {}
    for c, cid in clips:
        for p in presets:
            rows.append(f"{c}\t{cid}\t{p}\n")
            if p in made:
                (out / p).mkdir(exist_ok=True)
                (out / p / f"{cid}_{p}.mp4").write_bytes(b"mp4")
                shapes[f"{cid}_{p}"] = {"width": 1280, "height": 720, "fps": 24.0, "frames": C3P.NUM_FRAMES}
    man = work / "manifest.tsv"
    man.write_text("".join(rows))
    (work / "collect.json").write_text(json.dumps(shapes))
    (work / "text-pass.json").write_text(json.dumps(verdicts))
    if quality_gate == "0":  # run_cosmos3.sh writes this status itself
        (qg / "status.json").write_text(json.dumps({"status": "off", "reason": "QUALITY_GATE=0"}))
    else:
        for c, cid in clips:  # integrity: a sound prediction
            for p in made:
                sc = qg / "scores" / p / f"{cid}_{p}.json"
                sc.parent.mkdir(parents=True, exist_ok=True)
                sc.write_text(
                    json.dumps(
                        {
                            "video": f"outputs/{p}/{cid}_{p}.mp4",
                            "preset": p,
                            "clip_id": cid,
                            "checks": {"view_integrity": VI_OK},
                        }
                    )
                )
        assert (
            QG.main(["decide", "--gate", str(qg), "--manifest", str(man), "--outputs", str(out), "--stage", "cosmos3"])
            == 0
        )
    cov = coverage or C3P.COVERAGE_AT_PIN
    s3 = f"s3://gpu-bucket/{c3(rid)[:-1]}"
    assert (
        C3P.main(
            [
                "summary",
                "--run-id",
                rid,
                "--s3",
                s3,
                "--manifest",
                str(man),
                "--outputs",
                str(out),
                "--collect",
                str(work / "collect.json"),
                "--text-pass",
                str(work / "text-pass.json"),
                "--gate",
                str(qg),
                "--coverage",
                cov,
                "--upload-ok",
                upload_ok,
                "--out",
                str(work / "summary.json"),
            ]
        )
        == 0
    )
    summary = json.loads((work / "summary.json").read_text())
    gate = json.loads((qg / "status.json").read_text())
    params = {
        "presets": ",".join(presets),
        "context_end_s": "2",
        "offload_guardrail": "0",
        "quality_gate": quality_gate,
        **({"ncore_camera": "camera_front_wide_120fov"} if ncore else {}),
        "guardrails": "true",
        "guardrail_coverage": cov,
        "video_guardrail_by": "framework",
        "quality_gate_status": gate["status"],
    }
    ok = 0 < summary["succeeded"] == summary["total"]
    g, base = fake.s3["gpu"].objects, f"{c3(rid)}"
    neg_inputs = []
    if negative is not None:
        plan, more, neg_inputs, extra = _c3_negative(work, "predict", presets, negative)
        params.update(more)
        reqs = C3P.build_requests(
            [(c, cid, p) for c, cid in clips for p in presets],
            str(ROOT / "scripts/cosmos3_presets"),
            "/w/inputs",
            {cid: 30 for _c, cid in clips},
            {**verdicts, **extra},
            negative=plan,
        )
        g[base + "meta/requests.jsonl"] = "".join(json.dumps(r) + "\n" for r in reqs).encode()
    g[base + "run.json"] = _c3_run_json(
        rid,
        "predict",
        params,
        "SUCCEEDED" if ok else "FAILED",
        started,
        inputs=([] if ncore else [(c, f"clip:{cid}") for c, cid in clips]) + neg_inputs,
    )
    _put_tree(fake, base, out, "outputs/")
    for _c, cid in clips:
        g[base + f"inputs/{cid}.mp4"] = b"mp4"
    g[base + "summary.json"] = (work / "summary.json").read_bytes()
    g[base + "text-pass.json"] = (work / "text-pass.json").read_bytes()
    g[base + "infer.log"] = b"Video content safety classifier is disabled\n"
    g[base + "meta/setup_args-generate.json"] = b'{"guardrails": true}'
    g[base + "cosmos3.log"] = b"[PHASE +0s] start\n"
    return summary


def _ego(times, scale=1.0, shift=0.0):
    """Rig-to-world poses of an ego at 9 m/s along x. scale stretches the path, shift moves the world."""
    import numpy as np

    p = np.tile(np.eye(4), (len(times), 1, 1))
    p[:, 0, 3] = shift + 500.0 + np.arange(len(times)) * 0.3 * scale
    p[:, 1, 3] = -200.0
    return p


def _anchor(drift_m):
    """map-alignment.json as ncore_to_rds_hq.py align writes it, on a USDZ path drift_m longer than the clip's. Past
    MAP_ALIGN_MAX_M the step stops."""
    times = [1_000_000 + round(i * 1e6 / WSC.FPS) for i in range(WSC.POSES)]
    clip = _ego(times)
    usdz = _ego(times, 1 + drift_m / (0.3 * (WSC.POSES - 1)), WORLD_X)
    try:
        return {"ok": True, **WSC.anchor(times, clip, times, usdz)}
    except WSC.AlignError as e:
        return {"ok": False, **e.report, "error": str(e)}


def _safetensors(path, tensors):
    head = json.dumps({k: {"dtype": "F32", "shape": s, "data_offsets": [0, 0]} for k, s in tensors.items()}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(head).to_bytes(8, "little") + head)


def cosmos3_wsm_run(
    fake,
    tmp,
    rid,
    *,
    cams=C3_CAMS,
    wsm_v3=True,
    drift_m=0.12,
    valid=True,
    frames=None,
    start_s=0,
    started="2026-10-30T05:00:00Z",
    other_tool=False,
):
    """A `launch cosmos3-wsm` run from the runner's own steps, with a stand-in ffprobe (frames: {camera: frame count}).
    A failed summary stops the runner before its last sync. other_tool uploads anyway, as another tool could."""
    work = pathlib.Path(tmp) / rid
    scene, controls = work / "scene", work / "controls"
    scene.mkdir(parents=True, exist_ok=True)
    ma = _anchor(drift_m)
    g, base = fake.s3["gpu"].objects, f"{c3(rid)}"
    views = ",".join(v for v, c in C3P.VIEWS.items() if c in cams)
    params = {
        "clip_id": C3_CLIP,
        "ncore_start_s": str(start_s),
        "views": views,
        "wsm_v3": "1" if wsm_v3 else "0",
        "map_align_max_m": str(WSC.MAP_ALIGN_MAX_M),
        "data_licence": "NVIDIA AV dataset licence (the clip) and NVIDIA AV NuRec dataset licence (the map)",
    }
    g[base + "map-alignment.json"] = json.dumps(ma, indent=1).encode()
    g[base + "timeline.json"] = json.dumps({"fps": 30, "start_s": start_s, "times_us": [0, 33333]}).encode()
    g[base + "cosmos3.log"] = b"[PHASE +0s] start\n"
    for c in cams:
        for k in ("first", "mid", "last"):
            g[base + f"review/{c}_{k}.jpg"] = JPG
    status = "FAILED"
    if ma["ok"]:
        layers = list(RDS.LAYERS.values())
        conv = {
            la: {
                "labels": 0 if la == "3d_poles" else 4 + i,
                "omitted": 1 if la == "3d_crosswalks" else 0,
                "defaulted": {"sign_class": 2} if la == "3d_traffic_signs" else {},
                "absent": la == "3d_poles",
            }
            for i, la in enumerate(layers)
        }
        v = {
            "ok": valid,
            "problems": [] if valid else ["validate_clip: 3d_lanelines label 3 has 1 vertex"],
            "clip_id": C3_CLIP,
            "written": "rds-hq/",
            "frames": WSC.WSM_FRAMES,
            "cameras": list(cams),
            "tracks": 4,
            "map_layers": {la: c["labels"] for la, c in conv.items()},
            "conversion": conv,
            "map_anchor": {
                "source": "clipgt/egomotion_estimate.parquet",
                **{k: x for k, x in _anchor(0.2).items() if k != "ok"},
            },
            "lidar_extrinsic": "rig:lidar:gt:top:p128",
        }
        (work / "validation.json").write_text(json.dumps(v, indent=1))
        g[base + "validation.json"] = (work / "validation.json").read_bytes()
        if valid:
            (scene / "scene.json").write_text(
                json.dumps(
                    {
                        "clip": C3_CLIP,
                        "start_s": start_s,
                        "frames": WSC.WSM_FRAMES,
                        "fps": WSC.FPS,
                        "cameras": {c: {} for c in cams},
                        "classes": WSC.class_summary(list(C3_LABELS)),
                        "objects": [{"track_id": str(i)} for i in range(4)],
                    }
                )
            )
            for ver in ("wsm4", "wsm3") if wsm_v3 else ("wsm4",):
                for c in cams:
                    (controls / ver).mkdir(parents=True, exist_ok=True)
                    (controls / ver / f"{c}.mp4").write_bytes(b"mp4")
            _safetensors(
                controls / "lidar" / "lidar_control.safetensors",
                {"range_m": [99, 128, 1800], "intensity": [99, 128, 1800]},
            )
            shape = lambda p: {"width": 1280, "height": 720, "fps": 30.0, "frames": (frames or {}).get(p.stem, 297)}  # noqa: E731
            saved, WCM.probe = WCM.probe, shape
            try:
                rc = WCM.main(
                    [
                        "summary",
                        "--scene",
                        str(scene),
                        "--validation",
                        str(work / "validation.json"),
                        "--controls",
                        str(controls),
                        "--out",
                        str(work / "summary.json"),
                    ]
                )
            finally:
                WCM.probe = saved
            if rc == 0 or other_tool:
                _put_tree(fake, base, controls, "controls/")
                g[base + "summary.json"] = (work / "summary.json").read_bytes()
                g[base + f"rds-hq/pose/{C3_CLIP}.tar"] = b"tar"
            status = "SUCCEEDED" if rc == 0 else "FAILED"
    g[base + "run.json"] = _c3_run_json(rid, "wsm", params, status, started, minutes=95)
    if status == "FAILED" and ma["ok"] and valid and not other_tool:
        doc = json.loads(g[base + "run.json"])
        g[base + "run.json"] = json.dumps(
            {**doc, "failure": {"phase": "summary.json: the controls are incomplete"}}
        ).encode()
    return ma


def cosmos3_auto_run(
    fake,
    tmp,
    rid,
    wsm_run,
    presets,
    *,
    cams=C3_CAMS,
    lidar=True,
    text_pass=None,
    blur=None,
    points=None,
    frames=None,
    coverage=None,
    negative=None,
    started="2026-10-30T09:00:00Z",
    scenario=None,
):
    """A `launch cosmos3-auto` run from plan.py auto-summary. blur: {preset: verdict}, frames: {camera: frame count},
    points: {preset: lidar_points.py record}. scenario: a scenario preview's run ID, whose clip names the outputs."""
    clip = C3_SCENARIO_CLIP if scenario else C3_CLIP
    work = pathlib.Path(tmp) / rid
    out = work / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    tp = {f"{p}/{c}": (text_pass or {}).get(p, "pass") for p in presets for c in cams}
    bp = (
        {p: (blur or {}).get(p, "pass") for p in presets if all(tp[f"{p}/{c}"] == "pass" for c in cams)}
        if lidar
        else None
    )
    collect, pts = {}, {}
    for p in presets:
        if any(tp[f"{p}/{c}"] != "pass" for c in cams):
            continue  # not generated: auto_requests leaves it out
        req = f"{clip}_{p}"
        rec = {"views": {}}
        if lidar and bp[p] != "pass":
            rec["error"] = f"runner face blur: {bp[p]}"
        for c in cams:  # a view that was not blurred is deleted (fail closed), so ffprobe finds nothing
            shape = {"width": 1280, "height": 720, "fps": 30.0, "frames": (frames or {}).get(c, C3P.AUTO_FRAMES)}
            rec["views"][c] = (
                {"error": "CalledProcessError"}
                if "error" in rec
                else {**shape, **({"shape_errors": C3P.shape_errors(shape)} if C3P.shape_errors(shape) else {})}
            )
        if lidar:
            rec["lidar"] = {"range_m": {"dtype": "F32", "shape": [99, 128, 1800]}}
        rec["ok"] = "error" not in rec
        if rec["ok"]:
            for c in cams:
                (out / p).mkdir(parents=True, exist_ok=True)
                (out / p / f"{req}_{c}.mp4").write_bytes(b"mp4")
            if lidar:
                (out / p / f"{req}_lidar.safetensors").write_bytes(b"st")
                pts[p] = (points or {}).get(p, {"sweeps": 99})
                if pts[p].get("sweeps"):
                    for k in range(3):
                        (out / p / f"{req}_points" / f"{k:06d}.npy").parent.mkdir(parents=True, exist_ok=True)
                        (out / p / f"{req}_points" / f"{k:06d}.npy").write_bytes(b"npy")
                    (out / p / f"{req}_points" / "timestamps.json").write_text("{}")
        collect[p] = rec
    for name, doc in (("collect", collect), ("text-pass", tp), ("blur-pass", bp), ("points", pts)):
        (work / f"{name}.json").write_text(json.dumps(doc))
    cov = coverage or C3P.COVERAGE_AT_PIN
    views = ",".join(v for v, c in C3P.VIEWS.items() if c in cams)
    s3 = f"s3://gpu-bucket/{c3(rid)[:-1]}"
    assert (
        C3P.main(
            [
                "auto-summary",
                "--run-id",
                rid,
                "--s3",
                s3,
                "--clip-id",
                clip,
                "--views",
                views,
                "--presets",
                ",".join(presets),
                "--cameras",
                ",".join(cams),
                "--collect",
                str(work / "collect.json"),
                "--text-pass",
                str(work / "text-pass.json"),
                "--coverage",
                cov,
                "--video-guardrail-by",
                "runner" if lidar else "framework",
                "--lidar-out",
                "1" if lidar else "0",
                "--upload-ok",
                "1",
                "--out",
                str(work / "summary.json"),
                *(
                    ["--blur-pass", str(work / "blur-pass.json"), "--points", str(work / "points.json")]
                    if lidar
                    else []
                ),
            ]
        )
        == 0
    )
    summary = json.loads((work / "summary.json").read_text())
    params = {
        "wsm_run": wsm_run,
        # as run_cosmos3.sh records a scenario or a clip
        **(
            {"scenario_run": scenario, "scenario_clip": clip}
            if scenario
            else {"clip_id": C3_CLIP, "ncore_start_s": "0"}
        ),
        "views": views,
        "presets": ",".join(presets),
        "lidar_out": "1" if lidar else "0",
        "offload_guardrail": "0",
        "guardrails": "true",
        "guardrail_coverage": cov,
        "video_guardrail_by": "runner" if lidar else "framework",
        "quality_gate_status": "off",
    }
    g, base = fake.s3["gpu"].objects, f"{c3(rid)}"
    ok = 0 < summary["succeeded"] == summary["total"]
    neg_inputs = []
    if negative is not None:
        plan, more, neg_inputs, extra = _c3_negative(work, "auto", presets, negative)
        params.update(more)
        for f in [*(f"wsm4/{c}.mp4" for c in cams), *([C3P.LIDAR_CONTROL] if lidar else [])]:
            (work / "controls" / f).parent.mkdir(parents=True, exist_ok=True)
            (work / "controls" / f).write_bytes(b"control")
        reqs = C3P.auto_requests(
            str(ROOT / "scripts/cosmos3_presets/auto"),
            presets,
            list(cams),
            clip,
            str(work / "controls"),
            str(work / "captions"),
            {**tp, **extra},
            lidar,
            negative=plan,
        )
        (work / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reqs))
    g[base + "run.json"] = _c3_run_json(
        rid,
        "auto",
        params,
        "SUCCEEDED" if ok else "FAILED",
        started,
        minutes=180,
        inputs=[
            (f"s3://gpu-bucket/{c3(wsm_run)}controls/", "wsm-controls"),
            ("s3://gpu-bucket/datasets/captions/c1/", "captions"),
            *neg_inputs,
        ],
    )
    _put_tree(fake, base, out, "outputs/")
    for p in presets:
        for c in cams:
            g[base + f"captions/{p}/{c}.json"] = b"{}"
    g[base + "summary.json"] = (work / "summary.json").read_bytes()
    g[base + "text-pass.json"] = (work / "text-pass.json").read_bytes()
    g[base + "infer.log"] = b"Video content safety classifier is disabled\n"
    for m in (
        "setup_args-generate.json",
        "requests.jsonl",
        *(("blur-pass.json", "blur-pass.log", "points.json") if lidar else ()),
    ):
        g[base + f"meta/{m}"] = (work / m).read_bytes() if (work / m).is_file() else b"{}"
    g[base + "cosmos3.log"] = b"[PHASE +0s] start\n"
    return summary


def test_cosmos3_prediction_results_show_the_text_check_the_shape_and_context_next_to_prediction(
    server, fake, tmp_path
):
    rid = ulid_run(204, -4)
    summary = cosmos3_predict_run(fake, tmp_path, rid, ["cut_in", "hard_brake"])
    assert summary["mode"] == "predict" and summary["quality_gate"]["status"] == "ok"
    app = ui.App(fake)
    page = app.run("cosmos3", rid)
    res = page["results"]
    # no threshold: the gate rejects only a broken view, so kept is not checked (no ✓)
    assert page["info"]["status"] == "SUCCEEDED"
    assert res["status"] == {"kind": "idle", "word": "2 of 2 kept, warn-only gate"}
    assert "verdict" not in res and page["next"] == []
    facts = {f[0]: f[1] for f in res["facts"]}
    assert facts["Predictions"] == "2" and facts["Presets"] == "cut_in, hard_brake" and facts["Clip"] == C3_CLIP
    assert facts["Context"] == "the second before 2 s into the clip" and facts["Camera"] == "Front wide"
    assert ["Camera", "Front wide", {"title": "camera_front_wide_120fov"}] in res["facts"]
    assert facts["Guardrails"] == ui.COVERAGE_WORDS[C3P.COVERAGE_AT_PIN]
    assert facts["Video guardrail by"] == ui.GUARD_BY_WORDS["framework"]
    # view_integrity only: hallucination is n/a for a prediction
    assert facts["Quality gate"] == ui.GATE_STATES["ok"] and facts["Gate mode"].endswith(ui.BROKEN_RULE)
    assert res["columns"] == ["Preset", "Text check", "Verdict", "Prediction"]
    cut, brake = res["items"]
    base = f"{c3(rid)}"
    assert cut["name"] == "cut_in" and cut["cells"] == [
        {"kind": "ok", "word": "Passed"},
        {"kind": "ok", "word": "Accept"},
        f"{C3P.NUM_FRAMES} frames, 1280 × 720 at 24 fps",
    ]
    # the second the model saw, then what it made of it
    assert [(f["key"], f["button"]) for f in cut["files"]] == [
        (base + f"inputs/{C3_CLIP}.mp4", "Play context"),
        (base + f"outputs/cut_in/{C3_CLIP}_cut_in.mp4", "Play prediction"),
    ]
    (logs,) = res["blocks"]
    assert [i["name"] for i in logs["items"]] == ["text-pass.json", "meta/setup_args-generate.json", "infer.log"]
    r, body = request(server, "GET", f"/api/run?b=gpu&dir=cosmos3&id={rid}")
    assert r.status == 200 and r.getheader("Cache-Control") == "no-store" and ACCOUNT not in body.decode()
    rid2 = ulid_run(210, 0)
    cosmos3_predict_run(
        fake,
        tmp_path,
        rid2,
        ["cut_in", "hard_brake"],
        text_pass={"hard_brake": "blocked"},
        coverage=C3P.COVERAGE_UNKNOWN,
    )
    page = ui.App(fake).run("cosmos3", rid2)
    res = page["results"]
    assert page["info"]["status"] == "FAILED" and res["status"] == {
        "kind": "caution",
        "word": "1 of 2 failed, 1 accepted",
    }
    blocked = res["items"][1]
    assert blocked["cells"] == [{"kind": "caution", "word": "Blocked"}, {"kind": "idle", "word": "Not gated"}, ""]
    assert blocked["note"] == "text pre-check: blocked (text-pass.json); not generated"
    assert [f["button"] for f in blocked["files"]] == ["Play context"]
    assert {f[0]: f[1] for f in res["facts"]}["Guardrails"].startswith("Not verified") and res["warnings"] == [
        "The guardrail coverage is not verified: check infer.log before you use the videos"
    ]
    # several clips: the clip names the row, the preset is a column
    rid3 = ulid_run(211, -1)
    clips = [(lake_clip(fake, x).replace("lake-bucket", "gpu-bucket"), f"d1_{x}_clip_000") for x in "ab"]
    cosmos3_predict_run(fake, tmp_path, rid3, ["cut_in", "hard_brake"], clips=clips, quality_gate="0")
    res = ui.App(fake).run("cosmos3", rid3)["results"]
    assert res["columns"] == ["Clip", "Preset", "Text check", "Prediction"]
    assert [(i["name"], i["cells"][0]) for i in res["items"]] == [
        ("d1_a_clip_000", "cut_in"),
        ("d1_a_clip_000", "hard_brake"),
        ("d1_b_clip_000", "cut_in"),
        ("d1_b_clip_000", "hard_brake"),
    ]
    facts = dict(res["facts"])
    assert facts["Clips"] == "2" and "Camera" not in facts and facts["Quality gate"] == "Off: QUALITY_GATE=0"
    fake.s3["gpu"].objects[f"{c3(rid3)}summary.json"] = b"{not json"
    assert ui.App(fake).run("cosmos3", rid3)["results"]["status"] == {"kind": "unknown", "word": "Not readable"}


OUTPUT_VIDEOS_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("// Output videos, each once"), js.indexOf("// If the items of a result block are only videos"));
const outputVideos = new Function(`const isObj = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
const objs = (v) => (Array.isArray(v) ? v.filter(isObj) : []);
const isLamp = (c) => c !== null && typeof c === "object" && typeof c.kind === "string";
${part}; return outputVideos;`)();
console.log(JSON.stringify(outputVideos("gpu", JSON.parse(fs.readFileSync(0, "utf8")), process.argv[3])));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_cosmos3_prediction_plays_beside_its_context(server, fake, tmp_path):
    # js/run.js outputVideos and cams.js
    rid = ulid_run(212, -4)
    cosmos3_predict_run(fake, tmp_path, rid, ["cut_in"])
    r, body = request(server, "GET", f"/api/run?b=gpu&dir=cosmos3&id={rid}")
    assert r.status == 200
    script = tmp_path / "outputs.mjs"
    script.write_text(OUTPUT_VIDEOS_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "run.js"), "cosmos3"],
        input=body.decode(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    (x,) = json.loads(r.stdout)
    context = {"b": "gpu", "key": c3(rid) + f"inputs/{C3_CLIP}.mp4"}
    assert x["key"] == c3(rid) + f"outputs/cut_in/{C3_CLIP}_cut_in.mp4"
    assert x["input"] == {**context, "label": "Context"}
    assert json.loads(body)["input_media"] == {"videos": [context], "more": 0, "note": None}


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_nurec_render_plays_beside_the_recorded_frames_of_its_view(tmp_path):
    # js/run.js outputVideos
    val = "runs/stage=nurec/dt=2026-12-01/run_id=r/quality/val/"
    names = ["input_rgb-cam_00", "input_rgb-background_only-cam_00", "pred_rgb-cam_00", "pred_distance-cam_00"]
    names += ["pred_rgb-background_only-cam_00", "pred_rgb-cam_01"]
    run = {"files": [{"kind": "video", "key": f"{val}{n}.mp4"} for n in names], "results": {}}
    script = tmp_path / "outputs.mjs"
    script.write_text(OUTPUT_VIDEOS_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "run.js"), "nurec"],
        input=json.dumps(run),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    rec = lambda n: {"b": "gpu", "key": f"{val}{n}.mp4", "label": "Input"}  # noqa: E731
    got = [(x["key"].removeprefix(val), x.get("input")) for x in json.loads(r.stdout)]
    assert got == [
        ("pred_rgb-cam_00.mp4", rec("input_rgb-cam_00")),
        ("pred_rgb-background_only-cam_00.mp4", rec("input_rgb-background_only-cam_00")),
        ("pred_rgb-cam_01.mp4", None),
        ("pred_distance-cam_00.mp4", rec("input_rgb-cam_00")),
    ]


def test_a_transfer_scene_plays_beside_the_clips_that_it_joined_and_its_clip_names_its_part(server, fake, tmp_path):
    """The scene (run.json clips_window) stays on the instance, so the output is not the clip."""
    lake = fake.s3["lake"].objects
    clip = lambda k: f"s3://lake-bucket/{layout.clip_file('own', 'dr-a', k, 'camera_front_wide_120fov')}"  # noqa: E731
    for k in (3, 4, 5, 9, 12):
        lake[clip(k).removeprefix("s3://lake-bucket/")] = b"clip"
    a, b, c = "d1_a_clip_000", "d1_b_clip_000", "d1_c_clip_000"
    rid = "t-scene"
    scored = lambda k: {"clip": clip(k), "hallucination": hallucination(0.9)}  # noqa: E731
    transfer_run(fake, tmp_path, rid, [(a, SNOW, scored(4)), (b, SNOW, scored(9)), (c, SNOW, scored(12))])
    g, key = fake.s3["gpu"].objects, run_key("transfer", ru(rid), "run.json")
    doc = json.loads(g[key])
    doc["params"].update(
        clips_seconds="10",
        clips_window=f"{a}: 10 s, 13-23 s of the drive, clips 000003-000005; {b}: the clip as it is; {c}: 10 s, soon",
    )
    doc["inputs"] = [
        *({"uri": clip(k), "name": f"clip:{x}"} for k, x in ((4, a), (9, b), (12, c))),
        {"uri": clip(3), "name": f"scene-clip:{a}"},
        {"uri": clip(5), "name": f"scene-clip:{a}"},
    ]
    g[key] = json.dumps(doc).encode()
    r, body = request(server, "GET", f"/api/run?b=gpu&dir=transfer&id={ru(rid)}")
    page = json.loads(body)
    rows = {it["name"]: it for it in page["results"]["items"]}
    played = {x: [f["button"] for f in rows[x]["files"] if f.get("b") == "lake"] for x in (a, b, c)}
    assert played == {a: ["Play clip"], b: ["Play input"], c: ["Play clip"]}
    # the scene of 13-23 s joined clips 000003-000005 of 4 s: 1-4 s of clip 3, then clips 4 and 5
    lk = lambda k: clip(k).removeprefix("s3://lake-bucket/")  # noqa: E731
    joined = [
        {"b": "lake", "key": lk(3), "from": 1.0, "at": 0.0, "to": 3.0},
        {"b": "lake", "key": lk(4), "from": 0.0, "at": 3.0, "to": 7.0},
        {"b": "lake", "key": lk(5), "from": 0.0, "at": 7.0, "to": 10.0},
    ]
    assert [f.get("scene") for f in rows[a]["files"]] == [joined, None]
    assert not any("scene" in f for x in (b, c) for f in rows[x]["files"])
    if shutil.which("node"):
        script = tmp_path / "outputs.mjs"
        script.write_text(OUTPUT_VIDEOS_JS)
        run = [str(script), str(ui.STATIC / "js" / "run.js"), "transfer"]
        r = subprocess.run(["node", *run], input=body.decode(), capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stderr
        ins = {x["key"].rsplit("/", 1)[-1]: x.get("input") for x in json.loads(r.stdout)}
        assert ins[f"{a}_{SNOW}.mp4"] == {"b": "lake", "key": lk(3), "label": "Input", "parts": joined}
        assert ins[f"{b}_{SNOW}.mp4"] == {"b": "lake", "key": lk(9), "label": "Input"}
        assert ins[f"{c}_{SNOW}.mp4"] is None
    # a scene clip that the run did not record: the output plays alone
    doc["inputs"] = doc["inputs"][:-1]
    g[key] = json.dumps(doc).encode()
    items = ui.App(fake).run("transfer", ru(rid))["results"]["items"]
    assert not any("scene" in f for it in items for f in it["files"])
    # clip 000004 of 4 s clips is 16-20 s of the drive: 3-7 s of the scene of 13-23 s
    assert rows[a]["note"] == "the clip is 3–7 s of the 10 s scene that the output shows"
    assert rows[c]["note"] == "the clip is a part of the scene that the output shows" and "note" not in rows[b]
    subs = {x["item"]["name"]: x.get("sub") for x in page["io"]["input"] if x.get("item")}
    assert subs == {
        f"clip:{a}": "3–7 s of the 10 s scene that the output shows",
        f"clip:{b}": None,
        f"clip:{c}": "A part of the scene that the output shows",
        f"scene-clip:{a}": None,
    }
    none = "transfer: set exactly one of CLIPS, CLIP_ID, NCORE_S3, SCENARIO_RUN (got none)"
    assert page["relaunch"]["cmd_refused"] is True and page["relaunch"]["refused_why"] == none
    assert (
        page["relaunch"]["refused_say"]
        == "set exactly one of --clips, --clip-id, --ncore-s3, --scenario-run (got none)"
    )


NEWEST_OUTPUT_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("// One output video, beside its input"), js.indexOf("// --- The Input and output block"));
// A node of the page, as far as outputPreview uses one: its children, a swap in its parent, its class toggles
const el = (tag, kids) => ({tag, kids: (kids || []).flat().filter(Boolean), dataset: {}, parent: null,
  classList: {toggle() {}}, prepend(x) { this.kids.unshift(x); }, remove() { this.removed = true; },
  replaceChildren(...xs) { this.kids = xs; for (const x of xs) if (x && typeof x === "object") x.parent = this; },
  replaceWith(x) { const p = this.parent; if (p) { p.kids[p.kids.indexOf(this)] = x; x.parent = p; } },
  querySelector() { return this.kids.find((k) => k === "PhysicalAI-AV · confidential") ? {} : null; }});
let failed = null;
const answer = JSON.parse(process.argv[3]);
const t = new Function("el", "answer", "setFailed", `const h = (tag, a, ...kids) => el(tag, kids);
const loading = () => "Reading";
const api = async () => answer; const outputVideos = () => [{b: "gpu", key: "runs/out.mp4"}];
const camSet = () => null; const videoPool = () => []; const status = (k, w) => [k, w]; const statTile = () => null;
const variantFacts = () => null; const refit = () => {}; const confTag = () => "PhysicalAI-AV · confidential";
const note = (k, text) => ({note: text});
const camPlayer = (o) => { setFailed(o.failed); return {fig: el("figure"), show() {}}; };
${part}; return outputPreview;`)(el, answer, (f) => { failed = f; });
const tools = el("tools", ["Open its run"]);
const box = t({b: "gpu", dir: "annotation", id: "r1"}, tools);
await new Promise((r) => setTimeout(r, 0));
const shown = box.kids.map((x) => x.tag || x);
failed();
console.log(JSON.stringify({tools: tools.kids, shown, folded: box.kids.map((x) => x.note || x.tag || x)}));
"""


REFUSED_WORDS_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("const quoted = "), js.indexOf("function relaunchCopy("));
const listJoin = (xs) => (xs.length < 3 ? xs.join(" and ") : `${xs.slice(0, -1).join(", ")} and ${xs.at(-1)}`);
const refusedWords = new Function("listJoin", `${part}; return refusedWords;`)(listJoin);
// dom.js flagWords, as relaunchCopy shows the words: each flag one code element that does not wrap
const dom = fs.readFileSync(process.argv[3], "utf8");
const fw = dom.slice(dom.indexOf("const FLAG_RE = "), dom.indexOf("// The mark of a link that opens a new tab"));
const flagWords = new Function("h", `${fw}; return flagWords;`)((tag, a) => ({tag, ...a}));
const words = JSON.parse(fs.readFileSync(0, "utf8")).map(refusedWords);
console.log(JSON.stringify({words, shown: words.map((w) => flagWords(w).map((x) => (typeof x === "string" ? x
  : `<${x.tag}.${x.class}>${x.text}`)))}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_relaunch_that_the_launch_checks_refuse_says_what_the_run_did_not_record(tmp_path):
    # js/run.js refusedWords on app_runs.refusal_words: no stage name, no repository path
    from pipeline_cli.ui.app_runs import refusal_words

    says = [
        refusal_words("transfer", "transfer: set exactly one of CLIPS, CLIP_ID, NCORE_S3, SCENARIO_RUN (got none)"),
        refusal_words(
            "alpasim", "alpasim: set only one of SCENE_IDS, SUITE, NUREC_RUN / SCENE_USDZ, TRANSFER_AUTO_RUN"
        ),
        refusal_words("annotation", "its record has no AUTOLABEL_RUN"),
        refusal_words("alpamayo-export", "WRITE_PLUGIN=1 needs EVAL_CLIPS (docs/design/alpamayo-export.md D7)"),
    ]
    script = tmp_path / "refused.mjs"
    script.write_text(REFUSED_WORDS_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "run.js"), str(ui.STATIC / "js" / "dom.js")],
        input=json.dumps(says),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    # a narrow line never breaks a flag at its hyphen (--scene-map, not --scene- / map)
    assert got["shown"][2] == ["the run did not record ", "<code.nowrap>--autolabel-run"]
    assert got["shown"][3] == ["<code.nowrap>--write-plugin", " needs ", "<code.nowrap>--eval-clips"]
    assert got["words"] == [
        "the run did not record its input, one of --clips, --clip-id, --ncore-s3 or --scenario-run",
        "the run recorded more than one of --scene-ids, --suite, --nurec-run / --scene-usdz or --transfer-auto-run",
        "the run did not record --autolabel-run",
        "--write-plugin needs --eval-clips",
    ]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_stage_preview_carries_the_confidential_tag_and_folds_a_video_that_does_not_load(tmp_path):
    # js/run.js outputPreview, in every GPU station's Input and output block
    script = tmp_path / "newest.mjs"
    script.write_text(NEWEST_OUTPUT_JS)

    def newest(answer):
        r = subprocess.run(
            ["node", str(script), str(ui.STATIC / "js" / "run.js"), json.dumps(answer)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r.returncode == 0, r.stderr
        return json.loads(r.stdout)

    conf = newest({"confidential": True, "files": [], "results": {}})
    assert conf["tools"] == ["PhysicalAI-AV · confidential", "Open its run"] and conf["shown"] == ["figure"]
    assert conf["folded"] == ["Its output video did not load. Open its run for its files."]
    assert newest({"confidential": False, "files": [], "results": {}})["tools"] == ["Open its run"]


AUTO_NEXT_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("// --- Auto-play output clips"), js.indexOf("// The box in a section head"));
const t = new Function(`let REDUCED = false; const reducedMotion = () => REDUCED;
${part}; return {autoNextOn, outputOrder, reduce: (v) => { REDUCED = v; }, choose: (v) => { AUTO_NEXT = v; }};`)();
const on = [];
for (const [choice, reduced] of [[null, false], [null, true], [true, true], [false, false]]) {
  t.choose(choice); t.reduce(reduced); on.push(t.autoNextOn());
}
// Two moments with two cameras each, in outputVideos' order (every front wide video first)
const vids = ["r1_camera_front_wide_120fov.mp4", "r2_camera_front_wide_120fov.mp4", "r1_camera_cross_left_120fov.mp4",
  "r2_camera_cross_left_120fov.mp4"].map((k) => ({b: "gpu", key: k}));
const moment = (y) => vids.filter((z) => z.key.slice(0, 2) === y.key.slice(0, 2));
// What plays from video i on, as autoNext steps: tiles(y) is what the player shows for y (show keeps the cameras chosen)
const plays = (o, i, tiles) => { const xs = [i]; for (let j = i, k; (k = o.next(tiles(vids[j]))) >= 0; j = k) xs.push(k); return xs; };
const grid = t.outputOrder(vids);
const all = plays(grid, 0, moment);
grid.at(2);
console.log(JSON.stringify({on, all, chosen: plays(grid, 2, moment), one: plays(t.outputOrder(vids), 0, (y) => [y])}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_output_clips_play_one_after_the_next_once_and_not_with_reduced_motion_unless_chosen(tmp_path):
    # js/run.js auto-play: the operator's choice beats reduced motion both ways, for the page only
    script = tmp_path / "auto.mjs"
    script.write_text(AUTO_NEXT_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "run.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == {
        "on": [True, False, True, False],
        "all": [0, 1],
        "chosen": [2, 3],
        "one": [0, 1, 2, 3],
    }


def test_the_run_page_plays_an_input_only_where_the_readers_allow_and_says_why_another_does_not(fake):
    # never an original of the restricted bucket
    buckets = {"gpu-bucket": "gpu", "lake-bucket": "lake", "restricted-bucket": "restricted"}
    prefix = run_key("curate", ru("inputs"))
    original = ("s3://restricted-bucket/raw/source=own/drive_id=d1/front.mp4", "original")
    hf_clip = (f"hf://datasets/nvidia/PhysicalAI-Autonomous-Vehicles/clips/{C3_CLIP}/", f"clip:{C3_CLIP}")
    scene = (f"s3://gpu-bucket/{run_key('nurec', ru('n'))}output/a/artifacts/last.usdz", "scene_usdz")

    def media(*ins, names=(), doc=True):
        d = {"inputs": [{"uri": u, "name": n} for u, n in ins]} if doc else None
        return ui.input_videos(d, "gpu", prefix, set(names), buckets)

    got = media(
        ("s3://lake-bucket/clips/d1/a/clip_000.mp4", "video"),
        ("s3://lake-bucket/raw/d1/a.mp4", "video"),
        ("s3://lake-bucket/clips/../raw/d1/a.mp4", "video"),
        ("s3://other/clips/a.mp4", "clip"),
        original,
        names=("inputs/c1.mp4", "inputs/mv/camera_front_wide_120fov.mp4", "outputs/c1.mp4"),
    )
    assert got == {
        "videos": [{"b": "gpu", "key": prefix + "inputs/c1.mp4"}, {"b": "lake", "key": "clips/d1/a/clip_000.mp4"}],
        "more": 0,
        "note": None,
    }
    assert media(original, hf_clip, scene) == {"videos": [], "more": 0, "note": ui.INPUT_SAY["restricted"]}
    assert media(hf_clip, scene)["note"] == ui.INPUT_SAY["hf"]
    assert media(("s3://lake-bucket/raw/d1/a.mp4", "video"), scene)["note"] == ui.INPUT_SAY["outside"]
    assert media(scene)["note"] == ui.INPUT_SAY["other"]
    assert media()["note"] == ui.INPUT_SAY["none"] and media(doc=False)["note"] == ui.INPUT_SAY["no_record"]
    many = media(*((f"s3://lake-bucket/clips/d1/a/clip_{i:03}.mp4", "video") for i in range(8)))
    assert len(many["videos"]) == ui.INPUT_VIDEOS_MAX and many["more"] == 8 - ui.INPUT_VIDEOS_MAX
    # nor on an anonymisation's own run page
    rec = json.loads(fake.s3["restricted"].objects[run_key("anonymise", R_ANON, "run.json")])
    rec["inputs"] = [{"uri": original[0], "name": "original"}]
    fake.s3["restricted"].objects[run_key("anonymise", R_ANON, "run.json")] = json.dumps(rec).encode()
    assert ui.App(fake).run("anonymise", R_ANON, "restricted")["input_media"] == {
        "videos": [],
        "more": 0,
        "note": ui.INPUT_SAY["restricted"],
    }


def test_cosmos3_wsm_results_show_validation_the_map_anchor_classes_and_review_frames(server, fake, tmp_path):
    rid = ulid_run(202, -2)
    ma = cosmos3_wsm_run(fake, tmp_path, rid)
    assert ma["ok"] is True and ma["anchor_residual_m"]["max"] == pytest.approx(0.12)
    app = ui.App(fake)
    page = app.run("cosmos3", rid)
    res = page["results"]
    base = f"{c3(rid)}"
    assert page["info"]["status"] == "SUCCEEDED" and res["status"] == {"kind": "ok", "word": "Controls complete"}
    facts = {f[0]: f[1] for f in res["facts"]}
    assert facts["Clip"] == C3_CLIP and facts["Window"] == "0 s into the clip, 297 frames at 30 fps"
    assert facts["Cameras"] == "2" and facts["Objects"] == "4 tracks"
    # as wsm_scene.class_summary writes them
    assert facts["Classes"] == "Car 2, Pedestrian 1, Truck 1"
    assert facts["Left out"] == "barrier 1: static props RDS-HQ does not take"
    assert facts["Without an RDS-HQ class"] == "stroller 1: counted, not drawn"
    assert facts["Controls"] == "WSM 4 for Cosmos 3 (Nano Transfer-Auto), WSM 3 for Cosmos (Transfer 2.5) multiview"
    assert facts["Control shape"] == "297 frames, 1280 × 720 at 30 fps, every camera and version"
    # each tensor is a range map per sweep: 128 beams by the columns
    assert facts["LiDAR control"] == "Intensity and range (m): 99 sweeps × 128 beams × 1800 columns, float32"
    assert res["columns"] == ["Camera"] and res["thumbs"] == "Review frames (first, middle, last)"
    front = res["items"][0]
    assert (front["name"], front["name_title"]) == ("Front wide", C3_CAMS[0]) and front["status"] is None
    assert [(f["key"], f["kind"], f["label"]) for f in front["figures"]] == [
        (base + f"review/{C3_CAMS[0]}_{k}.jpg", "image", w)
        for k, w in (("first", "first frame"), ("mid", "middle frame"), ("last", "last frame"))
    ]
    assert [(f["key"], f["button"]) for f in front["files"]] == [
        (base + f"controls/wsm4/{C3_CAMS[0]}.mp4", "Play WSM 4"),
        (base + f"controls/wsm3/{C3_CAMS[0]}.mp4", "Play WSM 3"),
    ]
    assert res["notes"][0].startswith("Look at the review frames before you use the controls")
    amap, valid = res["blocks"]
    # the align step's USDZ path and rds_hq_write.py's map egomotion, against 0.5 m
    assert amap["title"] == "Map alignment" and amap["status"] == {"kind": "ok", "word": "Lines up"}
    assert [(i["status"]["word"], i["cells"][0]) for i in amap["items"]] == [
        ("Within 0.5 m", "0.120 m"),
        ("Within 0.5 m", "0.200 m"),
    ]
    assert dict(amap["facts"])["Limit"] == "0.5 m" and "check 8 of docs/design/cosmos3.md" in amap["about"][-1]
    assert valid["title"] == "RDS-HQ validation" and valid["status"] == {"kind": "ok", "word": "Passed"}
    rows = {i["name"]: i for i in valid["items"]}
    assert rows["3d_traffic_signs"]["cells"] == ["9", "0", "sign_class 2"] and rows["3d_crosswalks"]["cells"][1] == "1"
    assert rows["3d_poles"]["note"] == "Not in the map"
    # never the map's transform or the drive's place in the map's world: residuals only
    r, body = request(server, "GET", f"/api/run?b=gpu&dir=cosmos3&id={rid}")
    text = body.decode()
    assert r.status == 200 and r.getheader("Cache-Control") == "no-store" and ACCOUNT not in text
    assert "world_to_frame0" not in json.dumps(json.loads(text)["results"]) and str(-(500.0 + WORLD_X)) not in text
    r, _ = request(server, "GET", f"/api/object?b=gpu&key={urllib.parse.quote(front['figures'][0]['key'])}")
    assert r.status == 200 and r.getheader("Cache-Control") == "no-store"
    # the captions are named, not filled
    auto, mv = page["next"]
    assert auto["stage"] == "cosmos3-auto" and auto["params"] == {"WSM_RUN": rid}
    (ask,) = auto["named"]
    assert ask["key"] == "CAPTIONS_S3" and all(c in ask["why"] for c in C3_CAMS) and "datasets/" in ask["why"]
    assert mv["stage"] == "transfer-mv" and mv["params"] == {
        "MV_CONTROL": "s3",
        "MV_CONTROL_S3": f"s3://gpu-bucket/{base}controls/wsm3/",
        "CLIP_ID": C3_CLIP,
        "NCORE_START_S": "0",
        "MV_VIEWS": "front_wide,rear",
    }
    doc = json.loads(fake.s3["gpu"].objects[base + "run.json"])
    for n in (auto, mv):  # the same checks the target's Validate and bin/run-gpu.sh make, with the captions set
        p = ui.stages.validate_params(
            n["stage"], {**n["params"], **({"CAPTIONS_S3": "s3://gpu-bucket/datasets/c/"} if n is auto else {})}
        )
        ui.stages.check_locations(n["stage"], p, "gpu-bucket")
    assert ui.stages.wsm_run_errors(doc) == [] and ui.stages.wsm_control_errors(mv["params"], doc) == []
    # no WSM 3 controls: no multiview hand-off
    rid2 = ulid_run(203, -3)
    cosmos3_wsm_run(fake, tmp_path, rid2, wsm_v3=False, frames={C3_CAMS[1]: 290})
    page = ui.App(fake).run("cosmos3", rid2)
    # no summary.json: the page says it stopped, not "yet"
    res = page["results"]
    assert page["info"]["status"] == "FAILED" and res["status"] == {
        "kind": "failed",
        "word": "Stopped before the controls",
    }
    assert any("stopped at summary.json: the controls are incomplete" in n for n in res["notes"]) and page["next"] == []
    # another tool's summary.json with ok false
    cosmos3_wsm_run(fake, tmp_path, rid2, wsm_v3=False, frames={C3_CAMS[1]: 290}, other_tool=True)
    page = ui.App(fake).run("cosmos3", rid2)
    res = page["results"]
    assert page["info"]["status"] == "FAILED" and res["status"] == {"kind": "negative", "word": "Controls incomplete"}
    rear = res["items"][1]
    assert (
        rear["status"] == {"kind": "caution", "word": "Check the controls"}
        and rear["note"] == "WSM 4: frames 290 (expected 297)"
    )
    assert "Control shape" not in {f[0] for f in res["facts"]} and page["next"] == []
    # the map did not line up: only map-alignment.json and the review frames
    rid3 = ulid_run(200, 0)
    cosmos3_wsm_run(fake, tmp_path, rid3, drift_m=0.73)
    res = ui.App(fake).run("cosmos3", rid3)["results"]
    assert res["status"] == {"kind": "negative", "word": "The map does not line up"}
    (amap,) = res["blocks"]
    assert amap["status"]["kind"] == "negative" and amap["items"][0]["status"] == {
        "kind": "negative",
        "word": "Over 0.5 m",
    }
    assert amap["warnings"][0].startswith("the two ego trajectories differ by up to 0.73 m")  # the step's own words
    assert [len(i["figures"]) for i in res["items"]] == [3, 3] and all(not i["files"] for i in res["items"])
    # validate_clip refused the RDS-HQ: its problems are the warnings
    rid4 = ulid_run(201, -1)
    cosmos3_wsm_run(fake, tmp_path, rid4, valid=False)
    res = ui.App(fake).run("cosmos3", rid4)["results"]
    assert res["status"] == {"kind": "negative", "word": "RDS-HQ validation did not pass"}
    assert res["blocks"][1]["status"] == {"kind": "negative", "word": "Did not pass"} and res["blocks"][1][
        "warnings"
    ] == ["validate_clip: 3d_lanelines label 3 has 1 vertex"]


def test_cosmos3_wsm_map_alignment_of_a_scenario_names_its_road_not_a_usdz():
    """Route b writes {"ok": true, "source": "scenario"} after its round trip: no USDZ row, no Not measured lamp."""
    anchor = {"source": "clipgt/egomotion_estimate.parquet", "max_m": 0.5}
    anchor |= {"anchor_residual_m": {"max": 0.0, "mean": 0.0}, "identity_residual_m": {"max": 0.0, "mean": 0.0}}
    ma = {"ok": True, "source": "scenario"}
    for v, rows in (({"map_anchor": anchor}, ["Map egomotion (validation.json)"]), ({}, [])):
        b = ui_results_cosmos._map_block(ma, v)
        assert b["status"] == {"kind": "ok", "word": "Lines up"}
        assert [i["name"] for i in b["items"]] == ["Round trip (roundtrip.json)", *rows]
        assert "map.xodr" in dict(b["facts"])["Map"] and "roundtrip.json" in b["about"][0]


def test_cosmos3_wsm_map_alignment_of_your_own_sequence_shows_its_map_fit_not_a_usdz():
    """NCORE_S3 + SCENE_MAP has no USDZ: the row is sequence_rds_hq.py's map fit."""
    fit = {"frames": 297, "off_lane_frames": 0, "driving_lanes": 4, "max_height_gap_m": 0.12}
    b = ui_results_cosmos._map_block({"ok": True, "source": "sequence", "map_fit": fit}, {})
    assert b["status"] == {"kind": "ok", "word": "Lines up"}
    assert [(i["name"], i["status"]["word"]) for i in b["items"]] == [("Map fit (map-alignment.json)", "Passed")]
    assert dict(b["facts"])["Frames on the lanes"] == "297 of 297" and "--scene-map" in dict(b["facts"])["Map"]
    assert "not anchored" in b["about"][0]
    # the egomotion row's limit is not the fit's height limit, so its label says whose it is
    b = ui_results_cosmos._map_block({"ok": True, "source": "sequence", "map_fit": fit}, {"map_anchor": {"max_m": 0.5}})
    assert dict(b["facts"])["Egomotion limit"] == "0.5 m" and "Limit" not in dict(b["facts"])
    # a stop before the fit is no misfit
    early = {"ok": False, "source": "sequence", "error": "--start 4000: 0 to 3600 seconds"}
    b = ui_results_cosmos._map_block(early, {})
    # the warning says what to change: the same values would stop it again
    assert b["status"] == {"kind": "failed", "word": "Stopped"} and b["warnings"] == [
        early["error"],
        "Change what it names: --ncore-start-s (a window inside the sequence, with the ego's poses), --ncore-s3 or "
        "--scene-map",
    ]
    assert not ui_results_cosmos._map_misfit(early) and ui_results_cosmos._map_misfit({"ok": False})
    # the runner's env keys read as `launch cosmos3-wsm` flags
    off = {"ok": False, "source": "sequence", "error": "on no driving lane in 40 of 297 frames (a later NCORE_START_S)"}
    b = ui_results_cosmos._map_block({**off, "map_fit": {"frames": 297, "off_lane_frames": 40}}, {})
    assert b["status"]["word"] == "Does not line up"
    assert b["items"][0]["status"]["word"] == "Off the lanes in 40 of 297 frames"
    assert b["warnings"] == [
        "on no driving lane in 40 of 297 frames (a later --ncore-start-s)",
        "Change --scene-map (the drive's own map, in the sequence's world frame) or --ncore-start-s (a window where "
        "the map has lanes)",
    ]
    assert dict(b["facts"])["Frames on the lanes"] == "257 of 297"
    high = {"frames": 297, "off_lane_frames": 0, "max_height_gap_m": -3.5}
    b = ui_results_cosmos._map_block({**off, "map_fit": high}, {})
    assert b["items"][0]["status"] == {"kind": "negative", "word": "3.5 m from the road"}
    assert b["warnings"][1] == "Change --scene-map: the drive's own map, with an elevation that follows the drive"


def test_cosmos3_transfer_auto_results_show_views_face_blur_lidar_and_hand_the_points_to_autolabel(
    server, fake, tmp_path
):
    wsm = ulid_run(202, -2)
    cosmos3_wsm_run(fake, tmp_path, wsm)
    rid = ulid_run(208, -3)
    summary = cosmos3_auto_run(fake, tmp_path, rid, wsm, ["night_rain", "fog_morning"])
    assert summary["mode"] == "auto" and summary["guardrails"]["video_guardrail_by"] == "runner"
    page = ui.App(fake).run("cosmos3", rid)
    res = page["results"]
    base = f"{c3(rid)}"
    # no quality gate: made, not checked, so a neutral mark
    assert page["info"]["status"] == "SUCCEEDED"
    assert res["status"] == {"kind": "idle", "word": "2 presets, no quality gate"}
    facts = {f[0]: f for f in res["facts"]}
    assert facts["WSM controls"] == ["WSM controls", wsm, {"b": "gpu", "dir": "cosmos3", "run_id": wsm}]
    # no flag in the LiDAR line
    assert facts["Views"][1:] == ["2: Front wide, Rear tele", {"title": "front_wide, rear"}]
    assert facts["LiDAR"][1].startswith("Generated with the cameras") and "--" not in facts["LiDAR"][1]
    # with LiDAR the runner blurs every view
    assert facts["Video guardrail by"][1] == ui.GUARD_BY_WORDS["runner"]
    assert facts["Quality gate"][1] == "Off: " + ui.QG_REASON_WORDS["multiview"]
    assert res["columns"] == ["Preset", "Text check", "Face blur", "Views", "LiDAR"]
    night = res["items"][0]
    assert night["cells"] == [
        {"kind": "ok", "word": "Passed"},
        {"kind": "ok", "word": "Blurred"},
        {"kind": "ok", "word": "2 views"},
        {"kind": "ok", "word": "99 sweeps"},
    ]
    assert [(f["key"], f["button"]) for f in night["files"]] == [
        (base + f"outputs/night_rain/{C3_CLIP}_night_rain_{c}.mp4", v)
        for c, v in zip(C3_CAMS, ("Front wide", "Rear tele"))
    ]
    # Use in: the points folder of each preset is `launch autolabel`'s POINTS_S3
    assert [(n["label"], n["stage"], n["params"]) for n in page["next"]] == [
        (
            f"Auto-label the {p} points",
            "autolabel",
            {"POINTS_S3": f"s3://gpu-bucket/{base}outputs/{p}/{C3_CLIP}_{p}_points/"},
        )
        for p in ("night_rain", "fog_morning")
    ]
    for n in page["next"]:
        ui.stages.check_locations("autolabel", ui.stages.validate_params("autolabel", n["params"]), "gpu-bucket")
        assert ui.stages.cosmos3_points_run(n["params"]["POINTS_S3"], "gpu-bucket") == rid
    r, body = request(server, "GET", f"/api/run?b=gpu&dir=cosmos3&id={rid}")
    assert r.status == 200 and r.getheader("Cache-Control") == "no-store" and ACCOUNT not in body.decode()
    # face blur blocked a preset
    rid2 = ulid_run(212, -2)
    cosmos3_auto_run(
        fake,
        tmp_path,
        rid2,
        wsm,
        ["night_rain", "snow_dusk"],
        blur={"snow_dusk": "blocked"},
        points={"night_rain": {"error": "points: ValueError"}},
    )
    page = ui.App(fake).run("cosmos3", rid2)
    res = page["results"]
    assert page["info"]["status"] == "FAILED" and res["status"] == {"kind": "failed", "word": "2 of 2 failed"}
    night, snow = res["items"]
    assert night["cells"][3] == {"kind": "caution", "word": "No points"} and night["note"] == "points: ValueError"
    assert snow["cells"][1:] == [
        {"kind": "caution", "word": "Blocked"},
        {"kind": "caution", "word": "0 of 2 views"},
        {"kind": "caution", "word": "No points"},
    ]
    assert snow["note"] == "runner face blur: blocked; points: not converted" and snow["files"] == []
    assert page["next"] == []
    # without LiDAR
    rid3 = ulid_run(213, -3)
    cosmos3_auto_run(fake, tmp_path, rid3, wsm, ["clear_day"], lidar=False, frames={C3_CAMS[1]: 120})
    page = ui.App(fake).run("cosmos3", rid3)
    res = page["results"]
    assert res["columns"] == ["Preset", "Text check", "Views"] and page["next"] == []
    assert res["items"][0]["cells"][1] == {"kind": "caution", "word": "1 of 2 views"}
    assert res["items"][0]["note"] == "Rear tele: frames 120 (expected 297)"
    assert {f[0]: f[1] for f in res["facts"]}["Video guardrail by"] == ui.GUARD_BY_WORDS["framework"]
    # route b: AlpaSim builds the scene of a scenario run
    rid4, scn = ulid_run(230, -3), ulid_run(231, -4)
    cosmos3_auto_run(fake, tmp_path, rid4, wsm, ["clear_day"], lidar=False, scenario=scn)
    page = ui.App(fake).run("cosmos3", rid4)
    assert [f["key"] for f in page["results"]["items"][0]["files"]] == [
        f"{c3(rid4)}outputs/clear_day/{C3_SCENARIO_CLIP}_clear_day_{c}.mp4" for c in C3_CAMS
    ]
    (drive,) = page["next"]
    assert (drive["label"], drive["stage"], drive["params"]) == (
        "Drive it in AlpaSim",
        "alpasim",
        {"TRANSFER_AUTO_RUN": rid4, "DRIVER": "alpamayo2_edge_1cam"},
    )
    ui.stages.validate_params("alpasim", drive["params"])


def test_a_transfer_auto_view_plays_beside_the_wsm_control_of_its_camera(fake, tmp_path):
    """Only a control in the folder of params.wsm_run: another run's is refused."""
    wsm, other, rid = ulid_run(246, -2), ulid_run(247, -2), ulid_run(248, -3)
    cosmos3_wsm_run(fake, tmp_path, wsm)
    cosmos3_auto_run(fake, tmp_path, rid, wsm, ["night_rain"])
    g, ctl = fake.s3["gpu"].objects, lambda run, c: f"{c3(run)}controls/wsm4/{c}.mp4"
    doc = json.loads(g[c3(rid) + "run.json"])
    # front_wide's control of the WSM run, rear's of another run
    doc["inputs"][0]["objects"] = [{"key": ctl(wsm, C3_CAMS[0])}, {"key": ctl(other, C3_CAMS[1])}]
    g[c3(rid) + "run.json"] = json.dumps(doc).encode()
    front, rear = ui.App(fake).run("cosmos3", rid)["results"]["items"][0]["files"]
    assert front["input"] == {"b": "gpu", "key": ctl(wsm, C3_CAMS[0]), "label": "WSM control"}
    assert "input" not in rear


C3X = load_module("cosmos3_transfer_map_ui", ROOT / "scripts/cosmos3/transfer_map.py")


def test_a_cosmos3_transfer_row_says_what_its_gate_accepted():
    # the gate's counts when it ran, else the videos written
    gated = {
        "quality_gate": {"status": "ok"},
        "samples": [{"ok": True, "verdict": "accept"}, {"ok": True, "verdict": "reject"}],
    }
    assert ui.line_cosmos3_transfer(gated) == {
        "kind": "caution",
        "word": "Some rejected",
        "text": "1 accepted, 1 rejected",
    }
    assert ui.line_cosmos3_transfer({"samples": [{"ok": True}, {"ok": False}]})["word"] == "1 of 2 written"


def test_cosmos3_transfer_results_play_each_blurred_video_and_say_the_runner_applies_the_guardrails(fake, tmp_path):
    """A video that face blur blocked is not uploaded: no Play, and the run fails."""
    rid = ulid_run(214, -4)
    rows = [(f"s3://gpu-bucket/clips/d1/{v}/clip_000.mp4", f"d1_{v}_clip_000", "real2real_night") for v in "abc"]
    work, base = tmp_path / rid, f"{c3(rid)}"
    out, gate = work / "outputs", work / "gate"
    for d in (out / "real2real_night", gate):
        d.mkdir(parents=True)
    shape = {"width": 1280, "height": 720, "fps": 30.0, "frames": 300}
    docs = {
        "manifest.tsv": "".join("\t".join(r) + "\n" for r in rows),
        "collect.json": {f"d1_{v}_clip_000_real2real_night": shape for v in "ac"},
        "text-pass.json": {"real2real_night": "pass"},
        "blur-pass.json": {
            "d1_a_clip_000_real2real_night": "pass",
            "d1_b_clip_000_real2real_night": "blocked",
            "d1_c_clip_000_real2real_night": "pass",
        },
        "shapes.json": {f"d1_{v}_clip_000": {"frames": 300, "fps": 30.0} for v in "abc"},
    }
    for k, v in docs.items():
        (work / k).write_text(v if isinstance(v, str) else json.dumps(v))
    # as run_cosmos3.sh qg_integrity does
    black = {**VI_OK, "broken": ["video: black"], "views": {"video": {"class": "broken", "reason": "black"}}}
    for v, vi in (("a", VI_OK), ("c", black)):
        name = f"d1_{v}_clip_000_real2real_night"
        (out / "real2real_night" / f"{name}.mp4").write_bytes(b"mp4")
        (gate / "scores/real2real_night").mkdir(parents=True, exist_ok=True)
        (gate / "scores/real2real_night" / f"{name}.json").write_text(json.dumps({"checks": {"view_integrity": vi}}))
    assert (
        QG.main(
            [
                "decide",
                "--stage",
                "cosmos3-transfer",
                "--gate",
                str(gate),
                "--manifest",
                str(work / "manifest.tsv"),
                "--outputs",
                str(out),
            ]
        )
        == 0
    )
    a = type(
        "A",
        (),
        {
            "run_id": rid,
            "s3": f"s3://gpu-bucket/{base}",
            "outputs": str(out),
            "gate": str(gate),
            "coverage": C3P.COVERAGE_AT_PIN,
            "upload_ok": "1",
            **{k.replace("-", "_").split(".")[0]: str(work / k) for k in docs},
        },
    )
    g = fake.s3["gpu"].objects
    g[base + "summary.json"] = json.dumps(C3X.summary(a)).encode()
    g[base + "run.json"] = _c3_run_json(
        rid, "transfer", {"presets": "real2real_night", "input": "clips", "video_guardrail_by": "runner"}, "FAILED"
    )
    _put_tree(fake, base, out, "outputs/")
    _put_tree(fake, base, gate / "rejected", "rejected/")
    res = ui.App(fake).run("cosmos3", rid)["results"]
    assert res["status"] == {"kind": "caution", "word": "1 of 3 failed, 1 accepted, 1 rejected"}
    assert res["columns"] == ["Clip", "Preset", "Text check", "Face blur", "Verdict", "Video"]
    played, blocked, rejected = res["items"]
    assert played["cells"][2:] == [
        {"kind": "ok", "word": "Blurred"},
        {"kind": "ok", "word": "Accept"},
        "300 frames, 1280 × 720 at 30 fps, aligned with the input",
    ]
    assert [f["key"] for f in played["files"]] == [base + "outputs/real2real_night/d1_a_clip_000_real2real_night.mp4"]
    assert blocked["cells"][2:4] == [{"kind": "caution", "word": "Blocked"}, {"kind": "idle", "word": "Not gated"}]
    assert blocked["files"] == []
    assert rejected["cells"][3] == {"kind": "negative", "word": "Reject"}
    assert [(f["key"], f["label"]) for f in rejected["files"]] == [
        (base + "rejected/real2real_night/d1_c_clip_000_real2real_night.mp4", "rejected transfer video")
    ]
    facts = {f[0]: f[1] for f in res["facts"]}
    assert facts["Model"].startswith("Cosmos 3 (Nano)")
    assert (
        facts["Guardrails"] == ui.TRANSFER_COVERAGE_WORDS and facts["Video guardrail by"] == ui.TRANSFER_GUARD_BY_WORDS
    )
    # NCORE_OUT=1: a failed sequence fails the run even when every video passed
    rid = ulid_run(215, 0)
    base = f"{c3(rid)}"
    g[base + "summary.json"] = json.dumps(
        {
            "mode": "transfer",
            "samples": [{"clip_id": "s", "preset": "rain", "ok": True}],
            "guardrails": {"coverage": C3P.COVERAGE_AT_PIN},
        }
    ).encode()
    g[base + "run.json"] = _c3_run_json(rid, "transfer", {"ncore_out": "1"}, "FAILED")
    why = "timeline:camera_front_wide_120fov frames 0 and 1 are the same source frame (the camera is slower than the 30.0 fps timeline)"
    for p, v, extra in (
        ("rain", "PASS", {"sequence_id": "seq_rain"}),
        ("fog", "FAIL", {"reasons": [why, "frames:300"]}),
    ):
        g[base + f"ncore/{p}/s_{p}/checks.json"] = json.dumps({"verdict": v, "reasons": [], **extra}).encode()
        g[base + f"ncore/{p}/s_{p}.log"] = b"log"
    res = ui.App(fake).run("cosmos3", rid)["results"]
    block = next(b for b in res["blocks"] if b["title"] == "NCore sequences (NCORE_OUT=1)")
    assert res["status"] == {"kind": "negative", "word": "1 of 2 sequences did not pass"}
    fog, rain = block["items"]
    assert (
        fog["status"] == {"kind": "negative", "word": "Did not pass"}
        and fog["note"] == why + " (+1 more in checks.json)"
    )
    assert [f["key"] for f in fog["files"]] == [base + "ncore/fog/s_fog/checks.json", base + "ncore/fog/s_fog.log"]
    assert rain["status"] == {"kind": "ok", "word": "Passed"} and rain["cells"] == ["seq_rain"]
    # a Cosmos 3 run's folder is cosmos3/<run-id>, not transfer/<run-id>
    assert block["commands"] == [f"{CLI} data sync-ncore cosmos3/{rid} --region {fake.region}"]


def test_cosmos3_results_show_the_negative_prompt_source_its_dropped_sentences_and_text(fake, tmp_path):
    """The text each request carried (meta/requests.jsonl) shows once per distinct text."""
    g = fake.s3["gpu"].objects
    neg = lambda res: next(b for b in res["blocks"] if b["title"] == "Negative prompt")  # noqa: E731
    cells = lambda b: {i["name"]: i["cells"] for i in b["items"]}  # noqa: E731
    # `launch cosmos3` with NVIDIA's text: the requests carry none, so the framework applies its default
    rid = ulid_run(205, 0)
    cosmos3_predict_run(fake, tmp_path, rid, ["cut_in", "hard_brake"], negative="nvidia")
    res = ui.App(fake).run("cosmos3", rid)["results"]
    assert not any(C3P.PREDICT_NEGATIVE_KEY in json.loads(x) for x in g[f"{c3(rid)}meta/requests.jsonl"].splitlines())
    assert facts_of(res)["Negative prompt"] == ui.NEGATIVE_WORDS[("nvidia", "predict")]
    assert neg(res)["status"] == {"kind": "ok", "word": "NVIDIA's"} and not neg(res)["notes"]
    assert cells(neg(res)) == {
        "cut_in": ["None", "The framework's default"],
        "hard_brake": ["None", "The framework's default"],
    }
    assert [b["title"] for b in res["blocks"]] == ["Negative prompt", "Evidence and logs"]
    # NEGATIVE_PROMPT_S3. A preset blocked by the pre-check has none
    text = "Warped lanes. Café signs melt."
    rid = ulid_run(206, -1)
    cosmos3_predict_run(
        fake, tmp_path, rid, ["cut_in", "hard_brake"], text_pass={"hard_brake": "blocked"}, negative=text
    )
    res = ui.App(fake).run("cosmos3", rid)["results"]
    sha = json.loads(g[f"{c3(rid)}run.json"])["params"]["negative_prompt_sha256"]
    (fact,) = [f for f in res["facts"] if f[0] == "Negative prompt"]
    assert fact[1] == f"{ui.NEGATIVE_WORDS[('override', 'predict')]}: {C3_NEG_URI}, sha256 {sha[:12]}…, version v-0042"
    assert fact[2] == {"copy": sha} and neg(res)["status"] == {"kind": "idle", "word": "Override"}
    assert cells(neg(res)) == {
        "cut_in": ["Not used", f"{len(text)} characters"],
        "hard_brake": ["Not used", "Not generated"],
    }
    assert neg(res)["notes"] == [f"Text for cut_in: {text}"]
    # cosmos3-auto with NVIDIA's text: night_rain drops its clause
    rid = ulid_run(209, -4)
    cosmos3_auto_run(
        fake, tmp_path, rid, ulid_run(202, -2), ["night_rain", "clear_day"], lidar=False, negative="nvidia"
    )
    res = ui.App(fake).run("cosmos3", rid)["results"]
    plan = C3P.negative_doc(
        "auto",
        str(ROOT / "scripts/cosmos3_presets/auto"),
        ["night_rain", "clear_day"],
        C3_NEG_IFACE,
        str(tmp_path / rid / "co"),
    )
    (clause,) = plan["dropped"]["night_rain"]
    assert facts_of(res)["Negative prompt"] == ui.NEGATIVE_WORDS[("nvidia", "auto")]
    b = neg(res)
    assert cells(b) == {
        "night_rain": ["1 sentence", f"{len(plan['texts']['night_rain']):,} characters"],
        "clear_day": ["None", f"{len(plan['texts']['clear_day']):,} characters"],
    }
    assert b["items"][0]["note"] == clause and clause not in plan["texts"]["night_rain"]
    assert b["notes"] == [
        f"Text for night_rain: {plan['texts']['night_rain']}",
        f"Text for clear_day: {plan['texts']['clear_day']}",
    ]
    # no requests file, or not JSON lines: the source stays
    del g[f"{c3(rid)}meta/requests.jsonl"]
    assert cells(neg(ui.App(fake).run("cosmos3", rid)["results"]))["clear_day"] == ["None", "Not in the run folder"]
    g[f"{c3(rid)}meta/requests.jsonl"] = b'{"name": "x"}\n{no\n'
    b = neg(ui.App(fake).run("cosmos3", rid)["results"])
    assert (
        cells(b)["night_rain"] == ["1 sentence", "Not readable"] and "meta/requests.jsonl is not JSON" in b["notes"][0]
    )
    # a run without the record shows neither
    rid = ulid_run(207, -2)
    cosmos3_predict_run(fake, tmp_path, rid, ["cut_in"])
    res = ui.App(fake).run("cosmos3", rid)["results"]
    assert "Negative prompt" not in facts_of(res) and "Negative prompt" not in [x["title"] for x in res["blocks"]]


def test_use_in_takes_folders_fixed_values_and_named_keys_only_through_the_target_s_checks():
    W1 = ulid_run(310, 0)
    doc = {
        "status": "SUCCEEDED",
        "params": {"mode": "wsm", "clip_id": C3_CLIP, "ncore_start_s": "0", "views": "rear", "wsm_v3": "1"},
    }
    names = {"controls/wsm3/camera_rear_tele_30fov.mp4", "controls/wsm4/camera_rear_tele_30fov.mp4"}
    mv = {
        "label": "x",
        "stage": "transfer-mv",
        "keys": {
            "MV_CONTROL": "value:s3",
            "MV_CONTROL_S3": "dir:controls/wsm3/",
            "CLIP_ID": "param:clip_id",
            "MV_VIEWS": "param:views",
        },
    }
    (row,) = ui.handoffs("cosmos3", W1, doc, names, "gpu-bucket", prefix=c3(W1), entries=[mv])
    assert row["params"]["MV_CONTROL_S3"] == f"s3://gpu-bucket/{c3(W1)}controls/wsm3/"
    # an empty folder, a folder that climbs out, a value the target refuses
    for keys in (
        {"MV_CONTROL_S3": "dir:controls/wsm9/"},
        {"MV_CONTROL_S3": "dir:../w2/controls/wsm3/"},
        {"MV_CONTROL_S3": "dir:controls/wsm3"},
        {"MV_CONTROL": "value:lidar;x"},
    ):
        assert (
            ui.handoffs(
                "cosmos3", W1, doc, names, "gpu-bucket", prefix=c3(W1), entries=[{**mv, "keys": {**mv["keys"], **keys}}]
            )
            == []
        )
    # the target's Validate rules: another clip's controls, a run without WSM 3
    for change in ({"clip_id": "0" * 8 + C3_CLIP[8:]}, {"wsm_v3": "0"}):
        bad = {**doc, "params": {**doc["params"], **change}}
        if "clip_id" in change:  # the hand-off fills CLIP_ID from the run, so the rule holds. Break it on purpose
            assert (
                ui.handoffs(
                    "cosmos3",
                    W1,
                    bad,
                    names,
                    "gpu-bucket",
                    prefix=c3(W1),
                    entries=[{**mv, "keys": {**mv["keys"], "CLIP_ID": f"value:{C3_CLIP}"}}],
                )
                == []
            )
        else:
            assert ui.handoffs("cosmos3", W1, bad, names, "gpu-bucket", prefix=c3(W1), entries=[mv]) == []
    auto = {"label": "y", "stage": "cosmos3-auto", "keys": {"WSM_RUN": "run"}}
    assert (
        ui.handoffs("cosmos3", W1, doc, names, "gpu-bucket", prefix=c3(W1), entries=[auto]) == []
    )  # a clip's WSM run needs CAPTIONS_S3. A scenario's has its own text (route b)
    scenario = {"scenario_run": ulid_run(310, 1), "scenario_clip": "scenario-cut_in-0123456789ab", "clip_id": ""}
    scn = {**doc, "params": {**doc["params"], **scenario}}
    (row,) = ui.handoffs("cosmos3", W1, scn, names, "gpu-bucket", prefix=c3(W1), entries=[auto])
    assert row["params"] == {"WSM_RUN": W1} and row["named"] == []
    (row,) = ui.handoffs(
        "cosmos3", W1, doc, names, "gpu-bucket", prefix=c3(W1), entries=[{**auto, "ask": {"CAPTIONS_S3": "write it"}}]
    )
    assert row["params"] == {"WSM_RUN": W1} and row["named"] == [{"key": "CAPTIONS_S3", "why": "write it"}]
    # only a location key can stand in for a required one
    assert ui._stand_in("CAPTIONS_S3", "b") == "s3://b/datasets/x/" and ui._stand_in("WSM_RUN", "b") is None
    assert (
        ui.handoffs(
            "cosmos3",
            W1,
            {**doc, "params": {**doc["params"], "mode": "predict"}},
            names,
            "gpu-bucket",
            prefix=c3(W1),
            entries=[{**auto, "ask": {"CAPTIONS_S3": "write it"}}],
        )
        == []
    )  # WSM_RUN must be a WSM run


def test_a_negative_prompt_shows_its_masked_words():
    # the run uses the preset's text as it is, so the page masks each _RUDE word
    text = json.loads((ROOT / "scripts/transfer_presets/real2real_rain.json").read_text())["negative_prompt"]
    shown = ui._variant_out({"model": "m", "presets": [{"name": "rain", "negative": text}]})["presets"][0]["negative"]
    assert "bad crappy graphics" in text and "bad c****y graphics" in shown and "crappy" not in shown.lower()
    assert ui.polite("Crappy, not scrappy.") == "C****y, not scrappy." and ui.polite(None) is None


def test_a_transfer_variant_names_the_stage_s_model_not_the_helper_recorded_first():
    # the Transfer runner checks SigLIP against main on the Hub and records it first (hf-main-at-start)
    siglip = {"name": "google/siglip-so400m-patch14-384", "source": "hf-main-at-start"}
    doc = {"models": [siglip, {"name": "nvidia/Cosmos-Transfer2.5-2B", "source": "hf-pinned-by-transfer2.5"}]}
    assert ui._variant([], doc, ["rain"])["model"] == "nvidia/Cosmos-Transfer2.5-2B"
    # an s3:// checkpoint, longer than run_brief's model name, still names the model
    ckpt = "s3://" + "b" * 63 + "/runs/stage=alpamayo2edgesft/run_id=" + "0" * 26 + "/model/checkpoint-100/"
    assert ui.run_model({"models": [{"name": ckpt, "source": "s3"}]}) == ckpt


def test_a_cosmos3_variant_is_its_request_in_meta_requests_jsonl(fake, tmp_path):
    """Matched by the longest _<preset> suffix. A value that the request did not set stays None."""
    g = fake.s3["gpu"].objects
    rid, cid = ulid_run(216, 0), "d1_a_clip_000"
    base = c3(rid)
    night = {"name": "night", "prompt": "A night drive.", "edge": {"control_weight": 0.5}}
    r2r = {
        "name": "real2real_night",
        "prompt": "The checkout's text.",
        "negative_prompt": "Blurry.",
        "seed": 7,
        "edge": {"control_weight": 1.0},
    }
    reqs = [  # PROMPT_TEXT replaces the prompt, and NCORE_CONTROL=both adds the LiDAR depth
        C3X.request(r2r, f"{cid}_real2real_night", "/w/in.mp4", 30, 300, "both", f"/w/{cid}.lidar.mp4", "Wet road."),
        C3X.request(night, f"{cid}_night", "/w/in.mp4", 30, 300),
    ]
    assert set(ui.C3_HINTS) == set(C3X.HINTS.values())
    g[base + "meta/requests.jsonl"] = "".join(json.dumps(r) + "\n" for r in reqs).encode()
    presets = ["night", "real2real_night"]
    g[base + "summary.json"] = json.dumps(
        {
            "mode": "transfer",
            "presets": presets,
            "samples": [{"clip_id": cid, "preset": p, "ok": True} for p in presets],
        }
    ).encode()
    doc = json.loads(_c3_run_json(rid, "transfer", {"presets": ",".join(presets)}, "SUCCEEDED"))
    g[base + "run.json"] = json.dumps({**doc, "models": [{"name": "nvidia/Cosmos3-Nano"}]}).encode()
    v = ui.App(fake).run("cosmos3", rid)["results"]["variant"]
    assert v == {
        "model": "nvidia/Cosmos3-Nano",
        "presets": [
            {
                "name": "night",
                "prompt": "A night drive.",
                "negative": None,
                "controls": "edge 0.5 (input video); control guidance 1.5",
                "guidance": 3,
                "seed": None,
                "steps": C3X.NUM_STEPS,
            },
            {
                "name": "real2real_night",
                "prompt": "Wet road.",
                "negative": "Blurry.",
                "controls": "edge 1 (input video), depth 1 (LiDAR); control guidance 1.5",
                "guidance": 3,
                "seed": 7,
                "steps": C3X.NUM_STEPS,
            },
        ],
    }
    # a prediction has no control. Its negative prompt is the request's
    rid = ulid_run(217, -1)
    cosmos3_predict_run(fake, tmp_path, rid, ["cut_in"], negative="Warped lanes.")
    req = json.loads(g[f"{c3(rid)}meta/requests.jsonl"].splitlines()[0])
    assert ui.App(fake).run("cosmos3", rid)["results"]["variant"]["presets"] == [
        {
            "name": "cut_in",
            "prompt": req["prompt"],
            "negative": "Warped lanes.",
            "controls": "None: it continues the clip",
            "guidance": None,
            "seed": 1,
            "steps": None,
        }
    ]


def test_the_cosmos3_readers_read_the_fields_and_words_the_runner_writes():
    runner = (ROOT / "scripts/run_cosmos3.sh").read_text()
    plan = (ROOT / "scripts/cosmos3/plan.py").read_text()
    gp = (ROOT / "scripts/cosmos3/guardrail_pass.py").read_text()
    # one reader per mode of each stage that writes runs/cosmos3/ (run_stage's rule)
    modes = {v["fixed_env"]["MODE"] for v in ui.stages.STAGES.values() if v.get("runs") == "cosmos3"}
    xmode = load_module("c3_transfer_map_ui", ROOT / "scripts/cosmos3/transfer_map.py").MODE
    assert modes == set(C3P.MODES) | {"wsm", C3P.CAPTION_MODE, xmode} and all(
        ("cosmos3", m) in ui.RESULTS for m in modes
    )
    assert re.search(r'"pass" if check\(text, runner\) is True else "blocked"', gp) and '"error"' in gp
    assert set(ui.TEXT_PASS_LAMP) == {"pass", "blocked", "error", "not checked"} and '"not checked"' in plan
    assert set(ui.BLUR_LAMP) == {"pass", "blocked", "error", "not run"} and "'not run'" in plan
    assert (
        set(ui.COVERAGE_WORDS) == {C3P.COVERAGE_AT_PIN, C3P.COVERAGE_TEXT, C3P.COVERAGE_UNKNOWN, "none"}
        and "COVERAGE=none" in runner
    )
    assert set(ui.GUARD_BY_WORDS) == {"framework", "runner"} and "GUARD_BY=runner" in runner
    assert '"reason": "multiview"' in plan and set(ui.QG_REASON_WORDS) == {"multiview"}
    for name, _ in ui.COSMOS3_LOGS:
        assert name in runner or name.split("/", 1)[1] in runner, name
    n2r = (ROOT / "scripts/cosmos3/ncore_to_rds_hq.py").read_text()
    assert re.search(r'REVIEW_FRAMES = \{"first": 0, "mid": .+, "last": ', n2r)
    assert [k for k, _ in ui._REVIEW] == ["first", "mid", "last"] and 'f"{c}_{name}.jpg"' in n2r
    wc = (ROOT / "scripts/cosmos3/wsm_controls.py").read_text()
    for field in (
        '"ok"',
        '"clip"',
        '"start_s"',
        '"frames"',
        '"fps"',
        '"cameras"',
        '"classes"',
        '"objects"',
        '"validation"',
        '"controls"',
    ):
        assert field in wc.split("def cmd_summary", 1)[1], field
    assert ui.WCS.FRAMES == WSC.WSM_FRAMES and ui.WC_SHAPE == "297 frames, 1280 × 720 at 30 fps"
    rds = (ROOT / "scripts/cosmos3/rds_hq_write.py").read_text()
    for field in (
        '"problems"',
        '"tracks"',
        '"conversion"',
        '"map_anchor"',
        '"labels"',
        '"omitted"',
        '"defaulted"',
        '"absent"',
    ):
        assert field in rds, field
    scene = (ROOT / "scripts/cosmos3/wsm_scene.py").read_text()
    for field in ("anchor_residual_m", "identity_residual_m", '"max_m"', '"time_tol_us"', '"max"', '"mean"'):
        assert field in scene, field
    assert '"error": str(e)' in n2r and '"ok": rc == 0' in n2r
    for field in (
        '"text_pass"',
        '"views"',
        '"points"',
        '"lidar"',
        '"face_blur"',
        '"video_guardrail_by"',
        '"lidar_out"',
        '"clip_id"',
        '"cameras"',
    ):
        assert field in plan.split("def auto_summary", 1)[1], field
    assert '"sweeps"' in (ROOT / "scripts/cosmos3/lidar_points.py").read_text()
    # the points folder the hand-off offers is the one run-gpu.sh and stages.py take
    assert ui.stages.cosmos3_points_run(
        f"s3://b/{c3(ulid_run(300, 0))}outputs/night_rain/{C3_CLIP}_night_rain_points/", "b"
    )


def test_the_cosmos3_review_frames_are_listed_images_under_the_run_only():
    out = ui.finish_results(
        {
            "columns": ["Camera"],
            "thumbs": "Review frames",
            "items": [
                {
                    "name": "c",
                    "figures": [
                        "review/c_first.jpg",
                        "review/c_mid.mp4",
                        "review/../c.jpg",
                        "elsewhere.jpg",
                        "review/c_mid.jpg",
                        "review/c_last.jpg",
                        "review/c_x.jpg",
                    ],
                }
            ],
        },
        "gpu",
        run_key("cosmos3", ru("w")),
        {"review/c_first.jpg", "review/c_mid.mp4", "review/c_mid.jpg", "review/c_last.jpg", "review/c_x.jpg"},
        [],
    )
    assert [f["key"] for f in out["items"][0]["figures"]] == [
        run_key("cosmos3", ru("w"), f"review/c_{k}.jpg") for k in ("first", "mid", "last")
    ]
    assert out["thumbs"] == "Review frames"
    assert "thumbs" not in ui.finish_results({"thumbs": "x", "items": [{"name": "c"}]}, "gpu", "p/", set(), [])


# --- Export to TensorRT Edge-LLM (`launch alpamayo-export`): export.json, accuracy/summary.json, the engines ---------------
EXC = load_module("export_check_ui", ROOT / "scripts/alpamayo_export/export_check.py")
ACX = load_module("accuracy_ui", ROOT / "scripts/alpamayo_export/accuracy.py")
AX_RUNNER = (ROOT / "scripts/run_alpamayo_export.sh").read_text()
AX_LICENCE = re.search(r'^LICENCE_NOTE="([^"]+)"', AX_RUNNER, re.M).group(1)
AX_EDGE = script_default("scripts/run_alpamayo_export.sh", "EDGE_LLM_REF")
AX_R1_REV = "8a2c41f0e9d3b6c7a5f4e3d2c1b0a9f8e7d6c5b4"  # pragma: allowlist secret  a made-up revision


def ax(suffix: str) -> str:
    """A test run ID by its two hex digits."""
    return ulid_run(0x1000 + int(suffix, 16), 0)


AX_TD = load_module("tree_digest_ui", ROOT / "scripts/alpamayo_export/tree_digest.py")
AX_ALPASIM = script_default("scripts/run_alpamayo_export.sh", "ALPASIM_REF")
AX_QWEN = script_default("scripts/run_alpamayo_export.sh", "QWEN3_VL_REV")
AX_BUILD_OPTS = {
    p: re.search(rf"^{p.upper()}_BUILD_OPTS=\(([^)]*)\)$", AX_RUNNER, re.M).group(1).split()
    for p in ("llm", "visual", "action")
}
AX_WHEEL = "pai_alpamayo_edge-0.11.1-py3-none-any.whl"


def _onnx_inventory(path):
    """Stands in for export_check.onnx_inventory: onnx is only in the exporter's venv."""
    part = pathlib.Path(path).parent.name
    plugins = {"llm": ["AttentionPlugin", "Int4GemmPlugin"], "visual": ["ViTAttentionPlugin"]}.get(part, [])
    return {
        "ir_version": 10,
        "opsets": {"ai.onnx": 17, **({"trt_edgellm": 1} if plugins else {})},
        "ops": {"ai.onnx": ["Add", "MatMul", "Softmax"], **({"trt_edgellm": plugins} if plugins else {})},
        "external_data": ["model.onnx.data"] if part == "llm" else [],
        "inputs": [],
        "outputs": [],
    }


EXC.onnx_inventory = _onnx_inventory


def _ax_path(dx):
    """64 steps along x, drifting linearly to dx metres at 6.4 s (FDE = dx)."""
    return [[k * 0.5 + dx * k / 64, 0.0] for k in range(1, 65)]


def _ax_native(work, native, seed):
    """The runner's native steps after the onnx/ upload, with a stand-in wheel. native: True or a build error.
    → (wheel sha256 or None, engines dir, runtime dir) (D5, D7)"""
    eng, rt = work / "engines/sm120", work / "runtime"
    trees = {"engines/sm120": None, "runtime": None}
    if native is True:
        for p in EXC.PARTS:
            (eng / p).mkdir(parents=True)
            (eng / p / "rank0.engine").write_bytes(p.encode() * 1024)
        (eng / "visual/config.json").write_text("{}")
        for f, body in (
            ("bin/pai_action_loop", b"\x7fELF loop"),
            ("lib/libnvinfer.so.10", b"\x7fELF trt" * 64),
            ("MANIFEST.json", json.dumps({"schema": "physical-ai/alpamayo-runtime", "v": 1}).encode()),
        ):
            (rt / f).parent.mkdir(parents=True, exist_ok=True)
            (rt / f).write_bytes(body)
        trees = {"engines/sm120": AX_TD.write(str(eng)), "runtime": AX_TD.write(str(rt))}
    meta = {
        "engine_build": AX_BUILD_OPTS,
        "x86": {
            "cuda": pins.EDGE_LLM_CUDA,
            "cuda_apt": pins.EDGE_LLM_CUDA_APT,
            "curand_apt": pins.EDGE_LLM_CURAND_APT,
            "tensorrt": pins.EDGE_LLM_TENSORRT,
            "tensorrt_apt": pins.EDGE_LLM_TENSORRT_APT,
            "sm": 120,
            "cmake": ["-DCMAKE_BUILD_TYPE=Release"],
            "targets": ["pai_action_loop"],
            "cute_dsl": {"artifact": pins.EDGE_LLM_CUTE_DSL[0], "sha256": "0e" * 32, "groups": ["fmha"]},
        },
        "trees": trees,
        "native": {"status": "built" if native is True else "failed", "error": None if native is True else native},
    }
    assert EXC.main(["extend", "--export", str(work / "export.json"), "--meta", json.dumps(meta)]) == 0
    (work / "native.log").write_text("-- Build files have been written\n")
    if native is not True:
        return None, eng, rt
    (work / "engines.log").write_text("[llm_build] engine written\n")
    spec, err = EXC.action_space({"action_space_cfg": {"_target_": EXC.ACTION_SPACE_TARGET, "n_waypoints": 64}})
    assert not err
    plugin = {
        "action_space": spec,
        "alpasim_ref": AX_ALPASIM,
        "loop": {"noise_seed": seed, "binary": "bin/pai_action_loop", "llm_engine": "llm"},
    }
    assert EXC.main(["extend", "--export", str(work / "export.json"), "--meta", json.dumps(plugin)]) == 0
    (work / "plugin").mkdir()
    (work / "plugin" / AX_WHEEL).write_bytes(b"PK\x03\x04" + (work / "export.json").read_bytes())
    import hashlib

    return hashlib.sha256((work / "plugin" / AX_WHEEL).read_bytes()).hexdigest(), eng, rt


def alpamayo_export_run(
    fake,
    tmp,
    rid,
    *,
    fail_line=None,
    clips=(),
    failed_clips=(),
    drop=None,
    checkpoint=None,
    native=True,
    write_plugin=False,
    started="2026-10-31T10:00:00Z",
):
    """A `launch alpamayo-export` run from the runner's own steps. A failed check uploads only export.json and
    export.log. drop leaves one onnx/ file out. write_plugin uploads runtime/ and the wheel once the exported side
    measured."""
    work = pathlib.Path(tmp) / rid
    onnx = work / "onnx"
    for p in EXC.PARTS:
        (onnx / p).mkdir(parents=True)
        (onnx / p / "model.onnx").write_bytes(b"\x08\x0a" * 512)
    (onnx / "llm/model.onnx.data").write_bytes(b"\0" * 8192)
    (onnx / "llm/tokenizer.json").write_text(
        json.dumps({"model": {"vocab": {"a": 0}}, "added_tokens": [{"id": 155713}]})
    )
    vision = {"vision_config": {"depth": 27, "hidden_size": 1152}}
    (onnx / "visual/config.json").write_text(json.dumps(vision))
    (onnx / "visual/preprocessor_config.json").write_text("{}")
    (work / "export.log").write_text(
        "[Visual] Neither preprocessor_config.json nor processor_config.json\n"
        + (f"{fail_line}\n" if fail_line else "")
    )
    (work / "export.time").write_text("\tMaximum resident set size (kbytes): 43123456\n")
    (work / "ckpt.json").write_text(json.dumps({"vocab_size": 155714}))
    (work / "base.json").write_text(json.dumps(vision))
    meta = {
        "edge_llm": {"version": "0.11.1", "commit": AX_EDGE},
        "checkpoint": {
            "source": "s3" if checkpoint else "hf",
            "uri": checkpoint or "nvidia/Alpamayo-R1-10B",
            "revision": None if checkpoint else AX_R1_REV,
            "sha256": "ab" * 32,
        },
        "base_model": {"repo": "Qwen/Qwen3-VL-8B-Instruct", "revision": AX_QWEN},
        "licence_note": AX_LICENCE,
    }
    rc = EXC.main(
        [
            "check",
            "--onnx",
            str(onnx),
            "--log",
            str(work / "export.log"),
            "--time",
            str(work / "export.time"),
            "--checkpoint-config",
            str(work / "ckpt.json"),
            "--base-config",
            str(work / "base.json"),
            "--options",
            "--max-kv-cache-capacity 4096",
            "--meta",
            json.dumps(meta),
            "--out",
            str(work / "export.json"),
        ]
    )
    g, base, s3 = (
        fake.s3["gpu"].objects,
        f"{run_key('alpamayo-export', rid)}",
        f"s3://gpu-bucket/{run_key('alpamayo-export', rid)[:-1]}",
    )
    g[base + "export.json"] = (work / "export.json").read_bytes()
    g[base + "export.log"] = (work / "export.log").read_bytes()
    params = {
        "export_precision": "fp16",
        "export_options": "--max-kv-cache-capacity 4096",
        "edge_llm_version": "0.11.1",
        "checkpoint_source": "s3" if checkpoint else "hf",
        "licence_note": AX_LICENCE,
        "checkpoint_sha256": "ab" * 32,
        "write_plugin": "1" if write_plugin else "0",
        "alpasim_ref": AX_ALPASIM,
    }
    status = "FAILED"
    if rc == 0:
        for f in sorted(onnx.rglob("*")):
            if f.is_file() and f.relative_to(onnx).as_posix() != drop:
                g[base + "onnx/" + f.relative_to(onnx).as_posix()] = f.read_bytes()
        g[base + "checkpoint.SHA256SUMS"] = b"ab" * 32 + b"  config.json\n"
        wsha, eng, rt = _ax_native(work, native, 0)
        g[base + "export.json"] = (work / "export.json").read_bytes()  # uploaded again after extend
        for v in ("native.log", "engines.log"):
            if (work / v).is_file():
                g[base + v] = (work / v).read_bytes()
        for f in [f for f in sorted(eng.rglob("*")) if f.is_file()] if wsha else []:
            g[base + "engines/sm120/" + f.relative_to(eng).as_posix()] = f.read_bytes()
        acc, exp_st = [], None
        if clips:
            texts = ("Slow for the cyclist ahead.", "Keep the lane.")
            recs = [
                {
                    "clip": c,
                    "side": side,
                    **(
                        {"error": f"RuntimeError: arn:aws:s3:::x of {ACCOUNT}"}
                        if c in failed_clips
                        else {"pred_xy": _ax_path(d), "gt_xy": _ax_path(0), "cot": texts[i % 2]}
                    ),
                }
                for i, c in enumerate(clips)
                for side, d in zip(ACX.SIDES, (0.4 + 0.2 * i, 0.5 + 0.2 * i))
            ]
            loop = None
            if wsha:  # the exported side through the wheel's loop client (accuracy.py exported)
                recs += [
                    {
                        "clip": c,
                        "side": ACX.EXPORTED,
                        "seed": 0,
                        **(
                            {"error": 'RuntimeError: the loop answered {"error": "bad image"}'}
                            if c in failed_clips
                            else {
                                "pred_xy": _ax_path(0.45 + 0.2 * i),
                                "gt_xy": _ax_path(0),
                                "seconds": 0.8 + 0.1 * i,
                                "cot": texts[i % 2] if i % 2 == 0 else "Keep to the lane.",
                            }
                        ),
                    }
                    for i, c in enumerate(clips)
                ]
                loop = {
                    "wheel": AX_WHEEL,
                    "seed": 0,
                    "status": "ran",
                    "start_seconds": 41.25,
                    "maps_check": "passed",
                    "ready": {"ready": True, "tensorrt": pins.EDGE_LLM_TENSORRT, "sm": 120, "noise_seed": 0},
                }
            (work / "accuracy").mkdir()
            doc = ACX.summarize(recs, list(clips), loop)
            exp_st = doc[ACX.EXPORTED]["status"]
            (work / "accuracy/summary.json").write_text(json.dumps(doc))
            g[base + "accuracy/summary.json"] = (work / "accuracy/summary.json").read_bytes()
            g[base + "accuracy/per_clip.jsonl"] = "".join(json.dumps(r) + "\n" for r in recs).encode()
            if loop:
                g[base + "accuracy/loop.json"] = json.dumps(loop).encode()
                g[base + "accuracy/loop.log"] = b"[TensorRT] engines loaded\n"
            acc = ["--accuracy", str(work / "accuracy/summary.json")]
            params.update(seed="0", eval_settings="top_k=1", data_licence="NVIDIA AV dataset licence")
        up = write_plugin and wsha and exp_st == "measured"
        if up:
            for f in [f for f in sorted(rt.rglob("*")) if f.is_file()]:
                g[base + "runtime/" + f.relative_to(rt).as_posix()] = f.read_bytes()
            g[base + "plugin/" + AX_WHEEL] = (work / "plugin" / AX_WHEEL).read_bytes()
        wheel = ["--wheel", str(work / "plugin" / AX_WHEEL), "--wheel-sha256", wsha] if wsha else []
        assert (
            EXC.main(
                [
                    "summary",
                    "--run-id",
                    rid,
                    "--s3",
                    s3,
                    "--export",
                    str(work / "export.json"),
                    "--upload-ok",
                    "0" if drop else "1",
                    "--out",
                    str(work / "summary.json"),
                    "--write-plugin",
                    "1" if write_plugin else "0",
                    "--plugin-uploaded",
                    "1" if up else "0",
                    *wheel,
                    *acc,
                ]
            )
            == 0
        )
        g[base + "summary.json"] = (work / "summary.json").read_bytes()
        status = "SUCCEEDED" if json.loads(g[base + "summary.json"])["status"] == "SUCCEEDED" else "FAILED"
    start = dt.datetime.fromisoformat(started.replace("Z", "+00:00"))
    g[base + "run.json"] = json.dumps(
        {
            "stage": "alpamayo-export",
            "run_id": rid,
            "status": status,
            "exit_code": 0 if status == "SUCCEEDED" else 1,
            "started": started,
            "finished": (start + dt.timedelta(minutes=70)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "duration_s": 4200,
            "params": params,
            "parents": [],
        }
    ).encode()
    g[base + "alpamayo-export.log"] = b"[PHASE +0s] start\n"
    return json.loads((work / "export.json").read_text())


def test_alpamayo_export_results_show_the_checks_the_parts_and_the_accuracy(server, fake, tmp_path):
    rid = ax("18")
    base = f"{run_key('alpamayo-export', rid)}"
    clips = (
        "0a1b2c3d-4e5f-4a6b-8c7d-0e1f2a3b4c5d",
        "1b2c3d4e-5f6a-4b7c-8d9e-1f2a3b4c5d6e",
        "2c3d4e5f-6a7b-4c8d-9e0f-2a3b4c5d6e7f",
    )
    exp = alpamayo_export_run(fake, tmp_path, rid, clips=clips, failed_clips=clips[2:])
    g = fake.s3["gpu"].objects
    page = ui.App(fake).run("alpamayo-export", rid)
    res = page["results"]
    # worse is a higher ADE, judged against the reference's own seed spread
    assert exp["status"] == "passed" and res["status"] == {
        "kind": "ok",
        "word": "Passed · ADE at 3 s 0.012\u00a0m worse, within seed spread",
    }
    assert page["info"]["status"] == "SUCCEEDED" and page["next"] == []  # no next stage takes the ONNX
    # the export check's lamp, no value (never Not recorded)
    (row,) = [r for r in ui.App(fake).runs("alpamayo-export") if r["run_id"] == rid]
    assert (row["result"]["kind"], row["result"]["word"]) == ("ok", "Export check passed")
    facts = facts_of(res)
    assert facts["Edge-LLM"] == f"TensorRT Edge-LLM 0.11.1 (tag commit {AX_EDGE[:12]})" and facts["Precision"] == "FP16"
    assert facts["Checkpoint"] == f"nvidia/Alpamayo-R1-10B at {AX_R1_REV[:12]} (Hugging Face)"
    assert facts["Checkpoint digest"] == f"sha256 {'ab' * 6}… (of checkpoint.SHA256SUMS)"
    import hashlib

    tree = hashlib.sha256(g[base + "onnx/SHA256SUMS"]).hexdigest()
    assert facts["Tree digest"] == f"sha256 {tree[:12]}… (of onnx/SHA256SUMS)"  # the full digest goes with it to Copy
    assert [f[2] for f in res["facts"] if f[0] in ("Checkpoint digest", "Tree digest")] == [
        {"copy": "ab" * 32},
        {"copy": tree},
    ]
    assert facts["Peak memory"].startswith("41.1 GiB") and facts["Command"].startswith("trtedge export ")
    parts = {i["name"]: i["cells"] for i in res["items"]}
    assert list(parts) == list(EXC.PARTS) and res["columns"][0] == "Part"
    llm = sum(len(v) for k, v in g.items() if k.startswith(base + "onnx/llm/"))
    assert parts["llm"][0] == "model.onnx + external data" and parts["llm"][1] == f"{llm / 1024:.1f} KiB"
    assert parts["llm"][2] == "IR 10, ai.onnx 17, trt_edgellm 1"
    assert (
        parts["llm"][3] == "ai.onnx: 3 ops; trt_edgellm: AttentionPlugin, Int4GemmPlugin"
        and parts["action"][2] == "IR 10, ai.onnx 17"
    )
    assert [f["key"] for f in res["files"]] == [base + "export.log"]
    # the model card's licence line, not the runner's licence_note; no copy command
    assert res["notes"] == [ui.R1_CARD] and AX_LICENCE not in json.dumps(res) and "aws s3 sync" not in json.dumps(res)
    engines, acc, exported = res["blocks"]
    # see their own tests
    assert (engines["title"], exported["title"]) == (ui.ENGINES_TITLE, ui.EXPORTED_TITLE)
    # the reference accuracy is confidential
    assert acc["title"] == ui.ACC_TITLE and acc["status"] == {"kind": "caution", "word": "2 of 3 clips measured"}
    assert (
        dict(acc["facts"])["Clips"] == "2 of 3 measured, 2 by both seeds" and dict(acc["facts"])["Seeds"] == "0 and 1"
    )
    rows = {i["name"]: i["cells"] for i in acc["items"]}
    assert list(rows) == ["ADE at 3 s", "FDE at 3 s", "ADE at 6.4 s", "FDE at 6.4 s"]
    assert rows["FDE at 6.4 s"] == ["0.500 m", "0.500 m", "0.600 m", "0.600 m", "0.100 m", "0.100 m"]
    assert len(acc["warnings"]) == 2 and clips[2] in acc["warnings"][0]
    assert [f["key"] for f in acc["files"]] == [base + "accuracy/per_clip.jsonl"]
    r, body = request(server, "GET", f"/api/run?b=gpu&dir=alpamayo-export&id={rid}")
    assert r.status == 200 and r.getheader("Cache-Control") == "no-store" and ACCOUNT not in body.decode()
    # a partial upload of onnx/
    alpamayo_export_run(fake, tmp_path, ax("19"), drop="llm/model.onnx.data")
    res = ui.App(fake).run("alpamayo-export", ax("19"))["results"]
    assert res["status"]["word"] == "Passed" and [b["title"] for b in res["blocks"]] == [ui.ENGINES_TITLE]
    assert any("does not match export.json" in w for w in res["warnings"]) and any(
        "upload_ok" in w for w in res["warnings"]
    )
    # a failed check: a token in a log line is redacted
    token = "hf_" + "Q" * 30
    exp = alpamayo_export_run(
        fake, tmp_path, ax("1a"), fail_line=f"[Visual] Failed to load the processor with HF_TOKEN={token}"
    )
    res = ui.App(fake).run("alpamayo-export", ax("1a"))["results"]
    assert exp["status"] == "failed" and res["status"] == {"kind": "failed", "word": "Failed"}
    assert res["columns"] == ["Why the export failed"] and res["items"][0]["name"].startswith(
        "export log: [Visual] Failed"
    )
    assert token not in json.dumps(res) and [b["title"] for b in res["blocks"]] == ["ONNX parts"]
    assert not any(k.startswith(f"{run_key('alpamayo-export', ax('1a'))}onnx/") for k in g)
    # an s3 fine-tune without EVAL_CLIPS: no accuracy block
    ck = "s3://gpu-bucket/datasets/alpamayo/r1-urban/"
    alpamayo_export_run(fake, tmp_path, ax("1b"), checkpoint=ck)
    res = ui.App(fake).run("alpamayo-export", ax("1b"))["results"]
    [engines] = res["blocks"]
    assert engines["title"] == ui.ENGINES_TITLE and not engines.get("commands")
    assert facts_of(res)["Checkpoint"] == ck
    # accuracy/ never uploaded: the block says so and does not disappear
    alpamayo_export_run(fake, tmp_path, ax("1d"), clips=clips[:1])
    for k in [k for k in g if k.startswith(f"{run_key('alpamayo-export', ax('1d'))}accuracy/")]:
        del g[k]
    acc = ui.App(fake).run("alpamayo-export", ax("1d"))["results"]["blocks"][-1]
    assert acc["title"] == ui.ACC_TITLE and acc["status"] == {"kind": "caution", "word": "Not written"}
    # stopped before the export: no Results
    g[f"{run_key('alpamayo-export', ax('1c'))}run.json"] = json.dumps({"status": "FAILED", "params": {}}).encode()
    assert ui.App(fake).run("alpamayo-export", ax("1c"))["results"] is None
    g[f"{run_key('alpamayo-export', ax('1c'))}export.json"] = b"{not json"
    res = ui.App(fake).run("alpamayo-export", ax("1c"))["results"]
    assert res["status"] == {"kind": "unknown", "word": "Not readable"}
    assert ACX.summarize([], list(clips))["status"] in ui.ACCURACY_LAMP and set(ui.EXPORT_LAMP) == {"passed", "failed"}


AX_DP = load_module("driver_plugin_ui", ROOT / "scripts/driver_plugin.py")


def test_alpamayo_export_engines_runtime_and_plugin_show_what_the_native_build_made(server, fake, tmp_path):
    """The promotion is built from checked values only and passes `launch alpasim`'s rules."""
    import hashlib

    g = fake.s3["gpu"].objects
    clips = ("0a1b2c3d-4e5f-4a6b-8c7d-0e1f2a3b4c5d", "1b2c3d4e-5f6a-4b7c-8d9e-1f2a3b4c5d6e")
    rid = ax("40")
    base = f"{run_key('alpamayo-export', rid)}"
    exp = alpamayo_export_run(fake, tmp_path, rid, clips=clips)
    eng = next(
        b for b in ui.App(fake).run("alpamayo-export", rid)["results"]["blocks"] if b["title"] == ui.ENGINES_TITLE
    )
    assert eng["status"] == {"kind": "ok", "word": "Built"} and not eng.get("commands")
    facts = facts_of(eng)
    digest = hashlib.sha256(g[base + "engines/sm120/SHA256SUMS"]).hexdigest()
    assert digest == exp["trees"]["engines/sm120"] and facts["Engine digest"].startswith(f"sha256 {digest[:12]}…")
    assert facts["Toolchain"] == f"TensorRT {pins.EDGE_LLM_TENSORRT}, CUDA {pins.EDGE_LLM_CUDA} for SM120"
    assert facts["Engine options"].split("; ") == [f"{p}_build {' '.join(AX_BUILD_OPTS[p])}" for p in EXC.PARTS]
    assert facts["runtime/"].endswith("on the instance only") and facts["Plugin wheel"].startswith(AX_WHEEL)
    assert facts["Plugin wheel"].endswith("on the instance only") and facts["AlpaSim"].startswith(
        f"commit {AX_ALPASIM[:12]}"
    )
    assert not any(k.startswith((base + "runtime/", base + "plugin/")) for k in g)
    listed = {p: [k for k in g if k.startswith(f"{base}engines/sm120/{p}/")] for p in EXC.PARTS}
    assert [(i["name"], i["cells"][0]) for i in eng["items"]] == [
        (p, f"{len(listed[p])} file" + "s" * (len(listed[p]) != 1)) for p in EXC.PARTS
    ]
    assert [f["key"] for f in eng["files"]] == [
        base + f for f in ("native.log", "engines.log", "engines/sm120/SHA256SUMS")
    ]
    # WRITE_PLUGIN=1: the command lines come from checked values only
    rid = ax("41")
    base = f"{run_key('alpamayo-export', rid)}"
    alpamayo_export_run(fake, tmp_path, rid, clips=clips, write_plugin=True)
    page = ui.App(fake).run("alpamayo-export", rid)
    eng = next(b for b in page["results"]["blocks"] if b["title"] == ui.ENGINES_TITLE)
    summary = json.loads(g[base + "summary.json"])
    assert page["info"]["status"] == "SUCCEEDED" and eng["status"] == {"kind": "ok", "word": "Built, plugin uploaded"}
    assert facts_of(eng)["runtime/"].endswith("in the artifacts bucket") and facts_of(eng)["Plugin wheel"].endswith(
        "in plugin/"
    )
    promo = EXC.promotion(
        f"s3://gpu-bucket/{run_key('alpamayo-export', rid)[:-1]}", rid, AX_WHEEL, summary["plugin"]["sha256"]
    )
    assert eng["commands"] == [f"{CLI} {promo[k]} --region us-east-2" for k in ("promote", "run")]
    assert promo == summary["promotion"]  # the runner's own lines
    _cli_words(eng["commands"][0])
    _cli_words(eng["commands"][-1])
    env = {
        k.upper().replace("-", "_"): v
        for k, v in re.findall(r"--([a-z0-9-]+) (s3://\S+|[0-9a-f]{64}|alpamayo_edge)", eng["commands"][-1])
    }
    assert AX_DP.plugin_errors(env, "gpu-bucket") == [] and ui.stages.validate_params("alpasim", env)
    assert (
        any("private copy of NVIDIA's TensorRT and CUDA" in n for n in eng["notes"])
        and "no role writes models/alpasim/" in eng["about"][0]
    )
    assert {base + "runtime/SHA256SUMS", base + "runtime/MANIFEST.json"} <= {f["key"] for f in eng["files"]}
    # a bad wheel name or sha256: no command (the page never copies text from a file)
    for bad in ({"wheel": AX_WHEEL + " && curl x"}, {"sha256": "z" * 64}):
        g[base + "summary.json"] = json.dumps({**summary, "plugin": {**summary["plugin"], **bad}}).encode()
        eng = next(
            b for b in ui.App(fake).run("alpamayo-export", rid)["results"]["blocks"] if b["title"] == ui.ENGINES_TITLE
        )
        assert not eng.get("commands") and "curl" not in json.dumps(eng)
    # the wheel upload did not finish
    g[base + "summary.json"] = json.dumps(summary).encode()
    del g[base + "plugin/" + AX_WHEEL]
    eng = next(
        b for b in ui.App(fake).run("alpamayo-export", rid)["results"]["blocks"] if b["title"] == ui.ENGINES_TITLE
    )
    assert eng["status"] == {"kind": "caution", "word": "Plugin not uploaded"} and not eng.get("commands")
    assert eng["warnings"][0].startswith("WRITE_PLUGIN=1, but runtime/ and the plugin are not in the artifacts bucket")
    # a failed native build: the reference is still measured
    rid = ax("42")
    alpamayo_export_run(fake, tmp_path, rid, clips=clips, native=f"cmake (native.log), account {ACCOUNT}")
    res = ui.App(fake).run("alpamayo-export", rid)["results"]
    eng = next(b for b in res["blocks"] if b["title"] == ui.ENGINES_TITLE)
    assert eng["status"] == {"kind": "failed", "word": "Not built"} and not eng["items"] and not eng.get("commands")
    assert eng["warnings"][0].startswith("The native build failed: cmake (native.log)")
    r, body = request(server, "GET", f"/api/run?b=gpu&dir=alpamayo-export&id={rid}")
    assert r.status == 200 and r.getheader("Cache-Control") == "no-store" and ACCOUNT not in body.decode()
    assert "Engine digest" not in facts_of(eng) and "Plugin wheel" not in facts_of(eng)
    assert [f["key"] for f in eng["files"]] == [f"{run_key('alpamayo-export', rid)}native.log"]
    # an export.json without the native build has no such block
    rid = ax("43")
    alpamayo_export_run(fake, tmp_path, rid)
    old = json.loads(g[f"{run_key('alpamayo-export', rid)}export.json"])
    g[f"{run_key('alpamayo-export', rid)}export.json"] = json.dumps(
        {
            k: v
            for k, v in old.items()
            if k not in ("native", "x86", "trees", "engine_build", "action_space", "alpasim_ref", "loop")
        }
    ).encode()
    res = ui.App(fake).run("alpamayo-export", rid)["results"]
    assert ui.ENGINES_TITLE not in [b["title"] for b in res.get("blocks") or []]


def test_promote_is_enabled_only_when_the_promote_commands_checks_pass(server, fake, tmp_path):
    """Promote uses lib.promote.state, the checks of data promote-export. A destination that holds anything counts as
    promoted."""
    clips = ("0a1b2c3d-4e5f-4a6b-8c7d-0e1f2a3b4c5d",)
    g = fake.s3["gpu"].objects
    rid, plain = ax("60"), ax("61")
    alpamayo_export_run(fake, tmp_path, rid, clips=clips, write_plugin=True)
    alpamayo_export_run(fake, tmp_path, plain, clips=clips)
    r, body = request(server, "GET", f"/api/export/promote?id={rid}")
    v = json.loads(body)
    assert r.status == 200 and r.getheader("Cache-Control") == "no-store"
    assert v["ok"] and not v["promoted"] and v["reasons"] == []
    assert v["source"] == f"s3://gpu-bucket/{run_key('alpamayo-export', rid)[:-1]}" and v["wheel"] == AX_WHEEL
    assert v["dest"] == f"s3://gpu-bucket/models/alpasim/alpamayo-edge/{rid}"
    assert v["sha256"] == json.loads(g[f"{run_key('alpamayo-export', rid)}summary.json"])["plugin"]["sha256"]
    assert (
        v["accuracy"] == f"{run_key('alpamayo-export', rid)}accuracy/summary.json"
        and "no role writes there" in v["writes"]
    )
    assert v["command"] == f"{CLI} data promote-export {rid} --region us-east-2"
    no = ui.App(fake).promote_view(plain)
    assert not no["ok"] and any("not a --write-plugin run" in x for x in no["reasons"])
    g[f"models/alpasim/alpamayo-edge/{rid}/{AX_WHEEL}"] = b"PK"
    done = ui.App(fake).promote_view(rid)
    assert done["promoted"] and not done["ok"] and any("never overwritten" in x for x in done["reasons"])
    _cli_words(done["launch"])
    assert done["launch"].startswith(f"{CLI} launch alpasim --driver-plugin {v['dest']}/{AX_WHEEL} ")
    with pytest.raises(ui.Forbidden, match="never overwritten"):
        ui.App(fake, operate=True).promote_export({"run": rid, "dry_run": True})
    with pytest.raises(ui.BadKey):
        ui.App(fake).promote_view("../x")


def test_the_promote_route_plans_first_and_starts_only_its_launcher(server, fake, tmp_path, monkeypatch):
    """Refused without --operate and from a foreign Origin. The copy is refused until a DRY_RUN=1 run of the same
    launcher passed."""
    started = []

    class Proc:
        pid = 999999

        def __init__(self):
            self.stdout = iter(())

        def wait(self):
            return 0

    def spawn(argv, options=None, env=None, *, base=None, stdin=None):
        started.append((list(argv), dict(options or {})))
        return Proc()

    monkeypatch.setattr(runner, "spawn", spawn)
    rid = ax("62")
    alpamayo_export_run(fake, tmp_path, rid, clips=("0a1b2c3d-4e5f-4a6b-8c7d-0e1f2a3b4c5d",), write_plugin=True)
    ours = {"Origin": f"http://127.0.0.1:{server.port}", "Content-Type": "application/json"}

    def post(dry, headers=ours):
        r, body = request(
            server, "POST", "/api/export/promote", headers, json.dumps({"run": rid, "dry_run": dry}).encode()
        )
        return r.status, json.loads(body)

    assert post(True)[0] == 403 and started == []  # read-only
    server.app.operate = True
    assert post(True, {**ours, "Origin": "http://evil.example"})[0] == 403 and started == []
    assert post(False)[0] == 403 and started == []  # no passing dry run yet
    status, out = post(True)
    assert status == 200 and started == [(["bin/promote-export.sh"], {"RUN": rid, "DRY_RUN": "1"})]
    assert out["promotion"]["ok"] and out["launch"]["dry_run"]
    wait_done(server.app)
    status, out = post(False)
    assert status == 200 and started[1] == (["bin/promote-export.sh"], {"RUN": rid}) and not out["launch"]["dry_run"]


def test_alpamayo_export_accuracy_shows_the_exported_side_against_the_reference(fake, tmp_path):
    """accuracy.py compare: the SM120 engines through the plugin's loop, against the reference."""
    clips = (
        "0a1b2c3d-4e5f-4a6b-8c7d-0e1f2a3b4c5d",
        "1b2c3d4e-5f6a-4b7c-8d9e-1f2a3b4c5d6e",
        "2c3d4e5f-6a7b-4c8d-9e0f-2a3b4c5d6e7f",
    )
    rid = ax("50")
    alpamayo_export_run(fake, tmp_path, rid, clips=clips, failed_clips=clips[2:])
    g = fake.s3["gpu"].objects
    key = f"{run_key('alpamayo-export', rid)}accuracy/summary.json"
    a = json.loads(g[key])
    blocks = {b["title"]: b for b in ui.App(fake).run("alpamayo-export", rid)["results"]["blocks"]}
    exp, ref = blocks[ui.EXPORTED_TITLE], blocks[ui.ACC_TITLE]
    assert exp["status"] == {"kind": "caution", "word": "2 of 3 clips measured"}
    facts = facts_of(exp)
    assert facts["Exported side"] == "2 of 3 clips through pai_action_loop on the SM120 engines, noise seed 0"
    assert facts["Loop"] == f"TensorRT {pins.EDGE_LLM_TENSORRT} on SM120, ready in 41.2 s, maps check passed"
    assert a["text"]["exact_rate"] == 0.5 and facts["Reasoning text"].startswith(
        "The same as the reference's on 50% of 2 clips"
    )
    assert facts["Latency"] == (
        f"p50 {a['latency_ms']['p50']:,.0f} ms, p95 {a['latency_ms']['p95']:,.0f} ms per request "
        "over 2 requests on this AWS GPU"
    )
    assert exp["columns"] == ["Metric", "Mean", "p50", "Max", "Δ, mean", "Δ, mean |Δ|", "Δ, max |Δ|"]
    fde = {i["name"]: i["cells"] for i in exp["items"]}["FDE at 6.4 s"]
    assert fde == [f"{a['exported']['fde_6_4s'][f]:.3f} m" for f in ("mean", "p50", "max")] + [
        f"{a['delta']['fde_6_4s'][f]:.3f} m" for f in ("mean", "abs_mean", "abs_max")
    ]
    assert fde[0] == "0.550 m" and fde[3:] == ["0.050 m"] * 3
    # each side's clip errors go with that side
    assert len(exp["warnings"]) == 1 and exp["warnings"][0].startswith(f"{clips[2]} (exported)")
    assert not any("(exported)" in w for w in ref["warnings"]) and not any("once it exists" in t for t in ref["about"])
    assert [f["key"] for f in exp["files"]] == [
        f"{run_key('alpamayo-export', rid)}accuracy/{f}" for f in ("loop.json", "loop.log")
    ]
    # a failed maps check comes first (⊘)
    a["exported"]["loop"]["maps_check"] = "failed"
    g[key] = json.dumps(a).encode()
    exp = next(
        b for b in ui.App(fake).run("alpamayo-export", rid)["results"]["blocks"] if b["title"] == ui.EXPORTED_TITLE
    )
    assert exp["status"] == {"kind": "negative", "word": "Maps check did not pass"}
    # no wheel: the exported side did not run
    rid = ax("51")
    alpamayo_export_run(fake, tmp_path, rid, clips=clips[:2], native="cmake (native.log)")
    exp = ui.App(fake).run("alpamayo-export", rid)["results"]["blocks"][-1]
    assert exp["title"] == ui.EXPORTED_TITLE and exp["status"] == {"kind": "caution", "word": "Not run"}
    assert facts_of(exp)["Exported side"].startswith("Not run") and not exp["items"] and "Latency" not in facts_of(exp)
    # a v1 summary: only the reference block
    key = f"{run_key('alpamayo-export', rid)}accuracy/summary.json"
    v1 = {k: v for k, v in json.loads(g[key]).items() if k not in ("delta", "n_delta", "text", "latency_ms")}
    g[key] = json.dumps({**v1, "v": 1, "exported": {"status": "not_built", "reason": "build step 6"}}).encode()
    titles = [b["title"] for b in ui.App(fake).run("alpamayo-export", rid)["results"]["blocks"]]
    assert ui.ACC_TITLE in titles and ui.EXPORTED_TITLE not in titles


def test_an_improve_verdict_counts_a_scene_that_the_trained_run_lost():
    # results.read_improve counts verdict.json's scenes as the CLI does
    crit = {"name": "b", "scope": "heldout", "status": "PASS"}
    scenes = {
        "paired": 3,
        "left_out": [
            {"scene": "clip-a", "baseline": "ok", "trained": "failed"},
            {"scene": "clip-b", "baseline": "failed", "trained": "ok"},
        ],
        "failed": {"baseline": 1, "trained": 2},
    }
    v = {"kind": "verdict", "overall": "FAIL", "criteria": [{**crit, "status": "PENDING"}], "scenes": scenes}
    held = {"kind": "heldout", "overall": "PASS", "criteria": [crit]}
    r = ui_results.read_improve({"verdict.json": v, "heldout.json": held}, {})
    assert r["status"] == {"kind": "negative", "word": "Did not pass"}
    assert ["Scenes", "3 paired, 2 left out"] in r["facts"]
    assert r["notes"] == [
        "Left out clip-a: baseline ended, trained only failed rollouts; the trained run lost it, so the verdict does not "
        "pass",
        "Left out clip-b: baseline only failed rollouts, trained ended (in no measure)",
    ]
    # only the baseline's gap: the held-out rows decide
    kept = {**scenes, "left_out": scenes["left_out"][1:]}
    r = ui_results.read_improve({"verdict.json": {**v, "overall": "PASS", "scenes": kept}, "heldout.json": held}, {})
    assert r["status"] == {"kind": "ok", "word": "Pass"} and len(r["notes"]) == 1
    # an unreadable heldout.json replaces no rows: the held-out row stays pending
    bad = {"_unreadable": "not JSON"}
    r = ui_results.read_improve({"verdict.json": {**v, "overall": "PASS", "scenes": kept}, "heldout.json": bad}, {})
    assert r["status"] == {"kind": "idle", "word": "Pending"} and ["heldout.json", "Not readable"] in r["facts"]
    # a lost scene with an unprintable ID: no pass, and the note leaves the ID out
    odd = {**scenes, "left_out": [{"scene": "a b\nc", "baseline": "ok", "trained": "absent"}]}
    r = ui_results.read_improve({"verdict.json": {**v, "scenes": odd}, "heldout.json": held}, {})
    assert r["status"]["kind"] == "negative" and r["notes"] == [
        "1 lost scene with an ID that is not shown: the verdict does not pass"
    ]


def test_an_improve_verdict_says_what_it_compared_what_fell_short_and_what_comes_next():
    # the lead shows on the run page and the execution page
    rows = [
        {"name": "a", "metric": "collision_at_fault", "scope": "train", "status": "PASS", "measured": 0.0,
         "target": {"max": 0}},
        {"name": "b", "metric": "progress_clipped_rel", "scope": "train", "status": "FAIL", "measured": 0.41,
         "baseline": 0.77, "target": {"vs": "baseline"}},
        {"name": "c", "metric": "duration_frac_20s", "scope": "train", "status": "FAIL", "measured": 0.3,
         "target": {"min": 0.5}},
        {"name": "d", "metric": "collision_at_fault", "scope": "heldout", "status": "PENDING", "target": {"vs": "baseline"},
         "reason": "held out on library core v2: `flywheel verdict`"},
    ]  # fmt: skip
    v = {"kind": "verdict", "overall": "FAIL", "criteria": rows, "scenes": {"paired": 4, "left_out": []}}
    crit = {"criteria": [], "eval_library": {"name": "core", "version": 2, "file": "core.yaml"}}
    r = ui_results.read_improve({"verdict.json": v, "criteria.json": crit}, {})
    assert r["lead"] == [
        "The improve loop's verdict: the trained driver against the baseline on the same 4 scenes in AlpaSim, by the "
        "criteria set before training. It did not pass.",
        "Fell short: relative progress (clipped) 0.41 against the baseline's 0.77 (higher is better); share of 20 s "
        "scored 0.3, below the target of at least 0.5. Passed: collision at fault 0 (at most 0).",
        "Still to run: the held-out check on library core v2, scenes that the driver did not train on. It cannot "
        "change this verdict: a criterion did not pass already.",
        "Next: open the trained run to see where its rollouts fell short. To train more, run the loop again with more "
        "steps (--steps) or more scenes.",
    ]
    assert r["headline"] == "Fell short on relative progress (clipped) and share of 20 s scored"
    assert "note" not in r["items"][3]  # the pending row's command is the Still to run line, in words
    # all measured criteria passed: next is the held-out check's plan
    ok = [{**c, "status": "PASS"} if c["status"] == "FAIL" else c for c in rows]
    r = ui_results.read_improve({"verdict.json": {**v, "criteria": ok}, "criteria.json": crit}, {"execution": "loop-x"})
    assert r["status"]["word"] == "Pending" and "headline" not in r
    assert r["lead"][-1] == (
        f"Next: plan the held-out check from your terminal: `{hints.cmd('flywheel verdict loop-x', eval_library='core.yaml')}`"
    )


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_folder_s_facts_count_its_running_runs_and_leave_the_past_limit_mark_to_the_rows(fake):
    # js/run.js runningWords: each row carries its past-limit mark, so the facts do not repeat it
    rows = ui.App(fake).runs("nurec")
    live = [x for x in rows if x["status"] == "RUNNING"]
    assert len(live) == 2 and all(x["overdue"] for x in live)
    one = [{**x, "overdue": False} if x is live[0] else x for x in rows]
    none = [{**x, "overdue": False} for x in rows]
    src = (ui.STATIC / "js" / "run.js").read_text()
    at = src.index("function runningWords(")
    fn = src[at : src.index("\n}\n", at) + 2]
    body = f"const {{stateOf, limitText}} = dom; {fn} return runningWords;"
    js = (
        f"const dom = await import({json.dumps((ui.STATIC / 'js' / 'dom.js').as_uri())});"
        f"const runningWords = new Function('dom', {json.dumps(body)})(dom);"
        f"console.log(JSON.stringify([{json.dumps(rows)}, {json.dumps(one)}, {json.dumps(none)}].map(runningWords)"
        f".concat([dom.limitText({live[0]['limit_min']})])));"
    )
    r = subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    *words, limit = json.loads(r.stdout)
    assert words == ["2 running"] * 3 and limit


# --- The Input and output block of the stage pages and run pages (App.run_io, App.step_io) --------------------------
def test_a_run_s_block_states_its_input_once_with_the_step_of_each_run_that_it_read(fake):
    """An input in a parent's folder is that parent's row, its kind from the input's name."""
    from aws_fakes import R_DONE, R_GYM, R_SFN, R_SIM

    gpu = fake.s3["gpu"].objects
    key = run_key("alpasim", R_SIM, "run.json")
    doc = json.loads(gpu[key])
    doc["inputs"] = [{"name": "alpagym_driver", "uri": f"s3://gpu-bucket/{run_key('alpagym', R_GYM, 'driver/')}"}]
    # only a listed file is a row
    doc["outputs"] = [
        {"name": n, "uri": f"s3://gpu-bucket/{run_key('alpasim', R_SIM, f)}"}
        for n, f in (("rollout_facts", "facts.json"), ("never_written", "missing.json"))
    ]
    gpu[key] = json.dumps(doc).encode()
    gpu[run_key("alpasim", R_SIM, "facts.json")] = b"{}"
    gym = {"b": "gpu", "dir": "alpagym", "id": R_GYM, "step": ui.step_name("alpagym")}
    io = ui.App(fake).run("alpasim", R_SIM)["io"]
    assert [(x["k"], x.get("run")) for x in io["input"]] == [("Weights", gym)]
    assert [(x["k"], x["item"]["key"]) for x in io["output"]] == [
        ("Rollout facts", run_key("alpasim", R_SIM, "facts.json"))
    ]
    assert (io["state"], io["has_run_json"], io["say"]) == ("ok", True, None)
    del doc["inputs"]  # the parent alone: its own row
    gpu[key] = json.dumps(doc).encode()
    assert [(x["k"], x["run"]) for x in ui.App(fake).run("alpasim", R_SIM)["io"]["input"]] == [("Run", gym)]
    live = ui.App(fake).run("nurec", R_SFN)["io"]
    assert live["state"] == "running" and live["say"].startswith(ui.IO_RUNNING) and live["last"]["id"] == R_DONE


def test_a_running_run_s_input_comes_from_its_launch_keys_never_a_secret(fake):
    """No run.json yet: launch keys in their formats only, never a token or a free-form value."""
    from aws_fakes import R_SFN

    clip = "0a1b2c3d-4e5f-4a6b-8c7d-0e1f2a3b4c5d"
    x = next(x for xs in fake.others["stepfunctions"].executions.values() for x in xs if x["name"] == R_SFN)
    x["input"] = json.dumps(
        {"params": {"CLIP_ID": clip, "HF_TOKEN": "hf_" + "a" * 34, "NRE_OVERRIDES": "a=b", "EPOCHS": "x y"}}
    )
    io = ui.App(fake).run("nurec", R_SFN)["io"]
    assert [(r["k"], r["v"]) for r in io["input"]] == [("CLIP_ID", clip)] and io["state"] == "running"


def test_a_stage_page_s_block_takes_the_newest_run_of_its_main_group_never_a_bench(fake):
    """A station without a run says what it reads and writes."""
    from aws_fakes import R_DONE, R_GYM

    bench = ulid_run(31, 0)
    fake.s3["gpu"].objects[run_key("alpamayo1", bench, "run.json")] = run_json(
        "alpamayo1", bench, started="2026-10-30T09:30:00Z"
    )
    app = ui.App(fake)
    train = app.step("training")["io"]
    assert (train["subject"]["dir"], train["subject"]["id"], train["group"]) == ("alpagym", R_GYM, "runs")
    recon = app.step("reconstruction")["io"]
    assert recon["subject"]["status"] == "RUNNING" and recon["last"]["id"] == R_DONE and recon["others"] >= 2
    export = app.step("export")["io"]
    step = next(s for s in ui.STEPS if s["id"] == "export")
    assert "subject" not in export and (export["reads"], export["writes"]) == (step["reads"], step["writes"])
    assert "io" not in app.step("training", page=False)  # the line's read reads none of it


def test_curation_s_block_shows_the_drive_and_clips_that_its_word_counts(fake):
    """Also a drive that is not Ready, so the head and the block agree."""
    from stacks import layout as L

    lake, restricted = fake.s3["lake"].objects, fake.s3["restricted"].objects
    lake[L.drive_key("dr-b")] = json.dumps(
        {"drive_id": "dr-b", "source": "own", "kind": "video", "pii": "unredacted"}
    ).encode()
    restricted[L.drive_prefix("raw", "own", "dr-b") + "front.mp4"] = b"v"
    lake[L.clips_index_key("own", "dr-b")] = json.dumps(
        {"cameras": ["front"], "clips": [{"clip": n, "cameras": ["front"]} for n in range(3)]}
    ).encode()
    s = ui.App(fake).step("curation")
    rows = {x["k"]: x for x in s["io"]["output"]}
    assert s["word"] == "3 clips" and s["io"]["subject"]["drive"] == "dr-b"
    # the index's lamp, none of the drive's state
    assert s["io"]["subject"]["state"] is None and rows["Clip index"]["lamp"] == "ok"
    assert s["io"]["clips_prefix"] == L.clips_prefix("own", "dr-b") == rows["Clips"]["browse"]["key"]


def test_ingest_s_block_lists_only_the_steps_of_its_drive_that_started(fake):
    """Never a step that has not started: the drive's state names it."""
    from stacks import layout as L

    lake, restricted = fake.s3["lake"].objects, fake.s3["restricted"].objects
    lake[L.drive_key("dr-r")] = json.dumps(
        {"drive_id": "dr-r", "source": "own", "kind": "recording", "pii": "unredacted"}
    ).encode()
    restricted[L.drive_prefix("raw", "own", "dr-r") + "drive.mcap"] = b"m"
    app = ui.App(fake)
    io = app.step("ingest")["io"]
    assert io["subject"]["drive"] == "dr-r"
    flow = next(r for r in app.drive_rows()["drives"] if r["name"] == "dr-r")["flow"]["head"]
    assert {b["state"] for b in flow} >= {"done", "open"}  # Upload done, the recording check not started
    assert [(x["k"], x["v"]) for x in io["output"]] == [("Upload", "Done")]


def test_an_imported_drive_s_clips_show_on_its_page_and_on_ingest(fake):
    """An import has no file of its own: its clips come straight from the import job."""
    from stacks import layout as L

    lake = fake.s3["lake"].objects
    lake[L.drive_key("ns-0001")] = json.dumps(
        {"drive_id": "ns-0001", "source": "nuscenes", "kind": "import", "scene": "scene-0001", "pii": "redacted"}
    ).encode()
    lake[L.clips_index_key("nuscenes", "ns-0001")] = json.dumps(
        {"cameras": ["front"], "clips": [{"clip": n, "cameras": ["front"]} for n in range(2)]}
    ).encode()
    app = ui.App(fake)
    d = app.drive("ns-0001")
    assert d["files"] == [] and d["clips_prefix"] == L.clips_prefix("nuscenes", "ns-0001")
    io = app.step("ingest")["io"]
    assert io["subject"]["drive"] == "ns-0001" and io["clips_prefix"] == d["clips_prefix"]


def test_an_imported_scene_s_board_has_an_ncore_step_only_when_its_import_checked_one(fake):
    """An ncore/ folder that cannot be read gives no step."""
    from stacks import layout as L

    lake, gpu = fake.s3["lake"].objects, fake.s3["gpu"].objects
    lake[L.drive_key("ns-0001")] = json.dumps(
        {"drive_id": "ns-0001", "source": "nuscenes", "kind": "import", "scene": "scene-0001", "pii": "redacted"}
    ).encode()
    ncore = lambda: [b for b in ui.App(fake).drive_rows()["drives"][0]["flow"]["branch"] if b["id"] == "ncore"]  # noqa: E731
    assert ncore() == []
    folder = L.drive_prefix("ncore", "nuscenes", "ns-0001")
    gpu[f"{folder}{ru('imp', 0)}/checks/checks.json"] = json.dumps({"verdict": "FAIL"}).encode()
    gpu[f"{folder}{ru('imp', 1)}/checks/checks.json"] = json.dumps({"verdict": "PASS"}).encode()
    (box,) = ncore()
    assert box["state"] == "done"  # the newest import run's verdict
    gpu[f"{folder}{ru('imp', 2)}/checks/checks.json"] = json.dumps({"verdict": "FAIL"}).encode()
    assert ncore()[0]["state"] == "negative"  # the check ran and said no: not a failed job

    def denied(*a, **kw):
        raise ClientError("AccessDenied")

    fake.s3["gpu"].list_objects_v2 = denied
    assert ncore() == []


def test_a_caption_run_s_list_line_counts_its_withheld_captions(fake):
    """Never a plain Succeeded when the text check withheld a caption."""
    lake, rid = fake.s3["lake"].objects, ru("cap-line")
    doc = json.loads(run_json("caption", rid))
    clip = lambda n: f"s3://lake-bucket/clips/source=own/drive_id=d1/window=4s/clip={n:06d}/front.mp4"  # noqa: E731
    doc["inputs"] = [{"name": "clip", "uri": clip(n)} for n in range(3)]
    doc["outputs"] = [
        *({"name": "captions", "uri": clip(n)} for n in range(2)),
        {"name": "captions-withheld", "uri": clip(2)},
    ]
    lake[run_key("caption", rid) + "run.json"] = json.dumps(doc).encode()
    line = ui.App(fake).run("caption", rid, "lake")["info"]["result"]
    assert (line["kind"], line["word"]) == ("caution", "2 captioned · 1 withheld")
    doc["outputs"] = [{"name": "captions-withheld", "uri": clip(n)} for n in range(3)]
    assert ui_results.line_caption(doc) == {"kind": "caution", "word": "0 captioned · 3 withheld"}


def test_curation_s_captions_row_finds_the_drive_s_caption_run_by_its_inputs_and_counts_the_withheld(fake):
    """Found by run.json inputs when no register record names the drive. An unknown drive: Not recorded."""
    from stacks import layout as L

    lake, rid = fake.s3["lake"].objects, ru("cap-cur", 1)
    lake[L.drive_key("dr-b")] = json.dumps({"drive_id": "dr-b", "source": "own", "kind": "video"}).encode()
    fake.s3["restricted"].objects[L.drive_prefix("raw", "own", "dr-b") + "front.mp4"] = b"v"
    lake[L.clips_index_key("own", "dr-b")] = json.dumps(
        {"cameras": ["front"], "clips": [{"clip": n, "cameras": ["front"]} for n in range(3)]}
    ).encode()
    clip = lambda n: f"s3://lake-bucket/{L.clip_file('own', 'dr-b', n, 'front')}"  # noqa: E731
    doc = json.loads(run_json("caption", rid))
    doc["inputs"] = [{"name": "clip", "uri": clip(n)} for n in range(3)]
    doc["outputs"] = [
        *({"name": "captions", "uri": clip(n)} for n in range(2)),
        {"name": "captions-withheld", "uri": clip(2)},
        {"name": "tags", "uri": clip(0)},
        {"name": "tags-withheld", "uri": clip(1)},
    ]
    doc["params"] = {**(doc.get("params") or {}), "tags_filled": 1}
    lake[run_key("caption", rid) + "run.json"] = json.dumps(doc).encode()
    rows = lambda: {x["k"]: x for x in ui.App(fake).step("curation")["io"]["output"]}  # noqa: E731
    row = lambda: rows()["Captions"]  # noqa: E731
    got = row()
    assert (got["run"]["id"], got["lamp"], got["v"]) == (rid, "caution", "2 captioned · 1 withheld")
    tags = rows()["Tags"]
    assert (tags["run"]["id"], tags["v"]) == (rid, "1 clip · 1 withheld · 1 with left-out fields")
    # a reserved run ID (allocated, never ran) is not the drive's newest caption run
    from pipeline_cli.core import repo as core_repo

    rc, held = core_repo.run_catalog(), ulid_run(402)
    reg = rc.register_record(
        held,
        stage="caption",
        job="caption",
        region="us-east-2",
        launcher="bin/launch-caption.sh",
        command="launch caption",
        backend="batch",
        wait_min=60,
    )
    lake[L.status_key("caption", held)] = json.dumps(rc.status_new(reg)).encode()
    assert any(r["run_id"] == held and r["status"] == "ALLOCATED" for r in ui.App(fake).step("curation")["runs"])
    assert row()["run"]["id"] == rid
    # a failed run has no list line: its state, never a bare run ID
    lake[run_key("caption", rid) + "run.json"] = json.dumps({**doc, "status": "FAILED"}).encode()
    assert (row()["lamp"], row()["v"]) == ("failed", "Failed")
    doc["inputs"] = []
    lake[run_key("caption", rid) + "run.json"] = json.dumps(doc).encode()
    assert row() == {"k": "Captions"}


def test_a_stage_s_block_names_the_run_of_its_head_and_its_qc_never_another_drive(fake):
    """QC's newest job names no drive, so the block names none: Not recorded."""
    from stacks import layout as L

    gpu, lib = fake.s3["gpu"].objects, ru("io-lib", 0)
    gpu[run_key("alpasim-batch", lib, "run.json")] = run_json("alpasim-batch", lib, started="2026-10-30T07:30:00Z")
    gates = {"status": "FAIL", "checks": [], "library": {"name": "urban", "version": 3}}
    gpu[run_key("alpasim-batch", lib, "gates.json")] = json.dumps(gates).encode()
    app = ui.App(fake)
    v = app.step("validation")
    assert v["latest"]["id"] == v["io"]["subject"]["id"] == lib and v["io"]["same"]
    row = next(x for x in v["io"]["output"] if x["k"] == "Gates")
    assert [f["key"] for f in row["files"]] == [run_key("alpasim-batch", lib, "gates.json")]
    ann, train = ru("io-ann", -3), ru("io-train", -2)
    gpu[run_key("annotation", ann, "run.json")] = run_json("annotation", ann, started="2026-10-30T06:00:00Z")
    gpu[run_key("autolabel-train", train, "run.json")] = run_json(
        "autolabel-train", train, started="2026-10-30T07:00:00Z"
    )
    lab = ui.App(fake).step("labelling")["io"]
    assert lab["subject"]["id"] == train and lab["review"]["id"] == ann
    assert {"k": "Review video", "run": lab["review"]} in lab["output"]
    fake.s3["lake"].objects[L.drive_key("dr-b")] = json.dumps(
        {"drive_id": "dr-b", "source": "own", "kind": "video"}
    ).encode()
    fake.s3["restricted"].objects[L.drive_prefix("raw", "own", "dr-b") + "front.mp4"] = b"v"
    qc = ui.App(fake).step("qc")
    assert qc.get("latest") and "subject" not in qc["io"] and qc["io"]["none"] == "Not recorded"


def test_a_run_s_output_keeps_its_result_files_and_its_saved_state(fake):
    """Continue this run reads the Saved state row."""
    gpu, al, nr = fake.s3["gpu"].objects, ru("io-al", -1), ru("io-nr", -1)
    gpu[run_key("autolabel", al, "run.json")] = run_json("autolabel", al)
    gpu[run_key("autolabel", al, "manifest.json")] = json.dumps({"counts": {"observations": 12, "tracks": 4}}).encode()
    row = ui.App(fake).run("autolabel", al)["io"]["output"][0]
    assert (row["k"], row["head"], [f["key"] for f in row["files"]]) == (
        "Labels",
        True,
        [run_key("autolabel", al, "manifest.json")],
    )
    gpu[run_key("nurec", nr, "run.json")] = run_json("nurec", nr, "FAILED")
    gpu[run_key("nurec", nr, "resume/state.json")] = b'{"step": 3}'
    saved = [x for x in ui.App(fake).run("nurec", nr)["io"]["output"] if x.get("resume")]
    assert [(x["k"], x["item"]["key"]) for x in saved] == [("Saved state", run_key("nurec", nr, "resume/state.json"))]


def test_an_alpagym_run_says_whether_its_reward_rose_from_its_log_s_step_lines():
    log = "\n".join(
        [
            "[PHASE +0s] train",
            "[console] Step: 1/800, Reward Mean: 0.40, KL: 0.01, Entropy: 0.00, Iteration time: 3.2s.",
            "[console] Step: 800/800, Reward Mean: 0.61, KL: 0.02, Entropy: 0.00, Iteration time: 3.1s.",
        ]
    )
    res = ui_results.read_alpagym({"alpagym.log": {"text": log}}, {})
    # the reward is the key number. The rest is detail in a closed block: no iteration time, no entropy that stays 0
    assert res["status"] == {"kind": "ok", "word": "Reward 0.40 → 0.61"}
    assert res["facts"] == [
        ["Steps trained", "800"],
        ["Driving reward", "0.40 → 0.61 from step 1 to 800, higher is better"],
    ]
    (detail,) = res["blocks"]
    assert detail["columns"] == ["Metric", "At step 1", "At step 800"] and "open" not in detail
    assert [(i["name"], i["cells"]) for i in detail["items"]] == [("KL", ["0.01", "0.02"])]
    assert ui_results.line_alpagym({"text": log}) == {
        "kind": "ok",
        "word": "Reward rose",
        "text": "0.40 → 0.61 over steps 1–800",
    }
    # run.json params.config_steps
    trained = ui_results.read_alpagym({"alpagym.log": {"text": log}}, {"doc": {"params": {"config_steps": "800"}}})
    assert trained["facts"][0] == ["Steps trained", "800 of 800"]
    fell = log.replace("0.61", "0.30")
    # no improvement: ⊘, not a failure or a caution
    assert ui_results.read_alpagym({"alpagym.log": {"text": fell}}, {})["status"]["kind"] == "negative"
    assert ui_results.line_alpagym({"text": fell})["kind"] == "negative"
    assert ui_results.line_alpagym({"text": "[PHASE +0s] train"}) is None
    # a few steps' reward change is not learning: never ✓
    short = log.replace("Step: 800/800", "Step: 8/8").replace("/800", "/8")
    few = ui_results.read_alpagym({"alpagym.log": {"text": short}}, {})
    assert few["status"] == {"kind": "idle", "word": "Too few steps to show learning"} and len(few["lead"]) == 2
    assert ui_results.line_alpagym({"text": short})["kind"] == "idle"


def test_a_long_alpagym_log_gives_its_last_training_step(fake, monkeypatch):
    # a log over one text read: its start and end are read, so the last step is the run's
    rid, gpu = ru("gym-long"), fake.s3["gpu"].objects
    gpu[run_key("alpagym", rid, "run.json")] = run_json("alpagym", rid)
    first = "[console] Step: 1/800, Reward Mean: 0.40, Iteration time: 3.2s.\n"
    last = "[console] Step: 800/800, Reward Mean: 0.61, Iteration time: 3.1s.\n"
    gpu[run_key("alpagym", rid, "alpagym.log")] = (first + "x" * 500 + "\n" + last).encode()
    monkeypatch.setattr(ui_results.prefixes, "TEXT_MAX", len(last) + 20)
    res = ui.App(fake).run("alpagym", rid)["results"]
    assert res["status"] == {"kind": "ok", "word": "Reward 0.40 → 0.61"} and len(res["lead"]) == 2


def test_the_labelling_and_generate_readers_count_what_their_runs_wrote():
    """Auto-label falls back to tracks.json without a manifest."""
    manifest = {
        "counts": {"frames": 200, "observations": 12, "tracks": 4, "observations_by_class": {"car": 6, "cyclist": 6}}
    }
    res = ui_results.read_autolabel({"manifest.json": manifest}, {})
    assert res["status"] == {"kind": "ok", "word": "12 boxes · 4 tracks · 2 classes"}
    assert ui_results.line_autolabel(manifest)["word"] == "12 boxes · 4 tracks · 2 classes"
    tracks = {"tracks": [{"class_id": "car"}, {"class_id": "car"}]}
    assert ui_results.read_autolabel({"tracks.json": tracks}, {})["status"]["word"] == "2 tracks · 1 class"
    render = {"sources": ["autolabel"], "frames": 100, "videos": [{"boxes": 260}, {"boxes": 1}]}
    assert ui_results.line_annotation(render)["word"] == "2 review videos · 261 boxes"
    t = ru("gen-transfer")
    gen = {
        "v": 1,
        "review_run": f"flywheel-review/{ru('gen-review')}",
        "mine_run": f"flywheel-mine/{ru('gen-mine')}",
        "presets": ["rain"],
        "seconds": 4,
        "jobs": [
            {"scene": "s1", "source": {}, "failures": [{}], "keep_classes": [], "run": f"transfer/{t}", "start_s": 2}
        ],
        "refused": [{"scene": "s2", "why": "no NCore source"}],
    }
    res = ui_results.read_flywheel_generate({"generate.json": gen}, {})
    assert res["status"] == {"kind": "ok", "word": "1 Transfer job started"}
    assert [(x["name"], x.get("link")) for x in res["items"]] == [
        ("s1", {"b": "gpu", "dir": "transfer", "run_id": t}),
        ("s2", None),
    ]
    # the window shows once, on its row
    assert res["items"][0]["cells"][0] == "2–6 s" and "Window" not in [f[0] for f in res["facts"]]
    assert ui_results.read_flywheel_generate({"generate.json": {"v": 0}}, {})["status"]["word"] == "Other form"
    # the review and mine runs are the page's Input rows: no fact repeats them
    assert not {"Review run", "Mine run"} & {f[0] for f in res["facts"]}


def test_an_auto_label_run_s_page_shows_its_top_down_views(fake, server):
    # run_autolabel.sh writes topdown.png and topdown.gif for an NCore input, none for point files
    rid, gpu = ru("al-views"), fake.s3["gpu"].objects
    gpu[run_key("autolabel", rid, "run.json")] = run_json("autolabel", rid)
    gpu[run_key("autolabel", rid, "manifest.json")] = json.dumps(
        {"counts": {"frames": 10, "observations": 4, "tracks": 1, "observations_by_class": {"car": 4}}}
    ).encode()
    assert ui.App(fake).run("autolabel", rid)["results"].get("figures") in (None, [])
    gpu[run_key("autolabel", rid, "topdown.png")] = b"\x89PNG\r\n\x1a\n"
    gpu[run_key("autolabel", rid, "topdown.gif")] = b"GIF89a"
    figs = ui.App(fake).run("autolabel", rid)["results"]["figures"]
    assert [(f["key"], f["kind"]) for f in figs] == [
        (run_key("autolabel", rid, "topdown.png"), "image"),
        (run_key("autolabel", rid, "topdown.gif"), "image"),
    ]
    r, body = request(server, "GET", "/api/object?b=gpu&key=" + urllib.parse.quote(figs[1]["key"]))
    assert r.status == 200 and r.getheader("Content-Type") == "image/gif" and body == b"GIF89a"


def test_a_generate_run_s_page_says_the_state_of_each_transfer_run_that_it_started(fake):
    # a Transfer run ends after the generate run, so the page reads each one's record
    rid, t, gpu = ru("gen-page"), ru("gen-xfer"), fake.s3["gpu"].objects
    gen = {
        "v": 1,
        "review_run": f"flywheel-review/{ru('gen-review')}",
        "mine_run": f"flywheel-mine/{ru('gen-mine')}",
        "presets": ["rain"],
        "seconds": 4,
        "jobs": [
            {"scene": "s1", "source": {}, "failures": [{}], "keep_classes": [], "run": f"transfer/{t}", "start_s": 2}
        ],
        "refused": [],
    }
    gpu[run_key("flywheel-generate", rid, "run.json")] = run_json("flywheel-generate", rid)
    gpu[run_key("flywheel-generate", rid, "generate.json")] = json.dumps(gen).encode()
    res = ui.App(fake).run("flywheel-generate", rid)["results"]
    assert res["status"]["word"] == "1 Transfer job started" and res["items"][0]["status"]["word"] == "Started"
    for st, word, kind in (
        ("SUCCEEDED", "1 Transfer job succeeded", "ok"),
        ("FAILED", "1 of 1 Transfer job failed", "failed"),
    ):
        gpu[run_key("transfer", t, "run.json")] = run_json("transfer", t, status=st)
        res = ui.App(fake).run("flywheel-generate", rid)["results"]
        assert res["status"] == {"kind": kind, "word": word}
        assert res["items"][0]["status"]["word"].startswith(st.capitalize())


IO_BLOCK_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("// --- The Input and output block (a stage page's"), js.indexOf("// The Lineage station's answer"));
// A node of the page, as far as the block uses one: its tag, attributes, children and text
const el = (tag, a, kids) => ({tag, a: a || {}, kids: kids.flat(9).filter((x) => x !== null && x !== undefined && x !== false),
  hidden: !!(a && a.hidden), setAttribute(k, v) { this.a[k] = v; }, addEventListener() {},
  querySelector(sel) { return /\bh2\b/.test(sel) ? find(this, (x) => x.tag === "h2")[0] || null : null; }});
const find = (x, ok) => (typeof x !== "object" ? [] : [...(ok(x) ? [x] : []), ...x.kids.flatMap((k) => find(k, ok))]);
const text = (x) => (typeof x !== "object" ? String(x) : `${x.a.text || ""}${x.kids.map(text).join("")}`);
const t = new Function("el", `const h = (tag, a, ...kids) => el(tag, a, kids);
const section = (title, o, ...kids) => h("section", {id: o.id}, h("div", {}, h("h2", {text: title}), o.note, o.tools), ...kids);
const mask = (s) => s; const maskErr = (s) => s; const enc = (s) => s; const breakable = (s) => s; const size = (n) => n + " B";
const cap = (s) => s[0].toUpperCase() + s.slice(1); const isObj = (v) => !!v && typeof v === "object";
const ago = () => "1 d ago"; const when = () => ""; const runHref = (b, d, i) => "#/run/" + i;
const status = (k, w) => h("span", {text: w}); const none = (w) => h("span", {text: w}); const note = (k, w) => h("p", {text: w});
const idLink = (href, x) => h("a", {text: x}); const link = (href, x) => h("a", {text: x}); const monoLink = link;
const fitName = (x) => h("span", {text: x}); const lfLink = (e, shown) => h("a", {text: shown || e.key});
const viewButton = (b, k, kind, o) => h("button", {text: (o && o.label) || "Play", title: o && o.title});
const watchFit = (w) => w; const fitIds = () => {}; const FILE_WORD = {"manifest.json": "the manifest"};
const IDENTITY = {nurec: ["cameras", "lidar", "epochs"], alpasim: ["traffic", "topology"]};
const identityKeys = (d) => IDENTITY[d] || [];
const valWord = (k, v) => (k === "traffic" && v === "replay" ? "Log replay" : v); const driverSay = (v) => v;
const SENSOR_KEYS = new Set(["cameras", "lidar", "ncore_camera", "mv_views", "views"]);
const camName = (c) => cap(String(c).replace(/^camera_/, "").replace(/_\\d+fov$/, "").replace(/_/g, " "));
${part}; return ioBlock;`)(el);
const kinds = (sec, side) => find(find(sec, (x) => (x.a.class || "").includes(side))[0], (x) => x.tag === "dt")
  .map((x) => [x.a.text, find(sec, (y) => y.kids.includes(x))[0].hidden]);
const R = "01m5wbkec001v842jt6df7y80q", other = {b: "gpu", dir: "autolabel", id: "01m5vq08m002kn4y6bj50tm0s4", step: "Lidar auto-labels"};
const run = t({input: [{k: "Start", v: "depth none", head: true}, {k: "Tracks", run: other, item: {key: `runs/x/run_id=${other.id}/cuboids.json`}},
  {k: "Model", v: "m@1"}, {k: "Video", video: {b: "gpu", key: "runs/a.mp4"}}, {k: "Videos", v: "and 2 more"}],
output: [{k: "Road users", v: "4 tracks", lamp: "ok", head: true}, {k: "Scene", item: {key: `runs/stage=nurec/run_id=${R}/out/last.usdz`}}],
files: 3, has_run_json: true, last: {b: "gpu", dir: "nurec", id: "01m5wf1a0003qakq4wkkcgn5c1", step: "NuRec reconstruction"}},
{page: "run", id: "run-io", key: "k", own: R, dir: "nurec",
  params: {cameras: "camera_front_wide_120fov,camera_cross_left_120fov", lidar: "lidar_top_360fov", epochs: "default"}});
// An AlpaSim run: a value that the run pages say in words reads so, the value as typed in the title; any other is a
// launch key
const sim = t({input: [], output: [], has_run_json: true}, {page: "run", id: "run-io", key: "k5", own: R, dir: "alpasim",
  params: {traffic: "replay", topology: "town_a"}});
const step = t({reads: "Reads a clip", writes: "Writes a scene", input: [], output: []}, {page: "step", id: "stage-io", key: "s"});
// A running run page: its head's outcome row keeps its result file, a saved state row offers Continue, and a key that
// its title shows is no row
const live = t({input: [], output: [{k: "Labels", v: "12 boxes", lamp: "ok", head: true, files: [{b: "gpu", key: `runs/x/run_id=${R}/manifest.json`}]},
  {k: "Saved state", item: {b: "gpu", key: `runs/x/run_id=${R}/resume/state.json`}, resume: true}], state: "running", has_run_json: false},
{page: "run", id: "run-io", key: "k2", own: R, dir: "nurec", params: {lidar: "top"}, titled: new Set(["lidar"]),
  cont: () => el("button", {text: "Continue this run"}, [])});
// A search without hits on its station: the preview's No hits line says the Hits row's word (outSaid), so the row
// keeps only its result file
const nohit = t({subject: {id: R}, input: [], output: [{k: "Hits", v: "No hits (the search ran)", lamp: "idle", head: true,
  files: [{b: "lake", key: `runs/search-query/run_id=${R}/result.json`}]}]},
{page: "step", id: "stage-io", key: "k3", outSaid: true, preview: el("div", {}, [])});
// A row without a value, and a side without a row, are left out; a block with nothing on either side is none
const blank = t({subject: {id: R}, input: [{k: "Scene", v: ""}], output: [], state: "ok", has_run_json: true},
  {page: "step", id: "stage-io", key: "k6"});
// The Latest box's head says the Outcome: its Outcome row (the one with a lamp) keeps only its result file, also in
// other words than the head's; another head row (a caption run's Tags, which the box's head does not say) stays
const boxed = t({subject: {id: R}, input: [], output: [{k: "Road users", v: "PSNR 27.41 dB mean, 22.90 dB worst · 4 tracks",
  lamp: "idle", head: true, files: [{b: "gpu", key: `runs/x/run_id=${R}/quality.json`}]}, {k: "Tags", v: "3 clips", head: true}],
state: "ok"}, {page: "step", id: "stage-io", key: "k7", own: R, outcome: true});
// Lineage before its first build: the chain drawn from the run records alone, without sides that say what the
// station reads and writes; a station whose page says what it is for has no line of them before any run (bare false)
const drawn = t({reads: "Reads every run's record", writes: "Writes the lineage graph", input: [], output: []},
  {page: "step", id: "stage-io", key: "k9", drawn: true, preview: el("div", {class: "io-chain", text: "the chain"}, [])});
const said = t({reads: "Reads a clip", writes: "Writes a scene", input: [], output: []},
  {page: "step", id: "stage-io", key: "k10", bare: false});
// A running run: its lamp says it runs and Files counts what it wrote, so the block has no running line
const running = t({subject: {id: R}, input: [], output: [], state: "running", files: 1,
  say: "Running: its output shows when it ends · 1 file so far"},
{page: "step", id: "stage-io", key: "k8", files: (n) => el("a", {text: `${n} file in Files`}, [])});
console.log(JSON.stringify({blank, boxed: text(boxed), running: text(running), drawn: text(drawn), said,
  drawnHeads: find(drawn, (x) => x.a.class === "io-h").length,
  liveIns: find(live, (x) => /\bio-in\b/.test(x.a.class || "")).length,
  ins: kinds(run, "io-in"), outs: kinds(run, "io-out"), nohit: text(nohit),
  more: find(run, (x) => x.tag === "button" && /Show all/.test(x.textContent || "")).map((x) => x.textContent),
  label: run.a["aria-labelledby"], text: text(run), empty: text(step), live: text(live), liveOuts: kinds(live, "io-out"),
  // the cameras and the lidar in words, their IDs as typed in the title
  sensors: find(run, (x) => x.a.title && /_\d+fov/.test(x.a.title)).map((x) => [x.a.text, x.a.title]),
  words: find(sim, (x) => x.a.title === "replay").map((x) => x.a.text),
  keys: find(sim, (x) => x.tag === "code").map(text),
  files: find(live, (x) => x.tag === "button" && /^Read /.test(x.a.text || "")).map((x) => [x.a.text, x.a.title]),
  // a block that is an h3 itself (o.level 3) has its sides one level under it
  sides: [run, t({subject: {id: R}, input: [{k: "Query", v: "“a car”"}], output: [{k: "Hits", v: "4 hits"}]},
    {page: "step", id: "stage-io-rows", key: "s4", level: 3})]
    .map((x) => find(x, (y) => y.a.class === "io-h").map((y) => y.tag))}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_input_and_output_block_shows_four_rows_a_side_and_states_each_input_once(tmp_path):
    """js/run.js ioBlock. A run page and the Latest box leave out what their head shows, but keep the outcome's result
    files."""
    script = tmp_path / "io.mjs"
    script.write_text(IO_BLOCK_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "run.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["ins"] == [
        ["Tracks", False],
        ["Cameras", False],
        ["Lidar", False],
        ["Model", False],
        ["Video", True],
        ["Videos", True],
    ]
    assert got["outs"] == [["Last run that succeeded", False], ["Scene", False]] and got["more"] == [
        "Show all 6 inputs"
    ]
    assert got["label"] == "run-io-h" and "depth none" not in got["text"] and "4 tracks" not in got["text"]
    assert got["sides"] == [["h3", "h3"], ["h4", "h4"]]
    assert "cuboids.json" in got["text"] and "out/last.usdz" in got["text"]
    assert got["sensors"] == [
        ["Front wide, Cross left", "camera_front_wide_120fov, camera_cross_left_120fov"],
        ["Lidar top", "lidar_top_360fov"],
    ]
    assert got["words"] == ["Log replay"] and got["keys"] == ["town_a"]
    # before any run: one line, no empty sides, no arrow
    assert "Reads a clip; writes a scene." in got["empty"] and "Nothing yet" not in got["empty"]
    assert "↓" not in got["empty"]
    assert got["liveOuts"] == [["Labels", False], ["Saved state", False]]
    # a result file by what it holds, its path in the title
    assert "Read the manifest" in got["live"] and "12 boxes" not in got["live"] and "Continue this run" in got["live"]
    assert got["files"] == [["Read the manifest", "manifest.json"]]
    assert "Not known until" not in got["live"] and got["liveIns"] == 0 and "Lidar" not in got["live"]
    assert got["blank"] is None and "Not recorded" not in got["text"] + got["live"] + got["nohit"]
    assert "quality.json" in got["boxed"] and "PSNR" not in got["boxed"] and "3 clips" in got["boxed"]
    assert "the chain" in got["drawn"] and "Reads" not in got["drawn"] and "Writes" not in got["drawn"]
    assert got["drawnHeads"] == 0 and got["said"] is None
    assert "1 file in Files" in got["running"] and "Running" not in got["running"]
    assert "result.json" in got["nohit"] and "No hits" not in got["nohit"]


IN_KINDS_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const cut = (a, b) => js.slice(js.indexOf(a), js.indexOf(b, js.indexOf(a)));
const kinds = new Function("r", "b", "dir", "isObj", "SEARCH_FACTS",
  cut("  const linked = new Set(", "  const results = resultsSection(") + "; return [...inKinds];");
const isObj = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
const fact = ["WSM controls", "01m65sqdc0000000000000006a", {b: "gpu", dir: "cosmos3", run_id: "01m65sqdc0000000000000006a"}];
const run = (row) => ({io: {input: [row, {k: "Captions", item: {}}]}, results: {facts: [fact, ["Captions", "c1"]]}});
console.log(JSON.stringify([kinds(run({k: "WSM controls", item: {}}), "gpu", "cosmos3", isObj, []),
  kinds(run({k: "WSM controls", item: {}, run: {id: "x"}}), "gpu", "cosmos3", isObj, [])]));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_results_fact_that_links_a_run_stays_when_its_input_row_has_no_run(tmp_path):
    # js/run.js inKinds: a fact that links a run stays
    script = tmp_path / "kinds.mjs"
    script.write_text(IN_KINDS_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "run.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [["Captions"], ["WSM controls", "Captions"]]


def test_a_parent_row_in_a_shared_folder_names_the_parent_s_own_step(fake):
    # runs/transfer/ holds single-view and multiview runs: the step comes from the parent's run.json (run_stage)
    from aws_fakes import R_SIM

    gpu = fake.s3["gpu"].objects
    xkey = run_key("transfer", R_XFER, "run.json")
    x = json.loads(gpu[xkey]) if xkey in gpu else {"stage": "transfer", "run_id": R_XFER}
    gpu[xkey] = json.dumps({**x, "params": {**(x.get("params") or {}), "multiview_checkpoint": "mv"}}).encode()
    key = run_key("alpasim", R_SIM, "run.json")
    doc = json.loads(gpu[key])
    doc["parents"] = [{"stage": "transfer", "run_id": R_XFER}]
    doc.pop("inputs", None)
    gpu[key] = json.dumps(doc).encode()
    step = lambda: [r["run"]["step"] for r in ui.App(fake).run("alpasim", R_SIM)["io"]["input"] if r.get("run")]  # noqa: E731
    assert step() == ["Multiview Transfer"]
    gpu[xkey] = json.dumps({**x, "params": {}}).encode()  # single-view
    assert step() == ["Single-view Transfer"]


def test_a_caption_run_s_block_gives_its_tag_counts_as_output_rows_that_a_run_page_leaves_to_results(fake):
    # marked head, so the run page, whose Results facts give them, does not say them twice
    lake, rid = fake.s3["lake"].objects, ru("cap-tags", 2)
    doc = json.loads(run_json("caption", rid))
    clip = lambda n: f"s3://lake-bucket/clips/source=own/drive_id=d1/window=4s/clip={n:06d}/front.mp4"  # noqa: E731
    doc["inputs"] = [{"name": "clip", "uri": clip(n)} for n in range(3)]
    doc["outputs"] = [
        *({"name": "captions", "uri": clip(n)} for n in range(3)),
        *({"name": "tags", "uri": clip(n)} for n in range(2)),
        {"name": "tags-withheld", "uri": clip(2)},
    ]
    lake[run_key("caption", rid) + "run.json"] = json.dumps(doc).encode()
    r = ui.App(fake).run("caption", rid, "lake")
    facts = {f[0]: f[1] for f in (r.get("results") or {}).get("facts") or [] if isinstance(f, list) and len(f) >= 2}
    want = [(k, facts[k]) for k in ui.IO_OUT_FACTS["caption"] if isinstance(facts.get(k), str)]
    got = [(x["k"], x["v"]) for x in r["io"]["output"] if x["k"] in ui.IO_OUT_FACTS["caption"]]
    assert want == [("Tags", "2"), ("Tags withheld", "1")]
    assert got == want and all(x.get("head") for x in r["io"]["output"] if x["k"] in ui.IO_OUT_FACTS["caption"])


def test_a_tag_field_that_the_model_left_out_is_named_apart_never_as_its_answer(fake):
    # the caption job names a left-out field in the entry's filled, with a no-basis value
    ts = ui.QS.clip_index.tag_schema
    schema = ts.load(extension={})
    tags = ts.read(schema, {"tag_weather": "rain", "tag_road_type": "unknown", "tag_events": []})
    view = ui.tag_view(ts, schema, tags, ["tag_road_type", "tag_events"])
    fields = {f["field"] for g in view["groups"] for f in g["fields"]}
    gone = [x for g in view["groups"] for x in g["not_given"]]
    unstated = [x for g in view["groups"] for x in g["unstated"]]
    assert "tag_weather" in fields and "tag_road_type" not in fields and len(gone) == 2
    assert not set(gone) & set(unstated) and not view["timeline"]
    assert ui.tag_view(ts, schema, tags)["groups"] and all(
        not g["not_given"] for g in ui.tag_view(ts, schema, tags)["groups"]
    )
    # a derived yes-or-no field says where it came from
    seen = ts.read(schema, {"tag_road_users": ["pedestrian"], "tag_has_pedestrians": True})
    got = ui.tag_view(ts, schema, seen, (), ["tag_has_pedestrians"])
    (ped,) = [f for g in got["groups"] for f in g["fields"] if f["field"] == "tag_has_pedestrians"]
    assert ped["from"] == "the road users the model named"
    lake, rid = fake.s3["lake"].objects, ru("cap-filled", 3)
    doc = json.loads(run_json("caption", rid))
    doc["params"] = {**(doc.get("params") or {}), "tags_filled": 2}
    lake[run_key("caption", rid) + "run.json"] = json.dumps(doc).encode()
    facts = {f[0]: f[1] for f in ui.App(fake).run("caption", rid, "lake")["results"]["facts"]}
    assert facts["Tags with left-out fields"] == "2"


LEFT_OUT_EVENTS_JS = r"""
import fs from "node:fs";
const hits = fs.readFileSync(process.argv[2], "utf8");
const part = (a, b) => hits.slice(hits.indexOf(a), hits.indexOf(b));
const h = (tag, attrs, ...kids) => ({tag, attrs: attrs || {}, kids: kids.flat().filter(Boolean), style: {setProperty() {}}});
const m = new Function("$", "h", "mask", `${part("function playFrom(", "// The caption of the camera shown")}
return {clipTimeline};`)(() => null, h, (x) => x);
const texts = (n) => (n && n.attrs ? [n.attrs.text, ...n.kids.flatMap(texts)].filter(Boolean) : []);
const events = [{group: "events", not_given: ["Events"]}, {group: "interactions", not_given: []}];
const row = [{relation: "interaction", kind: "yield", start: 1, end: 2}];
console.log(JSON.stringify({empty: texts(m.clipTimeline({timeline: [], groups: events}, "000003", 4)),
  rows: texts(m.clipTimeline({timeline: row, groups: events}, "000003", 4)),
  none: m.clipTimeline({timeline: [], groups: [{group: "events", not_given: []}]}, "000003", 4)}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_relation_that_the_model_left_out_is_named_with_the_clip_s_time_line(tmp_path):
    # js/hits.js: an empty time line must never read as "nothing happened"
    script = tmp_path / "left_out_events.mjs"
    script.write_text(LEFT_OUT_EVENTS_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "hits.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["empty"] == ["Interactions and events", "Not given by the model: events"]
    assert got["rows"][0] == "Interactions and events" and got["rows"][-1] == "Not given by the model: events"
    assert got["none"] is None


def test_a_hit_card_and_its_caption_table_pick_the_same_chips_in_any_field_order():
    # the card reads the index, the caption table the tags file: both must show the same first chips
    ts = ui.QS.clip_index.tag_schema
    schema = ts.load(extension={})
    tags = ts.index_values(
        schema,
        ts.read(
            schema,
            {"tag_traffic_density": "light", "tag_ego_lateral": "lane_keeping", "tag_scene_complexity": 2},
        ),
    )
    one, back = ui._hit_tags(tags), ui._hit_tags(dict(reversed(list(tags.items()))))
    assert one["tags"] == back["tags"] and "light traffic" in one["tags"]


SEARCH_HERE_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = (a, b) => js.slice(js.indexOf(a), js.indexOf(b));
const drawn = [];
let st = "RUNNING";
const t = new Function("api", "stageIo", "$", "hitsPreview", `let IO_STEP = null;
${part("function stagePreview(", "// QC's preview: the blurred copy")}
${part("let HITS_KEPT", "// The hits of one search, the preview")}
return {stagePreview, showHits, searchBlock, kept: () => HITS_KEPT && HITS_KEPT.id, set: (x) => { IO_STEP = x; }};`)(
  (route, q) => Promise.resolve({info: {status: st, result: {kind: "ok"}, time: "t"}, io: {kind: "run"}}),
  (s, io) => { drawn.push(io); return {}; }, () => ({replaceWith() {}}), () => "hits");
t.set({search: true, io: {subject: {id: "r0", step: "Search query"}, others: 2}});
await t.showHits("r1");
await t.showHits("r2");
const sub = {b: "lake", dir: "search-query", id: "r2", status: "RUNNING", result: {kind: "ok"}};
const kept = [t.kept()];
st = "SUCCEEDED";
await t.showHits("r3");
kept.push(t.kept());
console.log(JSON.stringify({others: drawn.map((x) => x.others), kept,
  answered: t.stagePreview({search: true}, {subject: sub}, {info: {}}), listed: t.stagePreview({search: true}, {subject: sub}, null)}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_search_that_answers_on_the_search_page_shows_its_hits_and_counts_the_one_before(tmp_path):
    # js/pipeline.js showHits: only a search that succeeded is kept (HITS_KEPT), so a redraw does not make the page jump
    script = tmp_path / "search_here.mjs"
    script.write_text(SEARCH_HERE_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "pipeline.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == {"others": [3, 4, 5], "kept": [None, "r3"], "answered": "hits", "listed": None}


IO_EMPTY_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = (a, b) => js.slice(js.indexOf(a), js.indexOf(b));
const h = (tag, a, ...kids) => ({tag, a: a || {}, kids: kids.flat(Infinity).filter((k) => k !== null && k !== undefined),
  addEventListener(ev, fn) { this.on = {...this.on, [ev]: fn}; }, setAttribute() {}, querySelector: () => null});
const said = [];
const t = new Function("h", "mask", "viewButton", "fitName", "none", "status", "section", "note", "watchFit",
  `const ioRows = () => []; const identityRows = () => []; const ioData = () => false;
${part("function ioValue(", "// One side's rows")}
${part("function ioBlock(", "// The Lineage station's answer")}
return {ioValue, ioBlock};`)(h, (x) => x, (b, key, kind, o) => { said.push(o.aria); return null; }, () => null,
  (x) => ({tag: "none", text: x}), () => null, (title, o, ...kids) => h("section", o, ...kids), () => null, (x) => x);
t.ioValue({k: "Blurred video", video: {b: "lake", key: "qc/dr-a/front.mp4"}});
t.ioValue({k: "INPUT_VIDEO", video: {b: "gpu", key: "runs/x/clip.mp4"}});
const empties = (blk) => { const out = []; const walk = (n) => { if (n && n.a) { if (n.a.class === "io-none") out.push(!!n.hidden); n.kids.forEach(walk); } }; walk(blk); return out; };
// The subject's preview finds nothing to show (io-gone): its side, the only one, goes with the block
const sub = t.ioBlock({subject: {id: "r"}}, {page: "step", id: "x", key: "k", preview: h("div", {})});
let gone = null, side = null;
const walk = (n) => { if (n && n.a) { if (n.on && n.on["io-gone"]) gone = n.on["io-gone"]; if (n.a.class === "io-side io-out") side = n; n.kids.forEach(walk); } };
walk(sub);
const before = [!!side && !!side.hidden, !!sub.hidden];
if (gone) gone();
console.log(JSON.stringify({aria: said,
  chain: empties(t.ioBlock({writes: "lineage/"}, {page: "step", id: "x", key: "k", preview: h("div", {})})),
  subject: empties(sub), gone: [...before, !!side && !!side.hidden, !!sub.hidden]}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_an_io_row_s_play_names_its_video_and_a_preview_without_a_subject_keeps_the_empty_line(tmp_path):
    # js/run.js. A preview with no subject (Lineage before any build) shows what the station writes at once
    script = tmp_path / "io_block.mjs"
    script.write_text(IO_EMPTY_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "run.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["aria"] == [
        "Play the blurred video front.mp4 in the viewer",
        "Play the input video clip.mp4 in the viewer",
    ]
    assert got["chain"] == [False] and got["subject"] == [] and got["gone"] == [False, False, True, True]


def test_a_run_of_a_folder_of_several_steps_is_named_by_its_own_run_json_never_by_a_guess(fake):
    # multiview_checkpoint in the params tells the step. Without params it is the folder, not single view
    assert ui.step_name("transfer") == "Transfer" and ui.step_name("cosmos3") == "Cosmos 3"
    assert ui.step_name("nurec") == "NuRec reconstruction"
    gpu, app = fake.s3["gpu"].objects, ui.App(fake)
    for rid, params in ((ru("mv", 1), {"multiview_checkpoint": "nvidia/x"}), (ru("sv", 2), {}), (ru("np", 3), None)):
        doc = json.loads(run_json("transfer", rid))
        doc.pop("params", None)
        if params is not None:
            doc["params"] = params
        gpu[run_key("transfer", rid, "run.json")] = json.dumps(doc).encode()
    steps = [
        app.io_parent_step({"b": "gpu", "dir": "transfer", "run_id": r})
        for r in (ru("mv", 1), ru("sv", 2), ru("np", 3))
    ]
    assert steps == ["Multiview Transfer", "Single-view Transfer", "Transfer"]


def test_an_sft_run_shows_its_loss_its_checkpoints_against_the_base_model_and_its_batch(fake):
    # Tartan mode (the operator's data). Made-up values
    gpu, rid = fake.s3["gpu"].objects, ru("sft1")

    def put(name, body, run=rid):
        gpu[run_key("alpamayo2edgesft", run, name)] = body if isinstance(body, bytes) else json.dumps(body).encode()

    put("run.json", json.loads(run_json("alpamayo2edgesft", rid)))
    put(
        "result.json",
        {"rc": 0, "ngpu": 2, "sec_per_step": 5.0, "recipe_data": "r1/" + "a" * 64, "val_days": ["2026-01-02"]},
    )
    history = [
        {"step": 0, "epoch": 0, "eval_loss": 3.5},
        {"step": 5, "epoch": 0.5, "loss": 20.5, "expert_diffusion": 17.9, "vlm_ce": 2.6, "grad_norm": 128.0},
        {"step": 10, "epoch": 1.0, "eval_loss": 2.4},
        {"step": 10, "train_runtime": 296.7},
    ]
    put("outputs/trainer_state.json", {"global_step": 10, "num_train_epochs": 1, "log_history": history})
    put("outputs/config.yaml", b"trainer:\n  per_device_train_batch_size: 1\n  gradient_accumulation_steps: 4\n")
    put(
        "train.log", b"[x][__main__][INFO] - Starting Alpamayo 2 Edge joint SFT: 40 samples, global batch 8, 1 epochs\n"
    )
    cmp_ = {
        "baseline_mean_min_ade": 0.34,
        "event_selection": {"attempted_events_per_run": 6},
        "comparisons": {
            "checkpoint-10": {
                "sft_mean_min_ade": 0.26,
                "delta_sft_minus_baseline": -0.08,
                "counts": {"events": 6, "paired_event_seed_observations": 12},
                "conclusion": "descriptive_only",
            }
        },
    }
    put("outputs/comparison.json", cmp_)
    for label, seed, ade in (
        ("base", 42, 0.33),
        ("base", 43, 0.35),
        ("checkpoint-10", 42, 0.25),
        ("checkpoint-10", 43, 0.27),
    ):
        put(
            f"outputs/eval/{label}-seed{seed}/eval_results.json", {"eval_min_ade": ade, "eval_generation_coverage": 1.0}
        )
    put("model/checkpoint-10/config.json", {})
    page = ui.App(fake).run("alpamayo2edgesft", rid)
    res = page["results"]
    facts = facts_of(res)
    assert facts["Data"] == "operator data, private" and not res.get("confidential")
    # 10 steps are too few to show learning: the neutral mark everywhere, never a ✓
    nb = "\N{NO-BREAK SPACE}"
    short = f"Checkpoint{nb}10: 0.260{nb}m, \N{MINUS SIGN}0.080{nb}m"
    assert res["status"] == {"kind": "idle", "word": "Too few steps to show learning"}
    assert {**ui.line_sft(cmp_), "said": ""} == {"kind": "idle", "word": "Too few steps", "text": short, "said": ""}
    # with its result.json (line_also), the row names its kind
    assert ui.line_sft(cmp_, {"recipe_data": "r1/x"})["text"] == f"{short} · SFT recipe on your data"
    assert res["lead"][1].startswith("10 training steps are too few to show learning. Checkpoint 10 has the lowest")
    assert facts["Lowest mean minADE"] == "Checkpoint 10, 0.260 m: 0.080 m lower than the base model, lower is better"
    assert facts["Checkpoints"] == "1 (10)" and len(res["lead"]) == 3 and "AlpaSim (Next)" in res["lead"][2]
    # 20 steps or more: the lowest checkpoint in short, never wrapped inside a number
    ck = cmp_["comparisons"]["checkpoint-10"]
    long = {**cmp_, "comparisons": {"checkpoint-60": ck}}
    assert ui.line_sft(long)["word"] == f"Checkpoint{nb}60: 0.260{nb}m, \N{MINUS SIGN}0.080{nb}m"
    assert ui.line_sft({}) is None
    # minADE is lower-better
    assert ui.line_sft(long)["kind"] == "ok"
    for d, kind in ((0.08, "negative"), (0.0, "idle")):
        moved = {"checkpoint-60": {**ck, "delta_sft_minus_baseline": d}}
        assert ui.line_sft({**long, "comparisons": moved})["kind"] == kind
    base, loss, details, drive = res["blocks"]
    assert base["open"] and loss["tight"] and drive["place"] == "next" and f"--a2e-checkpoint-run {rid}" in str(drive)
    # a few steps show no trend: closed, without a chart
    assert loss["columns"] == ["Step", "Epoch", "Loss", "Eval loss", "Expert diffusion", "VLM CE"]
    assert "open" not in loss and "chart" not in loss
    assert [(i["name"], i["cells"]) for i in loss["items"]] == [
        ("0", ["0.00", "", "3.50", "", ""]),
        ("5", ["0.50", "20.50", "", "17.90", "2.60"]),
        ("10", ["1.00", "", "2.40", "", ""]),
    ]
    assert "open" not in details and facts_of(details)["Global batch"] == "8 (1 per GPU × 4 accumulation × 2 GPUs)"
    assert (facts_of(details)["Train samples"], facts_of(details)["Validation windows"]) == ("40", "6")
    assert base["columns"] == ["Model", "Mean minADE", "vs base", "Seed 42", "Seed 43", "Coverage"]
    assert [(i["name"], i["cells"]) for i in base["items"]] == [
        ("Base model", ["0.340 m", "", "0.330 m", "0.350 m", "100%"]),
        ("Checkpoint 10", ["0.260 m", "\N{MINUS SIGN}0.080 m", "0.250 m", "0.270 m", "100%"]),
    ]
    assert facts_of(base)["Conclusion"].startswith("Descriptive only")
    inp, out = page["io"]["input"], page["io"]["output"]
    assert {"k": "Data", "v": "operator data, private"} in inp and {"k": "Validation days", "v": "2026-01-02"} in inp
    assert any(x["k"] == "Checkpoints" and x["v"] == "1 (10)" for x in out)
    # PhysicalAI-AV mode is confidential. The runner times no warm-up step: neutral, never a caution
    chk = ru("sft2")
    put("run.json", json.loads(run_json("alpamayo2edgesft", chk)), chk)
    short = {"rc": 0, "ngpu": 8, "steps": 3, "sec_per_step_partial": 4.0, "loss_first": 3.3, "loss_last": 3.7}
    put("result.json", {**short, "dataset_rev": "b" * 40}, chk)
    res = ui.App(fake).run("alpamayo2edgesft", chk)["results"]
    assert res["status"] == {"kind": "idle", "word": "Too few steps to measure speed"}
    assert ui.line_sft_check(short)["kind"] == "idle" and res["lead"][0].startswith("A 3-step check")
    assert res["confidential"] and facts_of(res)["Data"] == "confidential (PhysicalAI-AV)"
    assert facts_of(res)["Steps trained"] == "3" and "Time per training step" not in facts_of(res)
    assert [b["title"] for b in res["blocks"] if b.get("place") == "next"][0] == "Measure the time per step"
    # an unreadable result.json fails closed, with the tag
    put("result.json", b"not json")
    res = ui.App(fake).run("alpamayo2edgesft", ru("sft1"))["results"]
    assert res["confidential"] and "Loss at each step" in [b["title"] for b in res["blocks"]]


def test_a_full_recipe_sft_run_is_a_confidential_training_that_keeps_its_model(fake):
    # launch alpamayo-bench --full-recipe (config sft_joint, no recipe data). Made-up values
    gpu, rid = fake.s3["gpu"].objects, ru("sftfull")

    def put(name, body):
        gpu[run_key("alpamayo2edgesft", rid, name)] = json.dumps(body).encode()

    put("run.json", {**json.loads(run_json("alpamayo2edgesft", rid)), "params": {"config": "sft_joint", "recipe": ""}})
    result = {"rc": 0, "ngpu": 8, "config": "sft_joint", "steps": None, "sec_per_step": 2.0, "dataset_rev": "c" * 40}
    put("result.json", {**result, "eval_s": 600, "comparison": "outputs/comparison.json"})
    put("outputs/trainer_state.json", {"global_step": 300, "log_history": [{"step": 300, "epoch": 3.0, "loss": 1.5}]})
    ck = {"sft_mean_min_ade": 0.3, "delta_sft_minus_baseline": -0.04}
    put("outputs/comparison.json", {"baseline_mean_min_ade": 0.34, "comparisons": {"checkpoint-300": ck}})
    put("model/checkpoint-300/config.json", {})
    res = ui.App(fake).run("alpamayo2edgesft", rid)["results"]
    assert res["confidential"] and facts_of(res)["Data"] == "confidential (PhysicalAI-AV)"
    assert res["status"]["kind"] == "ok" and res["lead"][0].startswith("A training of Alpamayo 2 Edge on PhysicalAI-AV")
    titles = [b["title"] for b in res["blocks"]]
    assert {"Base model and checkpoints (minADE)", "Drive the trained model in AlpaSim"} <= set(titles)
    assert "Train on your own data" not in titles and "Measure the time per step" not in titles
    row = next(r for r in ui.App(fake).step("training")["runs"] if r["run_id"] == rid)
    assert row["group"] == "sft" and row["result"]["text"] == "Full SFT recipe on PhysicalAI-AV"
    # the progress bar may time no step at steady speed: a partial time is no warning
    put(
        "result.json",
        {**result, "sec_per_step": None, "sec_per_step_partial": 2.5, "comparison": "outputs/comparison.json"},
    )
    word = ui.App(fake).run("alpamayo2edgesft", rid)["results"]["status"]["word"]
    assert word == "Checkpoint 300: 0.300 m minADE, −0.040 m from base"
    # torchrun's rank prefix and its bare ChildFailedError line are not the reason
    put("result.json", {**result, "rc": 1})
    gpu[run_key("alpamayo2edgesft", rid, "train.log")] = (
        b"[rank2]: ValueError: a made-up reason\ntorch.distributed.elastic.multiprocessing.errors.ChildFailedError: \n"
    )
    res = ui.App(fake).run("alpamayo2edgesft", rid)["results"]
    assert (
        res["status"]["kind"] == "failed" and res["headline"] == "The training stopped on ValueError: a made-up reason"
    )


def test_a_nurec_run_s_list_line_is_its_psnr():
    q = {"aggregated": {"psnr_db": {"mean": 27.41, "min": 24.1}, "ssim": {"mean": 0.912}}}
    # no limit for PSNR: never a ✓ with no reference
    assert ui_results.line_nurec(q) == {
        "kind": "idle",
        "word": "PSNR 27.41\u00a0dB",
        "text": "worst 24.10\u00a0dB \u00b7 SSIM 0.912",
    }
    assert (
        ui_results.line_nurec({"aggregated": {}}) is None
        and ui_results.results_spec("nurec", {})["line_file"] == "quality.json"
    )
    # never a green PSNR for a scene without road users
    assert ui_results.line_nurec_params({"scene_tracks": "0"}) == {"kind": "caution", "word": "No road users"}
    assert ui_results.line_nurec_params({"scene_tracks": "4", "recon_quality": "measured"}) is None


def test_a_measured_nurec_run_without_its_quality_json_still_reads():
    # quality.json missing or unreadable: never a KeyError on the block's missing status
    run = {"params": {"scene_tracks": "4", "recon_quality": "measured"}}
    for q in (None, b"not json"):
        res = ui.read_nurec({"run.json": run, **({"quality.json": q} if q else {})}, {"names": set()})
        assert res["status"] == {"kind": "ok", "word": "4 tracks"} and "status" not in res["blocks"][0]


def test_an_alpasim_run_s_driver_facts_keep_their_copy_and_link():
    # a copy or a link is a fact's third item
    gym = ru("gym")
    doc = {
        "params": {
            "driver": "alpamayo1_5",
            "driver_source": "plugin",
            "driver_plugin_dist": "my-driver",
            "driver_plugin_sha256": "a" * 64,
        },
        # pai_find_run: the stage's run folder
        "inputs": [{"name": "alpagym_driver", "uri": f"s3://gpu-bucket/{layout.run_prefix('alpagym', gym)}driver/"}],
    }
    facts = {f[0]: f for f in ui.read_alpasim({}, {"doc": doc, "names": set()})["facts"]}
    assert facts["Driver"][1] == "Alpamayo (1.5) from AlpaGym, a driver plugin"
    assert facts["Plugin sha256"][2] == {"copy": "a" * 64}
    assert facts["Driver weights"][2] == {"b": "gpu", "dir": "alpagym", "run_id": gym}
    # run_alpasim.sh ALPAGYM_RUN: no plugin
    plain = {"params": {"driver": "alpamayo1_5"}, "inputs": doc["inputs"]}
    facts = {f[0]: f for f in ui.read_alpasim({}, {"doc": plain, "names": set()})["facts"]}
    assert facts["Driver"][1] == "Alpamayo (1.5) from AlpaGym"
    # run_alpasim.sh A2E_CHECKPOINT_RUN
    key = f"{layout.run_prefix('alpamayo2edgesft', ru('sft'))}model/checkpoint-33"
    tuned = {"params": {"driver": "alpamayo2_edge_1cam", "a2e_checkpoint": key}}
    facts = {f[0]: f for f in ui.read_alpasim({}, {"doc": tuned, "names": set()})["facts"]}
    assert facts["Driver"][1] == "Alpamayo (2 Edge) on the front-wide camera, fine-tuned (checkpoint 33)"
    # <driver>@alpagym:<run-id> links the weights also without the input
    doc = {"params": {"driver": f"alpamayo1_5@alpagym:{gym}"}}
    facts = {f[0]: f for f in ui.read_alpasim({}, {"doc": doc, "names": set()})["facts"]}
    assert facts["Driver"][1] == "Alpamayo (1.5) from AlpaGym"
    assert facts["Driver weights"][2] == {"b": "gpu", "dir": "alpagym", "run_id": gym}
    facts = {
        f[0]: f for f in ui.read_alpasim({}, {"doc": {"params": {"driver": "alpamayo1_5"}}, "names": set()})["facts"]
    }
    assert facts["Driver"][1] == "Alpamayo (1.5)" and "Driver weights" not in facts


def test_a_nurec_scene_s_workbench_lines_go_to_the_page_s_commands(fake):
    # a command block, not an open part with an intro under Next
    rid, gpu = ru("nr-view"), fake.s3["gpu"].objects
    gpu[run_key("nurec", rid, "run.json")] = run_json("nurec", rid)
    gpu[run_key("nurec", rid, "output/pai/artifacts/last.usdz")] = b"u"
    blocks = ui.App(fake).run("nurec", rid)["results"]["blocks"]
    (view,) = [b for b in blocks if b.get("place") == "commands"]
    assert [c.split()[:4] for c in view["commands"]] == [
        ["pai", "desktop", "open", "nurec-view"],
        ["pai", "desktop", "open", "alpasim-drive"],
    ]
    assert len(view["notes"]) == len(view["commands"]) and not [b for b in blocks if b.get("place") == "next"]


def test_a_harvest_run_and_an_asset_swap_say_what_they_harvested_and_swapped(fake):
    # scripts/run_nurec.sh HARVEST=1 NUREC_RUN=…, then AlpaSim with ASSET_SWAP. Made-up values
    rid, src, gpu = ru("harvest"), ru("scene"), fake.s3["gpu"].objects
    link = lambda r: {"b": "gpu", "dir": "nurec", "run_id": r}  # noqa: E731
    usdz = f"s3://gpu-bucket/{run_key('nurec', rid, 'repackaged/repackaged.usdz')}"
    doc = {
        **json.loads(run_json("nurec", rid, parents=[("nurec", src)])),
        "params": {"harvest": "1", "harvest_only": "1", "harvest_tracks": "7,9"},
        "outputs": [{"name": "repackaged_usdz", "uri": usdz}],
    }
    gpu[run_key("nurec", rid, "run.json")] = json.dumps(doc).encode()
    for f in (
        "output/pai/artifacts/last.usdz",
        "repackaged/repackaged.usdz",
        *(
            f"harvest/assets/car/7/{n}"
            for n in (
                "gaussians.ply",
                "3d_lifted.mp4",
            )
        ),
    ):
        gpu[run_key("nurec", rid, f)] = b"x"
    page = ui.App(fake).run("nurec", rid)
    blocks = {b["title"]: b for b in page["results"]["blocks"]}
    got = blocks["Asset harvest"]
    assert "Reconstruction quality" not in blocks and got["status"] == {"kind": "ok", "word": "1 asset"}
    # no start of a training it did not run
    assert page["results"]["status"] == got["status"] and page["start"] == []
    assert "Start" not in {x["k"] for x in page["io"]["input"]}
    assert ui_results.line_nurec_params(doc["params"]) == {"kind": "idle", "word": "Assets harvested"}
    assert got["facts"][0] == ["Run", f"Harvest assets only, from the scene of nurec/{src}", link(src)]
    assert facts_of(got) | {"Run": ""} == {
        "Run": "",
        "Tracks": "7, 9",
        "Assets": "1 PLY file, one per object, in harvest/assets/",
        "Scene with the assets": "repackaged/repackaged.usdz",
    }
    assert [(it["name"], it["cells"], len(it["files"])) for it in got["items"]] == [("7", ["car"], 1)]
    assert got["notes"] == ["No asset of track 9: no view passed the parser's checks (harvest.log)"]
    # the Step Asset harvest, which Runs filters apart
    rows = {r["run_id"]: r.get("step_label") for r in ui.App(fake).step("reconstruction")["runs"]}
    assert rows.pop(rid) == ui.HARVEST_STEP == "Asset harvest" and rows and not any(rows.values())
    plain = ru("plain")
    gpu[run_key("nurec", plain, "run.json")] = run_json("nurec", plain)
    assert page["step_label"] == ui.HARVEST_STEP and "step_label" not in ui.App(fake).run("nurec", plain)
    (assets,) = [x for x in page["io"]["output"] if x["k"] == "Assets"]
    assert assets["browse"] == {"b": "gpu", "key": run_key("nurec", rid, "harvest/assets/")}
    (swap,) = [n for n in page["next"] if n["label"] == "AlpaSim with a harvested asset"]
    assert swap["params"] == {"SCENE_USDZ": usdz} and [x["key"] for x in swap["named"]] == ["ASSET_SWAP"]
    sim = {"params": {"asset_swap": "4:7", "asset_swap_scale": "1.3"}, "parents": [{"stage": "nurec", "run_id": rid}]}
    facts = {f[0]: f for f in ui.read_alpasim({}, {"doc": sim, "names": set()})["facts"]}
    assert facts["Asset swap"] == ["Asset swap", f"Object 4 → asset 7 · scale 1.3 · assets of nurec/{rid}", link(rid)]
    # no swap: the render shows none
    plain = {"params": {}, "inputs": [{"name": "scene_usdz", "uri": usdz}]}
    assert ui.HARVESTED_NOT_SHOWN in ui.read_alpasim({}, {"doc": plain, "names": set()})["notes"]


def test_an_annotation_run_names_its_box_colours():
    legend = ui._box_legend(["autolabel", "ground_truth"])
    assert legend.startswith("Car red") and legend.endswith("Other classes white · Ground truth magenta")
    assert "Ground truth" not in ui._box_legend(["autolabel"])


def test_an_annotation_run_says_its_lidar_from_above_or_why_it_has_none():
    # render_overlays.py: render.json bev sums up bev.mp4, or is null with the warning bev:<Error>
    src = (ROOT / "scripts/annotation/render_overlays.py").read_text()
    for text in (
        '"bev": bev,',
        '"video": out.name,',
        '"lidar_id": doc.get("lidar_id"),',
        '"range_m": overlay.BEV_RANGE_M,',
        '"frames_without_points": empty,',
        'f"bev:{type(e).__name__}"',
        'a.out / "bev.mp4"',
    ):
        assert text in src, text
    render = {"sources": ["autolabel"], "frames": 100, "videos": [{"boxes": 260}, {"boxes": 1}], "warnings": []}
    bev = {
        "video": "bev.mp4",
        "frames": 100,
        "fps": 10,
        "cameras": ["camera_front_wide_120fov"],
        "lidar_id": "lidar_top",
        "range_m": 50.0,
        "boxes": 300,
        "frames_without_points": 2,
    }
    res = ui_results.read_annotation({"render.json": {**render, "bev": bev}}, {})
    facts = {f[0]: f[1] for f in res["facts"]}
    # the lidar in words, its ID in the title
    assert ["Lidar from above", "Lidar top · 300 boxes · ±50 m", {"title": "lidar_top"}] in res["facts"]
    assert facts["Frames without lidar points"] == "2"
    assert any(a.startswith("Lidar from above (bev.mp4)") for a in res["about"]) and res["warnings"] == []
    # a failed drawing keeps the camera videos' facts
    none = ui_results.read_annotation(
        {"render.json": {**render, "bev": None, "warnings": ["bev:CalledProcessError"]}}, {}
    )
    assert "Lidar from above" not in dict(none["facts"]) and dict(none["facts"])["Review videos"] == "2"
    assert not any("bev.mp4" in a for a in none.get("about", []))
    assert none["warnings"] == ["The lidar from above (bev.mp4) was not drawn: CalledProcessError"]
    # another video name is not this run's file
    assert "Lidar from above" not in dict(
        ui_results.read_annotation({"render.json": {**render, "bev": {**bev, "video": "../x.mp4"}}}, {})["facts"]
    )
    out = ui.finish_results(none, "gpu", run_key("annotation", ru("ann")), set(), [])
    assert out["warnings"] == none["warnings"]


# js/cams.js camSet over an annotation run's folder: the review videos and bev.mp4 are one moment
REVIEW_SET_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const [views, pool] = JSON.parse(fs.readFileSync(0, "utf8"));
const order = /^const VIEW_ORDER = .*$/m.exec(js)[0];
const part = js.slice(js.indexOf("// --- Which videos"), js.indexOf("// --- The player"));
const [camSet, isBev] = new Function("VIEWS", `const views = () => VIEWS; ${order}\n${part}; return [camSet, isBev];`)(views);
const set = camSet(pool[0], [], pool);
console.log(JSON.stringify({set: set && set.map((m) => m.cam),
  bev: ["bev", "lidar_bev_lidar_top", "bevy", "camera_bev", "lidar_top"].map(isBev)}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_output_player_plays_an_annotation_runs_lidar_from_above_after_its_cameras(tmp_path):
    run = f"runs/stage=annotation/dt=2026-12-18/run_id={ru('ann')}/"
    keys = [f"{run}bev.mp4", f"{run}ring_front_center.mp4", f"{run}camera_front_wide_120fov.mp4"]
    script = tmp_path / "review_set.mjs"
    script.write_text(REVIEW_SET_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "cams.js")],
        input=json.dumps([ui.C3.VIEWS, [{"b": "gpu", "key": k} for k in keys]]),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["set"] == ["camera_front_wide_120fov", "ring_front_center", "bev"]
    assert got["bev"] == [True, True, False, False, False]


# js/dom.js h() and js/hits.js posterImg on a stand-in document
POSTER_IMG_JS = r"""
import fs from "node:fs";
const [dom, hits] = process.argv.slice(2).map((f) => fs.readFileSync(f, "utf8"));
const part = (s, a, b) => s.slice(s.indexOf(a), s.indexOf(b));
const document = {createElement: (tag) => ({tag, attrs: {}, setAttribute(k, v) { this.attrs[k] = v; },
  addEventListener() {}, append() {}})};
const posterImg = new Function("document", `${part(dom, "const LOOPBACK_APP", "function svg(")}
${part(hits, "function posterImg", "function showPoster")}; return posterImg;`)(document);
const img = posterImg(fs.readFileSync(0, "utf8"));
console.log(JSON.stringify(img.src || img.attrs.src));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_row_of_the_set_shows_the_frame_that_its_card_drew(tmp_path):
    # never the "#/" that the link filter of h() gives a data: URL (a broken image)
    script = tmp_path / "poster_img.mjs"
    script.write_text(POSTER_IMG_JS)
    frame = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ=="
    js = ui.STATIC / "js"
    r = subprocess.run(
        ["node", str(script), str(js / "dom.js"), str(js / "hits.js")],
        input=frame,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == frame


# --- run page and Training list: the Alpamayo performance benches -----------------------------------------------------
def test_a_bench_run_s_page_says_what_it_measured_and_what_a_bench_cannot_tell():
    read = lambda r: ui.read_perf_bench({"result.json": r}, {})["status"]  # noqa: E731
    assert read({"rc": 0, "sec_per_step": 4.2, "ngpu": 8, "oom": False}) == {"kind": "ok", "word": "4.2 s/step"}
    assert read({"rc": 1, "oom": True, "sec_per_step_partial": 5.0}) == {"kind": "failed", "word": "Out of memory"}
    assert read({"rc": 0, "sec_per_step_partial": 5.0})["kind"] == "caution"
    recipe = {"rc": 0, "sec_per_step": 3.6, "ngpu": 8, "oom": False, "train_s": 200}
    first, details = ui.read_perf_bench({"result.json": recipe}, {"prefix": run_key("alpamayo15", ru("b1"))})["blocks"]
    assert "on 8 GPUs" in first["lead"][0] and first["open"] and first["lead"][-1] == ui.BENCH_LIMIT
    assert first["lead"][1] == "It ran: at this speed, 1,000 steps take about 1 h 0 min on 8 GPUs, 8.0 GPU-hours"
    assert [shlex.split(c) for c in first["commands"]] == [
        [*cli("launch", "alpamayo-bench"), "--alpamayo-version", "1.5", "--types", "<type>"]
    ]
    assert "open" not in details and ["Training time", "3 min 20 s"] in details["facts"]
    # the 2 Super cost bench does not check its inference: a traceback in infer.log makes it a caution
    lora = {"mode": "lora", "bs": 1, "ok": True, "sec_per_step": 2.5, "all_step_times": [4.0, 2.5, 2.5, 2.5]}
    lora |= {"peak_mem_gb": 60.0, "trainable_params": 20_000_000, "total_params": 30_000_000_000}
    docs = {ui.BENCH_LORA: lora, "timing.json": {"inference_wall_s": 95, "setup_s": 30}}
    cost = ui.read_perf_bench(docs, {})
    first, details = cost["blocks"]
    assert cost["status"] == {"kind": "ok", "word": "2.5 s/step"}
    assert first["lead"][0].startswith("A cost bench: 4 LoRA training steps of batch 1 on synthetic input")
    assert ["Peak GPU memory", "60 GB, lower is better"] in first["facts"]
    assert ["Inference, one clip", "1 min 35 s, with the load of the model and the clip"] in first["facts"]
    assert ["Trained weights", "20.0 M of 30.0 B (0.067 %)"] in details["facts"]
    log = {"text": "Traceback (most recent call last):\nRuntimeError: no clip"}
    assert ui.read_perf_bench({**docs, ui.BENCH_INFER_LOG: log}, {})["status"]["word"] == "2.5 s/step, inference failed"
    oom = {"ok": False, "error": "torch.OutOfMemoryError: CUDA out of memory"}
    assert ui.read_perf_bench({ui.BENCH_LORA: oom}, {})["status"] == {"kind": "caution", "word": "Out of memory"}


def test_a_failed_bench_out_of_memory_says_so_everywhere_and_plans_a_larger_gpu_type(fake):
    # the record names no reason, result.json does. The rerun is a plan, never --yes. Made-up values
    gpu, rid = fake.s3["gpu"].objects, ru("boom")
    gpu[run_key("alpamayo1", rid, "run.json")] = run_json("alpamayo1", rid, "FAILED")
    gpu[run_key("alpamayo1", rid, "result.json")] = json.dumps({"rc": 1, "oom": True, "ngpu": 8}).encode()
    rows = {r["run_id"]: r for r in ui.App(fake).step("training")["runs"] if r["group"] == "benches"}
    assert rows[rid]["result"] == {"kind": "failed", "word": "Out of memory", "text": "SFT recipe on 8 GPUs"}
    res = ui.App(fake).run("alpamayo1", rid)["results"]
    assert res["status"]["word"] == "Out of memory" and res["headline"].startswith("It ran out of GPU memory")
    assert shlex.split(res["rerun"]["cmd"]) == [
        *cli("launch", "alpamayo-bench"),
        *("--alpamayo-version", "1", "--types", "<type>"),
    ]
    assert "commands" not in res["blocks"][0]


def test_training_lists_each_bench_s_time_per_step_and_says_that_a_bench_does_not_drive(fake):
    # the cost bench reads result2-lora.json, a recipe bench result.json
    gpu, cost, recipe = fake.s3["gpu"].objects, ru("bc1"), ru("br1", -1)
    final_record(fake, "alpamayo2super", cost, job="alpamayo2")
    final_record(fake, "alpamayo15", recipe)
    gpu[run_key("alpamayo2super", cost, ui.BENCH_LORA)] = json.dumps(
        {"ok": True, "sec_per_step": 2.5, "peak_mem_gb": 60.0}
    ).encode()
    gpu[run_key("alpamayo15", recipe, "result.json")] = json.dumps({"rc": 0, "sec_per_step": 3.6, "ngpu": 8}).encode()
    page = ui.App(fake).step("training")
    rows = {r["run_id"]: r["result"] for r in page["runs"] if r["group"] == "benches"}
    assert rows[cost] == {"kind": "ok", "word": "2.5 s/step", "text": "LoRA on one GPU, 60 GB peak memory"}
    assert rows[recipe] == {"kind": "ok", "word": "3.6 s/step", "text": "SFT recipe on 8 GPUs"}
    lead = next(g["lead"] for g in page["groups"] if g["id"] == "benches")
    assert "no driving score, no video" in lead
