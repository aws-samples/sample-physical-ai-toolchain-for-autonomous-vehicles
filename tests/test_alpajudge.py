"""AlpaJudge on the Alpamayo 2 Edge bench, scripts/alpajudge/judge.py (docs/design/alpamayo2-edge.md D12)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import types

import numpy as np
import pytest

import cfn
from helpers import code_only, load_module, run_bash
from test_alpamayo2_edge import REASONING, _make_set, _samples

ROOT = cfn.REPO_ROOT
CLIP = "1ae17e2a-bc07-4e57-a04b-e9d5a372cd1e"
REFERENCE = "REFERENCE-TEXT-OF-THE-EVENT"
HISTORY = (
    "  Longitudinal: [-1.6,0.0) Gentle Deceleration\n  Lateral: [-1.6,0.0) Go Straight\n  Lane: [-1.6,0.0) Lane Keep"
)
FUTURE = HISTORY.replace("[-1.6,0.0)", "[0.0,6.4)")


def _judge():
    return load_module("alpajudge_judge", ROOT / "scripts/alpajudge/judge.py")


class _T:
    """torch.from_numpy(...).permute(...).contiguous() of rf_frames, on numpy."""

    def __init__(self, a):
        self.a = a

    def permute(self, *axes):
        return _T(np.transpose(self.a, axes))

    def contiguous(self):
        return self


def _fake_torch(monkeypatch, rb=None, rf=None):
    """Fake torch and alpajudge. rb(samples) gives the probabilities, rf records each call's kwargs."""
    cuda = types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(cuda=cuda, bfloat16="bf16", from_numpy=_T, autocast=lambda **k: contextlib.nullcontext()),
    )
    monkeypatch.setitem(sys.modules, "alpajudge", types.SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "alpajudge.reference_based",
        types.SimpleNamespace(
            load_reference_based=lambda *a, **k: ("rb-model", "rb-tokenizer"),
            score_reference_based=lambda m, t, samples, batch_size: types.SimpleNamespace(tolist=lambda: rb(samples)),
        ),
    )

    def score_rf(model, processor, **kw):
        rf.append(kw)
        return types.SimpleNamespace(overall=0.7, action=0.6, component=0.85, subscores={"action_safe": 0.9})

    monkeypatch.setitem(
        sys.modules,
        "alpajudge.reference_free",
        types.SimpleNamespace(
            load_reference_free=lambda *a, **k: ("rf-model", "rf-processor"), score_reference_free=score_rf
        ),
    )


def _row(**kw) -> dict:
    texts = [f"{REASONING} {k}" for k in range(6)]
    texts[1] = "<NOMINAL>"
    return {"cot": [[texts]], "best": 2, "t0_us": 5_000_000, "candidates": 6, **kw}


def test_rb_scores_each_text_against_its_events_reference_and_leaves_out_nominal_texts(tmp_path, monkeypatch, capsys):
    """An event without a reference gets no score, and the log has counts only."""
    j, seen = _judge(), []
    _fake_torch(monkeypatch, rb=lambda samples: (seen.extend(samples), [0.1 * (n + 1) for n in range(len(samples))])[1])
    out = tmp_path / "out"
    out.mkdir()
    other = "2be17e2a-bc07-4e57-a04b-e9d5a372cd1e"
    (out / "samples.jsonl").write_text(
        "\n".join(
            json.dumps(r)
            for r in (
                _row(clip_id=CLIP),
                _row(clip_id=other),
                {"clip_id": CLIP, "t0_us": 7_000_000, "error": "KeyError: x"},
            )
        )
    )
    (out / "result.json").write_text(json.dumps({"status": "measured"}))
    events = tmp_path / "events.json"
    events.write_text(
        json.dumps(
            [
                {"clip_id": CLIP, "t0_relative": 5_000_000, "nav_text": "Go", "cot": REFERENCE},
                {"clip_id": other, "t0_relative": 5_000_000, "nav_text": "Go"},
            ]
        )
    )
    args = ["bench", "--ckpt", "c", "--out", str(out), "--events", str(events)]
    assert j.main([*args, "--record", "alpajudge_rev=" + "a" * 40]) == 0
    log = capsys.readouterr()
    assert REASONING not in log.out + log.err and REFERENCE not in log.out + log.err
    assert [s["question"] for s in seen] == [j.QUESTION] * 5 and {s["answer"] for s in seen} == {REFERENCE}
    assert [s["student"] for s in seen] == [f"{REASONING} {k}" for k in (0, 2, 3, 4, 5)]
    first, second = [json.loads(x) for x in (out / "judge.jsonl").read_text().splitlines()]
    assert first["rb"] == [0.1, None, 0.2, 0.3, 0.4, 0.5] and first["rb_best"] == 0.2 and first["nominal"] == [1]
    assert (first["rb_max"], first["rb_mean"], first["rf_skipped"]) == (
        0.5,
        0.3,
        "no meta-action text (PhysicalAI-AV events)",
    )
    assert "rb" not in second and second["reference"] is False
    block = json.loads((out / "result.json").read_text())["judge"]
    assert (block["status"], block["rb"], block["rf"]["scored"]) == (
        "scored",
        {"scored": 1, "mean": 0.3, "best_mean": 0.2},
        0,
    )
    assert (block["nominal_skipped"], block["no_reference"], block["alpajudge_rev"]) == (2, 1, "a" * 40)


def test_rf_scores_a_sample_with_meta_action_text_on_its_front_frames_at_the_judges_offsets(tmp_path, monkeypatch):
    """RB uses the sample's reference_cot. The set check refuses one meta-action text without the other, or a line
    without a category."""
    j, lib, calls = _judge(), _samples(), []
    _fake_torch(monkeypatch, rb=lambda samples: [0.5] * len(samples), rf=calls)
    root = _make_set(tmp_path / "set", ids=("s1",))
    doc = json.loads((root / "s1/sample.json").read_text())
    doc.update(reference_cot=REFERENCE, meta_action_history=HISTORY, meta_action_future=FUTURE)
    (root / "s1/sample.json").write_text(json.dumps(doc))
    data, sha, _ = lib.check_local(root)
    (root / "manifest.json").write_bytes(data)
    out = tmp_path / "out"
    out.mkdir()
    (out / "samples.jsonl").write_text(json.dumps(_row(sample_id="s1", t0_us=doc["t0_us"])) + "\n")
    assert (
        j.main(["bench", "--ckpt", "c", "--out", str(out), "--samples", str(root), "--samples-ref", f"set1/{sha}"]) == 0
    )
    line = json.loads((out / "judge.jsonl").read_text())
    assert line["rb"] == [0.5, None, 0.5, 0.5, 0.5, 0.5] and line["rf_best"] == 0.7 and line["rf"][1] is None
    assert [c["rationale"] for c in calls] == [f"{REASONING} {k}" for k in (0, 2, 3, 4, 5)]
    by = {c["name"]: c["frames"] for c in doc["cameras"]}
    for key, name in (
        ("front_wide_frames", "CAMERA_FRONT_WIDE_120FOV"),
        ("front_tele_frames", "CAMERA_FRONT_TELE_30FOV"),
    ):
        want = [lib.decode_frame(root / "s1" / by[name][lib.offsets(name).index(o)]["file"]) for o in j.RF_OFFSETS_US]
        assert np.array_equal(calls[0][key].a, np.stack(want).transpose(0, 3, 1, 2)), key
    assert (calls[0]["meta_action_history"], calls[0]["meta_action_future"]) == (HISTORY, FUTURE)
    assert json.loads((out / "result.json").read_text())["judge"]["rf"] == {"scored": 1, "mean": 0.7, "best_mean": 0.7}
    for bad in ({"meta_action_future": None}, {"meta_action_history": "Speed: [0.0,1.0) Fast"}):
        with pytest.raises(lib.BadSet, match="meta_action"):
            lib.check_doc({k: v for k, v in {**doc, **bad}.items() if v is not None}, "s1")


def test_the_set_check_says_rf_only_for_a_sample_that_the_judge_scores():
    """pai data upload-samples: with one RF frame a uniform fill, the judge skips RF."""
    j, lib = _judge(), _samples()
    assert lib.RF_CAMERAS == j.RF_CAMERAS
    base = {"sample_id": "s1", "t0_us": 4_000_000, "logged_future_xyz": [], "calibration": {}}
    both = {**base, "reference_cot": REFERENCE, "meta_action_history": HISTORY, "meta_action_future": FUTURE}
    for doc, want in (
        (both, "judge RB and RF"),
        ({**both, "uniform_cameras": ["CAMERA_CROSS_LEFT_120FOV"]}, "judge RB and RF"),
        (
            {**both, "uniform_cameras": ["CAMERA_FRONT_TELE_30FOV"]},
            "judge RB (RF skipped: FRONT_TELE_30FOV is a uniform fill)",
        ),
        (
            {**{k: v for k, v in both.items() if k != "reference_cot"}, "uniform_cameras": list(j.RF_CAMERAS)},
            "judge none (RF skipped: FRONT_WIDE_120FOV, FRONT_TELE_30FOV is a uniform fill)",
        ),
        (base, "judge none"),
    ):
        assert lib.summary([doc], "sha")[1].endswith(want), (doc.get("uniform_cameras"), want)


def test_the_judge_block_and_run_json_carry_each_checkpoint_s_score_contract(tmp_path, monkeypatch):
    """The digests become the run.json params that the benchmarks read (metric_contract.py JUDGE_PARAMS). An RF
    config without the fields has no RF contract."""
    j = _judge()
    _fake_torch(monkeypatch, rb=lambda samples: [0.5] * len(samples))
    ckpt, out = tmp_path / "ckpt", tmp_path / "out"
    rf = {
        "score_contract": "rubric_v1_made_up",
        "prompt_contract_sha256": "1" * 64,
        "teacher_prompt_sha256": "2" * 64,
        "student_prompt_sha256": "3" * 64,
        "hidden_size": 8,
    }
    for sub, doc in (("reference-based", {"model_type": "made-up"}), ("reference-free", rf)):
        (ckpt / sub).mkdir(parents=True)
        (ckpt / sub / "config.json").write_text(json.dumps(doc))
    out.mkdir()
    (out / "samples.jsonl").write_text(json.dumps(_row(clip_id=CLIP)) + "\n")
    events = tmp_path / "events.json"
    events.write_text(json.dumps([{"clip_id": CLIP, "t0_relative": 5_000_000, "cot": REFERENCE}]))
    assert j.main(["bench", "--ckpt", str(ckpt), "--out", str(out), "--events", str(events)]) == 0
    got = json.loads((out / "result.json").read_text())["judge"]["contract"]
    assert got["rb"]["config_sha256"] == hashlib.sha256((ckpt / "reference-based/config.json").read_bytes()).hexdigest()
    assert {k: got["rf"][k] for k in j.RF_CONTRACT} == {k: rf[k] for k in j.RF_CONTRACT} and "hidden_size" not in got[
        "rf"
    ]
    assert json.loads((out / "judge.jsonl").read_text())["best"] == 2
    # the bench's step after the judge, with its helpers stubbed
    text = (ROOT / "scripts/alpamayo2edge_bench.sh").read_text()
    step = re.search(r"^  while IFS=\$'\\t' read -r k v; do run_record param.*?\n.*?\n", text, re.M | re.S).group(0)
    (tmp_path / "alpajudge").mkdir()
    (tmp_path / "alpajudge/judge.py").write_bytes((ROOT / "scripts/alpajudge/judge.py").read_bytes())
    stub = 'timeout() { shift; "$@"; }\nrun_record() { printf "%s %s %s\\n" "$@"; }\n'
    r = run_bash(
        stub + step,
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "OUT": str(out)},
    )
    mc = load_module("fw_metric_contract_judge", ROOT / "scripts/flywheel/metric_contract.py")
    assert mc.JUDGE_PARAMS == j.CONTRACT_PARAMS
    assert r.stdout.splitlines() == [f"param {mc.JUDGE_PARAMS[k]} {got[k]['sha256']}" for k in ("rb", "rf")], r.stderr
    assert mc.judge_contracts({mc.JUDGE_PARAMS[k]: got[k]["sha256"] for k in ("rb", "rf")}) == {
        k: got[k]["sha256"] for k in ("rb", "rf")
    }
    del rf["teacher_prompt_sha256"]
    (ckpt / "reference-free/config.json").write_text(json.dumps(rf))
    assert j.contract_of(ckpt)["rf"] is None and j.contract_of(ckpt)["rb"] == got["rb"]


def test_a_judge_that_stops_before_it_scores_leaves_a_failed_block_with_its_step(tmp_path):
    """alpamayo2edge_bench.sh judge_failed. A failed block that judge.py wrote keeps its own error type."""
    text = (ROOT / "scripts/alpamayo2edge_bench.sh").read_text()
    fn = tmp_path / "judge_failed.sh"  # the function alone, sourced after a timeout that runs its command at once
    fn.write_text(re.search(r"^judge_failed\(\) \{.*?^\}\n", text, re.M | re.S).group(0))
    result = tmp_path / "result.json"
    for before, want in (
        ({"status": "measured"}, "DownloadFailed"),
        ({"judge": {"status": "failed", "error": "OutOfMemoryError"}}, "OutOfMemoryError"),
    ):
        result.write_text(json.dumps(before))
        r = subprocess.run(
            ["bash", "-c", 'timeout() { shift; "$@"; }\n. "$1"\njudge_failed', "_", str(fn)],
            capture_output=True,
            text=True,
            timeout=60,
            env={
                "PATH": "/usr/bin:/bin",
                "OUT": str(tmp_path),
                "JUDGE_STEP": "Download",
                "ALPAJUDGE_REF": "a" * 40,
                "ALPAJUDGE_REV": "b" * 40,
            },
        )
        doc = json.loads(result.read_text())
        assert r.returncode == 0 and doc["judge"]["status"] == "failed" and doc["judge"]["error"] == want, r.stderr
        assert doc.get("status") == before.get("status")  # the bench's own fields stay


def test_the_judge_steps_run_without_the_hf_token():
    """nvidia/alpajudge is not gated: judge() of alpamayo2edge_bench.sh drops the tokens, as the driver path does."""
    text = code_only((ROOT / "scripts/alpamayo2edge_bench.sh").read_text())
    fn = re.search(r"^judge\(\) \{.*?^\}\n", text, re.M | re.S).group(0).replace("\\\n", " ")
    calls = [x for x in fn.splitlines() if "uv sync" in x or '"$jpy" -' in x]
    assert len(calls) == 3, calls
    for line in calls:
        assert line.lstrip().startswith("env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN "), line
