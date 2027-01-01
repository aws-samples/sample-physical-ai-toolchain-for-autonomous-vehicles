"""The Cosmos 3 caption A/B (`launch cosmos3-caption`). No framework, GPU, Hugging Face or AWS (docs/design/cosmos3.md
D1, D4).
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import sys

import pytest

import cfn
from helpers import code_only, load_module, pins_env, run_bash, run_python, script_default, write_exe
from stacks import config, layout, pins
from stacks.sfn_runner import stages

ROOT = cfn.REPO_ROOT
PLAN_PY = ROOT / "scripts/cosmos3/plan.py"
P = load_module("cosmos3_plan_caption", PLAN_PY)
REF = pins_env()[P.PINNED_FRAMEWORK_REF]  # pins.env PIN_COSMOS_FRAMEWORK_REF, which the runner exports
IFACE = json.loads((ROOT / "scripts/cosmos3/framework-interface.json").read_text())  # the pin step's file


def _plan(*args, plan=PLAN_PY):
    return run_python("-I", plan, *args, capture_output=True, text=True, timeout=60)


def test_the_prompt_and_settings_are_stage_3bs():
    """plan.py copies containers/curation/caption.py. The default count is Stage 3b's default windows, so each clip
    has its Reason1-7B caption."""
    src = (ROOT / "containers/curation/caption.py").read_text()
    prompt = next(
        n.value.value
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.Assign) and [getattr(t, "id", None) for t in n.targets] == ["PROMPT"]
    )
    assert P.CAPTION_PROMPT == prompt
    assert src.count('"fps": ') == 1 and f'"fps": {P.CAPTION_VIDEO_FPS},' in src
    assert (
        f"model.generate(**inputs, max_new_tokens={P.CAPTION_MAX_NEW_TOKENS}, do_sample={P.CAPTION_DO_SAMPLE})" in src
    )
    assert f'MODEL_ID = os.environ.get("MODEL_ID", "{P.STAGE3B_MODEL}")' in src
    assert P.STAGE3B_MODEL == pins.CAPTION_MODEL_ID
    assert '"--max-clips", type=int, default=0,' in src
    job = (ROOT / "containers/curation/run_caption.sh").read_text()
    own = re.search(r'^MAX_CLIPS="\$\{MAX_CLIPS:-\$\{CAPTION_WINDOWS:-(\d+)\}\}" ', job, re.M)
    assert P.CAPTION_DEFAULT_CLIPS == int(own.group(1)) == config.BY_CTX["captionWindows"].default
    assert "${MAX_CLIPS:+--max-clips" in job


# split.py's clips.json of one drive: window 2 has no front camera, window 4 is not a whole number
INDEX = {
    "drive_id": "drv1",
    "source": "own",
    "clips": [
        {"clip": 0, "cameras": ["front", "rear"]},
        {"clip": 1, "cameras": ["front"]},
        {"clip": 2, "cameras": ["rear"]},
        {"clip": 3, "cameras": ["front", "rear"]},
        {"clip": "4", "cameras": ["front"]},
    ],
}
NAMES = ["clip=000000/front.mp4", "clip=000001/front.mp4", "clip=000003/front.mp4"]


def test_requests_are_reasoner_requests_with_the_verified_keys_only(tmp_path):
    """The keys verified at the pinned framework commit, no guardrail key, only when the prompt passed the text
    pre-check. The argv changes the guardrails only by the offload option."""
    rows = P.caption_plan(INDEX, "front", 4)
    assert [r["request"] for r in rows] == ["c000", "c001", "c002", "c003"] and "error" in rows[3]
    assert [r["name"] for r in rows[:3]] == NAMES and rows[2]["entry"] == {"name": NAMES[2], "clip": 3, "clip_id": None}
    assert [r["name"] for r in P.caption_plan(INDEX, "rear", 2)] == ["clip=000000/rear.mp4", "clip=000002/rear.mp4"]
    for index, camera in (({"clips": []}, "front"), (INDEX, "side"), (INDEX, "../x")):
        with pytest.raises(P.PlanError):
            P.caption_plan(index, camera, 2)
    clips = tmp_path / "clips"
    for n in NAMES[:2]:  # the third clip was not downloaded
        (clips / n).parent.mkdir(parents=True)
        (clips / n).write_bytes(b"mp4")
    reqs = P.caption_requests(rows, str(clips), {P.CAPTION_TEXT_KEY: "pass"})
    assert [r["name"] for r in reqs] == ["c000", "c001"]
    assert all(tuple(r) == P.CAPTION_REQUEST_KEYS for r in reqs)
    assert reqs[0] == {
        "model_mode": "reasoner",
        "name": "c000",
        "prompt": P.CAPTION_PROMPT,
        "vision_path": str(clips / NAMES[0]),
        "enable_sound": False,
        "max_new_tokens": 256,
        "do_sample": False,
        "video_fps": 2,
    }
    for verdict in ({P.CAPTION_TEXT_KEY: "blocked"}, {P.CAPTION_TEXT_KEY: "error"}, {}):
        assert P.caption_requests(rows, str(clips), verdict) == []
    args = P.caption_argv(IFACE, "/w/requests.jsonl", "/w/gen", "/hf/nano", offload=False)
    assert args[:2] == ["-m", "cosmos_framework.scripts.inference"] and args[-1] == "--keep-going"
    assert args[args.index(IFACE["input_flag"]) + 1] == "/w/requests.jsonl" and not [
        a for a in args if "guardrail" in a
    ]
    assert [a for a in P.caption_argv(IFACE, "/w/r.jsonl", "/w/gen", "/hf/nano", offload=True) if "guardrail" in a] == [
        IFACE["offload_guardrail_flag"]
    ]


def test_reasoner_guardrail_evidence(tmp_path, monkeypatch):
    """Coverage is text only at the pinned commit with the framework's reasoner-only line, else unverified."""
    monkeypatch.setenv(P.PINNED_FRAMEWORK_REF, REF)
    setup, log = tmp_path / "setup_args.json", tmp_path / "infer.log"
    setup.write_text(json.dumps({"guardrails": True}))
    log.write_text(f"[11-06 10:00:00|INFO] {P.REASONER_ONLY}; generation-side modules will not be loaded\n")
    assert P.evidence(str(setup), str(log), REF, reasoner=True) == P.COVERAGE_TEXT == "text"
    assert P.evidence(str(setup), str(log), "f" * 40, reasoner=True) == P.COVERAGE_UNKNOWN
    r = _plan("evidence", "--setup-args", setup, "--log", log, "--ref", REF, "--reasoner")
    assert (r.returncode, r.stdout.strip()) == (0, "text")
    log.write_text("no reasoner line\n")
    assert P.evidence(str(setup), str(log), REF, reasoner=True) == P.COVERAGE_UNKNOWN
    log.write_text(f"{P.REASONER_ONLY}\nUnexpected error occurred when running Qwen3Guard guardrail: OOM\n")
    with pytest.raises(P.PlanError, match="counts it as a failed text check"):
        P.evidence(str(setup), str(log), REF, reasoner=True)
    setup.write_text(json.dumps({"guardrails": False}))
    with pytest.raises(P.PlanError, match="not true"):
        P.evidence(str(setup), str(log), REF, reasoner=True)


# ---------------------------------------------------------------------------------------------------------
# scripts/run_cosmos3.sh MODE=caption: input checks before any download
# ---------------------------------------------------------------------------------------------------------
RUNNER = code_only((ROOT / "scripts/run_cosmos3.sh").read_text())
RUN_CAPTION = re.search(r"^run_caption\(\) \{.*?^\}", RUNNER, re.S | re.M).group(0)


def _run_caption(tmp_path, **env):
    stub, w, rec, log = tmp_path / "stub", tmp_path / "w", tmp_path / "records.txt", tmp_path / "aws.log"
    for p in (stub, w / "out"):
        p.mkdir(parents=True, exist_ok=True)
    for f in (rec, log):
        f.unlink(missing_ok=True)
    write_exe(stub, "aws", f'echo "$*" >> "{log}"\nexit 1\n')
    write_exe(stub, "sudo", "exit 0\n")
    write_exe(stub, "python3", f'exec "{sys.executable}" "$@"\n')
    script = f'''set -uo pipefail
        fail() {{ echo "FAIL: $*" >&2; exit 1; }}
        phase() {{ echo "PHASE $*"; }}
        run_record() {{ printf '%s\\n' "$*" >> "{rec}"; }}
        fetch_tools() {{ :; }}
        BUCKET=gpu-b MODE=caption W="{w}" TOOLS="{ROOT / "scripts"}" CLIP_PREFIXES="clips/ datasets/"
        S3=s3://gpu-b/runs/cosmos3/r1 RUN_ID=r1 OFFLOAD_GUARDRAIL="${{OFFLOAD_GUARDRAIL:-0}}"
        COSMOS_FRAMEWORK_REF={script_default("scripts/run_cosmos3.sh", "COSMOS_FRAMEWORK_REF")}
        QWEN3GUARD_REV={script_default("scripts/run_cosmos3.sh", "QWEN3GUARD_REV")}
        CLIPS_PREFIX="${{CLIPS_PREFIX:-}}" CAMERA="${{CAMERA:-front}}" MAX_CLIPS="${{MAX_CLIPS:-}}"
        {RUN_CAPTION}
        run_caption
        '''
    r = run_bash(script, capture_output=True, text=True, timeout=60, env={"PATH": f"{stub}:/usr/bin:/bin", **env})
    return r, (rec.read_text().splitlines() if rec.exists() else []), (log.read_text() if log.exists() else "")


WINDOW = "clips/source=own/drive_id=drv1/window=4s"


@pytest.mark.parametrize(
    "env,refused",
    [
        ({"CLIPS_PREFIX": "runs/cosmos3/r1"}, "CLIPS_PREFIX must be a drive's window folder"),
        ({"CLIPS_PREFIX": WINDOW + "/clip=000000"}, "CLIPS_PREFIX must be"),
        ({"CLIPS_PREFIX": "clips/source=own/drive_id=../window=4s"}, "CLIPS_PREFIX must be"),
        ({}, "CLIPS_PREFIX must be"),
        ({"CLIPS_PREFIX": WINDOW, "CAMERA": "../x"}, "CAMERA must be a camera ID"),
        ({"CLIPS_PREFIX": WINDOW, "MAX_CLIPS": "0"}, "MAX_CLIPS must be a positive integer"),
        ({"CLIPS_PREFIX": WINDOW, "MAX_CLIPS": "101"}, "over the cap"),
        ({"CLIPS_PREFIX": WINDOW, "OFFLOAD_GUARDRAIL": "2"}, "OFFLOAD_GUARDRAIL must be 0 or 1"),
    ],
)
def test_the_runner_refuses_bad_inputs_before_any_download(tmp_path, env, refused):
    r, records, aws = _run_caption(tmp_path, **env)
    assert r.returncode == 1 and refused in r.stderr, r.stderr
    assert aws == "" and records == []


def test_the_runner_takes_a_window_folder_and_the_default_clip_count(tmp_path):
    """The trailing / is dropped. The window rule is the layout's (stages.py WINDOW_FOLDER)."""
    for max_clips, want in (("", P.CAPTION_DEFAULT_CLIPS), ("100", 100)):
        r, records, aws = _run_caption(tmp_path, CLIPS_PREFIX=WINDOW + "/", MAX_CLIPS=max_clips)
        assert r.returncode == 1 and f"cannot read s3://gpu-b/{WINDOW}/clips.json" in r.stderr, r.stderr
        assert aws.splitlines()[0].startswith(f"s3 cp s3://gpu-b/{WINDOW}/clips.json ")
        assert {
            "param mode caption",
            f"param clips_prefix {WINDOW}",
            "param camera front",
            f"param max_clips {want}",
            "param offload_guardrail 0",
        } <= set(records)
    assert (
        stages.WINDOW_FOLDER.fullmatch(layout.clips_prefix("own", "drv1").rstrip("/"))
        and stages.FORMATS["CAMERA"] == layout._FIELDS["camera"]
    )


def test_the_caption_runner_checks_the_guardrails_before_anything_leaves_the_instance():
    """The blocked text is redacted before the log is printed or uploaded. The raw log is never uploaded. The HF token
    is unset before the framework runs."""
    body = RUN_CAPTION

    def at(s):
        assert body.count(s) == 1, s
        return body.index(s)

    assert at("caption-budget") < at('sudo shutdown -h +"$GUARD_MIN"') < at("hf_token_export")
    assert at("unset HF_TOKEN HUGGING_FACE_HUB_TOKEN") < at("framework_checkout") < at("guardrail_pass.py")
    generate = at('"${FWENV[@]}" "$FWPY" "${GEN_ARGV[@]}"')
    assert (
        at("guardrail_pass.py")
        < generate
        < at("redact --log")
        < at('tail -60 "$W/out/infer.log"')
        < at("evidence --setup-args")
        < at("caption-collect")
        < at('retry3 aws s3 cp "$W/out/$name"')
    )
    assert not [line for line in body.splitlines() if "aws s3" in line and "infer.raw.log" in line]
    assert "guardrail" not in body[generate : body.index("\n", generate)]


# ---------------------------------------------------------------------------------------------------------
# collect: captions.json in Stage 3b's shape, compare.json and compare.md, the redacted log, summary.json
# ---------------------------------------------------------------------------------------------------------
BLOCKED_LOG = (
    "[11-06 10:00:00|INFO|x.py:52] Reasoner-only inputs detected; generation-side modules will not be loaded\n"
    "[11-06 10:01:00|ERROR|c.py:287] Error generating sample 'c001': Guardrail blocked prompt "
    "'/w/gen/c001': 'unsafe words\nsecond line'\n"
    "[11-06 10:01:01|SUCCESS|i.py:3178] Saved reasoner outputs to '/w/gen/c000'\n"
)
# Stage 3b's <camera>.captions.json beside the first two clips (caption.py: one clip each)
_PASSED = {"verdict": "pass", "framework_ref": "a" * 40, "guardrail1_rev": "b" * 40, "qwen3guard_rev": "c" * 40}
STAGE3B = [
    {
        "schema_version": layout.CAPTION_SCHEMA,
        "model": "nvidia/Cosmos-Reason1-7B",
        "model_revision": "a" * 40,
        "prompt": P.CAPTION_PROMPT,
        "clips": [{"name": "front.mp4", "caption": "Reason caption", "caption_s": 2.0, "text_guardrail": _PASSED}],
    },
    {
        "schema_version": layout.CAPTION_SCHEMA,
        "model": "nvidia/Cosmos-Reason1-7B",
        "model_revision": "a" * 40,
        "prompt": P.CAPTION_PROMPT,
        "clips": [{"name": "rear.mp4", "caption": "another clip's", "text_guardrail": _PASSED}],
    },
]


STAGE3B_URI = f"s3://gpu-b/{WINDOW}/clip=*/front.captions.json"


def _collect(tmp_path, stage3b: bool, text_verdict: str = "pass", docs=STAGE3B, plan=PLAN_PY):
    w = tmp_path / ("with" if stage3b else "alone") / text_verdict
    for d in ("clips", "gen/c000", "gen/c001", "out"):
        (w / d).mkdir(parents=True)
    for n, doc in zip(NAMES[:2], docs):
        (w / "clips" / n).parent.mkdir(parents=True)
        (w / "clips" / n).write_bytes(b"mp4")
        (w / "stage3b" / n).parent.mkdir(parents=True)
        (w / "stage3b" / n.replace(".mp4", ".captions.json")).write_text(json.dumps(doc))
    t = 1_800_000_000.0
    for path, body, mtime in (
        ("gen/c000/sample_args.json", "{}", t + 100),
        ("gen/c000/reasoner_text.txt", "A wet | road.\nTwo cars.\n", t + 103.5),
        ("gen/c001/sample_args.json", "{}", t + 104),
    ):
        (w / path).write_text(body)
        os.utime(w / path, (mtime, mtime))
    (w / "plan.json").write_text(json.dumps(P.caption_plan(INDEX, "front", 4)))
    (w / "infer.raw.log").write_text(BLOCKED_LOG)
    (w / "text-pass.json").write_text(json.dumps({P.CAPTION_TEXT_KEY: text_verdict}))
    extra = ["--stage3b", w / "stage3b", "--stage3b-uri", STAGE3B_URI] if stage3b else []
    files = ["--plan", w / "plan.json", "--gen", w / "gen", "--clips", w / "clips", "--log", w / "infer.raw.log"]
    run = ["--bucket", "gpu-b", "--clips-prefix", WINDOW, "--s3", "s3://gpu-b/runs/cosmos3/r1", "--run-id", "r1"]
    times = ["--model-revision", "e" * 40, "--started", t, "--ended", t + 110]
    r = _plan(
        "caption-collect",
        *files,
        *run,
        *times,
        "--text-pass",
        w / "text-pass.json",
        "--out-dir",
        w / "out",
        *extra,
        plan=plan,
    )
    assert r.returncode == 0, r.stderr
    return w / "out", {n: json.loads((w / "out" / n).read_text()) for n in ("captions.json", "compare.json")}


def test_captions_and_the_side_by_side_with_stage_3b(tmp_path):
    """captions.json has Stage 3b's keys. The blocked text is nowhere, and the compare has no score."""
    out, docs = _collect(tmp_path, stage3b=True)
    cap, cmp_ = docs["captions.json"], docs["compare.json"]
    assert {"model", "model_revision", "prompt", "clips", "model_load_s", "total_elapsed_s"} <= set(cap)
    assert (cap["model"], cap["model_revision"], cap["prompt"]) == (P.CAPTION_MODEL, "e" * 40, P.CAPTION_PROMPT)
    assert (cap["model_load_s"], cap["total_elapsed_s"]) == (100.0, 110.0)
    c0, c1, c2, c3 = cap["clips"]
    assert c0 == {"name": NAMES[0], "clip": 0, "clip_id": None, "caption": "A wet | road.\nTwo cars.", "caption_s": 3.5}
    assert set(c1) == {"name", "clip", "clip_id", "caption_error"} and "text guardrail blocked" in c1["caption_error"]
    assert f"cannot download s3://gpu-b/{WINDOW}/{NAMES[2]}" in c2["caption_error"]
    assert "not a window" in c3["caption_error"]
    rows = {c["name"]: c for c in cmp_["clips"]}
    assert rows[NAMES[0]]["stage3b"] == {"caption": "Reason caption", "chars": 14, "words": 2, "caption_s": 2.0}
    assert (
        rows[NAMES[0]]["nano"]["words"] == 6 and rows[NAMES[1]]["stage3b"] is None and rows[NAMES[2]]["stage3b"] is None
    )
    assert cmp_["models"]["stage3b"]["source"] == STAGE3B_URI and cmp_["camera"] == "front"
    assert cmp_["prompt_matches_stage3b"] is True and "score" not in json.dumps(cmp_).replace(
        "No automatic quality score", ""
    )
    md = (out / "compare.md").read_text()
    assert "Reason caption" in md and "A wet \\| road.<br>Two cars." in md
    for f in ("captions.json", "compare.json", "compare.md"):
        assert "unsafe words" not in (out / f).read_text(), f
    run = ["--out-dir", out, "--run-id", "r1", "--s3", "s3://gpu-b/runs/cosmos3/r1", "--clips-prefix", WINDOW]
    checks = ["--text-pass", out.parent / "text-pass.json", "--coverage", "text", "--upload-ok", "1"]
    r = _plan("caption-summary", *run, *checks, "--out", out / "summary.json")
    assert r.stdout.split() == ["1", "4"]
    s = json.loads((out / "summary.json").read_text())
    assert (s["mode"], s["failed"], s["guardrails"]["coverage"]) == ("caption", 3, "text")
    assert s["stage3b_captions"] == STAGE3B_URI


def test_the_side_by_side_takes_only_the_stage_3b_captions_that_count(tmp_path):
    """_stage3b takes a caption only by stacks/layout.py caption_text. On the host, plan.py takes the layout.py of the
    fetch_tools line: no stacks/layout.py to fall back on."""
    g = {"framework_ref": "a" * 40, "guardrail1_rev": "b" * 40, "qwen3guard_rev": "c" * 40}

    def doc(**entry):
        return {**STAGE3B[0], "schema_version": layout.CAPTION_SCHEMA, "clips": [{"name": "front.mp4", **entry}]}

    withheld = doc(caption=None, withheld=layout.TEXT_WITHHELD, text_guardrail={"verdict": "blocked", **g})
    passed = doc(caption="Passed caption", text_guardrail={"verdict": "pass", **g})
    blocked = doc(caption="zqx blocked text", text_guardrail={"verdict": "blocked", **g})
    no_verdict = doc(caption="zqx no verdict")
    (line,) = [x.strip() for x in RUN_CAPTION.splitlines() if x.strip().startswith("fetch_tools cosmos3/")]
    assert "layout.py" in line.split()
    plan = _tools_tree(tmp_path / "tools", line) / "cosmos3/plan.py"
    assert not (tmp_path / "stacks").exists()
    for n, docs, cells in (
        (0, [withheld, passed], [None, "Passed caption"]),
        (1, [blocked, no_verdict], [None, None]),
    ):
        out, got = _collect(tmp_path / f"r{n}", stage3b=True, docs=docs, plan=plan)
        rows = {c["name"]: c["stage3b"] for c in got["compare.json"]["clips"]}
        assert [(rows[x] or {}).get("caption") for x in NAMES[:2]] == cells and rows[NAMES[2]] is None
        for f in ("captions.json", "compare.json", "compare.md"):
            assert "zqx" not in (out / f).read_text(), f


def test_without_stage_3b_captions_nano_stands_alone_and_a_blocked_prompt_captions_nothing(tmp_path):
    out, docs = _collect(tmp_path, stage3b=False)
    cmp_ = docs["compare.json"]
    assert cmp_["models"]["stage3b"]["source"] is None and cmp_["prompt_matches_stage3b"] is None
    assert all(c["stage3b"] is None for c in cmp_["clips"]) and "none found" in (out / "compare.md").read_text()
    _, docs = _collect(tmp_path, stage3b=False, text_verdict="blocked")
    assert [c.get("caption_error", "")[:30] for c in docs["captions.json"]["clips"][:3]] == [
        "text pre-check of the prompt: "
    ] * 3


def test_the_blocked_text_is_redacted_from_the_uploaded_log(tmp_path):
    raw, out = tmp_path / "raw.log", tmp_path / "infer.log"
    raw.write_text(BLOCKED_LOG)
    r = _plan("redact", "--log", raw, "--out", out)
    assert (r.returncode, r.stdout.strip()) == (0, "1")
    text = out.read_text()
    assert "unsafe words" not in text and "second line" not in text and P.WITHHELD in text
    assert "Error generating sample 'c001': Guardrail blocked prompt '/w/gen/c001':" in text
    assert P.REASONER_ONLY in text and "Saved reasoner outputs to '/w/gen/c000'" in text


def test_sync_clips_copies_each_camera_folders_manifest_and_captions():
    """aws s3 sync filters match the key relative to the prefix: `*` crosses `/`, the last match wins. cosmos3-caption
    needs the camera folders' manifest.json and captions.json."""
    import fnmatch

    from pipeline_cli.lib import ingest

    def copied(args: list, key: str) -> bool:
        keep = True
        for kind, pat in [(a, args[i + 1]) for i, a in enumerate(args) if a in ("--exclude", "--include")]:
            if fnmatch.fnmatchcase(key, pat):
                keep = kind == "--include"
        return keep

    old = ingest.sync_clips_argv("lake", "gpu", ingest.clips_prefix(None, "d1"), "us-east-1", "us-east-2")
    for key in ("cam/manifest.json", "cam/captions.json", "cam/c1.mp4", "manifest.json"):
        assert copied(old, key), key
    for key in ("cam/notes.txt", "cam/sub.json"):
        assert not copied(old, key), key
    window = ingest.clips_prefix({"source": "own"}, "dr-sync1")
    new = ingest.sync_clips_argv("lake", "gpu", window, "us-east-1", "us-east-2")
    assert new[3:5] == [f"s3://lake/{window}", f"s3://gpu/{window}"] and window.endswith(
        "/drive_id=dr-sync1/window=4s/"
    )
    for key in ("clips.json", "done/front.json", "clip=000003/front.mp4", "clip=000003/front.json"):
        assert copied(new, key), key
    assert not copied(new, "clip=000003/notes.txt")


def _tools_tree(tree, line: str):
    """The tools of one fetch_tools line of run_cosmos3.sh, as PhysicalAiAutoBase ships code/scripts/."""
    from stacks import base_stack

    generated = base_stack.generated_scripts()
    for item in line.split()[1:]:
        if item == "\\":
            continue
        src = ROOT / "scripts" / item.rstrip("/")
        if item.endswith("/"):
            shutil.copytree(src, tree / item.rstrip("/"), ignore=shutil.ignore_patterns("__pycache__"))
        else:
            (tree / item).parent.mkdir(parents=True, exist_ok=True)
            if item in generated:
                (tree / item).write_text(generated[item], encoding="utf-8")
            else:
                shutil.copy(src, tree / item)
    return tree


def test_every_mode_fetches_what_plan_py_imports(tmp_path):
    """plan.py imports ncore_plan from transfer_ncore/ and wsm_controls from cosmos3/."""
    lines = [x.strip() for x in RUNNER.splitlines() if x.strip().startswith("fetch_tools cosmos3/")]
    assert len(lines) >= 4, lines
    iface = ROOT / "scripts/cosmos3/framework-interface.json"
    for n, line in enumerate(lines):
        tree = _tools_tree(tmp_path / f"t{n}", line)
        r = run_python(
            "-I", tree / "cosmos3/plan.py", "interface", "--file", iface, "--ref", REF, capture_output=True, text=True
        )
        assert r.returncode == 0, (line, r.stderr[-400:])
