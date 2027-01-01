"""`pai data promote-export`: it copies a `launch alpamayo-export --write-plugin` build into
models/alpasim/alpamayo-edge/<run>/ with the operator's credentials. Offline: a fake aws on a directory
(docs/design/alpamayo-export.md, D7)."""

from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
import sys

import pytest
from click.testing import CliRunner

import cfn
from helpers import CLI, load_module, write_exe
from pipeline_cli import cli
from pipeline_cli.core import kinds
from pipeline_cli.lib import promote
from stacks import layout
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
EC = load_module("export_check", ROOT / "scripts/alpamayo_export/export_check.py")
TD = load_module("tree_digest", ROOT / "scripts/alpamayo_export/tree_digest.py")
DP = load_module("driver_plugin", ROOT / "scripts/driver_plugin.py")
RUN = layout.new_run_id(ms=1_800_000_000_000, rnd=3)
WHEEL = "pai_alpamayo_edge-0.11.1-py3-none-any.whl"
SRC = layout.run_prefix("alpamayo-export", RUN, "artifacts").rstrip("/")  # the run writes the layout form
DEST = f"models/alpasim/alpamayo-edge/{RUN}"

# A fake aws on $FAKE_S3/<bucket>/<key>. It logs each call and adds one byte to a copy whose key ends with $FAKE_TAMPER.
FAKE_AWS = r"""
import json, os, pathlib, shutil, sys
root, argv = pathlib.Path(os.environ["FAKE_S3"]), sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(" ".join(argv) + "\n")
opts, args, i = {}, [], 0
while i < len(argv):
    if argv[i] == "--only-show-errors":
        i += 1
    elif argv[i].startswith("--"):
        opts[argv[i][2:]] = argv[i + 1]; i += 2
    else:
        args.append(argv[i]); i += 1
loc = lambda u: root / u[5:]
def put(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    if os.environ.get("FAKE_TAMPER") and str(dst).endswith(os.environ["FAKE_TAMPER"]) and str(dst).startswith(str(root)):
        with open(dst, "ab") as f:
            f.write(b"x")
if args[:2] == ["ssm", "get-parameter"]:
    print("gpu-bucket")
elif args[:2] == ["s3", "cp"]:
    s = loc(args[2])
    if not s.is_file():
        sys.exit(1)
    put(s, loc(args[3]) if args[3].startswith("s3://") else pathlib.Path(args[3]))
elif args[:2] == ["s3", "sync"]:
    s = loc(args[2])
    for p in sorted(x for x in s.rglob("*") if x.is_file()):
        put(p, loc(args[3]) / p.relative_to(s))
elif args[:2] == ["s3api", "list-objects-v2"]:
    b = root / opts["bucket"]
    keys = sorted(p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file()) if b.exists() else []
    keys = [k for k in keys if k.startswith(opts["prefix"])]
    if "query" not in opts:   # --output json (scripts/run_paths.sh probes a folder for one key)
        print(json.dumps({"Contents": [{"Key": k} for k in keys[:1]]}))
    elif opts["query"] == "Contents[0].Key":
        print(keys[0] if keys else "None")
    else:
        print("\n".join(f"{k}\t{(b / k).stat().st_size}" for k in keys) or "None")
else:
    sys.exit(2)
"""


def _build(tmp_path, **summary_over) -> tuple[dict, dict]:
    """A measured --write-plugin run as the runner leaves it: (summary, export)."""
    work = tmp_path / "work"
    eng, rt = work / "engines/sm120", work / "runtime"
    for f, body in (("llm/rank0.engine", b"L" * 4096), ("visual/rank0.engine", b"V" * 512)):
        (eng / f).parent.mkdir(parents=True, exist_ok=True)
        (eng / f).write_bytes(body)
    for f, body in (("bin/pai_action_loop", b"\x7fELF loop"), ("lib/libnvinfer.so.11", b"\x7fELF trt" * 64)):
        (rt / f).parent.mkdir(parents=True, exist_ok=True)
        (rt / f).write_bytes(body)
    export = {
        "schema": EC.SCHEMA,
        "status": "passed",
        "native": {"status": "built", "error": None},
        "trees": {"engines/sm120": TD.write(str(eng)), "runtime": TD.write(str(rt))},
        "x86": {"sm": 120},
    }
    (work / "plugin").mkdir()
    (work / "plugin" / WHEEL).write_bytes(b"PK\x03\x04" + json.dumps(export).encode())
    (work / "accuracy").mkdir()
    (work / "accuracy/summary.json").write_text(json.dumps({"status": "measured", "exported": {"status": "measured"}}))
    (work / "export.json").write_text(json.dumps(export))
    sha = hashlib.sha256((work / "plugin" / WHEEL).read_bytes()).hexdigest()
    assert (
        EC.main(
            [
                "summary",
                "--run-id",
                RUN,
                "--s3",
                f"s3://gpu-bucket/{SRC}",
                "--export",
                str(work / "export.json"),
                "--accuracy",
                str(work / "accuracy/summary.json"),
                "--upload-ok",
                "1",
                "--out",
                str(work / "summary.json"),
                "--write-plugin",
                "1",
                "--plugin-uploaded",
                "1",
                "--wheel",
                str(work / "plugin" / WHEEL),
                "--wheel-sha256",
                sha,
            ]
        )
        == 0
    )
    summary = {**json.loads((work / "summary.json").read_text()), **summary_over}
    (work / "summary.json").write_text(json.dumps(summary))
    return summary, export


def _bucket(tmp_path) -> tuple[dict, object, object]:
    """A built run in the fake bucket, the fake aws first on PATH: (env, bucket dir, call log)."""
    _build(tmp_path)
    s3, log = tmp_path / "s3", tmp_path / "aws.log"
    gpu, work = s3 / "gpu-bucket", tmp_path / "work"
    for p in (x for x in work.rglob("*") if x.is_file()):
        (gpu / SRC / p.relative_to(work)).parent.mkdir(parents=True, exist_ok=True)
        (gpu / SRC / p.relative_to(work)).write_bytes(p.read_bytes())
    log.write_text("")
    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    write_exe(bindir, "aws", FAKE_AWS, shebang=f"#!{sys.executable}\n")
    env = {
        "PATH": f"{bindir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "REGION": "us-east-2",
        "PYTHON": sys.executable,
        "PIPELINE_CLI": CLI,
        "FAKE_S3": str(s3),
        "FAKE_LOG": str(log),
    }
    return env, gpu, log


def _launcher(env, **more):
    return subprocess.run(
        ["bash", str(ROOT / "bin/promote-export.sh")],
        capture_output=True,
        text=True,
        timeout=120,
        env={**env, "RUN": RUN, **more},
    )


def _parse_launch(line: str) -> dict:
    """A printed launch line through the CLI's own Click parser: its options as the launcher's environment."""
    words = shlex.split(line)
    assert words[0] == CLI
    cmd, args = cli.root, words[1:]
    while hasattr(cmd, "commands"):
        cmd = cmd.commands[args.pop(0)]
    return kinds.given(cmd.make_context(cmd.name, args))


@pytest.mark.parametrize(
    "change,existing,reason",
    [
        ({"status": "INCOMPLETE"}, 0, "only a SUCCEEDED run is promoted"),
        (
            {"write_plugin": False, "plugin": {"wheel": WHEEL, "sha256": "c" * 64, "uri": None}},
            0,
            "not a --write-plugin run",
        ),
        ({"accuracy": {"status": "failed"}}, 0, "accuracy failed"),
        ({}, 1, "a promoted build is never overwritten"),
    ],
)
def test_promote_plan_refuses_what_is_not_a_promotable_build(tmp_path, change, existing, reason):
    good, export = _build(tmp_path)
    assert EC.promote_plan(good, export, RUN, "gpu-bucket", 0, SRC + "/")[1] == []
    plan, err = EC.promote_plan({**good, **change}, export, RUN, "gpu-bucket", existing, SRC + "/")
    assert any(reason in e for e in err), err


def test_promote_plan_takes_only_the_folder_of_the_run(tmp_path):
    good, export = _build(tmp_path)
    other = layout.run_prefix("alpamayo-export", layout.new_run_id(ms=1_800_000_000_000, rnd=4), "artifacts")
    for folder in (other, "runs/nurec/" + RUN + "/", "datasets/x/"):
        assert EC.promote_plan(good, export, RUN, "gpu-bucket", 0, folder)[0] is None, folder


def test_a_bad_run_id_is_refused_before_any_aws_call(monkeypatch, cli_calls):
    monkeypatch.setattr(promote, "state", lambda *a: pytest.fail("an AWS read"))
    r = CliRunner().invoke(cli.root, ["data", "promote-export", "../x", "--region", "us-east-2"])
    assert r.exit_code == 1 and "RUN_ID" in r.output and cli_calls == []
    r = subprocess.run(
        ["bash", str(ROOT / "bin/promote-export.sh")],
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": "/usr/bin:/bin", "RUN": "-x"},
    )  # no aws on PATH: it stops before any call
    assert r.returncode == 2 and "RUN=<the RUN_ID" in r.stderr


def test_the_command_refuses_with_the_checks_reasons_and_plans_through_its_launcher(monkeypatch, cli_calls):
    states = iter([{"ok": False, "reasons": ["status INCOMPLETE: only a SUCCEEDED run is promoted"]}, {"ok": True}])
    monkeypatch.setattr(promote, "state", lambda reader, run_id: next(states))
    words = ["data", "promote-export", RUN, "--region", "us-east-2"]
    refused = CliRunner().invoke(cli.root, words)
    assert refused.exit_code == 1 and "only a SUCCEEDED run is promoted" in refused.output and cli_calls == []
    assert CliRunner().invoke(cli.root, words).exit_code == 0
    assert cli_calls == [
        {"argv": ["bin/promote-export.sh"], "options": {"RUN": RUN, "DRY_RUN": "1"}, "region": "us-east-2"}
    ]


def test_the_plan_writes_nothing_and_the_copy_is_checked_and_never_repeated(tmp_path):
    env, gpu, log = _bucket(tmp_path)
    summary = json.loads((gpu / SRC / "summary.json").read_text())
    dry = _launcher(env, DRY_RUN="1")
    assert dry.returncode == 0, dry.stderr
    assert not (gpu / DEST).exists() and not [c for c in log.read_text().splitlines() if f"s3://gpu-bucket/{DEST}" in c]
    src, dest = f"s3://gpu-bucket/{SRC}", f"s3://gpu-bucket/{DEST}"
    sha = summary["plugin"]["sha256"]
    for want in (
        f"promote: {src}/ -> {dest}/",
        f"wheel: plugin/{WHEEL} sha256 {sha}",
        f"review first: {src}/accuracy/summary.json",
        f"would run: aws s3 cp {src}/plugin/{WHEEL} {dest}/{WHEEL} --checksum-algorithm SHA256 --only-show-errors",
        f"would run: aws s3 sync {src}/engines/sm120/ {dest}/engines/sm120/ --only-show-errors",
        f"would run: aws s3 sync {src}/runtime/ {dest}/runtime/ --only-show-errors",
        "dry run: nothing copied",
    ):
        assert any(x.startswith(want) for x in dry.stdout.splitlines()), want

    r = _launcher(env)
    assert r.returncode == 0, r.stderr
    copied = {p.relative_to(gpu / DEST).as_posix() for p in (gpu / DEST).rglob("*") if p.is_file()}
    assert copied == {WHEEL} | {
        f"{t}/{p.relative_to(gpu / SRC / t).as_posix()}"
        for t in EC.PROMOTE_TREES
        for p in (gpu / SRC / t).rglob("*")
        if p.is_file()
    }
    assert f"checked: {WHEEL} sha256 {sha}" in r.stdout
    [line] = [x[len("next: ") :] for x in r.stdout.splitlines() if x.startswith("next: ")]
    launch = _parse_launch(line)
    assert launch["DRIVER_PLUGIN"] == f"{dest}/{WHEEL}" and launch["DRIVER_PLUGIN_SHA256"] == sha
    assert launch["DRIVER_WEIGHTS"] == f"{dest}/engines/" and launch["DRIVER_DATA"] == f"{dest}/runtime/"
    assert launch["TYPES"] == " ".join(EC.PLUGIN_TYPES) and "SCENE_IDS" not in launch
    assert DP.plugin_errors(launch, "gpu-bucket") == []
    S.validate_params("alpasim", {k: v for k, v in launch.items() if k in S.STAGES["alpasim"]["env"]})
    assert EC.EXAMPLE_SCENE in r.stdout  # the --scene-ids hint names NVIDIA's default scene

    again = _launcher(env, DRY_RUN="1")
    assert again.returncode == 2 and "a promoted build is never overwritten" in again.stderr


@pytest.mark.parametrize("tamper,says", [(WHEEL, "not summary.json's"), ("llm/rank0.engine", "of another size")])
def test_a_copy_that_differs_stops_with_a_clear_message(tmp_path, tamper, says):
    env, gpu, _ = _bucket(tmp_path)
    r = _launcher(env, FAKE_TAMPER=tamper)
    assert r.returncode == 2 and says in r.stderr and f"do not use s3://gpu-bucket/{DEST}/" in r.stderr, r.stderr
    assert "promoted:" not in r.stdout and "next:" not in r.stdout
