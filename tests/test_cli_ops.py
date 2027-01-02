"""The CLI's map, runs and data status commands with local files, a botocore Stubber or the Reader on
tests/aws_fakes.py."""

import io
import json

import pytest
from botocore.response import StreamingBody
from botocore.stub import Stubber
from click.testing import CliRunner

from aws_fakes import (
    AKID,
    HF,
    MS,
    FakeAws,
    sample_aws,
    P_DONE,
    R_DIRECT,
    R_DONE,
    R_GYM,
    R_SFN,
    R_SIM,
    R_XFER,
    run_key,
    ulid_run,
)
from helpers import CLI, ROOT, nurec_scene, xodr_road
from pipeline_cli import cli
from pipeline_cli.core import aws as core_aws
from pipeline_cli.core import contract, env, prefixes, repo
from pipeline_cli.lib import runs as lib_runs
from pipeline_cli.lib.reader import Reader
from pipeline_cli.ui import app as ui_app
from stacks import layout

ESCAPES = {"\x1b", "\x07", "\x9b"}


# --- T6: relative paths resolve against the caller, though the child runs in the repo root ----------------------
def test_map_check_from_another_directory_reads_the_callers_files(tmp_path, monkeypatch, capfd):
    nurec_scene(tmp_path / "scene.usdz", [float(x) for x in range(61)])
    (tmp_path / "map.xodr").write_text(xodr_road())
    monkeypatch.chdir(tmp_path)
    r = CliRunner().invoke(cli.root, ["map", "check", "--scene-usdz", "scene.usdz", "--scene-map", "map.xodr"])
    out = capfd.readouterr().out  # the child writes to the inherited stdout
    assert r.exit_code == 0 and out.rstrip().endswith("PASS"), out + r.output
    assert f"{tmp_path / 'map.xodr'} on {tmp_path / 'scene.usdz'}" in out


# --- T12: S3 text reaches the terminal redacted and without escapes ----------------------------------------------
def test_runs_show_prints_run_json_redacted_and_without_escapes(no_aws, monkeypatch):
    token = "hf_" + "A1b2" * 8
    rid = ulid_run(5)
    run = {"run_id": rid, "log_tail": f"\x1b]0;title\x07\x9b2J\x1b[31mERROR\x1b[0m HF_TOKEN={token}"}
    body = json.dumps(run).encode()
    session = core_aws.session(env.Env("us-east-2", "us-east-1", None))
    with Stubber(session.client("ssm")) as ssm, Stubber(session.client("s3")) as s3:
        ssm.add_response(
            "get_parameter", {"Parameter": {"Value": "gpu-bucket"}}, {"Name": contract.name("artifacts", "bucket")}
        )
        s3.add_response(
            "get_object",
            {"Body": StreamingBody(io.BytesIO(body), len(body))},
            {
                "Bucket": "gpu-bucket",
                "Key": run_key("alpasim", rid, "run.json"),
                "Range": f"bytes=0-{prefixes.TEXT_MAX}",
            },
        )  # one bounded read
        monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: session)
        r = CliRunner().invoke(cli.root, ["runs", "show", f"alpasim/{rid}", "--region", "us-east-2"])
    assert r.exit_code == 0, r.output
    assert token not in r.output and "HF_TOKEN=…(redacted)" in r.output and f'"run_id": "{rid}"' in r.output
    assert not ESCAPES & set(r.output), repr(r.output)


def test_runs_compare_runs_the_compare_tool_with_both_runs_and_the_folder(cli_calls, tmp_path):
    r = CliRunner().invoke(
        cli.root, ["runs", "compare", R_XFER, "cosmos3/c1", "--out", str(tmp_path), "--region", "us-east-2"]
    )
    assert r.exit_code == 0, r.output
    call = cli_calls[-1]
    assert call["argv"][1:] == ["-I", "bin/transfer_compare.py"] and call["region"] == "us-east-2"
    assert call["options"] == {"RUNS": f"{R_XFER} cosmos3/c1", "OUT": str(tmp_path)}


# --- the UI's reads as commands (lib.reader over tests/aws_fakes.py) -----------------------------------------------
@pytest.fixture
def fake(monkeypatch):
    aws = sample_aws()
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: aws)
    return aws


def _pai(*words: str):
    return CliRunner().invoke(cli.root, [*words, "--region", "us-east-2"])


def test_runs_show_and_the_run_page_give_the_run_identity(fake):
    """run.json goes on stdout, the identity on stderr."""
    rid, sha = ulid_run(7), "ab" * 32
    doc = {
        "schema": "physical-ai/run-manifest",
        "stage": "alpasim",
        "run_id": rid,
        "status": "SUCCEEDED",
        "identity": {"v": 1, "sha256": sha, "complete": False, "unresolved": ["models"]},
    }
    fake.s3["gpu"].objects[run_key("alpasim", rid, "run.json")] = json.dumps(doc).encode()
    r = _pai("runs", "show", f"alpasim/{rid}")
    assert r.exit_code == 0 and json.loads(r.stdout)["identity"]["sha256"] == sha, r.output
    assert r.stderr.strip() == f"identity {sha[:12]}: incomplete (unresolved: models)"
    ident = {"sha256": sha, "complete": False, "unresolved": ["models"]}
    assert ui_app.App(fake).run("alpasim", rid)["info"]["identity"] == ident
    done = {**doc, "identity": {**doc["identity"], "complete": True, "unresolved": []}}
    assert lib_runs.identity_line(done) == f"identity {sha[:12]}: complete"
    assert lib_runs.identity_line({"schema": doc["schema"]}) == "identity: not recorded"


def test_runs_show_counts_a_batch_s_launch_causes_and_the_view_lists_each_launch(fake):
    """Names and counts only: --causes never prints a metric value."""
    rid, old = ulid_run(8), ulid_run(7)
    doc = {
        "schema": "physical-ai/run-manifest",
        "stage": "alpasim-batch",
        "run_id": rid,
        "status": "FAILED",
        "launch_causes": {"scene_invalid": 2, "no_capacity": 1, "forged": 3},
        "params": {"reused_from": old},
        "reused": [{"n": 1, "run_id": ulid_run(6), "status": "OK"}, {"n": 4, "run_id": ulid_run(5), "status": "FAIL"}],
    }
    fake.s3["gpu"].objects[run_key("alpasim-batch", rid, "run.json")] = json.dumps(doc).encode()
    r = _pai("runs", "show", f"alpasim-batch/{rid}")
    assert r.exit_code == 0 and "launch causes: no_capacity 1, scene_invalid 2\n" in r.stderr, r.output
    assert f"reuses 2 launches of alpasim-batch/{old} (1 refused after the launches)\n" in r.stderr
    assert lib_runs.batch_reuse(doc)["reused"][1] == {"n": 4, "run_id": ulid_run(5), "status": "FAIL"}
    runs = [
        {"n": 1, "status": "OK", "metrics": {"collision_at_fault": 0.25}},
        {"n": 2, "status": "FAIL", "run_id": ulid_run(9), "cause": "scene_invalid", "cause_line": "INVALID_SCENE: x"},
        {"n": 3, "status": "DROPPED", "cause": "forged", "cause_line": 7},
    ]
    fake.s3["gpu"].objects[run_key("alpasim-batch", rid, "runs.json")] = json.dumps(runs).encode()
    r = _pai("runs", "show", f"alpasim-batch/{rid}", "--causes")
    assert r.exit_code == 0 and "collision_at_fault" not in r.output and "0.25" not in r.output, r.output
    view = json.loads(r.stdout)
    assert view["run"] == f"alpasim-batch/{rid}" and view["counts"] == {"scene_invalid": 1, "unknown": 1}
    assert [(x["n"], x["cause"], x["line"], x["scene_data"]) for x in view["launches"]] == [
        (2, "scene_invalid", "INVALID_SCENE: x", True),
        (3, "unknown", "", False),
    ]
    assert _pai("runs", "show", f"alpasim/{rid}", "--causes").exit_code == 2


def test_runs_lineage_time_sums_the_instance_hours_of_a_batch_and_its_ancestors(monkeypatch):
    """A batch, two launches on one NuRec scene (one a second attempt), the scene and a parent without run.json."""
    batch, l1, l2, scene, lost = (ulid_run(n) for n in (41, 42, 43, 44, 45))
    ref = lambda s, r: {"stage": s, "run_id": r, "run_uri": f"s3://gpu-bucket/{run_key(s, r)}"}

    def rec(stage, rid, parents, compute, started, finished, duration_s):
        return json.dumps(
            {
                "schema": "physical-ai/run-manifest",
                "stage": stage,
                "run_id": rid,
                "status": "SUCCEEDED",
                "started": started,
                "finished": finished,
                "duration_s": duration_s,
                "parents": parents,
                "compute": compute,
            }
        ).encode()

    sim = {"instance_id": "i-0", "instance_type": "g6e.12xlarge", "market": "spot", "gpus": [{}] * 4}
    objs = {
        run_key("alpasim-batch", batch, "run.json"): rec(
            "alpasim-batch",
            batch,
            [ref("alpasim", l1), ref("alpasim", l2)],
            {"instance_type": "g6e.12xlarge"},
            "2026-10-30T07:59:00Z",
            "2026-10-30T08:40:00Z",
            2460,
        ),
        run_key("alpasim", l1, "run.json"): rec(
            "alpasim",
            l1,
            [ref("nurec", scene)],
            {**sim, "attempt": 1},
            "2026-10-30T08:00:00Z",
            "2026-10-30T08:30:00Z",
            1800,
        ),
        run_key("alpasim", l2, "run.json"): rec(
            "alpasim",
            l2,
            [ref("nurec", scene)],
            {**sim, "attempt": 2},
            "2026-10-30T08:05:00Z",
            "2026-10-30T08:35:00Z",
            1800,
        ),
        run_key("nurec", scene, "run.json"): rec(
            "nurec",
            scene,
            [ref("transfer", lost)],
            {"instance_id": "i-1", "instance_type": "g7e.4xlarge", "market": "spot", "gpus": [{}]},
            "2026-10-30T04:00:00Z",
            "2026-10-30T07:00:00Z",
            10800,
        ),
    }
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: FakeAws(gpu=objs))
    r = _pai("runs", "lineage", f"alpasim-batch/{batch}", "--time", "--json")
    assert r.exit_code == 0, r.output
    t = json.loads(r.output)
    assert [(x["run"], x["depth"]) for x in t["runs"]] == [
        (f"alpasim-batch/{batch}", 0),
        (f"alpasim/{l1}", 1),
        (f"alpasim/{l2}", 1),
        (f"nurec/{scene}", 2),
        (f"transfer/{lost}", 3),
    ]
    assert t["total"]["instance_h"] == [
        {"type": "g7e.4xlarge", "market": "spot", "hours": 3.0, "runs": 1},
        {"type": "g6e.12xlarge", "market": "spot", "hours": 1.0, "runs": 2},
    ]
    assert (t["total"]["gpu_h"], t["total"]["runs"], t["total"]["unknown"], t["total"]["later_attempts"]) == (
        7.0,
        4,
        1,
        1,
    )
    text = _pai("runs", "lineage", f"alpasim-batch/{batch}", "--time").output
    assert "total: 4.00 instance-h (g7e.4xlarge spot 3.00, g6e.12xlarge spot 1.00), 7.00 GPU-h, 4 runs" in text, text
    s = json.loads(_pai("runs", "lineage", f"nurec/{scene}", "--time", "--json").output)
    assert sorted(x["run"] for x in s["readers"]) == sorted([f"alpasim/{l1}", f"alpasim/{l2}"])
    assert s["total"]["instance_h"][0]["hours"] == 3.0 and s["readers_total"]["gpu_h"] == 4.0
    assert s["readers_truncated"] is False
    # the run list keeps the newest MAX_RUNS: the read says that readers are missing
    monkeypatch.setattr(lib_runs, "MAX_RUNS", 1)
    s = json.loads(_pai("runs", "lineage", f"nurec/{scene}", "--time", "--json").output)
    assert len(s["readers"]) == 1 and s["readers_truncated"] is True
    assert (
        "the readers' total may leave out older readers" in _pai("runs", "lineage", f"nurec/{scene}", "--time").output
    )


def test_runs_diff_says_whether_one_change_explains_two_runs(fake):
    """One change (the inputs that it names follow it) is attributable, two are confounded."""
    base_id, trained_id, gym = ulid_run(21), ulid_run(22), ulid_run(23)
    scene = f"s3://gpu-bucket/{run_key('nurec', ulid_run(24))}output/a/last.usdz"

    def record(rid: str, request: dict, inputs: list[dict]) -> dict:
        return {
            "schema": "physical-ai/run-manifest",
            "stage": "alpasim",
            "run_id": rid,
            "status": "SUCCEEDED",
            "run_uri": f"s3://gpu-bucket/{run_key('alpasim', rid)}",
            "params": {"driver": "alpamayo1_5"},
            "request": {"stage": "alpasim", "params": request},
            "inputs": inputs,
            "harness": {"pins_sha256": "a" * 64, "scripts_sha256": "b" * 64, "alpasim_patches": []},
            "models": [{"name": "nvidia/Alpamayo-1.5-10B", "revision": "c" * 40, "source": "hf"}],
            "compute": {"instance_type": "g6e.12xlarge"},
        }

    asked = {"NUREC_RUN": "nurec-run", "DRIVER": "alpamayo1_5"}
    used = [{"uri": scene, "name": "scene_usdz", "version_id": "v1", "resolved": True}]
    driver = {
        "uri": f"s3://gpu-bucket/{run_key('alpagym', gym)}driver/",
        "name": "alpagym_driver",
        "resolved": True,
        "objects": [{"key": "w.safetensors", "etag": "e1"}],
    }
    base = record(base_id, asked, used)
    trained = record(trained_id, {**asked, "ALPAGYM_RUN": gym}, [*used, driver])
    for rid, doc in ((base_id, base), (trained_id, trained)):
        fake.s3["gpu"].objects[run_key("alpasim", rid, "run.json")] = json.dumps(doc).encode()
    r = _pai("runs", "diff", f"alpasim/{base_id}", f"alpasim/{trained_id}")
    assert r.exit_code == 0 and r.stdout.splitlines()[-1] == "attributable: yes (1 change: request.ALPAGYM_RUN)", (
        r.output
    )
    d = json.loads(_pai("runs", "diff", f"alpasim/{base_id}", f"alpasim/{trained_id}", "--json").stdout)
    assert [(x["part"], x["name"], x["role"]) for x in d["rows"]] == [
        ("request", "ALPAGYM_RUN", "change"),
        ("inputs", "alpagym_driver", "follows"),
    ]
    moved = record(trained_id, {**asked, "ALPAGYM_RUN": gym}, [{**used[0], "version_id": "v2"}, driver])
    assert (
        lib_runs.diff_records(base, moved)["line"] == "confounded: 2 changes (request.ALPAGYM_RUN, inputs.scene_usdz)"
    )
    # A changed component is one change. A redeploy (both digests) is one change, and the component follows it
    comp = lambda sha: {**base, "code": {"components": [{"name": "alpasim", "ref": "v1", "git_sha": sha * 40}]}}
    assert lib_runs.diff_records(comp("1"), comp("2"))["line"] == "attributable: yes (1 change: components.alpasim)"
    redeploy = {**comp("2"), "harness": {**base["harness"], "pins_sha256": "d" * 64, "scripts_sha256": "e" * 64}}
    d = lib_runs.diff_records(comp("1"), redeploy)
    assert d["line"] == "attributable: yes (1 change: harness)" and [(x["name"], x["role"]) for x in d["rows"]] == [
        ("pins_sha256", "change"),
        ("scripts_sha256", "change"),
        ("alpasim", "follows"),
    ]
    # a harness candidate on a redeploy is a second change: the harness gate's pair must not hide a deploy
    cand = {
        **redeploy,
        "request": {"stage": "alpasim", "params": {**asked, "HARNESS": gym}},
        "harness": {**redeploy["harness"], "candidate": gym},
    }
    assert lib_runs.diff_records(comp("1"), cand)["line"] == "confounded: 2 changes (harness candidate, harness)"
    # a request's <x>_sha256 next to its changed <x> (a file and its hash) is one choice
    trial = lambda t, h: {**base, "request": {"stage": "alpasim", "params": {**asked, "trial": t, "trial_sha256": h}}}
    d = lib_runs.diff_records(trial("t1", "1" * 64), trial("t2", "2" * 64))
    assert d["line"] == "attributable: yes (1 change: request.trial)"
    assert lib_runs.diff_records(trial("t1", "1" * 64), trial("t1", "2" * 64))["changes"] == ["request.trial_sha256"]
    # PRESET_FILES follows a PRESET that adds or drops a file. New bytes of a file that both runs name are a change
    xfer = lambda presets, files: {
        **base,
        "stage": "transfer",
        "request": {"stage": "transfer", "params": {"PRESET": presets, **({"PRESET_FILES": files} if files else {})}},
    }
    mine = lambda h: f"my_night={h * 64}"
    d = lib_runs.diff_records(xfer("real2real_rain", ""), xfer("real2real_rain,my_night", mine("a")))
    assert d["line"] == "attributable: yes (1 change: request.PRESET)"
    d = lib_runs.diff_records(xfer("real2real_rain,my_night", mine("a")), xfer("real2real_rain,my_night", mine("b")))
    assert d["changes"] == ["request.PRESET_FILES"]
    d = lib_runs.diff_records(xfer("real2real_rain,my_night", mine("a")), xfer("real2real_snow,my_night", mine("b")))
    assert d["line"] == "confounded: 2 changes (request.PRESET, request.PRESET_FILES)"
    # The request keeps four files as their sha256 (stages.py): no names to compare, so a change. Against a run
    # without files it follows
    four = lambda h: ",".join(f"p{i}={(h if i == 0 else 'c') * 64}" for i in range(4))
    hashed = lambda h: json.loads(repo.stages().request("transfer", {"PRESET_FILES": four(h)}))["params"][
        "PRESET_FILES"
    ]
    assert hashed("a").startswith("sha256:")
    d = lib_runs.diff_records(
        xfer("real2real_rain,p0,p1,p2,p3", hashed("a")), xfer("real2real_snow,p0,p1,p2,p3", hashed("b"))
    )
    assert d["line"] == "confounded: 2 changes (request.PRESET, request.PRESET_FILES)"
    d = lib_runs.diff_records(xfer("real2real_rain", ""), xfer("real2real_rain,p0,p1,p2,p3", hashed("a")))
    assert d["line"] == "attributable: yes (1 change: request.PRESET)"
    # no request (an alpasim-batch, an older run.json): the harness explains no param change
    old = lambda sha, drv: {
        **{k: v for k, v in base.items() if k not in ("request", "harness")},
        "code": {"git_sha": sha * 40},
        "params": {"driver": drv},
    }
    assert (
        lib_runs.diff_records(old("1", "alpamayo1_5"), old("2", "vam"))["line"]
        == "confounded: 2 changes (harness, params.driver)"
    )

    def batch(rid: str, sha: str) -> dict:
        return {
            "schema": "physical-ai/run-manifest",
            "stage": "alpasim-batch",
            "run_id": rid,
            "status": "SUCCEEDED",
            "params": {
                "library": "core",
                "library_version": "1",
                "library_sha256": sha,
                "split_set": "gold",
                "split_seal": "f" * 64,
            },
        }

    assert lib_runs.diff_records(batch(base_id, "d" * 64), batch(trained_id, "d" * 64))["verdict"] == "no change"
    assert (
        lib_runs.diff_records(batch(base_id, "d" * 64), batch(trained_id, "e" * 64))["line"]
        == "not comparable: different evaluation set (library.sha256)"
    )

    # The scene set hashes the scenes' bytes: another file under the same name is another set. A batch without one warns
    def scenes(rid: str, sha: str) -> dict:
        b = batch(rid, "d" * 64)
        b["params"]["scene_set_sha256"] = sha
        return b

    assert lib_runs.diff_records(scenes(base_id, "1" * 64), scenes(trained_id, "1" * 64))["verdict"] == "no change"
    assert (
        lib_runs.diff_records(scenes(base_id, "1" * 64), scenes(trained_id, "2" * 64))["line"]
        == "not comparable: different scene set (scenes.set_sha256)"
    )
    d = lib_runs.diff_records(batch(base_id, "d" * 64), scenes(trained_id, "2" * 64))
    assert d["verdict"] == "no change" and any(n.startswith("WARNING: a: no scene set recorded") for n in d["notes"]), d
    # no library, so no scene set and no warning
    plain = lambda rid: {
        "schema": "physical-ai/run-manifest",
        "stage": "alpasim-batch",
        "run_id": rid,
        "params": {"batch_file": "b.yaml", "batch_sha256": "9" * 64},
    }
    d = lib_runs.diff_records(plain(base_id), plain(trained_id))
    assert d["verdict"] == "no change" and not any("scene set" in n for n in d["notes"]), d
    # a Report-job batch (batch.yaml, a code asset without .git) against a local one: the unknown commit is a note
    local, report = batch(base_id, "d" * 64), batch(trained_id, "d" * 64)
    local.update(
        params={**local["params"], "batch_file": "policy.yaml"}, code={"git_sha": "1" * 40, "git_dirty": False}
    )
    report.update(params={**report["params"], "batch_file": "batch.yaml"}, code={"git_sha": None, "git_dirty": None})
    d = lib_runs.diff_records(local, report)
    assert (
        d["verdict"] == "no change"
        and "b: no git commit recorded: the code of the two runs is not compared" in d["notes"]
    ), d


def test_runs_list_merges_each_run_s_status_and_refuses_hidden_prefixes(fake):
    r = _pai("runs", "list", "nurec", "--json")
    assert r.exit_code == 0, r.output
    status = {x["run_id"]: x["status"] for x in json.loads(r.output)["runs"]}
    # run.json, the Step Functions execution, the EC2 instance without run.json
    assert status == {R_DONE: "SUCCEEDED", R_SFN: "RUNNING", R_DIRECT: "RUNNING"}
    overview = _pai("runs", "list")
    assert overview.exit_code == 0 and any(
        line.split()[0] == "nurec" and "1 ok, 2 running" in line for line in overview.output.splitlines()
    ), overview.output
    assert "desktop" not in overview.output  # the desktop's workspace backups are never listed
    # runs/desktop/ is no run folder family
    assert "no runs" in _pai("runs", "list", "desktop").output
    for words in (
        ("files", "desktop/i-0123456789abcdef0"),  # pragma: allowlist secret  a placeholder instance ID
        ("logs", "transfer/phase1"),
    ):
        refused = _pai("runs", *words)
        assert refused.exit_code == 1 and "is not STAGE/RUN_ID" in refused.output, (words, refused.output)
    # a run of the restricted bucket (data ncore-export, labels export) needs --lake
    refused = _pai("runs", "show", f"ncore-export/{R_DONE}")
    assert refused.exit_code == 1 and "add --lake" in refused.output, refused.output


def test_runs_logs_and_job_print_redacted_text_without_escapes(fake):
    fake.s3["gpu"].objects[f"{P_DONE}nurec.log"] = (
        f"\x1b]0;title\x07\x1b[31mERROR\x1b[0m HF_TOKEN={HF}\n\x9b2J key {AKID}\n".encode()
    )

    class Logs:
        def get_log_events(self, **_):
            return {"events": [{"message": f"\x1b[1mstep\x1b[0m export HF_TOKEN={HF}"}]}

    fake.others["logs"] = Logs()
    for words in (
        ("logs", f"nurec/{R_DONE}"),
        ("logs", f"nurec/{R_DONE}", "--tail", "--json"),
        ("job", "j-1"),
        ("job", "j-1", "--json"),
    ):
        r = _pai("runs", *words)
        assert r.exit_code == 0, (words, r.output)
        assert HF not in r.output and AKID not in r.output and "…(redacted)" in r.output, (words, r.output)
        assert not ESCAPES & set(r.output), (words, repr(r.output))
    job = _pai("runs", "job", "j-1").output
    assert "HF_TOKEN=…(redacted)" in job and "QC_KEY=raw/d1/a.mp4" in job and "step" in job


# Made-up AlpaSim lines in the pinned format: one table row follows a colour escape, one a \r over a progress line
METRICS = "runtime-0-1     | 08:00:01.000 INFO:\tAggregated metrics for r-1: {"
RESULT_LOG = (
    "runtime-0-1     | 08:00:01.000 INFO:\tSaved 12 metric rows to /mnt/log_dir/rollouts\n"
    f"{METRICS}'offroad': '0.4242'}}\n"
    "runtime-0-1     | ───────── Results ─────────\n"
    "runtime-0-1     | ┏━━━━━━━━━┳━━━━━━━━┓\n"
    "runtime-0-1     | ┃ Metric  ┃ Value  ┃\n"
    "runtime-0-1     | │ offroad │ 0.4242 │\n"
    "\x1b[36mruntime-0-1     |\x1b[0m │ comfort │ 0.4242 │\n"
    "runtime-0-1     | 50%\r│ collide │ 0.4242 │\n"
    "runtime-0-1     | └─────────┴────────┘\n"
    "[PHASE +90s] SUCCESS: simulation completed\n"
)


def test_runs_logs_withholds_alpasim_result_lines_of_a_confidential_run(fake, monkeypatch):
    """R-CONF: on PhysicalAI-AV data, or when that decision does not read, each result block is one withheld line
    (flywheel-ops D9)."""
    from pipeline_cli.core import mask
    from pipeline_cli.lib import bench as lib_bench
    from pipeline_cli.lib.follow import WITHHELD

    fake.s3["gpu"].objects[f"{P_DONE}nurec.log"] = RESULT_LOG.encode()
    said = []

    def decide(value):
        def run(_reader, d, run_id, doc=None):
            said.append(f"{d}/{run_id}")
            if isinstance(value, Exception):
                raise value
            return value

        return run

    for value in (True, OSError("no read")):
        monkeypatch.setattr(lib_bench, "lineage_confidential", decide(value))
        for words in ((), ("--json",)):
            r = _pai("runs", "logs", f"nurec/{R_DONE}", *words)
            assert r.exit_code == 0, (value, words, r.output)
            assert "0.4242" not in r.output and "Aggregated metrics" not in r.output, (value, words, r.output)
            assert r.output.count(WITHHELD) == 2, (value, words, r.output)  # the result line, the table
            assert "Results" in r.output and "SUCCESS: simulation completed" in r.output and "Saved 12" in r.output
    assert said == [f"nurec/{R_DONE}"] * 4  # one decision per read
    monkeypatch.setattr(lib_bench, "lineage_confidential", decide(False))
    r = _pai("runs", "logs", f"nurec/{R_DONE}")
    assert r.exit_code == 0 and r.output == mask.for_terminal(RESULT_LOG) and WITHHELD not in r.output, r.output
    # a log without a result line asks nothing
    fake.s3["gpu"].objects[f"{P_DONE}nurec.log"] = b"step 1\nstep 2\n"
    said.clear()
    assert _pai("runs", "logs", f"nurec/{R_DONE}").output == "step 1\nstep 2\n" and said == []
    # the last MiB starts after the marker of a result line: its values are not printed
    rest = "'offroad': '0.4242'}\n"
    log = METRICS + rest + "s" * (prefixes.TEXT_MAX - len(rest) - 1) + "\n"
    fake.s3["gpu"].objects[f"{P_DONE}nurec.log"] = log.encode()
    for words in ((), ("--tail",)):  # a log opens at its end, as in pai ui
        r = _pai("runs", "logs", f"nurec/{R_DONE}", *words)
        assert r.exit_code == 0 and r.output.startswith("sss") and "0.4242" not in r.output, r.output[:300]
        assert "with --head for the start)" in r.output
    # any other text file starts at the head without --head
    lines = "first\n" + "s" * prefixes.TEXT_MAX + "\nlast\n"
    for name, words in (("nurec.log", ("--head",)), ("summary.txt", ("--file", "summary.txt"))):
        fake.s3["gpu"].objects[f"{P_DONE}{name}"] = lines.encode()
        r = _pai("runs", "logs", f"nurec/{R_DONE}", *words)
        assert r.exit_code == 0 and r.output.startswith("first\n") and "last\n" not in r.output, r.output[:300]
        assert "with --tail for the end)" in r.output
    r = _pai("runs", "logs", f"nurec/{R_DONE}", "--head", "--tail")
    assert r.exit_code == 1 and "drop --tail" in r.output


def test_runs_logs_without_a_runner_log_says_whether_the_run_ended(fake):
    """An ended run's runner did not upload one. A running run, or one without run.json yet, writes it as it runs."""
    objs = fake.s3["gpu"].objects
    objs.pop(f"{P_DONE}nurec.log", None)
    doc = json.loads(objs[f"{P_DONE}run.json"])
    for status, said in (("SUCCEEDED", "its runner did not upload one"), ("RUNNING", "writes it while it runs")):
        objs[f"{P_DONE}run.json"] = json.dumps({**doc, "status": status}).encode()
        r = _pai("runs", "logs", f"nurec/{R_DONE}")
        assert r.exit_code == 1 and said in r.output, (status, r.output)
    objs.pop(f"{P_DONE}run.json")
    assert "writes it while it runs" in _pai("runs", "logs", f"nurec/{R_DONE}").output


def test_runs_logs_file_reads_another_text_file_of_the_folder_and_only_a_listed_log_of_a_confidential_run(
    fake, monkeypatch
):
    """R-CONF: a confidential run reads only follow.confidential_logs. A JSON file can hold values that no line rule
    finds."""
    from pipeline_cli.lib import bench as lib_bench
    from pipeline_cli.lib.follow import WITHHELD

    fake.s3["gpu"].objects[f"{P_DONE}train.log"] = RESULT_LOG.encode()
    fake.s3["gpu"].objects[f"{P_DONE}quality.json"] = b'{"psnr": 31.4159}'
    for confidential in (True, False):
        monkeypatch.setattr(lib_bench, "lineage_confidential", lambda *_, c=confidential: c)
        r = _pai("runs", "logs", f"nurec/{R_DONE}", "--file", "train.log")
        assert r.exit_code == 0 and ("0.4242" not in r.output) == confidential, (confidential, r.output)
        assert (WITHHELD in r.output) == confidential and "SUCCESS: simulation completed" in r.output
        r = _pai("runs", "logs", f"nurec/{R_DONE}", "--file", "quality.json")
        assert (r.exit_code, "31.4159" in r.output) == ((1, False) if confidential else (0, True)), r.output
        # AlpaSim's service logs print results in their own formats
        fake.s3["gpu"].objects[f"{P_DONE}txt-logs/eval.log"] = b"collision_rate 0.31415\n"
        r = _pai("runs", "logs", f"nurec/{R_DONE}", "--file", "txt-logs/eval.log")
        assert (r.exit_code, "0.31415" in r.output) == ((1, False) if confidential else (0, True)), r.output
    for name, why in (
        ("../other/run.json", "a path in the run's folder"),
        ("output/a/artifacts/last.usdz", "not a text file"),
        ("missing.log", "lists the run's files"),
    ):
        r = _pai("runs", "logs", f"nurec/{R_DONE}", "--file", name)
        assert r.exit_code == 1 and why in r.output, (name, r.output)


def test_runs_logs_file_refuses_every_unlisted_file_of_a_confidential_run(fake, monkeypatch):
    """R-CONF, fail closed, in any folder."""
    from pipeline_cli.lib import bench as lib_bench
    from pipeline_cli.lib.follow import WITHHELD

    refused = {
        f"nurec/{R_DONE}": ("quality.log", "output/a/train.log", "quality/val/main.log"),
        f"alpasim/{R_SIM}": ("wizard-output.log", "nurec/wizard-output.log", "nurec/txt-logs/driver.log"),
        f"alpagym/{R_GYM}": ("runs/r/alpasim/txt-logs/driver.log", "train.log"),
    }
    for ref, names in refused.items():
        for name in names:
            fake.s3["gpu"].objects[run_key(*ref.split("/"), name)] = b"Validation: test/psnr=27.2525\n"
    for name in ("alpasim.log", "image-build.log", "boot-1.log"):  # boot-1.log: a launch that failed at boot
        fake.s3["gpu"].objects[run_key("alpasim", R_SIM, name)] = RESULT_LOG.encode()
    for confidential in (True, False):
        monkeypatch.setattr(lib_bench, "lineage_confidential", lambda *_, c=confidential: c)
        for ref, names in refused.items():
            for name in names:
                r = _pai("runs", "logs", ref, "--file", name)
                got = (r.exit_code, "27.2525" in r.output)
                assert got == ((1, False) if confidential else (0, True)), (ref, name, r.output)
        for name in ("alpasim.log", "image-build.log", "boot-1.log"):
            r = _pai("runs", "logs", f"alpasim/{R_SIM}", "--file", name)
            assert r.exit_code == 0 and ("0.4242" not in r.output) == confidential, (name, r.output)
            assert (WITHHELD in r.output) == confidential, (name, r.output)


def test_a_rich_panel_and_uv_s_cause_lines_stay_and_an_eval_table_is_withheld():
    """The eval table is rich's heavy-head box. A read that starts inside it withholds rows until the table ends."""
    from pipeline_cli.core import mask

    panel = [
        "╭──────── Traceback (most recent call last) ────────╮",
        "│ /repo/src/runtime.py:12 in <module>               │",
        "╰───────────────────────────────────────────────────╯",
        "ValueError: no such scene",
        "  × No solution found when resolving dependencies:",
        "  ╰─▶ Because torch==2.9 has no wheel for this platform",
    ]
    out = mask.Results(True, "W")(panel + RESULT_LOG.split("\n"))  # a \r stays inside its line, as runs logs reads
    assert out[: len(panel)] == panel and out.count("W") == 2 and "0.4242" not in "\n".join(out), out
    rows = ["runtime-0-1  | │ offroad │ 0.4242 │", "runtime-0-1  | └─────────┴────────┘", "after"]
    assert mask.Results(True, "W", inside=True)(rows) == ["W", "after"]
    # a value row is withheld where the table state cannot see its table
    value = "runtime-0-1  | │ offroad │  0.42 ± 0.01  │ max │"
    for cut in (
        ["[PHASE +9s] scenes ok", value, rows[1]],
        ["runtime-0-1  | ┏━━━┓", "driver-0-1   | └── plugin loaded", value],
        ["runtime-0-1  | ╭────┬────╮", value, "runtime-0-1  | ╰────┴────╯"],
    ):
        assert "0.42" not in "\n".join(mask.Results(True, "W")(cut)), cut
    code = ["╭── Traceback ──╮", "│ ❱ 11 │ y = 0.5 * x  │", "╰───────────────╯"]
    assert mask.Results(True, "W")(code) == code


def test_a_wrapped_metrics_record_and_a_metric_with_a_decimal_are_withheld():
    """Fail closed: an aggregated-metrics block ends at a blank line. A known metric next to a decimal is withheld
    anywhere, a name alone stays."""
    from pipeline_cli.core import mask

    lines = [
        "runtime-0-1  | 12:00:00.000 INFO:\tAggregated metrics for r-1: {",
        "runtime-0-1  |   'offroad': '0.4242',",
        "runtime-0-1  | 'wrong_lane': '0.5151'",
        "runtime-0-1  | }",
        "runtime-0-1  | ",
        "runtime-0-1  |   indented, after the blank line",
        "summary: minADE6 = 0.9393 m over 3 rollouts",
        "eval_relevant|0.3131",
        "time_aggregation=offroad=max collision_any=max",
        "done",
    ]
    out = mask.Results(True, "W")(lines)
    assert out == ["W", "runtime-0-1  | ", "runtime-0-1  |   indented, after the blank line", "W", *lines[-2:]], out
    assert mask.Results(False, "W")(lines) == lines  # operator data: nothing withheld
    # a new log record (time and level, with or without a date) ends the block
    session = "runtime-0-1  | 12:00:00.123 [W0] INFO:\tSession COMPLETED: uuid=r-1"
    dated = "driver-0-1   | [2026-01-01 12:00:00,123][__main__][INFO] - Closing session r-1"
    record = [lines[0], *lines[1:4], session, lines[0], "runtime-0-1  | 2.5151}", dated]
    assert mask.Results(True, "W")(record) == ["W", session, "W", dated]
    # a wrap inside a key of an open dict goes on too, until its }
    cut = [lines[0] + "'a': '0.1', 'pro", "runtime-0-1  | gress_x': '0.7171'}", "runtime-0-1  | plain line"]
    assert mask.Results(True, "W")(cut) == ["W", cut[-1]]
    assert mask.Results(True, "W")([cut[0], dated, session]) == ["W", dated, session]  # a record ends an open one
    # a read inside the log may start inside a wrapped dict
    assert mask.Results(True, "W", inside=True)(["runtime-0-1  | 7171'}", "plain"]) == ["W", "plain"]


def test_the_pinned_alpasim_result_shapes_are_withheld():
    """A lock on the pinned AlpaSim's result formats: a format change that the rule misses fails here first."""
    from pipeline_cli.core import mask

    record = (
        "runtime-0-1     | 08:00:01.000 [W0] INFO:\tAggregated metrics for 0a1b2c3d-0000-4000-8000-000000000001: "
        "{'collision_front': '0.0000', 'offroad': '0.4242', 'progress': '0.9191'}"
    )
    row = "runtime-0-1     | │ offroad                             │     0.42     │       max        │"
    top = "runtime-0-1     | ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┓"
    assert mask.result_line(record) and mask.result_line(row, in_table=True) and mask.result_line(top)
    assert mask.Results(True, "W")([record, "x", top, row]) == ["W", "x", "W"]
    # the minADE scorer's and the modifiers' names (scripts/flywheel/metric_contract.json)
    for named in ("'min_ade@3.0s(GT)': '1.2345'", "min_ade@3.0s(GT)_std = 0.1234", "duration_frac_20s: 0.4242"):
        assert mask.result_line(named), named
    # the Alpamayo drivers' reasoning text (alpamayo_base.py, alpamayo2_model.py: '%s Chain-of-Causation: %s')
    coc = "driver-0-1      | [2026-01-01 12:00:00,123][alpasim_driver][INFO] - Alpamayo15Model Chain-of-Causation: slow"
    nxt = "driver-0-1      | [2026-01-01 12:00:00,200][alpasim_driver][INFO] - Closing session r-1"
    assert mask.Results(True, "W")([coc, nxt]) == ["W", nxt] and mask.Results(False, "W")([coc]) == [coc]
    # a wrap goes on until the next log record or a blank line
    wrapped = [coc, "driver-0-1      | down: a pedestrian } crosses", nxt, "driver-0-1      | ", "x"]
    assert mask.Results(True, "W")(wrapped) == ["W", nxt, "driver-0-1      | ", "x"]
    # a new metric of an AlpaSim pin move is withheld too
    contract = json.loads((ROOT / "scripts/flywheel/metric_contract.json").read_text())
    for name in contract["metrics"]:
        assert mask.result_line(f"{name.replace('*', '1')}: 0.4242"), name


def test_runs_logs_withholds_a_running_suite_run_whose_register_names_no_scene(fake):
    """R-CONF, fail closed: a SUITE run's register names no NVIDIA scene, and it has no run.json until its end."""
    from pipeline_cli.lib import follow

    rid = ulid_run(30)
    fake.s3["lake"].objects[layout.register_key(rid)] = json.dumps({"run_id": rid, "stage": "alpasim"}).encode()
    fake.s3["gpu"].objects[run_key("alpasim", rid, "alpasim.log")] = RESULT_LOG.encode()
    for words in ((), ("--tail",)):
        r = _pai("runs", "logs", f"alpasim/{rid}", *words)
        assert r.exit_code == 0 and "0.4242" not in r.output and follow.WITHHELD in r.output, (words, r.output)


def test_runs_job_withholds_result_lines_unless_the_job_s_run_is_on_operator_data(fake, monkeypatch):
    """R-CONF: a job with no run fails closed. lib.follow.confidential_run decides for a job's run."""
    from pipeline_cli.lib import follow

    arrow = "  ╰─▶ Because foo==9 depends on bar>2, we can conclude that your requirements are unsatisfiable."

    class Logs:
        def get_log_events(self, **_):
            return {"events": [{"message": x} for x in [*RESULT_LOG.splitlines(), arrow]]}

    fake.others["logs"] = Logs()
    for words in ((), ("--json",)):
        r = _pai("runs", "job", "j-1", *words)  # no RUN_ID: no run decides
        assert r.exit_code == 0 and "0.4242" not in r.output and follow.JOB_WITHHELD in r.output, (words, r.output)
        assert "SUCCESS: simulation completed" in r.output and "requirements are unsatisfiable" in r.output
    asked = []
    job = Reader.job
    run = {"b": "restricted", "dir": "ncore", "id": R_DONE}
    monkeypatch.setattr(Reader, "job", lambda self, job_id: {**job(self, job_id), "run": run})
    for confidential in (True, False):
        monkeypatch.setattr(follow, "confidential_run", lambda _r, *ref, c=confidential: asked.append(ref) or c)
        out = _pai("runs", "job", "j-1").output
        assert ("0.4242" in out) is not confidential and (follow.JOB_WITHHELD in out) is confidential, out
    assert asked == [("restricted", "ncore", R_DONE)] * 2


def test_runs_jobs_and_job_reach_the_dataset_import_s_array_job_and_its_children(fake):
    """A child of the array job is <job ID>:<index>."""
    fake.ssm.params["/pai-auto/ingest/dataset-import-job-queue"] = "pai-auto-dataset-import"
    parent = "0123abcd-0000-4000-8000-00000000000a"
    fake.others["batch"].jobs += [
        {
            "jobId": j,
            "jobName": "dataset-import-zod",
            "status": "FAILED",
            "createdAt": MS,
            "_queue": "pai-auto-dataset-import",
        }
        for j in (parent, f"{parent}:1")
    ]
    r = _pai("runs", "jobs", "--queue", "dataset-import")
    assert r.exit_code == 0 and f"FAILED  dataset-import  {parent}  dataset-import-zod" in r.output, r.output
    for j in (parent, f"{parent}:1"):
        r = _pai("runs", "job", j)
        assert r.exit_code == 0 and "queue: dataset-import (dataset-import)" in r.output, r.output
    assert _pai("runs", "job", f"{parent}:x").exit_code != 0


def test_data_status_follows_each_file_of_a_drive_through_its_stages(fake):
    r = _pai("data", "status", "--drive", "d1", "--src-region", "us-east-2")
    assert r.exit_code == 0, r.output
    lines = [line.strip() for line in r.output.splitlines()]
    assert {"a.mp4  QC PASS, anonymised, clips", "b.mp4  QC FAIL", "recording rec.mcap  probed"} <= set(lines), lines


def test_a_restricted_drive_shows_its_files_its_newest_and_its_current_extraction(fake):
    """As the UI's drive page and data status read it. A payload key is refused."""
    old, new = layout.new_run_id(ms=1793354400000, rnd=1), layout.new_run_id(ms=1793354460000, rnd=2)
    src, did = "own", "dr-test1"
    raw = layout.drive_prefix("raw", src, did)
    fake.s3["lake"].objects.update(
        {
            layout.drive_key(did): json.dumps({"drive_id": did, "source": src, "status": "active"}).encode(),
            layout.clip_done_key(src, did, "cam"): b"{}",
        }
    )
    fake.s3["restricted"].objects.update(
        {
            raw + "part-0000.mcap": b"m",
            layout.qc_key(True, src, did, "part-0000.mcap"): b"{}",
            layout.qc_key(True, src, did, "cam.mp4"): b"{}",
            layout.qc_key(True, src, did, "rear.mp4"): b"{}",
            layout.drive_prefix("extracted", src, did, old) + "cameras/cam.mp4": b"v",
            **{
                layout.extracted_record_key(src, did, rid, "verdict.json"): json.dumps(
                    {"verdict": v, "ncore_ready": v == "PASS"}
                ).encode()
                for rid, v in ((old, "PASS"), (new, "FAIL"))
            },
        }
    )
    reader = Reader(fake)
    assert reader.drives()[0] == did and "d1" in reader.drives()
    d = reader.drive(did)
    assert (d["source"], d["places"]["raw"], d["places"]["clips"][0]) == (src, ["restricted", raw], "lake")
    assert [(o["key"], o["manifest_key"]) for o in d["recordings"]] == [
        (raw + "part-0000.mcap", layout.qc_key(True, src, did, "part-0000.mcap"))
    ]
    cam, rear = d["files"]
    assert (cam["name"], cam["qc"], cam["camera"], cam["clips_prefix"]) == (
        "cam.mp4",
        "PASS",
        True,
        layout.clips_prefix(src, did),
    )
    assert (rear["clips_prefix"], d["split_incomplete"], d["clips_index"]) == (None, ["rear"], None)
    assert (d["recording_verdict"]["run"], d["recording_verdict"]["current"]) == (new, old)
    with pytest.raises(prefixes.KeyRefused, match="payload"):
        reader.text("restricted", layout.drive_prefix("extracted", src, did, old) + "cameras/cam.mp4", False)
    r = _pai("data", "status", "--drive", did, "--src-region", "us-east-2")
    assert r.exit_code == 0, r.output
    assert f"recording {did}: FAIL (extraction run {new})" in r.output, r.output
    assert f"current: {old} (the newest PASS extraction)" in r.output, r.output
    assert "split incomplete: rear" in r.output and "runs jobs" in r.output and "--queue" not in r.output, r.output


def test_data_status_of_an_imported_scene_names_its_clips_not_the_upload_steps(fake):
    """A drive record of kind import: the import job wrote its clips, so no verdict, raw/ files or upload steps."""
    src, did = "nuscenes", "nuscenes-scene-0061"
    fake.s3["lake"].objects[layout.drive_key(did)] = json.dumps(
        {"drive_id": did, "source": src, "status": "active", "kind": "import", "scene": "scene-0061"}
    ).encode()
    fake.s3["lake"].objects[layout.clips_index_key(src, did)] = b"{}"
    r = _pai("data", "status", "--drive", did, "--src-region", "us-east-2")
    assert r.exit_code == 0, r.output
    assert f"drive {did}: imported scene scene-0061, clips in s3://" in r.output, r.output
    assert "clips: every camera cut (clips.json)" in r.output, r.output
    assert "no verdict yet" not in r.output and "(no files)" not in r.output and "raw → QC" not in r.output, r.output


def test_data_status_names_data_ncore_only_when_the_anonymised_videos_exist(fake):
    """With -c anonymise=true the NCore job reads anonymised/, so the next step waits for each blurred video."""
    run, src, did = layout.new_run_id(ms=1793354400000, rnd=3), "own", "dr-test2"
    fake.ssm.params["/pai-auto/ingest/anonymise-job-queue"] = "pai-auto-anonymise"
    fake.s3["lake"].objects[layout.drive_key(did)] = json.dumps(
        {"drive_id": did, "source": src, "status": "active"}
    ).encode()
    fake.s3["restricted"].objects.update(
        {
            layout.extracted_record_key(src, did, run, "verdict.json"): json.dumps(
                {"verdict": "PASS", "ncore_ready": True, "passed_cameras": ["cam"]}
            ).encode(),
            layout.extracted_record_key(src, did, run, "rig.json"): json.dumps(
                {"sensors": {"cam": {"type": "camera"}, "rear": {"type": "camera"}}}
            ).encode(),
        }
    )
    wait = _pai("data", "status", "--drive", did, "--src-region", "us-east-2").output
    assert "next: wait: the anonymise job has not written the blurred video of cam yet" in wait, wait
    assert f"{CLI} runs jobs --queue anonymise); then {CLI} data ncore --drive {did}" in wait, wait
    fake.s3["lake"].objects[layout.drive_prefix("anonymised", src, did) + "cam.mp4.anon.json"] = json.dumps(
        {
            "verdict": "PASS",
            "original": {
                "uri": f"s3://restricted-bucket/{layout.drive_prefix('extracted', src, did, run)}cameras/cam.mp4"
            },
        }
    ).encode()
    ready = _pai("data", "status", "--drive", did, "--src-region", "us-east-2").output
    assert f"next: {CLI} data ncore --drive {did} [--start-s S]" in ready, ready


def test_a_jittery_ncore_run_warns_in_data_status_and_in_the_nurec_plan_of_its_copy(fake, cli_calls):
    """The WARNING line comes just before the start line. A folder that is no NCore run's copy gets none."""
    rc = repo.run_catalog()
    run, src, did = layout.new_run_id(ms=1793354400000, rnd=4), "own", "dr-test3"
    warning = "poses:jitter:p95=1.5deg,max=10deg"
    checks = json.dumps(
        {
            "schema": "physical-ai/ncore-checks",
            "verdict": "PASS",
            "drive": did,
            "run": run,
            "warnings": ["georef:no_gnss", warning],
        }
    ).encode()
    reg = {
        **rc.register_record(
            run,
            stage="ncore",
            job="ncore",
            region="us-east-2",
            launcher="bin/data_ncore.py",
            command="data ncore",
            backend="batch",
            wait_min=60,
        ),
        "sources": [src],
        "drive_ids": [did],
    }
    fake.s3["lake"].objects[layout.register_key(run)] = json.dumps(reg).encode()
    for where in ("restricted", "gpu"):
        fake.s3[where].objects[layout.ncore_checks_key(src, did, run)] = checks
    status = _pai("data", "status", "--run", run, "--src-region", "us-east-2").output
    assert f"{warning}: the camera poses jump between frames; check the odometry" in status, status
    copy = f"s3://gpu-bucket/{layout.drive_prefix('ncore', src, did, run)}sequence/"
    for words in (
        ("launch", "nurec", "--dataset-s3", copy),
        ("pipeline", "run", "--dataset-s3", copy),
        ("pipeline", "improve", "--dataset-s3", copy),
    ):
        lines = _pai(*words).output.splitlines()
        assert lines[-2] == "WARNING: poses jitter (p95 1.5°, max 10°): check the odometry of this drive", lines
        assert lines[-1].startswith("start it: "), lines
    assert "WARNING" not in _pai("launch", "nurec", "--dataset-s3", "s3://gpu-bucket/datasets/scene/").output


def test_data_status_without_a_drive_or_run_lists_the_drives(fake):
    fake.s3["lake"].objects.update(
        {"raw/d2/c.mp4": b"c", "extracted/d2/verdict.json": b'{"verdict": "PASS"}', "raw/\x1b[31mx/v.mp4": b"v"}
    )
    r = _pai("data", "status", "--src-region", "us-east-2", "--json")
    assert r.exit_code == 0, r.output
    rows = {d["name"]: d for d in json.loads(r.output)}
    assert {n: (d["videos"], d["recordings"], d["verdict"], d["ncore_ready"]) for n, d in rows.items()} == {
        "d1": (2, 1, "RUNNING", None),
        "d2": (1, 0, "PASS", False),
        "x": (1, 0, None, None),
    }
    text = _pai("data", "status", "--src-region", "us-east-2").output
    assert "d1  2 video(s), 1 recording file(s), recording RUNNING" in text and "--drive DRIVE" in text, text
    assert not ESCAPES & set(text), repr(text)


def test_data_status_filters_the_drives_by_vehicle_month_and_campaign(fake):
    """A month matches a record's date or month. A bad month is refused before any read."""

    def record(did, **meta):
        fake.s3["lake"].objects[layout.drive_key(did)] = json.dumps(
            {"schema_version": 1, "drive_id": did, "source": "own", "kind": "video", "status": "active", **meta}
        ).encode()

    record("dr-a", vehicle_id="van01", date="2026-10-30", campaign="winter")
    record("dr-b", vehicle_id="van01", month="2026-11")
    record("dr-c", vehicle_id="van02", date="2026-11-02", campaign="winter")

    def names(*opts):
        r = _pai("data", "status", *opts, "--src-region", "us-east-2", "--json")
        assert r.exit_code == 0, r.output
        return sorted(d["name"] for d in json.loads(r.output))

    assert names("--vehicle", "van01") == ["dr-a", "dr-b"]
    assert names("--month", "2026-11") == ["dr-b", "dr-c"]
    assert names("--vehicle", "van01", "--month", "2026-11") == ["dr-b"]
    assert names("--campaign", "winter") == ["dr-a", "dr-c"]
    assert names("--campaign", "none") == []
    rows = {
        d["name"]: d
        for d in json.loads(_pai("data", "status", "--vehicle", "van02", "--src-region", "us-east-2", "--json").output)
    }
    assert (rows["dr-c"]["vehicle"], rows["dr-c"]["when"], rows["dr-c"]["campaign"]) == (
        "van02",
        "2026-11-02",
        "winter",
    )
    assert _pai("data", "status", "--month", "2026-13", "--src-region", "us-east-2").exit_code != 0
    assert _pai("data", "status", "--drive", "dr-a", "--vehicle", "van01", "--src-region", "us-east-2").exit_code != 0
