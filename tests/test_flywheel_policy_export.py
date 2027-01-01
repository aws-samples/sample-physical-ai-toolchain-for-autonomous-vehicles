"""A Policy's reviewed failure set for your own trainer (bin/flywheel.py export ROLE=policy) and its reader. Offline,
on made-up records (docs/design/byo-models.md D3-D5)."""

import contextlib
import hashlib
import io
import json
import shlex
import time

import pytest
from click.testing import CliRunner

from aws_fakes import ulid_run
from helpers import ROOT, SETTINGS_ENV, load_module
from test_flywheel import ListStore
from test_run_catalog import rc

from pipeline_cli import cli
from pipeline_cli.core import hints, runner
from pipeline_cli.core.errors import BadKey
from pipeline_cli.lib import flywheel as lib_flywheel
from stacks import layout as L

REGION, BUCKET = "us-east-2", "gpu-bucket"
NUREC, GOLD, LAUNCH, BARE, MINE, REVIEW = (ulid_run(n) for n in (80, 81, 82, 83, 84, 85))
NV = "clipgt-a1b2c3d4-0000-4000-8000-000000000000"
SEQ = f"s3://{BUCKET}/ncore/source=own/drive_id=drive-one/run_id={ulid_run(86)}/sequence/"
PF_PATH = "scripts/flywheel/policy_failures.py"
PF = load_module("policy_failures_test", ROOT / PF_PATH)


def _put(store, key: str, doc) -> bytes:
    body = doc if isinstance(doc, bytes) else json.dumps(doc).encode()
    store.objects[key] = (body, '"x"', None)
    return body


def _failure(launch: str, rollout: str) -> dict:
    folder = f"s3://{BUCKET}/{L.run_prefix('alpasim', launch)}"
    return {
        "launch": f"alpasim/{launch}",
        "scenario": None,
        "driver": "own_student",
        "repeat": 1,
        "rollout": 0,
        "metrics": {"collision_at_fault": 1.0},
        "video": f"{folder}videos/clipgt-own/{rollout}/",
        "at_s": 3.0,
        "video_s": 4.0,
    }


def _scene(key: str, failures: list, drives: list) -> dict:
    return {
        "scene": key,
        "key": key,
        "uuid": None,
        "odd": [],
        "drivers": ["own_student"],
        "scenarios": [],
        "metrics": ["collision_at_fault"],
        "groups": [],
        "sources": [],
        "drives": drives,
        "training": True,
        "held_out": [],
        "failures": failures,
    }


def _store(kept: list, complete: bool = True, drives: tuple = ("drive-one",), error_model=False) -> ListStore:
    """An operator scene (one launch kept its steps, one did not), an NVIDIA scene and a gold scene."""
    store = ListStore(server_time=time.time())
    _put(
        store,
        L.run_prefix("nurec", NUREC) + "run.json",
        {"stage": "nurec", "run_id": NUREC, "inputs": [{"name": "dataset", "uri": SEQ}], "params": {}},
    )
    gold = SEQ.replace("drive-one", "drive-gold")
    _put(
        store,
        L.run_prefix("nurec", GOLD) + "run.json",
        {"stage": "nurec", "run_id": GOLD, "inputs": [{"name": "dataset", "uri": gold}], "params": {}},
    )
    folder = L.run_prefix("alpasim", LAUNCH)
    sums = _put(store, folder + "steps/clipgt-own/r0/SHA256SUMS", f"{'d' * 64}  steps.jsonl\n".encode())
    index = _put(
        store,
        folder + "steps/index.json",
        {
            "v": 1,
            "refused": [],
            "rollouts": [
                {
                    "clipgt_id": "clipgt-own",
                    "rollout_id": "r0",
                    "steps": 40,
                    "frames": 40,
                    "egomotion_error_model": error_model,
                    "sha256": hashlib.sha256(sums).hexdigest(),
                }
            ],
        },
    )
    _put(
        store,
        folder + "run.json",
        {
            "stage": "alpasim",
            "run_id": LAUNCH,
            "harness": {"pins_sha256": "a" * 64, "scripts_sha256": "b" * 64},
            "params": {
                "start_offset_us": "2000000",
                "driver_plugin_dist": "own-student==1.0",
                "driver_plugin_sha256": "c" * 64,
                "driver_weights_sha256": "e" * 64,
            },
            "outputs": [
                {
                    "uri": f"s3://{BUCKET}/{folder}steps/",
                    "name": "rollout_steps",
                    "sha256": hashlib.sha256(index).hexdigest(),
                }
            ],
        },
    )
    _put(store, L.run_prefix("alpasim", BARE) + "run.json", {"stage": "alpasim", "run_id": BARE, "params": {}})
    failures = {
        "v": 1,
        "source": {"run": f"alpasim-batch/{ulid_run(87)}"},
        "contract": 7,
        "rules": {"source": "default"},
        "split": {"checked": False},
        "counts": {},
        "not_read": [],
        "scenes": [
            _scene(f"nurec:{NUREC}", [_failure(LAUNCH, "r0"), _failure(BARE, "r1")], list(drives)),
            _scene(NV, [_failure(LAUNCH, "r2")], ["drive-one"]),
            _scene(f"nurec:{GOLD}", [_failure(LAUNCH, "r0")], ["drive-one"]),
        ],
    }
    body = _put(store, L.run_prefix("flywheel-mine", MINE) + "failures.json", failures)
    _put(
        store,
        L.run_prefix("flywheel-review", REVIEW) + "review.json",
        {
            "v": 1,
            "mine_run": f"flywheel-mine/{MINE}",
            "failures_sha256": hashlib.sha256(body).hexdigest(),
            "kept": [{"scene": k, "key": k} for k in kept],
            "dropped": [],
            "undecided": [] if complete else ["x"],
            "held_out": [],
            "complete": complete,
            "note": "near misses at the gate",
        },
    )
    return store


@pytest.fixture
def files(tmp_path):
    """Criteria for train and heldout, and a held-out library on a gold split."""
    (tmp_path / "split.csv").write_text(
        f"drive,set,scene\ndrive-one,train,nurec:{NUREC}\ndrive-gold,gold,nurec:{GOLD}\n"
    )
    lib = tmp_path / "heldout.yaml"
    lib.write_text("library:\n  name: heldout\n  version: 1\n  split: split.csv\n  set: gold\n")
    crit = tmp_path / "criteria.yaml"
    crit.write_text(
        "criteria:\n"
        "  - name: no-collision\n    metric: collision_at_fault\n    scope: train\n    target: {max: 0}\n"
        "  - name: heldout-not-worse\n    metric: collision_at_fault\n    scope: heldout\n    target: {vs: baseline}\n"
    )
    return {"CRITERIA": str(crit), "LIBRARY": str(lib)}


@pytest.fixture
def launcher(monkeypatch):
    mod = load_module("flywheel_policy_export_test", ROOT / "bin/flywheel.py")
    mod.RC = rc  # so that the store's exceptions match
    monkeypatch.setattr(mod, "contract", lambda component, key, region: BUCKET)
    return mod


def _run(launcher, store, env: dict, capsys) -> tuple:
    """The export with ALLOW_UNREDACTED=1 (operator drives are unredacted); an env value of None is not set."""
    env = {
        **SETTINGS_ENV,
        "REGION": REGION,
        "ROLE": "policy",
        "NAME": "own",
        "REVIEW_RUN": f"flywheel-review/{REVIEW}",
        "ALLOW_UNREDACTED": "1",
        **env,
    }
    env = {k: v for k, v in env.items() if v is not None}
    code = launcher.main(["export"], env, lambda bucket, region: store)
    out = capsys.readouterr()
    return code, out.out + out.err


def _get(store):
    return lambda key: store.objects[key][0] if key in store.objects else None


def test_the_export_holds_the_kept_failures_of_operator_data_with_their_steps(launcher, files, capsys):
    """The start writes COMPLETE last."""
    store = _store([f"nurec:{NUREC}", NV])
    before = dict(store.objects)
    code, out = _run(launcher, store, {**files, "DRY_RUN": "1"}, capsys)
    assert code == 0, out
    assert "policy-failures v001: 1 row(s) of 1 kept scene(s)" in out
    assert "\n[dry-run]   sources own\n" in out  # the owner checks the licence of an imported dataset's source
    assert f"refused {NV}: not operator data" in out and f"alpasim/{BARE}: no steps" in out
    assert "A second launch with --keep-steps makes other rollouts: mine and review" in out
    assert store.objects == before and "nothing was written" in out
    code, out = _run(launcher, store, files, capsys)
    folder = L.dataset_prefix("policy-failures", "own", 1)
    assert code == 0 and f"DATASET=s3://{BUCKET}/{folder}" in out, out
    assert store.puts[-4:] == [folder + f for f in ("version.json", "criteria.json", "manifest.jsonl", "COMPLETE")]
    assert store.objects[folder + "COMPLETE"][2] == {L.PII_TAG: "unredacted"}
    ref = f"policy-failures/own@v001#sha256:{hashlib.sha256(store.objects[folder + 'manifest.jsonl'][0]).hexdigest()}"
    # the next step's candidate create line uses only options that the command has
    assert f"DATASET_REF={ref}" in out
    assert f"next: train on it: docs/flywheel-ops.md, A trainer of your own (the reader {PF_PATH} opens {ref}); " in out
    assert "\n## A trainer of your own\n" in (ROOT / "docs/flywheel-ops.md").read_text()
    then = next(x for x in out.splitlines() if x.startswith("next: ")).partition("; then ")[2]
    assert then.endswith(f" --trained-on {ref} (the plan)") and " flywheel candidate create policy " in then, then
    usage = CliRunner().invoke(cli.root, ["flywheel", "candidate", "create", "--help"]).output
    assert all(f"{w} " in usage for w in then.split() if w.startswith("--")), then
    got = PF.open_version(_get(store), folder, expect_sha256=ref.rpartition(":")[2])
    assert (
        got["criteria"]["eval_library"]["set"] == "gold" and got["version"]["review_run"] == f"flywheel-review/{REVIEW}"
    )
    with pytest.raises(PF.Refused, match="not the one of the reference"):
        PF.open_version(_get(store), folder, expect_sha256="0" * 64)
    (row,) = got["rows"]
    assert (row["scene"], row["nurec_run"], row["start_us"], row["drive_ids"], row["split"], row["pii"]) == (
        f"nurec:{NUREC}",
        f"nurec/{NUREC}",
        2_000_000,
        ["drive-one"],
        "train",
        "unredacted",
    )
    assert row["sources"] == ["own"]  # from the walk of its NCore copy
    assert row["scene_source"] == {"ncore_s3": SEQ} and row["review"]["note"] == "near misses at the gate"
    assert row["driver"] == {
        "name": "own_student",
        "driver_plugin_dist": "own-student==1.0",
        "driver_plugin_sha256": "c" * 64,
        "driver_weights_sha256": "e" * 64,
    }
    assert row["steps"]["prefix"] == L.run_prefix("alpasim", LAUNCH) + "steps/clipgt-own/r0/"
    assert row["failure"]["metrics"] == {"collision_at_fault": 1.0} and row["harness"]["pins_sha256"] == "a" * 64
    assert row["harness"]["metric_contract"] == "7"  # the failure set's: a launch's run.json names none
    assert PF.check_steps(_get(store), row) == {"steps.jsonl": "d" * 64}
    code, out = _run(launcher, store, files, capsys)
    assert code == 0 and L.dataset_prefix("policy-failures", "own", 2) in out


def test_a_row_carries_the_review_s_label_of_its_rollout_and_a_rollout_labelled_pass_is_left_out(
    launcher, files, capsys
):
    store = _store([f"nurec:{NUREC}"])
    key = L.run_prefix("flywheel-review", REVIEW) + "review.json"
    review = json.loads(store.objects[key][0])
    at = {"key": f"nurec:{NUREC}", "launch": f"alpasim/{LAUNCH}", "rollout": 0}
    label = {"outcome": "fail", "mode": "collision", "fault": "ego", "video_s": 4.5, "note": None, "trigger": None}
    _put(store, key, {**review, "labels": [{**at, **label}]})
    code, out = _run(launcher, store, files, capsys)
    assert code == 0, out
    (row,) = PF.open_version(_get(store), L.dataset_prefix("policy-failures", "own", 1))["rows"]
    assert row["review"]["label"] == label
    _put(store, key, {**review, "labels": [{**at, **label, "outcome": "pass", "mode": None, "fault": None}]})
    code, out = _run(launcher, store, {**files, "DRY_RUN": "1"}, capsys)
    assert code == 2 and f"refused nurec:{NUREC} alpasim/{LAUNCH}: the review's label leaves it out" in out, out


def test_a_row_names_the_drive_of_its_walk_when_no_split_names_its_scene(launcher, files, capsys, tmp_path):
    """The erase of that drive and a trainer's split rules must reach the row."""
    (tmp_path / "split.csv").write_text(f"drive,set,scene\ndrive-gold,gold,nurec:{GOLD}\n")
    store = _store([f"nurec:{NUREC}"], drives=())
    assert _run(launcher, store, files, capsys)[0] == 0
    (row,) = PF.open_version(_get(store), L.dataset_prefix("policy-failures", "own", 1))["rows"]
    assert (row["drive_ids"], row["sources"], row["pii"]) == (["drive-one"], ["own"], "unredacted")


def test_a_row_names_every_sha256_of_the_plugin_version_that_its_launch_ran(launcher, files, capsys):
    """A trainer gets every value of the failed plugin's version key (docs/design/byo-models.md D6)."""
    store = _store([f"nurec:{NUREC}"])
    key = L.run_prefix("alpasim", LAUNCH) + "run.json"
    doc = json.loads(store.objects[key][0])
    more = {"driver_data_sha256": "f" * 64, "driver_plugin_requirements_sha256": "9" * 64}
    _put(store, key, {**doc, "params": {**doc["params"], **more, "driver_weights_path": "/mnt/weights"}})
    assert _run(launcher, store, files, capsys)[0] == 0
    (row,) = PF.open_version(_get(store), L.dataset_prefix("policy-failures", "own", 1))["rows"]
    assert row["driver"] == {
        "name": "own_student",
        "driver_plugin_dist": "own-student==1.0",
        "driver_plugin_sha256": "c" * 64,
        "driver_weights_sha256": "e" * 64,
        **more,
    }


def test_an_unredacted_version_needs_allow_unredacted(launcher, files, capsys, monkeypatch, no_aws):
    """The frames of the operator's drives go to a trainer. The CLI adds --allow-unredacted to its start line. A
    cycle role takes no --allow-unredacted."""
    store = _store([f"nurec:{NUREC}"])
    before = dict(store.objects)
    code, out = _run(launcher, store, {**files, "DRY_RUN": "1", "ALLOW_UNREDACTED": None}, capsys)
    assert code == 0 and "WARNING: the version is of class unredacted" in out and store.objects == before, out
    code, out = _run(launcher, store, {**files, "ALLOW_UNREDACTED": None}, capsys)
    assert code == 2 and "name --allow-unredacted" in out and store.objects == before, out

    def run(argv, options=None, env=None, *, line=None, **_):
        """runner.run in this process: each stdout line is echoed and handed to `line`."""
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = launcher.main(["export"], {**env.child(), **(options or {})}, lambda bucket, region: store)
        for text in buf.getvalue().splitlines():
            print(text)
            if line:
                line(text)
        return code

    monkeypatch.setattr(runner, "run", run)
    words = ["flywheel", "export", "policy", "--review", f"flywheel-review/{REVIEW}", "--name", "own"]
    words += ["--criteria", files["CRITERIA"], "--eval-library", files["LIBRARY"], "--region", REGION]
    plan = CliRunner().invoke(cli.root, words)
    assert plan.exit_code == 0 and "its start needs --allow-unredacted" in plan.stdout, plan.output
    assert [x for x in plan.stderr.splitlines() if "--yes" in x] == [
        f"start it: {hints.prog()} "
        + shlex.join(
            [*words[:2], "--region", REGION, "--src-region", REGION, *words[2:-2], "--allow-unredacted", "--yes"]
        )
    ]
    assert store.objects == before
    started = CliRunner().invoke(cli.root, [*words, "--allow-unredacted", "--yes"])
    folder = L.dataset_prefix("policy-failures", "own", 1)
    assert started.exit_code == 0 and folder + "COMPLETE" in store.objects, started.output
    with pytest.raises(BadKey, match="only a policy export"):  # a cycle role's rows hold no frame
        lib_flywheel.export_request("verifier", "2026-01-01", allow_unredacted=True)


def test_a_reader_of_schema_1_ignores_a_field_that_it_does_not_know(launcher, files, capsys):
    """A later export that adds an optional field keeps schema 1. A line separator in a value reads too: the export
    writes UTF-8 as it is."""
    store = _store([f"nurec:{NUREC}"])
    assert _run(launcher, store, files, capsys)[0] == 0
    folder = L.dataset_prefix("policy-failures", "own", 1)
    rows = [json.loads(x) for x in store.objects[folder + "manifest.jsonl"][0].splitlines()]
    more = {"step_metrics": "metrics.jsonl", "label": "left\u2028turn"}
    manifest = "".join(json.dumps({**r, **more}, ensure_ascii=False) + "\n" for r in rows).encode()
    sha = hashlib.sha256(manifest).hexdigest()
    version = json.loads(store.objects[folder + "version.json"][0])
    _put(store, folder + "manifest.jsonl", manifest)
    _put(store, folder + "COMPLETE", (sha + "\n").encode())
    _put(store, folder + "version.json", {**version, "manifest_sha256": sha, "exporter": "a later one"})
    (row,) = PF.open_version(_get(store), folder)["rows"]
    assert (row["scene"], row["step_metrics"], row["label"]) == (f"nurec:{NUREC}", "metrics.jsonl", "left\u2028turn")
    with pytest.raises(PF.Refused, match="not a row of"):
        PF.check_row({**row, "schema": "policy-failures/2"})


def test_the_export_takes_only_the_steps_that_their_launch_recorded(launcher, files, capsys):
    """egomotion_error_model true is refused. null (the extract cannot read the entry) passes."""
    folder = L.run_prefix("alpasim", LAUNCH)
    for key, why in (
        (folder + "steps/index.json", "is not the one that its run.json records"),
        (folder + "steps/clipgt-own/r0/SHA256SUMS", "or another one than its steps/index.json"),
    ):
        store = _store([f"nurec:{NUREC}"])
        _put(store, key, store.objects[key][0] + b"\n")
        code, out = _run(launcher, store, {**files, "DRY_RUN": "1"}, capsys)
        assert code == 2 and why in out and "nothing to export" in out, out
    # a --keep-steps launch that uploaded no steps
    store = _store([f"nurec:{NUREC}"])
    bare = {"stage": "alpasim", "run_id": BARE, "params": {}, "request": {"params": {"KEEP_STEPS": "1"}}}
    _put(store, L.run_prefix("alpasim", BARE) + "run.json", bare)
    code, out = _run(launcher, store, {**files, "DRY_RUN": "1"}, capsys)
    assert code == 0 and f"alpasim/{BARE}: its launch ran with --keep-steps but uploaded no steps/" in out, out
    # a run.json above JSON_MAX still records the steps
    store = _store([f"nurec:{NUREC}"])
    doc = json.loads(store.objects[folder + "run.json"][0])
    doc["outputs"] += [{"uri": f"s3://{BUCKET}/{folder}videos/{n}.mp4", "name": "video"} for n in range(20_000)]
    assert len(_put(store, folder + "run.json", doc)) > launcher.JSON_MAX
    code, out = _run(launcher, store, {**files, "DRY_RUN": "1"}, capsys)
    assert code == 0 and "1 row(s) of 1 kept scene(s)" in out, out
    code, out = _run(launcher, _store([f"nurec:{NUREC}"]), {**files, "SINCE": "2000-01-01"}, capsys)
    assert code == 2 and "not the cycle records" in out, out
    # with an egomotion error model, the label and the state are in other frames
    store = _store([f"nurec:{NUREC}"], error_model=True)
    before = dict(store.objects)
    code, out = _run(launcher, store, files, capsys)
    assert code == 2 and "nothing to export" in out and store.objects == before, out
    assert f"refused nurec:{NUREC} alpasim/{LAUNCH}: its rollout ran with an egomotion error model" in out
    assert _run(launcher, _store([f"nurec:{NUREC}"], error_model=None), {**files, "DRY_RUN": "1"}, capsys)[0] == 0
    with pytest.raises(launcher.CY.Refused, match="not the cycle records"):
        launcher.CY.rows("policy-failures", [])


def test_the_export_refuses_what_a_trainer_must_not_see(launcher, files, capsys, monkeypatch):
    """A newer review of the mine run replaces an older one, because training takes the newest."""
    replaced = _store([f"nurec:{NUREC}"])
    review = json.loads(replaced.objects[L.run_prefix("flywheel-review", REVIEW) + "review.json"][0])
    _put(replaced, L.run_prefix("flywheel-review", ulid_run(88)) + "review.json", {**review, "kept": []})
    for store, env, want in (
        (_store([f"nurec:{NUREC}"], complete=False), files, "is not complete"),
        (replaced, files, f"flywheel-review/{ulid_run(88)} decided its scenes again"),
        (_store([f"nurec:{NUREC}", f"nurec:{GOLD}"]), files, "held out by the split"),
        (_store([f"nurec:{NUREC}"]), {"LIBRARY": files["LIBRARY"]}, "CRITERIA and LIBRARY"),
        (_store([NV]), files, "nothing to export"),
    ):
        before = dict(store.objects)
        code, out = _run(launcher, store, env, capsys)
        assert code == 2 and want in out and store.objects == before, out
    with monkeypatch.context() as m:
        m.setattr(launcher.policy_failures(), "MAX_ROWS", 0)
        store = _store([f"nurec:{NUREC}"])
        before = dict(store.objects)
        code, out = _run(launcher, store, {**files, "DRY_RUN": "1"}, capsys)
        assert code == 2 and "the reader opens at most 0 rows" in out and store.objects == before, out
    store = _store([f"nurec:{NUREC}"])
    assert _run(launcher, store, files, capsys)[0] == 0
    folder = L.dataset_prefix("policy-failures", "own", 1)
    (row,) = PF.open_version(_get(store), folder)["rows"]
    _put(store, row["steps"]["prefix"] + "SHA256SUMS", b"changed\n")
    with pytest.raises(PF.Refused, match="not the one that the row names"):
        PF.check_steps(_get(store), row)
    with pytest.raises(PF.Refused, match="steps prefix"):
        PF.check_row({**row, "steps": {**row["steps"], "prefix": "runs/stage=alpasim/../../x/steps/clipgt-own/r0/"}})
    version = store.objects[folder + "version.json"][0]
    _put(store, folder + "version.json", {**json.loads(version), "version": "v002"})
    with pytest.raises(PF.Refused, match="not that of the dataset own v001"):
        PF.open_version(_get(store), folder)
    _put(store, folder + "version.json", version)
    _put(store, folder + "REVOKED", b"")
    with pytest.raises(PF.Refused, match="revoked"):
        PF.open_version(_get(store), folder)
    store.objects.pop(folder + "COMPLETE")
    with pytest.raises(PF.Refused, match="did not end"):
        PF.open_version(_get(store), folder)
    with pytest.raises(PF.Refused, match="steps prefix"):
        PF.check_row({**row, "steps": "frames/"})
