"""T3 / R23: one table over every run command of the CLI, with a fake runner. A run command without a row fails.

R14: the `start it:` line after a passing plan is the one line that names --yes.
"""

import json
import os
import shlex
import sys
from typing import NamedTuple

import click
import pytest
from aws_fakes import ulid_run
from click.testing import CliRunner
from helpers import ROOT, load_module

from pipeline_cli import cli
from pipeline_cli.core import hints, kinds, prefixes, repo, runner
from pipeline_cli.lib import flywheel, ingest, jobs, promote, sfn, store
from stacks import layout

GPU, LAKE = "us-east-2", "us-east-1"
RUN = ulid_run(1)
REGIONS = ["--region", GPU, "--src-region", LAKE]
PY = sys.executable
SWITCHES = ("DRY_RUN", "PLAN", "CONFIRM")  # argv switches (--execute, --dryrun, --plan) are in argv
DRY, CONFIRM = {"DRY_RUN": "1"}, {"CONFIRM": "1"}
ULID = "01mcc5rm000000000000000001"


class Run(NamedTuple):
    words: tuple[str, ...]
    argv: tuple[str, ...] | None  # the plan's process; None: the plan starts no process
    dry: dict  # the plan's env switch
    start: dict = {}  # --yes's env switch
    yes_argv: tuple[str, ...] | None = None  # --yes's process when it differs (an argv switch)
    sends: dict = {}  # options both send
    region: str = GPU  # REGION of the launcher
    replans: bool = False  # --yes plans once more first: the start is the plan of now (flywheel continue)


# drive001 has a catalogue record (the paths fixture)
SYNC = tuple(
    ingest.sync_clips_argv("lake-bucket", "gpu-bucket", ingest.clips_prefix({"source": "own"}, "drive001"), LAKE, GPU)
)
BATCH = (PY, "-I", "scripts/alpasim_batch.py", "{batch}", "--region", GPU)
SAMPLES = "s3://gpu-bucket/datasets/alpamayo2edge/samples/set1/" + "ab" * 32 + "/"
SEQUENCE = "s3://gpu-bucket/datasets/own/bag01/"  # an NCore sequence folder (data samples --sequence-s3)
CRITERIA = str(repo.ROOT / "scripts/flywheel/judge-criteria.example.yaml")
WHEEL = "s3://gpu-bucket/models/alpasim/my-driver/my_driver-1.0.0-py3-none-any.whl"  # a made-up plugin wheel
SCENARIO_SPEC = str(repo.ROOT / "scripts/scenario/examples/cut_in.yaml")
ROWS = [
    Run(
        ("infra", "deploy", "PhysicalAiAutoBase", "-c", "search=true"),
        ("bin/deploy.sh", "deploy", "PhysicalAiAutoBase"),
        {"PLAN": "1"},
        sends={"FLAGS": "-c search=true"},
    ),
    # The cost acknowledgement goes to the plan too: PLAN=1 still stops bin/deploy.sh before cdk
    Run(
        ("infra", "deploy", "PhysicalAiAutoSearch", "--allow-standing-cost"),
        ("bin/deploy.sh", "deploy", "PhysicalAiAutoSearch"),
        {"PLAN": "1", "CONFIRM": "1"},
        start=CONFIRM,
    ),
    # --all: no cdk approval prompt, and the plan shows the same cdk line
    Run(("infra", "deploy", "--all"), ("bin/deploy.sh", "deploy"), {"PLAN": "1"}, sends={"NO_APPROVAL": "1"}),
    Run(("infra", "teardown"), ("bin/teardown.sh",), {}, yes_argv=("bin/teardown.sh", "--execute")),
    Run(("secrets", "set", "hf"), ("bin/bootstrap-secrets.sh", "hf"), DRY),
    Run(("data", "sync-clips"), (*SYNC, "--dryrun"), {}, yes_argv=SYNC),
    Run(
        ("data", "upload", "{mp4}", "--source", "own", "--camera", "front"),
        (PY, "-I", "bin/data_upload.py"),
        DRY,
        sends={"SOURCE": "own", "CAMERA": "front", "FILE": "{mp4}", "DIR": ""},
        region=LAKE,
    ),
    Run(
        ("data", "catalog", "import", "{records}"),
        (PY, "-I", "bin/catalog_import.py"),
        DRY,
        sends={"FILE": "{records}"},
        region=LAKE,
    ),
    Run(
        ("data", "stage", "zod", "{dir}"),
        (PY, "-I", "bin/data_stage.py"),
        DRY,
        sends={"SOURCE": "zod", "DIR": "{dir}"},
        region=LAKE,
    ),
    Run(
        ("data", "import", "zod", "--limit", "2", "--no-caption"),
        (PY, "-I", "bin/data_import.py"),
        DRY,
        sends={"SOURCE": "zod", "LIMIT": "2", "NO_CAPTION": "1"},
    ),
    Run(
        ("data", "ncore", "--drive", "d1"),
        (PY, "-I", "bin/data_ncore.py", "ncore"),
        DRY,
        sends={"DRIVE": "d1"},
        region=LAKE,
    ),
    # unredacted NCore into the compute zone: the plan and the start both need --allow-unredacted
    Run(
        ("data", "ncore-export", "--drive", "d1", "--allow-unredacted"),
        (PY, "-I", "bin/data_ncore.py", "export"),
        DRY,
        sends={"DRIVE": "d1", "ALLOW_UNREDACTED": "1"},
    ),
    # the erase deletes a whole drive: --yes needs the plan's digest
    Run(
        (
            "data",
            "erase",
            "lab03",
            "--plan-digest",
            "a1b2c3d4e5f60718",  # pragma: allowlist secret  a made-up plan digest
        ),
        (PY, "-I", "bin/data_erase.py"),
        DRY,
        sends={"DRIVE": "lab03", "PLAN_DIGEST": "a1b2c3d4e5f60718"},  # pragma: allowlist secret  a made-up plan digest
    ),
    Run(
        ("data", "restore", "lab03", "--days", "3"),
        (PY, "-I", "bin/data_restore.py"),
        DRY,
        sends={"DRIVE": "lab03", "DAYS": "3"},
    ),
    Run(
        ("data", "sync-ncore", f"transfer/{RUN}"), ("bin/recording.sh", "sync-ncore"), DRY, sends={"TRANSFER_RUN": RUN}
    ),
    Run(("data", "sync-ncore", f"cosmos3/{RUN}"), ("bin/recording.sh", "sync-ncore"), DRY, sends={"TRANSFER_RUN": RUN}),
    Run(("data", "promote-export", RUN), ("bin/promote-export.sh",), DRY, sends={"RUN": RUN}),
    Run(("data", "anonymise-upload", "--dir", "{dir}"), ("bin/anonymise-models.sh", "upload"), DRY, region=LAKE),
    Run(
        ("data", "upload-samples", "{dir}", "--name", "set1"),
        (PY, "-I", "bin/upload_samples.py"),
        DRY,
        sends={"DIR": "{dir}", "NAME": "set1"},
    ),
    # a set from an unredacted NCore run needs --allow-unredacted, as ncore-export
    Run(
        ("data", "samples", "--drive", "d1", "--run", ULID, "--t0", "4.0,9.5", "--name", "own01", "--allow-unredacted"),
        (PY, "-I", "bin/data_ncore.py", "samples"),
        DRY,
        sends={"DRIVE": "d1", "RUN": ULID, "T0": "4.0,9.5", "NAME": "own01", "ALLOW_UNREDACTED": "1"},
    ),
    # --sequence-s3 in place of --drive and --run
    Run(
        (
            *("data", "samples", "--sequence-s3", SEQUENCE, "--t0", "4.0", "--name", "own01"),
            *("--front-camera", "camera_front", "--allow-unredacted"),
        ),
        (PY, "-I", "bin/data_ncore.py", "samples"),
        DRY,
        sends={
            "SEQUENCE_S3": SEQUENCE,
            "T0": "4.0",
            "NAME": "own01",
            "FRONT_CAMERA": "camera_front",
            "ALLOW_UNREDACTED": "1",
        },
    ),
    Run(
        ("data", "sync-samples", "--drive", "d1", "--run", ULID, "--name", "own01"),
        (PY, "-I", "bin/upload_samples.py", "sync"),
        DRY,
        sends={"DRIVE": "d1", "RUN": ULID, "NAME": "own01"},
    ),
    Run(
        ("data", "sync-samples", "--sequence-s3", SEQUENCE, "--name", "own01"),
        (PY, "-I", "bin/upload_samples.py", "sync"),
        DRY,
        sends={"SEQUENCE_S3": SEQUENCE, "NAME": "own01"},
    ),
    # a labelling package is a mode of the samples job (FORMAT=labelling)
    Run(
        ("labels", "export", "--sequence-s3", SEQUENCE, "--name", "lab01", "--frames", "30", "--no-cameras"),
        (PY, "-I", "bin/data_ncore.py", "samples"),
        DRY,
        sends={
            "SEQUENCE_S3": SEQUENCE,
            "NAME": "lab01",
            "FRAMES": "30",
            "NO_CAMERAS": "1",
            "FORMAT": "labelling",
            "ALLOW_UNREDACTED": "1",
        },
    ),
    # into datasets/labels/<set>/ with operator credentials
    Run(
        ("labels", "import", "{records}", "--package", "{dir}", "--set", "own-labels", "--split", "train"),
        (PY, "-I", "bin/labels_import.py"),
        DRY,
        sends={"EXCHANGE": "{records}", "PACKAGE": "{dir}", "SET": "own-labels", "SPLIT": "train"},
    ),
    *(
        Run(
            ("runs", w, f"nurec/{ULID}"),
            (PY, "-I", "bin/runs_stop.py", w),
            DRY,
            sends={"STAGE": "nurec", "RUN_ID": ULID},
            region=LAKE,
        )
        for w in ("cancel", "repair")
    ),
    *(Run(("launch", s), ("bin/pipeline-run.sh", "stage", s), DRY) for s in repo.stages().STAGES),
    Run(
        ("launch", "transfer", "--clips-prefix", "clips/d1/front"),
        ("bin/transfer-fanout.sh",),
        DRY,
        sends={"CLIPS_PREFIX": "clips/d1/front"},
    ),
    # the launcher uploads a preset file only on the start
    Run(
        ("launch", "transfer", "--clips", "s3://b/clips/a.mp4", "--preset-file", "{preset}"),
        ("bin/pipeline-run.sh", "stage", "transfer"),
        DRY,
        sends={"PRESET_FILE": "{preset}"},
    ),
    Run(
        ("launch", "caption", "--drive", "d1"),
        (PY, "-I", "bin/lake_machine.py", "caption"),
        DRY,
        region=LAKE,
        sends={"DRIVE": "d1"},
    ),
    Run(
        ("launch", "caption", "--drive", "d1", "--tags-only"),
        (PY, "-I", "bin/lake_machine.py", "caption"),
        DRY,
        region=LAKE,
        sends={"DRIVE": "d1", "TAGS_ONLY": "1"},
    ),
    Run(
        ("launch", "caption", "--drive", "d1", "--max-clips", "4", "--force"),
        (PY, "-I", "bin/lake_machine.py", "caption"),
        DRY,
        region=LAKE,
        sends={"DRIVE": "d1", "MAX_CLIPS": "4", "FORCE": "1"},
    ),
    Run(
        ("launch", "alpamayo-bench", "--alpamayo-version", "2edge", "--samples", SAMPLES),
        ("bin/launch-alpamayo.sh",),
        DRY,
        sends={"ALPAMAYO_VERSION": "2edge", "ALPAMAYO_SAMPLES": SAMPLES},
    ),
    Run(
        (
            "launch",
            "alpamayo-bench",
            "--alpamayo-version",
            "2edgesft",
            "--alpamayo-gpus",
            "4",
            "--alpamayo-save-steps",
            "10",
        ),
        ("bin/launch-alpamayo.sh",),
        DRY,
        sends={"ALPAMAYO_VERSION": "2edgesft", "ALPAMAYO_GPUS": "4", "ALPAMAYO_SAVE_STEPS": "10"},
    ),
    Run(("launch", "alpasim-batch", "{batch}"), (*BATCH, "--plan"), {}, yes_argv=BATCH),
    # the baseline, the canary switch and the --reuse batch (its bare run ID) are argv of the plan and the start
    Run(
        ("launch", "alpasim-batch", "{batch}", "--baseline", ULID, "--no-canary"),
        (*BATCH, "--baseline", ULID, "--no-canary", "--plan"),
        {},
        yes_argv=(*BATCH, "--baseline", ULID, "--no-canary"),
    ),
    Run(
        ("launch", "alpasim-batch", "{batch}", "--reuse", f"alpasim-batch/{ULID}", "--include-deterministic"),
        (*BATCH, "--reuse", ULID, "--include-deterministic", "--plan"),
        {},
        yes_argv=(*BATCH, "--reuse", ULID, "--include-deterministic"),
    ),
    Run(
        ("pipeline", "run", "--search-run", "01mcc5rm0000000000000000je"),
        ("bin/pipeline-run.sh", "run"),
        DRY,
        start=CONFIRM,
        sends={"SEARCH_RUN": "01mcc5rm0000000000000000je"},
    ),
    Run(("pipeline", "improve"), ("bin/pipeline-run.sh", "improve"), DRY),
    # the baseline and the --reuse batch go as bare run IDs (two batches: a baseline that ran a reused launch is
    # refused)
    Run(
        (
            "pipeline",
            "library",
            "{batch}",
            "--baseline",
            f"alpasim-batch/{ULID}",
            "--no-canary",
            "--reuse",
            f"alpasim-batch/{ULID[:-1]}2",
            "--include-deterministic",
        ),
        (PY, "-I", "bin/pipeline_library.py"),
        DRY,
        sends={
            "LIBRARY": "{batch}",
            "BASELINE": ULID,
            "NO_CANARY": "1",
            "REUSE": ULID[:-1] + "2",
            "INCLUDE_DETERMINISTIC": "1",
        },
    ),
    Run(("pipeline", "summary", "exec-1"), ("bin/pipeline-run.sh", "summary"), DRY, sends={"EXECUTION": "exec-1"}),
    Run(
        ("search", "query", "rain at night"),
        ("bin/search.sh", "query"),
        DRY,
        sends={"QUERY": "rain at night"},
        region=LAKE,
    ),
    # --camera joins the filter as one condition: any of these cameras (bin/search.sh checks it)
    Run(
        (
            "search",
            "query",
            "rain",
            "--filter",
            "weather=rain",
            "--camera",
            "camera_front_wide_120fov",
            "--camera",
            "front",
        ),
        ("bin/search.sh", "query"),
        DRY,
        sends={"QUERY": "rain", "FILTER": "weather=rain,camera=camera_front_wide_120fov|front"},
        region=LAKE,
    ),
    Run(("search", "tags", "--drive", "d1"), ("bin/search.sh", "tags"), DRY, region=LAKE, sends={"DRIVE": "d1"}),
    Run(
        ("search", "embed", "--index-version", "b"),
        (PY, "-I", "bin/lake_machine.py", "embed"),
        DRY,
        region=LAKE,
        sends={"INDEX_VERSION": "b"},
    ),
    Run(
        ("search", "eval-set", "own-failures", "--relevant", f"{ULID}:1,3", "--not-relevant", f"{ULID}:2"),
        (PY, "-I", "bin/search_eval.py", "set"),
        DRY,
        region=LAKE,
        sends={"NAME": "own-failures", "RELEVANT": f"{ULID}:1,3", "NOT_RELEVANT": f"{ULID}:2"},
    ),
    Run(
        ("search", "eval", "own-failures@v001", "--index", "clips-cosmos-embed1-" + "0" * 12 + "-b"),
        (PY, "-I", "bin/search_eval.py", "run"),
        DRY,
        region=LAKE,
        sends={"EVAL_SET": "own-failures@v001", "INDEX": "clips-cosmos-embed1-" + "0" * 12 + "-b"},
    ),
    Run(
        ("search", "save", "rainy-nights", "--from", f"{ULID}:1,3", "--from", "01mcc5rm0000000000000000je:2"),
        (PY, "-I", "bin/search_save.py"),
        DRY,
        region=LAKE,
        sends={"NAME": "rainy-nights", "FROM": f"{ULID}:1,3 01mcc5rm0000000000000000je:2"},
    ),
    # the Flywheel registry: every text key goes, empty when not given
    Run(("flywheel", "registry", "init"), (PY, "-I", "bin/flywheel.py", "init"), DRY),
    Run(
        ("flywheel", "registry", "approve", "simulator", "a" * 64, "--evidence", f"alpasim-batch/{ULID}"),
        (PY, "-I", "bin/flywheel.py", "approve"),
        DRY,
        sends={
            "COMPONENT": "simulator",
            "VERSION": "a" * 64,
            "EVIDENCE": f"alpasim-batch/{ULID}",
            "NOTE": "",
            "OVERRIDE": "",
            "RETRY": "",
        },
    ),
    # a Policy version by its candidate run (the launcher reads its candidate.json)
    Run(
        (
            "flywheel",
            "registry",
            "approve",
            "policy",
            f"flywheel-candidate/{ULID}",
            "--evidence",
            f"alpasim-batch/{ULID}",
        ),
        (PY, "-I", "bin/flywheel.py", "approve"),
        DRY,
        sends={"COMPONENT": "policy", "VERSION": f"flywheel-candidate/{ULID}", "EVIDENCE": f"alpasim-batch/{ULID}"},
    ),
    Run(
        (
            "flywheel",
            "registry",
            "reject",
            "simulator",
            "a" * 64,
            "--evidence",
            f"alpasim-batch/{ULID}",
            "--note",
            "a new collision",
        ),
        (PY, "-I", "bin/flywheel.py", "reject"),
        DRY,
        sends={"COMPONENT": "simulator", "NOTE": "a new collision", "OVERRIDE": "", "RETRY": ""},
    ),
    Run(
        ("flywheel", "mine", f"alpasim-batch/{ULID}"),
        (PY, "-I", "bin/flywheel.py", "mine"),
        DRY,
        sends={"SOURCE": f"alpasim-batch/{ULID}", "RULES": ""},
    ),
    Run(
        ("flywheel", "review", f"flywheel-mine/{ULID}", "--keep", "clipgt-a", "--drop", f"nurec:{ULID}:map-problem"),
        (PY, "-I", "bin/flywheel.py", "review"),
        DRY,
        sends={
            "MINE_RUN": f"flywheel-mine/{ULID}",
            "KEEP": "clipgt-a",
            "DROP": f"nurec:{ULID}:map-problem",
            "NOTE": "",
        },
    ),
    Run(
        ("flywheel", "generate", "--review", f"flywheel-review/{ULID}", "--preset", "real2real_rain"),
        (PY, "-I", "bin/flywheel.py", "generate"),
        DRY,
        sends={"REVIEW_RUN": f"flywheel-review/{ULID}", "PRESET": "real2real_rain", "NCORE_SECONDS": ""},
    ),
    # a run that is no batch and no execution needs no read before
    Run(
        ("flywheel", "cycle", "close", f"flywheel-mine/{ULID}"),
        (PY, "-I", "bin/flywheel.py", "cycle"),
        DRY,
        sends={"CYCLE_RUNS": f"flywheel-mine/{ULID}", "PIPELINE": "", "DIFF": ""},
    ),
    Run(
        ("flywheel", "export", "verifier", "--since", "2026-01-01"),
        (PY, "-I", "bin/flywheel.py", "export"),
        DRY,
        sends={"ROLE": "verifier", "SINCE": "2026-01-01", "NAME": "flywheel"},
    ),
    Run(
        (
            "flywheel",
            "export",
            "policy",
            "--review",
            f"flywheel-review/{ULID}",
            "--criteria",
            str(repo.ROOT / "scripts/flywheel/criteria.example.yaml"),
            "--eval-library",
            str(repo.ROOT / "scripts/flywheel/regression.example.yaml"),
        ),
        (PY, "-I", "bin/flywheel.py", "export"),
        DRY,
        sends={
            "ROLE": "policy",
            "NAME": "flywheel",
            "REVIEW_RUN": f"flywheel-review/{ULID}",
            "CRITERIA": str(repo.ROOT / "scripts/flywheel/criteria.example.yaml"),
            "LIBRARY": str(repo.ROOT / "scripts/flywheel/regression.example.yaml"),
        },
    ),
    # an unredacted version gives the operator's drive frames to a trainer: the flag goes to the plan and the start
    Run(
        (
            "flywheel",
            "export",
            "policy",
            "--review",
            f"flywheel-review/{ULID}",
            "--criteria",
            str(repo.ROOT / "scripts/flywheel/criteria.example.yaml"),
            "--eval-library",
            str(repo.ROOT / "scripts/flywheel/regression.example.yaml"),
            "--allow-unredacted",
        ),
        (PY, "-I", "bin/flywheel.py", "export"),
        DRY,
        sends={"ROLE": "policy", "REVIEW_RUN": f"flywheel-review/{ULID}", "ALLOW_UNREDACTED": "1"},
    ),
    # the execution's verdict run comes from its reads (stubbed in paths)
    Run(
        ("flywheel", "verdict", f"improve-loop-{ULID}", "--eval-library", "{batch}"),
        (PY, "-I", "bin/flywheel.py", "verdict"),
        DRY,
        sends={"VERDICT_RUN": RUN, "LIBRARY": "{batch}", "EXECUTION": f"improve-loop-{ULID}"},
    ),
    # the rollout judge's agreement check: the label words are made up (a real label is the owner's)
    Run(
        ("flywheel", "judge", "sample", f"alpasim-batch/{ULID}", "--seed", "7", "--name", "judge"),
        (PY, "-I", "bin/flywheel.py", "judge-sample"),
        DRY,
        sends={"SOURCE": f"alpasim-batch/{ULID}", "N": "120", "SEED": "7", "NAME": "judge"},
    ),
    Run(
        ("flywheel", "judge", "labels", f"flywheel-label-sample/{ULID}", "--label", "0123456789ab:fail:stall"),
        (PY, "-I", "bin/flywheel.py", "judge-labels"),
        DRY,
        sends={"SAMPLE_RUN": f"flywheel-label-sample/{ULID}", "LABELS": "0123456789ab:fail:stall", "LABELS_FILE": ""},
    ),
    Run(
        ("flywheel", "judge", "agreement", "verifier-labels/judge@v001", "--judge-run", ULID, "--criteria", CRITERIA),
        (PY, "-I", "bin/flywheel.py", "judge-agreement"),
        DRY,
        sends={
            "LABELS": "verifier-labels/judge@v001",
            "JUDGE_RUN": f"rollout-judge/{ULID}",
            "CRITERIA": CRITERIA,
            "REPEAT_RUN": "",
        },
    ),
    Run(
        ("flywheel", "candidate", "create", "simulator"),
        (PY, "-I", "bin/flywheel.py", "candidate"),
        DRY,
        sends={
            "COMPONENT": "simulator",
            "NOTE": "",
            "RETRY": "",
            "ALLOW_MULTIPLE": "",
            "DRIVER_PLUGIN": "",
            "TYPES": "",
        },
    ),
    Run(
        (
            "flywheel",
            "candidate",
            "create",
            "policy",
            "--driver-plugin",
            WHEEL,
            "--driver-plugin-sha256",
            "a" * 64,
            "--driver",
            "my_driver",
            "--driver-weights",
            WHEEL.rsplit("/", 1)[0] + "/w.safetensors",
            "--driver-weights-sha256",
            "b" * 64,
            "--types",
            "g7e.8xlarge",
            "--types",
            "g7e.12xlarge",
            "--trained-on",
            f"policy-failures/student@v001#sha256:{'c' * 64}",
        ),
        (PY, "-I", "bin/flywheel.py", "candidate"),
        DRY,
        sends={
            "COMPONENT": "policy",
            "DRIVER_PLUGIN": WHEEL,
            "DRIVER_PLUGIN_SHA256": "a" * 64,
            "DRIVER": "my_driver",
            "DRIVER_WEIGHTS_SHA256": "b" * 64,
            "DRIVER_DATA": "",
            "DRIVER_PLUGIN_REQUIREMENTS_SHA256": "",
            "TYPES": "g7e.8xlarge g7e.12xlarge",
            "TRAINED_ON": f"policy-failures/student@v001#sha256:{'c' * 64}",
        },
    ),
    Run(
        ("flywheel", "gate", "simulator", "--candidate", ULID, "--cpu-decode"),
        (PY, "-I", "bin/flywheel.py", "gate"),
        DRY,
        sends={
            "COMPONENT": "simulator",
            "CANDIDATE": f"flywheel-candidate/{ULID}",
            "REPORT": "",
            "CPU_DECODE": "1",
        },
    ),
    Run(("cache", "fill"), ("bin/cache-fill.sh", "run"), DRY),
    Run(("track", "log"), ("bin/track.sh", "log"), DRY),
    Run(("lineage", "build"), ("bin/lineage.sh",), DRY, region=LAKE),
    Run(("desktop", "launch"), ("bin/desktop.sh", "launch"), DRY),
    Run(("desktop", "stop"), ("bin/desktop.sh", "stop"), DRY),
    Run(("desktop", "terminate"), ("bin/desktop.sh", "terminate"), {}, start=CONFIRM),
    Run(("desktop", "image"), ("bin/desktop.sh", "image"), DRY, start=CONFIRM),
    Run(("desktop", "refresh"), ("bin/desktop.sh", "refresh"), DRY),
    # the plan is pai-gui's own check on the desktop. The words go in the env
    Run(
        ("desktop", "open", "browser", "http://localhost:8080/"),
        ("bin/desktop.sh", "open"),
        DRY,
        sends={"GUI_APP": "browser", "GUI_ARGS": "aHR0cDovL2xvY2FsaG9zdDo4MDgwLwA=", "GUI_FOLLOW": "1"},
    ),
    Run(
        ("desktop", "app", "ncore", "--file", "/mnt/runs/x/pai_c.json", "--port", "8899", "--no-open"),
        (PY, "-I", "bin/desktop_app.py"),
        DRY,
        sends={"APP": "ncore", "FILE": "/mnt/runs/x/pai_c.json", "PORT": "8899", "OPEN": "0"},
    ),
    # an upper-case run reference reaches the launcher as the bare run ID in lower case (run_refs)
    Run(
        ("scenario", "preview", SCENARIO_SPEC, "--nurec-run", f"nurec/{ULID.upper()}"),
        (PY, "-I", "bin/scenario.py", "preview"),
        DRY,
        sends={"SCENARIO": SCENARIO_SPEC, "NUREC_RUN": ULID},
    ),
    # the Spec's external command (continue_argv, made up in paths)
    Run(
        ("flywheel", "continue", f"ext7-acme-train/{ULID}"),
        ("acme", "train", "next", "--run", ULID),
        {},
        yes_argv=("acme", "train", "next", "--run", ULID, "--yes"),
        replans=True,
    ),
    # R10: --operate serves the buttons that start work, so only with --yes; its plan serves nothing
    Run(("ui", "--operate"), None, {}, yes_argv=("serve",), sends={"operate": True}),
]


def test_every_run_command_has_a_row():
    run_paths = [path for path, cmd in kinds.walk(cli.root) if getattr(cmd, "kind", None) == kinds.RUN]
    missing = [" ".join(p) for p in run_paths if not any(r.words[: len(p)] == p for r in ROWS)]
    assert missing == []


@pytest.fixture
def paths(tmp_path, monkeypatch):
    """The local files that the rows name, and stubs of the reads that their plans make."""
    (tmp_path / "front.mp4").write_bytes(b"")
    (tmp_path / "models").mkdir()
    (tmp_path / "batch.yaml").write_text("scenes: []\n")
    (tmp_path / "records.yaml").write_text("sources: []\n")
    (tmp_path / "my_night.json").write_text('{"prompt": "Night, wet road.", "edge": {"control_weight": 1.0}}')
    monkeypatch.setattr(store.Store, "bucket", lambda _reader, where: f"{where}-bucket")
    monkeypatch.setattr(jobs.Jobs, "drive_record", lambda _reader, name: {"drive_id": name, "source": "own"})
    monkeypatch.setattr(jobs.Jobs, "source_private_places", lambda _reader, source: False)
    monkeypatch.setattr(promote, "state", lambda _reader, run_id: {"ok": True, "reasons": []})
    monkeypatch.setattr(
        flywheel,
        "verdict_request",
        lambda _reader, execution, library: {"VERDICT_RUN": RUN, "LIBRARY": library, "EXECUTION": execution},
    )
    monkeypatch.setattr(sfn.Executions, "executions", lambda _reader, key, limit=None: [])  # the gate's idle check
    monkeypatch.setattr(
        flywheel,
        "continue_argv",
        lambda _reader, ref, options=(): {
            "argv": ["acme", "train", "next", "--run", ULID],
            "ref": ref,
            "status": "RUNNING",
        },
    )
    return {
        "mp4": str(tmp_path / "front.mp4"),
        "dir": str(tmp_path / "models"),
        "batch": str(tmp_path / "batch.yaml"),
        "records": str(tmp_path / "records.yaml"),
        "preset": str(tmp_path / "my_night.json"),
    }


def _fill(words, paths: dict) -> list[str]:
    return [w.format(**paths) for w in words]


def _start_line(words: list[str], *more: str) -> str:
    """The `start it:` line of `words`: the regions come first after the command path."""
    command, n = cli.root, 0
    while isinstance(command, click.Group):
        command, n = command.commands[words[n]], n + 1
    return f"start it: {hints.prog()} {shlex.join([*words[:n], *REGIONS, *words[n:], *more, '--yes'])}"


def _switches(options: dict) -> dict:
    return {k: v for k, v in options.items() if k in SWITCHES}


@pytest.mark.parametrize("row", ROWS, ids=lambda r: " ".join(r.words[:3]))
def test_a_run_command_plans_without_yes_and_starts_with_it(row, paths, cli_calls, monkeypatch):
    words = _fill(row.words, paths)
    if row.replans:  # the external plan prints its own start line, as the external CLI does
        record = runner.run

        def run(argv, options=None, env=None, line=None, **kw):
            code = record(argv, options, env, **kw)
            if line and "--yes" not in argv:
                line(f"start it: {shlex.join(argv)} --yes")
            return code

        monkeypatch.setattr(runner, "run", run)
    sends = {k: v.format(**paths) if isinstance(v, str) else v for k, v in row.sends.items()}

    plan = CliRunner().invoke(cli.root, [*words, *REGIONS])
    assert plan.exit_code == 0, plan.output
    if row.argv is None:
        assert cli_calls == []
    else:
        [call] = cli_calls
        assert call["argv"] == _fill(row.argv, paths)
        assert _switches(call["options"]) == row.dry, "the plan sends the dry switch and no start switch"
        assert sends.items() <= call["options"].items() and call["region"] == row.region
    # R14: the start command is printed once, after the plan
    yes_lines = [line for line in plan.stderr.splitlines() if "--yes" in line]
    assert yes_lines == [_start_line(words)]
    assert "--yes" not in plan.stdout

    cli_calls.clear()
    started = CliRunner().invoke(cli.root, [*words, *REGIONS, "--yes"])
    assert started.exit_code == 0, started.output
    # a replans row runs its plan once more first, with no switch
    if row.replans:
        again, call = cli_calls
        assert again["argv"] == _fill(row.argv, paths) and not _switches(again["options"])
    else:
        [call] = cli_calls
    assert call["argv"] == _fill(row.yes_argv or row.argv, paths)
    assert _switches(call["options"]) == row.start, "--yes sends the start switch and no dry switch"
    assert sends.items() <= call["options"].items() and call["region"] == row.region
    assert "start it:" not in started.stderr and not any(line.startswith("+ ") for line in started.stderr.splitlines())


def test_the_start_line_has_the_form_that_guard_mode_auto_allows(cli_calls, monkeypatch):
    """The regions come first and once each, also from the environment. Words after `--`, or a `--region` that is
    another option's value, stay in place."""
    guard = load_module("autonomy_start_line", ROOT / "tools/agent_autonomy.py")
    monkeypatch.setenv("REGION", GPU)
    monkeypatch.setenv("SRC_REGION", LAKE)
    for given in ([], ["--region", GPU], [f"--src-region={LAKE}"], ["--src-region", LAKE, "--region", GPU]):
        plan = CliRunner().invoke(cli.root, ["cache", "fill", *given])
        [line] = [x for x in plan.stderr.splitlines() if x.startswith("start it: ")]
        assert line == _start_line(["cache", "fill"]), plan.output
        facts = shlex.split(line.removeprefix("start it: "))
        assert guard.region_words(facts) == {"--region": [GPU], "--src-region": [LAKE], "--profile": []}
    with click.Context(cli.root, info_name="x") as root, click.Context(cli.root, info_name="fill", parent=root) as ctx:
        ctx.meta[kinds.REGIONS] = {"--region": (None, GPU), "--src-region": (None, LAKE)}
        assert runner.regions_first(["fill", "--", "--region", "a"], ctx) == ["fill", *REGIONS, "--", "--region", "a"]
        assert runner.regions_first(["fill", "--note", "--region", "a"], ctx) == ["fill", "--note", "--region", "a"]


# pai-cli "JSON results": stdout holds one JSON object, every other line goes to stderr
def test_a_plan_with_json_gives_its_start_command_that_carries_json(cli_calls):
    plan = CliRunner().invoke(cli.root, ["cache", "fill", *REGIONS, "--json"])
    assert plan.exit_code == 0, plan.output
    start = " ".join([hints.prog(), shlex.join(["cache", "fill", *REGIONS, "--json", "--yes"])])
    assert json.loads(plan.stdout) == {"plan": "passed", "start": start, "exit": 0, "error": None}
    assert f"start it: {start}" in plan.stderr.splitlines()
    [call] = cli_calls
    assert _switches(call["options"]) == DRY  # --json changes nothing that the plan runs


LAUNCHER = """import sys
if sys.argv[1] == "0":
    print("RUN_ID={run}")
    print("RUN_URI=s3://lake-bucket/{folder}")
    print("1  clips/source=own/drive_id=d1/window=4s/a.mp4")
    print("a note", file=sys.stderr)
else:
    print("ERROR: no capacity for g6.xlarge", file=sys.stderr)
sys.exit(int(sys.argv[1]))
"""


def test_a_start_with_json_gives_its_run_and_the_next_command(tmp_path, monkeypatch, capfd):
    script = tmp_path / "launcher.py"
    script.write_text(LAUNCHER.format(run=RUN, folder=layout.run_prefix("search-query", RUN, "datalake")))
    code = ["0"]
    monkeypatch.setattr(runner, "words", lambda argv: [PY, "-I", str(script), code[0]])  # the launcher, a fake
    words = ["search", "query", "rain at night", *REGIONS, "--json", "--yes"]

    started = CliRunner().invoke(cli.root, words)
    assert started.exit_code == 0, started.output
    ref = f"search-query/{RUN}"
    want = {"started": True, "ref": ref, "run_id": RUN, "next": hints.cmd("runs watch", ref), "exit": 0, "error": None}
    assert json.loads(started.stdout) == want
    assert "window=4s/a.mp4" in started.stderr and "a note" in started.stderr  # the launcher's stdout and stderr

    code[0] = "1"
    failed = CliRunner().invoke(cli.root, words)
    assert failed.exit_code == 1
    error = "ERROR: no capacity for g6.xlarge"
    want = {"started": False, "ref": None, "run_id": None, "next": None, "exit": 1, "error": error}
    assert json.loads(failed.stdout) == want
    assert capfd.readouterr().out == ""  # no line of the launcher reached the process's own stdout


def test_a_starts_ref_is_the_run_of_its_first_run_id_line():
    """A batch echoes its launches' lines after its own RUN_ID=: a launch's RUN_URI= is not the batch's ref."""
    child, seen = ulid_run(2), {}
    for line in (f"RUN_ID={RUN}", f"RUN_ID={child}", f"RUN_URI=s3://gpu-bucket/{layout.run_prefix('alpasim', child)}"):
        prefixes.started(line, seen)
    assert seen == {"run_id": RUN} and prefixes.started_ref(seen) is None


def test_a_json_deploy_keeps_the_terminal_that_cdk_asks_on(monkeypatch):
    """cdk asks to approve an IAM or security group change only on a terminal stdout: with --json the launcher writes
    to the CLI's stderr when that is a terminal."""
    pty = pytest.importorskip("pty")
    master, tty = pty.openpty()
    probe = [PY, "-I", "-c", "import os, sys; sys.exit(0 if os.isatty(1) else 3)"]  # the launcher, a fake
    monkeypatch.setattr(runner, "words", lambda argv: probe)
    monkeypatch.setattr(runner, "_terminal_fd", lambda: tty)  # the CLI's stderr (CliRunner's is no file)
    try:
        got = CliRunner().invoke(cli.root, ["infra", "deploy", "PhysicalAiAutoBase", *REGIONS, "--json", "--yes"])
    finally:
        os.close(master)
        os.close(tty)
    assert got.exit_code == 0, got.output
    assert json.loads(got.stdout)["started"] is True


def test_an_external_plan_s_start_words_fold_into_the_start_line(paths, monkeypatch):
    """flywheel continue: the external start line is not echoed. Its added words go into this one as --planned."""
    seen, says = [], {"start": True, "code": 0}  # what the external plan prints and its exit code

    def run(argv, options=None, env=None, line=None, show=None, **kw):
        seen.append({"argv": list(argv), "merge": kw.get("merge")})
        out = "cost: 1 instance\n" + (
            f"start it: acme {shlex.join(argv[1:])} --step train --yes\n" if says["start"] else ""
        )
        for text in out.splitlines(keepends=True):
            print(show(text) if show else text, end="")
            if line:
                line(text.rstrip("\n"))
        return says["code"]

    monkeypatch.setattr(runner, "run", run)
    words = ["flywheel", "continue", f"ext7-acme-train/{ULID}", *REGIONS]
    plan = CliRunner().invoke(cli.root, words)
    assert plan.exit_code == 0, plan.output
    assert seen[0]["merge"] is True and "acme train next" not in plan.stdout.split("cost:")[1]
    assert f"run: ext7-acme-train/{ULID} is RUNNING" in plan.stderr
    start = [x for x in plan.stderr.splitlines() if x.startswith("start it: ")]
    assert start == [_start_line([w for w in words if w not in REGIONS], "--planned=--step train")]
    seen.clear()
    assert CliRunner().invoke(cli.root, [*words, "--planned=--step train", "--yes"]).exit_code == 0
    plan_again, start = (c["argv"] for c in seen)  # the start checks its words against the plan of now
    assert plan_again == seen[0]["argv"][:5] and start == [
        "acme",
        "train",
        "next",
        "--run",
        ULID,
        "--step",
        "train",
        "--yes",
    ]
    # words that the plan does not add never reach the start
    seen.clear()
    bad = CliRunner().invoke(
        cli.root, [*words, "--planned=--step train --allow-mixed-rewards --reward-version=v1", "--yes"]
    )
    assert bad.exit_code == 1 and "only --step" in bad.output and seen == []  # refused before any run
    # a step that moved on since the plan adds other words now, so nothing starts
    moved = CliRunner().invoke(cli.root, [*words, "--planned=--step train --round 2", "--yes"])
    assert moved.exit_code == 1 and "plan again" in moved.output and len(seen) == 1
    assert CliRunner().invoke(cli.root, [*words, "--planned=--yes=true", "--yes"]).exit_code == 1
    assert CliRunner().invoke(cli.root, [*words, "--planned=--step train"]).exit_code == 1
    # a plan with no start line (a step at work, or done): --yes refuses
    says["start"] = False
    idle = CliRunner().invoke(cli.root, words)
    assert idle.exit_code == 0 and "start it:" not in idle.stderr and "starts nothing now" in idle.stderr
    seen.clear()
    refused = CliRunner().invoke(cli.root, [*words, "--yes"])
    assert refused.exit_code == 1 and "plan again" in refused.output and len(seen) == 1
    # the start's check plan fails: its output is shown, and nothing starts
    says["code"], seen[:] = 1, []
    failed = CliRunner().invoke(cli.root, [*words, "--yes"])
    assert failed.exit_code == 1 and "cost: 1 instance" in failed.stderr and len(seen) == 1


def test_a_hint_never_carries_yes():  # R14: every next-step hint goes through hints.cmd
    for make in (lambda: hints.cmd("launch nurec --yes"), lambda: hints.cmd("launch nurec", yes=True)):
        with pytest.raises(ValueError):
            make()
