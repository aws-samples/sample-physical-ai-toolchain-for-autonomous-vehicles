"""What more than one page of App uses: the stations' table (STEPS), the launch commands and the handoffs."""

from __future__ import annotations

import hashlib
import re
from pipeline_cli.core import aws as core_aws, hints, mask, prefixes
from pipeline_cli.lib import cache, launch as lib_launch
from pipeline_cli.lib import bench as lib_bench
from pipeline_cli.lib import flywheel as lib_flywheel
from pipeline_cli.lib.runs import state
from pipeline_cli.ui.common import (
    ROOT,
    _VALUE_CTRL,
    layout,
    pins,
    repo,
    stages,
    step_word,
)
from pipeline_cli.ui.results_training import R1_CARD
from pipeline_cli.ui.results_words import _clean


STATIC = ROOT / "bin" / "pipeline-ui"
# Shared reads (server.py SHARED_GETS) take a value up to SHARED_S old as current, so a page that reloads every 15 s
# reads each key once. Under the line's 60 s redraw (js/router.js REDRAW_MS), so each redraw finds news
SHARED_S = 50


def ended_key(info: dict) -> tuple | None:
    """An ended run's fingerprint, under which its listing and files are kept. None while it or its instance runs, or
    once relaunched."""
    if (
        state(info.get("status")) not in ("ok", "failed", "caution")
        or info.get("relaunched_as")
        or info.get("instance_status") == "RUNNING"
    ):
        return None
    return (info.get("status"), info.get("started"), info.get("finished"), info.get("modified"))


def throttle_text(e: BaseException) -> str:
    """The page's words for a throttled read with no kept value (lib/store.py BACKOFF_S)."""
    return (
        f"AWS throttled this read ({core_aws.code(e) or 'HTTP 429'}: too many requests). pai ui reads less for a "
        "minute, then reads it again."
    )


# The Flywheel page's Datasets: the trainer's reader of a policy export, its printed reference and the page's limits
PF = repo.load("scripts/flywheel/policy_failures.py")
# A Policy candidate (a trained driver plugin, byo-models D6-D7) and the library batches that ran it
# (<driver>@candidate:<run-id>)
CANDIDATE = lib_flywheel.CANDIDATE
BATCH = lib_bench.KINDS["library"]["stage"]


def _launch_cmd(stage: str, **values: str) -> str:
    """`<cli> launch <stage> --flag value …` that sends these values."""
    return hints.cmd(["launch", stage, *lib_launch.words(lib_launch.rows_of(stage), values)])


def _improve_cmd(**values: str) -> str:
    return hints.cmd(["pipeline", "improve", *lib_launch.words(lib_launch.improve_rows(), values)])


def _lines(*lines: str) -> str:
    return "\n".join(lines)


def _bench_cmds(d: str, **values: str) -> str:
    """One plan line per --alpamayo-version whose bench writes to run folder d (2 and 2sft share alpamayo2super)."""
    vs = [v for v, st in lib_launch.ALPAMAYO_STAGES.items() if st == d]
    return _lines(*(_launch_cmd("alpamayo-bench", ALPAMAYO_VERSION=v, **values) for v in vs))


def _placeholder(key: str) -> str:
    """A required key's stand-in to type over in a command to copy. Not "…": the CLI would take it as the value."""
    if key == "CLIP_ID":
        return "<uuid>"
    if key.endswith("_RUN"):
        return "<run-id>"
    if key.endswith("_S3"):
        return "<s3-uri>"
    if key == "CLIPS_PREFIX":
        return "clips/source=<source>/drive_id=<drive>/window=4s/"
    return f"<{key.lower().replace('_', '-')}>"


def _lineage_hint(region: str | None = None) -> str:
    """The Lineage station's start before its stack is there, in the data lake's region (the page adds --profile)."""
    return _lines(
        hints.cmd(["infra", "deploy", "PhysicalAiAutoLineage"], region=region),
        f"The lineage stack has a standing cost: {hints.cmd('infra deploy')} asks for --allow-standing-cost.",
        f"Then build the graph with {hints.cmd('lineage build')}.",
    )


# The ingest uploads by drive kind (path, options), for its hint and a failed drive's How to fix (App.drive)
UPLOADS = {"video": ("<video.mp4>", {"camera": "<camera>"}), "recording": ("<dir>", {"rig": "<rig.yaml>"})}
# The page's stations in home line order, named, never numbered (docs/design/pipeline-ui.md). Run folders map as
# containers/lineage/build_lineage.py RUN_STAGES. Pin step waits are in PIN_WAITS
#   stage: the reference architecture's stage (docs/overview.md, never shown). It places GPU stages by stage_tag and
#     ext<N> on N's first station (EXT_STATIONS)
#   part: the home line group (app.py PARTS)
#   dirs: run folders outside stages.STAGES (bucket, dir). _station_stages adds the STAGES ones
#   stages: the station's GPU stages (none: by stage_tag)
#   queues: data-lake Batch jobs (queue, kind or None for all: job_kind)
#   group: where the station's data is: lake, gpu or across
#   hint: how to start, one per line (a line that starts with the CLI's name is a command)
#   data: data outside the run folders (bucket, prefix), with Browse links
#   groups: the step page's run parts (id, title, about). With lines, each part not aside has its own home line result
#   short: the name where the whole name does not fit
#   links: the station page's links ([text, #/route])
#   first: what the station is for, for a station with no run yet
#   reads, writes: what the steps read and write, shown before any run (App.step_io)
STEPS = [
    {
        "id": "ingest",
        # The line's tooltip: one plain sentence
        "tip": "Your camera videos, ROS or MCAP recordings and public datasets come in here as drives, each with its record.",
        "stage": "1",
        "part": "data",
        "group": "lake",
        "hint": _lines(*(hints.cmd(["data", "upload", path], **o) for path, o in UPLOADS.values())),
        "title": "Ingest",
        "reads": "Reads a camera video or a ROS or MCAP recording from your computer, or scenes of a public dataset",
        "writes": "Writes the drive's record and, for a recording, its check and its extraction",
        "kind": "ingest",
        # A dataset import counts by its runs, one per shard, there from the submit on. Its queue is not in queues: one
        # array job runs all shards (IMPORT_RUN_IDS, no RUN_ID), so the import would count twice
        "dirs": [["lake", "dataset-import"]],
        "queues": [["ingest", "probe"], ["recording", "recording"]],
        "data": [["restricted", "raw/"], ["restricted", "extracted/"]],
        "about": "Drives uploaded to raw/source=<source>/drive_id=<id>/ of the restricted bucket, each with its drive "
        "record catalog/drives/<id>.json in the data lake (PhysicalAiAutoDataLake). With [stages.recordings] "
        "enabled = true, the probe writes each MCAP and ROS bag file's verdict to validated/ or quarantine/, and the "
        "rig file uploaded last starts the recording job: it checks the drive and extracts it onto one clock into its "
        "own run folder extracted/…/run_id=<run>/ with verdict.json; a passed camera goes on to validated/. "
        f"{hints.cmd('data import')} brings in scenes of a public dataset as drives "
        "([stages.dataset-import] enabled = true); its runs are under Runs.",
    },
    {
        "id": "qc",
        "tip": "A video quality check (QC) passes or quarantines each camera's video, then faces and licence plates are "
        "blurred.",
        "stage": "2",
        "part": "data",
        "group": "lake",
        "hint": _lines(
            "Runs by itself when a camera video lands in raw/.",
            hints.cmd("data ncore", drive="<id>"),
            hints.cmd("data ncore-export", drive="<id>", allow_unredacted=True),
        ),
        # One word on the line for QC, blurring and the NCore copy
        "title": "Preparation",
        "reads": "Reads each camera video of a drive",
        "writes": "Writes its QC verdict, a blurred copy, its clips and, on request, an NCore sequence",
        # What it writes while a queue's jobs are off (App._step), so Output and Notes agree
        "writes_off": {
            "anonymise": "Writes its QC verdict, its clips and, on request, an NCore sequence (blurring is off)"
        },
        "dirs": [["restricted", "anonymise"], ["restricted", "ncore"], ["restricted", "ncore-export"]],
        "data": [
            ["restricted", "validated/"],
            ["restricted", "quarantine/"],
            ["restricted", "ncore/"],
            ["lake", "anonymised/"],
        ],
        "queues": [["ingest", "qc"], ["recording", "ncore"], ["recording", "ncore-export"], ["anonymise", None]],
        "about": "Video QC sorts each recording into validated/ or quarantine/, then faces and licence plates are blurred "
        f"into anonymised/ ([stages.anonymise] enabled = true). {hints.cmd('data ncore')} converts a window of one of "
        "your recordings to NVIDIA NCore in the restricted bucket's ncore/…/run_id=<run>/ with its checks "
        "([stages.recordings] enabled = true); "
        f"{hints.cmd('data ncore-export')} copies a PASS run to the same keys of the artifacts bucket.",
    },
    {
        "id": "curation",
        "tip": "Each drive is cut into clips, with a caption and tags for each clip.",
        "stage": "3",
        "part": "data",
        "group": "lake",
        "hint": _lines(
            "Splitting runs by itself after QC.",
            # With their required values
            _launch_cmd("curate", CLIPS_PREFIX=_placeholder("CLIPS_PREFIX")),
            _launch_cmd("caption", DRIVE="<drive>"),
        ),
        "title": "Curation",
        "reads": "Reads the camera videos of a drive",
        "writes": "Writes clip windows, their captions and their tags",
        "dirs": [["lake", "caption"]],
        "data": [["lake", "clips/"]],
        "queues": [["ingest", "split"], ["caption", None]],
        "about": "Splitting into clips/, captions beside each clip, and Cosmos Curator's scene clips.",
    },
    {
        "id": "search",
        "tip": "Finds clips in the clip index by text, by an example clip or by their tags and setup.",
        "stage": "4",
        "part": "data",
        "group": "lake",
        "hint": _lines(
            hints.cmd("search embed"),
            hints.cmd(["search", "query", "<text>"]),
            # the layout's clip key (stacks/layout.py clip_file), the only form that bin/search.sh takes
            hints.cmd(
                "search query",
                query_clip="clips/source=<source>/drive_id=<drive>/window="
                f"{layout.WINDOW_SECONDS}s/clip=<NNNNNN>/<camera>.mp4",
            ),
        ),
        "title": "Search",
        "reads": "Reads a query or an example clip, against the clip index",
        "writes": "Writes the hits",
        "dirs": [["lake", "search"], ["lake", "search-query"]],
        "queues": [],
        "about": "Cosmos Embed (Embed1) embeddings in an S3 Vectors index, and text or example-clip queries against "
        "them (PhysicalAiAutoSearch).",
    },
    {
        "id": "labelling",
        "tip": "Auto-labels 3D boxes on the lidar of your clips, makes their review videos and trains the auto-labeller.",
        # stage_tag 3, as Curation's: it names its stages, so Curation keeps curate
        "stage": "3",
        "part": "data",
        "group": "gpu",
        "hint": _lines(
            _launch_cmd("autolabel"),
            _launch_cmd("annotation", AUTOLABEL_RUN=_placeholder("AUTOLABEL_RUN")),
            _launch_cmd("autolabel-train"),
            _launch_cmd("autolabel-train", LABELS_S3="s3://<artifacts-bucket>/datasets/labels/<set>/"),
        ),
        "title": "Labelling",
        "reads": "Reads an NCore clip, an auto-label run or a reviewed label set",
        "writes": "Writes 3D boxes and tracks, label review videos and an auto-labeller checkpoint",
        "stages": ["autolabel", "annotation", "autolabel-train"],
        "dirs": [],
        # Reviewed label sets: the operator copies the workbench's export to datasets/labels/, which training reads
        "data": [["gpu", "datasets/labels/"], ["gpu", "runs/desktop/labels/"]],
        "queues": [],
        "about": "Lidar auto-labels (3D boxes on the lidar points of an NCore clip), label review videos, and auto-label "
        "training, which trains the auto-labeller on labelled clips or a reviewed label set (LABELS_S3), not the "
        "driver. The reviewed label sets are in datasets/labels/, copied from the workbench's runs/desktop/labels/.",
    },
    {
        "id": "scenarios",
        "tip": "Write driving scenarios in words, then preview each one in esmini before Transfer, Cosmos 3 or AlpaSim.",
        # No reference stage: its runs are `scenario preview`'s CPU Batch jobs
        "stage": "",
        "part": "generate",
        "group": "gpu",
        "hint": _lines(
            hints.cmd(["scenario", "templates"]),
            hints.cmd(["scenario", "compile", "<spec.yaml>"]),
            hints.cmd(["scenario", "preview", "<compiled-folder>"]),
        ),
        "title": "Scenarios",
        "reads": "Reads a scenario spec in words (YAML) on a map template or the tracks of your NuRec scene",
        "writes": "Writes its OpenSCENARIO and OpenDRIVE files, the preview's videos and its verdict",
        "first": [
            "Scenarios turns a driving situation in words (a cut-in, a lead car that brakes) into OpenSCENARIO and "
            "OpenDRIVE, and previews it in esmini on CPU Batch.",
            "Run it when you need a situation that your drives do not have, for Transfer, Cosmos 3 or AlpaSim.",
            "A preview shows its front camera, depth, segmentation and bird's-eye videos, and its verdict.",
        ],
        "stages": [],
        "dirs": [["gpu", "scenario"]],
        "queues": [],
        # the link names what the Scenarios page lists, not the station's title
        "links": [["All previews", "#/scenarios"]],
        "about": "A spec compiles to OpenSCENARIO and OpenDRIVE and is checked on your computer; its preview runs esmini "
        "on CPU Batch and writes the front camera, depth, segmentation and bird's-eye videos with a verdict "
        "(runs/stage=scenario/, [stages.scenario] enabled = true; docs/scenario-builder.md). A kept preview goes on to "
        "Transfer (sim2real), World Scenario Map controls or AlpaSim (OPENSCENARIO).",
    },
    {
        "id": "augmentation",
        "tip": "Cosmos makes new versions of your clips, and Cosmos 3 predicts what happens next in them.",
        "stage": "5",
        "part": "generate",
        "group": "gpu",
        "short": "Augment",
        "hint": _lines(
            _launch_cmd("transfer", CLIPS="<s3-uri>"),
            _launch_cmd("transfer", INPUT="ncore", CLIP_ID="<uuid>"),
            # sim2real: a preview is a render, not a recorded clip
            _launch_cmd("transfer", SCENARIO_RUN="<run-id>", PRESET="sim2real"),
            hints.cmd("pipeline run", search_run="<run-id>"),
            _launch_cmd("cosmos3", CLIP_ID="<uuid>"),
            _launch_cmd("cosmos3-wsm", CLIP_ID="<uuid>"),
            _launch_cmd("cosmos3-wsm", SCENARIO_RUN="<run-id>"),
            _launch_cmd("cosmos3-wsm", NCORE_S3="<s3-uri>", SCENE_MAP="<s3-uri>"),
            _launch_cmd("cosmos3-auto", WSM_RUN="<run-id>", CAPTIONS_S3="<s3-uri>"),
            _launch_cmd(
                "cosmos3-caption", CLIPS_PREFIX="clips/source=<s>/drive_id=<drive>/window=4s", CAMERA="<camera>"
            ),
        ),
        "title": "Augmentation",
        "reads": "Reads a clip or an NCore sequence, with presets",
        "writes": "Writes variants of it, each with its quality gate verdict",
        "dirs": [],
        "queues": [],
        # a scenario preview's front video is a Transfer input
        "links": [["Scenarios", "#/scenarios"]],
        "about": "Cosmos (Transfer 2.5): single view, multiview and the quality gate (runs/stage=transfer/); Cosmos 3 "
        "future prediction, World Scenario Map controls, Cosmos 3 (Nano Transfer-Auto) and the caption A/B against the clips' "
        "captions (runs/stage=cosmos3/, [stages.cosmos3] enabled = true).",
    },
    {
        "id": "reconstruction",
        "tip": "NuRec makes a 3D scene of a clip or a recording, for simulation.",
        "stage": "6",
        "part": "generate",
        "group": "gpu",
        "hint": _lines(
            _launch_cmd("nurec", CLIP_ID="<uuid>"),
            _launch_cmd("nurec", DATASET_S3="s3://<artifacts-bucket>/datasets/ncore/<drive>/<run>/"),
            f"The --dataset-s3 line is the one {hints.cmd('data sync-ncore')} prints for one of your recordings.",
            _launch_cmd("nurec-render", NUREC_RUN="<id>"),
            _launch_cmd("nurec-render", NUREC_RUN="<id>", RIG_JSON="s3://<artifacts-bucket>/datasets/<rig>.json"),
            _launch_cmd("nurec-serve", NUREC_RUN="<id>"),
        ),
        "title": "Reconstruction",
        "reads": "Reads a clip or an NCore sequence",
        "writes": "Writes a USDZ scene and its camera renders",
        "dirs": [],
        "queues": [],
        "data": [["gpu", "datasets/ncore/"]],
        "about": "NuRec neural reconstruction of a clip or of one of your recordings in NCore (runs/stage=nurec/), "
        "its camera frames for a target rig enhanced by NVIDIA Harmonizer (runs/stage=nurec-render/), and AlpaSim's "
        "renderer for NuRec scenes of this pipeline as a service for an outside simulator (runs/stage=nurec-serve/).",
    },
    {
        "id": "training",
        "tip": "AlpaGym RL, the improve loops and Alpamayo (2 Edge) SFT train the driver; the benches measure speed and "
        "memory.",
        "stage": "7",
        "part": "evaluate",
        "group": "gpu",
        "hint": _lines(
            _launch_cmd("alpagym", NUREC_RUN="<id>"),
            _improve_cmd(CLIP_ID="<uuid>"),
            _launch_cmd(
                "alpamayo-bench",
                ALPAMAYO_VERSION="2edgesft",
                ALPAMAYO_ARGS="<tag>",
                ALPAMAYO_RECIPE="<name>/<digest>",
                ALPAMAYO_RECIPE_VAL="<YYYY-MM-DD>",
            ),
        ),
        "title": "Training",
        "reads": "Reads NuRec scenes or your recipe data, and the base driver",
        "writes": "Writes trained driver weights",
        "loops": True,
        "idle": "No training",  # also when only a bench ran
        "dirs": [
            ["gpu", "alpamayo1"],
            ["gpu", "alpamayo15"],
            ["gpu", "alpamayo2super"],
            ["gpu", "alpamayo2edgesft"],
        ],
        # A result line each for RL and SFT. The benches measure cost, not the driver: they never set the station's
        # mark, word or latest (aside)
        "lines": True,
        "groups": [
            {
                "id": "runs",
                "title": "RL",
                "about": "AlpaGym closed-loop RL runs and improve loops. Their weights go to Validation (ALPAGYM_RUN).",
                "empty": "No RL run yet.",
            },
            {
                "id": "sft",
                "title": "SFT",
                "about": "Alpamayo (2 Edge) SFT on your recipe data (--recipe) or NVIDIA's full recipe on "
                "PhysicalAI-AV (--full-recipe): the recipe's training, then each checkpoint against the base model. "
                "Its Outcome is the checkpoint of the lowest mean minADE. A running one is under Performance benches "
                "until it ends, because its run.json names its data and its config.",
                "empty": "No SFT run yet.",
                # A result in metres, not a verdict: the station page shows it above the runs
                "result_on_page": True,
            },
            {
                "id": "benches",
                "title": "Performance benches",
                "label": "Benches",  # before the bench line's counts
                "aside": True,
                "about": "What an Alpamayo model's training or inference costs on this account's GPUs: its speed, "
                "memory and whether it fits, also the short debug config of the Alpamayo (2 Edge) SFT recipe on "
                "PhysicalAI-AV. "
                "They measure no driving, so they never set the station's mark and word. A bench that failed or runs "
                "has a row of its own on the Overview.",
                # The part's line under its heading: why a bench shows no driving
                "lead": "Each bench times a short training or inference job of an Alpamayo model on your GPUs, to size "
                "a real run. A bench does not drive a car, so it has no driving score, no video and no suite on "
                "Benchmarks.",
                "empty": "No performance bench yet.",
            },
        ],
        "queues": [],
        "about": "AlpaGym closed-loop RL and improve loops (NuRec, then AlpaSim, AlpaGym and AlpaSim again), Alpamayo "
        "(2 Edge) SFT on your recipe data or PhysicalAI-AV, and the performance benches of the Alpamayo models. RL and "
        "SFT have a result line each.",
    },
    {
        "id": "validation",
        "tip": "In closed loop the driver's plans move the car in AlpaSim; in open loop they are scored against the logged drive.",
        "stage": "8",
        "part": "evaluate",
        "group": "gpu",
        "hint": _lines(
            _launch_cmd("alpasim", DRIVER="alpamayo1_5"),
            hints.cmd(["launch", "alpasim-batch", "<library>.yaml"]),
            _launch_cmd("alpasim-env", NUREC_RUNS="<id>"),
            _launch_cmd("alpamayo-bench", ALPAMAYO_VERSION="2edge", ALPAMAYO_ARGS="<tag>"),
        ),
        "title": "Validation",
        "reads": "Reads a driver and its weights, with scenes or a scenario library",
        "writes": "Writes rollouts, their scores and the gates",
        "evaluations": True,
        # The Alpamayo 2 Edge open loop (direct EC2, bin/launch-alpamayo.sh)
        "dirs": [["gpu", "alpasim-batch"], ["gpu", "alpamayo2edge"]],
        # The station page's run groups in order (loop_group). lines: each group has its own home line result
        "lines": True,
        "groups": [
            {
                "id": "closed",
                "title": "Closed loop",
                "about": "The driver's plans move the car in AlpaSim: AlpaSim runs, scenario libraries "
                "(alpasim-batch), the environment API and the rollout judge.",
                "empty": "No closed-loop run yet.",
            },
            {
                "id": "open",
                "title": "Open loop",
                "about": "The driver plans on logged data, and its plans do not move the car: the Alpamayo (2 Edge) "
                "open loop, and AlpaSim runs on the logged path (ego logged), whose plans are scored against the "
                "logged future. An AlpaSim run on the logged path shows here when it ends, because its run.json "
                "names ego. Until then it is in Closed loop.",
                "empty": "No open-loop run yet.",
            },
        ],
        "queues": [],
        "about": "Closed loop: AlpaSim (also OpenSCENARIO), scenario libraries with gates (alpasim-batch), "
        "trained-weight evaluations, and AlpaSim on NuRec scenes of this pipeline as an environment API for an outside "
        "trainer (runs/stage=alpasim-env/). Open loop: the Alpamayo (2 Edge) open-loop evaluation "
        "(runs/stage=alpamayo2edge/) and AlpaSim log replay on the logged path (EGO=logged, also with recorded "
        "frames). The two loops have a result line each.",
    },
    {
        "id": "decide",
        "tip": "Candidates run on fixed suites and are gated against the approved version, then you approve or reject each.",
        # No reference stage: its runs are Flywheel gate runs
        "stage": "",
        "part": "release",
        "group": "gpu",
        "kind": "decide",
        "short": "Decide",
        "hint": _lines(
            hints.cmd(["flywheel", "gate", "<component>"], candidate="<run-id>"),
            hints.cmd(["flywheel", "bench", "list"]),
            hints.cmd(["flywheel", "registry", "check"]),
        ),
        "title": "Compare and decide",
        "reads": "Reads a candidate's batch and the approved version's batch",
        "writes": "Writes the gate's verdict; the decision is yours",
        "stages": [],
        "dirs": [["gpu", "flywheel-gate"]],
        "queues": [],
        "links": [["Benchmarks", "#/bench"], ["Flywheel", "#/flywheel"]],
        "about": "Compare candidates on fixed suites (Benchmarks), gate a candidate against the approved version, then "
        "approve or reject it (the Decision panel of each gate run). Failures go back to Data through the Flywheel. "
        "The word counts the gates and approvals that wait for you.",
    },
    {
        "id": "export",
        "tip": "Turns Alpamayo into ONNX and TensorRT engines and checks them.",
        "stage": "",
        "part": "release",
        "group": "gpu",
        "short": "Export",
        "hint": _lines(
            _launch_cmd("alpamayo-export"),
            _launch_cmd("alpamayo-export", EVAL_CLIPS="<uuid> <uuid>"),
            _launch_cmd("alpamayo-export", EVAL_CLIPS="<uuid> <uuid>", WRITE_PLUGIN="1"),
        ),
        "title": "Export to TensorRT Edge-LLM",
        "reads": "Reads an Alpamayo checkpoint and, with --eval-clips, held-out clips",
        "writes": "Writes ONNX, TensorRT engines and, with --write-plugin, the AlpaSim driver plugin",
        "first": [
            "Export turns an Alpamayo (1) checkpoint (the pinned one, or your fine-tune with --alpamayo-checkpoint) into "
            "TensorRT Edge-LLM ONNX and SM120 engines. With --eval-clips it also checks the engines' accuracy against "
            "PyTorch on held-out clips. With --write-plugin it builds the AlpaSim driver plugin.",
            "Run it when you want a driver on an edge GPU, or as a driver in AlpaSim.",
            "A run shows its engines, the accuracy per clip, and the plugin to install.",
        ],
        "stages": ["alpamayo-export"],
        "dirs": [],
        "queues": [],
        "about": "Alpamayo (1), or a fine-tune of it, to TensorRT Edge-LLM ONNX with its export checks, SM120 TensorRT "
        "engines and the action loop on the AWS GPU (docs/design/alpamayo-export.md: D5, engines on the AWS GPU; D7, "
        "runtime tree and driver plugin), and with --eval-clips the PyTorch reference and the engines "
        "on held-out clips (runs/stage=alpamayo-export/, [stages.alpamayo-export] enabled = true; accuracy/ is "
        "confidential). "
        f"--write-plugin also uploads runtime/ and the AlpaSim driver plugin alpamayo_edge. {R1_CARD}. Before "
        "release, the exported engine's AlpaSim driver plugin goes back into closed-loop Validation.",
    },
    {
        "id": "lineage",
        "tip": "Draws which run made what, across every station, from each run's record.",
        "stage": "A",
        "group": "across",
        "hint": _lineage_hint(),
        "title": "Lineage",
        "reads": "Reads every run's record of the pipeline",
        "writes": "Writes the lineage graph and its brief",
        "kind": "lineage",
        "dirs": [],
        "queues": [],
        "about": "Built from every runner's run.json: PhysicalAiAutoLineage ([stages.lineage] enabled = true) builds "
        "the graph and the Iceberg tables. It spans every station.",
    },
]
# The steps outside stages.STAGES (the loops are no steps). cmd: the command to copy, one or more lines
EXTRA_STEPS = {
    ("restricted", "ncore"): {
        "step": "NCore conversion",
        "cmd": hints.cmd("data ncore", drive="<drive>"),
        "about": "One window of a drive's current extraction as an NCore sequence in the "
        "restricted bucket's ncore/…/run_id=<run>/, with its checks ([stages.recordings] enabled = true).",
    },
    ("restricted", "ncore-export"): {
        "step": "NCore export",
        "cmd": hints.cmd("data ncore-export", drive="<drive>", allow_unredacted=True),
        "about": "A PASS NCore run copied to the same keys of the artifacts bucket for "
        "NuRec and auto-labelling (unredacted: the operator's compute zone).",
    },
    ("lake", "caption"): {
        "step": "Auto-captions",
        "cmd": _launch_cmd("caption", DRIVE="<drive>"),
        "about": "Cosmos Reason (Reason1-7B) captions every camera of a drive's first clip windows into "
        "<camera>.captions.json "
        "beside each clip. How many: [stages.captions] windows (8 by default, 0 for every window); --max-clips "
        "sets one run. A run again skips each clip whose caption is stored. The caption queue runs it once per "
        "drive, when split writes its clips.json ([stages.captions] enabled = false turns it off).",
    },
    ("gpu", "alpamayo1"): {
        "step": "Alpamayo (1) SFT bench",
        "cmd": _bench_cmds("alpamayo1"),
        "about": "The Alpamayo (1, R1-10B) SFT training performance bench (alpamayo1_bench.sh), started from "
        "the Alpamayo launch template with the tag AlpamayoVersion=1.",
    },
    ("gpu", "alpamayo15"): {
        "step": "Alpamayo (1.5) SFT bench",
        "cmd": _bench_cmds("alpamayo15"),
        "about": "The Alpamayo (1.5, 10B) SFT training performance bench (alpamayo15_bench.sh), the Alpamayo "
        "launch template's default job (AlpamayoVersion=1.5).",
    },
    ("gpu", "alpamayo2super"): {
        "step": "Alpamayo (2 Super) SFT bench",
        "cmd": _bench_cmds("alpamayo2super"),
        "about": "Alpamayo (2 Super, 34B): the training-cost performance bench (alpamayo2super_bench.sh, "
        "AlpamayoVersion=2) and the single-node SFT recipe (alpamayo2super_sft.sh, "
        "AlpamayoVersion=2sft).",
    },
    ("gpu", "alpamayo2edge"): {
        "step": "Alpamayo (2 Edge) open loop",
        "cmd": _bench_cmds("alpamayo2edge", ALPAMAYO_ARGS="<tag>"),
        "about": "Alpamayo (2 Edge, 2B): the open-loop evaluation of the driver on PhysicalAI-AV "
        "clips or on an operator sample set (--samples, from data upload-samples or "
        "data sync-samples; "
        "alpamayo2edge_bench.sh, AlpamayoVersion=2edge, one GPU). In closed loop it "
        "is the AlpaSim driver alpamayo2_edge (docs/design/alpamayo2-edge.md, D13: the AlpaSim driver). "
        "Its results on the clips are "
        "confidential; on a sample set they are operator data, private.",
    },
    ("gpu", "alpamayo2edgesft"): {
        "step": "Alpamayo (2 Edge) SFT",
        "cmd": _bench_cmds("alpamayo2edgesft", ALPAMAYO_ARGS="<tag>"),
        "about": "Alpamayo (2 Edge, 2B), a performance bench: NVIDIA's SFT recipe in its single-node config "
        "(alpamayo2edge_sft.sh, AlpamayoVersion=2edgesft; 8 GPUs, or 4 or 1 with "
        "--alpamayo-gpus). It measures s/step, the loss and the peak GPU memory "
        "(docs/design/alpamayo2-edge.md, D11: single-node SFT). Its results are confidential.",
    },
    ("gpu", "alpasim-batch"): {
        "step": "Scenario library",
        "cmd": hints.cmd(["launch", "alpasim-batch", "<library>.yaml"]),
        "about": "Runs every scene × driver × repeat of a batch file (BATCH) as its own AlpaSim "
        "run and writes one metrics table with its gates and report.html.",
    },
    ("gpu", "flywheel-gate"): {
        "step": "Upgrade gate",
        "cmd": hints.cmd(["flywheel", "gate", "<component>"], candidate="<run-id>"),
        "about": "A component's candidate against its approved live version on the component's scenario library "
        "(bin/flywheel.py gate). The gate run's page has the Decision panel: approve or reject.",
    },
}


def _station_stages() -> None:
    """Set each station's GPU stages, their folders (before dirs) and substeps. Each stage is in one station."""
    named = {st for s in STEPS for st in s.get("stages", ())}
    for s in STEPS:
        s.setdefault(
            "stages", [st for st, v in stages.STAGES.items() if v["stage_tag"] == s["stage"] and st not in named]
        )
        own = [["gpu", d] for d in dict.fromkeys(stages.runs_dir(st) for st in s["stages"])]
        s["dirs"] = own + [x for x in s["dirs"] if x not in own]
        s["substeps"] = [
            {
                "id": st,
                "step": step_word(st),
                "about": stages.STAGES[st]["about"],
                "cmd": _launch_cmd(st, **{k: _placeholder(k) for k in stages.STAGES[st]["required"]}),
                "dir": ["gpu", stages.runs_dir(st)],
                "machine": f"{st}-stage-state-machine-arn",
            }
            for st in s["stages"]
        ]
        s["substeps"] += [
            {"id": d, **EXTRA_STEPS[(w, d)], "dir": [w, d], "machine": None}
            for w, d in s["dirs"]
            if (w, d) in EXTRA_STEPS
        ]


_station_stages()
STEP_DIRS = {w: {d for s in STEPS for ww, d in s["dirs"] if ww == w} for w in ("gpu", "lake", "restricted")}
# Runners that upload their log only at phase ends, not every 60 s (scripts/run_<stage>.sh): the page's reason for a
# missing or old log
LOG_BY_PHASE = frozenset({"alpasim", "alpamayo-export", "cosmos3", "transfer"})

# The context gate that adds a stage's state machine, as bin/pipeline-run.sh GATE (tests compare them). Other stages
# need only [stages.orchestration] enabled = true
STAGE_GATES = {
    "curate": "-c curate=true",
    "autolabel": "-c autolabel=true",
    "annotation": "-c annotationRender=true",
    "autolabel-train": "-c autolabelTrain=true",
    "transfer-mv": "-c transferMultiview=true",
    "cosmos3": "-c cosmos3=true",
    "cosmos3-wsm": "-c cosmos3=true",
    "cosmos3-auto": "-c cosmos3=true",
    "cosmos3-caption": "-c cosmos3=true",
    "cosmos3-transfer": "-c cosmos3=true",
    "alpamayo-export": "-c alpamayoExport=true",
    "rollout-judge": "-c rolloutJudge=true",
}

# A camera clip's caption file (containers/curation/caption.py)
CAPTIONS_SUFFIX = ".captions.json"


def _held_of(doc, entry: dict) -> dict:
    """Why the text check withheld a caption: verdict blocked or error, and the caption run's well-formed run_id."""
    g = entry.get("text_guardrail")
    rid = doc.get("run_id") if isinstance(doc, dict) else None
    return {
        "verdict": "blocked" if isinstance(g, dict) and g.get("verdict") == layout.TEXT_VERDICTS[1] else "error",
        **({"run_id": rid} if isinstance(rid, str) and prefixes.RUN_ID.fullmatch(rid) else {}),
    }


# Cosmos Curator's per-window captions, {input video: {clip uuid: {"<first frame>_<last frame>": caption}}}
# (cosmos-curate summary_writers.py)
CURATE_CAPTIONS = "output/v0/all_window_captions.json"
ALPASIM_REPO = "pai-auto/cache/alpasim-base"  # stacks/base_stack.py ALPASIM_IMAGE_REPO
# The fill's own ECR repositories (bin/cache_fill.py, no SSM key), NuRec's by the word that nurec_images.sh pulls
_FILL = repo.load("bin/cache_fill.py")
CURATOR_REPO = _FILL.CURATOR_REPO
NUREC_REPOS = tuple((r.rsplit("-", 1)[-1], r) for r in _FILL.NUREC_REPOS)


def alpasim_cache_tags() -> dict[str, str]:
    """alpasim_images name → the alpasim-base tag the runner pulls, as stacks/base_stack.py alpasim_pinned_tags
    (tests compare them). run_alpasim's Dockerfile includes DCGM, hence -nodcgm."""
    out = {}
    for name, commit in cache.manifest()["alpasim_images"].items():
        if name.startswith("_"):
            continue
        patch = ""
        if commit == pins.ALPASIM_PATCH_BASE:
            data = b"".join((ROOT / "scripts/patches" / n).read_bytes() for n in pins.ALPASIM_PATCHES)
            patch = "-patch-" + hashlib.sha256(data).hexdigest()[:12]
        out[name] = commit[:12] + ("-nodcgm" if name == "run_alpasim" else "") + patch
    return out


def pin_waits() -> dict[str, list[str]]:
    """The pin steps that a stage's launch waits on: stages.py's blockers and the missing pin step files (as Validate
    and bin/run-gpu.sh)."""
    out: dict[str, list[str]] = {}
    add = lambda s, t: out.setdefault(s, []).append(t)  # noqa: E731
    d10 = "docs/design/alpamayo-export.md, D10: licence, data and the pin step"
    if not (ROOT / stages.repo_path(stages.ALPAMAYO_EXPORT_RUNNER_SCRIPT)).is_file():
        add(
            "alpamayo-export",
            f"The exporter's lock {stages.ALPAMAYO_EXPORT_RUNNER_SCRIPT}, which the pin step writes "
            f"({d10}): it refuses to launch until the file exists.",
        )
    if stages.ALPAMAYO_EXPORT_BLOCKED:
        add(
            "alpamayo-export",
            f"The pin step's open blockers ({d10}): {stages.ALPAMAYO_EXPORT_BLOCKED}. It refuses to "
            "launch until they are cleared.",
        )
    if stages.ALPAMAYO_REFERENCE_BLOCKED:
        add(
            "alpamayo-export",
            f"With EVAL_CLIPS, also the reference's blockers ({d10}): {stages.ALPAMAYO_REFERENCE_BLOCKED}.",
        )
    c10 = "docs/design/cosmos3.md, D10: pins and supply chain"
    for s, marker, what in (
        ("cosmos3", stages.COSMOS3_INTERFACE_SCRIPT, "The framework's interface"),
        ("cosmos3-auto", stages.COSMOS3_INTERFACE_SCRIPT, "The framework's interface"),
        ("cosmos3-caption", stages.COSMOS3_INTERFACE_SCRIPT, "The framework's interface"),
        ("cosmos3-transfer", stages.COSMOS3_INTERFACE_SCRIPT, "The framework's interface"),
        ("cosmos3-wsm", stages.COSMOS3_WSM_RUNNER_SCRIPT, "The renderer's lock"),
        ("cosmos3-auto", stages.COSMOS3_WSM_RUNNER_SCRIPT, "The renderer's lock"),
    ):
        if not (ROOT / stages.repo_path(marker)).is_file():
            add(s, f"{what} {marker}, which the pin step writes ({c10}): it refuses to launch until the file exists.")
    return {s: ws for s, ws in out.items() if s in stages.STAGES}


PIN_WAITS = pin_waits()
# Free-form values reach the runner's tools as they are, and run containers may write run.json, so they are not
# filled. The row names them. WIZ_EXTRA: the AlpaSim wizard's overrides
RELAUNCH_FREE_FORM = ("NRE_OVERRIDES", "AUX_ARGS", "NRE_CONFIG", "CURATE_ARGS", "CURATOR_REF", "WIZ_EXTRA")
# Inputs that a relaunch names in a # line but does not fill: a filled AUX_S3 would turn a reused aux into a run with
# depth supplied and another identity
RELAUNCH_NAMED_INPUTS = {
    "AUX_S3": "given aux data, not filled in. Set it for the same start (depth supplied). Without it, the run makes or "
    "reuses aux data and records another depth",
}
# The note of a named S3 location that a launch refuses (App._check_locations), so no # line offers it
NAMED_REFUSED = "outside the allowed locations: a launch refuses it"
# Launch's comment line for a free-form value that is not one printable line (free_form_shown)
FREE_FORM_COPY = "<copy it from Parameters>"


# Keys that refuse '..', as stages.validate_params. Formats decide the rest
_NO_DOTDOT = frozenset(stages.S3_PREFIX) | {
    "CLIPS",
    "CLIPS_PREFIX",
    "LOCAL_USDZ_DIR",
    "NUREC_RUN",
    "ALPAGYM_RUN",
    "AUTOLABEL_RUN",
}

# Use in: launch rows that make a successful run's output the next stage's input. run = this run ID, key:<name> = a
# listed file's s3:// URI, param:<name> = a params value with a format (weights only with their sha256 pin). needs:
# name regexes from the prefix, skip: not offered after an input of this name, name = keys named in a # line
# instead of filled (recorded input name → (key, reason)). Only values that pass the target stage's allowlist, format
# and checks. No value comes from a file's content. The Cosmos 3 handoffs are the result readers' next rows, and the
# NCore conversion's is NCORE_NEXT
_NUREC_SCENE = r"output/(.+/)?(artifacts|usd-out)/last\.usdz"  # as stages.NUREC_USDZ and run_alpasim.sh's search
# Formats of keys not in stages.FORMATS (stages.py checks them in the stage checks)
HANDOFF_FORMATS = {"CHECKPOINT_SHA256": r"[0-9a-f]{64}"}
# The improve loop's keys but SEARCH_RUN: it needs local files (the split or --criteria), so it is CLI-only
IMPROVE_ENV = tuple(r.env for r in lib_launch.improve_rows() if r.env != "SEARCH_RUN")


def _launch_value(key: str, v) -> str | None:
    """A value that the launch form may hold, else None."""
    if not isinstance(v, (str, int)) or isinstance(v, bool):
        return None
    v = str(v)
    fmt = stages.FORMATS.get(key)
    if (
        not v
        or len(v) > stages.MAX_VALUE_LEN
        or _VALUE_CTRL.search(v)
        or (key in _NO_DOTDOT and ".." in v)
        or (fmt and not re.fullmatch(fmt, v))
    ):
        return None
    return v


def launch_row(label, target: str, params: dict, bucket: str, named=()) -> dict | None:
    """One Use in row when each key is on the target stage's allowlist and passes its format and the stage checks."""
    if target not in stages.STAGES:
        return None
    out: dict[str, str] = {}
    for key, val in params.items():
        val = _launch_value(key, val) if val is not None else None
        if val and key in HANDOFF_FORMATS and not re.fullmatch(HANDOFF_FORMATS[key], val):
            val = None
        if not val or key not in stages.STAGES[target]["env"]:
            return None
        out[key] = val
    # A required key named in a # line is checked with a stand-in value
    asked = {n.get("key") for n in named if isinstance(n, dict)}
    need = [k for k in stages.STAGES[target]["required"] if k not in out]
    stand = {k: _stand_in(k, bucket) for k in need if k in asked}
    if len(stand) != len(need) or None in stand.values():
        return None
    try:
        stages.check_locations(target, stages.validate_params(target, {**out, **stand}), bucket)
    except stages.InvalidInput:
        return None
    return {"label": _clean(label, 80), "stage": target, "params": out, "named": list(named)}


def _stand_in(key: str, bucket: str) -> str | None:
    """A named required key's stand-in value under its first readable place (stages.S3_PREFIX keys only)."""
    pre = stages.S3_PREFIX.get(key)
    pre = pre if isinstance(pre, str) else pre[0] if pre else None
    return f"s3://{bucket}/{pre}x/" if pre else None


IO_NAME = {
    "aggregate": "Aggregate",
    # a run of another step, by the step's name, not the folder's
    "alpasim-batch": "Scenario library",
    "alpasim_batch": "Scenario library",
    "alpagym": "AlpaGym RL",
    "flywheel-generate": "Variants",
    "flywheel_generate": "Variants",
    # a Variants run's own file (generate.json)
    "generate": "Variants",
    "alpagym_config": "AlpaGym config",
    "alpagym_driver": "Weights",
    "alpagym_runs": "AlpaGym runs",
    "alpasim_driver": "Weights",
    "autolabel_run": "Labels",
    "autolabel_tracks": "Tracks",
    "aux": "Aux",
    "checkpoint": "Checkpoint",
    "clip": "Clip",
    "dataset": "Dataset",
    "driver": "Weights",
    "labels": "Labels",
    "ncore": "Sequence",
    "onnx": "ONNX",
    "output": "Folder",
    # a library batch's input: one AlpaSim launch's results
    "results_summary": "Launch",
    "scene": "Scene",
    "scene_usdz": "Scene",
    "video": "Video",
}


# Tool names keep their own form in a kind's words (alpasim_patch: AlpaSim patch)
_TOOL_WORDS = {
    "alpasim": "AlpaSim",
    "alpagym": "AlpaGym",
    "nurec": "NuRec",
    "ncore": "NCore",
    "usdz": "USDZ",
    "wsm": "WSM",
}


def io_kind(name) -> str:
    """A run.json input or output name as a row's kind in words: the part before ':' or a path's first part."""
    base = re.split(r"[/.]", str(name or "").split(":", 1)[0], maxsplit=1)[0]
    if base in IO_NAME:
        return IO_NAME[base]
    words = base.replace("_", " ").replace("-", " ").split()
    said = " ".join(_TOOL_WORDS.get(w.lower(), w.lower() if i else w.capitalize()) for i, w in enumerate(words))
    return mask.one_line(said, 40) or "Data"


# Run folders whose words are not the folder's name (as js/run.js DIR_TITLE)
DIR_TITLE = {"cosmos3": "Cosmos 3", "flywheel-generate": "Flywheel variants"}


def step_name(d: str) -> str:
    """The step that writes runs/<d>/, else the folder in words, also for a folder of several stages: never another
    mode's step."""
    own = [step_word(k) for k in stages.STAGES if stages.runs_dir(k) == d]
    if len(own) == 1:
        return own[0]
    words = DIR_TITLE.get(d) or d.replace("-", " ").capitalize()
    return words if own else next((x["step"] for (_, dd), x in EXTRA_STEPS.items() if dd == d), None) or words


def io_ref(b: str, d: str, run_id: str, step: str | None = None) -> dict | None:
    """A run of a row ({b, dir, id, step}), only in the ID formats that the page opens."""
    if b not in prefixes.BUCKETS or not prefixes.DIR.fullmatch(d or "") or not prefixes.RUN_ID.fullmatch(run_id or ""):
        return None
    return {"b": b, "dir": d, "id": run_id, "step": step or step_name(d)}
