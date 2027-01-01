"""Launch requests shared by the CLI and the UI: the option rows (Click options, form fields), the rules text and the
requests for the runner. A row's env key is its parameter name, so only the options given are sent (R1). The
launchers own every default and check every value in their dry run: refuse here only what they silently ignore or
cannot read."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field

from pipeline_cli.core import hints, repo
from pipeline_cli.core.errors import BadKey

TEXT, ONOFF, FLAG, CHOICE, LIST, FILE, FILES, DIR = "text", "onoff", "flag", "choice", "list", "file", "files", "dir"
# A stage key that no option carries → the option and value that the launcher sets it from
DERIVED = {"CLIPS_BUCKET": ("LAKE", "1")}
# Stage keys that only the launcher sets (PRESET_FILES from --preset-file), so no option carries them
LAUNCHER_KEYS = ("PRESET_FILES",)


class Refused(BadKey):
    """A launch the CLI refuses before any process starts."""


@dataclass(frozen=True)
class Row:
    """One launch option. ONOFF: --x / --no-x send 1 / 0. FLAG: --x sends 1. LIST and FILES: repeatable,
    space-joined (a path with a blank is refused)."""

    env: str
    kind: str = TEXT
    help: str = ""
    choices: tuple[str, ...] = ()
    hidden: bool = False
    name: str = ""  # the flag when it is not --<env key>

    @property
    def flag(self) -> str:
        return self.name or "--" + self.env.lower().replace("_", "-")


@dataclass(frozen=True)
class Request:
    """argv in the repo root with options as its env. The plan adds DRY_RUN=1, --yes adds `start`. lake: REGION is
    the data-lake region. wait: the WAIT default; the CLI starts with WAIT=0 and follows the execution (lib.follow)."""

    argv: tuple[str, ...]
    options: dict[str, str]
    start: dict[str, str] = field(default_factory=dict)
    lake: bool = False
    wait: str | None = None


ORCH_VALUES = {"auto": "auto", "sfn": "1", "ec2": "0"}  # --orch → ORCH
LAUNCH_OPTIONS = (
    Row(
        "ORCH",
        CHOICE,
        "auto: Step Functions when PhysicalAiAutoOrchestration is deployed, else direct EC2; sfn: Step "
        "Functions only; ec2: direct EC2. Sends ORCH=auto / 1 / 0.",
        choices=tuple(ORCH_VALUES),
    ),
    Row("TYPES", LIST, "An instance type to try, in order (repeat). Sends TYPES, space-joined."),
    Row(
        "RESERVATION",
        TEXT,
        "A capacity reservation of the region (cr-…, an On-Demand Capacity Reservation or a Capacity Block for ML "
        "that you made): the run takes its type and AZ only, no Spot and no wait for capacity, on --backend ec2 and "
        "without --types; a reservation that cannot take the run refuses it. none: without one. Default: [global] "
        "gpu_reservation of pai.toml on --backend ec2 without --types (not the Transfer fan-out), else none. Sends "
        "RESERVATION.",
    ),
    Row(
        "WAIT",
        ONOFF,
        "--wait follows a Step Functions run to its end here. Without it the start returns, and its "
        "last line is the `runs watch` command. Direct EC2 (--orch ec2, or the fallback of --orch "
        "auto) follows its instance to the end either way, and --orch ec2 refuses --no-wait. Sends "
        "WAIT=1 / WAIT=0.",
    ),
    Row("FORCE", FLAG, "Launch while an instance of the same launch template runs (direct EC2). Sends FORCE=1."),
    Row(
        "RUN_TAG",
        TEXT,
        "The run's label: in its register record, and its RunLabel cost-allocation tag "
        "(direct EC2 and Step Functions); the RunId tag is the run ID. Sends RUN_TAG.",
    ),
    Row(
        "ALLOW_STALE_SCRIPTS",
        FLAG,
        "Launch although s3://<artifacts-bucket>/code/scripts/ differs from the checkout. Sends ALLOW_STALE_SCRIPTS=1.",
        hidden=True,
    ),
)
_DCGM = Row(
    "ALPASIM_DCGM_EXPORTER",
    FLAG,
    "NVIDIA's DCGM exporter beside the runner (--orch ec2 only). Sends ALPASIM_DCGM_EXPORTER=1.",
    hidden=True,
    name="--dcgm-exporter",
)
FANOUT_KEYS = ("CLIPS_PREFIX", "MAX_PARALLEL", "CLIPS_PER_INSTANCE", "MAX_CLIPS", "STAGGER_SEC", "OUT_DIR")
STAGE_OPTIONS: dict[str, tuple[Row, ...]] = {
    "alpasim": (_DCGM,),
    "alpagym": (
        _DCGM,
        Row(
            "SCENE_SPLIT",
            FILE,
            "A drive,set,scene CSV: refuse training scenes of its validation and "
            "gold sets. Sends SCENE_SPLIT=<absolute path>.",
        ),
    ),
    "curate": (
        Row(
            "DRIVE",
            TEXT,
            "Curate the drive's clips (its clips/source=…/drive_id=<DRIVE>/window=4s/) instead "
            "of --clips-prefix: give one of the two. Sends DRIVE.",
        ),
        Row(
            "LAKE", FLAG, "Read the clips from the data lake's clips/ ([storage] data_lake_read = true). Sends LAKE=1."
        ),
    ),
    "transfer": (
        Row(
            "CLIPS_PREFIX",
            TEXT,
            "Fan out over every .mp4 under this prefix, one direct EC2 instance per group. Sends CLIPS_PREFIX.",
        ),
        Row("MAX_PARALLEL", TEXT, "Fan-out: instances at once. Sends MAX_PARALLEL."),
        Row("CLIPS_PER_INSTANCE", TEXT, "Fan-out: clips per instance. Sends CLIPS_PER_INSTANCE."),
        Row("MAX_CLIPS", TEXT, "Fan-out: refuse more clips than this. Sends MAX_CLIPS."),
        Row("STAGGER_SEC", TEXT, "Fan-out: seconds between launches. Sends STAGGER_SEC."),
        Row("OUT_DIR", DIR, "Fan-out: the local folder for its logs and summary. Sends OUT_DIR=<absolute path>."),
        Row(
            "PRESET_FILE",
            FILES,
            "A preset of your own, a <name>.json file (repeat it), run with the presets of --preset. The plan "
            "checks it and prints its spec; the start puts it into the run's folder (presets/<name>.json) and the "
            "runner takes it there by its sha256. Its name is no shared preset's. Single view, Cosmos (Transfer 2.5) "
            "only (not --model cosmos3 or --clips-prefix). Sends PRESET_FILE=<absolute paths>.",
        ),
    ),
}
# Launches outside STAGES
_PICK = {r.env: r for r in LAUNCH_OPTIONS}
EXTRA = {
    "caption": {
        "step": "Clip captions",
        "about": (
            "Stage 3b: Cosmos Reason captions every camera of the first clip windows of one drive (DRIVE: its "
            "clips.json in the data lake; [stages.captions] windows, 8 by default, or MAX_CLIPS; 0: every window) "
            "into <camera>.captions.json beside each clip, as one GPU Batch job of the pai-auto-caption state "
            "machine (on-demand, then Spot, then the capacity rounds), the machine that each new clips.json starts "
            "too. The job stores the captions chunk by chunk and skips a clip whose stored caption is of the pinned "
            "model and prompt, so a run again continues where the last one stopped (FORCE captions every clip "
            "again). The plan estimates the hours against the job limit ([stages.captions] timeout_hours). With "
            "[stages.captions] tags the job also writes each clip's search tags (<camera>.tags.json) with the same "
            "model from its caption; the plan names the writer of the tags that is deployed. With TAGS_ONLY the job "
            "writes only the tags again, from the stored captions."
        ),
        "backends": ["batch"],
        "rows": (
            Row(
                "DRIVE",
                TEXT,
                "The drive whose clips.json to caption (its clips/source=…/drive_id=<DRIVE>/"
                "window=4s/ in the data lake). Sends DRIVE.",
            ),
            Row(
                "MAX_CLIPS",
                TEXT,
                "Caption the first N windows of the drive, 0 every window (default: [stages.captions] windows, 8). "
                "Sends MAX_CLIPS=N.",
            ),
            Row(
                "FORCE",
                FLAG,
                "Caption every planned clip again, also one whose stored caption is of the pinned model and prompt "
                "(without it the job keeps those). Not with --tags-only. Sends FORCE=1.",
            ),
            Row(
                "TAGS_ONLY",
                FLAG,
                "Write only the search tags again, from the stored captions that count: the videos are not "
                "captioned again and the captions stay (after a change of [stages.search] tags_extension). Needs "
                "[stages.captions] tags. Sends TAGS_ONLY=1.",
            ),
            Row(
                "WAIT",
                ONOFF,
                "--wait follows the run to its end here. Without it the start returns, and its "
                "last line is the `runs watch` command. Sends WAIT=1 / WAIT=0.",
            ),
            _PICK["RUN_TAG"],
        ),
    },
    # bin/launch-alpamayo.sh owns the instance types of each version
    "alpamayo-bench": {
        "step": "Alpamayo benchmark",
        "about": (
            "One Alpamayo benchmark on the Alpamayo launch template, on Spot. "
            "ALPAMAYO_VERSION picks the bench (its AlpamayoVersion launch tag; without it, "
            "code/config/alpamayo_job.env). Stage 7: 1, 1.5 and 2sft are SFT benches, 2 the 2 Super cost bench, "
            "2edgesft the Alpamayo 2 Edge SFT recipe on one node with ALPAMAYO_GPUS GPUs, on PhysicalAI-AV or on "
            "the recipe data of data samples --format recipe (ALPAMAYO_RECIPE). Stage 8 Validation: "
            "2edge, the Alpamayo 2 Edge open-loop bench on one GPU, on the PhysicalAI-AV events or an operator "
            "sample set (ALPAMAYO_SAMPLES), with the weights of nvidia/Alpamayo2-Edge or a 2edgesft checkpoint "
            "(ALPAMAYO_CHECKPOINT_RUN), with the AlpaJudge scores of its reasoning texts by the word judge "
            "(docs/design/alpamayo2-edge.md). Each start is a new run with its own run ID (RUN_ID=) and folder "
            "runs/stage=<bench>/dt=<dt>/run_id=<run-id>/."
        ),
        "backends": ["ec2"],
        "rows": (
            Row(
                "ALPAMAYO_VERSION",
                CHOICE,
                "The bench: its AlpamayoVersion launch tag. Sends ALPAMAYO_VERSION.",
                choices=("1", "1.5", "2", "2sft", "2edge", "2edgesft"),
            ),
            Row(
                "ALPAMAYO_ARGS",
                TEXT,
                "The bench's words, the first one its tag, the run's label (its "
                "AlpamayoArgs launch tag; for 1 and 1.5: '<tag> [z2off]'; "
                "for 2edge: '<tag> [any-gpu] [no-video] "
                "[judge]'; for 2edgesft: '<tag> [steps]'). Sends ALPAMAYO_ARGS.",
            ),
            Row(
                "ALPAMAYO_SAMPLES",
                TEXT,
                "2edge: an operator sample set instead of the PhysicalAI-AV events, "
                "s3://<artifacts-bucket>/datasets/alpamayo2edge/samples/<name>/<sha256>/ "
                "(data upload-samples or data sync-samples prints it; its "
                "AlpamayoSamples launch tag). "
                "Sends ALPAMAYO_SAMPLES.",
                name="--samples",
            ),
            Row(
                "ALPAMAYO_CHECKPOINT_RUN",
                TEXT,
                "2edge: run the fine-tuned model of a 2edgesft run (its last "
                "model/checkpoint-<N>/; its AlpamayoCheckpoint launch tag) in place of "
                "the weights of nvidia/Alpamayo2-Edge: the run's ID (its RUN_ID= line). "
                "Sends ALPAMAYO_CHECKPOINT_RUN.",
                name="--checkpoint-run",
            ),
            Row(
                "ALPAMAYO_RECIPE",
                TEXT,
                "2edgesft: train the recipe's sft_joint_tartan on the recipe data of "
                "data samples --format recipe --name <name> (every ncore/…/recipe/<name>/ "
                "folder of the artifacts bucket), then evaluate the base model and each "
                "checkpoint; needs --recipe-val-day. Without steps in --alpamayo-args, "
                "the recipe's full training. Sends ALPAMAYO_RECIPE.",
                name="--recipe",
            ),
            Row(
                "ALPAMAYO_RECIPE_VAL",
                TEXT,
                "With --recipe: the UTC days whose recordings are val, YYYY-MM-DD[,…] "
                "(train and val at least 24 h apart). Sends ALPAMAYO_RECIPE_VAL.",
                name="--recipe-val-day",
            ),
            Row(
                "ALPAMAYO_FULL",
                ONOFF,
                "2edgesft: the recipe's full training on its own PhysicalAI-AV clips (six cameras, 8 GPUs), then "
                "the evaluation of the base model and each checkpoint, and the model files of the last one; not "
                "with --recipe. Without steps in --alpamayo-args, 3 epochs. Sends ALPAMAYO_FULL=1 / ALPAMAYO_FULL=0.",
                name="--full-recipe",
            ),
            Row(
                "ALPAMAYO_GPUS",
                CHOICE,
                "2edgesft only: its GPU count (its AlpamayoGpus launch tag) [default: "
                "8, the recipe's]; 4 and 1 are tries. Sends ALPAMAYO_GPUS.",
                choices=("1", "4", "8"),
            ),
            Row(
                "ALPAMAYO_SAVE_STEPS",
                TEXT,
                "The SFT benches 1, 1.5, 2sft and 2edgesft: save a checkpoint every "
                "N steps (its AlpamayoSaveSteps launch tag), so that a later start "
                "with --resume-from <this run> continues after a Spot interruption "
                "(docs/design/spot-resume.md). Sends ALPAMAYO_SAVE_STEPS.",
            ),
            Row(
                "RESUME_FROM",
                TEXT,
                "With --alpamayo-save-steps: an earlier run of the same bench that Spot "
                "interrupted, whose saved state this run continues (its AlpamayoResumeFrom "
                "launch tag): its run ID, <stage>/<run-id>, its run folder or its s3:// URI "
                "(RUN_URI=). Sends RESUME_FROM=<run ID>.",
            ),
            Row(
                "TYPES",
                LIST,
                "An instance type to try, in order (repeat); 2edge takes only the types with "
                "one GPU, 2edgesft only the types with ALPAMAYO_GPUS GPUs. A type that is not "
                "tested is a test run: the plan reads its GPU count from EC2 and warns. Sends "
                "TYPES, space-joined.",
            ),
            Row(
                "RUN_TAG",
                TEXT,
                "The run's label (its register record and its RunLabel cost-allocation tag) "
                "[default: the tag of --alpamayo-args]; the RunId tag is the run ID. Sends "
                "RUN_TAG.",
            ),
        ),
    },
}
# Each bench's run folder family (bin/launch-alpamayo.sh BENCHES, stacks/layout.py OTHER_ARTIFACTS_STAGES)
ALPAMAYO_STAGES = {
    "1": "alpamayo1",
    "1.5": "alpamayo15",
    "2": "alpamayo2super",
    "2sft": "alpamayo2super",
    "2edge": "alpamayo2edge",
    "2edgesft": "alpamayo2edgesft",
}
# `launch presets`, offline
PRESET_LISTS = {
    "transfer": ("scripts/transfer_spec.py", "list", "scripts/transfer_presets"),
    "cosmos3": ("scripts/cosmos3/plan.py", "list", "scripts/cosmos3_presets", "scripts/cosmos3_presets/auto"),
}
_ALTERNATION = re.compile(r"[A-Za-z0-9_-]+(\|[A-Za-z0-9_-]+)+")


def env_row(key: str) -> Row:
    """The option of one STAGES env key, from its FORMATS, LOOKUP and RUN_REFS entries."""
    st = repo.stages()
    fmt = st.FORMATS.get(key, "")
    look = st.LOOKUP.get(key, "") or (f"run:{st.RUN_REFS[key]}" if key in st.RUN_REFS else "")
    if look.startswith("run"):
        run = "a run of this stage" if look == "run" else f"a {look.removeprefix('run:')} run"
        return Row(
            key,
            TEXT,
            f"{run[0].upper()}{run[1:]}: its run ID, <stage>/<run-id>, its run folder or its s3:// "
            f"URI (RUN_URI=). Sends {key}=<run ID>.",
        )
    if fmt == "[01]":
        return Row(key, ONOFF, f"Sends {key}=1 / {key}=0.")
    if _ALTERNATION.fullmatch(fmt):
        return Row(key, CHOICE, f"Sends {key}.", choices=tuple(fmt.split("|")))
    if key in st.LOOKUP_LISTS:
        return Row(key, LIST, f"Sends {key}, the values space-joined (repeat the option).")
    return Row(key, TEXT, f"Sends {key}" + (f" ({fmt})." if fmt and len(fmt) <= 40 else "."))


# AlpaGym trains on NVIDIA scenes: the improve plan refuses this pipeline's NuRec scenes (bin/lib/alpagym.sh)
_IMPROVE_ONE_SCENE = (
    "The plan refuses it: AlpaGym trains on NVIDIA scenes, not on a scene that the loop reconstructs (give "
    "--mine-run or --search-run)."
)
_IMPROVE_NUREC_CHILD = "The loop on NVIDIA scenes (--mine-run, --search-run) has no NuRec child: the plan refuses it."
IMPROVE_HELP = {
    "CLIP_ID": f"{_IMPROVE_ONE_SCENE} Sends CLIP_ID.",
    "DATASET_S3": f"{_IMPROVE_ONE_SCENE} Sends DATASET_S3.",
    "NUREC_RUN": "A nurec run: its run ID, <stage>/<run-id>, its run folder or its s3:// URI (RUN_URI=). The plan "
    "refuses a scene of this pipeline's NuRec: AlpaGym trains on NVIDIA scenes (give --mine-run or --search-run). "
    "Sends NUREC_RUN=<run ID>.",
    "CAMERAS": f"{_IMPROVE_NUREC_CHILD} Sends CAMERAS.",
    "EPOCHS": f"{_IMPROVE_NUREC_CHILD} Sends EPOCHS.",
    "NUREC_BACKEND": f"{_IMPROVE_NUREC_CHILD} Sends NUREC_BACKEND.",
    "MINE_RUN": "Train on the kept scenes of the newest review of this flywheel-mine run, which must be complete "
    "(flywheel review): NVIDIA scenes, reconstructed already (no NuRec child). The plan refuses a scene of this "
    "pipeline's NuRec. Sends MINE_RUN.",
    "STEPS": "AlpaGym's training steps (cosmos.train.max_num_steps). Without it the experiment's own count trains: "
    "the default experiment is AlpaGym's smoke test of the flow, and the plan warns. Sends STEPS.",
    "EXPERIMENT": "AlpaGym's experiment (default: the runner's, a smoke test of the flow; the plan names it). "
    "Sends EXPERIMENT.",
    "SEARCH_RUN": "Train on the scenes that the split (--scene-split, or the split of --eval-library) lists in its "
    "train set under the drive of each hit of this saved search. Sends SEARCH_RUN.",
    "REWARD_FILE": "AlpaGym's reward as your terms file, s3://<artifacts-bucket>/datasets/….yaml (metric terms of the "
    "metric contract, distance_to_gt), with --reward-file-sha256. Sends REWARD_FILE.",
    "REWARD_FILE_SHA256": "The sha256 of the --reward-file bytes (sha256sum FILE). Sends REWARD_FILE_SHA256.",
    "ALPAGYM_OVERRIDES": "AlpaGym Hydra keys, key=value comma-separated: cosmos.train.train_policy.kl_beta, "
    "cosmos.train.optm_lr, cosmos.rollout.n_generation only. Sends ALPAGYM_OVERRIDES.",
    "CPU_DECODE": "Both AlpaSim runs decode the camera images on the CPU (recommended for several scenes). "
    "Sends CPU_DECODE=1.",
}
IMPROVE_REF_DIRS = {"MINE_RUN": "flywheel-mine", "SEARCH_RUN": "search-query"}


def improve_rows() -> list[Row]:
    """The options of `pipeline improve`: stages.IMPROVE_KEYS upper-cased."""
    st = repo.stages()
    rows, refs = [], run_ref_dirs(None)
    for key in st.IMPROVE_KEYS:
        k = key.upper()
        if st.FORMATS.get(k) == "[01]":
            rows.append(Row(k, FLAG, IMPROVE_HELP.get(k, f"Sends {k}=1.")))
            continue
        backends = tuple(st.STAGES[key.removesuffix("_backend")]["backends"]) if key.endswith("_backend") else ()
        words = tuple(st.FORMATS[k].split("|")) if _ALTERNATION.fullmatch(st.FORMATS.get(k, "")) else ()
        choices = backends or words
        rows.append(
            env_row(k)
            if k in refs and k not in IMPROVE_HELP
            else Row(k, CHOICE if choices else TEXT, IMPROVE_HELP.get(k, f"Sends {k}."), choices=choices)
        )
    return rows


def run_ref_dirs(stage: str | None) -> dict[str, str]:
    """The keys that name a run -> its run folder family. A LOOKUP key of "run" (RESUME_FROM) names a run of `stage`."""
    st = repo.stages()
    return {
        **{
            k: st.runs_dir(stage if v == "run" else v.removeprefix("run:"))
            for k, v in st.LOOKUP.items()
            if v.startswith("run:") or (v == "run" and stage)
        },
        **st.RUN_REFS,
    }


def run_refs(options: dict, dirs: dict[str, str]) -> dict:
    """options with each run reference of `dirs` as the bare run ID: the deployed Lambda and runners know only that
    ID. Refused: a run of another stage, or text that names no run."""
    out = dict(options)
    for key, d in dirs.items():
        value = out.get(key)
        if not isinstance(value, str) or not value:
            continue
        try:
            out[key] = repo.layout().parse_run_ref(value, d)[1]
        except ValueError as e:
            raise Refused(f"{Row(key).flag}: {e}") from None
    return out


def words(rows: list[Row], options: dict[str, str]) -> list[str]:
    """The options that send these values, for a command to copy. KeyError for a key that no row carries."""
    by = {r.env: r for r in rows}
    out: list[str] = []
    for key, value in options.items():
        if key in LAUNCHER_KEYS:
            continue
        key, value = DERIVED.get(key, (key, value))
        r = by[key]
        if r.kind == ONOFF:
            out.append(r.flag if value == "1" else "--no-" + r.flag[2:])
        elif r.kind == FLAG:
            out.append(r.flag)
        elif r.kind in (LIST, FILES):
            for item in value.split():
                out += [r.flag, item]
        else:
            out += [r.flag, value]
    return out


def rows_of(name: str) -> list[Row]:
    """The options of `launch <name>`."""
    return list(EXTRA[name]["rows"]) if name in EXTRA else stage_rows(name)


def model_row() -> Row:
    """`launch transfer --model`. The launcher runs the model's stage, so --model cosmos3 is
    `launch cosmos3-transfer`."""
    st = repo.stages()
    return Row(
        "TRANSFER_MODEL",
        CHOICE,
        f"The Stage 5 model [default: {st.DEFAULT_TRANSFER_MODEL}]: cosmos3 runs the "
        "cosmos3-transfer stage (as launch cosmos3-transfer). Sends TRANSFER_MODEL.",
        choices=tuple(st.TRANSFER_MODELS),
        name="--model",
    )


# The plan refuses a name that is no preset of scripts/transfer_presets/ nor of a --preset-file (unknown_presets)
TRANSFER_PRESET = Row(
    "PRESET",
    TEXT,
    "Presets, comma-separated, such as real2real_rain,real2real_snow (`launch presets transfer` lists them). "
    "Sends PRESET.",
)


def stage_rows(stage: str) -> list[Row]:
    """Every option of `launch <stage>`. A key added to STAGES[stage]["env"] becomes an option with no CLI edit."""
    spec = repo.stages().STAGES[stage]
    rows = [env_row(k) for k in spec["env"] if k not in DERIVED and k not in LAUNCHER_KEYS]
    if len(spec["backends"]) > 1:
        rows.append(
            Row("BACKEND", CHOICE, "Where the Step Functions run goes. Sends BACKEND.", choices=tuple(spec["backends"]))
        )
    if stage == "transfer":
        rows = [TRANSFER_PRESET if r.env == "PRESET" else r for r in rows] + [model_row()]
    return [*rows, *STAGE_OPTIONS.get(stage, ()), *LAUNCH_OPTIONS]


_KEY = re.compile(r"\b([A-Z][A-Z0-9_]+)(?:=([A-Za-z0-9_.-]+))?\b")


def flag_text(text: str, rows: list[Row]) -> str:
    """stages.py text with the env keys of `rows` as flags: INPUT=ncore → --input ncore, RESUME=0 → --no-resume."""
    by = {r.env: r for r in rows}

    def sub(m: re.Match) -> str:
        r, value = by.get(m.group(1)), m.group(2)
        if r is None:
            return m.group(0)
        if value is None:
            return r.flag
        if (r.kind == ONOFF and value in ("0", "1")) or (r.kind == FLAG and value == "1"):
            return r.flag if value == "1" else "--no-" + r.flag[2:]
        return f"{r.flag} {value}"

    return _KEY.sub(sub, text)


def _item(item, sep: str) -> str:
    return sep.join(item) if isinstance(item, list) else item


def rules(stage: str) -> list[str]:
    """STAGES[stage]'s rules with flag names. The launcher's dry run checks them after it fills its defaults."""
    spec = repo.stages().STAGES[stage]
    why = spec.get("why", {})
    out = [f"{k} is required" for k in spec["required"]]
    out += [
        why.get(_item(g[0], " / ")) or "exactly one of " + ", ".join(_item(i, " or ") for i in g)
        for g in spec.get("one_of", [])
    ]
    out += [
        why.get(_item(g[0], " / ")) or "at most one of " + ", ".join(_item(i, " or ") for i in g)
        for g in spec.get("excludes", [])
    ]
    needs: dict[str, list[str]] = {}  # keys with the same need share one line, as in stages.rule_errors
    for k, items in spec.get("needs", {}).items():
        if k in why:
            out.append(why[k])
        else:
            needs.setdefault(" and ".join(_item(i, " or ") for i in items), []).append(k)
    out += [f"{', '.join(keys)} {'needs' if len(keys) == 1 else 'need'} {req}" for req, keys in needs.items()]
    rows = stage_rows(stage)
    return list(dict.fromkeys(flag_text(t, rows) for t in out))  # two needs can share one why


def catalogue() -> list[dict]:
    """`launch list`: every launch command from STAGES and EXTRA."""
    specs = {**repo.stages().STAGES, **EXTRA}
    return [
        {
            "command": name,
            "step": s["step"],
            "backends": list(s["backends"]),
            "about": flag_text(s["about"], rows_of(name)),
        }
        for name, s in specs.items()
    ]


def guard_info(stage: str) -> dict | None:
    """The billing guard of a stage in this deployment, or None while pai.toml or a guard value is wrong (the dry run
    stops on it)."""
    cfg, st = repo.config(), repo.stages()
    try:
        row = next(r for r in cfg.rows() if r["context"] == st.guard_key(stage))
        minutes = st.guards(cfg.effective())[stage]
    except (cfg.ConfigError, st.InvalidInput):
        return None
    return {
        "minutes": minutes,
        "default": st.default_guard(stage),
        "source": row["source"],
        "setting": f"[{row['section']}] {row['key']}",
    }


def guard_note(stage: str) -> str | None:
    """The plan's billing guard line."""
    g = guard_info(stage)
    if g is None:
        return None
    what = (
        " for one sample (each further sample, preset and option adds its minutes)"
        if stage in ("transfer", "transfer-mv")
        else ""
    )
    src = (
        f"the default; {g['setting']} of pai.toml changes it"
        if g["source"] == "default"
        else f"{g['source']} {g['setting']}; the default is {g['default']}"
    )
    # scripts/run_nurec.sh extends its guard by these minutes
    more = (
        f". The runner adds {repo.stages().NUREC_QUALITY_MIN} min for the quality phase, and --instant-nurec and "
        "--harvest add their minutes"
        if stage == "nurec"
        else ""
    )
    return (
        f"billing guard: {g['minutes']} min{what} ({src}){more}. Step Functions and Batch use the guard of their "
        "last deploy"
    )


def ncore_out_note(stage: str, given: dict) -> str | None:
    """The plan's line on the frame rate of --ncore-out (scripts/transfer_ncore/ncore_from_mp4.py keep_slots)."""
    if stage not in ("transfer", "cosmos3-transfer") or given.get("NCORE_OUT") != "1":
        return None
    fps = repo.load("scripts/transfer_ncore/ncore_plan.py").SV_FPS
    return (
        f"frame rate: --ncore-out resamples the camera to the fixed {fps} fps timeline of Cosmos. Where the "
        "camera is slower or has a gap, a recorded frame fills two or more slots; the NCore sequence keeps one "
        "generated frame for each recorded frame, at its exposure times, and drops the repeats (no interpolation, "
        "no made-up time). The run log and checks.json frame_rate give the rates and the counts"
    )


# (what, pin name) for the plan lines (pins/pins.toml)
OMNIDREAMS_PINS = (
    ("FlashDreams", "FLASHDREAMS_GRPC_REF"),
    ("nvidia/omni-dreams-models", "OMNIDREAMS_HF_REV"),
    ("lightx2v/Autoencoders", "LIGHTX2V_HF_REV"),
    ("nvidia/Cosmos-Reason1-7B", "T25_REASON1_REV"),  # the text encoder: the revision that FlashDreams names
)
# The two commits that AlpaSim's Dockerfile names, the checkpoint and two auxiliary models of its cosmos-framework
SIM_AUTO_PINS = (
    ("FlashDreams", "SIM_AUTO_FLASHDREAMS_REF"),
    ("cosmos-framework", "SIM_AUTO_COSMOS_FRAMEWORK_REF"),
    ("nvidia/Cosmos3-Nano-Sim-Auto", "SIM_AUTO_HF_REV"),
    ("Qwen/Qwen3-VL-8B-Instruct", "QWEN3_VL_REV"),  # tokenizer files only
    ("Wan-AI/Wan2.2-TI2V-5B", "WAN_VAE_REV"),  # Wan2.2_VAE.pth only
)
GUARDRAIL_PINS = (
    ("cosmos-framework", "COSMOS_FRAMEWORK_REF"),
    ("nvidia/Cosmos-Guardrail1", "GUARDRAIL1_REV"),
    ("Qwen/Qwen3Guard-Gen-0.6B", "QWEN3GUARD_REV"),
)


ALPAMAYO_DRIVERS = re.compile(r"alpamayo1|alpamayo1_5|alpamayo1_5_\w+|alpamayo2")  # run_alpasim.sh driver_decode_args
SEVERAL_ROLLOUTS = re.compile(r"n_rollouts=([2-9]|[1-9][0-9])")


def decode_note(stage: str, given: dict) -> list[str]:
    """The plan's --cpu-decode advice for a built-in Alpamayo driver that serves several rollouts at once
    (docs/nurec-alpasim-extras.md)."""
    wiz = given.get("WIZ_EXTRA", "")
    if (
        stage != "alpasim"
        or not ALPAMAYO_DRIVERS.fullmatch(given.get("DRIVER", ""))
        or given.get("DRIVER_PLUGIN")
        or given.get("CPU_DECODE") == "1"
        or "image_decode_device" in wiz
    ):
        return []
    if "," in given.get("SCENE_IDS", "") or given.get("SUITE") or SEVERAL_ROLLOUTS.search(wiz):
        return ["recommended: --cpu-decode (the driver serves several rollouts at once; docs/nurec-alpasim-extras.md)"]
    return []


def logged_start_note(stage: str, given: dict) -> list[str]:
    """The start that the runner takes for `launch alpasim --ego logged` with a driver that needs ego history and no
    start (scripts/log_replay.sh log_replay_start)."""
    st = repo.stages()
    driver = given.get("DRIVER", "")
    if stage != "alpasim" or given.get("EGO") != "logged" or driver not in st.LOGGED_HISTORY_DRIVERS:
        return []
    key = "START_OFFSET_US" if st.own_scene(given) else "SCENE_START_US"
    if given.get(key, "0") != "0":
        return []
    return [
        f"start: {key}={st.LOGGED_HISTORY_US} (the rollout starts {st.LOGGED_HISTORY_US} us after the recording's "
        f"first pose, so that DRIVER={driver} gets 1.5 s of recorded ego poses before its first plan; run.json "
        f"params.{key.lower()})"
    ]


def renderer_notes(stage: str, given: dict) -> list[str]:
    """The plan's lines of `launch alpasim --renderer omnidreams|sim-auto` (sim-auto: D36-D45): what the launch gets,
    its defaults, pins and licence notes. A driver plugin adds its camera check (D32). The launcher's dry run checks
    the values (docs/design/generative-simulation.md)."""
    st = repo.stages()
    chosen = given.get("RENDERER")
    if stage == "alpasim" and given.get("TRANSFER_AUTO_RUN"):
        try:  # validate_params gives a route b its default renderer
            given = run_refs(given, run_ref_dirs(stage))
            env = {k: v for k, v in given.items() if k in st.STAGES[stage]["env"]}
            given = {**given, "RENDERER": st.validate_params(stage, env)["RENDERER"]}
        except (Refused, st.InvalidInput, KeyError):
            return []  # the dry run refuses them
    if stage != "alpasim" or given.get("RENDERER") not in st.WORLD_MODEL_RENDERERS:
        return []
    pins = repo.load("stacks/pins.py").env()

    def named(rows) -> str:
        return ", ".join(
            f"{what}@{pins['PIN_' + key][:12]}" if pins.get("PIN_" + key) else f"{what} (no {key} in pins/)"
            for what, key in rows
        )

    def value(key: str, default: str, why: str = "") -> str:
        return given.get(key) or f"{default} (the default{why})"

    driver = given.get("DRIVER") or st.OMNIDREAMS_DRIVER
    sim = given["RENDERER"] == "sim-auto"
    plugin = bool(given.get("DRIVER_PLUGIN")) and not sim  # the dry run refuses a plugin with sim-auto
    route_b = given.get("TRANSFER_AUTO_RUN")
    own = given.get("NUREC_RUN") or given.get("SCENE_USDZ") or route_b
    if own:  # converted on the instance (D27-D31, D33, D44)
        frame_w, frame_h = st.SIM_AUTO_FRAME if sim else st.OMNIDREAMS_FRAME
        scenes = f"a scene from your drives ({own}), converted on the instance before the clone"
        if route_b:  # built on the instance, then converted as a scene of your own (D49)
            scenes = (
                f"the scene of Cosmos 3 (Nano Transfer-Auto) run {route_b} (route b: the front-wide video of its first "
                "preset, the camera and frame times of its WSM run, the Ego, actors and map of its preview run), built "
                "on the instance before the clone in a few minutes at the instance's rate, then converted as a scene "
                "from your drives"
            )
        camera = (
            f"{given.get('FRONT_CAMERA') or st.OMNIDREAMS_CAMERA} of the scene as the model's one view: an FTheta "
            f"camera is scaled, another model is fitted to FTheta (its error, between the FTheta camera that AlpaSim "
            f"gives the driver and its frames, in run.json; a warning above "
            f"{st.OMNIDREAMS_FIT_LIMIT_PX:g} px), letterboxed to the model's {frame_w}x{frame_h}. Only the model "
            "sees that camera: the guardrail proxy re-projects each frame, after the face blur, to the scene camera's "
            "own model and size for AlpaSim, the driver and the videos"
        )
        default_us = repo.load("scripts/map_check.py").OWN_SCENE_START_OFFSET_US  # own_scene.sh's default
        start = (
            f"{given['START_OFFSET_US']} us after the first rig pose"
            if given.get("START_OFFSET_US")
            else f"{default_us} us after the first rig pose when the scene's time starts at 0, else its first rig pose "
            "(the default of a scene from your drives)"
        )
        if route_b:  # route_b_scene.py (D49)
            start = (
                f"{given['START_OFFSET_US']} us after the scene's start, which is {default_us} us before the first "
                "frame of the Cosmos 3 (Nano Transfer-Auto) video opens (or the scenario's start when the video starts "
                "earlier)"
                if given.get("START_OFFSET_US")
                else f"the first frame of the Cosmos 3 (Nano Transfer-Auto) video (the default): the scene starts "
                f"{default_us} us before that frame opens, or at the scenario's start when the video starts earlier"
            )
        map_line = (
            "the map.xodr of its preview run: road boundaries and lane lines for the model, the same map for AlpaSim"
            if route_b
            else f"{given['SCENE_MAP']}: road boundaries and lane lines for the model, map.xodr for AlpaSim"
            if given.get("SCENE_MAP")
            else "the scene's own map (map.xodr or clipgt/), else a stand-in map: one lane along the recorded path, "
            "written on the instance (D45); the off-road and wrong-lane scores measure that lane, not a road"
            if sim
            else "the scene's own map (map.xodr or clipgt/), else none: then the model gets no road or lane "
            "conditioning (a warning, not a refusal)"
        )
    elif given.get("SUITE"):
        scenes = f"the suite {given['SUITE']}"
        if "scenes.limit_to_first_n" not in given.get("WIZ_EXTRA", ""):
            # hundreds of scenes: the billing guard ends long before them
            scenes += (
                " (a whole suite does not fit one launch: WIZ_EXTRA=scenes.limit_to_first_n=<n> runs its first n "
                "scenes)"
            )
    else:
        scenes = value(
            "SCENE_IDS",
            st.OMNIDREAMS_SCENE,
            ": the scene of AlpaSim's managed_flashdreams preset, so that OmniDreams and Cosmos 3 (Nano Sim-Auto) run "
            "the same one"
            if sim
            else ": the scene of AlpaSim's managed_flashdreams preset",
        )
    base = pins.get("PIN_OMNIDREAMS_CUDA_BASE", "")
    # The runner's GPU rule (renderer_gpu_check) is the same for both renderers
    attention = given.get("ATTENTION") or "auto"
    default_types = " ".join(
        st.instance_types(stage, {"RENDERER": given["RENDERER"], "DRIVER": driver, "ATTENTION": attention})
    )
    if driver == st.OMNIDREAMS_OWN_GPU_DRIVER and not plugin:
        types = value("TYPES", default_types, f" for DRIVER={driver}")
        gpus = (
            f"DRIVER={driver} gets its own GPU ("
            + (
                "they cannot share one"
                if sim
                else "the renderer and Alpamayo (1.5) need 96 GB before the guardrail models"
            )
            + "): 2 GPUs of 80 GB or more give the driver GPU 1; one GPU, or GPUs under 80 GB, stop the run after the "
            f"start (drop TYPES for {default_types}, or run the default DRIVER={st.OMNIDREAMS_DRIVER})."
        )
    else:
        types = value("TYPES", default_types)
        gpus = (
            "One GPU of 90 GB or more holds the renderer and the driver, 2 GPUs of 80 GB or more give the "
            + ("renderer GPU 0 alone and the driver" if sim else "driver")
            + " GPU 1, and a smaller GPU stops the run after the start."
            + (
                " The runner cannot know a plugin's memory: on one GPU it warns (TYPES=g7e.12xlarge gives the plugin "
                "GPU 1)."
                if plugin
                else ""
            )
        )
    if sim:  # the attention of each type (D37)
        by: dict[str | None, list[str]] = {}
        listed = (given.get("TYPES") or default_types).split()
        for t in listed:
            by.setdefault(st.sim_auto_attention(attention, t), []).append(t)
        names = {
            "flex": "FlexAttention (the runner's copy of the released config)",
            "flash4": "FlashAttention-4 (the released config)",
            None: "no attention (the runner stops: give ATTENTION=auto or flex)",
        }
        gpus = (
            f"ATTENTION={attention}: " + "; ".join(f"{names[a]} on {' '.join(ts)}" for a, ts in by.items()) + ". "
            f"GPU 0 of another compute capability than {', '.join(st.SIM_AUTO_FLASH4_CAPS)} (H100, H200, B200) or "
            f"{', '.join(st.SIM_AUTO_FLEX_CAPS)} (the RTX PRO 6000 of g7e) stops the run after the start, before the "
            f"image build. {gpus}"
            + (
                " The p types have 8 GPUs each, in the cost class of p5.48xlarge."
                if any(t.startswith("p") for t in listed)
                else ""
            )
        )
    others = [d for d in st.OMNIDREAMS_DRIVERS if d != driver]
    driver_line = (
        f"driver     {driver}: a driver plugin (DRIVER_PLUGIN) beside the renderer; the runner's dry-run check stops it "
        f"before the wizard unless its config asks for exactly {st.OMNIDREAMS_CAMERA}, the one camera of the "
        "renderer. Its runs are no Policy evidence (library scenarios render with NuRec)"
        if plugin
        else f"driver     {value('DRIVER', driver)}; DRIVER={' or '.join(others)} "
        f"{'is the other choice' if len(others) == 1 else 'are the other choices'}"
    )
    # The renderer's set-up minutes, and an Alpamayo 2 Edge driver's (D35)
    extra = (
        st.guard_minutes(stage, {"RENDERER": given["RENDERER"], "DRIVER": driver})[1] - st.guard_minutes(stage, {})[1]
    )
    a2e = driver in st.A2E_DRIVERS and not plugin
    lines = [
        "renderer   sim-auto: Cosmos 3 (Nano Sim-Auto), through AlpaSim's cosmos3_sim_auto adapter in its video-model "
        "slot, makes the front-wide camera at 480p (12 frames of 30 Hz in each control tick of 399,996 us, the "
        "native cadence; seed 1 for every rollout)"
        + (" (the default with TRANSFER_AUTO_RUN)" if route_b and not chosen else "")
        if sim
        else f"renderer   omnidreams: the OmniDreams world model, through FlashDreams in AlpaSim's video-model slot, makes "
        f"the front-wide camera (pipeline config {pins.get('PIN_OMNIDREAMS_PIPELINE_CONFIG', '-')}, seed "
        f"{pins.get('PIN_OMNIDREAMS_SEED', '-')} for every rollout)",
        driver_line,
        f"scenes     {scenes}; SCENE_IDS or SUITE take NVIDIA scenes of {' or '.join(st.OMNIDREAMS_SUITES)}"
        + (
            ", NUREC_RUN or SCENE_USDZ a scene from your drives (no driver plugin: use OmniDreams for that)"
            if sim
            else ", NUREC_RUN or SCENE_USDZ a scene from your drives"
        )
        + ", TRANSFER_AUTO_RUN the scene of a route b scenario",
        *(
            [
                f"camera     {camera}",
                f"start      {start}: the converter cuts the scene there by AlpaSim's own rule, "
                + (
                    "and the model starts from the first frame of the video at or after it"
                    if route_b
                    else "so the model starts from the camera's frame at the rollout start"
                ),
                f"map        {map_line}",
            ]
            if own
            else []
        ),
        f"instance   {types}: the first with capacity starts. {gpus} The runner adds {extra} min to its billing guard "
        "for the image build and the downloads" + (" and the driver's venv and weights" if a2e else ""),
        f"backend    {value('BACKEND', 'ec2')}: Step Functions or direct EC2 (ORCH); Batch does not take this "
        "renderer (its jobs cannot keep their containers off IMDS)",
        f"guardrail  Cosmos Guardrail ({named(GUARDRAIL_PINS)}): the text guardrail checks the prompts of each "
        "session, and face blur runs on every generated frame before AlpaSim and the driver get it, fail closed. "
        "This repository runs it for every world-model renderer",
        f"pins       {named(SIM_AUTO_PINS if sim else OMNIDREAMS_PINS)}; the image is built on the instance from "
        f"{base.split('@')[0] or '-'} by digest, never pushed (run.json records the image and each model file with "
        "its sha256)",
        "note       Built on NVIDIA Cosmos; the weights of nvidia/Cosmos3-Nano-Sim-Auto are under OpenMDW-1.1. NuRec "
        "stays the renderer of validation scores, and the videos of PhysicalAI-AV scenes are confidential"
        if sim
        else "note       Built on NVIDIA Cosmos; the OmniDreams weights are not for deployment in a vehicle. NuRec stays "
        "the renderer of validation scores, and the videos of PhysicalAI-AV scenes are confidential",
    ]
    if given.get("KEEP_STEPS") == "1":  # taken, but the Policy export never reads these steps
        cli = repo.cli_name()
        lines.append(
            f"steps      KEEP_STEPS=1 keeps the generated frames in the run folder only: {cli} flywheel mine leaves "
            f"world-model launches out, so {cli} flywheel export policy never takes them"
        )
    if driver.startswith("alpamayo1_5") and not plugin:  # a warning, never a refusal
        tested = " ".join(st.DRIVER_TYPES.get(driver, []))
        lines.append(
            f"warning    DRIVER={driver} runs on its tested type, {tested}, with NuRec; this renderer runs it as a "
            f"test (the default is DRIVER={st.OMNIDREAMS_DRIVER})"
        )
    # renderer_gpu_check stops Alpamayo (1.5) on one GPU after the start: warn for the one-GPU types that this plan
    # knows
    one_gpu = set(st.OMNIDREAMS_TYPES) - set(st.OMNIDREAMS_ALPAMAYO_TYPES)
    if (
        driver == st.OMNIDREAMS_OWN_GPU_DRIVER
        and not plugin
        and (single := [t for t in given.get("TYPES", "").split() if t in one_gpu])
    ):
        lines.append(
            f"warning    {' '.join(single)}: one GPU, where DRIVER={driver} stops after the start; drop TYPES (for "
            f"{default_types}) or run the default DRIVER={st.OMNIDREAMS_DRIVER}"
        )
    out = [flag_text(x, stage_rows(stage)) for x in lines]
    # after flag_text: the prompt's words stay as the file has them
    out.insert(1, prompt_note(given))
    return out


def prompt_note(given: dict) -> str:
    """The plan's `prompt` line of a world-model renderer. A file that breaks the runner's rule gives the error also
    with WIZ_EXTRA: the runner reads the file in every case (generative-simulation.md D48)."""
    st = repo.stages()
    renderer = given["RENDERER"]
    path = f"scripts/{st.WORLD_MODEL_PROMPT_DIR}/{renderer}.txt"
    key, deploy = st.WORLD_MODEL_PROMPT_KEY, hints.cmd("infra deploy PhysicalAiAutoBase")
    tail = f"RENDERER={renderer}: the plan refuses text_prompt_negative"
    guard = "the Cosmos text guardrail checks it at each session"
    try:
        data = (repo.ROOT / path).read_bytes()
    except OSError:
        return f"prompt     {path} is missing: the launch stops (restore it, then {deploy})"
    if err := st.prompt_file_errors(renderer, data):
        return f"prompt     {err[0]} ({deploy})"
    if any(st.hydra_key(x) == key for x in st.wiz_extra_items(given.get("WIZ_EXTRA", ""))):
        return f"prompt     the --wiz-extra prompt replaces {path} for this run; {guard}. {tail}"
    text = data.decode("utf-8", "replace").rstrip("\r\n")
    shown = text if len(text) <= 60 else text[:60] + "…"
    return (
        f'prompt     {path}: "{shown}"; {guard}. Change it in that file, then {deploy}; '
        f"--wiz-extra '{key}=\"<text>\"' replaces it for one run. {tail}"
    )


def backend_refusal(stage: str, backend: str, params: dict[str, str]) -> str | None:
    """stages.validate_for for a batch or hyperpod launch: the dry run does not check it, the Lambda only after the
    start. A value that the launcher derives is unknown here: when the given values alone fail validate_params, the
    dry run decides."""
    if backend not in ("batch", "hyperpod"):
        return None
    st = repo.stages()
    try:
        st.validate_params(stage, params)
    except st.InvalidInput:
        return None
    try:
        st.validate_for(stage, backend, params)
    except st.InvalidInput as e:
        return str(e)
    return None


# Fan-out is direct EC2 with one clip list per instance: it would ignore these
_NOT_WITH_FANOUT = (
    ("CLIPS", None, "--clips"),
    ("INPUT", "ncore", "--input ncore"),
    ("BACKEND", "batch", "--backend batch"),
    ("ORCH", "1", "--orch sfn"),
    ("WAIT", "0", "--no-wait"),
)


def _transfer_spec():
    return repo.load("scripts/transfer_spec.py")


def preset_files(options: dict[str, str]) -> list[tuple[str, str, str, dict]]:
    """--preset-file of launch transfer, checked with the launchers' rules: [(name, sha256, path, preset)]. The CLI
    cannot read code/, so the launchers check that no deployed preset has the name."""
    paths = options.get("PRESET_FILE", "").split()
    if not paths:
        return []
    st, ts = repo.stages(), _transfer_spec()
    if options.get("TRANSFER_MODEL", st.DEFAULT_TRANSFER_MODEL) != st.DEFAULT_TRANSFER_MODEL:
        raise Refused(f"--preset-file: {st.TRANSFER25_ONLY['PRESET_FILE']}")
    try:
        taken = ts.normalize_presets(options["PRESET"]) if options.get("PRESET") else []
        files = ts.check_preset_files(paths, taken, str(repo.ROOT / "scripts/transfer_presets"), ts.odd_vocabulary())
    except ts.PresetError as e:
        raise Refused(f"--preset-file: {e}") from None
    return [(name, sha, path, json.loads(raw)) for (name, sha, raw), path in zip(files, paths)]


def unknown_presets(options: dict[str, str], files: list[str]) -> None:
    """--preset of launch transfer: each name is a preset of the checkout (PhysicalAiAutoBase deploys
    scripts/transfer_presets/) or of a --preset-file. The Lambda's Validate would refuse it only after the start."""
    if not options.get("PRESET"):
        return
    ts, folder = _transfer_spec(), repo.ROOT / "scripts/transfer_presets"
    try:
        names = ts.normalize_presets(options["PRESET"])
    except ts.PresetError as e:
        raise Refused(f"--preset: {e}") from None
    if unknown := [n for n in names if n not in files and not (folder / f"{n}.json").is_file()]:
        raise Refused(
            f"--preset: unknown preset {', '.join(unknown)} (`{repo.cli_name()} launch presets transfer` lists them)"
        )


def preset_file_notes(options: dict[str, str]) -> list[str]:
    """The plan's lines of --preset-file: each file and its spec as the runner builds it, with placeholders for each
    input's values (scripts/run_transfer.sh CONTROL_ARGS)."""
    ts, out = _transfer_spec(), []
    paths: dict[str, str] = {}
    mode = options.get("NCORE_CONTROL", "preset") if options.get("INPUT") == "ncore" else "preset"
    if mode != "preset":
        paths = {"depth": "<the LiDAR depth video of the input>"}
    elif options.get("SCENARIO_RUN") and (mode := options.get("SCENARIO_CONTROL", "both")) != "preset":
        paths = {k: f"<the scenario preview's front_{k}.mp4>" for k in ("depth", "seg")}
    prompt = options.get("PROMPT_TEXT") or (
        "<the scenario preview's description and look>" if options.get("SCENARIO_RUN") else None
    )
    for name, sha, path, preset in preset_files(options):
        out.append(f"preset-file {name}  sha256 {sha}  {path}")
        try:
            nums = [ts._parse_int(options.get(k)) for k in ("GUIDANCE", "SEED", "NUM_STEPS")]
            spec = ts.build_spec(preset, f"<clip>_{name}", "<the input video>", prompt, *nums)
            if paths:
                spec = ts.add_controls(spec, paths, "only" if mode in ("lidar", "preview") else "both")
        except ts.PresetError as e:
            out.append(f"  not resolved: {e}")
            continue
        out += ["  " + line for line in json.dumps(spec, indent=2).splitlines()]
    return out


CLIP_WINDOW_NOTES_MAX = 20


def clip_window_notes(options: dict[str, str]) -> list[str]:
    """The plan's lines on the scene of each --clips key (scripts/clip_window.py). A line is the nominal scene, as if
    every clip around it is there: the runner reads the sidecars, and run.json records the scene it ran. A clip whose
    window is SECONDS or longer runs whole: a scene never cuts a clip."""
    st = repo.stages()
    clips = options.get("CLIPS", "").split()
    if not clips or options.get("TRANSFER_MODEL", st.DEFAULT_TRANSFER_MODEL) != st.DEFAULT_TRANSFER_MODEL:
        return []
    raw = options.get("CLIPS_SECONDS") or str(st.TRANSFER_SECONDS)
    if not re.fullmatch(st.FORMATS["CLIPS_SECONDS"], raw):
        return []
    cw, seconds = repo.load("scripts/clip_window.py"), int(raw)
    src = "--clips-seconds" if options.get("CLIPS_SECONDS") else "the default; --clips-seconds 4-20 changes it"
    more = st.transfer_length_min(seconds)
    out = [
        f"scene      {seconds} s around each clip of the data lake ({src}), inside its drive: the runner reads the "
        "sidecars of the clips next to it, and run.json records each scene (clips_window)"
        + (f"; the billing guard adds {more} min per sample for its length" if more else "")
    ]
    for c in clips[:CLIP_WINDOW_NOTES_MAX]:
        uri = c if c.startswith("s3://") else f"s3://bucket/{c.lstrip('/')}"
        if cw.parse(uri):
            pl = cw.nominal(uri, seconds)
            out.append(f"  {c}: {cw.describe(pl) if pl else cw.as_is(uri, seconds)}")
        elif not c.endswith(".mp4"):
            out.append(f"  {c}: each clip of the data lake under it, {seconds} s around it")
        else:
            out.append(f"  {c}: as it is (not a clip of the data lake)")
    if len(clips) > CLIP_WINDOW_NOTES_MAX:
        out.append(f"  … and {len(clips) - CLIP_WINDOW_NOTES_MAX} more")
    return out


def reservation_of(options: dict[str, str], fanout: bool = False) -> str:
    """The capacity reservation of a launch, as bin/lib/launch.sh pai_reservation reads it. "" for none, also when
    pai.toml cannot be read (the launcher says why). The pai.toml default steps aside where the launchers drop it
    (pai_reservation_off)."""
    value = options.get("RESERVATION")
    if not value:
        if fanout or options.get("BACKEND", "ec2") != "ec2" or "TYPES" in options:
            return ""
        cfg = repo.config()
        try:
            value = cfg.effective().get("gpuReservation")
        except cfg.ConfigError:
            return ""
    return "" if value in (None, "", repo.stages().RESERVATION_NONE) else str(value)


def stage_request(stage: str, options: dict[str, str]) -> Request:
    """`launch <stage>`: bin/pipeline-run.sh stage <stage>, or the fan-out for transfer with --clips-prefix."""
    opts = run_refs(options, run_ref_dirs(stage))
    if given := [k for k in LAUNCHER_KEYS if k in opts]:
        raise Refused(f"{', '.join(given)}: only the launcher sets it (launch transfer --preset-file)")
    if "ORCH" in opts:
        opts["ORCH"] = ORCH_VALUES[opts["ORCH"]]
    if stage == "transfer" and "CLIPS_PREFIX" in opts:
        bad = [text for k, v, text in _NOT_WITH_FANOUT if k in opts and (v is None or opts[k] == v)]
        if bad:
            raise Refused("--clips-prefix fans out on direct EC2, which ignores " + ", ".join(bad))
        if "PRESET_FILE" in opts:
            raise Refused("--clips-prefix runs deployed presets only: --preset-file is for one launch (--clips …)")
        return Request(("bin/transfer-fanout.sh",), opts)
    if opts.get("ORCH") == "0" and opts.get("WAIT") == "0":
        raise Refused("--no-wait is for a Step Functions run: --orch ec2 follows its instance to the end")
    if stage == "transfer" and (knobs := [k for k in FANOUT_KEYS if k in opts]):
        raise Refused(", ".join(Row(k).flag for k in knobs) + ": fan-out options, they need --clips-prefix")
    if stage == "transfer":
        unknown_presets(opts, [name for name, *_ in preset_files(opts)])
    env_keys = repo.stages().STAGES[stage]["env"]
    why = backend_refusal(stage, opts.get("BACKEND", ""), {k: v for k, v in opts.items() if k in env_keys})
    if why:
        raise Refused(flag_text(why, stage_rows(stage)))
    return Request(("bin/pipeline-run.sh", "stage", stage), opts, wait="0")


def caption_request(options: dict[str, str]) -> Request:
    """`launch caption`: starts pai-auto-caption in the data-lake region."""
    return Request((sys.executable, "-I", "bin/lake_machine.py", "caption"), dict(options), lake=True, wait="0")


def embed_request(options: dict[str, str]) -> Request:
    """`search embed`: starts pai-auto-embed in the data-lake region."""
    return Request((sys.executable, "-I", "bin/lake_machine.py", "embed"), dict(options), lake=True, wait="0")


def alpamayo_bench_request(options: dict[str, str]) -> Request:
    """`launch alpamayo-bench`. --resume-from is a run of the bench's own stage, so it needs --alpamayo-version."""
    stage = ALPAMAYO_STAGES.get(options.get("ALPAMAYO_VERSION", ""))
    if options.get("RESUME_FROM") and stage is None:
        raise Refused("--resume-from: give --alpamayo-version, the bench whose run it continues")
    return Request(("bin/launch-alpamayo.sh",), run_refs(options, {"RESUME_FROM": stage} if stage else {}))


def improve_request(options: dict[str, str]) -> Request:
    """`pipeline improve`: bin/pipeline-run.sh improve checks the four children."""
    return Request(
        ("bin/pipeline-run.sh", "improve"), run_refs(options, {**run_ref_dirs(None), **IMPROVE_REF_DIRS}), wait="0"
    )


# `pipeline run` inputs, exactly one. The launcher reads --clip-id as CLIP and --dataset-s3 as SCENE (R4)
RUN_INPUTS = (
    ("CLIP_ID", "--clip-id"),
    ("DATASET_S3", "--dataset-s3"),
    ("CLIPS", "--clips"),
    ("CLIP_IDS", "--clip-ids"),
    ("SEARCH_RUN", "--search-run"),
)
RUN_RENAMED = {"CLIP_ID": "CLIP", "DATASET_S3": "SCENE"}
SEARCH_RUN_DIR = {"SEARCH_RUN": "search-query"}  # in the data lake


def pipeline_run_request(options: dict[str, str]) -> Request:
    """`pipeline run`: --yes sets CONFIRM=1 (a search's plan)."""
    options = dict(options)
    if (rid := options.pop("RESERVATION", None)) not in (None, "", repo.stages().RESERVATION_NONE):
        raise Refused(
            f"--reservation {rid}: pipeline run starts its jobs on GPU Batch, which takes no capacity reservation. "
            "Start each stage in it on its own: "
            + hints.cmd(["launch", "transfer"], clips="<clip>", reservation=rid)
            + ", "
            + hints.cmd(["launch", "nurec"], dataset_s3="<scene>", reservation=rid)
            + ", then "
            + hints.cmd(["launch", "alpasim"], nurec_run="<run-id>", reservation=rid)
        )
    if sum(1 for k, _ in RUN_INPUTS if options.get(k)) != 1:
        raise Refused("pass exactly one of " + ", ".join(f for _, f in RUN_INPUTS))
    env = {RUN_RENAMED.get(k, k): v for k, v in run_refs(options, SEARCH_RUN_DIR).items()}
    return Request(("bin/pipeline-run.sh", "run"), env, start={"CONFIRM": "1"}, wait="0")


def library_request(library: str, baseline: str | None, options: dict[str, str]) -> Request:
    """`pipeline library`: starts pai-auto-alpasim-library."""
    env = {**run_refs(options, {"REUSE": "alpasim-batch"}), "LIBRARY": library}
    if baseline:
        env.update(run_refs({"BASELINE": baseline}, {"BASELINE": "alpasim-batch"}))
    return Request((sys.executable, "-I", "bin/pipeline_library.py"), env, wait="0")


def summary_request(execution: str) -> Request:
    """`pipeline summary`: --yes writes it into the execution's pipeline record."""
    return Request(("bin/pipeline-run.sh", "summary"), {"EXECUTION": execution})
