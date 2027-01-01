"""Benchmarks for `pai flywheel bench` and the UI: the runs of one fixed suite, their subjects, and paired comparisons
only of comparable runs (_fold). Reads only, from S3: no store, no index. A suite on PhysicalAI-AV data is confidential
(fail closed): redact() leaves only its states, N, counts, flips, run IDs and times (flywheel-ops D9)."""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import re

from pipeline_cli.core import aws as core_aws, hints, prefixes, repo
from pipeline_cli.core.errors import BadKey, NotDeployed, NotFound
from pipeline_cli.lib import flywheel as lib_flywheel
from pipeline_cli.lib import runs as lib_runs
from pipeline_cli.lib.store import KEEP

layout = repo.layout()
AL = repo.load("scripts/alpasim_library.py")
P, MC, CONTRACT = AL.P, AL.MC, AL.CONTRACT  # scripts/flywheel/pairs.py and the metric contract, as AL loads them
ACC = repo.load("scripts/alpamayo_export/accuracy.py")  # standard library only
TC = repo.load("bin/transfer_compare.py")  # refusal(): the PhysicalAI-AV input rule of `runs compare`
RM = lib_runs.RM
SRC = lib_runs.SRC  # scripts/lineage/sources.py
_ALIAS = {v: k for k, v in lib_runs.LAYOUT_BUCKET.items()}  # a bucket of stacks/layout.py → its Reader alias

RUNS_MAX = 300  # run folders of one stage that are read, newest first
BOARD_RUNS = 50  # runs of one suite on its board, newest first
RUNS_JSON_MAX = lib_runs.RUNS_JSON_MAX  # bytes of a batch's runs.json: every launch's per-rollout metrics
# Items of a final run's results that the Reader keeps. A run with more is read again on each board
FINAL_ITEMS = 2000
FLIPS_SHOWN = 10  # flips of one metric that the text lists (--json has them all)
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_IOU = re.compile(r"0(\.\d{1,3})?|1(\.0{1,3})?")  # an IoU threshold of metrics.json (as the run page reads it)
A2E = "nvidia/Alpamayo2-Edge"  # the model's name in the bench's run.json

KINDS = {
    "library": {
        "stage": "alpasim-batch",
        "words": "closed loop (scenario library)",
        "files": ("runs.json", "gates.json"),
        "items": True,
        "default": ("collision_at_fault", "offroad", "wrong_lane", "progress", "plan_deviation"),
    },
    "open-loop": {
        "stage": "alpamayo2edge",
        "words": "open loop (Alpamayo 2 Edge bench)",
        "files": ("samples.jsonl", "judge.jsonl"),
        "items": True,
        "default": ("min_ade_m", "min_fde_m", "judge_rb_alignment", "judge_rf_overall"),
    },
    "transfer": {
        "stage": "transfer",
        "words": "synthetic data (Transfer and its quality gate)",
        "files": ("summary.json",),
        "items": True,
        "default": ("rejected",),
    },
    "autolabel": {
        "stage": "autolabel-train",
        "words": "perception labels (auto-label training)",
        "files": ("metrics.json",),
        "items": False,
        "default": ("map",),
    },
    "export": {
        "stage": "alpamayo-export",
        "words": "export (Alpamayo on TensorRT Edge-LLM)",
        "files": ("accuracy/summary.json",),
        "items": False,
        "default": (*(f"{m}_delta" for m in ACC.METRICS), "latency_p50_ms", "text_exact_rate"),
    },
    "reconstruction": {
        "stage": "nurec",
        "words": "reconstruction (NuRec validation on the logged views)",
        "files": ("quality.json",),
        "items": True,
        "default": ("psnr_db", "ssim", "lpips"),
    },
    # where: the bucket of the stage's run folders [gpu]; record: the file that is the run's record [run.json]
    "retrieval": {
        "stage": "search-eval",
        "words": "retrieval (the Stage 4 search on a judged eval set)",
        "files": (),
        "items": True,
        "where": "lake",
        "record": "result.json",
        "default": ("recall_at_1", "recall_at_k", "mrr", "ndcg"),
    },
}
STAGE_KIND = {v["stage"]: k for k, v in KINDS.items()}
# The `runs diff` changes that come with another subject, so they are the subject and not one more change. The
# bench's model is a pin: its harness, model and code rows (bin/launch-alpamayo.sh records no request)
SUBJECT_AXIS = {
    "open-loop": {"harness", f"models.{A2E}", "components.alpamayo2-edge"},
    "transfer": {"request.PRESET", "request.PRESET_FILES"},
    "export": {"request.ALPAMAYO_CHECKPOINT", "request.ALPAMAYO_CHECKPOINT_SHA256"},
    "reconstruction": {"harness", "harness candidate"},
}
# The NuRec run image: the subject of a reconstruction suite
RECONSTRUCTORS = ("nurec-run",)
# What makes two reconstructions comparable beside their input. HARNESS, the resume keys and HARVEST do not change the
# training
RECON_PARAMS = (
    ("cameras", "cameras"),
    ("lidar", "lidar"),
    ("epochs", "epochs"),
    ("nre_config", "recipe"),
    ("instant_nurec", "InstantNuRec"),
)
RECON_REQUEST = (
    ("NRE_OVERRIDES", "overrides"),
    ("AUX_ARGS", "aux arguments"),
    ("INSTANT_NUREC_MODEL", "InstantNuRec model"),
)
# (direction, kind) of each measure outside the metric contract. A name may carry @<what> (map@<IoU>)
MEASURES = {
    "min_ade_m": ("lower", "continuous"),
    "min_fde_m": ("lower", "continuous"),
    "rejected": ("lower", "event"),
    "map": ("higher", "continuous"),
    **{f"{m}_delta": ("lower", "continuous") for m in ACC.METRICS},
    "latency_p50_ms": ("lower", "continuous"),
    "text_exact_rate": ("higher", "continuous"),
    "psnr_db": ("higher", "continuous"),
    "ssim": ("higher", "continuous"),
    "lpips": ("lower", "continuous"),
    **dict.fromkeys(
        ("recall_at_1", "recall_at_k", "precision_at_k", "f1_at_k", "mrr", "ndcg"), ("higher", "continuous")
    ),
}
# Column head and hover text ({k}: a retrieval run's top K). Another measure gets its name and direction
METRIC_WORDS = {
    "recall_at_1": ("Recall@1", "The share of queries whose first hit is a relevant clip (0 to 1, higher is better)."),
    "precision_at_1": ("Precision@1", "The same as Recall@1 here: the share of queries whose first hit is relevant."),
    "recall_at_k": ("Recall@{k}", "The share of queries with at least one relevant clip in the top {k} hits (0 to 1)."),
    "precision_at_k": ("Precision@{k}", "The share of the top {k} hits that are relevant, averaged over the queries."),
    "f1_at_k": (
        "F1@{k}",
        "Precision@{k} and the share of the relevant clips found, in one number (their harmonic mean).",
    ),
    "mrr": (
        "MRR",
        "Mean reciprocal rank: 1 when the first relevant clip is the first hit, 0.5 when it is the second, "
        "0.33 when it is the third, averaged over the queries.",
    ),
    "ndcg": (
        "NDCG@{k}",
        "How near the top the relevant clips are: 1 when every relevant clip is above every other hit, "
        "0 when none is in the top {k}.",
    ),
    "collision_at_fault": (
        "Collision at fault",
        "The share of rollouts in which the ego vehicle hits something with its front or side (lower is better).",
    ),
    "collision_any": (
        "Any collision",
        "The share of rollouts with any collision of the ego vehicle (lower is better).",
    ),
    "offroad": (
        "Off road",
        "The share of rollouts in which the ego vehicle leaves the drivable area (scenes with a map; lower is better).",
    ),
    "wrong_lane": (
        "Wrong lane",
        "The share of rollouts in which the ego vehicle drives in a lane of the other direction "
        "(scenes with a map; lower is better).",
    ),
    "collision_front": (
        "Front collision",
        "The share of rollouts in which the ego vehicle hits something with its front (lower is better).",
    ),
    "collision_lateral": (
        "Side collision",
        "The share of rollouts with a collision on a side of the ego vehicle (lower is better).",
    ),
    "collision_rear": (
        "Rear collision",
        "The share of rollouts in which something hits the ego vehicle from behind (lower is better).",
    ),
    "safety_monitor_triggered": (
        "Safety monitor",
        "The share of rollouts in which AlpaSim's safety monitor triggered (lower is better).",
    ),
    "min_distance_to_lane_boundary_m": (
        "Closest lane edge (m)",
        "The smallest distance, in metres, from the ego vehicle to a lane boundary in a rollout "
        "(scenes with a map; higher is better).",
    ),
    "min_distance_to_obstacle_m": (
        "Closest road user (m)",
        "The smallest distance, in metres, from the ego vehicle to another road user in a rollout (higher is better).",
    ),
    "duration_frac_20s": (
        "Share of 20 s scored",
        "The share of 20 s that a rollout's scores cover: a rollout ends early at an event or "
        f"{AL.MAX_DIST_TO_GT_M:g} m off the logged path (higher is better).",
    ),
    "dist_to_gt_trajectory": (
        "Off the logged path (m)",
        "The largest distance, in metres, of the ego vehicle from the logged path in a rollout (lower is better).",
    ),
    "dist_to_gt_location": (
        "Off the logged position (m)",
        "The largest distance, in metres, of the ego vehicle from where the logged vehicle was at the same time "
        "(lower is better).",
    ),
    "lateral_dist_to_gt_trajectory": (
        "Sideways off the logged path (m)",
        "The largest sideways distance, in metres, of the ego vehicle from the logged path in a rollout "
        "(lower is better).",
    ),
    "frame_quality_score": (
        "Frame quality",
        "A rendering-quality score of the front wide camera's frames, the 90th percentile over the rollout "
        "(higher is better).",
    ),
    "min_ade": (
        "minADE",
        "The smallest average distance, in metres, between a planned trajectory and the logged one at the same times "
        "over the horizon: a car ahead of or behind the log scores high on its path too (lower is better).",
    ),
    "progress": ("Progress", "How far the ego vehicle gets along its route (higher is better)."),
    "plan_deviation": ("Plan deviation", "How far the driven path is from the driver's own plan (lower is better)."),
    "min_ade_m": (
        "minADE (m)",
        "The smallest average distance, in metres, between a predicted trajectory and the "
        "driven one (lower is better).",
    ),
    "min_fde_m": (
        "minFDE (m)",
        "The smallest distance, in metres, between a predicted end point and the driven one (lower is better).",
    ),
    "rejected": ("Rejected", "The share of generated clips that the quality gate rejected (lower is better)."),
    "map": ("mAP", "Mean average precision of the auto-labels against the ground truth (higher is better)."),
    "latency_p50_ms": ("Latency p50 (ms)", "The median time of one inference of the exported model, in milliseconds."),
    "text_exact_rate": (
        "Exact reasoning text",
        "The share of reasoning texts that equal those of the reference model.",
    ),
    "psnr_db": (
        "PSNR (dB)",
        "How close the scene's render of a logged camera frame is to the frame, in decibels "
        "(higher is better). The fit on the logged views, not novel-view quality.",
    ),
    "ssim": ("SSIM", "The structural similarity of the render and the logged frame (up to 1, higher is better)."),
    "lpips": ("LPIPS", "The perceptual distance of the render from the logged frame (lower is better)."),
}
# Every contract metric has a name in words (tests/test_flywheel_bench.py)
METRIC_LABELS = {"open_loop_collision": "Open-loop collision", "left_corridor_laterally": "Left the corridor sideways"}
# The sentence of the page's About text (explain.json)
PROGRESS_SAY = "Progress against the log; progress_rel is about 1 on pace (higher is better)."
METRIC_WORDS.update(
    {
        "progress_rel": ("Relative progress", PROGRESS_SAY),
        "progress_rel_to_total": ("Relative progress (to total)", PROGRESS_SAY),
        "progress_clipped_rel": ("Relative progress (clipped)", PROGRESS_SAY),
        "n_rollouts": ("Rollouts", "The number of rollouts that the means are over."),
    }
)
# (lower, upper, None: open). A t interval of few items reaches past 0 or 1, so the intervals stay inside the range
METRIC_BOUNDS = {
    **dict.fromkeys(
        (
            "recall_at_1",
            "precision_at_1",
            "recall_at_k",
            "precision_at_k",
            "f1_at_k",
            "mrr",
            "ndcg",
            "collision_at_fault",
            "collision_any",
            "offroad",
            "wrong_lane",
            "rejected",
            "map",
            "text_exact_rate",
        ),
        (0.0, 1.0),
    ),
    **dict.fromkeys(("min_ade_m", "min_fde_m", "latency_p50_ms", "progress", "psnr_db", "lpips"), (0.0, None)),
    "ssim": (-1.0, 1.0),
}
# What N counts (None: a run has one value)
ITEM_WORDS = {
    "library": "rollouts",
    "open-loop": "events or samples",
    "transfer": "generated clips",
    "autolabel": None,
    "export": None,
    "reconstruction": "validation frames",
    "retrieval": "queries",
}
# The keys that redact() drops: the values and what gives one back (best, the leanings and worst are read from values,
# k and wilson give a rate back with n). max_drop and limit are the library's tolerances
VALUE_KEYS = {
    "mean",
    "lower95",
    "upper95",
    "mean_a",
    "mean_b",
    "delta",
    "rate",
    "mcnemar_p",
    "values",
    "value",
    "max_drop",
    "best",
    "leans_better",
    "leans_worse",
    "leans_level",
    "lean",
    "k",
    "wilson",
    "limit",
    "worst",
    "failing",
}
# A retrieval result.json's scores, and the rank and count that give them back: redact_record drops them
EVAL_SCORE_KEYS = {
    "recall_at_1",
    "precision_at_1",
    "recall_at_k",
    "precision_at_k",
    "f1_at_k",
    "mrr",
    "ndcg",
    "found_rank",
    "hits_in_topk",
}
STATES = ("BETTER", "WORSE", "UNCLEAR", "INSUFFICIENT_EVIDENCE", "NO_INTERVAL", "MISSING")
# A measure without evidence in a rollout (no map, no other road user) is left out of it, so a 0 with nothing to hit
# never counts as a pass
WITHOUT_EVIDENCE = {"NO_MAP": AL.MAP_METRICS, "NO_ACTORS": AL.ACTOR_METRICS}
EVIDENCE_WORDS = {
    "NO_MAP": "the scene has no map, so the map measures have no evidence",
    "NO_ACTORS": "no other road user was in the scored window, so the collision and obstacle measures have no evidence",
}
# The licence word of a subject, by the start of its driver name (THIRD_PARTY_LICENSES.md §2): VaVAM's weights are
# research-only. A fine-tune (<driver>@alpagym:<run>) inherits the licence of the weights it started from
LICENCE = (("vavam", "research-only"),)


def subject_tags(subject: str) -> list[str]:
    """A board subject's quiet tags: its licence word (LICENCE) and fine-tuned for a trained Policy."""
    base, _, trained = str(subject).partition("@")
    words = [w for p, w in LICENCE if base == p or base.startswith(f"{p}_")][:1]
    return words + (["fine-tuned (AlpaGym)"] if trained.startswith("alpagym:") else [])


def _approved(reader, notes: list) -> dict[str, list[str]]:
    """lib.flywheel.approved_runs, kept 30 s. {} and a note when the registry does not read: the board then takes its
    newest run as the reference."""
    try:
        return reader.cache.get(("bench-approved",), 30, lambda: lib_flywheel.approved_runs(reader))
    except Exception as e:  # noqa: BLE001  the benchmark still reads; the note says why no approved run is marked
        notes.append(f"registry not read, so no approved run is marked: {core_aws.code(e) or str(e)[:200]}")
        return {}


# --- small readers -------------------------------------------------------------------------------------------------
def _num(v) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def _count(v) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def _numbers(d) -> dict:
    """The finite numbers of a metrics mapping whose names match AL.METRIC_RE (a driver container can write it)."""
    return (
        {k: float(v) for k, v in d.items() if isinstance(k, str) and AL.METRIC_RE.fullmatch(k) and _num(v) is not None}
        if isinstance(d, dict)
        else {}
    )


def _params(doc: dict) -> dict:
    return doc["params"] if isinstance(doc.get("params"), dict) else {}


def _inputs(doc: dict) -> list[dict]:
    return RM._dicts(doc.get("inputs"))


def _digest(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _model(doc: dict, name: str) -> str | None:
    return next(
        (str(m.get("revision") or "") or None for m in RM._dicts(doc.get("models")) if m.get("name") == name), None
    )


def _since(since: str | None) -> str | None:
    if since is not None and not _DATE.fullmatch(since):
        raise BadKey(f"--since {since[:20]!r}: a date YYYY-MM-DD")
    return since


def _where(stage: str) -> tuple[str, str]:
    spec = KINDS[STAGE_KIND[stage]]
    return spec.get("where", "gpu"), spec.get("record", "run.json")


def _ours(doc, stage: str, run_id: str) -> bool:
    """A record of this run folder: one that names another run reads as none."""
    return (
        isinstance(doc, dict)
        and doc.get("stage") == stage
        and doc.get("run_id") == run_id
        and (_where(stage)[1] != "run.json" or doc.get("schema") == RM.SCHEMA)
    )


def _lines(reader, key: str) -> list | dict | None:
    """A JSON Lines object: its rows, None without it, {"_unreadable": True} above TEXT_MAX or not JSON lines."""
    try:
        body = (
            reader.aws.client("s3", "gpu")
            .get_object(Bucket=reader.bucket_or_404("gpu"), Key=key, Range=f"bytes=0-{prefixes.TEXT_MAX}")["Body"]
            .read(prefixes.TEXT_MAX + 1)
        )
    except Exception as e:  # noqa: BLE001
        if core_aws.code(e) in ("NoSuchKey", "404", "NotFound"):
            return None
        if core_aws.code(e) != "InvalidRange":  # an empty object
            raise
        body = b""
    if len(body) > prefixes.TEXT_MAX:
        return {"_unreadable": True}
    try:
        return [json.loads(x) for x in body.decode("utf-8").splitlines() if x.strip()]
    except ValueError:
        return {"_unreadable": True}


def _files(reader, stage: str, run_id: str, names: tuple[str, ...]) -> dict:
    if not names:  # the record holds the results (retrieval)
        return {}
    base = layout.run_prefix(stage, run_id, "artifacts")
    out = {}
    for name in names:
        key = base + name
        reader.check_key("gpu", key)
        out[name] = (
            _lines(reader, key)
            if name.endswith(".jsonl")
            else reader.read_json("gpu", key, RUNS_JSON_MAX if name == "runs.json" else None)
        )
    return out


def _missing(name: str, doc) -> str | None:
    if doc is None:
        return f"no {name}"
    if isinstance(doc, dict) and doc.get("_unreadable"):
        return f"{name} is unreadable or larger than the read limit"
    return None


# --- suites -------------------------------------------------------------------------------------------------------
def _train(doc: dict) -> bool:
    """A batch of a library of set train: a training batch to mine, whose drivers may have trained on its scenes."""
    return _params(doc).get("split_set") == "train"


def _suite_library(doc: dict):
    p, h = _params(doc), doc.get("harness") if isinstance(doc.get("harness"), dict) else {}
    if not p.get("library") or _train(doc):  # a training batch ranks no driver: never a held-out comparison
        return None
    split = " ".join(str(p[k]) for k in ("split_set", "split_seal") if p.get(k)) or None
    return (
        f"{p['library']}@{p.get('library_version')}",
        [
            ["library sha256", p.get("library_sha256")],
            ["split", split],
            ["split sha256", p.get("split_sha256")],
            ["metric contract", h.get("metric_contract")],
        ],
    )


def _suite_open_loop(doc: dict):
    ins = {e.get("name"): e for e in _inputs(doc)}
    if "samples" in ins:
        e = ins["samples"]
        name = str(_params(doc).get("samples") or "?").split("/", 1)[0]
        return f"samples:{name}", [["samples", f"{e.get('uri')} {RM.input_version(e)[0]}"]]
    if "events" in ins:
        e, ds = ins["events"], ins.get("physicalai_av")
        version = RM.input_version(e)[0]
        return (
            f"events@{version.split(':', 1)[-1][:12]}",
            [["events", f"{e.get('uri')} {version}"], ["dataset", RM.input_version(ds)[0] if ds else None]],
        )
    return None


def _suite_transfer(doc: dict):
    p = _params(doc)
    # every clip read: a clip and its scene's other clips (run_transfer.sh CLIPS_SECONDS)
    clips = sorted(
        [str(e.get("name")), RM.input_version(e)[0]]
        for e in _inputs(doc)
        if str(e.get("name") or "").startswith(("clip:", "scene-clip:")) or e.get("name") == "ncore"
    )
    if not p.get("quality_thresholds") or not clips:  # no gate, no verdict to measure
        return None
    d = _digest(clips)
    return (
        f"transfer-{d[:8]}",
        [
            ["clips", f"{len(clips)} ({d[:12]})"],
            ["quality checks", p.get("quality_checks")],
            ["quality thresholds", p.get("quality_thresholds")],
        ],
    )


def _suite_eval(doc: dict, prefix: str, extra: tuple[str, ...]):
    evals = sorted(
        [str(e.get("name")), RM.input_version(e)[0]]
        for e in _inputs(doc)
        if str(e.get("name") or "").startswith("eval:") or e.get("name") == "reviewed-labels"
    )
    p = _params(doc)
    if not evals or any(not p.get(k) for k in extra):
        return None
    d = _digest([evals, [p[k] for k in extra]])
    return f"{prefix}-{d[:8]}", [["eval set", f"{len(evals)} input(s) ({d[:12]})"], *([k, p[k]] for k in extra)]


def _suite_reconstruction(doc: dict):
    """A NuRec run whose quality phase measured: its one input and the RECON_PARAMS and RECON_REQUEST settings."""
    p = _params(doc)
    src = [e for e in _inputs(doc) if e.get("name") == "dataset" or str(e.get("name") or "").startswith("clip:")]
    if p.get("recon_quality") != "measured" or len(src) != 1:
        return None
    req = doc["request"].get("params") if isinstance(doc.get("request"), dict) else None
    req = req if isinstance(req, dict) else {}
    parts = [
        ["input", f"{src[0].get('name')} {src[0].get('uri')} {RM.input_version(src[0])[0]}"],
        *([w, p.get(k)] for k, w in RECON_PARAMS),
        *([w, req.get(k) or None] for k, w in RECON_REQUEST),
    ]
    return f"recon-{_digest(parts)[:8]}", parts


def _suite_retrieval(doc: dict):
    """A search-eval result.json: the eval set version, its manifest sha256, top K and the relevance."""
    e = doc.get("eval_set") if isinstance(doc.get("eval_set"), dict) else {}
    if not (isinstance(e.get("name"), str) and isinstance(e.get("version"), str) and isinstance(doc.get("index"), str)):
        return None
    return (
        f"{e['name']}@{e['version']}",
        [["eval set sha256", e.get("manifest_sha256")], ["top k", doc.get("k")], ["relevance", doc.get("relevance")]],
    )


SUITE = {
    "library": _suite_library,
    "open-loop": _suite_open_loop,
    "transfer": _suite_transfer,
    "autolabel": lambda doc: _suite_eval(doc, "autolabel", ()),
    "export": lambda doc: _suite_eval(doc, "export", ("eval_settings", "seed")),
    "reconstruction": _suite_reconstruction,
    "retrieval": _suite_retrieval,
}


def suite_of(kind: str, doc: dict) -> dict | None:
    """{id, kind, name, parts} of a run.json, or None for a run of no suite of this kind."""
    got = SUITE[kind](doc)
    if got is None:
        return None
    name, parts = got
    parts = [[k, None if v is None else str(v)] for k, v in parts]
    return {"id": _digest([kind, name, parts])[:12], "kind": kind, "name": str(name), "parts": parts}


def _final_local(doc) -> bool:
    """The rule for a suite run's record on pai ui's disk: final and free of PhysicalAI-AV data (fail closed).
    get_json never puts the restricted bucket's records on the disk."""
    return lib_runs.run_done(doc) and lib_runs.local_ok(doc)


def _docs(reader, stage: str, since: str | None) -> tuple[list[tuple[str, dict]], bool]:
    """(run ID, record) of a stage's newest RUNS_MAX run folders from since on, and whether some were left out."""
    where, record = _where(stage)
    reader.check_key(where, f"runs/stage={stage}/")
    ls = reader.run_folders_listed(where, stage)
    folders = sorted((f for f in ls["folders"] if not (since and lib_runs._before(f[0], since))), reverse=True)
    got = reader.pool.map(
        lambda f: (f[0], reader.get_json(where, f[1] + record, disk=_final_local)), folders[:RUNS_MAX]
    )
    return [(rid, doc) for rid, doc in got if _ours(doc, stage, rid)], bool(ls["cut"]) or len(folders) > RUNS_MAX


def _kind_docs(reader, kind: str, since: str | None, notes: list, *, strict: bool):
    """_docs of a kind's stage. A data-lake kind whose bucket does not read gives no runs and a note, unless strict
    (the kind that the caller asked for)."""
    try:
        return _docs(reader, KINDS[kind]["stage"], since)
    except NotDeployed as e:
        if strict or _where(KINDS[kind]["stage"])[0] == "gpu":
            raise
        notes.append(f"{KINDS[kind]['stage']}: not read ({e}; --src-region names the data lake's region)")
        return [], False


def _own_scenes(reader, doc: dict) -> bool:
    """Whether every scene of a library batch is a NuRec reconstruction of operator data. Any other scene is
    PhysicalAI-AV (fail closed)."""
    scenes = [sc.get("scene") for sc in RM._dicts(doc.get("scenarios"))]
    if not scenes:
        return False
    for s in scenes:
        try:
            key = AL.scene_key(s)
        except ValueError:
            return False
        if not key.startswith("nurec:") or nurec_confidential(reader, key.removeprefix("nurec:")):
            return False
    return True


def _walk_read(reader):
    """The read of the ancestor walk. A read that fails raises, so the walk fails closed."""

    def read(stage: str, run_id: str):
        d = lib_runs.stages.runs_dir(stage) if stage in lib_runs.stages.STAGES else stage
        b = layout.stage_bucket(d)
        reg = reader.get_json("lake", layout.register_key(run_id))
        return reg, reader.get_json(_ALIAS[b], layout.run_prefix(d, run_id, b) + "run.json") if b else None

    return read


def lineage_confidential(reader, stage: str, run_id: str, doc: dict | None = None) -> bool:
    """Whether a run, or a run that its data came from, is on PhysicalAI-AV data or does not read (fail closed)."""
    return SRC.reason(SRC.ancestors(stage, run_id, _walk_read(reader), doc=doc)) is not None


def nurec_confidential(reader, run_id: str, rec: dict | None = None) -> bool:
    """Whether a NuRec reconstruction is of PhysicalAI-AV data (fail closed). rec: its run.json, read from its run
    folder."""
    if not layout.RUN_ID_RE.fullmatch(run_id or ""):
        return True
    if rec is None:
        rec = reader.get_json("gpu", layout.run_prefix("nurec", run_id, "artifacts") + "run.json")
    if AL.nurec_sources(rec, run_id) is None or not any(
        e.get("name") == "dataset" or str(e.get("name") or "").startswith("clip:") for e in _inputs(rec)
    ):
        return True
    return lineage_confidential(reader, "nurec", run_id, rec)


def _own_clip(hit) -> bool:
    """A clip key of the data lake that is no PhysicalAI-AV data (an imported copy is under source=physicalai-av)."""
    p = layout.parse_key("datalake", hit) if isinstance(hit, str) else None
    return bool(p) and p["template"] == "clip" and not SRC.confidential_source(hit)


def confidential(reader, kind: str, doc: dict) -> bool:
    """Whether a run's results are on PhysicalAI-AV data (fail closed). An export's eval clips are PhysicalAI-AV. A
    retrieval run is on operator data only when bin/search_eval.py did not mark it confidential and every hit and
    example clip is operator data."""
    if kind == "retrieval":
        per = doc.get("per_query")
        return doc.get("confidential") is True or not (
            isinstance(per, list)
            and all(
                isinstance(q, dict)
                and isinstance(q.get("hits"), list)
                and all(_own_clip(h) for h in q["hits"])
                and not SRC.confidential_source(q.get("example"))
                for q in per
            )
        )
    names = {e.get("name") for e in _inputs(doc)}
    if TC.refusal(doc) or names & {"physicalai_av", "events"} or kind == "export":
        return True
    if kind == "open-loop" and "samples" not in names:
        return True
    if kind == "library":
        return not _own_scenes(reader, doc)
    if kind == "reconstruction":
        return nurec_confidential(reader, str(doc.get("run_id") or ""), doc)
    return lineage_confidential(reader, KINDS[kind]["stage"], str(doc.get("run_id") or ""), doc)


def _subjects(kind: str, doc: dict) -> int:
    """The subjects that one run's run.json names, without its result files."""
    if kind == "library":
        return len({r["driver"] for r in RM._dicts(doc.get("results")) if isinstance(r.get("driver"), str)})
    if kind == "transfer":
        return len([p for p in str(_params(doc).get("presets") or "").split(",") if p.strip()])
    return 2 if kind == "autolabel" else 1


def suites(reader, kind: str | None = None, since: str | None = None) -> dict:
    """`bench list`: the suites of each kind's newest RUNS_MAX runs. subjects: the most that one run names.
    confidential: one run of the suite on PhysicalAI-AV data is enough (fail closed)."""
    since = _since(since)
    found, notes = {}, []
    approved = _approved(reader, notes)
    for k in [kind] if kind else KINDS:
        stage = KINDS[k]["stage"]
        docs, cut = _kind_docs(reader, k, since, notes, strict=bool(kind))
        if cut:
            notes.append(f"{stage}: only the newest {RUNS_MAX} runs were read" + ("" if since else ": give --since"))
        for rid, doc in docs:
            s = suite_of(k, doc)
            if s:
                e = found.setdefault(
                    s["id"],
                    {
                        **s,
                        "runs": 0,
                        "subjects": 0,
                        "newest": f"{stage}/{rid}",
                        "date": layout.run_dt(rid),
                        "approved": [],
                        "_docs": [],
                    },
                )
                e["runs"] += 1
                e["subjects"] = max(e["subjects"], _subjects(k, doc))
                e["_docs"].append(doc)
                e["approved"] += [c for c in approved.get(f"{stage}/{rid}", ()) if c not in e["approved"]]
    # In parallel: each walk reads a register record and ancestors
    items = [(e, doc) for e in found.values() for doc in e.pop("_docs")]
    flags = reader.pool.map(lambda x: confidential(reader, x[0]["kind"], x[1]), items)
    marked = {id(e) for (e, _), flag in zip(items, flags) if flag}
    rows = [{**e, "confidential": id(e) in marked} for e in found.values()]
    rows.sort(key=lambda r: r["newest"].rsplit("/", 1)[-1], reverse=True)  # a ULID sorts by its time
    rows.sort(key=lambda r: list(KINDS).index(r["kind"]))
    return {"suites": rows, "notes": notes}


def _find(reader, ref: str, since: str | None) -> tuple[str, dict, list[tuple[str, dict]], list[str]]:
    """The kind, the suite and its runs (newest first) of SUITE: its id or its name."""
    found, notes = {}, []
    for k, spec in KINDS.items():
        docs, cut = _kind_docs(reader, k, since, notes, strict=False)
        for rid, doc in docs:
            s = suite_of(k, doc)
            if s and ref in (s["id"], s["name"]):
                found.setdefault(s["id"], (k, s, []))[2].append((rid, doc))
        if cut:
            notes.append(f"{spec['stage']}: only the newest {RUNS_MAX} runs were read")
    if not found:
        raise NotFound(f"no suite {ref[:80]!r} in the runs read: {hints.cmd(['flywheel', 'bench', 'list'])}")
    if len(found) > 1:
        raise BadKey(f"{ref[:80]!r} names {len(found)} suites: give its id ({', '.join(sorted(found))})")
    return (*next(iter(found.values())), notes)


# --- results of one run ---------------------------------------------------------------------------------------------
def _limit(v) -> dict | None:
    """A gate check's limit in gates.json ({max: x} or {min: x}, one finite number), else None."""
    if not (isinstance(v, dict) and len(v) == 1 and next(iter(v)) in ("max", "min")):
        return None
    x = next(iter(v.values()))
    return dict(v) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None


def _gate_rules(g: dict, drivers: set) -> dict:
    """{driver: {scenario: [rule]}} of the absolute gates of gates.json. A not_evaluated check or one that does not
    read is left out."""
    out: dict = {}
    for c in RM._dicts(g.get("checks")):
        lim, metric, stat = _limit(c.get("limit")), c.get("metric"), c.get("stat")
        if (
            lim is None
            or stat not in AL.GATE_STATS
            or c.get("mark") not in ("required", "advisory")
            or c.get("driver") not in drivers
            or not (isinstance(metric, str) and AL.METRIC_RE.fullmatch(metric))
        ):
            continue
        sids = [c.get("scenario")] if stat == "mean" else c.get("scenarios")
        rule = {"metric": metric, "stat": stat, "mark": c["mark"], "limit": lim}
        for sid in (s for s in sids if isinstance(s, str)) if isinstance(sids, list) else ():
            got = out.setdefault(c["driver"], {}).setdefault(sid, [])
            if rule not in got:
                got.append(rule)
    return out


def _library(doc: dict, f: dict) -> tuple[dict, str, dict | None, list[str]]:
    """Each driver's rollouts of the OK launches that match the metric contract, the gates' status and the verdict
    against a baseline. times holds every launch that ran, whatever its status. reused and taken: the launches taken
    from an earlier batch (--reuse)."""
    rs, out, notes, off, times = f.get("runs.json"), {}, [], 0, {}
    if not isinstance(rs, list):
        notes.append(_missing("runs.json", rs) or "runs.json is not a list of launches")
        rs = []
    for r in rs:
        if isinstance(r, dict) and isinstance(r.get("driver"), str) and r.get("run_id"):
            tm = times.setdefault(r["driver"], {"times": [], "reused": 0})
            if r.get("reused_from"):
                tm["reused"] += 1
            else:
                tm["times"].append(r.get("time"))
        if not isinstance(r, dict) or r.get("status") != "OK" or r.get("consistency"):
            continue
        if AL.contract_errors(r.get("record")):
            off += 1
            continue
        drv, sid, rep = r.get("driver"), r.get("scenario"), r.get("repeat")
        if not (isinstance(drv, str) and isinstance(sid, str) and _count(rep) is not None):
            continue
        got = out.setdefault(
            drv,
            {
                "items": {},
                "launches": {},
                "left_out": dict.fromkeys(WITHOUT_EVIDENCE, 0),
                "own": {},
                "off": {},
                "videos": {},
                "gates": {},
                "taken": set(),
                "renderers": set(),
            },
        )
        # A world-model run is no Policy evidence: library scenarios render with NuRec (generative-simulation D34)
        got["renderers"].add(str(r.get("renderer") or "nurec"))
        items = got["items"]
        if isinstance(r.get("run_id"), str) and prefixes.RUN_ID.fullmatch(r["run_id"]):
            got["launches"][(sid, rep)] = r["run_id"]
            if r.get("reused_from"):
                got["taken"].add(r["run_id"])
        no_map = isinstance(r.get("record"), dict) and str(r["record"].get("scene_has_map")) == "0"
        for i, x in enumerate(r.get("per_rollout") if isinstance(r.get("per_rollout"), list) else []):
            if isinstance(x, dict) and not x.get("error"):
                vals = _numbers(x.get("metrics"))
                for why, gone in (("NO_MAP", no_map), ("NO_ACTORS", x.get("actors_seen") is False)):
                    if gone:
                        got["left_out"][why] += 1
                        got["off"].setdefault((sid, rep, i), []).append(why)
                        vals = {m: v for m, v in vals.items() if m not in WITHOUT_EVIDENCE[why]}
                items[(sid, rep, i)] = vals
                if AL.RF.is_id(x.get("clipgt_id")) and AL.RF.is_id(x.get("rollout_id")):
                    got["videos"][(sid, rep, i)] = f"{x['clipgt_id']}/{x['rollout_id']}/"
                own = AL.own_values(x.get("own"))  # the comfort excess over the log
                if own:
                    got["own"][(sid, rep, i)] = {m: d - g for m, (d, g, _) in own.items()}
    for drv, got in out.items():
        got.update(times.get(drv) or {"times": [], "reused": 0})
    if off:
        notes.append(f"{off} launch(es) left out: their time aggregations are not the metric contract's")
    g = f.get("gates.json")
    g = g if isinstance(g, dict) and not g.get("_unreadable") else {}
    for drv, rules in _gate_rules(g, set(out)).items():
        out[drv]["gates"] = rules
    bl = g.get("baseline") if isinstance(g.get("baseline"), dict) else {}
    against = (
        {"run": f"alpasim-batch/{bl['run_id']}", "verdict": str(bl.get("verdict") or "-")}
        if isinstance(bl.get("run_id"), str) and prefixes.RUN_ID.fullmatch(bl["run_id"])
        else None
    )
    return out, str(g.get("status") or "no gates.json"), against, notes


def _event(x) -> tuple | None:
    """(clip or sample, t0_us, 0) of a samples.jsonl or judge.jsonl row."""
    if not isinstance(x, dict):
        return None
    key, t0 = x.get("clip_id") or x.get("sample_id"), x.get("t0_us")
    return (key, t0, 0) if isinstance(key, str) and _count(t0) is not None else None


def _judge_scores(doc: dict) -> dict:
    """{name: (entry, its checkpoint's score contract or None)}, from the contracts that run.json records."""
    got = MC.judge_contracts(_params(doc))
    return {n: (e, got[MC.JUDGE_CHECKPOINTS[e["checkpoint"]]]) for n, e in CONTRACT["judge"]["metrics"].items()}


def _open_loop(doc: dict, f: dict) -> tuple[dict, str, None, list[str]]:
    """Each event's minADE, minFDE and judge scores (the best candidate's), as <score>@<12 hex of score contract>."""
    rows, judged = f.get("samples.jsonl"), f.get("judge.jsonl")
    notes = [n for n in (_missing("samples.jsonl", rows),) if n]
    items = {}
    for x in rows if isinstance(rows, list) else []:
        k = _event(x)
        if k and not x.get("error"):
            items[k] = {m: v for m in ("min_ade_m", "min_fde_m") if (v := _num(x.get(m))) is not None}
    scores = _judge_scores(doc)
    if isinstance(judged, list) and judged and not any(c for _, c in scores.values()):
        notes.append(
            "judge scores left out: its run.json records no score contract (judge_rb_contract, "
            "judge_rf_contract), so they compare with nothing"
        )
    for x in judged if isinstance(judged, list) else []:
        k = _event(x)
        for name, (e, c) in scores.items() if k in items else ():
            if c and (v := MC.judge_value(e, x)) is not None:
                items[k][f"{name}@{c[:12]}"] = v
    return {f"{A2E}@{(_model(doc, A2E) or '?')[:12]}": {"items": items}}, str(doc.get("status") or "-"), None, notes


def preset_subjects(doc: dict) -> dict[str, str]:
    """A Transfer run's preset files -> <name>@<sha256 prefix>: two files of one name in two runs are two subjects."""
    p = _params(doc)
    src, shas = str(p.get("preset_source") or ""), str(p.get("preset_sha256") or "")
    sha = dict(e.split("=", 1) for e in shas.split(",") if "=" in e)
    files = [e.split("=", 1)[0] for e in src.split(",") if e.endswith("=preset-file")]
    return {n: f"{n}@{(sha.get(n) or '?')[:12]}" for n in files}


def _transfer(doc: dict, f: dict) -> tuple[dict, str, None, list[str]]:
    """Each preset's clips that the gate accepted or rejected. A degraded sample was not scored by every check, so it is
    no rejection and is left out with a note."""
    s, out, degraded = f.get("summary.json"), {}, 0
    samples = s.get("samples") if isinstance(s, dict) and isinstance(s.get("samples"), list) else []
    own = preset_subjects(doc)
    for x in samples:
        if not isinstance(x, dict):
            continue
        cid, preset, v = x.get("clip_id"), x.get("preset"), x.get("verdict")
        if isinstance(cid, str) and isinstance(preset, str) and v in ("accept", "reject"):
            subject = own.get(preset, preset)
            out.setdefault(subject, {"items": {}})["items"][(cid, 0, 0)] = {"rejected": float(v == "reject")}
        degraded += v == "degraded"
    notes = [n for n in (_missing("summary.json", s),) if n]
    return (
        out,
        str(doc.get("status") or "-"),
        None,
        notes + ([f"{degraded} degraded sample(s) left out: not scored by every check"] if degraded else []),
    )


def _autolabel(doc: dict, f: dict) -> tuple[dict, str, None, list[str]]:
    m, out = f.get("metrics.json"), {}
    if isinstance(m, dict) and not m.get("_unreadable"):
        for side in ("baseline", "finetuned"):
            per = m[side].get("per_iou") if isinstance(m.get(side), dict) else None
            if isinstance(per, dict):
                out[side] = {
                    "n": _count(m.get("eval_frames")),
                    "values": {
                        f"map@{t}": v
                        for t, d in per.items()
                        if isinstance(t, str)
                        and _IOU.fullmatch(t)
                        and isinstance(d, dict)
                        and (v := _num(d.get("mAP"))) is not None
                        and 0 <= v <= 1
                    },
                }
    return out, str(doc.get("status") or "-"), None, [n for n in (_missing("metrics.json", m),) if n]


def _export(doc: dict, f: dict) -> tuple[dict, str, None, list[str]]:
    a = f.get("accuracy/summary.json")
    a = a if isinstance(a, dict) and not a.get("_unreadable") else {}
    delta = a.get("delta") if isinstance(a.get("delta"), dict) else {}
    vals = {
        f"{m}_delta": v
        for m in ACC.METRICS
        if isinstance(delta.get(m), dict) and (v := _num(delta[m].get("abs_mean"))) is not None
    }
    for name, block, key in (("latency_p50_ms", "latency_ms", "p50"), ("text_exact_rate", "text", "exact_rate")):
        v = _num(a[block].get(key)) if isinstance(a.get(block), dict) else None
        if v is not None:
            vals[name] = v
    subject = f"checkpoint:{str(_params(doc).get('checkpoint_sha256') or '?')[:12]}"
    return (
        {subject: {"n": _count(a.get("n_delta")), "values": vals}},
        str(doc.get("status") or "-"),
        None,
        [n for n in (_missing("accuracy/summary.json", f.get("accuracy/summary.json")),) if n],
    )


def _reconstructor(doc: dict) -> str:
    """The reconstructor version of a NuRec run, <image>:<tag>@<12 hex of its digest>, else nurec-run:?."""
    for (ref, digest), _ in map(RM._image_row, RM._dicts(doc.get("containers"))):
        base = ref.split("@", 1)[0]
        repo, _, tag = base.rpartition(":") if ":" in base.rsplit("/", 1)[-1] else (base, "", "")
        name = repo.rsplit("/", 1)[-1]
        if name in RECONSTRUCTORS:
            return f"{name}:{tag or '?'}@{digest.removeprefix('sha256:')[:12] or '?'}"
    return "nurec-run:?"


def _reconstruction(doc: dict, f: dict) -> tuple[dict, str, None, list[str]]:
    """Each validation frame's PSNR, SSIM and LPIPS. The item is the camera and the frame time, else the frame's place
    in its camera's rows: two reconstructions of one input validate the same frames."""
    q = f.get("quality.json")
    notes, items, seen = [n for n in (_missing("quality.json", q),) if n], {}, {}
    for x in RM._dicts(q.get("per_frame")) if isinstance(q, dict) and not q.get("_unreadable") else []:
        cam = x.get("camera")
        if not isinstance(cam, str):
            continue
        seen[cam] = seen.get(cam, -1) + 1
        t = _count(x.get("t_us"))
        items[(cam, t if t is not None else f"#{seen[cam]}", 0)] = {
            m: v for m in KINDS["reconstruction"]["default"] if (v := _num(x.get(m))) is not None
        }
    if not items and not notes:
        notes.append("quality.json holds no per-frame values")
    return {_reconstructor(doc): {"items": items}}, str(doc.get("status") or "-"), None, notes


def _retrieval(doc: dict, f: dict) -> tuple[dict, str, None, list[str]]:
    """The index's queries (item: the query key, q<NNN>) with the harness's metrics of each."""
    items = {}
    for q in RM._dicts(doc.get("per_query")):
        if isinstance(q.get("key"), str):
            items[(q["key"], 0, 0)] = {
                m: v
                for m in KINDS["retrieval"]["default"] + ("precision_at_k", "f1_at_k")
                if (v := _num(q.get(m))) is not None
            }
    notes = [] if items else ["result.json holds no per-query metrics"]
    return {doc["index"]: {"items": items}}, "succeeded" if items else "-", None, notes


READ = {
    "library": _library,
    "open-loop": _open_loop,
    "transfer": _transfer,
    "autolabel": _autolabel,
    "export": _export,
    "reconstruction": _reconstruction,
    "retrieval": _retrieval,
}


def _results(reader, kind: str, run_id: str, doc: dict) -> dict:
    """{subjects: {subject: {items: {(item, repeat, rollout): {metric: value}}} or {values, n}}, state, against,
    notes} of one run. A run that no longer changes is read once, up to FINAL_ITEMS items."""
    spec = KINDS[kind]

    def read() -> dict:
        subjects, state, against, notes = READ[kind](doc, _files(reader, spec["stage"], run_id, spec["files"]))
        return {"subjects": subjects, "state": state, "against": against, "notes": notes}

    kept = getattr(reader, "final_results", None)
    if kept is None or not spec["files"] or not lib_runs.run_done(doc):
        return read()
    found, res = kept.peek((kind, run_id))
    if found:
        return res
    res = read()
    if sum(len(s.get("items") or ()) for s in res["subjects"].values() if isinstance(s, dict)) <= FINAL_ITEMS:
        kept.put((kind, run_id), KEEP, res)
    return res


def _odd(doc: dict) -> dict:
    """scenario ID -> its ODD tags (a batch run.json's scenarios: key <library>@<version>/<id>)."""
    return {
        str(sc.get("key")).rsplit("/", 1)[-1]: [str(t) for t in sc.get("odd") or [] if isinstance(t, str)]
        for sc in RM._dicts(doc.get("scenarios"))
    }


# --- measures -------------------------------------------------------------------------------------------------------
def measure(kind: str, name: str) -> dict | None:
    """{direction, kind}: the metric contract's for a library and a judge score, else MEASURES (the name before @)."""
    if kind == "library":
        e = MC.entry(CONTRACT, name)
        return {"direction": e["direction"], "kind": e["kind"]} if e else None
    base = name.split("@", 1)[0]
    if kind == "open-loop" and (e := MC.judge_entry(CONTRACT, base)):
        return {"direction": e["direction"], "kind": "continuous"}
    m = MEASURES.get(base)
    return {"direction": m[0], "kind": m[1]} if m else None


def metric_words(kind: str, name: str, k=None) -> dict:
    """{label, hint} of a measure's column. No key starts with "mean": the confidential-data checks find value keys by
    that word."""
    base, _, suffix = name.partition("@")
    kk = str(k) if isinstance(k, int) and not isinstance(k, bool) and k > 0 else "K"
    if base in METRIC_WORDS:
        label, hint = (t.format(k=kk) for t in METRIC_WORDS[base])
        return {"label": f"{label}@{suffix}" if suffix else label, "hint": hint}
    if base.endswith("_delta"):
        return {
            "label": name,
            "hint": f"The difference of {base.removesuffix('_delta')} between the exported model "
            "and the reference model (lower is better).",
        }
    m = measure(kind, name) or {}
    how = {
        "event": "an event, 0 or 1 per item; the column is the share of items with it",
        "continuous": "a value per item; the column is their mean",
    }.get(m.get("kind"), "")
    better = f"{m['direction']} is better" if m.get("direction") else "the direction is not known"
    return {"label": METRIC_LABELS.get(name, name), "hint": f"{name}: {how}{'; ' if how else ''}{better}."}


def column_words(kind: str) -> dict:
    """The hover texts of the board's other columns: N, the state and the reference."""
    items = ITEM_WORDS.get(kind)
    return {
        "n": f"N: how many {items} the run scored." if items else "N does not apply: a run has one value.",
        "state": "The run's outcome (Succeeded, Failed), or for a library batch its verdict against its baseline.",
        "reference": "The reference is the row that the others are compared with: the newest run of an approved "
        "version, else the newest run.",
        "interval": f"Under each mean: its 95 % interval, kept inside the measure's range (0 to 1 for a share or "
        "a retrieval metric). A share (an event measure) is k of n items with its Wilson interval, and "
        "Best ranks shares by the bound of that interval on the worse side, so a few items cannot win "
        f'by chance. "N small": fewer than {P.MIN_PAIRS} items, so read the interval as a rough '
        f'range only. "Indicative": a share of fewer than {P.MIN_RATE_N} items'
        + (
            f", or fewer than {P.MIN_SCENARIOS} scenarios (the rollouts of one scene are not independent)"
            if kind == "library"
            else ""
        )
        + ".",
    }


def _bounded(name: str, lo, hi, *, delta: bool = False) -> tuple:
    """(lo, hi) of a 95 % interval kept inside the measure's range (METRIC_BOUNDS). A delta's range is the width of
    the measure's range on each side of 0."""
    a, b = METRIC_BOUNDS.get(name.partition("@")[0], (None, None))
    if delta:
        a, b = (None, None) if a is None or b is None else (a - b, b - a)
    if lo is not None and a is not None:
        lo = max(lo, a)
    if hi is not None and b is not None:
        hi = min(hi, b)
    return lo, hi


def metric_bounds(name: str) -> dict:
    """{bounds: [lower, upper]} of a measure with a range, else {}. The UI's charts keep their axis inside it."""
    got = METRIC_BOUNDS.get(name.partition("@")[0])
    return {"bounds": list(got)} if got else {}


def _named(kind: str, name: str, want: str) -> bool:
    return name == want or (kind != "library" and "@" not in want and name.split("@", 1)[0] == want)


def _pick(kind: str, wanted: tuple, present: set) -> list[str]:
    """Each --metric (with every score contract or IoU of it present), else the kind's defaults that some run has."""
    out = []
    for w in wanted:
        if measure(kind, w) is None:
            more = ", or a judge score of scripts/flywheel/metric_contract.json" if kind == "open-loop" else ""
            raise BadKey(
                f"--metric {w[:80]!r}: not a measure of a {kind} suite"
                + (
                    " (scripts/flywheel/metric_contract.json)"
                    if kind == "library"
                    else f" ({', '.join(KINDS[kind]['default'])}{more})"
                )
            )
        out += sorted(m for m in present if _named(kind, m, w)) or [w]
    for d in KINDS[kind]["default"] if not wanted else ():
        out += sorted(m for m in present if _named(kind, m, d))
    return list(dict.fromkeys(out))


def _present(data: dict) -> set:
    """A subject's measures with a value, and those left out for want of evidence (their cell says why)."""
    if "items" in data:
        off = data.get("left_out") or {}
        return {m for v in data["items"].values() for m in v} | {
            m for w, ms in WITHOUT_EVIDENCE.items() if off.get(w) for m in ms
        }
    return set(data["values"])


def _no_evidence(data: dict, metric: str) -> str | None:
    """NO_MAP or NO_ACTORS when a subject left the measure out of some rollouts for want of evidence, else None."""
    off = data.get("left_out") or {}
    return next((w for w, ms in WITHOUT_EVIDENCE.items() if metric in ms and off.get(w)), None)


def _n(data: dict) -> int | None:
    return len(data["items"]) if "items" in data else data.get("n")


def _scenarios(kind: str, data: dict) -> dict:
    """A library row's scenarios, indicative under pairs.MIN_SCENARIOS; {} for another kind."""
    if kind != "library" or "items" not in data:
        return {}
    n = len({key[0] for key in data["items"]})
    return {"scenarios": n, **({"indicative": True} if n < P.MIN_SCENARIOS else {})}


def _summary(kind: str, data: dict, metric: str) -> dict:
    """The board's cell. A measure that no item has evidence of has only its state, NO_MAP or NO_ACTORS."""
    if "items" not in data:
        return {"n": None, "mean": data["values"].get(metric), "lower95": None, "upper95": None}
    got = [(key, v[metric]) for key, v in data["items"].items() if metric in v]
    xs = [x for _, x in got]
    if not xs and (why := _no_evidence(data, metric)):
        return {"n": 0, "mean": None, "lower95": None, "upper95": None, "state": why}
    event = (measure(kind, metric) or {}).get("kind") == "event"
    if event and xs:
        k = sum(1 for x in xs if x > 0)
        rate, lo, hi = P.wilson(k, len(xs))
        cell = {"n": len(xs), "k": k, "mean": rate, "lower95": lo, "upper95": hi, "interval": "wilson"}
    else:
        m, lo, hi = P.mean_ci(xs)
        lo, hi = _bounded(metric, lo, hi)
        cell = {
            "n": len(xs),
            "mean": m,
            "lower95": lo,
            "upper95": hi,
            **({"small_n": True} if lo is not None and len(xs) < P.MIN_PAIRS else {}),
        }
    scenarios = len({key[0] for key, _ in got}) if kind == "library" else None
    few = (event and len(xs) < P.MIN_RATE_N) or (scenarios is not None and scenarios < P.MIN_SCENARIOS)
    return {
        **cell,
        **({"scenarios": scenarios} if scenarios is not None else {}),
        **({"indicative": True} if xs and few else {}),
    }


def _rank(v: dict, sign: int):
    """A share's Wilson bound on the worse side (so 5 of 5 does not rank above 87 of 100), else the mean."""
    x = (v.get("lower95") if sign == 1 else v.get("upper95")) if v.get("interval") == "wilson" else v.get("mean")
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _mark_best(kind: str, rows: list[dict], cols: list[str]) -> None:
    """A lone row or a tie of every row gets no mark."""
    for m in cols:
        sign = {"higher": 1, "lower": -1}.get((measure(kind, m) or {}).get("direction"))
        got = [(r, v) for r in rows if sign is not None and (v := _rank(r["values"][m], sign)) is not None]
        if sign is None or len(got) < 2 or max(v for _, v in got) - min(v for _, v in got) <= 1e-12:
            continue
        top = max(sign * v for _, v in got)
        for r, v in got:
            if abs(sign * v - top) <= 1e-12:
                r["values"][m]["best"] = True


def _started(run_id: str) -> str:
    """A run ID's UTC time to the minute: which side of a head-to-head is newer."""
    t = datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc) + datetime.timedelta(
        milliseconds=layout.run_id_ms(run_id)
    )
    return t.strftime("%Y-%m-%d %H:%M UTC")


def _and(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else f"{', '.join(xs[:-1])} and {xs[-1]}"


def _summary_of(kind: str, metrics: list[dict]) -> dict:
    """The head-to-head's verdict, B against A, by state. Without a state the leans_* lists say what the deltas point
    to: a reading of values, so redact() drops them."""
    name = lambda m: m["label"] + (f" ({m['subject']})" if m.get("subject") else "")  # noqa: E731
    by = {k: [name(m) for m in metrics if m["state"] == k] for k in STATES}
    pairs = [m["pairs"] for m in metrics if m.get("pairs") is not None]
    items = ITEM_WORDS.get(kind) or "items"
    out = {
        "items": items,
        "pairs": max(pairs) if pairs else None,
        "min_pairs": P.MIN_PAIRS,
        "better": by["BETTER"],
        "worse": by["WORSE"],
        "unclear": by["UNCLEAR"],
        "too_few": by["INSUFFICIENT_EVIDENCE"],
        "no_interval": by["NO_INTERVAL"],
        "missing": by["MISSING"],
        "indicative": [
            name(m) for m in metrics if m.get("indicative") and m["state"] in ("BETTER", "WORSE", "UNCLEAR")
        ],
    }
    called = []
    if out["better"]:
        called.append(f"B is better than A on {_and(out['better'])}")
    if out["worse"]:
        called.append(f"worse on {_and(out['worse'])}" if called else f"B is worse than A on {_and(out['worse'])}")
    if out["unclear"]:
        called.append(f"no clear difference on {_and(out['unclear'])}")
    if out["too_few"]:
        n = out["pairs"] or 0
        called.append(
            f"too few {items} on {_and(out['too_few'])} ({n} of the {P.MIN_PAIRS} needed)"
            if called
            else f"Too few {items} to call a difference: {n} of the {P.MIN_PAIRS} needed"
        )
    if out["no_interval"]:
        called.append(f"one value per run on {_and(out['no_interval'])}, so a difference without an interval")
    line = "; ".join(called) or "No measure is in both runs"
    out["line"] = line[0].upper() + line[1:] + "."
    loose = [
        m
        for m in metrics
        if m["state"] in ("INSUFFICIENT_EVIDENCE", "NO_INTERVAL")
        and isinstance((m.get("delta") or {}).get("mean"), (int, float))
    ]
    out.update(
        {
            w: [name(m) for m in loose if f(m["delta"]["mean"])]
            for w, f in (
                ("leans_better", lambda v: v > 1e-12),
                ("leans_worse", lambda v: v < -1e-12),
                ("leans_level", lambda v: abs(v) <= 1e-12),
            )
        }
    )
    bits = [
        *([f"B scores better on {_and(out['leans_better'])}"] if out["leans_better"] else []),
        *([f"B scores worse on {_and(out['leans_worse'])}"] if out["leans_worse"] else []),
        *([f"they score the same on {_and(out['leans_level'])}"] if out["leans_level"] else []),
    ]
    on = f"On these {out['pairs']} {items}" if out["pairs"] else "On these runs"
    out["lean"] = f"{on}, {'; '.join(bits)}." if bits else None
    return out


# --- comparability ---------------------------------------------------------------------------------------------------
def _metric_code(ref: dict, doc: dict) -> str | None:
    """'metric code' when two retrieval records were scored by different metric code. A record without
    metrics_code_sha256 matches only another one without it."""
    return "metric code" if ref.get("metrics_code_sha256") != doc.get("metrics_code_sha256") else None


def _fold(ref: dict, doc: dict, axis: set) -> str | None:
    """Why a run cannot be ranked with the reference run, or None: `runs diff` calls them not comparable, another
    instance type, or another harness unless the harness is on the subject axis."""
    d = lib_runs.diff_records(ref, doc)
    if d["verdict"] == "not comparable":
        return d["line"].removeprefix("not comparable: ")
    seen = {(r["part"], r["name"]) for r in d["rows"]}
    if ("compute", "instance_type") in seen:
        return "instance type"
    return "harness" if seen & lib_runs.HARNESS and "harness" not in axis else None


def board(
    reader, ref: str, metrics: tuple = (), subjects: tuple = (), since: str | None = None, *, keep: bool = False
) -> dict:
    """`bench show`: one row per run and subject of a suite's newest BOARD_RUNS runs, the reference first (the newest
    approved run, else the newest). A run that differs from it in a part that is not the subject goes to
    not_comparable. One run on PhysicalAI-AV data makes the whole board confidential (fail closed). keep (scenes()):
    each row keeps its subject's items (_data) and its run.json (_doc)."""
    since = _since(since)
    try:
        kind, suite, runs, notes = _find(reader, ref, since)
    except NotFound:
        if since is None:
            raise
        kind, suite, runs, notes = _find(reader, ref, None)  # the window holds none of its runs
        return {
            "kind": kind,
            "words": KINDS[kind]["words"],
            "suite": suite,
            "confidential": any(confidential(reader, kind, doc) for _, doc in runs),
            "reference": None,
            "approved": [],
            "metrics": [],
            "columns": column_words(kind),
            "rows": [],
            "not_comparable": [],
            "truncated": False,
            "notes": notes,
            "ui": [f"#/bench/{suite['id']}"],
        }
    stage, more = KINDS[kind]["stage"], len(runs) > BOARD_RUNS
    runs = runs[:BOARD_RUNS]
    approved = _approved(reader, notes)
    ref_id, ref_doc = next(((rid, doc) for rid, doc in runs if f"{stage}/{rid}" in approved), runs[0])
    axis = SUBJECT_AXIS.get(kind, set())
    rows, folded, present, newest = [], [], set(), {}  # newest: subject -> (run ID, run.json) of its first ranked row
    identity = _where(stage)[1] == "run.json"  # a retrieval record holds no identity of runs diff
    for rid, doc in sorted(runs, key=lambda x: x[0] != ref_id):
        res = _results(reader, kind, rid, doc)
        why = (
            None
            if rid == ref_id
            else _fold(ref_doc, doc, axis)
            if identity
            else _metric_code(ref_doc, doc)
            if kind == "retrieval"
            else None
        )
        notes += [f"{stage}/{rid}: {n}" for n in res["notes"]]
        against = res["against"] and {**res["against"], "approved": approved.get(res["against"]["run"], [])}
        for subj, data in sorted(res["subjects"].items()):
            if subjects and subj not in subjects:
                continue
            w = why
            if w is None and "harness" in axis:  # a subject keeps the harness of its first ranked run
                first = newest.setdefault(subj, (rid, doc))
                if first[0] != rid and (w := _fold(first[1], doc, set())):
                    w += f" (not that of {stage}/{first[0]}, the first ranked run of this subject)"
            present |= _present(data)
            (folded if w else rows).append(
                {
                    "run": f"{stage}/{rid}",
                    "date": layout.run_dt(rid),
                    "subject": subj,
                    "n": _n(data),
                    **_scenarios(kind, data),
                    "state": res["state"],
                    "against": against,
                    "reference": rid == ref_id,
                    "approved": approved.get(f"{stage}/{rid}", []),
                    "tags": subject_tags(subj),
                    "why": w,
                    "time": row_time(kind, doc, data),
                    **(
                        {"renderer": ", ".join(sorted(data.get("renderers") or ())) or None}
                        if kind == "library"
                        else {}
                    ),
                    "_data": data,
                    "_doc": doc,
                }
            )
    cols = _pick(kind, tuple(metrics), present)
    for r in rows + folded:
        r["values"] = {m: _summary(kind, r["_data"], m) for m in cols}
        if not keep:
            del r["_data"], r["_doc"]
    _mark_best(kind, rows, cols)
    return {
        "kind": kind,
        "words": KINDS[kind]["words"],
        "suite": suite,
        "confidential": any(confidential(reader, kind, doc) for _, doc in runs),
        "reference": f"{stage}/{ref_id}",
        "approved": approved.get(f"{stage}/{ref_id}", []),
        "metrics": [
            {"metric": m, **(measure(kind, m) or {}), **metric_words(kind, m, ref_doc.get("k")), **metric_bounds(m)}
            for m in cols
        ],
        "columns": column_words(kind),
        "rows": rows,
        "not_comparable": folded,
        "truncated": more,
        "notes": notes,
        "ui": [f"#/run/{_where(stage)[0]}/{stage}/{ref_id}"],
    }


# --- the scenes view and the ODD rows of a library board -------------------------------------------------------------
SCENE_ROLLOUTS = 5  # failing rollouts of one scenario and subject that the view names with their video folder
SCENES_WORDS = {
    "order": "One row per scenario, worst first: by the Wilson 95 % lower bound of the share of a subject's rollouts "
    "in it that did not pass, so 10 of 20 ranks above 1 of 2.",
    "cell": "Rollouts that did not pass, k of n: an event measure's rollouts with the event, and a gate's rollouts beyond the "
    "library's limit (a mean gate) or with the event (an upper95 gate). n counts only the rollouts with "
    "evidence of the measure: NO_MAP or NO_ACTORS when the scenario has none.",
    "pooled": "Each subject's rollouts of every comparable run of the board (one harness), so repeats of a scenario "
    "over batches add up. A launch that a batch took from an earlier one (--reuse) counts once.",
    "odd": "One row per ODD value of the library (key=value): the scenarios with it, and each measure per subject "
    "over their rollouts, as on the board.",
}


def _share(k: int, n: int) -> dict:
    """k of n rollouts of one scenario as a board cell, indicative under pairs.MIN_RATE_N rollouts."""
    rate, lo, hi = P.wilson(k, n)
    return {
        "n": n,
        "k": k,
        "mean": rate,
        "lower95": lo,
        "upper95": hi,
        "interval": "wilson",
        **({"indicative": True} if n < P.MIN_RATE_N else {}),
    }


def _part(data: dict, sids: set) -> dict:
    """A pooled subject on the rollouts of the scenarios sids, in the shape of a board row's data."""
    off = [w for k, ws in data["off"].items() if k[0] in sids for w in ws]
    return {
        "items": {k: v for k, v in data["items"].items() if k[0] in sids},
        "left_out": {w: off.count(w) for w in WITHOUT_EVIDENCE},
    }


def _fails(v: float, rule: dict | None) -> bool:
    """A failing rollout: the event (above 0) of an event measure or an upper95 gate, or beyond a mean gate's limit."""
    if rule is None or rule["stat"] == "upper95":
        return v > 0
    lim = rule["limit"]
    return v > lim["max"] if "max" in lim else v < lim["min"]


def _scene_cell(part: dict, metric: str, rule: dict | None = None) -> tuple[dict, list]:
    """(cell, the keys of its failing rollouts) of one scenario and subject, over the rollouts with evidence."""
    got = [(k, v[metric]) for k, v in part["items"].items() if metric in v]
    if not got:
        why = _no_evidence(part, metric)
        return {"n": 0, **({"state": why} if why else {})}, []
    bad = [k for k, x in got if _fails(x, rule)]
    return _share(len(bad), len(got)), bad


def _pool(rows: list[dict]) -> tuple[dict, dict, list[str]]:
    """(subject -> its rollouts over the comparable rows, scenario -> its ODD tags, the runs). The scenario stays
    first in an item key. A reused launch (--reuse) is in the runs.json of both batches: its rollouts count once,
    under the batch that ran it when that batch is a row too."""
    pooled, odd, runs, seen = {}, {}, [], set()
    for r in rows:
        data = r["_data"]
        runs += [r["run"]] if r["run"] not in runs else []
        for sid, tags in _odd(r["_doc"]).items():
            odd.setdefault(sid, tags)
        p = pooled.setdefault(r["subject"], {"items": {}, "off": {}, "rollouts": {}, "launches": {}, "gates": {}})
        for sid, rules in data["gates"].items():
            got = p["gates"].setdefault(sid, [])
            got += [x for x in rules if x not in got]
    # the launches that a row ran first, then those that it took (a stable sort)
    items = sorted(
        ((r, k, v) for r in rows for k, v in r["_data"]["items"].items()),
        key=lambda x: x[0]["_data"]["launches"].get(x[1][:2]) in x[0]["_data"]["taken"],
    )
    for r, (sid, rep, i), v in items:
        data, rid, p = r["_data"], r["run"].split("/", 1)[1], pooled[r["subject"]]
        key, launch = (sid, rid, rep, i), data["launches"].get((sid, rep))
        if launch and (r["subject"], launch, i) in seen:
            continue
        if launch:
            seen.add((r["subject"], launch, i))
        folder = layout.run_prefix("alpasim", launch, "artifacts") + "videos/" if launch else None
        p["items"][key] = v
        if (sid, rep, i) in data["off"]:
            p["off"][key] = data["off"][(sid, rep, i)]
        p["rollouts"][key] = (
            launch,
            folder + data["videos"][(sid, rep, i)] if folder and (sid, rep, i) in data["videos"] else None,
        )
        if launch:
            p["launches"].setdefault(sid, {})[launch] = folder
    return pooled, odd, runs


def _scene_row(sid: str, tags: list, pooled: dict, events: list[str]) -> tuple[tuple, dict]:
    """(its rank, the row) of one scenario. The cells sit under measures, not values: redact() drops values whole,
    and a confidential cell keeps n and its state. rank: the worst cell's Wilson lower bound and share."""
    row, rank = {"scenario": sid, "odd": tags, "subjects": {}, "worst": None}, ((-1.0, -1.0), None, None)
    for subj, p in sorted(pooled.items()):
        part = _part(p, {sid})
        if not part["items"]:
            continue
        failed, cells, gates = {}, {}, []
        for m in events:
            cells[m], keys = _scene_cell(part, m)
            for k in keys:
                failed.setdefault(k, []).append(m)
        for rule in p["gates"].get(sid, []):
            cell, keys = _scene_cell(part, rule["metric"], rule)
            gates.append({**rule, **cell})
            for k in keys:
                failed.setdefault(k, []).append(f"{rule['metric']} ({rule['stat']} gate)")
        for name, c in [*cells.items(), *((f"{g['metric']} ({g['stat']} gate)", g) for g in gates)]:
            if c.get("lower95") is not None and (c["lower95"], c["mean"]) > rank[0]:
                rank = ((c["lower95"], c["mean"]), subj, name)
        row["subjects"][subj] = {
            "n": len(part["items"]),
            "measures": cells,
            "gates": gates,
            "left_out": {w: k for w, k in part["left_out"].items() if k},
            "launches": [{"run": f"alpasim/{x}", "videos": v} for x, v in sorted(p["launches"].get(sid, {}).items())],
            "failing": [
                {
                    "run": f"alpasim/{p['rollouts'][k][0]}" if p["rollouts"][k][0] else None,
                    "batch": f"{KINDS['library']['stage']}/{k[1]}",
                    "repeat": k[2],
                    "rollout": k[3],
                    "video": p["rollouts"][k][1],
                    "fails": names,
                }
                for k, names in sorted(failed.items(), key=lambda x: x[0])[:SCENE_ROLLOUTS]
            ],
        }
    if rank[1] is not None and rank[0][1] > 0:  # a share above 0: the cell has a failing rollout
        row["worst"] = {"subject": rank[1], "measure": rank[2], "lower95": rank[0][0]}
    return rank[0], row


def scenes(reader, ref: str, metrics: tuple = (), subjects: tuple = (), since: str | None = None) -> dict:
    """`bench show --scenes`: a library board's rollouts, one row per scenario, worst first, and one row per ODD value.
    A scenario whose launches all failed has no row (the batch page names their causes)."""
    b = board(reader, ref, metrics, subjects, since, keep=True)
    if b["kind"] != "library":
        raise BadKey(f"--scenes: a library suite only (its items are rollouts of scenarios), not a {b['kind']} suite")
    pooled, odd, runs = _pool(b["rows"])
    events = [m["metric"] for m in b["metrics"] if m.get("kind") == "event"]
    ranked = [
        _scene_row(sid, odd.get(sid, []), pooled, events)
        for sid in sorted({k[0] for p in pooled.values() for k in p["items"]})
    ]
    rows = [r for _, r in sorted(ranked, key=lambda x: (-x[0][0], -x[0][1], x[1]["scenario"]))]
    by_odd = []
    for tag in sorted({t for r in rows for t in r["odd"]}):
        sids = {r["scenario"] for r in rows if tag in r["odd"]}
        cells = {}
        for subj, p in sorted(pooled.items()):
            part = _part(p, sids)
            if part["items"]:
                cells[subj] = {
                    "n": len(part["items"]),
                    **_scenarios("library", part),
                    "values": {m["metric"]: _summary("library", part, m["metric"]) for m in b["metrics"]},
                }
        by_odd.append({"odd": tag, "scenarios": len(sids), "subjects": cells})
    return {
        "view": "scenes",
        "kind": b["kind"],
        "words": b["words"],
        "suite": b["suite"],
        "confidential": b["confidential"],
        "reference": b["reference"],
        "approved": b["approved"],
        "runs": runs,
        "subjects": sorted(pooled),
        "metrics": b["metrics"],
        "columns": {**b["columns"], **SCENES_WORDS},
        "order": "worst first",
        "rows": rows,
        "odd": by_odd,
        "not_comparable": [{k: r[k] for k in ("run", "subject", "why")} for r in b["not_comparable"]],
        "truncated": b["truncated"],
        "notes": b["notes"],
        "ui": [f"#/run/{_where(KINDS['library']['stage'])[0]}/{r}" for r in runs] or [f"#/bench/{b['suite']['id']}"],
    }


def row_time(kind: str, doc: dict, data: dict) -> dict | None:
    """A board row's time, no price (the cost model multiplies it). A time is no result value, so it stays on a
    confidential board. A reused launch's hours are those of the batch that ran it. Another kind counts its run, so a
    run with two subjects shows its hours on each row."""
    if kind == "library":
        t = lib_runs.time_total(data.get("times") or [])
        return {**t, "wall_s": t["span_s"], "reused": data.get("reused") or 0}
    if _where(KINDS[kind]["stage"])[1] != "run.json":
        return None
    t = lib_runs.time_total([RM.run_time(doc)])
    return {**t, "wall_s": t["run_s"] if t["runs"] else None}


def _record(reader, stage: str, run_id: str) -> dict:
    """A run's run.json, or the result file that is its record (retrieval)."""
    where, record = _where(stage)
    if record == "run.json":
        return reader.run_json(where, stage, run_id)
    return reader.json_object(where, reader.run_base(where, stage, run_id) + record)


def _side(ref: str) -> dict:
    d, rid = prefixes.parse_ref(ref)
    if d not in STAGE_KIND:
        raise BadKey(f"{d}/{rid}: a run of {', '.join(sorted(STAGE_KIND))}")
    return {"ref": f"{d}/{rid}", "stage": d, "run_id": rid, "kind": STAGE_KIND[d]}


def _state(e: dict) -> str:
    if e["state"] == "INSUFFICIENT_EVIDENCE":
        return e["state"]
    lo, hi = e["delta"]["lower95"], e["delta"]["upper95"]
    return "BETTER" if lo is not None and lo > 0 else "WORSE" if hi is not None and hi < 0 else "UNCLEAR"


def _verdict(changes: list[str]) -> str:
    if len(changes) == 1:
        return f"attributable: yes (1 change: {changes[0]})"
    return f"confounded: {len(changes)} changes ({', '.join(changes)})"


def compare(reader, a: str, b: str | None = None, subjects: tuple = (), metrics: tuple = ()) -> dict:
    """`bench compare`: B against A, paired on the same items of their common subjects (or of two --subject values).
    Not comparable stops before any result file is read."""
    subjects = tuple(dict.fromkeys(subjects))
    if len(subjects) > 2:
        raise BadKey("--subject: at most two (A's, then B's)")
    A, B = _side(a), _side(b or a)
    same = A["ref"] == B["ref"]
    if same and len(subjects) != 2:
        raise BadKey("one run: name its two subjects (--subject A --subject B)")
    for s in (A, B) if not same else (A,):
        s["doc"] = _record(reader, s["stage"], s["run_id"])
        if not _ours(s["doc"], s["stage"], s["run_id"]):
            raise NotFound(f"{s['ref']}: its {_where(s['stage'])[1]} names another run")
        s["suite"] = suite_of(s["kind"], s["doc"])
        if s["suite"] is None and s["kind"] == "library" and _train(s["doc"]):
            mine = hints.cmd(["flywheel", "mine", s["ref"]])
            raise BadKey(f"{s['ref']}: a batch of a train library is no suite (mine its failures: {mine})")
        if s["suite"] is None:
            raise BadKey(f"{s['ref']} is no run of a {s['kind']} suite ({hints.cmd(['flywheel', 'bench', 'list'])})")
    if same:
        B.update(doc=A["doc"], suite=A["suite"])
    kind = A["kind"]
    sa, sb = (subjects * 2)[:2] if subjects else (None, None)
    out = {
        "kind": kind,
        "suite": A["suite"],
        "confidential": any(confidential(reader, s["kind"], s["doc"]) for s in (A, B)),
        "a": {"ref": A["ref"], "subject": sa, "started": _started(A["run_id"]), **_run_facts(A["doc"])},
        "b": {"ref": B["ref"], "subject": sb, "started": _started(B["run_id"]), **_run_facts(B["doc"])},
        "newer": None if same else "a" if A["run_id"] > B["run_id"] else "b",
        "metrics": [],
        "notes": [],
        "ui": list(dict.fromkeys(f"#/run/{_where(s['stage'])[0]}/{s['stage']}/{s['run_id']}" for s in (A, B))),
    }
    if A["suite"]["id"] != B["suite"]["id"]:
        pa, pb = dict(A["suite"]["parts"]), dict(B["suite"]["parts"])
        diff = (
            ["kind"]
            if A["kind"] != B["kind"]
            else [
                *(["name"] if A["suite"]["name"] != B["suite"]["name"] else []),
                *(k for k in dict.fromkeys([*pa, *pb]) if pa.get(k) != pb.get(k)),
            ]
        )
        return {**out, "comparable": False, "line": f"not comparable: different suite ({', '.join(diff)})"}
    # One subject on two runs: whatever changed is compared (the harness too). Two subjects bring their axis changes
    axis = SUBJECT_AXIS.get(kind, set()) if sa != sb else {"harness"}
    identity = _where(A["stage"])[1] == "run.json"
    d = None if same or not identity else lib_runs.diff_records(A["doc"], B["doc"])
    why = (
        _fold(A["doc"], B["doc"], axis)
        if d is not None
        else _metric_code(A["doc"], B["doc"])
        if kind == "retrieval" and not same
        else None
    )
    if d:
        out["diff"] = {k: d[k] for k in ("verdict", "line", "changes", "rows")}
        out["a"]["identity"], out["b"]["identity"] = d["a"]["identity"], d["b"]["identity"]
        out["notes"] += d["notes"]
    if why:
        return {**out, "comparable": False, "line": f"not comparable: {why}"}
    if not identity and not same:
        line = (
            f"comparable: the same eval set{' and index' if sa == sb else ', another index'}; not recorded: "
            "whether the index's clips and captions or the search runtime's code changed between the runs"
        )
    else:
        line = (
            _verdict(["subject"])
            if same
            else d["line"]
            if sa == sb
            else _verdict(["subject", *(c for c in d["changes"] if c not in axis)])
        )
    # judge scores of two score contracts mean different things: never paired
    refused = set()
    if kind == "open-loop" and not same:
        ca, cb = (MC.judge_contracts(_params(s["doc"])) for s in (A, B))
        off = sorted(k for k in ca if ca[k] and cb[k] and ca[k] != cb[k])
        refused = {n for n, e in CONTRACT["judge"]["metrics"].items() if MC.JUDGE_CHECKPOINTS[e["checkpoint"]] in off}
        out["notes"] += [
            f"judge {k.upper()} scores not compared: the score contracts differ ({ca[k][:12]}, {cb[k][:12]})"
            for k in off
        ]
    ra = _results(reader, kind, A["run_id"], A["doc"])
    rb = ra if same else _results(reader, kind, B["run_id"], B["doc"])
    read = list(dict.fromkeys(f"{s['ref']}: {n}" for s, r in ((A, ra), (B, rb)) for n in r["notes"]))
    out["notes"] += read
    cause = "".join(f"; {n}" for n in read)  # a missing or unreadable result file is often why a subject is missing
    for s, r, subj in ((A, ra, sa), (B, rb, sb)):
        if subj is not None and subj not in r["subjects"]:
            raise BadKey(
                f"{s['ref']} has no subject {subj[:80]!r} (it has: {', '.join(sorted(r['subjects'])) or '-'})" + cause
            )
    couples = [(sa, sb)] if subjects else [(x, x) for x in sorted(set(ra["subjects"]) & set(rb["subjects"]))]
    if not couples:
        raise BadKey("no subject is in both runs: name A's and B's (--subject A --subject B)" + cause)
    da, db = ([r["subjects"][c[i]] for c in couples] for r, i in ((ra, 0), (rb, 1)))
    out["a"].update(n=sum(_n(x) or 0 for x in da), state=ra["state"], against=ra["against"])
    out["b"].update(n=sum(_n(x) or 0 for x in db), state=rb["state"], against=rb["against"])
    present = set.intersection(*(set().union(*map(_present, xs)) for xs in (da, db)))
    out["evidence"] = [
        {"side": w, "state": why, "rollouts": k, "of": sum(_n(x) or 0 for x in xs), "words": EVIDENCE_WORDS[why]}
        for w, xs in (("a", da), ("b", db))
        for why in WITHOUT_EVIDENCE
        if (k := sum((x.get("left_out") or {}).get(why, 0) for x in xs))
    ]
    odd = _odd(A["doc"]) if kind == "library" else {}
    policy = _policy(reader, A, B, rb) if kind == "library" and not same and not subjects else {}
    labels = {(s if s == t else f"{s} vs {t}"): (x, y) for (s, t), x, y in zip(couples, da, db)}
    for m in _pick(kind, tuple(metrics), present):
        if m.split("@", 1)[0] in refused:
            continue
        meas = measure(kind, m) or {}
        if not KINDS[kind]["items"]:  # one value per run and subject: a difference, no interval
            sign = 1 if meas.get("direction") == "higher" else -1
            for (s, t), xa, xb in zip(couples, da, db):
                va, vb = xa["values"].get(m), xb["values"].get(m)
                delta = None if va is None or vb is None else sign * (vb - va)
                out["metrics"].append(
                    {
                        "metric": m,
                        "subject": s if s == t else f"{s} vs {t}",
                        **meas,
                        **metric_words(kind, m, A["doc"].get("k")),
                        **metric_bounds(m),
                        "pairs": None,
                        "mean_a": va,
                        "mean_b": vb,
                        "delta": {"mean": delta, "lower95": None, "upper95": None},
                        "state": "MISSING" if delta is None else "NO_INTERVAL",
                    }
                )
            continue
        pairs = []  # the items of every couple, as the relative gate pools its drivers
        for (s, t), xa, xb in zip(couples, da, db):
            ia, ib = xa["items"], xb["items"]
            label = s if s == t else f"{s} vs {t}"
            pairs += [
                {"scenario": k[0], "driver": label, "repeat": k[1], "rollout": k[2], "b": ia[k][m], "c": ib[k][m]}
                for k in sorted(ia.keys() & ib.keys(), key=str)
                if m in ia[k] and m in ib[k]
            ]
        rule = {
            "tier": "advisory",
            "stat": "new_events" if meas["kind"] == "event" else "mean_delta",
            "max_drop": 0.0,
            **meas,
        }
        e = {k: v for k, v in P.evaluate(m, rule, pairs, odd).items() if k not in ("tier", "stat", "max_drop", "value")}
        if kind != "library":  # no rollout of a scene: only a rate's own count decides
            e.pop("scenarios", None)
            e["indicative"] = meas["kind"] == "event" and len(pairs) < P.MIN_RATE_N
        if isinstance(e.get("delta"), dict):
            dl = e["delta"]
            dl["lower95"], dl["upper95"] = _bounded(m, dl.get("lower95"), dl.get("upper95"), delta=True)
            if dl["lower95"] is not None and len(pairs) < P.MIN_PAIRS:
                dl["small_n"] = True
        e.update(
            state=_state(e), mean_a=P.mean_ci([p["b"] for p in pairs])[0], mean_b=P.mean_ci([p["c"] for p in pairs])[0]
        )
        for f in (x for w in ("pass_to_fail", "fail_to_pass") for x in (e.get("flips") or {}).get(w, [])):
            xa, xb = labels[f["driver"]]  # the flip's rollout videos
            f.update(
                launch_a=xa.get("launches", {}).get((f["scenario"], f["repeat"])),
                launch_b=xb.get("launches", {}).get((f["scenario"], f["repeat"])),
            )
        if odd:
            e["by_condition"] = _by_condition(pairs, odd, 1 if meas["direction"] == "higher" else -1, e.get("flips"))
        if m in policy:
            e["policy"] = policy[m]
        e.update(metric_words(kind, m, A["doc"].get("k")), **metric_bounds(m))
        out["metrics"].append(e)
    if kind == "library":
        out["own"] = _own(da, db)
    return {**out, "comparable": True, "line": line, "summary": _summary_of(kind, out["metrics"])}


OWN_WORDS = (
    "the batch's own measure, not AlpaSim's: the driver's comfort minus the log's over each rollout's scored window "
    "(one estimator); lower is smoother; advisory, no gate reads it"
)


def _own(da: list, db: list) -> list[dict]:
    """The batch's own measures in a library head-to-head: B - A with its 95 % t interval. No state: no gate reads
    them, and lower is only smoother."""
    rows = []
    for m in AL.OWN_MEASURES:
        pairs = [
            (xa["own"][k][m], xb["own"][k][m])
            for xa, xb in zip(da, db)
            for k in sorted(xa.get("own", {}).keys() & xb.get("own", {}).keys(), key=str)
            if m in xa["own"][k] and m in xb["own"][k]
        ]
        if not pairs:
            continue
        mean, lo, hi = P.mean_ci([b - a for a, b in pairs])
        rows.append(
            {
                "measure": m,
                "pairs": len(pairs),
                "mean_a": P.mean_ci([a for a, _ in pairs])[0],
                "mean_b": P.mean_ci([b for _, b in pairs])[0],
                "delta": {"mean": mean, "lower95": lo, "upper95": hi},
                "words": OWN_WORDS,
            }
        )
    return rows


def batch_own(reader, run_id: str) -> dict:
    """`runs show alpasim-batch/<run-id> --own`: the batch's own measures, the numbers under values so that redact()
    drops them."""
    doc = _record(reader, "alpasim-batch", run_id)
    if not _ours(doc, "alpasim-batch", run_id):
        raise NotFound(f"alpasim-batch/{run_id}: its run.json names another run")
    head = AL.OWN_COLUMNS[:6]  # the subject, the measure and the counts: no value
    rows = [
        {**{k: r[k] for k in head}, "values": {k: r[k] for k in AL.OWN_COLUMNS[6:]}}
        for r in AL.own_stats(lib_runs.batch_runs(reader, run_id))
    ]
    return {
        "run": f"alpasim-batch/{run_id}",
        "confidential": confidential(reader, "library", doc),
        "note": AL.OWN_NOTE,
        "rows": rows,
    }


def _run_facts(doc: dict) -> dict:
    """A run's time and compute (no result value)."""
    c = doc.get("compute") if isinstance(doc.get("compute"), dict) else {}
    it = c.get("instance_type")
    return {
        "duration_s": _count(doc.get("duration_s")),
        "instance_type": it if isinstance(it, str) else None,
        "gpus": len(RM._dicts(c.get("gpus"))) or None,
    }


def _by_condition(pairs: list[dict], odd: dict, sign: int, flips: dict | None) -> list[dict]:
    """The paired delta of one metric per ODD tag (better is positive), and its flips: where a subject gets worse
    while the mean stays flat."""
    out = []
    for tag in sorted({t for p in pairs for t in odd.get(p["scenario"], [])}):
        xs = [sign * (p["c"] - p["b"]) for p in pairs if tag in odd.get(p["scenario"], [])]
        m, lo, hi = P.mean_ci(xs)
        n = sum(tag in f["odd"] for w in ("pass_to_fail", "fail_to_pass") for f in (flips or {}).get(w, []))
        out.append({"odd": tag, "pairs": len(xs), "delta": {"mean": m, "lower95": lo, "upper95": hi}, "flips": n})
    return out


def _policy(reader, A: dict, B: dict, rb: dict) -> dict:
    """{metric: {tier, stat, max_drop, state}} of B's gate.json when B was gated against A, else {}."""
    if not (rb["against"] and rb["against"]["run"] == A["ref"]):
        return {}
    key = layout.run_prefix(B["stage"], B["run_id"], "artifacts") + "gate.json"
    reader.check_key("gpu", key)
    # the batch writes it before its end: kept once the batch no longer changes
    g = reader.get_json("gpu", key, ttl=KEEP) if lib_runs.run_done(B.get("doc")) else reader.read_json("gpu", key)
    rules = g.get("metrics") if isinstance(g, dict) and not g.get("_unreadable") else None
    return (
        {
            r["metric"]: {k: r.get(k) for k in ("tier", "stat", "max_drop", "state")}
            for r in rules
            if isinstance(r, dict) and isinstance(r.get("metric"), str)
        }
        if isinstance(rules, list)
        else {}
    )


def _strip(x, keys: set):
    """x without the keys at any depth."""
    if isinstance(x, dict):
        return {k: _strip(v, keys) for k, v in x.items() if k not in keys}
    return [_strip(v, keys) for v in x] if isinstance(x, list) else x


def _redacted() -> str:
    return f"PhysicalAI-AV data: the values are in {hints.cmd('ui')} and on the desktop"


def redact(d: dict) -> dict:
    """A confidential suite's data without VALUE_KEYS at any depth. The scenes view's rows go by scenario ID: worst
    first is a reading of the values."""
    if not d.get("confidential"):
        return d
    out = {**_strip(d, VALUE_KEYS), "redacted": _redacted()}
    if d.get("view") == "scenes":
        out.update(rows=sorted(out["rows"], key=lambda r: r["scenario"]), order="scenario")
    return out


def redact_record(reader, where: str, d: str, doc):
    """For `runs show`: a confidential retrieval eval's record without its scores. Its k stays: it is the top K, a
    setting, not the k of a rate."""
    spec = KINDS["retrieval"]
    res = doc.get("result") if isinstance(doc, dict) else None
    if (where, d) != (spec["where"], spec["stage"]) or res is None or not confidential(reader, "retrieval", res):
        return doc
    return {**doc, "result": _strip(res, (VALUE_KEYS - {"k"}) | EVAL_SCORE_KEYS), "redacted": _redacted()}
