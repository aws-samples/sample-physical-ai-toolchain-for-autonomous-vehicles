"""The Results of training and bench runs: auto-label training, AlpaGym, benches, SFT, Alpamayo export and 2 Edge."""

from __future__ import annotations

import re

from pipeline_cli.core import hints
from pipeline_cli.lib import launch as lib_launch
from pipeline_cli.ui.common import (
    _REGION_PAT,
    _inputs,
    as_profile,
    aws_profile,
    repo,
    run_folder_of,
)
from pipeline_cli.ui.results_words import (
    RESULT_MAX,
    VIDEO_LIST,
    _BUCKET_NAME,
    _ands,
    _clean,
    _count,
    _finite,
    _g4,
    _gain,
    _headline,
    _hex,
    _lower_at,
    _map_rows,
    _n,
    _ok_doc,
    _short,
    _unreadable_note,
    fmt_s,
    lamp_of,
)


def read_autolabel_train(docs: dict, ctx: dict) -> dict:
    """`launch autolabel-train`: mAP before → after training per IoU, and the frames not reviewed of a label set."""
    m = docs.get("metrics.json")
    if not isinstance(m, dict) or m.get("_unreadable"):
        return {"status": {"kind": "unknown", "word": "Not readable"}, "notes": [_unreadable_note("metrics.json")]}
    rows = _map_rows(m)
    head = _headline(rows)
    f3 = lambda v: "—" if v is None else f"{v:.3f}"  # noqa: E731
    items = [
        {
            "name": f"IoU {t}",
            "status": _gain(b, f, short=True),
            "cells": [f3(b), f3(f), "—" if b is None or f is None else f"{f - b:+.3f}"],
        }
        for t, b, f in rows
    ]
    g = _gain(head[1], head[2]) if head else {"kind": "unknown", "word": "No mAP"}
    status = {**g, "word": f"{g['word']} at IoU {head[0]}"} if g["kind"] != "unknown" else g
    # Lower at another IoU (a stricter 3D fit) is a caution, so it does not read as promotable
    lower = _lower_at(rows)
    if g["kind"] == "ok" and lower:
        better = [t for t, b, f in rows if _gain(b, f)["kind"] == "ok"]
        status = {"kind": "caution", "word": f"Better at IoU {_ands(better)} · lower at {_ands(lower)}"}
    facts = [["Eval frames", _count(m.get("eval_frames"))]]
    prep = docs.get("preparation_stats.json")
    prep = prep if isinstance(prep, dict) and not prep.get("_unreadable") else {}
    facts.append(["Training frames", _count(prep.get("train_frames"))])
    # On a label set (LABELS_S3), unreviewed frames go into neither training nor eval (prepare_training_data.py)
    inp = m.get("input") if isinstance(m.get("input"), dict) else {}
    labelled = inp.get("source") == "reviewed-labels" or any(
        isinstance(e, dict) and e.get("name") == "reviewed-labels" for e in _inputs(ctx.get("doc"))
    )
    notes = []
    about = []
    if labelled:
        seqs = prep.get("per_sequence") if isinstance(prep.get("per_sequence"), dict) else {}
        counts = [_count(s.get("frames_not_reviewed")) for s in seqs.values() if isinstance(s, dict)]
        facts.append(
            [
                "Frames not reviewed",
                sum(c for c in counts if c is not None) if any(c is not None for c in counts) else None,
            ]
        )
        # what a reviewed label set means goes in the ⓘ (the fact above gives the count)
        about.append("Trained on a reviewed label set: frames nobody reviewed are left out of training and evaluation")
    facts.append(["IoU method", m.get("iou_method") if isinstance(m.get("iou_method"), str) else None])
    if isinstance(m.get("data_terms"), str):
        notes.append(m["data_terms"])
    if isinstance(docs.get("preparation_stats.json"), dict) and docs["preparation_stats.json"].get("_unreadable"):
        notes.append(_unreadable_note("preparation_stats.json"))
    return {
        "status": status,
        "facts": [[k, v] for k, v in facts if v is not None],
        "columns": ["IoU threshold", "Baseline mAP", "Fine-tuned mAP", "Change"],
        "items": items,
        "notes": notes,
        **({"about": about} if about else {}),
    }


def line_autolabel_train(m) -> dict | None:
    head = _headline(_map_rows(m)) if isinstance(m, dict) and not m.get("_unreadable") else None
    if not head or head[1] is None or head[2] is None:
        return None
    # The listing's column is narrow: a short word, and a wrap only after the arrow (\u00a0)
    g = _gain(head[1], head[2], short=True)
    rows = _map_rows(m)
    lower = _lower_at(rows)
    if g["kind"] == "ok" and lower:
        better = [t for t, b, f in rows if _gain(b, f)["kind"] == "ok"]
        g = {"kind": "caution", "word": f"Better at IoU {_ands(better)} · lower at {_ands(lower)}"}
        # the lower threshold's row, so the numbers back the word
        head = next(r for r in rows if r[0] == lower[0])
    return {
        **g,
        "text": f"mAP@{head[0]} {head[1]:.3f}\u00a0→ {head[2]:.3f}",
    }


# --- AlpaGym: the Cosmos-RL step lines of alpagym.log, read as scripts/track.py reads them for MLflow
TRK = repo.load("scripts/track.py")
# not a training value
ALPAGYM_SKIP = ("iteration_time",)


def _alpagym_series(doc) -> dict[str, list[tuple[int, float]]]:
    text = doc.get("text") if isinstance(doc, dict) and isinstance(doc.get("text"), str) else ""
    out: dict[str, list[tuple[int, float]]] = {}
    for k, v, step in TRK.alpagym_metrics(text.splitlines()):
        if k not in ALPAGYM_SKIP:
            out.setdefault(k, []).append((step, v))
    return {k: sorted(v) for k, v in out.items()}


def _alpagym_reward(series: dict) -> list[tuple[int, float]]:
    return series.get("reward_mean") or series.get("reward") or []


ALPAGYM_WORDS = {"kl": "KL", "lr": "learning rate", "std": "std", "grad": "gradient"}
# Fewer steps get the neutral mark: the change is not learning. The smoke experiment trains PAI_ALPAGYM_SMOKE_STEPS
# (bin/lib/alpagym.sh).
FEW_STEPS = 20
# Text-completion values: AlpaGym's policy writes no text, so they stay constant. Left out while they do not change
ALPAGYM_FIXED = ("entropy", "effective_entropy", "completion_length_mean", "completion_length_max")
ALPAGYM_LOSS = (
    "The policy loss, about −(advantage × ratio): its sign follows the advantage of the step's rollouts, so it need "
    "not fall"
)
ALPAGYM_HINTS = {
    "average_loss": ALPAGYM_LOSS,
    "max_loss": ALPAGYM_LOSS,
    "reward_std": "The spread of the rewards of the step's rollouts: 0 when they got the same reward or there was one",
}


def _alpagym_name(k: str) -> str:
    """reward_mean -> Reward mean, kl -> KL"""
    s = " ".join(ALPAGYM_WORDS.get(w, w) for w in k.split("_") if w)
    return s[:1].upper() + s[1:]


def _same_places(a: float, b: float) -> tuple[str, str]:
    """Two values with the same decimals (0.40 → 0.61), so neither reads as rounder"""
    sa, sb = _g4(a), _g4(b)
    if "e" in sa + sb:
        return sa, sb
    d = max(len(x.partition(".")[2]) for x in (sa, sb))
    return f"{a:.{d}f}", f"{b:.{d}f}"


def _alpagym_few(reward: list[tuple[int, float]]) -> bool:
    """Whether the span from the first to the last logged step is under FEW_STEPS"""
    return reward[-1][0] - reward[0][0] + 1 < FEW_STEPS


def read_alpagym(docs: dict, ctx: dict) -> dict:
    """`launch alpagym`: the reward at the first and the last logged step. A reward that did not rise is negative, not
    failed: the training ran."""
    doc = docs.get("alpagym.log")
    if isinstance(doc, dict) and doc.get("_unreadable"):
        return {"status": {"kind": "unknown", "word": "Not readable"}, "notes": [_unreadable_note("alpagym.log")]}
    series = _alpagym_series(doc)
    reward = _alpagym_reward(series)
    if not reward:
        return {
            "status": {"kind": "idle", "word": "No reward logged"},
            "notes": ["alpagym.log has no training step line with a reward"],
        }
    (s0, r0), (s1, r1) = reward[0], reward[-1]
    rose, few = r1 > r0, _alpagym_few(reward)
    a, b = _same_places(r0, r1)
    status = (
        {"kind": "idle", "word": "Too few steps to show learning"}
        if few
        else {"kind": "ok", "word": f"Reward {a} → {b}"}
        if rose
        else {"kind": "negative", "word": f"Reward did not rise: {a} → {b}"}
    )
    # config_steps: the step count of the composed config (run_alpagym.sh)
    params = (ctx.get("doc") or {}).get("params")
    steps = str(params.get("config_steps") or "") if isinstance(params, dict) else ""
    of = int(steps) if steps.isdigit() and int(steps) >= s1 else None
    count = f"{s1} of {of}" if of else str(s1)
    trained = f"{count} step{'' if count == '1' else 's'}"
    said = (
        "The job ran, but that is too few steps to show learning."
        if few
        else f"Its driving reward rose from {a} to {b}."
        if rose
        else f"Its driving reward did not rise: {a} at the first step, {b} at the last."
    )
    at = lambda v, s: dict(v).get(s)  # noqa: E731
    pair = lambda v: (  # noqa: E731
        list(_same_places(at(v, s0), at(v, s1)))
        if at(v, s0) is not None and at(v, s1) is not None
        else [_g4(at(v, s0)), _g4(at(v, s1))]
    )
    detail = [
        {"name": _alpagym_name(k), **({"hint": ALPAGYM_HINTS[k]} if k in ALPAGYM_HINTS else {}), "cells": pair(v)}
        for k, v in series.items()
        if v is not reward and not (k in ALPAGYM_FIXED and len({x for _, x in v}) == 1)
    ]
    return {
        "status": status,
        "lead": [
            f"AlpaGym trained the model in AlpaSim for {trained} of reinforcement learning. {said}",
            "The reward scores the drives of the training. It does not show whether the trained model drives better: "
            "for that, drive the base and the trained model in AlpaSim on the same scenes, ones that it did not train "
            "on.",
        ],
        "facts": [
            ["Steps trained", count],
            ["Driving reward", f"{a} → {b} from step {s0} to {s1}, higher is better"],
        ],
        "blocks": [
            {
                "title": "Training details",
                "columns": ["Metric", f"At step {s0}", f"At step {s1}"],
                "items": detail,
                "about": [
                    "The other values of AlpaGym's training step lines, at the first and the last logged step. They "
                    "say how the training ran, not how well the model drives"
                ],
            }
        ]
        if detail
        else [],
        "about": [
            "The reward of AlpaGym's training step lines in alpagym.log, at the first and the last logged step. A run "
            f"of fewer than {FEW_STEPS} steps has the neutral mark: its reward change is not learning"
        ],
    }


def line_alpagym(doc) -> dict | None:
    """Training's RL Outcome: read_alpagym's mark."""
    reward = _alpagym_reward(_alpagym_series(doc))
    if not reward:
        return None
    (s0, r0), (s1, r1) = reward[0], reward[-1]
    a, b = _same_places(r0, r1)
    rose = r1 > r0
    return {
        "kind": "idle" if _alpagym_few(reward) else "ok" if rose else "negative",
        "word": "Too few steps" if _alpagym_few(reward) else "Reward rose" if rose else "Reward did not rise",
        "text": f"{a} → {b} over steps {s0}–{s1}",
    }


# The Alpamayo 2 Super cost bench (scripts/alpamayo2super_bench.sh). The bench does not check its one inference.
BENCH_LORA = "result2-lora.json"
BENCH_INFER_LOG = "infer.log"
COST_BENCH_VERSION = "2"  # 2sft (the recipe) writes into the same folder (ALPAMAYO_STAGES)
BENCH_LIMIT = (
    "A bench measures cost, not driving: no car drives in it, so it makes no video, and the loss of a few steps shows "
    "no learning. Validation measures how a model drives"
)
BENCH_NEXT = "To compare GPU types, plan the same bench on another type"
# The rerun of a bench that ran out of GPU memory
BENCH_BIGGER = "Plan the same bench on a GPU type with more memory: put the type in place of <type>"


def _bench_size(sps: float, gpus: int | None) -> str:
    """The time of 1,000 steps, and its GPU-hours when the GPU count is known."""
    s = sps * 1000
    if not gpus:
        return f"about {fmt_s(s)}"
    gh = s / 3600 * gpus
    hours = f"{gh:.0f}" if gh >= 10 else f"{gh:.1f}" if gh >= 1 else f"{gh:.2f}"
    return f"about {fmt_s(s)} on {'one GPU' if gpus == 1 else f'{gpus} GPUs'}, {hours} GPU-hours"


def _bench_again(ctx: dict, version: str | None = None) -> list[str]:
    """The plan line of the same bench on another GPU type. A folder shared with the cost bench gives the recipe's
    version."""
    stage = (run_folder_of(ctx.get("prefix")) or {}).get("stage")
    vs = [v for v, st in lib_launch.ALPAMAYO_STAGES.items() if st == stage and v != COST_BENCH_VERSION]
    v = version or (vs[0] if len(vs) == 1 else None)
    return [hints.cmd(["launch", "alpamayo-bench"], alpamayo_version=v, types="<type>")] if v else []


def _recipe_status(r: dict) -> dict:
    """The Outcome of an SFT recipe bench's result.json."""
    sps, part, rc = _finite(r.get("sec_per_step")), _finite(r.get("sec_per_step_partial")), r.get("rc")
    if r.get("oom") is True:
        return {"kind": "failed", "word": "Out of memory"}
    if isinstance(rc, int) and not isinstance(rc, bool) and rc != 0:
        return {"kind": "failed", "word": f"Exit {rc}"}
    if sps is not None:
        return {"kind": "ok", "word": f"{sps:g} s/step"}
    if part is not None:
        return {"kind": "caution", "word": f"{part:g} s/step, partial"}
    return {"kind": "unknown", "word": "No steps measured"}


def _lora_status(r: dict) -> dict:
    """The Outcome of result2-lora.json: out of memory is a finding (the bench goes on), another error a failure."""
    if r.get("ok") is not True:
        err = r.get("error") if isinstance(r.get("error"), str) else ""
        oom = "OutOfMemoryError" in err or "out of memory" in err.lower()
        return (
            {"kind": "caution", "word": "Out of memory"} if oom else {"kind": "failed", "word": "Training step failed"}
        )
    sps = _finite(r.get("sec_per_step"))
    return {"kind": "ok", "word": f"{sps:g} s/step"} if sps is not None else {"kind": "unknown", "word": "No steps"}


def line_bench(r, *more) -> dict | None:
    """The run list's Outcome of a bench, from result.json or result2-lora.json (which alone has "ok")."""
    if not _ok_doc(r):
        return None
    if "ok" in r:
        peak = _finite(r.get("peak_mem_gb"))
        return {**_lora_status(r), "text": "LoRA on one GPU" + (f", {peak:g} GB peak memory" if peak else "")}
    n = _finite(r.get("ngpu"))
    return {**_recipe_status(r), "text": "SFT recipe" + (f" on {int(n)} GPUs" if n else "")}


def _cost_bench(docs: dict, ctx: dict) -> dict:
    """The cost bench: LoRA steps on one GPU, then one inference. A traceback in infer.log means it failed."""
    r, t, log = docs.get(BENCH_LORA), docs.get("timing.json"), docs.get(BENCH_INFER_LOG)
    r, t = (r if _ok_doc(r) else None), (t if _ok_doc(t) else {})
    num = lambda k: _finite(r.get(k)) if r else None  # noqa: E731
    wall = _finite(t.get("inference_wall_s"))
    log_failed = _ok_doc(log) and "Traceback (most recent call last)" in str(log.get("text") or "")
    raw = r.get("all_step_times") if r and isinstance(r.get("all_step_times"), list) else []
    times = [x for x in map(_finite, raw) if x is not None]
    steps, bs, sps, peak = len(times) or num("steps_target"), num("bs"), num("sec_per_step"), num("peak_mem_gb")
    status = (
        _lora_status(r)
        if r
        else {"kind": "unknown", "word": "Not readable"}
        if BENCH_LORA in docs
        else {"kind": "unknown", "word": "No training result"}
    )
    if status["kind"] == "ok" and log_failed:
        status = {"kind": "caution", "word": f"{status['word']}, inference failed"}
    batch = f" of batch {int(bs)}" if bs else ""
    count = f"{int(steps)} " if steps else ""
    lead = [
        f"A cost bench: {count}LoRA training steps{batch} on synthetic input on one GPU, then one inference on a clip "
        "of the dataset"
    ]
    if r and sps is not None:
        lead.append(
            f"It ran, and a step fits in the memory of one GPU: at this speed, 1,000 steps take {_bench_size(sps, 1)}, "
            "without data loading"
        )
    elif status["word"] == "Out of memory":
        lead.append(f"A LoRA step{batch} did not fit in the memory of one GPU, so the bench measured no time per step")
    elif r:
        err = r.get("error") if isinstance(r.get("error"), str) else ""
        last = next((x.strip() for x in reversed(err.splitlines()) if x.strip()), "")
        lead.append(f"The training step stopped with an error{f' ({last[:200]})' if last else ''}: no time per step")
    else:
        lead.append(f"The training bench wrote no readable {BENCH_LORA}: bench.log says why")
    if wall is not None and log_failed:  # else its time is a fact below
        lead.append(f"The inference stopped with an error after {fmt_s(wall)}: {BENCH_INFER_LOG} says why")
    lead.append(BENCH_LIMIT)
    total, trained = num("total_params"), num("trainable_params")
    gpus, gpu = num("gpu_count"), r.get("gpu_name") if r and isinstance(r.get("gpu_name"), str) else None
    weights = lambda n: f"{n / 1e9:.1f} B" if n >= 1e9 else f"{n / 1e6:.1f} M"  # noqa: E731
    key = [
        ["Time per training step", f"{sps:g} s, lower is better" if sps is not None else None],
        ["Peak GPU memory", f"{peak:g} GB, lower is better" if peak is not None else None],
        [
            "Inference, one clip",
            f"{fmt_s(wall)}, with the load of the model and the clip" if wall is not None and not log_failed else None,
        ],
    ]
    details = [
        ["Training mode", "LoRA on the VLM" if r and r.get("mode") == "lora" else None],
        [
            "Trained weights",
            f"{weights(trained)} of {weights(total)} ({100 * trained / total:.2g} %)" if trained and total else None,
        ],
        [
            "Steps",
            f"{len(times)}; the time per step is the mean of the last {len(times) - len(times) // 2}"
            if len(times) > 1
            else None,
        ],
        ["First step", f"{times[0]:g} s, the warm-up" if len(times) > 1 else None],
        ["Model load", fmt_s(num("load_s"))],
        ["GPUs on the instance", f"{int(gpus)} × {gpu}" if gpus and gpu else str(int(gpus)) if gpus else None],
        ["Set-up", fmt_s(_finite(t.get("setup_s")))],
        ["Download", fmt_s(_finite(t.get("download_s")))],
    ]
    notes = (
        [] if log_failed or wall is None else [f"The bench does not check the inference's answer: {BENCH_INFER_LOG}"]
    )
    return _bench_out(status, lead, key, details, notes, _bench_again(ctx, COST_BENCH_VERSION))


def _bench_out(status: dict, lead: list, key: list, details: list, notes: list, again: list) -> dict:
    """A bench's Results: what it measured (open), then its details (closed), without the facts it did not record."""
    blocks = [
        {
            "title": "What the bench measured",
            "open": True,
            "lead": lead,
            "facts": [f for f in key if f[1]],
            **({"notes": [BENCH_NEXT], "commands": again} if again else {}),
        },
        {"title": "Bench details", "facts": [f for f in details if f[1]], "notes": notes},
    ]
    return {"status": status, "blocks": [b for b in blocks if b.get("lead") or b["facts"] or b.get("notes")]}


def read_perf_bench(docs: dict, ctx: dict) -> dict:
    """`launch alpamayo-bench`: the SFT recipe benches from result.json, else the cost bench."""
    if BENCH_LORA in docs or "timing.json" in docs:
        return _cost_bench(docs, ctx)
    r = docs.get("result.json")
    if not _ok_doc(r):
        live = ctx.get("live")
        return {"status": {"kind": "idle" if live else "unknown", "word": "Not yet" if live else "No result.json"}}
    num = lambda k: _finite(r.get(k))  # noqa: E731
    sps, part, rc, n = num("sec_per_step"), num("sec_per_step_partial"), r.get("rc"), num("ngpu")
    status = _recipe_status(r)
    gpus = int(n) if n else None
    on = f" on {'one GPU' if gpus == 1 else f'{gpus} GPUs'}" if gpus else ""
    steps = f" of {int(num('steps'))} steps" if num("steps") else ""
    lead = [f"A speed bench: a short run{steps} of NVIDIA's SFT recipe{on}, to time a training step before a fine-tune"]
    oom = r.get("oom") is True
    said = (
        "It ran out of GPU memory: the recipe does not fit these GPUs with these settings"
        if oom
        else f"The training stopped with exit code {rc}: train.log says why"
        if status["word"].startswith("Exit")
        else f"It ran: at this speed, 1,000 steps take {_bench_size(sps, gpus)}"
        if sps is not None
        else f"It did not reach steady speed: the last step that it logged took {part:g} s"
        if part is not None
        else "It logged no training step: train.log says why"
    )
    # A failed run says the reason in the headline: the lead does not say it again
    told = status["kind"] == "failed" and (ctx.get("doc") or {}).get("status") not in (None, "SUCCEEDED")
    lead += [BENCH_LIMIT] if told else [said, BENCH_LIMIT]
    loss = (
        f"{num('loss_first'):g} → {num('loss_last'):g}, too few steps to show learning"
        if num("loss_first") is not None and num("loss_last") is not None
        else None
    )
    peak, ade = num("peak_memory_allocated_gib"), num("zero_shot_min_ade_m")
    key = [
        ["Time per training step", f"{sps:g} s at steady speed, lower is better" if sps is not None else None],
        ["Partial time per step", f"{part:g} s, no steady steps" if sps is None and part is not None else None],
        ["Fits in GPU memory", "No" if r.get("oom") is True else "Yes" if r.get("oom") is False else None],
        ["Peak GPU memory", f"{peak:g} GiB, lower is better" if peak is not None else None],
        ["Zero-shot minADE", f"{ade:g} m, the release weights, lower is better" if ade is not None else None],
    ]
    mode = r.get("mode") if r.get("mode") == "z2off" else None
    details = [
        ["GPUs", str(gpus) if gpus else None],
        ["Recipe config", r.get("config") if isinstance(r.get("config"), str) else None],
        ["DeepSpeed", "z2off: ZeRO-2, the optimizer on the CPU" if mode else None],
        ["Training time", fmt_s(num("train_s"))],
        ["Loss, first → last", loss],
        ["Resumed from step", str(int(num("resumed_from_step"))) if num("resumed_from_step") is not None else None],
        ["Set-up", fmt_s(num("setup_s"))],
        ["Download", fmt_s(num("download_s"))],
        ["Checkpoint conversion", fmt_s(num("convert_s"))],
        ["Exit code", str(rc) if isinstance(rc, int) and not isinstance(rc, bool) else None],
    ]
    # Out of memory: the rerun on a type with more memory replaces the line that compares GPU types
    again = _bench_again(ctx)
    out = _bench_out(status, lead, key, details, [], [] if oom else again)
    if status["kind"] == "failed":
        out["headline"] = said
    if oom and again:
        out["rerun"] = {"say": BENCH_BIGGER, "cmd": again[0]}
    return out


# The small outputs of an Alpamayo 2 Edge SFT run (scripts/alpamayo2edge_sft.sh). App.results reads SFT_TEXT as text
SFT_TEXT = ("outputs/config.yaml", "train.log")
SFT_EVAL = re.compile(r"outputs/eval/(base|checkpoint-\d+)-seed(\d+)/eval_results\.json")
SFT_STATE = re.compile(r"model/checkpoint-(\d+)/trainer_state\.json")
SFT_CKPT = re.compile(r"checkpoint-\d+")
# A Python error line, also with torchrun's rank prefix. A wrapper's bare "…ChildFailedError:" has no message and
# starts in lower case, so it does not match
SFT_ERROR = re.compile(r"(?m)^(?:\[rank\d+\]:\s*)?([A-Z][A-Za-z0-9_]*(?:Error|Exception)): (\S.*)$")
# The recipe's first log line: epochs, or optimizer steps when the run has a step count
SFT_START = re.compile(
    r"Starting Alpamayo 2 Edge joint SFT: (\d+) samples, global batch (\d+), (\d+) (epochs|optimizer steps)"
)
# log_history's key, heading and decimals. Both losses come first, so they show on a narrow screen
SFT_LOSS = (
    ("loss", "Loss", 2),
    ("eval_loss", "Eval loss", 2),
    ("expert_diffusion", "Expert diffusion", 2),
    ("vlm_ce", "VLM CE", 2),
)
SFT_LOSS_ABOUT = (
    "Loss: how wrong the predicted path was, lower is better. It is the sum of VLM CE and Expert diffusion",
    "VLM CE: the error of the language model on its target tokens. Here the target is the future path written as "
    "tokens, not words",
    "Expert diffusion: the path error of the action expert",
    "Eval loss: the same loss on the validation windows, after each epoch",
)
SFT_SEEDS = 4  # seed columns of the comparison table
# The runner's warm-up is the first max(3, steps // 4) steps (alpamayo2edge_sft.sh): a run of 3 steps or fewer
# has no step at steady speed
SFT_WARMUP = 3
SFT_CHECK_STEPS = 20  # the runner's default step count of the debug config
# Fewer logged steps show no trend: no chart, and the table stays closed
SFT_FEW_STEPS = 20
SFT_MODEL = re.compile(r"model/checkpoint-(\d+)/config\.json")  # the trained model of the Tartan and Full mode
# The full training on PhysicalAI-AV (launch --full-recipe). The short check runs sft_joint_single_node_debug
SFT_FULL_CONFIG = "sft_joint"
SFT_FULL_SAY = "full SFT recipe"


def sft_mode(r, params) -> str:
    """The mode: "own" (Tartan mode), "full" or "check". Only own is the operator's data: the others are confidential.
    result.json (r) decides, else run.json's params. Fail closed: a run that records neither is a check."""
    src = r if _ok_doc(r) and r else params if isinstance(params, dict) else {}
    own = src.get("recipe_data") if src is r else src.get("recipe")
    if isinstance(own, str) and own:
        return "own"
    return "full" if src.get("config") == SFT_FULL_CONFIG else "check"


def _chart_of(c, columns: list) -> dict | None:
    """A block's chart: {x, lines: up to 4 other columns} of its table, else None."""
    if not (isinstance(c, dict) and c.get("x") in columns and isinstance(c.get("lines"), list)):
        return None
    lines = [x for x in c["lines"] if isinstance(x, str) and x in columns and x != c["x"]][:4]
    return {"x": c["x"], "lines": lines} if lines else None


def _signed_m(v: float) -> str:
    """−0.040 m, +0.010 m (a true minus)."""
    return f"{v:+.3f} m".replace("-", "\N{MINUS SIGN}")


def _ckpt_step(label: str) -> int:
    return int(label.rsplit("-", 1)[1]) if SFT_CKPT.fullmatch(label) else 0


def _eval_order(name: str) -> tuple[int, int]:
    m = SFT_EVAL.fullmatch(name)
    return (_ckpt_step(m[1]), int(m[2])) if m else (0, 0)


def _sft_name(label: str) -> str:
    return "Base model" if label == "base" else label.replace("-", " ").capitalize()


def _sft_means(cmp_: dict) -> dict[str, float]:
    """The mean minADE of each checkpoint-<N> in comparison.json."""
    comps = cmp_.get("comparisons") if isinstance(cmp_.get("comparisons"), dict) else {}
    return {
        k: v
        for k, c in comps.items()
        if isinstance(k, str) and SFT_CKPT.fullmatch(k) and isinstance(c, dict)
        if (v := _finite(c.get("sft_mean_min_ade"))) is not None
    }


def _sft_lowest(cmp_: dict) -> tuple[str, float, float] | None:
    """The checkpoint of the lowest mean minADE, its mean and its change from base, else None. Never "best": the
    comparison is descriptive only."""
    means = _sft_means(cmp_)
    if not means:
        return None
    low = min(means, key=means.get)
    delta = _finite(cmp_["comparisons"][low].get("delta_sft_minus_baseline"))
    return (low, means[low], delta) if delta is not None else None


def _sft_trained(cmp_: dict, r, done: int | None = None) -> int | None:
    """The steps trained: global_step (done), else the last compared checkpoint (saved at the end), else the steps
    asked for."""
    last = max((_ckpt_step(k) for k in _sft_means(cmp_)), default=0)
    return done or last or (_count(r.get("steps")) if _ok_doc(r) else None) or None


def _sft_kind(delta: float) -> str:
    """Higher minADE is negative, not failed: the training ended. The same to the mm is neutral, never a ✓."""
    d = round(delta, 3)
    return "ok" if d < 0 else "negative" if d > 0 else "idle"


def _sft_few(r: dict, done: int | None = None) -> bool:
    """Whether the run was too short to time a step at steady speed: a partial time only, within SFT_WARMUP steps."""
    n = _count(r.get("steps")) or done
    return (
        _finite(r.get("sec_per_step")) is None
        and _finite(r.get("sec_per_step_partial")) is not None
        and n is not None
        and 0 < n <= SFT_WARMUP
    )


def _sft_status(r: dict, trains: bool, done: int | None = None) -> dict:
    """_recipe_status, with the neutral mark for _sft_few: it ran, so a partial time is no warning. trains: the run
    keeps a model (sft_mode own or full)."""
    status = _recipe_status(r)
    if status["kind"] == "caution" and _sft_few(r, done):
        return {"kind": "idle", "word": f"Too few steps to {'show learning' if trains else 'measure speed'}"}
    return status


def line_sft_check(r, *more) -> dict | None:
    """The run list's Outcome of an SFT check (no comparison.json). None for a training: line_sft has its line."""
    if not _ok_doc(r) or sft_mode(r, None) != "check":
        return None
    n, status = _count(r.get("ngpu")), _sft_status(r, False)
    on = f" on {'one GPU' if n == 1 else f'{n} GPUs'}" if n else ""
    # the list's column is narrow: the short word
    return {**status, **({"word": "Too few steps"} if status["kind"] == "idle" else {}), "text": f"SFT recipe{on}"}


def line_sft(c, *more, done: int | None = None) -> dict | None:
    """The run list's Result of an SFT training: read_sft's Outcome in short. more: its result.json. done: the run
    page's global_step. The text names the kind of training, as the SFT part holds both kinds."""
    low = _sft_lowest(c) if isinstance(c, dict) and not c.get("_unreadable") else None
    if not low:
        return None
    r = more[0] if more else None
    n = _sft_trained(c, r, done)
    kind = {
        "full": f"{SFT_FULL_SAY[0].upper()}{SFT_FULL_SAY[1:]} on PhysicalAI-AV",
        "own": "SFT recipe on your data",
    }.get(sft_mode(r, None), "")
    # no-break spaces: a narrow station wraps between the parts, never inside a number and its unit
    nb = "\N{NO-BREAK SPACE}"
    word = f"{_sft_name(low[0]).replace(' ', nb)}: {low[1]:.3f}{nb}m, {_signed_m(low[2]).replace(' ', nb)}"
    than = (
        f"{abs(low[2]):.3f}{nb}m {'lower' if low[2] < 0 else 'higher'} than the base model"
        if round(low[2], 3)
        else "the same as the base model"
    )
    said = f"{_sft_name(low[0])} has the lowest mean minADE, {low[1]:.3f}{nb}m: {than} on the same events."
    if n is not None and n < FEW_STEPS:
        few = f"{_n(n, 'training step')} {'is' if n == 1 else 'are'} too few to show learning."
        text = " · ".join(x for x in (word, kind) if x)
        return {"kind": "idle", "word": "Too few steps", "text": text, "said": f"{few} {said}"}
    return {"kind": _sft_kind(low[2]), "word": word, "text": kind, "said": said}


def more_sft(docs: dict, names: set[str]) -> list[str]:
    """The SFT run's other files that are listed."""
    states = sorted((n for n in names if SFT_STATE.fullmatch(n)), key=lambda n: int(SFT_STATE.fullmatch(n)[1]))
    # base first, then the checkpoints by step: the cap drops the last ones, never ones in the middle
    evals = sorted((n for n in names if SFT_EVAL.fullmatch(n)), key=_eval_order)
    trainer = ["outputs/trainer_state.json"] if "outputs/trainer_state.json" in names else states[-1:]
    return [*trainer, "outputs/comparison.json", *SFT_TEXT, *evals[:40]]


def read_sft(docs: dict, ctx: dict) -> dict:
    """An Alpamayo 2 Edge SFT run. It cannot tell whether the trained model drives better: Next plans the AlpaSim run
    that does. Data, Validation days and Checkpoints stay facts: Input and output reads them (IO_IN_FACTS,
    IO_OUT_FACTS)."""
    r = docs.get("result.json") if _ok_doc(docs.get("result.json")) else {}
    ok = lambda n: docs.get(n) if _ok_doc(docs.get(n)) else None  # noqa: E731
    state = (
        ok("outputs/trainer_state.json")
        or next((d for n, d in docs.items() if SFT_STATE.fullmatch(n) and _ok_doc(d)), None)
        or {}
    )
    cmp_ = ok("outputs/comparison.json") or {}
    text = lambda n: d["text"] if (d := ok(n)) and isinstance(d.get("text"), str) else ""  # noqa: E731
    start = SFT_START.search(text("train.log"))
    conf = {
        k: int(m[1])
        for k in ("per_device_train_batch_size", "gradient_accumulation_steps")
        if (m := re.search(rf"(?m)^\s+{k}:\s*(\d+)\s*$", text("outputs/config.yaml")))
    }
    gpus = _count(r.get("ngpu"))
    if len(conf) == 2 and gpus:
        per, acc = conf["per_device_train_batch_size"], conf["gradient_accumulation_steps"]
        batch = f"{per * acc * gpus} ({per} per GPU × {acc} accumulation × {gpus} GPU{'' if gpus == 1 else 's'})"
    else:
        batch = start[2] if start else None
    evals = {(m[1], int(m[2])): d for n, d in docs.items() if (m := SFT_EVAL.fullmatch(n)) and _ok_doc(d)}
    sel = cmp_.get("event_selection") if isinstance(cmp_.get("event_selection"), dict) else {}
    windows = _count(sel.get("attempted_events_per_run")) or next(
        (_count(d.get("eval_attempted_samples")) for d in evals.values() if _count(d.get("eval_attempted_samples"))),
        None,
    )
    # The runner reads the operator's data or PhysicalAI-AV, never both, so the mode is the data tag
    params = (ctx.get("doc") or {}).get("params")
    params = params if isinstance(params, dict) else {}
    mode = sft_mode(r, params)
    own, trains = mode == "own", mode != "check"
    days = [x for x in r["val_days"] if isinstance(x, str) and x] if isinstance(r.get("val_days"), list) else []
    num = lambda k: _finite(r.get(k))  # noqa: E731
    sps, part, rc = num("sec_per_step"), num("sec_per_step_partial"), r.get("rc")
    peak = num("peak_memory_allocated_gib")
    hist = state.get("log_history") if isinstance(state.get("log_history"), list) else []
    rows: dict[int, dict] = {}
    for e in hist:
        step = _count(e.get("step")) if isinstance(e, dict) else None
        if step is not None and (_finite(e.get("loss")) is not None or _finite(e.get("eval_loss")) is not None):
            rows.setdefault(step, {}).update(e)
    trained = [(s, e) for s, e in sorted(rows.items()) if _finite(e.get("loss")) is not None]  # not the eval rows
    done, asked = _count(state.get("global_step")) or None, _count(r.get("steps"))
    n = done or asked
    few, live = bool(r) and _sft_few(r, done), ctx.get("live")
    base = _recipe_status(r) if r else None
    status = (
        _sft_status(r, trains, done)
        if r
        else {"kind": "idle" if live else "unknown", "word": "Not yet" if live else "No result.json"}
    )
    comps = cmp_.get("comparisons") if isinstance(cmp_.get("comparisons"), dict) else {}
    labels = sorted(
        {
            *(k for k in comps if isinstance(k, str) and SFT_CKPT.fullmatch(k)),
            *(lb for lb, _ in evals if lb != "base"),
        },
        key=_ckpt_step,
    )
    seeds = sorted({s for _, s in evals})[:SFT_SEEDS]
    name_of = _sft_name
    cmp_of = lambda lb: comps.get(lb) if isinstance(comps.get(lb), dict) else {}  # noqa: E731
    means = _sft_means(cmp_)
    # A training's partial time is no warning: the full recipe's progress bar times no step at steady speed
    low = _sft_lowest(cmp_)
    short = line_sft(cmp_, r, done=done) if low else None
    if low and (status["kind"] == "ok" or trains and status["kind"] == "caution"):
        status = (
            {"kind": "idle", "word": "Too few steps to show learning"}
            if short["word"] == "Too few steps"
            else {
                "kind": _sft_kind(low[2]),
                "word": f"{name_of(low[0])}: {low[1]:.3f} m minADE, {_signed_m(low[2])} from base",
            }
        )
    # 8 GPUs is the runner's default
    rid = (run_folder_of(ctx.get("prefix")) or {}).get("run_id")
    gp = str(gpus) if gpus and gpus != 8 else None
    nxt = []
    if not trains and base and base["kind"] not in ("failed", "unknown"):
        if sps is None:
            nxt.append(
                {
                    "title": "Measure the time per step",
                    "place": "next",
                    "notes": [
                        f"The plan of the same check with {SFT_CHECK_STEPS} steps: the runner times each step after "
                        "the warm-up"
                    ],
                    "commands": [
                        hints.cmd(
                            ["launch", "alpamayo-bench"],
                            alpamayo_version="2edgesft",
                            alpamayo_args=f"<tag> {SFT_CHECK_STEPS}",
                            alpamayo_gpus=gp,
                        )
                    ],
                }
            )
        nxt.append(
            {
                "title": "Train on your own data",
                "place": "next",
                "notes": [
                    "The plan of a training on your recipe data: it keeps the trained model and compares it with the "
                    "base model on the validation days"
                ],
                "commands": [
                    hints.cmd(
                        ["launch", "alpamayo-bench"],
                        alpamayo_version="2edgesft",
                        alpamayo_args="<tag>",
                        recipe="<name>",
                        recipe_val_day="<YYYY-MM-DD>",
                        alpamayo_gpus=gp,
                    )
                ],
            }
        )
    # the driver drives the kept (last) checkpoint, which need not be the lowest
    kept = max((int(m[1]) for k in ctx.get("names") or () if (m := SFT_MODEL.fullmatch(k))), default=None)
    if trains and rid and kept is not None and status["kind"] != "failed":
        nxt.append(
            {
                "title": "Drive the trained model in AlpaSim",
                "place": "next",
                "notes": [
                    f"The plans of AlpaSim with the trained model, checkpoint {kept}, the one that the run kept, and "
                    "with the base model on the same NuRec scene. Choose scenes that it did not train on, and run both "
                    "plans on each"
                ],
                "commands": [
                    hints.cmd(
                        ["launch", "alpasim"], driver="alpamayo2_edge", a2e_checkpoint_run=rid, nurec_run="<run-id>"
                    ),
                    hints.cmd(["launch", "alpasim"], driver="alpamayo2_edge", nurec_run="<run-id>"),
                ],
            }
        )
    on = f" on {'one GPU' if gpus == 1 else f'{gpus} GPUs'}" if gpus else ""
    if own:
        what = (
            "A training of Alpamayo 2 Edge on your recipe data with NVIDIA's SFT recipe"
            + (f": {_n(n, 'step')}{on}" if n else on)
            + ", then the base model and each checkpoint on the validation days."
        )
    elif trains:
        what = (
            f"A training of Alpamayo 2 Edge on PhysicalAI-AV with NVIDIA's {SFT_FULL_SAY}"
            + (f": {_n(n, 'step')}{on}" if n else on)
            + ", then the base model and each checkpoint on the recipe's validation clips."
        )
    else:
        what = (
            (f"A {n}-step check" if n else "A short check")
            + f" that NVIDIA's SFT recipe trains Alpamayo 2 Edge{on}, with its short debug config on "
            + (f"{start[1]} samples" if start else "a small part")
            + " of PhysicalAI-AV."
        )
    if not base:
        said = None if live else "It wrote no readable result.json: its log says why."
    elif r.get("oom") is True:
        said = "It ran out of GPU memory: the recipe does not fit these GPUs with these settings."
    elif base["word"].startswith("Exit"):
        said = f"The training stopped with exit code {rc}: train.log says why."
    elif few:
        said = "It ran, but that is too few steps to " + (
            "show learning."
            if trains
            else f"measure speed or show learning: the first {SFT_WARMUP} steps are warm-up, so no step was timed at "
            "steady speed."
        )
    elif short:
        said = short["said"]
    elif sps is not None:
        said = f"It ran: a step takes {sps:g} s at steady speed, so 1,000 steps take {_bench_size(sps, gpus)}."
    elif part is not None:
        said = f"It did not reach steady speed: the last step that it logged took {part:g} s."
    else:
        said = "It logged no training step: train.log says why."
    there = " (Next)" if nxt else ""
    if trains:
        measures = (
            "The comparison measures how far the predicted path was from the driven one on logged drives (minADE). "
        )
        limit = (
            (measures if means else "")
            + "It does not show whether the trained model drives better: that needs the base and the trained model on "
            f"the same held-out scenes in AlpaSim{there}."
        )
    else:
        limit = (
            "It does not show whether a fine-tuned model drives better: a check keeps no trained model, and its loss "
            f"shows no learning. That needs a training on your own data{there}, then the base and the trained model "
            "on the same held-out scenes in AlpaSim."
        )
    a, b = num("loss_first"), num("loss_last")
    if (a is None or b is None) and trained:
        a, b = _finite(trained[0][1]["loss"]), _finite(trained[-1][1]["loss"])
    span = f" from step {trained[0][0]} to {trained[-1][0]}" if len(trained) > 1 else ""
    # one logged loss step: no arrow to the same value
    one = a is not None and a == b and len(trained) <= 1
    loss = (
        f"{_same_places(a, a)[0]}{f' at step {trained[0][0]}' if trained else ''}: how wrong the predicted path was, "
        "lower is better"
        if one
        else "{} → {}{}: how wrong the predicted path was, lower is better".format(*_same_places(a, b), span)
        if a is not None and b is not None
        else None
    )
    than = (
        f"{abs(low[2]):.3f} m {'lower' if low[2] < 0 else 'higher'} than the base model"
        if low and round(low[2], 3)
        else "the same as the base model"
    )
    speed = [
        [
            "Time per training step",
            f"{sps:g} s at steady speed, lower is better"
            if sps is not None
            else f"{part:g} s at the last logged step, no steady steps"
            if part is not None and not few
            else None,
        ],
        ["Time for 1,000 steps", _bench_size(sps, gpus) if sps is not None else None],
    ]
    facts = [
        ["Lowest mean minADE", f"{name_of(low[0])}, {low[1]:.3f} m: {than}, lower is better" if low else None],
        ["Steps trained", f"{done} of {asked}" if done and asked and done != asked else str(n) if n else None],
        *([] if trains else speed),
        ["Training loss", loss],
        # Input and output lists them (IO_OUT_FACTS)
        ["Checkpoints", f"{len(labels)} ({', '.join(str(_ckpt_step(x)) for x in labels)})" if labels else None],
        ["Data", ("operator data, private" if own else "confidential (PhysicalAI-AV)") if r or params else None],
        [
            "Validation days",
            ", ".join(_clean(x, 10) for x in days[:5]) + (f" and {len(days) - 5} more" if len(days) > 5 else "")
            or None,
        ],
    ]
    gpu = r.get("gpu") if isinstance(r.get("gpu"), str) and r["gpu"] else None
    series = lambda k: [v for _, e in trained if (v := _finite(e.get(k))) is not None]  # noqa: E731
    ends = lambda v, f: f"{f(v[0])} → {f(v[-1])}" if len(v) > 1 else f(v[0]) if v else None  # noqa: E731
    e_done, e_all = _finite(state.get("epoch")), _count(state.get("num_train_epochs"))
    details = [
        *(speed if trains else []),
        ["Last logged step", f"{part:g} s, in the warm-up" if few else None],
        ["GPUs", f"{gpus} × {gpu}" if gpus and gpu else str(gpus) if gpus else None],
        ["Train samples", start[1] if start else None],
        ["Global batch", batch],
        [
            "Epochs trained",
            (f"{round(e_done, 2):g} of {e_all}" if e_done <= e_all else f"{round(e_done, 2):g}")
            if e_done is not None and e_all
            else start[3]
            if start and start[4] == "epochs"
            else None,
        ],
        ["Learning rate, first → last", ends(series("learning_rate"), _g4)],
        ["Gradient norm, first → last", ends(series("grad_norm"), lambda v: f"{v:.1f}")],
        ["Peak GPU memory", f"{peak:.1f} GiB" if peak is not None else None],
        ["Fits in GPU memory", "No" if r.get("oom") is True else "Yes" if r.get("oom") is False else None],
        ["Training time", fmt_s(num("train_s"))],
        ["Validation windows", str(windows) if windows else None],
        ["Zero-shot minADE", f"{num('zero_shot_min_ade_m'):g} m" if num("zero_shot_min_ade_m") is not None else None],
        ["Resumed from step", str(int(num("resumed_from_step"))) if num("resumed_from_step") is not None else None],
        ["Recipe config", r.get("config") if isinstance(r.get("config"), str) else None],
        ["Dataset revision", rev[:12] if (rev := _hex(r.get("dataset_rev"))) else None, {"copy": rev}],
        ["Set-up", fmt_s(num("setup_s"))],
        ["Download", fmt_s(num("download_s"))],
        ["Exit code", str(rc) if isinstance(rc, int) and not isinstance(rc, bool) else None],
    ]
    blocks = []
    low = min(means, key=means.get) if means else None  # still marked when the base delta is missing
    if labels or evals:
        m = lambda v: f"{v:.3f} m" if v is not None else ""  # noqa: E731

        def row(label: str, mean, delta) -> dict:
            runs = [evals.get((label, s)) or {} for s in seeds]
            cover = [c for d in runs if (c := _finite(d.get("eval_generation_coverage"))) is not None]
            return {
                "name": name_of(label),
                # descriptive: not "best"
                **({"note": "Lowest mean minADE"} if label == low and len(means) > 1 else {}),
                "cells": [
                    m(mean),
                    _signed_m(delta) if delta is not None else "",
                    *(m(_finite(d.get("eval_min_ade"))) for d in runs),
                    f"{min(cover):.0%}" if cover else "",
                ],
            }

        first = next((c for c in comps.values() if isinstance(c, dict)), {})
        counts = first.get("counts") if isinstance(first.get("counts"), dict) else {}
        blocks.append(
            {
                "title": "Base model and checkpoints (minADE)",
                "open": True,
                "tight": True,
                # the lowest is the row's mark and "descriptive only" the Conclusion: neither twice
                "facts": [
                    ["Events", str(c) if (c := _count(counts.get("events"))) is not None else None],
                    [
                        "Paired event and seed results",
                        str(c) if (c := _count(counts.get("paired_event_seed_observations"))) is not None else None,
                    ],
                    [
                        "Conclusion",
                        "Descriptive only: no confidence interval or significance claim"
                        if first.get("conclusion") == "descriptive_only"
                        else _clean(first.get("conclusion") or "", 80) or None,
                    ],
                ],
                "columns": ["Model", "Mean minADE", "vs base", *(f"Seed {s}" for s in seeds), "Coverage"],
                "items": [
                    row("base", _finite(cmp_.get("baseline_mean_min_ade")), None),
                    *(row(lb, means.get(lb), _finite(cmp_of(lb).get("delta_sft_minus_baseline"))) for lb in labels),
                ],
                "about": [
                    "The mean minADE of the seeds on the same events (lower is better); coverage is the share of "
                    "windows that got a trajectory",
                    *([cmp_["selection_guidance"]] if isinstance(cmp_.get("selection_guidance"), str) else []),
                ],
                "warnings": [w for w in (first.get("warnings") or []) if isinstance(w, str)][:5]
                if isinstance(first.get("warnings"), list)
                else [],
            }
        )
    fixed = lambda v, n: "" if v is None else f"{v:.{n}f}"  # noqa: E731  one precision per column
    if rows:
        trend = len(trained) >= SFT_FEW_STEPS
        blocks.append(
            {
                # the count after the title is the number of steps, not a loss
                "title": "Loss at each step",
                **({"open": True} if trains and trend else {}),
                "tight": True,
                # one chart each: their scales differ
                **({"chart": {"x": "Step", "lines": ["Loss", "Eval loss"]}} if trend else {}),
                "columns": ["Step", "Epoch", *(w for _, w, _n in SFT_LOSS)],
                "items": [
                    {
                        "name": str(step),
                        "cells": [
                            fixed(_finite(e.get("epoch")), 2),
                            *(fixed(_finite(e.get(k)), n) for k, _, n in SFT_LOSS),
                        ],
                    }
                    for step, e in sorted(rows.items())
                ][-RESULT_MAX["items"] :],  # a long run keeps its last steps
                "about": list(SFT_LOSS_ABOUT),
            }
        )
    if any(f[1] for f in details):
        blocks.append(
            {
                "title": "Training details",
                "facts": [f for f in details if f[1]],
                "about": [
                    "How the training ran, from result.json, the recipe's trainer_state.json, config and log. They say "
                    "what the run cost, not how well the model drives"
                ],
            }
        )
    # The headline gives train.log's last error, not only the exit code
    err = [m for m in SFT_ERROR.finditer(text("train.log"))] if status["kind"] == "failed" else []
    return {
        **({"headline": f"The training stopped on {_clean(err[-1][1], 40)}: {_clean(err[-1][2], 200)}"} if err else {}),
        "status": status,
        "lead": [x for x in (what, said, limit) if x],
        "facts": [f for f in facts if f[1]],
        "blocks": [*blocks, *nxt],
        "confidential": not own,
        # the heading's Read opens these too
        "files": [n for n in docs if n.endswith(("trainer_state.json", "comparison.json")) and _ok_doc(docs[n])],
        "about": [
            "The runner's result.json (the time per step after the warm-up, the losses of train.log, the peak memory "
            "of GPU 0), the recipe's trainer_state.json and, after a training, comparison.json. A run of "
            f"{SFT_WARMUP} steps or fewer has the neutral mark: the runner times no step of its warm-up"
        ],
    }


# --- Export to TensorRT Edge-LLM (`launch alpamayo-export`). The `data promote-export` and `launch alpasim` lines are
# to copy only. They take values only from the contract's bucket, the UI's region, the checked run ID and the wheel's
# name and sha256 (EXC.promotion), never a file's text (docs/design/alpamayo-export.md D3, D5–D7, D11).
# The Alpamayo (1) licence facts with the licence notes (which quote the model card) and the sample's scope: the page's
# licence line (not export.json's licence_note, which is the runner's text)
R1_CARD = (
    "Alpamayo (1, nvidia/Alpamayo-R1-10B): weights OpenMDW-1.1, code Apache-2.0 "
    "(licence notes: THIRD_PARTY_LICENSES.md). "
    "The sample's scope: DISCLAIMER.md"
)
EXC = repo.load("scripts/alpamayo_export/export_check.py")
ACC = repo.load("scripts/alpamayo_export/accuracy.py")  # standard library only
EXPORT_LAMP = {"passed": ("ok", "Passed"), "failed": ("failed", "Failed")}
ACCURACY_LAMP = {"measured": ("ok", "Measured"), "failed": ("failed", "Not measured")}
# not_built is the word of older runners, before the engines
EXPORTED_WORDS = {"measured": "Measured", "failed": "Failed", "not_run": "Not run", "not_built": "Not built"}


def _export_folder(ctx: dict) -> tuple[str, str] | None:
    """(folder, run ID) of an alpamayo-export run, else None."""
    got = run_folder_of(str(ctx.get("prefix") or ""))
    if got and got["stage"] == "alpamayo-export" and not got["path"]:
        return got["prefix"], got["run_id"]
    return None


_EDGE_VERSION = re.compile(r"\d{1,3}(\.\d{1,3}){1,3}")
# The plugin wheel, in the form of stages.py's declared output plugin/…
_WHEEL = re.compile(r"pai_alpamayo_edge-[0-9.]{1,20}-py3-none-any\.whl")
ENGINES_DIR = "engines/sm120/"
ACC_TITLE = "Reference accuracy (confidential)"
EXPORTED_TITLE = "Exported side (confidential)"
ENGINES_TITLE = "SM120 engines and AlpaSim plugin"
# A word of export.json's text in a line to copy: no character that the shell reads, so the pasted line runs only the
# fixed command
_COPY_WORD = re.compile(r"[A-Za-z0-9._:,=+/-]{1,128}")
_EXPORT_PLACEHOLDERS = ("<checkpoint>", "<onnx>")  # export_check.py command


def _export_command(cmd) -> str | None:
    """export.json command as a line to copy: `trtedge export`, then placeholders and _COPY_WORD words only, else
    None (no Copy)."""
    words = cmd.split(" ") if isinstance(cmd, str) else []
    if words[:2] != ["trtedge", "export"] or not all(
        w in _EXPORT_PLACEHOLDERS or _COPY_WORD.fullmatch(w) for w in words[2:]
    ):
        return None
    return " ".join(words)


def _size(n) -> str:
    """Bytes as js/dom.js size() shows them."""
    if _count(n) is None:
        return ""
    v, units = float(n), ("B", "KiB", "MiB", "GiB", "TiB")
    i = 0
    while v >= 1024 and i < len(units) - 1:
        v, i = v / 1024, i + 1
    return f"{v:.1f} {units[i]}" if i else f"{int(v)} B"


def _export_parts(e: dict, sizes: dict) -> dict:
    """A row per onnx/ part. Op domains outside ai.onnx (Edge-LLM plugins) are named."""
    onnx = e.get("onnx") if isinstance(e.get("onnx"), dict) else {}
    models = onnx.get("models") if isinstance(onnx.get("models"), dict) else {}
    items = []
    for p in EXC.PARTS:
        mine = {
            k[len(p) + 1 :]: v
            for k, v in sorted(models.items())
            if isinstance(k, str) and k.startswith(p + "/") and isinstance(v, dict)
        }
        size = sum(s for n, s in sizes.items() if n.startswith(f"onnx/{p}/") and _count(s) is not None)
        irs = sorted({v["ir_version"] for v in mine.values() if _count(v.get("ir_version")) is not None})
        opsets: dict[str, int] = {}
        ops: dict[str, set] = {}
        for v in mine.values():
            for d, ver in v["opsets"].items() if isinstance(v.get("opsets"), dict) else ():
                if isinstance(d, str) and _count(ver) is not None:
                    opsets[d] = max(opsets.get(d, 0), ver)
            for d, names in v["ops"].items() if isinstance(v.get("ops"), dict) else ():
                if isinstance(d, str) and isinstance(names, list):
                    ops.setdefault(d, set()).update(x for x in names if isinstance(x, str))
        names = ", ".join(n + (" + external data" if mine[n].get("external_data") else "") for n in mine)
        domains = "; ".join(
            f"{d}: {_n(len(xs), 'op')}"
            if d == "ai.onnx"
            else f"{d}: {', '.join(sorted(xs)[:4])}{', …' if len(xs) > 4 else ''}"
            for d, xs in sorted(ops.items(), key=lambda x: (x[0] != "ai.onnx", x[0]))
        )
        items.append(
            {
                "name": p,
                "cells": [
                    names or "No .onnx",
                    _size(size) if size else "",
                    ", ".join([*(f"IR {i}" for i in irs), *(f"{d} {v}" for d, v in sorted(opsets.items()))]),
                    domains,
                ],
            }
        )
    return {"columns": ["Part", "Models", "Size", "IR and opsets", "Op domains"], "items": items}


def _seed_of(doc: dict) -> int | None:
    params = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    seed = params.get("seed")
    return int(seed) if isinstance(seed, str) and re.fullmatch(r"\d{1,10}", seed) else None


def _acc_errors(a: dict, sides) -> list[str]:
    errors = [x for x in a.get("errors") or [] if isinstance(x, dict)] if isinstance(a.get("errors"), list) else []
    return [f"{x.get('clip')} ({x.get('side')}): {x.get('error')}" for x in errors if x.get("side") in sides]


def _acc_metres(a: dict, side: str, m: str, f: str) -> str:
    """a[side][metric][f] in metres, else an empty cell"""
    x = a.get(side)
    x = x.get(m) if isinstance(x, dict) else None
    v = _finite(x.get(f)) if isinstance(x, dict) else None
    return "" if v is None else f"{v:.3f} m"


def _metric_name(m: str) -> str:
    kind, hz = m.split("_", 1)
    return f"{kind.upper()} at {ACC.HORIZONS[hz] * ACC.STEP_S:g} s"


def _accuracy_block(a, doc: dict, names: set[str], due: bool = False) -> dict | None:
    """The reference side of accuracy/summary.json (EVAL_CLIPS): confidential. A caution when it is due (a finished
    run whose export passed) but missing."""
    if a is None:
        asked = isinstance(doc.get("params"), dict) and "eval_settings" in doc["params"]
        return (
            {
                "title": ACC_TITLE,
                "status": {"kind": "caution", "word": "Not written"},
                "notes": [
                    "EVAL_CLIPS was asked (run.json), but accuracy/summary.json is not in the run folder: the "
                    "reference stopped before its comparison or the upload failed (alpamayo-export.log)"
                ],
            }
            if asked and due
            else None
        )
    if not isinstance(a, dict) or a.get("_unreadable"):
        return {
            "title": ACC_TITLE,
            "status": {"kind": "unknown", "word": "Not readable"},
            "notes": [_unreadable_note("accuracy/summary.json")],
        }
    n, k, paired = (_count(a.get(x)) for x in ("n_clips", "n_measured", "n_paired"))
    status = lamp_of(a.get("status"), ACCURACY_LAMP, ("unknown", "No status"))
    if a.get("status") == "measured" and n is not None and k is not None and k < n:
        status = {"kind": "caution", "word": f"{k} of {n} clips measured"}
    seed = _seed_of(doc)
    st = a.get("settings") if isinstance(a.get("settings"), dict) else {}
    word = lambda x: x if isinstance(x, (str, int, float)) and not isinstance(x, bool) else None  # noqa: E731
    ref = ", ".join(
        str(x)
        for x in (
            "PyTorch",
            word(st.get("dtype")),
            word(st.get("attn_implementation")),
            f"top_k {word(st.get('top_k'))}" if word(st.get("top_k")) is not None else None,
            _n(st["num_traj_samples"], "trajectory sample") if _count(st.get("num_traj_samples")) else None,
        )
        if x
    )
    facts = [
        [
            "Clips",
            f"{k} of {n} measured" + (f", {paired} by both seeds" if paired is not None else "")
            if k is not None and n is not None
            else None,
        ],
        ["Seeds", f"{seed} and {seed + 1}" if seed is not None else None],
        ["Reference", ref],
    ]
    items = [
        {
            "name": _metric_name(m),
            "cells": [
                _acc_metres(a, "reference", m, "mean"),
                _acc_metres(a, "reference", m, "p50"),
                _acc_metres(a, "reference", m, "max"),
                _acc_metres(a, "reference_seed2", m, "mean"),
                _acc_metres(a, "seed_spread", m, "abs_mean"),
                _acc_metres(a, "seed_spread", m, "abs_max"),
            ],
        }
        for m in ACC.METRICS
    ]
    return {
        "title": ACC_TITLE,
        "status": status,
        "facts": [f for f in facts if f[1]],
        "columns": ["Metric", "Mean", "p50", "Max", "Mean, second seed", "Spread, mean |Δ|", "Spread, max |Δ|"],
        "items": items,
        "warnings": _acc_errors(a, ACC.SIDES),
        "about": [
            "Made from PhysicalAI-AV clips: confidential under the dataset licence. The page streams it from "
            "the artifacts bucket with no-store and keeps nothing; per_clip.jsonl holds each clip's trajectories and "
            "reasoning text",
            "ADE and FDE are the PyTorch reference's distance from the logged future. The spread is the second "
            "seed minus the first on the clips both measured: the reference's own noise, against which the "
            "exported side's difference below is read (design D6). No pass threshold is set",
        ],
        "files": [{"name": "accuracy/per_clip.jsonl"}] if "accuracy/per_clip.jsonl" in names else [],
    }


def _exported_block(a, doc: dict, names: set[str]) -> dict | None:
    """The exported side of accuracy/summary.json, against the reference's first seed. None for older files (not_built)
    and unreadable ones."""
    if not isinstance(a, dict) or a.get("_unreadable"):
        return None
    x = a.get("exported") if isinstance(a.get("exported"), dict) else {}
    st, n, k = x.get("status"), _count(a.get("n_clips")), _count(x.get("n_measured"))
    if st not in ("measured", "failed", "not_run"):
        return None
    seed = _seed_of(doc)
    loop = x.get("loop") if isinstance(x.get("loop"), dict) else {}
    if st == "measured":
        side = (
            (f"{k} of {n} clips" if k is not None and n is not None else "Measured")
            + " through pai_action_loop on the SM120 engines"
            + (f", noise seed {seed}" if seed is not None else "")
        )
        status = (
            {"kind": "caution", "word": f"{k} of {n} clips measured"}
            if k is not None and n is not None and k < n
            else {"kind": "ok", "word": "Measured"}
        )
    elif st == "not_run":
        side, status = (
            "Not run: no plugin wheel, as the native or the plugin build failed (native.log)",
            {"kind": "caution", "word": "Not run"},
        )
    else:
        err = loop.get("error") if isinstance(loop.get("error"), str) else ""
        side, status = (
            "Failed" + (f": {err}" if err else ": no clip measured (accuracy/loop.log)"),
            {"kind": "failed", "word": "Failed"},
        )
    ready = loop.get("ready") if isinstance(loop.get("ready"), dict) else {}
    trt = (
        ready.get("tensorrt")
        if isinstance(ready.get("tensorrt"), str) and _EDGE_VERSION.fullmatch(ready["tensorrt"])
        else None
    )
    sm, start = _count(ready.get("sm")), _finite(loop.get("start_seconds"))
    maps = loop.get("maps_check") if loop.get("maps_check") in ("passed", "failed") else None
    if maps == "failed":  # a check that ran and said no (⊘)
        status = {"kind": "negative", "word": "Maps check did not pass"}
    lp = ", ".join(
        p
        for p in (
            f"TensorRT {trt}" + (f" on SM{sm}" if sm is not None else "") if trt else None,
            f"ready in {start:.1f} s" if start is not None else None,
            f"maps check {maps}" if maps else None,
        )
        if p
    )
    t = a.get("text") if isinstance(a.get("text"), dict) else {}
    rate, sim, tn = _finite(t.get("exact_rate")), _finite(t.get("similarity_mean")), _count(t.get("n"))
    ms = a.get("latency_ms") if isinstance(a.get("latency_ms"), dict) else {}
    p50, p95, mn = _finite(ms.get("p50")), _finite(ms.get("p95")), _count(ms.get("n"))
    nd = _count(a.get("n_delta"))
    facts = [
        ["Exported side", side],
        ["Loop", lp or None],
        [
            "Reasoning text",
            f"The same as the reference's on {rate * 100:.0f}%"
            + (f" of {_n(tn, 'clip')}" if tn is not None else " of the clips")
            + f", mean similarity {sim:.2f} (special tokens aside)"
            if rate is not None and sim is not None
            else None,
        ],
        [
            "Latency",
            f"p50 {p50:,.0f} ms, p95 {p95:,.0f} ms per request"
            + (f" over {_n(mn, 'request')}" if mn is not None else "")
            + " on this AWS GPU"
            if p50 is not None and p95 is not None
            else None,
        ],
        ["Δ to the reference", f"On {_n(nd, 'clip')} both measured, against the first seed" if nd else None],
    ]
    measured = st == "measured"
    items = (
        [
            {
                "name": _metric_name(m),
                "cells": [
                    _acc_metres(a, "exported", m, "mean"),
                    _acc_metres(a, "exported", m, "p50"),
                    _acc_metres(a, "exported", m, "max"),
                    _acc_metres(a, "delta", m, "mean"),
                    _acc_metres(a, "delta", m, "abs_mean"),
                    _acc_metres(a, "delta", m, "abs_max"),
                ],
            }
            for m in ACC.METRICS
        ]
        if measured
        else []
    )
    return {
        "title": EXPORTED_TITLE,
        "status": status,
        "facts": [f for f in facts if f[1]],
        "columns": ["Metric", "Mean", "p50", "Max", "Δ, mean", "Δ, mean |Δ|", "Δ, max |Δ|"] if items else [],
        "items": items,
        "warnings": _acc_errors(a, (ACC.EXPORTED,)),
        "about": [
            "Made from PhysicalAI-AV clips, like the reference: confidential, streamed with no-store and kept nowhere",
            "The exported side runs the SM120 engines through the plugin's own loop client (accuracy.py "
            "exported) with the reference's greedy settings. Δ is the exported side minus the reference's "
            "first seed on the clips both measured: read it against the reference's seed spread (design D6). "
            "No pass threshold is set",
        ],
        "files": [{"name": f} for f in ("accuracy/loop.json", "accuracy/loop.log") if f in names],
    }


def _engines_block(e: dict, summary, ctx: dict) -> dict | None:
    """The native build: the SM120 engines, runtime/ and the plugin wheel. When both are uploaded, the promote and
    alpasim lines: only the operator's credentials can write models/alpasim/. None without native."""
    native = e.get("native") if isinstance(e.get("native"), dict) else None
    if native is None:
        return None
    names, sizes, doc = ctx.get("names") or set(), ctx.get("sizes") or {}, ctx.get("doc") or {}
    obj = lambda d, k: d[k] if isinstance(d.get(k), dict) else {}  # noqa: E731
    x86, trees, eb = obj(e, "x86"), obj(e, "trees"), obj(e, "engine_build")
    s = summary if isinstance(summary, dict) and not summary.get("_unreadable") else {}
    params = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    asked = params.get("write_plugin") == "1" or s.get("write_plugin") is True
    built = native.get("status") == "built"
    ver = lambda v: v if isinstance(v, str) and _EDGE_VERSION.fullmatch(v) else None  # noqa: E731
    trt, cuda, sm = ver(x86.get("tensorrt")), ver(x86.get("cuda")), _count(x86.get("sm"))
    eng, rt = _hex(trees.get("engines/sm120")), _hex(trees.get("runtime"))
    plugin = obj(s, "plugin")
    wheel = plugin.get("wheel") if isinstance(plugin.get("wheel"), str) and _WHEEL.fullmatch(plugin["wheel"]) else None
    wsha = (
        plugin.get("sha256")
        if isinstance(plugin.get("sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", plugin["sha256"])
        else None
    )
    ref = (
        e.get("alpasim_ref")
        if isinstance(e.get("alpasim_ref"), str) and re.fullmatch(r"[0-9a-f]{40}", e["alpasim_ref"])
        else None
    )
    eng_up, rt_up = ENGINES_DIR + "SHA256SUMS" in names, "runtime/SHA256SUMS" in names
    wheel_up = bool(wheel) and f"plugin/{wheel}" in names
    built_opts = [
        (p, o) for p in EXC.PARTS if isinstance(o := eb.get(p), list) and o and all(isinstance(x, str) for x in o)
    ]
    opts = "; ".join(f"{p}_build {' '.join(o)}" for p, o in built_opts)
    # Copy only fixed text and _COPY_WORD options: runner code writes export.json
    copy_opts = all(_COPY_WORD.fullmatch(x) for _, o in built_opts for x in o)
    facts = [
        [
            "Toolchain",
            ", ".join(x for x in (f"TensorRT {trt}" if trt else None, f"CUDA {cuda}" if cuda else None) if x)
            + (f" for SM{sm}" if sm is not None else "")
            if trt or cuda
            else None,
        ],
        ["Engine digest", f"sha256 {_short(eng)} (of engines/sm120/SHA256SUMS)" if eng else None, {"copy": eng}],
        ["Engine options", opts or None, *([{"copy": opts, "mono": True}] if copy_opts else [])],
        [
            "runtime/",
            f"sha256 {_short(rt)} (of runtime/SHA256SUMS), "
            + ("in the artifacts bucket" if rt_up else "on the instance only")
            if rt
            else None,
            {"copy": rt},
        ],
        [
            "Plugin wheel",
            wheel
            + (f", sha256 {_short(wsha)}" if wsha else "")
            + (", in plugin/" if wheel_up else ", on the instance only")
            if wheel
            else None,
            {"copy": wsha},
        ],
        [
            "AlpaSim",
            f"commit {ref[:12]} (alpasim_ref, the AlpaSim the plugin builds on)" if ref else None,
            {"copy": ref},
        ],
        [
            "WRITE_PLUGIN",
            "1: runtime/ and the plugin go to the artifacts bucket once the exported side measured"
            if asked
            else "0: runtime/ and the plugin stay on the instance",
        ],
    ]
    warnings, notes, items, cmds = [], [], [], []
    if not built:
        err = native.get("error") if isinstance(native.get("error"), str) and native["error"] else "no reason recorded"
        warnings.append(
            f"The native build failed: {err}. The engines, runtime/, the plugin and the exported side were "
            "skipped; the reference still ran (native.log, engines.log)"
        )
    else:
        for p in EXC.PARTS:
            mine = [n for n in names if n.startswith(f"{ENGINES_DIR}{p}/")]
            size = sum(sizes[n] for n in mine if _count(sizes.get(n)) is not None)
            items.append(
                {
                    "name": p,
                    "cells": [_n(len(mine), "file") if mine else "Not in the bucket", _size(size) if mine else ""],
                }
            )
        notes.append("These are x86 SM120 engines for the accuracy check on AWS and for AlpaSim")
        if not eng_up:
            warnings.append(
                "engines/sm120/ is not in the artifacts bucket in full (no SHA256SUMS listed): the upload failed "
                "(alpamayo-export.log)"
            )
    up = rt_up and wheel_up
    if asked and built and not up:
        acc = obj(s, "accuracy")
        exp = acc.get("exported") if acc.get("exported") in EXPORTED_WORDS else None
        warnings.append(
            "WRITE_PLUGIN=1, but runtime/ and the plugin are not in the artifacts bucket: they go up only after "
            "the exported side measured"
            + (f" (it is {EXPORTED_WORDS[exp].lower()})" if exp else "")
            + " and their upload passed (alpamayo-export.log)"
        )
    if rt_up:
        notes.append(
            "The runtime/ tree is a private copy of NVIDIA's TensorRT and CUDA runtime libraries: "
            "it stays in the artifacts bucket (its terms: docs/organisation-rollout.md)"
        )
    gpu = next((b for b, w in (ctx.get("buckets") or {}).items() if w == "gpu"), None)
    region, m = str(ctx.get("region") or ""), _export_folder(ctx)
    if (
        up
        and built
        and eng_up
        and wsha
        and gpu
        and _BUCKET_NAME.fullmatch(gpu)
        and re.fullmatch(_REGION_PAT, region)
        and m
    ):
        pr = EXC.promotion(f"s3://{gpu}/{m[0][:-1]}", m[1], wheel, wsha)
        # the runner's words with the CLI's name
        cmds = [as_profile(f"{hints.prog()} {pr[k]} --region {region}", aws_profile()) for k in ("promote", "run")]
    status = (
        {"kind": "failed", "word": "Not built"}
        if not built
        else {"kind": "caution", "word": "Engines not uploaded"}
        if not eng_up
        else {"kind": "caution", "word": "Plugin not uploaded"}
        if asked and not up
        else {"kind": "ok", "word": "Built, plugin uploaded" if up else "Built"}
    )
    return {
        "title": ENGINES_TITLE,
        "status": status,
        "facts": [f for f in facts if f[1]],
        "columns": ["Engine", "Files", "Size"] if items else [],
        "items": items,
        "warnings": warnings,
        "notes": notes,
        "commands": cmds,
        "about": [
            f"{hints.cmd('data promote-export')} copies the build into models/alpasim/alpamayo-edge/<run>/ "
            "with your credentials only, after the checks its plan shows: no role writes models/alpasim/. "
            f"{hints.cmd('launch alpasim')} then runs the plugin; {EXC.SCENES_HINT}. "
            "Without --operate the page runs none of them"
        ]
        if cmds
        else [],
        "files": [
            {"name": n, "label": n}
            for n in (
                "native.log",
                "engines.log",
                ENGINES_DIR + "SHA256SUMS",
                "runtime/SHA256SUMS",
                "runtime/MANIFEST.json",
            )
            if n in names
        ],
    }


def _export_gap(name: str, d: float, sp: float) -> str:
    """The gap to the reference (exported − reference) against the seed spread, in the 60 characters of a word"""
    gap = f"{abs(d):.3f}"
    if gap == f"{0:.3f}":  # no gap at 3 decimals: within any spread
        return f"{name} the same as the reference"
    return f"{name} {gap}\u00a0m {'worse' if d > 0 else 'better'}, {'within' if abs(d) <= sp else 'beyond'} seed spread"


def read_alpamayo_export(docs: dict, ctx: dict) -> dict:
    """`launch alpamayo-export`: the export check, whether the bucket's onnx/ is complete, the engines and accuracy."""
    e, names = docs.get("export.json"), ctx.get("names") or set()
    sizes = ctx.get("sizes") or {}
    acc = _accuracy_block(
        docs.get("accuracy/summary.json"),
        ctx.get("doc") or {},
        names,
        not ctx.get("live") and isinstance(e, dict) and e.get("status") == "passed",
    )
    if e is None or not isinstance(e, dict) or e.get("_unreadable"):
        return {
            "status": {"kind": "unknown", "word": "Not readable" if e is not None else "No export.json"},
            "notes": [
                _unreadable_note("export.json")
                if e is not None
                else "The runner writes export.json after the exporter, also when the checks fail"
            ],
            "blocks": [acc] if acc else [],
        }
    obj = lambda k: e[k] if isinstance(e.get(k), dict) else {}  # noqa: E731
    edge, ck, base, onnx = obj("edge_llm"), obj("checkpoint"), obj("base_model"), obj("onnx")
    commit = _hex(edge.get("commit"))
    rev = _hex(ck.get("revision"))
    if ck.get("source") == "hf":
        source = f"{ck.get('uri') or 'nvidia/Alpamayo-R1-10B'} at {rev[:12] if rev else 'its pin'} (Hugging Face)"
    else:
        source = ck.get("uri") if isinstance(ck.get("uri"), str) else None
    rss, ck_sha, tree = _count(e.get("max_rss_kb")), _hex(ck.get("sha256")), _hex(onnx.get("sha256"))
    want = _count(onnx.get("files"))
    facts = [
        [
            "Edge-LLM",
            f"TensorRT Edge-LLM {edge.get('version')}" + (f" (tag commit {commit[:12]})" if commit else "")
            if isinstance(edge.get("version"), str)
            else None,
        ],
        ["Precision", e["dtype"].upper() if isinstance(e.get("dtype"), str) else None],
        ["Checkpoint", source],
        [
            "Checkpoint digest",
            f"sha256 {_short(ck_sha)} (of checkpoint.SHA256SUMS)" if ck_sha else None,
            {"copy": ck_sha},
        ],
        [
            "Base model",
            f"{base.get('repo')} at {_hex(base.get('revision'))[:12]}, files without weights"
            if isinstance(base.get("repo"), str) and _hex(base.get("revision"))
            else None,
        ],
        [
            "Command",
            e.get("command") if isinstance(e.get("command"), str) else None,
            *([{"copy": cmd, "mono": True}] if (cmd := _export_command(e.get("command"))) else []),
        ],
        [
            "ONNX",
            f"{_n(want, 'file')}, {_size(onnx.get('bytes'))}"
            if want is not None and _count(onnx.get("bytes")) is not None
            else None,
        ],
        ["Tree digest", f"sha256 {_short(tree)} (of onnx/SHA256SUMS)" if tree else None, {"copy": tree}],
        ["Peak memory", f"{_size(rss * 1024)}, the exporter's largest process (GNU time)" if rss else None],
    ]
    status = lamp_of(e.get("status"), EXPORT_LAMP, ("unknown", "No status"))
    parts = _export_parts(e, sizes)
    out = {
        "status": status,
        "facts": [f for f in facts if f[1]],
        "warnings": [],
        "notes": [R1_CARD],
        "about": [],
        "files": [{"name": "export.log", "button": "Read export.log"}] if "export.log" in names else [],
    }
    blocks = []
    if e.get("status") == "passed":
        out.update(parts)
        listed = [n for n in names if n.startswith("onnx/") and n != "onnx/SHA256SUMS"]
        whole = (
            "onnx/SHA256SUMS" in names
            and want is not None
            and len(listed) == want
            and sum(sizes.get(n) or 0 for n in listed) == onnx.get("bytes")
        )
        upload = docs.get("summary.json")
        if isinstance(upload, dict) and upload.get("upload_ok") is False:
            out["warnings"].append("An upload failed (upload_ok false in summary.json): see alpamayo-export.log")
        if not whole:
            out["warnings"].append(
                f"The bucket's onnx/ does not match export.json ({len(listed)} of "
                f"{_n(want or 0, 'file')} with their sizes, SHA256SUMS "
                f"{'listed' if 'onnx/SHA256SUMS' in names else 'missing'}): the upload did not finish"
            )
    else:
        errors = [x for x in e.get("errors") or [] if isinstance(x, str)] if isinstance(e.get("errors"), list) else []
        out.update(columns=["Why the export failed"], items=[{"name": x} for x in errors])
        out["about"].append("A failed export uploads export.json and export.log only, never onnx/")
        if any(it["cells"][0] != "No .onnx" for it in parts["items"]):
            blocks.append({"title": "ONNX parts", **parts})
    engines = _engines_block(e, docs.get("summary.json"), ctx) if e.get("status") == "passed" else None
    exported = _exported_block(docs.get("accuracy/summary.json"), ctx.get("doc") or {}, names)
    out["blocks"] = blocks + [b for b in (engines, acc, exported) if b]
    # A passed export's word: the gap to the reference against its seed spread, on the first metric that has both
    a = docs.get("accuracy/summary.json")
    if e.get("status") == "passed" and isinstance(a, dict) and not a.get("_unreadable"):
        val = lambda side, m, f: _finite(((a.get(side) or {}).get(m) or {}).get(f))  # noqa: E731
        for m in ACC.METRICS:
            d, sp = val("delta", m, "mean"), val("seed_spread", m, "abs_mean")
            if d is not None and sp is not None:
                out["status"] = {**status, "word": f"Passed · {_export_gap(_metric_name(m), d, sp)}"}
                break
    return out


# --- Alpamayo 2 Edge open-loop bench (scripts/bench2edge.py). On PhysicalAI-AV events the files are confidential, on
# an operator sample set private. Both go through the no-store path and stay in memory only
# (docs/design/alpamayo2-edge.md D3, D9, D10)
A2E_LAMP = {
    "measured": ("ok", "Measured"),
    "partial": ("caution", "Partly measured"),
    "failed": ("failed", "No event measured"),
}
A2E_TITLE = "Event videos (confidential)"
A2E_SAMPLES_TITLE = "Sample videos (operator data, private)"
_A2E_VIDEO = re.compile(r"videos/([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})_(\d{1,19})\.mp4")
_A2E_CLIP = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
# Must match scripts/alpamayo2edge/samples.py (SAMPLE_ID, NAME) and render_video.sample_video_name
_A2E_SAMPLE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_A2E_SAMPLE_VIDEO = re.compile(r"videos/[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\.mp4")
_A2E_SET = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _a2e_s(v, digits: int = 1) -> str | None:
    x = _finite(v)
    return None if x is None else f"{x:.{digits}f} s"


def line_alpamayo_export(e) -> dict | None:
    """The run list's Result of an export run: the lamp of its export check, no value."""
    if not isinstance(e, dict) or e.get("_unreadable") or e.get("status") not in EXPORT_LAMP:
        return None
    kind, word = EXPORT_LAMP[e["status"]]
    return {"kind": kind, "word": f"Export check {word.lower()}"}


def line_alpamayo2edge(r) -> dict | None:
    """The run list's Result: the lamp of result.json's status, with k of n for a partial run (bench2edge.py exits 0
    when one event was measured). No value."""
    if not isinstance(r, dict) or r.get("_unreadable") or r.get("status") not in A2E_LAMP:
        return None
    n, k = _count(r.get("events")), _count(r.get("measured"))
    if r["status"] == "partial" and n is not None and k is not None:
        what = "samples" if r.get("source") == "samples" else "events"
        return {"kind": "caution", "word": f"{k} of {n} {what} measured", "text": ""}
    return {**lamp_of(r["status"], A2E_LAMP, None), "text": ""}


def read_alpamayo2edge(docs: dict, ctx: dict) -> dict:
    """`launch alpamayo-bench --alpamayo-version 2edge`. An operator sample set is "operator data, private", the events
    "confidential" (D10)."""
    r, s, names = docs.get("result.json"), docs.get("samples.jsonl"), ctx.get("names") or set()
    notes = []
    if r is None:
        status = (
            {"kind": "idle", "word": "Not written yet"}
            if ctx.get("live")
            else {"kind": "unknown", "word": "No result.json"}
        )
        r = {}
    elif not isinstance(r, dict) or r.get("_unreadable"):
        status, r = {"kind": "unknown", "word": "Not readable"}, {}
        notes.append(_unreadable_note("result.json"))
    else:
        status = lamp_of(r.get("status"), A2E_LAMP, ("unknown", "No status"))
    # result.json's source decides, else run.json's samples param, which the bench records first. The run folder names
    # the run, not the set
    params = (ctx.get("doc") or {}).get("params")
    params = params if isinstance(params, dict) else {}
    ref = params.get("samples") if isinstance(params.get("samples"), str) else ""
    if r.get("source") in ("samples", "physicalai_av"):
        own = r["source"] == "samples"
    else:
        own = bool(ref)
    what = "samples" if own else "events"
    n, k = _count(r.get("events")), _count(r.get("measured"))
    if r.get("status") == "partial" and n is not None and k is not None:
        status = {"kind": "caution", "word": f"{k} of {n} {what} measured"}
    st = (
        r.get("sample_set")
        if isinstance(r.get("sample_set"), dict)
        else dict(zip(("name", "manifest_sha256"), ref.split("/", 1)))
    )
    set_name = st.get("name") if isinstance(st.get("name"), str) and _A2E_SET.fullmatch(st["name"]) else None
    set_sha = _hex(st.get("manifest_sha256"))
    source = (
        f"Operator sample set {set_name or '?'}, manifest sha256 {set_sha or '?'}"
        if own
        else "PhysicalAI-AV navigation events"
        if r or params
        else None
    )
    scored = _count(r.get("scored"))
    skipped = len(r["skipped"]) if isinstance(r.get("skipped"), list) else 0
    hz, ade, fde = _finite(r.get("horizon_s")), _finite(r.get("min_ade_m_mean")), _finite(r.get("min_fde_m_mean"))
    gib = lambda x: f"{_finite(r.get(x)):.2f} GiB" if _finite(r.get(x)) is not None else None  # noqa: E731
    pins = ", ".join(
        f"{w} {_hex(r.get(x))[:12]}"
        for w, x in (
            ("model", "a2e_rev"),
            ("code", "a2e_ref"),
            ("events", "a15_notebook_ref"),
            ("dataset", "dataset_revision"),
        )
        if _hex(r.get(x))
    )
    versions = ", ".join(f"{w} {_clean(r[w], 30)}" for w in ("torch", "transformers") if isinstance(r.get(w), str))
    videos = _count(r.get("videos"))
    off = params.get("video") == "0"
    facts = [
        ["Source", source],
        ["Data", ("operator data, private" if own else "confidential (PhysicalAI-AV)") if r or params else None],
        [
            what.capitalize(),
            f"{k} of {n} measured"
            + (f", {skipped} left out" if skipped else "")
            + (f", {scored} with a logged future (scored)" if own and scored is not None else "")
            if k is not None and n is not None
            else None,
        ],
        [
            f"Mean minADE / minFDE at {hz:g} s" if hz else "Mean minADE / minFDE",
            f"{ade:.3f} m / {fde:.3f} m over the scored {what}" if ade is not None and fde is not None else None,
        ],
        ["Model load", _a2e_s(r.get("model_load_s"))],
        [
            "Input load",
            f"median {_a2e_s(r.get('load_s_median'), 2)} per {what[:-1]}"
            if _finite(r.get("load_s_median")) is not None
            else None,
        ],
        [
            "Inference",
            f"median {_a2e_s(r.get('infer_s_median'), 2)} per {what[:-1]} after the first"
            + (
                f" (the first, with the warm-up: {_a2e_s(r.get('infer_s_first'), 2)})"
                if _finite(r.get("infer_s_first")) is not None
                else ""
            )
            if _finite(r.get("infer_s_median")) is not None
            else None,
        ],
        [
            "Peak GPU memory",
            f"{gib('peak_allocated_gib')} allocated, {gib('peak_reserved_gib')} reserved"
            if gib("peak_allocated_gib") and gib("peak_reserved_gib")
            else None,
        ],
        ["GPU", _clean(r["gpu"], 80) if isinstance(r.get("gpu"), str) else None],
        ["Pins", pins or None],
        ["Versions", versions or None],
        [
            "Nominal texts",
            f"{_count(r.get('nominal_texts'))} candidate texts were <NOMINAL>: routine driving, "
            "no reasoning (adaptive reasoning)"
            if _count(r.get("nominal_texts"))
            else None,
        ],
        [
            "Videos",
            "Off (no-video)"
            if off
            else f"{videos} of {k} measured {what}"
            if videos is not None and k is not None
            else "None: the bench ran without the renderer (alpamayo2edge.log, bench2edge.log)"
            if "videos" in r
            else None,
        ],
    ]
    jd = r.get("judge") if isinstance(r.get("judge"), dict) else {}
    facts[4:4] = _a2e_judge_facts(jd, what)
    rows = s.get("rows") if isinstance(s, dict) and isinstance(s.get("rows"), list) else []
    if isinstance(s, dict) and s.get("_unreadable"):
        notes.append(_unreadable_note("samples.jsonl"))
    items = []
    key, pattern = ("sample_id", _A2E_SAMPLE) if own else ("clip_id", _A2E_CLIP)
    js = docs.get("judge.jsonl")
    # By key and t0: a clip can have more than one event
    judged = {
        (x[key], _count(x.get("t0_us"))): x
        for x in (js.get("rows") if isinstance(js, dict) and isinstance(js.get("rows"), list) else [])
        if isinstance(x, dict) and isinstance(x.get(key), str)
    }
    for x in rows:
        if not isinstance(x, dict) or not isinstance(x.get(key), str) or not pattern.fullmatch(x[key]):
            continue
        t0 = _count(x.get("t0_us"))
        a, f = _finite(x.get("min_ade_m")), _finite(x.get("min_fde_m"))
        err = x.get("error") if isinstance(x.get("error"), str) else None
        uni = x.get("uniform_cameras") if isinstance(x.get("uniform_cameras"), list) else []
        cells = [
            f"{t0 / 1e6:.3f} s" if t0 is not None else "",
            "" if a is None else f"{a:.3f} m",
            "" if f is None else f"{f:.3f} m",
        ]
        if own:
            cells.append(", ".join(_clean(c, 40).removeprefix("CAMERA_") for c in uni if isinstance(c, str)))
        if jd:
            cells.append(_a2e_judge_cell(judged.get((x[key], t0))))
        items.append(
            {
                "name": x[key],
                "status": {"kind": "failed", "word": "Failed"} if err else None,
                "cells": cells,
                **({"note": err} if err else {}),
            }
        )
    vids = sorted(nm for nm in names if (_A2E_SAMPLE_VIDEO if own else _A2E_VIDEO).fullmatch(nm))
    blocks = (
        [
            {
                "title": A2E_SAMPLES_TITLE if own else A2E_TITLE,
                "columns": ["Video"],
                "items": [{"name": v[len("videos/") :], "files": [v]} for v in vids[:VIDEO_LIST]],
                "notes": [f"{len(vids) - VIDEO_LIST} more under videos/ in Files"] if len(vids) > VIDEO_LIST else [],
                "about": [
                    "The bird's-eye view with the six candidates (the best one, the lowest ADE, in dark green), "
                    "the logged path (blue) and the ego history (grey); the front wide camera with the paths; the "
                    "reasoning text of the best candidate (design D9"
                    + (
                        ", D10: the frame of t0 is held, and the paths go on it only with a calibration)"
                        if own
                        else ")"
                    )
                ],
            }
        ]
        if vids
        else []
    )
    label = (
        "Made from an operator sample set, not from PhysicalAI-AV: operator data, private (artifacts bucket only). "
        if own
        else "Made from PhysicalAI-AV clips: confidential under the dataset licence. "
    )
    columns = (["Sample", "t0", "minADE", "minFDE", "Uniform"] if own else ["Clip", "t0", "minADE", "minFDE"]) + (
        ["Judge"] if jd else []
    )
    return {
        "status": status,
        "facts": [f for f in facts if f[1]],
        "columns": columns if items else [],
        "items": items,
        "blocks": blocks,
        "notes": notes,
        "about": [
            label + "The page streams the files from the artifacts bucket with no-store and keeps nothing. The "
            "table leaves out the reasoning texts and the candidate positions: samples.jsonl and the videos "
            "hold them",
            "minADE and minFDE are over the six candidates, in x and y, against the logged path"
            + (" (a sample without logged_future_xyz has none)" if own else "")
            + ": the bench's own check of frames and units, not the card's minADE_6 "
            "(docs/design/alpamayo2-edge.md Limits)",
        ]
        + (
            [
                "Judge: AlpaJudge-RB of the best candidate (the lowest ADE; else the mean over the candidates), its "
                "alignment with the reference text in [0, 1], and AlpaJudge-RF's overall score where the sample has "
                "meta-action text (design D12). A score is evidence about the reasoning text, not about the driving: "
                "read it next to minADE and minFDE"
            ]
            if jd
            else []
        ),
    }


_JUDGE_ERROR = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,60}")


def _a2e_judge_facts(jd: dict, what: str) -> list[list]:
    """The AlpaJudge facts: the RB and RF means, or why there are none (D12)."""
    if not jd:
        return []
    if jd.get("status") == "failed":
        err = jd.get("error") if isinstance(jd.get("error"), str) and _JUDGE_ERROR.fullmatch(jd["error"]) else None
        return [["AlpaJudge", f"Failed{f' ({err})' if err else ''}: judge.log"]]
    rows = []
    for kind, name in (("rb", "AlpaJudge-RB"), ("rf", "AlpaJudge-RF")):
        a = jd.get(kind) if isinstance(jd.get(kind), dict) else {}
        n, mean, best = _count(a.get("scored")), _finite(a.get("mean")), _finite(a.get("best_mean"))
        if n and mean is not None:
            rows.append(
                [
                    name,
                    f"mean {mean:.3f} over the candidates of {n} {what}"
                    + (f"; best candidate {best:.3f}" if best is not None else ""),
                ]
            )
    if not rows:
        rows.append(["AlpaJudge", "Nothing to score: no reference or meta-action text"])
    nominal, no_ref = _count(jd.get("nominal_skipped")), _count(jd.get("no_reference"))
    if nominal or no_ref:
        rows.append(
            [
                "AlpaJudge left out",
                ", ".join(
                    x
                    for x in (
                        f"{nominal} <NOMINAL> texts" if nominal else "",
                        f"{no_ref} {what} without a reference" if no_ref else "",
                    )
                    if x
                ),
            ]
        )
    if jd.get("status") == "partial":
        rows.append(["AlpaJudge", f"Partly scored: {_count(jd.get('failed')) or 0} {what} failed (judge.log)"])
    return rows


def _a2e_judge_cell(x) -> str:
    """The best candidate's scores, else the mean over the candidates."""
    if not isinstance(x, dict):
        return ""
    parts = []
    for name, kind in (("RB", "rb"), ("RF", "rf")):
        best, mean = _finite(x.get(f"{kind}_best")), _finite(x.get(f"{kind}_mean"))
        if best is not None:
            parts.append(f"{name} {best:.2f}")
        elif mean is not None:
            parts.append(f"{name} {mean:.2f} (mean)")
    return ", ".join(parts)
