#!/usr/bin/env python3
"""judge.py — AlpaJudge scores of the reasoning texts of the Alpamayo 2 Edge open-loop bench
(docs/design/alpamayo2-edge.md D12).

  judge.py download --revision <ALPAJUDGE_REV> --out <dir>
  judge.py bench --ckpt <dir> --out <bench out> --events <nav_demo_samples.json> [--record k=v …]
  judge.py bench --ckpt <dir> --out <bench out> --samples <dir> --samples-ref <name>/<sha256> [--record k=v …]
  judge.py contract --out <bench out>

`bench` runs after `bench2edge.py run`, in AlpaJudge's own environment (NVlabs/alpajudge at ALPAJUDGE_REF, from its
uv.lock: transformers 4.57.6, where the bench needs 5.17.0), on the bench's <out>/samples.jsonl:

- AlpaJudge-RB (reference-based) scores each candidate's reasoning text against the reference text of its event (the
  cot of the event list, nav_demo_samples.json of NVlabs/alpamayo1.5) or its sample (reference_cot of sample.json),
  with the question of AlpaJudge's example: one alignment probability in [0, 1].
- AlpaJudge-RF (reference-free) scores the samples of an operator set that have meta_action_history and
  meta_action_future, from their front wide and front tele frames at -1, -0.5 and 0 s: five rubric probabilities and
  the action, component and overall scores. The PhysicalAI-AV events have no meta-action text: RB only.
- A NOMINAL text (routine driving, bench2edge.py is_nominal) has no reasoning to judge: it is left out and counted.

It writes <out>/judge.jsonl (one line per event or sample: the scores of each candidate, the best candidate
(bench2edge.py best, the lowest ADE) and its scores, and their mean and maximum) and the "judge" block of
<out>/result.json. The block also holds the score contract of each checkpoint (contract_of: what NVIDIA wrote into its
config.json), because a judge with another contract gives scores that mean something else
(scripts/flywheel/metric_contract.json "judge"). `contract` prints the contracts' digests as run.json params, one
"<key><TAB><sha256>" line each, for alpamayo2edge_bench.sh (standard library only, the host's python3). It prints
counts only, never a text of the model or of a reference. The scores derive from their inputs: an event's from
PhysicalAI-AV (NVIDIA Confidential), a sample's from operator data (private). Both stay in the artifacts bucket.
Exit codes: 0 scored, or nothing to score; 1 the judge failed; 2 a bad argument or input.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import statistics
import sys
from pathlib import Path

MODEL_REPO = "nvidia/alpajudge"
SUBFOLDERS = ("reference-based", "reference-free")
# AlpaJudge's example question for a driving rationale (examples/alpajudge_pai.ipynb)
QUESTION = "What is the reasoning process of driving?"
# AlpaJudge-RF's frame offsets from t0, oldest first (alpajudge.reference_free.processing FRAME_OFFSETS_SECONDS). A
# sample set's front cameras have them (samples.py FRONT_OFFSETS_US).
RF_OFFSETS_US = (-1_000_000, -500_000, 0)
RF_CAMERAS = ("CAMERA_FRONT_WIDE_120FOV", "CAMERA_FRONT_TELE_30FOV")
RB_BATCH = 16
_RECORD_KEY = re.compile(r"[a-z][a-z0-9_]{0,31}")
# RF's score contract in its config.json. RB has none, so the sha256 of its config.json stands for it.
RF_CONTRACT = ("score_contract", "prompt_contract_sha256", "teacher_prompt_sha256", "student_prompt_sha256")
# The run.json params (scripts/flywheel/metric_contract.py JUDGE_PARAMS)
CONTRACT_PARAMS = {"rb": "judge_rb_contract", "rf": "judge_rf_contract"}
_CONTRACT_VALUE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


class BadInput(ValueError):
    """A bad argument, samples.jsonl, event list or sample set (exit 2)."""


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bench_lib():
    """scripts/bench2edge.py, for cot_texts and is_nominal (one rule for the bench, its video and the judge). The
    bench keeps the repository's layout: bench2edge.py one folder above this file."""
    return _load(Path(__file__).resolve().parent.parent / "bench2edge.py", "a2e_bench")


def samples_lib():
    """scripts/alpamayo2edge/samples.py: the sample set's format and its frame decode."""
    return _load(Path(__file__).resolve().parent.parent / "alpamayo2edge" / "samples.py", "a2e_samples")


def read_rows(out: Path) -> list[dict]:
    """The lines of the bench's samples.jsonl."""
    path = out / "samples.jsonl"
    try:
        lines = path.read_text().splitlines()
    except OSError as e:
        raise BadInput(f"{path}: {e}") from e
    rows = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as e:
            raise BadInput(f"{path}:{n}: not JSON") from e
        if isinstance(row, dict):
            rows.append(row)
    return rows


def event_references(path) -> dict[tuple[str, int], str]:
    """(clip_id, t0_relative) -> the cot of the event list: RB's reference of that event."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise BadInput(f"{path}: {e}") from e
    refs = {}
    for e in data if isinstance(data, list) else []:
        if (
            isinstance(e, dict)
            and isinstance(e.get("clip_id"), str)
            and type(e.get("t0_relative")) is int
            and isinstance(e.get("cot"), str)
            and e["cot"].strip()
        ):
            refs[(e["clip_id"], e["t0_relative"])] = e["cot"].strip()
    return refs


def jobs_of(rows: list[dict], lib, refs: dict | None = None, docs: dict | None = None) -> list[dict]:
    """One job per measured line: its key, t0, the texts to judge per candidate (None for a NOMINAL or empty one), the
    best candidate, the reference (RB) and the meta-action texts (RF). refs: the events' references; docs: a sample
    set's sample.json docs by sample_id."""
    jobs = []
    for row in rows:
        if "error" in row:
            continue
        texts = lib.cot_texts(row.get("cot"))
        nominal = [k for k, t in enumerate(texts) if lib.is_nominal(t)]
        job = {
            "t0_us": row.get("t0_us"),
            "nominal": nominal,
            "best": row.get("best"),
            "texts": [None if k in nominal or not t.strip() else t for k, t in enumerate(texts)],
            "reference": None,
            "meta": None,
            "rf_skip": None,
        }
        if docs is not None:
            d = docs.get(row.get("sample_id"))
            if d is None:
                continue
            job["key"], job["doc"] = {"sample_id": d["sample_id"]}, d
            job["reference"] = (d.get("reference_cot") or "").strip() or None
            if "meta_action_history" in d:
                if set(d.get("uniform_cameras") or ()) & set(RF_CAMERAS):
                    job["rf_skip"] = "a front camera is a uniform fill"
                else:
                    job["meta"] = (d["meta_action_history"], d["meta_action_future"])
            else:
                job["rf_skip"] = "no meta-action text"
        else:
            job["key"] = {"clip_id": row.get("clip_id")}
            job["reference"] = (refs or {}).get((row.get("clip_id"), row.get("t0_us")))
            job["rf_skip"] = "no meta-action text (PhysicalAI-AV events)"
        if not isinstance(job["best"], int) or not 0 <= job["best"] < len(texts):
            job["best"] = None
        jobs.append(job)
    return jobs


def _round(x) -> float:
    return round(float(x), 4)


def _digest(fields: dict) -> str:
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def contract_of(ckpt: Path) -> dict:
    """{"rb": {...} | None, "rf": {...} | None}: each checkpoint's score contract from its config.json in the
    downloaded folder, with sha256 the SHA-256 of the canonical JSON of its fields (the key that readers compare).
    RB: config_sha256. RF: the RF_CONTRACT fields. None when the config.json does not read or an RF field is missing or
    of another form: a score without a contract is compared with nothing."""
    out: dict = {}
    for kind, sub in (("rb", "reference-based"), ("rf", "reference-free")):
        try:
            raw = (Path(ckpt) / sub / "config.json").read_bytes()
            cfg = json.loads(raw)
        except (OSError, ValueError):
            out[kind] = None
            continue
        if kind == "rb":
            fields = {"config_sha256": hashlib.sha256(raw).hexdigest()}
        else:
            fields = {k: cfg.get(k) if isinstance(cfg, dict) else None for k in RF_CONTRACT}
            if not all(isinstance(v, str) and _CONTRACT_VALUE.fullmatch(v) for v in fields.values()):
                out[kind] = None
                continue
        out[kind] = {**fields, "sha256": _digest(fields)}
    return out


def score_rb(jobs: list[dict], ckpt: Path, device: str) -> None:
    """AlpaJudge-RB for every text that has a reference: job["rb"], one probability (or None) per candidate."""
    import torch
    from alpajudge.reference_based import load_reference_based, score_reference_based

    items = [(j, k, t) for j in jobs if j["reference"] for k, t in enumerate(j["texts"]) if t]
    if not items:
        return
    model, tokenizer = load_reference_based(str(ckpt), subfolder="reference-based", device=device)
    scores = score_reference_based(
        model,
        tokenizer,
        [{"question": QUESTION, "answer": j["reference"], "student": t} for j, _, t in items],
        batch_size=RB_BATCH,
    ).tolist()
    for (j, k, _), p in zip(items, scores):
        j.setdefault("rb", [None] * len(j["texts"]))[k] = _round(p)
    del model
    torch.cuda.empty_cache()


def rf_frames(job: dict, folder: Path, lib):
    """A sample's front wide and front tele frames at RF_OFFSETS_US, as uint8 [3, 3, H, W] tensors, oldest first."""
    import numpy as np
    import torch

    by = {c["name"]: c["frames"] for c in job["doc"]["cameras"]}
    out = []
    for name in RF_CAMERAS:
        offsets = lib.offsets(name)
        frames = [by[name][offsets.index(o)] for o in RF_OFFSETS_US]
        arrays = np.stack([lib.decode_frame(folder / job["key"]["sample_id"] / f["file"]) for f in frames])
        out.append(torch.from_numpy(arrays).permute(0, 3, 1, 2).contiguous())
    return out


def score_rf(jobs: list[dict], ckpt: Path, device: str, folder: Path | None, lib) -> None:
    """AlpaJudge-RF for every text of a sample with meta-action text: job["rf"], per candidate the overall, action
    and component scores and the five subscores (or None). A sample whose frames fail gets job["error"] (the type)."""
    import torch
    from alpajudge.reference_free import load_reference_free, score_reference_free

    todo = [j for j in jobs if j["meta"] and any(j["texts"])]
    if not todo:
        return
    model, processor = load_reference_free(str(ckpt), subfolder="reference-free", device=device)
    for j in todo:
        try:
            wide, tele = rf_frames(j, folder, lib)
            history, future = j["meta"]
            j["rf"] = [None] * len(j["texts"])
            for k, text in enumerate(j["texts"]):
                if not text:
                    continue
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    s = score_reference_free(
                        model,
                        processor,
                        front_wide_frames=wide,
                        front_tele_frames=tele,
                        meta_action_history=history,
                        meta_action_future=future,
                        rationale=text,
                    )
                j["rf"][k] = {
                    "overall": _round(s.overall),
                    "action": _round(s.action),
                    "component": _round(s.component),
                    "subscores": {n: _round(v) for n, v in s.subscores.items()},
                }
        except Exception as exc:  # the type only: a message can carry a text
            j["error"], j["rf"] = type(exc).__name__, None
    del model
    torch.cuda.empty_cache()


def _mean(xs: list[float]) -> float | None:
    return round(statistics.fmean(xs), 4) if xs else None


def line_of(job: dict) -> dict:
    """The judge.jsonl line of one job."""
    out = {
        **job["key"],
        "t0_us": job["t0_us"],
        "best": job["best"],
        "nominal": job["nominal"],
        "reference": job["reference"] is not None,
        "meta_actions": job["meta"] is not None,
    }
    for kind in ("rb", "rf"):
        values = job.get(kind)
        if values is None:
            continue
        nums = [v if kind == "rb" or v is None else v["overall"] for v in values]
        got = [x for x in nums if x is not None]
        out[kind] = values
        out[f"{kind}_best"] = nums[job["best"]] if job["best"] is not None and job["best"] < len(nums) else None
        out[f"{kind}_mean"], out[f"{kind}_max"] = _mean(got), max(got) if got else None
    if job["rf_skip"] and "rf" not in out:
        out["rf_skipped"] = job["rf_skip"]
    if "error" in job:
        out["error"] = job["error"]
    return out


def summary(
    lines: list[dict], record: dict, status: str, error: str | None = None, contract: dict | None = None
) -> dict:
    """The judge block of result.json (contract: contract_of's, each checkpoint's score contract)."""

    def agg(kind: str) -> dict:
        scored = [x for x in lines if x.get(f"{kind}_mean") is not None]
        return {
            "scored": len(scored),
            "mean": _mean([x[f"{kind}_mean"] for x in scored]),
            "best_mean": _mean([x[f"{kind}_best"] for x in scored if x.get(f"{kind}_best") is not None]),
        }

    return {
        **record,
        "model": MODEL_REPO,
        "question": QUESTION,
        "status": status,
        "contract": contract or {"rb": None, "rf": None},
        "rb": agg("rb"),
        "rf": agg("rf"),
        "lines": len(lines),
        "nominal_skipped": sum(len(x["nominal"]) for x in lines),
        "no_reference": sum(not x["reference"] for x in lines),
        "failed": sum("error" in x for x in lines),
        **({"error": error} if error else {}),
    }


def _write_json(path: Path, doc: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    os.replace(tmp, path)


def write_block(out: Path, block: dict) -> None:
    """The judge block into result.json (bench2edge.py wrote the rest)."""
    path = out / "result.json"
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        doc = {}
    doc = doc if isinstance(doc, dict) else {}
    doc["judge"] = block
    _write_json(path, doc)


def bench(args) -> int:
    out, lib = Path(args.out), bench_lib()
    record = dict(_record_arg(x) for x in args.record)
    rows = read_rows(out)
    slib = docs = refs = None
    if args.samples:
        slib = samples_lib()
        try:
            _, sha = slib.parse_ref(args.samples_ref)
            docs = {d["sample_id"]: d for d in slib.check_set(args.samples, sha, hashes=False)}
        except slib.BadSet as e:
            raise BadInput(f"sample set: {e}") from e
    else:
        refs = event_references(args.events)
    jobs = jobs_of(rows, lib, refs=refs, docs=docs)
    contract = contract_of(Path(args.ckpt))
    print(
        "judge: score contracts "
        + ", ".join(f"{k.upper()} {c['sha256'][:12] if c else 'not readable'}" for k, c in contract.items()),
        flush=True,
    )
    rb_n = sum(1 for j in jobs if j["reference"] for t in j["texts"] if t)
    rf_n = sum(1 for j in jobs if j["meta"])
    print(
        f"judge: {len(jobs)} measured lines, {rb_n} texts with a reference (RB), {rf_n} samples with meta-action "
        f"text (RF), {sum(len(j['nominal']) for j in jobs)} NOMINAL texts left out",
        flush=True,
    )
    status, error = "scored", None
    if rb_n or rf_n:
        try:
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("no CUDA GPU")
            score_rb(jobs, Path(args.ckpt), "cuda")
            score_rf(jobs, Path(args.ckpt), "cuda", Path(args.samples) if args.samples else None, slib)
        except Exception as exc:  # a model that does not load, an OOM: record the type only
            status, error = "failed", type(exc).__name__
    lines = [line_of(j) for j in jobs]
    with (out / "judge.jsonl").open("w") as f:
        for x in lines:
            f.write(json.dumps(x) + "\n")
    if status != "failed":
        status = "none" if not (rb_n or rf_n) else "partial" if any("error" in x for x in lines) else "scored"
    block = summary(lines, record, status, error, contract)
    write_block(out, block)
    print(
        f"judge: status={status} RB scored {block['rb']['scored']}, RF scored {block['rf']['scored']}"
        + (f" ({error})" if error else ""),
        flush=True,
    )
    return 1 if status == "failed" else 0


def contract_params(out: Path) -> list[tuple[str, str]]:
    """(run.json param, sha256) of each checkpoint's score contract in the judge block of <out>/result.json; none
    when the block or a contract is missing or of another form."""
    try:
        block = json.loads((Path(out) / "result.json").read_text()).get("judge")
    except (OSError, ValueError, AttributeError):
        return []
    got = block.get("contract") if isinstance(block, dict) else None
    got = got if isinstance(got, dict) else {}
    out = []
    for kind, param in CONTRACT_PARAMS.items():
        c = got.get(kind)
        if isinstance(c, dict) and isinstance(c.get("sha256"), str) and _SHA256.fullmatch(c["sha256"]):
            out.append((param, c["sha256"]))
    return out


def download(revision: str, out: str) -> int:
    from huggingface_hub import snapshot_download

    print(
        snapshot_download(
            repo_id=MODEL_REPO, revision=revision, local_dir=out, allow_patterns=[f"{s}/*" for s in SUBFOLDERS]
        ),
        flush=True,
    )
    return 0


def _record_arg(x: str) -> tuple[str, str]:
    k, sep, v = x.partition("=")
    if not sep or not _RECORD_KEY.fullmatch(k) or not v or len(v) > 200:
        raise BadInput(f"--record {x!r}: want key=value")
    return k, v


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--revision", required=True)
    d.add_argument("--out", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--ckpt", required=True)
    b.add_argument("--out", required=True, help="the bench's output folder (samples.jsonl, result.json)")
    src = b.add_mutually_exclusive_group(required=True)
    src.add_argument("--events", help="the event list with the reference texts (nav_demo_samples.json)")
    src.add_argument("--samples", help="the downloaded operator sample set (design D10), with --samples-ref")
    b.add_argument("--samples-ref", help="<name>/<sha256> of the set's key (with --samples)")
    b.add_argument("--record", action="append", default=[], help="key=value for the judge block (the pins)")
    c = sub.add_parser("contract", help="the score contracts of the judge block as run.json params")
    c.add_argument("--out", required=True, help="the bench's output folder (result.json)")
    args = ap.parse_args(argv)
    if args.cmd == "bench" and bool(args.samples) != bool(args.samples_ref):
        ap.error("--samples needs --samples-ref")
    try:
        if args.cmd == "download":  # alpamayo2edge_bench.sh checks that the revision is a commit
            return download(args.revision, args.out)
        if args.cmd == "contract":
            for param, sha in contract_params(Path(args.out)):
                print(f"{param}\t{sha}")
            return 0
        return bench(args)
    except BadInput as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
