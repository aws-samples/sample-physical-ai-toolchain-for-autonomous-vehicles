#!/usr/bin/env python3
"""core.py: the pure core of the rollout judge, an advisory Verifier of AlpaSim rollouts (standard library only; loaded
by path, no sys.path change).

The rollout judge (`pai launch rollout-judge`, scripts/run_rollout_judge.sh) watches the DEFAULT rollout video of each
rollout of a source run, only its camera and map panels (frames.py), and writes one row per rollout into
outcomes.jsonl of its own run folder runs/stage=rollout-judge/…. This module holds every rule that needs no GPU:

  items       the rollouts of a source run (an alpasim run, an alpasim-batch run, the failures of a flywheel-mine
              run, or the rollouts of a flywheel-label-sample run: the sealed sample of the agreement check), each
              with its DEFAULT video and that video's sha256 from the launch's run.json, or the reason why it is never
              judged (EXCLUDED; counted, never sampled or labelled)
  votes       a vote is the JSON object after the last </think> of one reply (parse_answer), checked against the
              schema and rules of contract.json (check_vote): a fail needs a mode and a fault of ego or unclear; a
              collision with fault not-ego is a pass with the incident contact-not-ego. decide(): a strict majority of
              the n votes (an invalid vote counts against it), confidence = agree / n; no majority, or a majority of
              cannot-tell, is inconclusive. Fewer valid votes than a majority needs is an error row (format)
  milestones  the moments that the judge cites, from the closed list of events, with their frame ranges inside the
              frames it saw; a fail cites at least one
  order       the optional order check: seeded shuffled frames and Spearman's rho of the model's progress values
  key         the cache key of a row: the video's sha256, the model and its revision, the sha256 of contract.json and of
              the judge's hash lock, and the run's vote settings. A row of an earlier judge run with the same key is
              copied (reused_from) and uses no GPU time
  values      rollout_value(): the values of the metric contract's rollout_judge block (rollout_fail and others).
              inconclusive, excluded and error rows give no value: never a label, a training row or a gate value
  notes       note_texts() and apply_notes(): each milestone note passes the Cosmos text guardrail
              (scripts/cosmos3/text_guard.py check) before the runner uploads the rows, the reused rows too. A note that
              does not pass is empty, with its verdict in note_guardrail

The judge is advisory in this sample: its outcomes never change a verdict (scripts/flywheel/pairs.py refuses a
higher tier), whatever the agreement check with people says. R-CONF: a row holds the rollout's identity, states,
names and frame ranges; a note is free text kept in the row only, and only after it passes the text guardrail. A vote's
invalid reason is a fixed text. The CLI prints counts and states only, the runner's judge.log counts only.

The command line runs on the GPU host (scripts/run_rollout_judge.sh) with the host's python3:

  python3 -I core.py items --bucket <artifacts bucket> --source <stage>/<run-id> --out items.json
  python3 -I core.py reuse --bucket <artifacts bucket> --out reuse.jsonl [--runs N]
  python3 -I core.py notes --outcomes outcomes.jsonl --out notes.json
  python3 -I core.py apply-notes --outcomes outcomes.jsonl --verdicts note-verdicts.json --summary summary.json

It reads S3 with the AWS CLI (aws s3 cp … -), read only. It runs on Python 3.10 and newer (no newer syntax).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTRACT_PATH = HERE / "contract.json"
LOCK_PATH = HERE / "requirements.txt"
ROW_V = SUMMARY_V = 1
OUTCOMES_FILE, SUMMARY_FILE, ITEMS_FILE = "outcomes.jsonl", "summary.json", "items.json"
# flywheel-label-sample: the agreement check's sample, so a new judge version judges again only what people labelled
SOURCES = ("alpasim", "alpasim-batch", "flywheel-mine", "flywheel-label-sample")
SAMPLE_FILE = "sample.json"  # the sample of a flywheel-label-sample run
STATUSES = ("judged", "excluded", "error")
# launch-not-ok, suite, logged-ego and dropped name a whole launch. no-rollout: a mined failure whose index its
# launch's results-summary.json does not hold. layout-changed comes from frames.py
EXCLUDED = (
    "launch-not-ok",
    "suite",
    "logged-ego",
    "dropped",
    "no-rollout",
    "rollout-error",
    "non-finite-metric",
    "no-video",
    "layout-changed",
    "over-limit",
)
ERRORS = ("format", "decode", "model")
INCONCLUSIVE = "inconclusive"
INCONCLUSIVE_REASONS = ("no-majority", "cannot-tell", "render-artefact")
INCIDENT = "contact-not-ego"
SAME_FAMILY, FAMILY_UNKNOWN = "same-family-as-policy", "policy-family-unknown"
MILESTONE_MODES = ("auto", "always", "off")
# Named in the row when they fired (no values)
SCORER_EVENTS = (
    "collision_any",
    "collision_front",
    "collision_lateral",
    "collision_rear",
    "collision_at_fault",
    "offroad",
    "wrong_lane",
    "safety_monitor_triggered",
)
# Without these as finite numbers the scorers cannot be compared: non-finite-metric (offroad only with a map)
NEEDED = ("collision_at_fault",)
NEEDED_WITH_MAP = ("offroad",)
# The order check's motion, else a batch row's driven_m. Never shown to the model
MOTION_METRIC = "dist_traveled_m"
# The earlier judge runs whose rows a run can reuse (newest first)
REUSE_RUNS = 10
# A copy of JUDGE_MAX_ROLLOUTS of stacks/sfn_runner/stages.py, whose billing guard covers that many: the GPU host has
# no stages.py (tests compare them). The rest is excluded over-limit
MAX_ROLLOUTS = 200
# The plan's estimate, not measured
EST_SECONDS_PER_ROLLOUT, EST_SETUP_MIN = 40, 10
# Bytes per source document (a batch's runs.json of 200 launches stays far below)
READ_MAX = 32 * 1024 * 1024
_ULID = r"[0-7][0-9a-hjkmnp-tv-z]{25}"
REF_RE = re.compile(rf"({'|'.join(map(re.escape, SOURCES))})/({_ULID})")
ID_RE = re.compile(r"[A-Za-z0-9@=._-]{1,160}")
HEX64 = re.compile(r"[0-9a-f]{64}")


class Refused(ValueError):
    """A source run that the judge cannot read. The text is one line."""


def _load(name: str, *paths: Path):
    for p in paths:
        if p.is_file():
            spec = importlib.util.spec_from_file_location(name, p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError(f"{paths[0].name} not found")


# stacks/layout.py, next to the deployed scripts or in the checkout
LAYOUT = _load("_pai_rj_layout", HERE.parent / "layout.py", HERE.parent.parent / "stacks" / "layout.py")


# --- the contract ------------------------------------------------------------------------------------------------
def _box_ok(box, size) -> bool:
    return (
        isinstance(box, list)
        and len(box) == 4
        and all(isinstance(v, int) and not isinstance(v, bool) for v in box)
        and 0 <= box[0] < box[2] <= size[0]
        and 0 <= box[1] < box[3] <= size[1]
    )


def _overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def load_contract(path: Path = CONTRACT_PATH) -> dict:
    """contract.json, checked: the lists, the vote and frame settings, and the panels inside the frame and apart from
    every never box (the metrics table). ValueError when it breaks a rule."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    lay = doc.get("layout") or {}
    size = lay.get("size")
    if not (isinstance(size, list) and len(size) == 2 and all(isinstance(v, int) and v > 0 for v in size)):
        raise ValueError(f"{path}: layout.size is [width, height]")
    panels, never = lay.get("panels") or {}, lay.get("never") or {}
    if set(panels) != {"camera", "map"} or not never:
        raise ValueError(f"{path}: layout.panels are camera and map, and layout.never names the table")
    for name, box in [*panels.items(), *never.items()]:
        if not _box_ok(box, size):
            raise ValueError(f"{path}: layout box {name} is not [x0, y0, x1, y1] inside the frame")
    if any(_overlap(p, n) for p in panels.values() for n in never.values()):
        raise ValueError(f"{path}: a panel overlaps a never box: the judge would see the metrics table")
    if panels["camera"][3] - panels["camera"][1] != panels["map"][3] - panels["map"][1]:
        raise ValueError(f"{path}: the camera and map panels have one height (they go side by side)")
    text, cam = lay.get("driver_text"), panels["camera"]
    if not _box_ok(text, size) or (text[0], text[2]) != (cam[0], cam[2]) or text[1] < cam[1] or text[3] > cam[3]:
        raise ValueError(f"{path}: layout.driver_text is a band of the camera panel, over its whole width")
    for k in ("outcomes", "modes", "faults", "events"):
        v = doc.get(k)
        if not isinstance(v, list) or not v or not all(isinstance(x, str) for x in v) or len(set(v)) != len(v):
            raise ValueError(f"{path}: {k} is a list of unique words")
    if (
        doc["outcomes"] != ["pass", "fail", "cannot-tell"]
        or "collision" not in doc["modes"]
        or set(doc["faults"]) != {"ego", "not-ego", "unclear"}
    ):
        raise ValueError(
            f"{path}: outcomes pass, fail, cannot-tell; modes with collision; faults ego, not-ego, unclear"
        )
    votes = doc.get("votes") or {}
    if votes.get("n") not in votes.get("allowed", ()) or any(n % 2 == 0 for n in votes["allowed"]):
        raise ValueError(f"{path}: votes.n is one of votes.allowed, odd numbers")
    if not isinstance(doc.get("prompt_revision"), int) or not isinstance(doc.get("prompts"), dict):
        raise ValueError(f"{path}: prompt_revision and prompts")
    return doc


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


FIELD_RE = re.compile(r"\{([a-z_]+)\}")


def prompt(contract: dict, name: str, **values) -> str:
    """One prompt of the contract (its lines joined), with each {field} filled. Only a {word} is a field, so the
    prompts' JSON examples ({"outcome": …}) stay as they are; KeyError for a field without a value."""
    return FIELD_RE.sub(lambda m: str(values[m.group(1)]), "\n".join(contract["prompts"][name]))


# --- the source run and its rollouts -------------------------------------------------------------------------------
def parse_ref(ref) -> tuple[str, str]:
    """(stage, run_id) of SOURCE_RUN: <alpasim|alpasim-batch|flywheel-mine|flywheel-label-sample>/<run-id>."""
    m = REF_RE.fullmatch(str(ref or ""))
    if not m:
        raise Refused(f"{str(ref)[:80]!r}: SOURCE_RUN is <{'|'.join(SOURCES)}>/<run-id>")
    return m.group(1), m.group(2)


def folder(stage: str, run_id: str) -> str:
    return LAYOUT.run_prefix(stage, run_id, "artifacts")


def families(text) -> dict:
    """{driver: family} of PIN_POLICY_FAMILIES (stacks/pins.py POLICY_PINS: 'driver=family …')."""
    out = {}
    for w in str(text or "").split():
        d, _, f = w.partition("=")
        if d and f:
            out[d] = f
    return out


def policy_family(driver: str, fams: dict) -> str:
    """The family of a launch's driver: a batch label <driver>@alpagym:<run> takes its base driver's family (AlpaGym
    trains that driver), a driver outside POLICY_PINS (a plugin, vavam) is unknown."""
    return fams.get(str(driver or "").split("@", 1)[0], "unknown")


def family_warning(judge_family: str, policy: str) -> str | None:
    if policy == "unknown":
        return FAMILY_UNKNOWN
    return SAME_FAMILY if policy == judge_family else None


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _row(x) -> dict:
    """One rollout row of results-summary.json rollouts[] or of a batch's per_rollout: its IDs, its finite metrics, the
    names of the metrics that are not finite numbers, error, status and failure_reason."""
    x = x if isinstance(x, dict) else {}
    m = x.get("metrics") if isinstance(x.get("metrics"), dict) else None
    good = {k: float(v) for k, v in (m or {}).items() if isinstance(k, str) and _finite(v)}
    bad = sorted(k for k, v in (m or {}).items() if isinstance(k, str) and not _finite(v) and k != "error")
    error = bool(x["error"]) if "error" in x else (m is None or bool(m.get("error")))
    facts = x.get("facts") if isinstance(x.get("facts"), dict) else {}
    driven = (facts.get("motion") or {}).get("driven_m") if isinstance(facts.get("motion"), dict) else None
    return {
        "motion_m": good.get(MOTION_METRIC, driven if _finite(driven) else None),
        # the scene's ID: scene_key in AlpaSim's results-summary.json, clipgt_id in a batch's per_rollout
        "clipgt_id": next(
            (x[c] for c in ("scene_key", "clipgt_id") if isinstance(x.get(c), str) and ID_RE.fullmatch(x[c])), None
        ),
        "rollout_id": x.get("rollout_id")
        if isinstance(x.get("rollout_id"), str) and ID_RE.fullmatch(x["rollout_id"])
        else None,
        "metrics": good,
        "nonfinite": bad,
        "error": error,
        "status": x.get("status") if x.get("status") in ("pass", "fail", "unscored") else None,
        "failure_reason": x.get("failure_reason")
        if isinstance(x.get("failure_reason"), str) and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", x["failure_reason"])
        else None,
    }


def _params(doc) -> dict:
    return doc.get("params") if isinstance(doc, dict) and isinstance(doc.get("params"), dict) else {}


def _run_launch(record, summary, run_id: str) -> dict:
    """The one launch of an alpasim run from its run.json and aggregate/results-summary.json."""
    p = _params(record)
    ok = isinstance(record, dict) and record.get("status") == "SUCCEEDED" and isinstance(summary, dict)
    rollouts = summary.get("rollouts") if isinstance(summary, dict) else None
    dropped = ok and rollouts == [] and summary.get("metrics_results") == []
    return {
        "launch": f"alpasim/{run_id}",
        "run_id": run_id,
        "status": "DROPPED" if dropped else "OK" if ok and isinstance(rollouts, list) else "FAIL",
        "suite": bool(p.get("suite")),
        "logged": p.get("ego") == "logged",
        "scenario": "",
        "driver": str(p.get("driver") or ""),
        "repeat": 1,
        "has_map": str(p.get("scene_has_map")) != "0",
        "rows": [_row(x) for x in rollouts] if ok and isinstance(rollouts, list) else [],
        "record": record,
    }


def _batch_launches(runs) -> list:
    """The launches of an alpasim-batch's runs.json (scripts/alpasim_batch.py): status, the suite and consistency
    flags, the driver label, scenario, repeat and per-rollout rows. Their run.json is read apart (videos)."""
    if not isinstance(runs, list):
        raise Refused("runs.json is not a list of launches")
    out = []
    for r in runs:
        if not isinstance(r, dict):
            raise Refused("runs.json: a launch that is not a mapping")
        rid = str(r.get("run_id") or "")
        rec = r.get("record") if isinstance(r.get("record"), dict) else {}
        ok_id = bool(LAYOUT.RUN_ID_RE.fullmatch(rid))
        out.append(
            {
                "launch": f"alpasim/{rid}" if ok_id else None,
                "run_id": rid if ok_id else None,
                "status": str(r.get("status") or ""),
                "suite": str(r.get("scene") or "").startswith("suite:"),
                "logged": r.get("consistency") is True or "logged" in (r.get("ego"), rec.get("ego")),
                "scenario": str(r.get("scenario") or ""),
                "driver": str(r.get("driver") or ""),
                "repeat": r.get("repeat") if isinstance(r.get("repeat"), int) else 1,
                "has_map": str(rec.get("scene_has_map")) != "0",
                "rows": [_row(x) for x in r.get("per_rollout") or [] if isinstance(r.get("per_rollout"), list)],
                "record": None,
            }
        )
    return out


def _picked(entries) -> dict:
    """{launch run ID: {rollout index, …}} of the {launch, rollout} entries."""
    out: dict = {}
    for f in entries:
        if not isinstance(f, dict):
            continue
        m = re.fullmatch(rf"alpasim/({_ULID})", str(f.get("launch") or ""))
        if m and isinstance(f.get("rollout"), int) and not isinstance(f["rollout"], bool) and f["rollout"] >= 0:
            out.setdefault(m.group(1), set()).add(f["rollout"])
    return out


def _mined(doc) -> dict:
    """{launch run ID: {rollout index, …}} of the failures in a flywheel-mine run's failures.json."""
    if not isinstance(doc, dict) or not isinstance(doc.get("scenes"), list):
        raise Refused("failures.json has no scenes")
    return _picked(f for s in doc["scenes"] for f in (s.get("failures") if isinstance(s, dict) else None) or [])


def _sampled(doc) -> dict:
    """{launch run ID: {rollout index, …}} of the rollouts in a flywheel-label-sample run's sample.json."""
    if not isinstance(doc, dict) or not isinstance(doc.get("items"), list):
        raise Refused(f"{SAMPLE_FILE} has no items")
    return _picked(e.get("item") for e in doc["items"] if isinstance(e, dict))


def launches(ref: str, read) -> tuple[list, dict]:
    """The launches of a source run and the run.json of each one read (videos): read(key) gives the parsed JSON of a
    key of the artifacts bucket, or None. Refused when the source has no record of its kind."""
    stage, rid = parse_ref(ref)
    base = folder(stage, rid)
    if stage == "alpasim":
        record = read(base + "run.json")
        if not isinstance(record, dict):
            raise Refused(f"{ref}: no run.json")
        return [_run_launch(record, read(base + "aggregate/results-summary.json"), rid)], {rid: record}
    if stage == "alpasim-batch":
        runs = read(base + "runs.json")
        if runs is None:
            raise Refused(f"{ref}: no runs.json (a batch that has not ended?)")
        out = _batch_launches(runs)
        records = {
            ln["run_id"]: read(folder("alpasim", ln["run_id"]) + "run.json")
            for ln in out
            if ln["run_id"] and ln["status"] == "OK"
        }
        return out, records
    wanted = _mined(read(base + "failures.json")) if stage == "flywheel-mine" else _sampled(read(base + SAMPLE_FILE))
    out, records = [], {}
    for lrid in sorted(wanted):
        f = folder("alpasim", lrid)
        rec = read(f + "run.json")
        ln = _run_launch(rec, read(f + "aggregate/results-summary.json"), lrid)
        ln["only"] = sorted(wanted[lrid])
        out.append(ln)
        records[lrid] = rec
    return out, records


VIDEO_PATH = re.compile(r"[A-Za-z0-9@=._-]+(/[A-Za-z0-9@=._-]+)*\.mp4")


def default_video(record, run_id: str, clipgt_id: str, rollout_id: str) -> tuple[str, str] | None:
    """(key, sha256) of the DEFAULT video of one rollout among the outputs of the launch's run.json
    (scripts/run_alpasim.sh upload_videos: video:<clipgt_id>/<rollout_id>/<name>_default.mp4). The key must be in the
    launch's own run folder (layout.parse_run_folder: stage alpasim, run_id), with no . or .. segment, because the
    runner copies it to a local path of the same name. Never the reasoning-overlay video. None when the record has
    none, or none with its sha256."""
    if not isinstance(record, dict):
        return None
    head = f"video:{clipgt_id}/{rollout_id}/"
    got = []
    for e in record.get("outputs") or []:
        if not isinstance(e, dict) or not str(e.get("name") or "").startswith(head):
            continue
        name, uri, sha = e["name"], str(e.get("uri") or ""), e.get("sha256")
        if not name.endswith("_default.mp4") or name.endswith("_reasoning_overlay.mp4") or ".." in name:
            continue
        m = re.fullmatch(r"s3://[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]/(runs/.+)", uri)
        key = m.group(1) if m else ""
        where = LAYOUT.parse_run_folder("artifacts", key)
        if not (
            where
            and where["stage"] == "alpasim"
            and where["run_id"] == run_id
            and VIDEO_PATH.fullmatch(where["path"])
            and not {".", ".."} & set(key.split("/"))
        ):
            continue
        if isinstance(sha, str) and HEX64.fullmatch(sha):
            got.append((key, sha))
    return sorted(got)[0] if got else None


# The drivers that return no reasoning text at ALPASIM_REF
NO_TEXT_DRIVERS = ("vavam",)
NO_TEXT_OVERRIDE = "eval.parse_unstructured_debug_info=false"


def driver_text(record) -> bool:
    """Whether the DEFAULT video of a launch can show the driver's own reasoning (AlpaSim writes it on the camera panel
    when it parses the driver's debug info, its default). False only for a launch whose run.json says that it cannot:
    a library launch (alpasim_batch.py LIBRARY_EVAL_OVERRIDE), or a driver without such text."""
    p = record.get("params") if isinstance(record, dict) else None
    p = p if isinstance(p, dict) else {}
    parse = [x for x in str(p.get("wiz_extra") or "").split(";") if x.split("=")[0].endswith("debug_info")]
    return p.get("driver") not in NO_TEXT_DRIVERS and parse[-1:] != [NO_TEXT_OVERRIDE]


def _scorers(row: dict) -> dict:
    return {
        "status": row["status"],
        "failure_reason": row["failure_reason"],
        "events": [e for e in SCORER_EVENTS if row["metrics"].get(e, 0) > 0],
    }


def items(ref: str, read, fams: dict, max_rollouts: int | None = None, cap: bool = True) -> dict:
    """The rollouts of a source run: {source, launches, rollouts, items: [{item, scorers, motion_m, policy_family}],
    excluded: [row], not_read: [{launch, reason, rollouts}]}. An item is judged; an excluded row is written as it is.
    max_rollouts (at most MAX_ROLLOUTS, also without it): the items after the first ones are excluded over-limit.
    cap=False: no limit (the population of the agreement check's sample, which no judge run reads whole)."""
    most = min(max_rollouts or MAX_ROLLOUTS, MAX_ROLLOUTS) if cap else math.inf
    lns, records = launches(ref, read)
    out = {"source": ref, "launches": len(lns), "rollouts": 0, "items": [], "excluded": [], "not_read": []}
    for ln in lns:
        reason = (
            ("suite" if ln["suite"] else "logged-ego" if ln["logged"] else None)
            if ln["status"] == "OK"
            else "dropped"
            if ln["status"] == "DROPPED"
            else "launch-not-ok"
        )
        rows = ln["rows"]
        picks = ln.get("only")
        idx = list(range(len(rows))) if picks is None else list(picks)
        if reason or not ln["launch"]:
            out["not_read"].append({"launch": ln["launch"], "reason": reason or "launch-not-ok", "rollouts": len(idx)})
            continue
        record = records.get(ln["run_id"])
        for i in idx:
            row = rows[i] if i < len(rows) else None
            out["rollouts"] += 1
            item = {
                "launch": ln["launch"],
                "scenario": ln["scenario"] or None,
                "driver": ln["driver"],
                "repeat": ln["repeat"],
                "rollout": i,
                "clipgt_id": (row or {}).get("clipgt_id"),
                "rollout_id": (row or {}).get("rollout_id"),
            }
            if row is None:
                out["excluded"].append(excluded_row(item, "no-rollout"))
                continue
            need = NEEDED + (NEEDED_WITH_MAP if ln["has_map"] else ())
            video = (
                default_video(record, ln["run_id"], row["clipgt_id"], row["rollout_id"])
                if row["clipgt_id"] and row["rollout_id"]
                else None
            )
            why = (
                "rollout-error"
                if row["error"]
                else "non-finite-metric"
                if any(m not in row["metrics"] for m in need)
                else "no-video"
                if video is None
                else None
            )
            if why is None and len(out["items"]) >= most:
                why = "over-limit"
            if why:
                out["excluded"].append(excluded_row(item, why))
                continue
            item.update(video=video[0], video_sha256=video[1])
            out["items"].append(
                {
                    "item": item,
                    "driver_text": driver_text(record),
                    "scorers": _scorers(row),
                    "motion_m": row["motion_m"],
                    "policy_family": policy_family(ln["driver"], fams),
                }
            )
    return out


def excluded_row(item: dict, why: str) -> dict:
    if why not in EXCLUDED:
        raise ValueError(why)
    return {"v": ROW_V, "status": "excluded", "excluded": why, "item": item}


def error_row(item: dict, why: str, **extra) -> dict:
    if why not in ERRORS:
        raise ValueError(why)
    return {"v": ROW_V, "status": "error", "error": why, "item": item, **extra}


# --- the cache key ---------------------------------------------------------------------------------------------------
def canonical(values: dict) -> bytes:
    return json.dumps(values, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def settings(votes: int, milestones: str, order_check: bool) -> dict:
    if milestones not in MILESTONE_MODES:
        raise ValueError(f"MILESTONES={milestones!r}: one of {', '.join(MILESTONE_MODES)}")
    return {"votes": int(votes), "milestones": milestones, "order_check": bool(order_check)}


def cache_key(
    video_sha256: str, model: str, revision: str, contract_sha256: str, lock_sha256: str, run_settings: dict
) -> str:
    """The key of one judged row: the same video, model, revision, contract, hash lock and vote settings give the same
    key, so a row can be reused (the frame settings, panels and prompts are in the contract)."""
    return hashlib.sha256(
        canonical(
            {
                "video_sha256": video_sha256,
                "model": f"{model}@{revision}",
                "contract": contract_sha256,
                "lock": lock_sha256,
                **run_settings,
            }
        )
    ).hexdigest()


def seed(key: str, repeat: str = "") -> int:
    """The sampling seed of a row, from its key. repeat: the run ID of a repeat (REUSE=0), which samples other votes:
    with the same seed, the flip rate of the agreement check would be 0 by construction."""
    return int((hashlib.sha256(f"{key} {repeat}".encode()).hexdigest() if repeat else key)[:8], 16)


# --- votes -----------------------------------------------------------------------------------------------------------
def parse_answer(reply) -> dict | None:
    """The first JSON object after the last </think> of a reply (the whole reply without one), or None."""
    text = str(reply or "").rpartition("</think>")[2]
    start = text.find("{")
    while start != -1:
        depth, quoted, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if quoted:
                esc, quoted = (False, quoted) if esc else (c == "\\", c != '"')
                continue
            if c == '"':
                quoted = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : i + 1])
                    except ValueError:
                        break
                    return obj if isinstance(obj, dict) else None
        start = text.find("{", start + 1)
    return None


VOTE_FIELDS = {"outcome", "mode", "fault", "artefact"}


def check_vote(obj, contract: dict) -> tuple[dict | None, str | None]:
    """(vote, None) or (None, why) for one parsed answer. A vote: {outcome, mode, fault, incident, artefact}."""
    if not isinstance(obj, dict) or "outcome" not in obj or set(obj) - VOTE_FIELDS:
        return None, f"one object with {', '.join(sorted(VOTE_FIELDS))}"
    out, mode, fault = obj["outcome"], obj.get("mode"), obj.get("fault")
    art = obj.get("artefact", False)
    if out not in contract["outcomes"] or not isinstance(art, bool):
        return None, f"outcome is one of {', '.join(contract['outcomes'])}, artefact true or false"
    # Fixed reasons only: the row keeps the reason, and a reason holds no text of the model
    if mode is not None and mode not in contract["modes"]:
        return None, "mode is not in the list"
    if fault is not None and fault not in contract["faults"]:
        return None, "fault is not ego, not-ego or unclear"
    if out == "fail":
        if mode is None or fault is None:
            return None, "a fail needs a mode and a fault"
        if fault == "not-ego":
            if mode != "collision":
                return None, "a fail is the ego's (fault ego or unclear); only a contact can be another's"
            return {"outcome": "pass", "mode": None, "fault": None, "incident": INCIDENT, "artefact": False}, None
        return {"outcome": "fail", "mode": mode, "fault": fault, "incident": None, "artefact": False}, None
    if out == "pass":
        incident = INCIDENT if (mode, fault) == ("collision", "not-ego") else None
        return {"outcome": "pass", "mode": None, "fault": None, "incident": incident, "artefact": False}, None
    return {"outcome": "cannot-tell", "mode": None, "fault": None, "incident": None, "artefact": art}, None


def vote(reply, contract: dict) -> tuple[dict | None, str | None]:
    """check_vote of parse_answer: (vote, None), or (None, why) for a reply that needs its one repair."""
    obj = parse_answer(reply)
    if obj is None:
        return None, "no JSON object after </think>"
    return check_vote(obj, contract)


def decide(votes: list, n: int, contract: dict) -> dict:
    """The row's decision from n votes (each a vote, or {"invalid": why} after its repair). status judged with outcome
    pass, fail or inconclusive, or status error (format) with fewer valid votes than a majority needs."""
    valid = [v for v in votes if isinstance(v, dict) and "invalid" not in v]
    need = n // 2 + 1
    if len(votes) != n:
        raise ValueError(f"{len(votes)} votes for n={n}")
    if len(valid) < need:
        return {"status": "error", "error": "format", "valid_votes": len(valid)}
    counts = Counter(v["outcome"] for v in valid)
    order = contract["outcomes"]
    top, agree = max(counts.items(), key=lambda kv: (kv[1], -order.index(kv[0])))
    out = {
        "status": "judged",
        "outcome": top,
        "mode": None,
        "fault": None,
        "incident": None,
        "reason": None,
        "valid_votes": len(valid),
        "agree": agree,
        "confidence": round(agree / n, 3),
        "mode_split": False,
    }
    if agree < need:
        out.update(outcome=INCONCLUSIVE, reason="no-majority")
    elif top == "cannot-tell":
        arts = sum(v["artefact"] for v in valid if v["outcome"] == top)
        out.update(outcome=INCONCLUSIVE, reason="render-artefact" if arts * 2 > agree else "cannot-tell")
    elif top == "fail":
        fails = [v for v in valid if v["outcome"] == "fail"]
        modes = Counter(v["mode"] for v in fails)
        best = max(modes.values())
        tied = [m for m in contract["modes"] if modes.get(m) == best]
        faults = Counter(v["fault"] for v in fails).most_common()
        fault = faults[0][0] if len(faults) == 1 or faults[0][1] > faults[1][1] else "unclear"
        out.update(mode=tied[0], mode_split=len(tied) > 1, fault=fault)
    else:
        passes = [v for v in valid if v["outcome"] == "pass"]
        if sum(v["incident"] == INCIDENT for v in passes) * 2 > len(passes):
            out["incident"] = INCIDENT
    return out


def vote_record(v: dict | None, repaired: bool) -> dict:
    """A vote as the row keeps it (no reply text)."""
    if not isinstance(v, dict) or "invalid" in v:
        return {"invalid": (v or {}).get("invalid", "unparsable")[:120], "repaired": repaired}
    return {
        "outcome": v["outcome"],
        "mode": v["mode"],
        "fault": v["fault"],
        "incident": v["incident"],
        "repaired": repaired,
    }


# --- milestones ------------------------------------------------------------------------------------------------------
def wants_milestones(mode: str, decision: dict, contract: dict) -> bool:
    if decision.get("status") != "judged" or mode == "off":
        return False
    return (
        mode == "always"
        or decision["outcome"] == "fail"
        or decision["confidence"] < contract["milestones"]["confidence_below"]
    )


def check_milestones(obj, n_frames: int, fps: float, contract: dict, outcome: str) -> tuple[list | None, str | None]:
    """(milestones, None) or (None, why): each {event, t_s: [start, end], frames: [first, last], note}, an event of
    the list, 0 <= start <= end <= the clip's length that the prompt states (n_frames / fps to 0.1 s; an end at that
    length is the last frame), a note of at most note_max characters. A fail cites at least one."""
    ms = contract["milestones"]
    length = round(n_frames / fps, 1) if fps > 0 else 0
    got = obj.get("milestones") if isinstance(obj, dict) else None
    if not isinstance(got, list) or len(got) > ms["max"]:
        return None, f"milestones is a list of at most {ms['max']}"
    out = []
    for m in got:
        if not isinstance(m, dict) or m.get("event") not in contract["events"]:
            return None, "each milestone has an event of the list"
        t = m.get("t_s")
        if not (isinstance(t, list) and len(t) == 2 and all(_finite(v) for v in t) and 0 <= t[0] <= t[1]):
            return None, "t_s is [start, end] in seconds, start <= end"
        if t[1] > length or n_frames < 1:
            return None, f"t_s {t} is outside the clip"
        frames = [min(int(v * fps), n_frames - 1) for v in t]
        note = m.get("note", "")
        if not isinstance(note, str) or len(note) > ms["note_max"]:
            return None, f"a note has at most {ms['note_max']} characters"
        out.append(
            {
                "event": m["event"],
                "t_s": [round(float(t[0]), 2), round(float(t[1]), 2)],
                "frames": frames,
                "note": " ".join(note.split()),
            }
        )
    if outcome == "fail" and not out:
        return None, "a fail cites at least one moment"
    return out, None


# --- the order check -------------------------------------------------------------------------------------------------
def order_frames(key: str, n_frames: int, k: int) -> list[int] | None:
    """The later frames of the order check, k evenly spaced after frame 0, in a random order seeded by the key; None
    when the clip has too few frames."""
    if n_frames < k + 1:
        return None
    picks = sorted({round(1 + i * (n_frames - 2) / max(1, k - 1)) for i in range(k)})
    if len(picks) < k:
        return None
    random.Random(seed(key)).shuffle(picks)
    return picks


def parse_order(obj, k: int) -> list[float] | None:
    got = obj.get("progress") if isinstance(obj, dict) else None
    if not isinstance(got, list) or len(got) != k or not all(_finite(v) and 0 <= v <= 100 for v in got):
        return None
    return [float(v) for v in got]


def _ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for t in range(i, j + 1):
            ranks[order[t]] = (i + j) / 2
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float | None:
    """Spearman's rho (average ranks for ties); None when a side has no spread."""
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if sx == 0 or sy == 0:
        return None
    return round(sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / (sx * sy), 3)


def order_applies(motion_m, contract: dict) -> tuple[bool, str | None]:
    if not _finite(motion_m):
        return False, "no motion record"
    if motion_m < contract["order_check"]["min_motion_m"]:
        return False, "the ego moved less than the minimum"
    return True, None


# --- rows, values and the summary ------------------------------------------------------------------------------------
def judged_row(
    entry: dict,
    decision: dict,
    votes: list,
    *,
    judge_family: str,
    key: str,
    frames: dict,
    sampled: int | None = None,
    milestones: list | None = None,
    milestones_error: str | None = None,
    order: dict | None = None,
    seconds: float | None = None,
) -> dict:
    """One judged (or format-error) row of outcomes.jsonl."""
    pf = entry["policy_family"]
    base = {
        "v": ROW_V,
        "item": entry["item"],
        "votes": votes,
        "n_votes": len(votes),
        "judge_family": judge_family,
        "policy_family": pf,
        "warning": family_warning(judge_family, pf),
        "key": key,
        "seed": seed(key) if sampled is None else sampled,
        "reused_from": None,
        "seconds": seconds,
        "frames": frames,
        "scorers": entry["scorers"],
    }
    if decision["status"] == "error":
        return {**base, "status": "error", "error": decision["error"], "valid_votes": decision["valid_votes"]}
    sc = entry["scorers"]["status"]
    agrees = decision["outcome"] == sc if decision["outcome"] in ("pass", "fail") and sc in ("pass", "fail") else None
    return {
        **base,
        "status": "judged",
        "outcome": decision["outcome"],
        "mode": decision["mode"],
        "fault": decision["fault"],
        "incident": decision["incident"],
        "reason": decision["reason"],
        "valid_votes": decision["valid_votes"],
        "agree": decision["agree"],
        "confidence": decision["confidence"],
        "mode_split": decision["mode_split"],
        "milestones": milestones or [],
        **({"milestones_error": milestones_error} if milestones_error else {}),
        "order_check": order or {"applied": False, "reason": "off"},
        "agrees_with_scorers": agrees,
    }


def reused_row(old: dict, entry: dict, run_ref: str) -> dict:
    """An earlier row of the same key for this rollout: its decision with this run's item and scorers."""
    return {
        **old,
        "item": entry["item"],
        "scorers": entry["scorers"],
        "policy_family": entry["policy_family"],
        "reused_from": run_ref,
    }


def rollout_value(row, metric: str) -> int | None:
    """The value of a rollout_judge metric of the metric contract for one row: 1 or 0 on a judged pass or fail (and
    for rollout_inconclusive on any judged row), else None. Inconclusive, excluded and error rows give no value."""
    if not isinstance(row, dict) or row.get("status") != "judged":
        return None
    out = row.get("outcome")
    if metric == "rollout_inconclusive":
        return int(out == INCONCLUSIVE)
    if out not in ("pass", "fail"):
        return None
    if metric == "rollout_fail":
        return int(out == "fail")
    if metric == "rollout_fail_at_fault":
        return int(out == "fail" and row.get("fault") == "ego")
    if metric.startswith("rollout_mode_"):
        return int(out == "fail" and str(row.get("mode") or "").replace("-", "_") == metric[len("rollout_mode_") :])
    raise ValueError(f"{metric}: not a rollout_judge metric")


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 1)


def summarize(rows: list, *, source: str, contract_sha256: str, not_read: list, extra: dict | None = None) -> dict:
    """summary.json: counts by status, outcome, mode, fault, excluded reason and error, the reused rows, the launches
    not read, the mean order rho, the p50 and p90 seconds, the family warnings and the keys of the rows judged in this
    run, not reused (the rows that a later run reuses: the plan of a later run reads them for its reuse count)."""
    judged = [r for r in rows if r.get("status") == "judged"]
    secs = [r["seconds"] for r in judged if _finite(r.get("seconds")) and not r.get("reused_from")]
    rhos = [
        r["order_check"]["rho"]
        for r in judged
        if (r.get("order_check") or {}).get("applied") and _finite(r["order_check"].get("rho"))
    ]
    return {
        "v": SUMMARY_V,
        "source_run": source,
        "rollout_judge_contract": contract_sha256,
        "rows": len(rows),
        "status": dict(Counter(r.get("status") for r in rows)),
        "outcome": dict(Counter(r["outcome"] for r in judged)),
        "mode": dict(Counter(r["mode"] for r in judged if r.get("mode"))),
        "fault": dict(Counter(r["fault"] for r in judged if r.get("fault"))),
        "inconclusive": dict(Counter(r["reason"] for r in judged if r.get("outcome") == INCONCLUSIVE)),
        "excluded": dict(Counter(r["excluded"] for r in rows if r.get("status") == "excluded")),
        "errors": dict(Counter(r["error"] for r in rows if r.get("status") == "error")),
        "reused": sum(bool(r.get("reused_from")) for r in judged),
        "not_read": [{k: x[k] for k in ("launch", "reason", "rollouts")} for x in not_read],
        "warnings": sorted({r["warning"] for r in rows if r.get("warning")}),
        "order_rho_mean": round(sum(rhos) / len(rhos), 3) if rhos else None,
        "seconds_p50": _pct(secs, 0.5),
        "seconds_p90": _pct(secs, 0.9),
        "judged_keys": sorted({r["key"] for r in judged if isinstance(r.get("key"), str) and not r.get("reused_from")}),
        **(extra or {}),
    }


# --- the text guardrail of the notes ---------------------------------------------------------------------------------
NOTE_VERDICTS = ("pass", "blocked", "error")
# The two reasons of check_vote that an earlier judge version kept with a quoted value of the model
_QUOTED_REASONS = (
    (re.compile(r"mode .* is not in the list", re.S), "mode is not in the list"),
    (re.compile(r"fault .* is not ego, not-ego or unclear", re.S), "fault is not ego, not-ego or unclear"),
)


def note_texts(rows: list) -> dict:
    """{"<row index>/<milestone index>": note} of each non-empty milestone note: the texts of the text guardrail."""
    out = {}
    for i, row in enumerate(rows):
        for j, m in enumerate((row.get("milestones") or []) if isinstance(row, dict) else []):
            if isinstance(m, dict) and isinstance(m.get("note"), str) and m["note"].strip():
                out[f"{i}/{j}"] = m["note"]
    return out


def apply_notes(rows: list, verdicts) -> tuple[list, dict]:
    """(rows, counts): a note whose verdict is pass stays, with "note_guardrail": "pass"; any other or no verdict
    empties it, with its verdict (error when there is none). A vote's invalid reason of an earlier judge version that
    quotes the model becomes its fixed text. counts: {"checked", "pass", "blocked", "error"}."""
    verdicts = verdicts if isinstance(verdicts, dict) else {}
    counts = dict.fromkeys(("checked", *NOTE_VERDICTS), 0)
    out = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            out.append(row)
            continue
        ms = []
        for j, m in enumerate(row.get("milestones") or []):
            if isinstance(m, dict) and isinstance(m.get("note"), str) and m["note"].strip():
                v = verdicts.get(f"{i}/{j}")
                v = v if v in NOTE_VERDICTS else "error"
                counts["checked"] += 1
                counts[v] += 1
                m = {**m, "note_guardrail": v} if v == "pass" else {**m, "note": "", "note_guardrail": v}
            ms.append(m)
        votes = []
        for vote_ in row.get("votes") or []:
            why = vote_.get("invalid") if isinstance(vote_, dict) else None
            for rx, fixed in _QUOTED_REASONS if isinstance(why, str) else ():
                if rx.fullmatch(why):
                    vote_ = {**vote_, "invalid": fixed}
            votes.append(vote_)
        row = {**row, "milestones": ms} if "milestones" in row else dict(row)
        out.append({**row, "votes": votes} if "votes" in row else row)
    return out, counts


def plan(got: dict, keys: list, reuse_keys: set) -> dict:
    """The plan of a judge run (counts and names only): the source's launches and rollouts, the rollouts to judge,
    those that an earlier run's row of the same key covers, the excluded ones by reason, the launches not read, the
    policy families with their warnings, and the estimate (not measured; the setup also when every rollout is
    reused, because the run still starts its instance, its venv and its videos)."""
    reuse = sum(k in reuse_keys for k in keys)
    judge = len(got["items"]) - reuse
    fams = Counter(e["policy_family"] for e in got["items"])
    return {
        "source": got["source"],
        "launches": got["launches"],
        "rollouts": got["rollouts"],
        "judge": judge,
        "reuse": reuse,
        "excluded": dict(Counter(r["excluded"] for r in got["excluded"])),
        "not_read": dict(Counter(x["reason"] for x in got["not_read"])),
        "policy_families": dict(fams),
        "estimate_min": math.ceil(judge * EST_SECONDS_PER_ROLLOUT / 60 + EST_SETUP_MIN),
    }


# --- the GPU host's reads (the AWS CLI, read only) -------------------------------------------------------------------
def s3_reader(bucket: str):
    """read(key) -> the parsed JSON of s3://bucket/key, or None when there is none (aws s3 cp … -)."""

    def read(key: str):
        r = subprocess.run(
            ["aws", "s3", "cp", f"s3://{bucket}/{key}", "-", "--quiet"], capture_output=True, timeout=300
        )
        if r.returncode != 0 or len(r.stdout) > READ_MAX:
            return None
        try:
            return json.loads(r.stdout)
        except ValueError:
            return None

    return read


def recent_runs(bucket: str, n: int = REUSE_RUNS) -> list[str]:
    """The newest n rollout-judge run folders (keys), newest first, from one recursive listing of their summary.json."""
    r = subprocess.run(
        ["aws", "s3", "ls", f"s3://{bucket}/runs/stage=rollout-judge/", "--recursive"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    found = set()
    for line in r.stdout.splitlines():
        key = line.split()[-1] if line.split() else ""
        got = LAYOUT.parse_run_folder("artifacts", key) if key.endswith("/" + SUMMARY_FILE) else None
        if got and got["stage"] == "rollout-judge" and got["path"] == SUMMARY_FILE:
            found.add((got["run_id"], got["prefix"]))
    return [p for _, p in sorted(found, reverse=True)[:n]]


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="core.py", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("items", help="the rollouts of a source run (items.json)")
    a.add_argument("--bucket", required=True)
    a.add_argument("--source", required=True)
    a.add_argument("--families", default="", help="PIN_POLICY_FAMILIES")
    a.add_argument("--max-rollouts", type=int, default=None)
    a.add_argument("--out", required=True)
    b = sub.add_parser("reuse", help="the judged rows of the newest rollout-judge runs (JSON lines)")
    b.add_argument("--bucket", required=True)
    b.add_argument("--runs", type=int, default=REUSE_RUNS)
    b.add_argument("--out", required=True)
    c = sub.add_parser("notes", help="the milestone notes of outcomes.jsonl for the text guardrail (notes.json)")
    c.add_argument("--outcomes", required=True)
    c.add_argument("--out", required=True)
    d = sub.add_parser("apply-notes", help="keep the notes that passed the text guardrail and empty the others")
    d.add_argument("--outcomes", required=True)
    d.add_argument("--verdicts", required=True, help="text_guard.py check's verdicts; unreadable: every note empty")
    d.add_argument("--summary", required=True)
    args = ap.parse_args(argv)
    if args.cmd in ("notes", "apply-notes"):
        outcomes = Path(args.outcomes)
        rows = [json.loads(line) for line in outcomes.read_text(encoding="utf-8").splitlines() if line.strip()]
        if args.cmd == "notes":
            texts = note_texts(rows)
            Path(args.out).write_text(json.dumps(texts), encoding="utf-8")
            print(f"notes: {len(texts)} to check")
            return 0
        try:
            verdicts = json.loads(Path(args.verdicts).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            verdicts = {}  # no check: every note is emptied
        rows, counts = apply_notes(rows, verdicts)
        outcomes.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
        summary_path = Path(args.summary)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary_path.write_text(json.dumps({**summary, "notes": counts}, indent=1, sort_keys=True), encoding="utf-8")
        print(
            f"notes: {counts['checked']} checked, {counts['pass']} kept, {counts['blocked']} blocked, "
            f"{counts['error']} not checked (emptied)"
        )
        return 0
    if args.cmd == "items":
        try:
            got = items(args.source, s3_reader(args.bucket), families(args.families), args.max_rollouts)
        except Refused as e:
            print(f"rollout-judge: {e}", file=sys.stderr)
            return 1
        Path(args.out).write_text(json.dumps(got), encoding="utf-8")
        print(
            f"items: {got['launches']} launches, {got['rollouts']} rollouts, {len(got['items'])} to judge, "
            f"{len(got['excluded'])} excluded, {len(got['not_read'])} launches not read"
        )
        return 0
    n = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for prefix in recent_runs(args.bucket, args.runs):
            r = subprocess.run(
                ["aws", "s3", "cp", f"s3://{args.bucket}/{prefix}{OUTCOMES_FILE}", "-", "--quiet"],
                capture_output=True,
                text=True,
                timeout=300,
            )
            ref = "rollout-judge/" + LAYOUT.parse_run_folder("artifacts", prefix)["run_id"]
            for line in r.stdout.splitlines() if r.returncode == 0 else ():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if (
                    isinstance(row, dict)
                    and row.get("status") == "judged"
                    and isinstance(row.get("key"), str)
                    and HEX64.fullmatch(row["key"])
                    and not row.get("reused_from")
                ):
                    f.write(json.dumps({**row, "reused_from": ref}) + "\n")
                    n += 1
    print(f"reuse: {n} judged rows of earlier runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
