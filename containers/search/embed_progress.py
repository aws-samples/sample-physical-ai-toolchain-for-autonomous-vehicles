"""progress.json of an embed run: how many of the new clips are done. The embed job replaces it after each group of
clips; `pai runs show|watch` and the run page of `pai ui` read it (summary). The standard library only: the CLI loads
this file by path, and the job passes its own S3 client.

A caption job that embeds can write the same file with the same functions."""

from __future__ import annotations

import datetime as dt
import functools
import importlib.util
import json
import os

NAME = "progress.json"  # in the run's folder
SCHEMA = 1
COUNTS = ("done", "total", "skipped", "refused")
MAX_CLIPS = 10**9  # a count above this is not of a real run: the file is not trusted


def _iso(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _time(s) -> dt.datetime | None:
    try:
        t = dt.datetime.fromisoformat(s.replace("Z", "+00:00")) if isinstance(s, str) else None
    except ValueError:
        return None
    return t if t and t.tzinfo else None


def doc(done: int, total: int, skipped: int, refused: int, started: float, now: float) -> dict:
    """The file's content. done: the new clips handled (embedded, skipped or refused) of total; started: the start of
    the first group (epoch s), so the rate leaves out the model load."""
    minutes = max(now - started, 0) / 60
    rate = round(done / minutes, 2) if done and minutes > 0 else None
    return {
        "schema": SCHEMA,
        "done": done,
        "total": total,
        "skipped": skipped,
        "refused": refused,
        "clips_per_min": rate,
        "started": _iso(started),
        "updated": _iso(now),
    }


@functools.cache
def _s3_put():
    """scripts/s3_put.py next to this file (the job's copy of pipeline/search/), else the checkout's"""
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, "s3_put.py"), os.path.join(here, "..", "..", "scripts", "s3_put.py")):
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("_pai_s3_put_progress", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError("s3_put.py")


def write(s3, bucket: str, key: str, d: dict, run: str) -> bool:
    """Replace the file, through s3_put (its PII tag: none, as it holds counts only). A failed write costs only the
    display, so the run goes on."""
    try:
        _s3_put().put(
            s3, bucket, key, body=json.dumps(d).encode(), pii="none", run=run, content_type="application/json"
        )
    except Exception as e:  # noqa: BLE001
        print(f"[progress] {key} not written: {type(e).__name__}", flush=True)
        return False
    return True


def summary(d, state: str | None) -> dict | None:
    """What a reader shows of the file, or None when it is not one. state: the run's state (running, ok, failed, …).
    While it runs: the estimated end (eta) from the rate at the last write. After it: left, the clips that the next
    embed takes (every clip without a vector, the skipped and refused ones too)."""
    if not isinstance(d, dict) or d.get("schema") != SCHEMA:
        return None
    if not all(type(d.get(k)) is int and 0 <= d[k] <= MAX_CLIPS for k in COUNTS) or d["done"] > d["total"]:
        return None
    rate = d.get("clips_per_min")
    rate = float(rate) if type(rate) in (int, float) and 0 < rate < MAX_CLIPS else None
    updated = _time(d.get("updated"))
    left = d["total"] - d["done"]
    out = {k: d[k] for k in COUNTS}
    out.update(left=left, clips_per_min=rate, updated=d["updated"] if updated else None, eta=None)
    if state == "running" and rate and updated and left:
        out["eta"] = (updated + dt.timedelta(minutes=left / rate)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return out
