#!/usr/bin/env python3
"""recipe_split.py — the split manifest of the Alpamayo 2 Edge SFT recipe from the recipe data of data samples
--format recipe (docs/design/alpamayo2-edge.md D14).

  recipe_split.py <out.json> (--val <recording>[,…] | --val-day <YYYY-MM-DD>[,…]) [--min-gap-s 86400] \
      <recipe.json> [<recipe.json> …]
  recipe_split.py files <recipe.json>

Each recipe.json (ncore_samples.build_recipe) names one recording of the recipe's Tartan layout and its Unix span. The
manifest is the recipe's driving.split_manifest for dataset tartan: whole recordings in train or val, each with its
start_time_us, end_time_us and time_reference unix, the form of the recipe's README. --val names the val recordings;
--val-day takes the recordings that start on those UTC days. The recipe audits the manifest again at every load
(prepare_driving_splits and its runtime audit); this script refuses earlier, before a GPU starts: a recording named
twice, a --val recording that no recipe.json names, a --val-day with no recording, an empty split, and a train and a
val recording less than --min-gap-s apart (the recipe's default of 24 h; the gap counts between the closest ends of
the spans). A temporal-only split: the drives of one site are not geographic separation (the recipe's README).

files prints the three files of the recording with their sha256, in the form of sha256sum -c, after it checks each
path (the recording's own folder, the recipe's file names only): the runner downloads only these paths and checks
them with sha256sum -c.

Standard library only (the launcher's and the runner's host python3 run it before the recipe's environment). Exit
codes: 0 written, 2 refused (nothing written).
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
from pathlib import Path

FORMAT = "alpamayo2edge_sft/tartan"  # ncore_samples.RECIPE_FORMAT
RECORDING = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")  # ncore_samples.RECORDING_ID
# ncore_samples.build_recipe writes these and no others
RECORDING_FILES = ("image_left_color.tar", "super_odom/odometry.npy", "super_odom/timestamps.txt")
SHA256 = re.compile(r"[0-9a-f]{64}")
DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
MAX_RECIPE_JSON = 1 << 20
MIN_GAP_S = 86_400


class Refused(ValueError):
    """A split that the recipe would refuse, or that this script cannot make (exit 2)."""


def read_recipe(path) -> dict:
    """One recipe.json: its recording and Unix span, by their rules."""
    p = Path(path)
    if p.is_symlink() or not p.is_file() or p.stat().st_size > MAX_RECIPE_JSON:
        raise Refused(f"{p.name}: not a regular recipe.json of at most {MAX_RECIPE_JSON} bytes")
    try:
        doc = json.loads(p.read_bytes())
    except ValueError:
        raise Refused(f"{p}: not JSON") from None
    ok = (
        isinstance(doc, dict)
        and doc.get("format") == FORMAT
        and isinstance(doc.get("recording"), str)
        and RECORDING.fullmatch(doc["recording"]) is not None
        and all(type(doc.get(k)) is int and doc[k] > 0 for k in ("start_time_us", "end_time_us"))
        and doc["start_time_us"] < doc["end_time_us"]
    )
    if not ok:
        raise Refused(f"{p}: not a recipe.json of {FORMAT} with a recording and its Unix span")
    return doc


def files(doc: dict) -> list[tuple[str, str]]:
    """The (sha256, path) of the recording's files: exactly RECORDING_FILES under <recording>/, each with a sha256."""
    got, rec = doc.get("files"), doc["recording"]
    want = {f"{rec}/{f}" for f in RECORDING_FILES}
    if not isinstance(got, dict) or set(got) != want:
        raise Refused(f"{rec}: files must be exactly {sorted(want)}")
    if not all(isinstance(v, str) and SHA256.fullmatch(v) for v in got.values()):
        raise Refused(f"{rec}: each file needs its sha256")
    return [(got[k], k) for k in sorted(got)]


def day_of(us: int) -> str:
    """The UTC day of a Unix time in µs, YYYY-MM-DD."""
    return datetime.datetime.fromtimestamp(us / 1e6, datetime.timezone.utc).strftime("%Y-%m-%d")


def val_of_days(docs: list[dict], days: list[str]) -> list[str]:
    """The recordings that start on one of the UTC days; a day with no recording is refused (a typo would move the
    whole val set to train)."""
    bad = [d for d in days if not DAY.fullmatch(d)]
    if bad:
        raise Refused(f"--val-day {', '.join(bad)}: a day is YYYY-MM-DD (UTC)")
    by_day = {}
    for d in docs:
        by_day.setdefault(day_of(d["start_time_us"]), []).append(d["recording"])
    empty = [d for d in days if d not in by_day]
    if empty:
        raise Refused(f"--val-day {', '.join(empty)}: no recording starts on that UTC day (days: {sorted(by_day)})")
    return sorted(r for d in days for r in by_day[d])


def split(docs: list[dict], val: list[str], min_gap_s: int = MIN_GAP_S) -> dict:
    """The manifest (module doc) of the recordings of docs, val in val and the rest in train."""
    recs = {}
    for d in docs:
        if d["recording"] in recs:
            raise Refused(f"{d['recording']}: named by two recipe.json files")
        recs[d["recording"]] = d
    missing = [r for r in val if r not in recs]
    if missing:
        raise Refused(f"--val {', '.join(missing)}: no recipe.json names it")
    train = sorted(r for r in recs if r not in val)
    val = sorted(set(val))
    if not train or not val:
        raise Refused(f"{len(train)} train and {len(val)} val recordings: each split needs one or more")
    for t in train:
        for v in val:
            a, b = recs[t], recs[v]
            gap = max(a["start_time_us"] - b["end_time_us"], b["start_time_us"] - a["end_time_us"]) / 1e6
            if gap < min_gap_s:
                raise Refused(
                    f"{t} (train) and {v} (val) are {max(gap, 0):.0f} s apart, less than {min_gap_s} s: the recipe's "
                    "audit refuses them (keep drives of one session in one split)"
                )
    return {
        "schema_version": 1,
        "dataset": "tartan",
        "train": train,
        "val": val,
        "recordings": {
            r: {
                "source_partition": "val" if r in val else "train",
                "start_time_us": recs[r]["start_time_us"],
                "end_time_us": recs[r]["end_time_us"],
                "time_reference": "unix",
            }
            for r in sorted(recs)
        },
    }


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        if argv[:1] == ["files"]:
            if len(argv) != 2:
                raise Refused("usage: recipe_split.py files <recipe.json>")
            sys.stdout.write("".join(f"{sha}  {path}\n" for sha, path in files(read_recipe(argv[1]))))
            return 0
        ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
        ap.add_argument("out", type=Path)
        which = ap.add_mutually_exclusive_group(required=True)
        which.add_argument("--val", help="the val recordings, comma-separated")
        which.add_argument("--val-day", help="the UTC days (YYYY-MM-DD) whose recordings are val, comma-separated")
        ap.add_argument("--min-gap-s", type=int, default=MIN_GAP_S)
        ap.add_argument("recipes", nargs="+", type=Path)
        a = ap.parse_args(argv)
        docs = [read_recipe(p) for p in a.recipes]
        if a.val_day is not None:
            val = val_of_days(docs, [d for d in a.val_day.split(",") if d])
        else:
            val = [v for v in a.val.split(",") if v]
        doc = split(docs, val, a.min_gap_s)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    a.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"split: {len(doc['train'])} train, {len(doc['val'])} val recordings -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
