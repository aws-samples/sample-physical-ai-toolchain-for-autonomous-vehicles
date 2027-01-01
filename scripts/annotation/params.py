#!/usr/bin/env python3
"""params.py — parameter check of launch annotation (standard library only). It is the one source of these rules.

bin/run-gpu.sh (before the launch, on the operator machine) and scripts/run_annotation.sh (on the GPU instance,
before it builds the environment) both check the environment variables with `python3 -I params.py`. If a value is
not valid, it prints the reasons and exits 1.
annotation_errors() in stacks/sfn_runner/stages.py is a copy of the same rules, because this file is not in the
Lambda asset. tests/test_annotation.py compares the two on the same inputs.
`python3 -I params.py manifest <manifest.json> <bucket>` (scripts/run_annotation.sh): the input of the autolabel run's
manifest.json as one tab-separated line (type, clip_id, uri, resolved_commit, lidar_id, reference_frame_id; "-" when
missing), or the reasons and exit 1.
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import List, Mapping, Tuple

# Source of the boxes to draw: cuboids = cuboids.json (tracked, NCore classes), detections = detections.jsonl (raw
# detections with model class and score), both = both (each label shows its source).
SOURCES = ("cuboids", "detections", "both")
_INT = re.compile(r"[1-9][0-9]*")
_NUM = re.compile(r"[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?")
RUN_REF = re.compile(r"[0-7][0-9a-hjkmnp-tv-z]{25}")  # a lower-case ULID (stacks/layout.py RUN_ID_RE)
CAMERAS_RE = re.compile(r"all|[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*")
CLIP_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
MANIFEST_KEYS = ("type", "clip_id", "uri", "resolved_commit", "lidar_id", "reference_frame_id")
_WORD = re.compile(r"[^\s\x00-\x1f\x7f]{1,1024}")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_LIDAR = re.compile(r"[A-Za-z0-9_.-]{1,128}")  # the form of LIDAR_ID in scripts/autolabel/params.py


def validate(env: Mapping[str, str]) -> List[str]:
    """Check only the values that are set: an empty value means the runner's default. Only AUTOLABEL_RUN is required."""
    err: List[str] = []

    def g(k: str) -> str:
        return env.get(k, "") or ""

    run = g("AUTOLABEL_RUN")
    if not run:
        err.append("AUTOLABEL_RUN=<autolabel run ID> is required")
    elif not RUN_REF.fullmatch(run):
        err.append(f"AUTOLABEL_RUN={run!r} must be a run ID (a lower-case ULID)")
    for k, lo, hi in (("FRAME_STEP", 1, 10**6), ("MAX_FRAMES", 1, 10**6), ("FPS", 1, 60)):
        v = g(k)
        if v and not (_INT.fullmatch(v) and lo <= int(v) <= hi):
            err.append(f"{k}={v!r} must be an integer in [{lo}, {hi}]")
    v = g("MIN_SCORE")
    if v and not (_NUM.fullmatch(v) and 0.0 <= float(v) <= 1.0):
        err.append(f"MIN_SCORE={v!r} must be a number in [0, 1]")
    if g("CAMERAS") and not CAMERAS_RE.fullmatch(g("CAMERAS")):
        err.append("CAMERAS must be 'all' or camera IDs separated by commas (e.g. camera_front_wide_120fov)")
    if g("SOURCE") and g("SOURCE") not in SOURCES:
        err.append(f"SOURCE must be one of {', '.join(SOURCES)}")
    if g("CLIP_ID") and not CLIP_RE.fullmatch(g("CLIP_ID")):
        err.append("CLIP_ID must be a PhysicalAI-AV clip UUID")
    if g("CLIP_ID") and g("DATASET_S3"):
        err.append("set only one of CLIP_ID, DATASET_S3 (default: the clip recorded in the autolabel run's manifest)")
    if ".." in g("DATASET_S3"):
        err.append("DATASET_S3: '..' not allowed")
    # The same rule as HF_DATASET_REV (scripts/autolabel/params.py): a branch or tag only with ALLOW_UNPINNED=1.
    v = g("HF_REVISION")
    if v and not (
        re.fullmatch(r"[0-9a-f]{40}", v) or (g("ALLOW_UNPINNED") == "1" and re.fullmatch(r"[A-Za-z0-9._/-]{1,64}", v))
    ):
        err.append("HF_REVISION must be a 40-hex commit of the dataset (a branch or tag only with ALLOW_UNPINNED=1)")
    return err


def manifest_input(doc: object, bucket: str) -> Tuple[List[str], List[str]]:
    """(values, errors) of the input of an autolabel run's manifest.json, in the order of MANIFEST_KEYS ("-" when
    missing). The autolabel run's role can also write that file, so each value that the runner can use gets the rule of
    the operator's input: one word without spaces or control characters (the fields of the tab-separated line cannot
    shift), a PhysicalAI-AV clip UUID, a 40-hex commit, a sequence under s3://<bucket>/datasets/ or ncore/ without '..'
    (not checked for a points run: the runner does not read its uri) and a sensor ID."""
    i = doc.get("input") if isinstance(doc, dict) else None
    i = i if isinstance(i, dict) else {}
    vals = [i.get(k) or "-" for k in MANIFEST_KEYS]
    err = [
        f"input.{k} must be one word"
        for k, v in zip(MANIFEST_KEYS, vals)
        if not (isinstance(v, str) and _WORD.fullmatch(v))
    ]
    if err:
        return vals, err
    kind, clip, uri, commit, lidar, _ = vals
    if clip != "-" and not CLIP_RE.fullmatch(clip):
        err.append("input.clip_id must be a PhysicalAI-AV clip UUID")
    if commit != "-" and not _COMMIT.fullmatch(commit):
        err.append("input.resolved_commit must be a 40-hex commit")
    if lidar != "-" and not _LIDAR.fullmatch(lidar):
        err.append("input.lidar_id must be a sensor ID (letters, digits, '_', '.', '-')")
    if (
        uri != "-"
        and kind != "points"
        and not (uri.startswith((f"s3://{bucket}/datasets/", f"s3://{bucket}/ncore/")) and ".." not in uri)
    ):
        err.append(f"input.uri must be under s3://{bucket}/datasets/ or ncore/ (no '..')")
    return vals, err


if __name__ == "__main__":
    if sys.argv[1:2] == ["manifest"] and len(sys.argv) == 4:
        try:
            with open(sys.argv[2], encoding="utf-8") as f:
                values, errors = manifest_input(json.load(f), sys.argv[3])
        except (OSError, ValueError) as e:
            values, errors = [], [f"cannot read {sys.argv[2]}: {type(e).__name__}"]
        if errors:
            sys.exit("the autolabel run's manifest.json:\n  " + "\n  ".join(errors))
        print("\t".join(values))
        sys.exit(0)
    errors = validate(os.environ)
    if errors:
        sys.exit("invalid annotation parameters:\n  " + "\n  ".join(errors))
