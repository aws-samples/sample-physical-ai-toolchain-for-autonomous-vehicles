#!/usr/bin/env python3
"""Checks of a NuRec training run that read only its files. scripts/run_nurec.sh runs this file inside the NuRec run
image (python3 -I, no network, read-only mounts). That python3 is the image's apt Python, which has no PyYAML, so the
file reads YAML with its own readers and uses the standard library only.

steps --run <the NRE run folder>: the training length of the run's settings against the step that the training
reached. It reads config/parsed.yaml and file names only, never a USDZ or a checkpoint, and prints key=value lines:

  expected  trainer.max_epochs x ceil(dataset.n_samples_per_epoch / (trainer.world_size x
            trainer.training_step_scaling_factor)); the last two are 1 when the settings do not have them. It is a
            lower bound: a phase after the epochs (a distillation) can only add steps.
  reached   the highest step in the names of the numbered USDZ files (artifacts/<step>.usdz), else in the names of
            the checkpoints (checkpoints/<step>.ckpt or …step=<step>….ckpt)
  source    artifacts, checkpoints or none
  state     complete (reached >= expected); short (a numbered USDZ below expected); unknown (no length in the
            settings, no step in a file name, or only a checkpoint below expected: the checkpoint that training keeps
            can be its best one, not its last one)
  why       for unknown, which of these three it is (the runner's warning prints it)
  interval  checkpoint.every_n_train_steps, when it is a number
  numbered  the count of numbered USDZ files
  drop      one line for each numbered USDZ file but the newest: the runner uploads only the newest

has --config <config/parsed.yaml> KEY...: one has=KEY line for each dotted KEY that the settings have (the runner
passes a validation override only for a key of the pinned image).

quality --metrics <metrics.yaml> --out <quality.json>: the metrics.yaml of NVIDIA's validation (mode=val) as
quality.json, the one place of the values. Each line is a state or a count, never a value (the runner's log is
nurec.log, which pai runs logs prints):

  state     measured (quality.json written), absent (no metrics.yaml) or failed (it does not read, its
            schema_version is not 2 or 5, or it has no finite test/psnr, test/ssim or test/lpips)
  frames    the per-frame rows; measures  the measures with a value (psnr_db, ssim, lpips); cameras  their count
  schema    the schema_version of metrics.yaml; why  for absent and failed, the reason

quality.json: {v: 1, source, nurec_ref, schema_version, program_version, cameras, frames, aggregated: {<measure>:
{mean, min, max, std}}, per_frame: [{camera, t_us, <measure>…}]}. aggregated is NVIDIA's aggregated_metrics (its
value when the aggregation is a mean, and <name>_min, _max, _std), else the statistics of the frames. A frame comes
from metrics.per_sequence.<sequence>.per_camera.<camera>: a list of samples, a mapping of samples or one list per
measure; its time is an integer timestamp in us, else none. Non-finite numbers are left out; a row's values are
rounded to 6 decimals, and the first MAX_FRAMES rows are kept. The shape at the pinned
NuRec commit is a check after deployment (docs/checks-after-deployment.md). nurec_ref is that commit.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

MAX_CONFIG_BYTES = 8 << 20
USDZ_DIRS = ("artifacts", "usd-out")  # the folders of a NuRec run's USDZ files
NUMBERED_USDZ = re.compile(r"([0-9]{1,12})\.usdz")
CKPT_NUMBERED = re.compile(r"([0-9]{1,12})\.ckpt")
CKPT_STEP = re.compile(r"(?:^|[^A-Za-z0-9_])step=([0-9]{1,12})(?![0-9])")  # PyTorch Lightning's epoch=E-step=S.ckpt
SECTIONS = ("trainer", "dataset", "checkpoint")  # the top-level mappings of parsed.yaml that steps reads
KEY = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)[ ]*:(?:[ ]+(.*?))?[ ]*")
INT = re.compile(r"[-+]?[0-9]+")
FLOAT = re.compile(r"[-+]?(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?|[-+]?[0-9]+[eE][-+]?[0-9]+")


def _get(cfg, path: str):
    for key in path.split("."):
        if not isinstance(cfg, dict) or key not in cfg:
            return None
        cfg = cfg[key]
    return cfg


def _positive(v, real: bool = False):
    """A positive int (not a bool); with real, also a positive finite float. None otherwise (a missing key, an
    interpolation that the saved settings did not resolve)."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int) and v > 0:
        return v
    if real and isinstance(v, float) and math.isfinite(v) and v > 0:
        return v
    return None


def _scalar(text: str):
    """A plain YAML scalar: an int, a float, else its text. A quoted value stays text, so it is never a number."""
    if text.startswith(("'", '"')):
        return text
    text = text.split(" #", 1)[0].strip()
    if INT.fullmatch(text):
        return int(text)
    if FLOAT.fullmatch(text):
        return float(text)
    return text


def settings(path: str) -> dict | None:
    """The scalars directly under the trainer, dataset and checkpoint mappings of config/parsed.yaml, as
    {section: {key: value}}. None when the file is missing, too large or not UTF-8. The file is a block-style dump, and
    the reader takes only the lines at the first indent under a section: a nested mapping, a list item or the next line
    of a long value sits deeper (or starts with "-") and is skipped."""
    try:
        if os.path.getsize(path) > MAX_CONFIG_BYTES:
            return None
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    cfg: dict = {}
    section = indent = None
    for line in lines:
        body = line.lstrip(" ")
        if not body or body.startswith("#"):
            continue
        depth = len(line) - len(body)
        m = KEY.fullmatch(body)
        if depth == 0:  # a section only when it opens a mapping
            opens = m is not None and (not m.group(2) or m.group(2).startswith("#"))
            section, indent = (m.group(1) if opens and m.group(1) in SECTIONS else None), None
            continue
        if section is None:
            continue
        indent = depth if indent is None else indent
        if depth == indent and m and m.group(2) and not body.startswith("-"):
            cfg.setdefault(section, {})[m.group(1)] = _scalar(m.group(2))
    return cfg


def _files(folder: str) -> list[str]:
    """The names of the regular files in folder (no links), or none."""
    try:
        with os.scandir(folder) as it:
            return [e.name for e in it if e.is_file(follow_symlinks=False)]
    except OSError:
        return []


def steps(run: str) -> dict:
    """The facts of the module docstring for one NRE run folder."""
    cfg = settings(os.path.join(run, "config", "parsed.yaml")) or {}
    epochs = _positive(_get(cfg, "trainer.max_epochs"))
    samples = _positive(_get(cfg, "dataset.n_samples_per_epoch"))
    world = _positive(_get(cfg, "trainer.world_size")) or 1
    factor = _positive(_get(cfg, "trainer.training_step_scaling_factor"), real=True) or 1
    expected = epochs * math.ceil(samples / (world * factor)) if epochs and samples else None
    usdz = sorted(
        (int(m.group(1)), f"{d}/{n}")
        for d in USDZ_DIRS
        for n in _files(os.path.join(run, d))
        for m in [NUMBERED_USDZ.fullmatch(n)]
        if m
    )
    ckpts = [
        int(m.group(1))
        for n in _files(os.path.join(run, "checkpoints"))
        if n.endswith(".ckpt")
        for m in [CKPT_NUMBERED.fullmatch(n) or CKPT_STEP.search(n)]
        if m
    ]
    source, reached = ("artifacts", usdz[-1][0]) if usdz else ("checkpoints", max(ckpts)) if ckpts else ("none", None)
    missing = [
        w
        for w, gone in (
            ("no length in config/parsed.yaml", expected is None),
            ("no step in a file name", reached is None),
        )
        if gone
    ]
    if missing:
        state, why = "unknown", " and ".join(missing)
    elif reached >= expected:
        state, why = "complete", ""
    elif source == "artifacts":
        state, why = "short", ""
    else:
        state, why = "unknown", "only a checkpoint below the length, which can be the best one, not the last one"
    return {
        "expected": expected,
        "reached": reached,
        "source": source,
        "state": state,
        "why": why,
        "interval": _positive(_get(cfg, "checkpoint.every_n_train_steps")),
        "numbered": len(usdz),
        "drop": [rel for _, rel in usdz[:-1]],
    }


# --- YAML of the validation ------------------------------------------------------------------------------------------
MAX_METRICS_BYTES = 32 << 20
MAX_FRAMES = 6000  # rows at 6 decimals: quality.json stays inside the 1 MiB that its readers read
SCHEMAS = (2, 5)  # 5 holds the fields of 2
MEASURES = {"test/psnr": "psnr_db", "test/ssim": "ssim", "test/lpips": "lpips"}  # the names read, and ours
TIME_KEYS = ("timestamp_us", "timestamps_us", "frame_timestamp_us", "t_us", "timestamp", "timestamps")
CAMERA_ID = re.compile(r"[A-Za-z0-9_]{1,96}")
ENTRY = re.compile(r"([^'\"\[\]{}&*!|>%@`#\s-][^#]*?|-[^\s#][^#]*?)[ ]*:(?:[ ]+(.*))?")  # a plain key: its value


def _lines(text: str) -> list[list]:
    """[indent, content] of each line with content; comment lines and document markers left out."""
    out = []
    for line in text.splitlines():
        body = line.lstrip(" ")
        if body.strip() and not body.startswith("#") and line.rstrip() not in ("---", "..."):
            out.append([len(line) - len(body), body.rstrip()])
    return out


def _quote_end(s: str) -> int | None:
    """The index of the quote that closes the quoted scalar at the start of s, else None."""
    q, i = s[0], 1
    while i < len(s):
        if q == '"' and s[i] == "\\":
            i += 2
            continue
        if s[i] == q:
            if q == "'" and s[i + 1 : i + 2] == "'":
                i += 2
                continue
            return i
        i += 1
    return None


ESCAPES = {"n": "\n", "t": "\t", "\\": "\\", '"': '"', "/": "/", "0": "\0", " ": " "}
HEX_ESCAPES = {"x": 2, "u": 4, "U": 8}  # \xHH, \uHHHH, \UHHHHHHHH


def _unquote(s: str) -> str:
    if s[0] == "'":
        return s[1:-1].replace("''", "'")
    out, i, body = [], 0, s[1:-1]
    while i < len(body):
        n = HEX_ESCAPES.get(body[i + 1 : i + 2]) if body[i] == "\\" else None
        if n and re.fullmatch(r"[0-9A-Fa-f]+", body[i + 2 : i + 2 + n] or "-") and len(body[i + 2 : i + 2 + n]) == n:
            out.append(chr(int(body[i + 2 : i + 2 + n], 16)))
            i += 2 + n
        elif body[i] == "\\" and i + 1 < len(body):
            out.append(ESCAPES.get(body[i + 1], body[i + 1]))
            i += 2
        else:
            out.append(body[i])
            i += 1
    return "".join(out)


def _comment(s: str) -> str:
    """s without a trailing comment (a # after a space)."""
    i = s.find(" #")
    return s if i < 0 else s[:i].rstrip()


def _plain(text: str):
    """A plain YAML scalar: null, a bool, an int, a float (.nan and .inf too), else its text."""
    t = text.strip()
    if t in ("", "~", "null", "Null", "NULL"):
        return None
    if t in ("true", "True", "TRUE", "false", "False", "FALSE"):
        return t.lower() == "true"
    if INT.fullmatch(t):
        return int(t)
    if FLOAT.fullmatch(t):
        return float(t)
    if t.lower() in (".nan", ".inf", "+.inf", "-.inf"):
        return float(t.lower().replace(".", ""))
    return t


def _flow(s: str):
    """A one-line flow collection ([a, b], {k: v}) of plain or quoted scalars and flow collections; ValueError when
    it is none."""
    pos = 0

    def node():
        nonlocal pos
        while pos < len(s) and s[pos] == " ":
            pos += 1
        if pos < len(s) and s[pos] in "[{":
            close, out = ("]", []) if s[pos] == "[" else ("}", {})
            pos += 1
            while True:
                while pos < len(s) and s[pos] in " ,":
                    pos += 1
                if pos >= len(s):
                    raise ValueError("an open flow collection")
                if s[pos] == close:
                    pos += 1
                    return out
                if isinstance(out, list):
                    out.append(node())
                else:
                    k = node()
                    while pos < len(s) and s[pos] == " ":
                        pos += 1
                    if pos >= len(s) or s[pos] != ":":
                        raise ValueError("a flow mapping without a value")
                    pos += 1
                    out[k if isinstance(k, (str, int, float, bool)) or k is None else str(k)] = node()
        if pos < len(s) and s[pos] in "'\"":
            end = _quote_end(s[pos:])
            if end is None:
                raise ValueError("an open quote")
            text, pos = _unquote(s[pos : pos + end + 1]), pos + end + 1
            return text
        start = pos
        while pos < len(s) and s[pos] not in ",]}" and not (s[pos] == ":" and s[pos + 1 : pos + 2] in (" ", "")):
            pos += 1
        return _plain(s[start:pos])

    got = node()
    if s[pos:].strip():
        raise ValueError("text after a flow collection")
    return got


def _entry(body: str):
    """(key, the text after the colon) of a mapping entry, else None."""
    if body[0] in "'\"":
        end = _quote_end(body)
        rest = body[end + 1 :].lstrip(" ") if end is not None else ""
        if not rest.startswith(":") or rest[1:2] not in ("", " "):
            return None
        return _unquote(body[: end + 1]), rest[1:].strip()
    m = ENTRY.fullmatch(body)
    return (m.group(1), (m.group(2) or "").strip()) if m else None


def _item(body: str) -> bool:
    return body == "-" or body.startswith("- ")


def _deeper(lines: list, i: int, ind: int) -> int:
    """The index of the first line from i that is not deeper than ind."""
    while i < len(lines) and lines[i][0] > ind:
        i += 1
    return i


def _value(lines: list, i: int, ind: int, rest: str):
    """The value of a key or item at indent ind whose text after the colon or dash is rest; the lines from i that are
    deeper belong to it. Returns (value, the next line)."""
    if not rest or rest.startswith("#"):
        if i < len(lines) and (lines[i][0] > ind or (lines[i][0] == ind and _item(lines[i][1]))):
            return _node(lines, i, lines[i][0])
        return None, i
    if rest[0] in "|>":  # a block scalar: its deeper lines are its text
        j = _deeper(lines, i, ind)
        return "\n".join(body for _, body in lines[i:j]), j
    if rest[0] in "&!":  # an anchor or a tag (a numpy scalar of a dump): skipped
        return None, _value(lines, i, ind, rest.split(" ", 1)[1] if " " in rest else "")[1]
    if rest[0] == "*":  # an alias
        return None, _deeper(lines, i, ind)
    j, text = i, rest
    if rest[0] in "'\"":  # a quoted scalar can go on over the deeper lines
        while _quote_end(text) is None and j < len(lines) and lines[j][0] > ind:
            text, j = f"{text} {lines[j][1]}", j + 1
        end = _quote_end(text)
        if end is None:
            raise ValueError("an open quote")
        return _unquote(text[: end + 1]), _deeper(lines, j, ind)
    if rest[0] in "[{":
        while j < len(lines) and lines[j][0] > ind:
            text, j = f"{text} {lines[j][1]}", j + 1
        return _flow(_comment(text)), j
    while j < len(lines) and lines[j][0] > ind:  # a plain scalar goes on over the deeper lines
        text, j = f"{text} {lines[j][1]}", j + 1
    return _plain(_comment(text)), j


def _node(lines: list, i: int, ind: int):
    """The mapping, sequence or scalar that starts at line i at indent ind; (value, the next line)."""
    body = lines[i][1]
    if _item(body):
        out = []
        while i < len(lines) and lines[i][0] == ind and _item(lines[i][1]):
            rest = lines[i][1][1:].lstrip(" ")
            if rest and (_item(rest) or _entry(rest)):  # a sequence or mapping that starts on the item's line
                lines[i] = [ind + len(lines[i][1]) - len(rest), rest]
                v, i = _node(lines, i, lines[i][0])
            elif not rest:  # its node is on the deeper lines, up to the next item at this indent
                deeper = i + 1 < len(lines) and lines[i + 1][0] > ind
                v, i = _node(lines, i + 1, lines[i + 1][0]) if deeper else (None, i + 1)
            else:
                v, i = _value(lines, i + 1, ind, rest)
            out.append(v)
        return out, i
    if _entry(body):
        out = {}
        while i < len(lines) and lines[i][0] == ind and (e := _entry(lines[i][1])):
            out[e[0]], i = _value(lines, i + 1, ind, e[1])
        return out, i
    return _value(lines, i + 1, ind, body)


def load(text: str):
    """The document of a block-style YAML dump (yaml.dump, OmegaConf.save): mappings, sequences, plain, quoted, flow
    and block scalars. A node with an anchor, an alias or a tag is None. ValueError (or RecursionError) when it does
    not read."""
    lines = _lines(text)
    if not lines:
        return None
    doc, i = _node(lines, 0, lines[0][0])
    if i < len(lines):
        raise ValueError(f"line {i + 1} of the content is not part of the document")
    return doc


def _read(path: str, cap: int):
    """The document of a YAML file (no link), None without the file; ValueError when it does not read."""
    if os.path.islink(path) or not os.path.isfile(path):
        return None
    if os.path.getsize(path) > cap:
        raise ValueError(f"larger than {cap >> 20} MiB")
    with open(path, encoding="utf-8") as f:
        return load(f.read())


def has(config: str, keys: list[str]) -> list[str]:
    """The dotted keys that the settings have (a nested mapping key, also with a null value)."""
    try:
        cfg = _read(config, MAX_CONFIG_BYTES)
    except (OSError, UnicodeDecodeError, ValueError, RecursionError):
        return []
    out = []
    for key in keys:
        node, parts = cfg, key.split(".")
        for part in parts:
            if not isinstance(node, dict) or part not in node:
                break
            node = node[part]
        else:
            out.append(key)
    return out


def _finite(v) -> float | None:
    v = v.get("value") if isinstance(v, dict) else v
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def _stats(xs: list[float]) -> dict | None:
    if not xs:
        return None
    mean = math.fsum(xs) / len(xs)
    return {
        "mean": mean,
        "min": min(xs),
        "max": max(xs),
        "std": math.sqrt(math.fsum((x - mean) ** 2 for x in xs) / len(xs)),
    }


def _nvidia(agg, name: str) -> dict | None:
    """{mean, min, max, std} of one measure of aggregated_metrics: its value when its aggregation is a mean (or not
    named), and <name>_min, _max, _std; None without that value."""
    if not isinstance(agg, dict):
        return None
    e = agg.get(name)
    how = e.get("aggregation_method") if isinstance(e, dict) else None
    mean = _finite(e) if how in (None, "mean", "average") else None
    if mean is None:
        return None
    return {"mean": mean, **{k: v for k in ("min", "max", "std") if (v := _finite(agg.get(f"{name}_{k}"))) is not None}}


def _samples(node) -> list[dict]:
    """The samples of one camera: a list of mappings, a mapping that holds one such list, one list per measure (by
    frame, of values or of {value, timestamp_us_end, unique_frame_idx} items), or a mapping of frame ->
    sample."""
    if isinstance(node, list):
        return [s for s in node if isinstance(s, dict)]
    if not isinstance(node, dict):
        return []
    lists = {k: v for k, v in node.items() if isinstance(v, list)}
    # Schema 5: one list per measure (and per class, test/cpsnr/<class>) of {name, value, timestamp_us_begin,
    # timestamp_us_end, unique_frame_idx}. Merge the items of each frame
    named = {
        k: v for k, v in lists.items() if k in MEASURES and v and all(isinstance(s, dict) and "value" in s for s in v)
    }
    if named:
        by: dict = {}
        for k, items in named.items():
            for s in items:
                f = s.get("unique_frame_idx", s.get("timestamp_us_end"))
                if isinstance(f, (int, str)) and not isinstance(f, bool):
                    by.setdefault(f, {"timestamp_us": s.get("timestamp_us_end")})[k] = s["value"]
        return list(by.values())
    rows = next((v for v in lists.values() if v and all(isinstance(s, dict) for s in v)), None)
    if rows is not None:
        return rows
    cols = {k: v for k, v in lists.items() if k in MEASURES or k in TIME_KEYS}
    if any(k in MEASURES for k in cols):
        return [{k: v[i] for k, v in cols.items() if i < len(v)} for i in range(max(map(len, cols.values())))]
    return [v for v in node.values() if isinstance(v, dict)]


def _flat(sample: dict) -> dict:
    """A sample with the keys of its nested mappings (frame metadata, a metrics block) beside its own."""
    out = {k: v for sub in sample.values() if isinstance(sub, dict) for k, v in sub.items()}
    out.update({k: v for k, v in sample.items() if not isinstance(v, dict) or k in MEASURES})
    return out


def _frames(doc: dict) -> list[dict]:
    seqs = doc.get("metrics", {}).get("per_sequence") if isinstance(doc.get("metrics"), dict) else None
    rows = []
    for seq in seqs.values() if isinstance(seqs, dict) else ():
        cams = seq.get("per_camera") if isinstance(seq, dict) else None
        for cam, node in cams.items() if isinstance(cams, dict) else ():
            if not (isinstance(cam, str) and CAMERA_ID.fullmatch(cam)):
                continue
            for s in _samples(node):
                f = _flat(s)
                t = next((v for k in TIME_KEYS if isinstance(v := f.get(k), int) and not isinstance(v, bool)), None)
                row = {
                    "camera": cam,
                    "t_us": t,
                    **{ours: round(v, 6) for name, ours in MEASURES.items() if (v := _finite(f.get(name))) is not None},
                }
                if len(row) > 2:
                    rows.append(row)
                if len(rows) >= MAX_FRAMES:
                    return rows
    return rows


def quality(path: str, cameras: list[str], nurec_ref: str | None = None, source: str | None = None) -> dict:
    """{state, why, schema, doc}: the quality.json document of the module docstring for measured."""
    try:
        doc = _read(path, MAX_METRICS_BYTES)
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as e:
        return {"state": "failed", "why": f"metrics.yaml does not read ({type(e).__name__})"}
    if doc is None:
        return {"state": "absent", "why": "no metrics.yaml"}
    if not isinstance(doc, dict):
        return {"state": "failed", "why": "metrics.yaml is not a mapping"}
    schema = doc.get("schema_version")
    schema = int(schema) if isinstance(schema, str) and schema.isdigit() else schema
    if isinstance(schema, bool) or schema not in SCHEMAS:
        return {"state": "failed", "why": "metrics.yaml has no schema_version 2 or 5"}
    frames = _frames(doc)
    agg = {
        ours: s
        for name, ours in MEASURES.items()
        if (s := _nvidia(doc.get("aggregated_metrics"), name) or _stats([f[ours] for f in frames if ours in f]))
    }
    if not agg:
        return {
            "state": "failed",
            "schema": schema,
            "why": "no finite test/psnr, test/ssim or test/lpips in metrics.yaml",
        }
    pv = doc.get("program_version")
    out = {
        "v": 1,
        "source": source,
        "nurec_ref": nurec_ref,
        "schema_version": schema,
        "program_version": str(pv)[:64] if isinstance(pv, (str, int, float)) and not isinstance(pv, bool) else None,
        "cameras": sorted({f["camera"] for f in frames}) or [c for c in cameras if CAMERA_ID.fullmatch(c)],
        "frames": len(frames),
        "aggregated": agg,
        "per_frame": frames,
    }
    return {"state": "measured", "why": "", "schema": schema, "doc": out}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("steps", help="the training length of the settings against the step reached").add_argument(
        "--run", required=True, help="the NRE run folder (config/, artifacts/, checkpoints/)"
    )
    h = sub.add_parser("has", help="the dotted keys that config/parsed.yaml has")
    h.add_argument("--config", required=True)
    h.add_argument("keys", nargs="+")
    q = sub.add_parser("quality", help="metrics.yaml of the validation as quality.json")
    q.add_argument("--metrics", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--cameras", default="", help="the validated cameras, comma-separated")
    q.add_argument("--nurec-ref", help="the NuRec commit of the run image")
    q.add_argument("--source", help="the path of metrics.yaml in the run folder")
    args = ap.parse_args(argv)
    if args.cmd == "has":
        print("\n".join(f"has={k}" for k in has(args.config, args.keys)))
        return 0
    if args.cmd == "quality":
        got = quality(args.metrics, [c for c in args.cameras.split(",") if c], args.nurec_ref, args.source)
        if got["state"] == "measured":
            tmp = f"{args.out}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(got["doc"], f, separators=(",", ":"), allow_nan=False)
            os.replace(tmp, args.out)
        d = got.get("doc") or {}
        print(
            "\n".join(
                f"{k}={v}"
                for k, v in (
                    ("state", got["state"]),
                    ("frames", d.get("frames", "")),
                    ("measures", ",".join(d.get("aggregated", ()))),
                    ("cameras", len(d.get("cameras", ())) if d else ""),
                    ("schema", got.get("schema", "")),
                    ("why", got["why"]),
                )
            )
        )
        return 0
    facts = steps(args.run)
    lines = [
        f"{k}={'' if facts[k] is None else facts[k]}"
        for k in ("expected", "reached", "source", "state", "why", "interval", "numbered")
    ]
    print("\n".join(lines + [f"drop={rel}" for rel in facts["drop"]]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
