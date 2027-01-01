#!/usr/bin/env python3
"""model_licence.py: the licence of the weights and their notices next to a model that a run makes from Alpamayo
weights (the model files of an Alpamayo 2 Edge SFT, the driver of an AlpaGym run, the onnx/ and engines/ of an Alpamayo
export), and the licence block of the run's run.json.

  python3 -I model_licence.py write --snapshot DIR --model REPO --revision SHA --run STAGE/RUN_ID --made TEXT
      [--input URI]... [--data-of RUN_JSON] --out DIR
  python3 -I model_licence.py record --out DIR --at FOLDER [--at FOLDER]...

It reads LICENSE and README.md (the model card) of the base model's Hugging Face snapshot at its pinned revision,
checks them, and writes into --out:
  LICENSE.<licence>  the snapshot's LICENSE, byte for byte (LICENCES: each licence that this tool knows, by the card's
                     licence field, with the PIN_ name of the sha256 of its text in pins/pins.toml; the runner loads
                     pins.env into the environment)
  NOTICE             the base model, its revision and card, the licence file and its sha256, the card's licence section,
                     its origin lines and its lines on commercial use (each quoted), "Built on NVIDIA Cosmos", what the
                     run made (--made, --run) and the licence records of the training data (--input, --data-of)
  licence.json       the licence block of run.json: base_model, revision, licence, licence_sha256, card, files, folders
                     (empty here), data
The runner copies LICENSE.<licence> and NOTICE into each model folder before its upload, so they go with the model when
someone copies that folder. After the uploads, `record` prints the licence block with the folders that were uploaded
(--at), one JSON line for `run_record licence` (the last record wins): a run that uploads no model folder records no
licence block. OpenMDW-1.1, the licence of the Alpamayo weights: "If you distribute any portion of the Model Materials,
you shall retain in your distribution (1) a copy of this agreement, and (2) all copyright notices and other notices of
origin included in the Model Materials that are applicable to your distribution."

data: one record per source of the --input URIs (the run's training inputs), by the rules of sources.py next to this
file (the one rule of what PhysicalAI-AV data is): {source, record, confidential, inputs}. A key under
source=<s>/drive_id=<d>/ names its source and the catalogue's source record catalog/sources/<s>.json (`pai data
sources` shows its licence record). PhysicalAI-AV data (confidential_source) is the source physicalai-av, confidential.
An input with no source in its key (the output of another run, a checkpoint, a folder on the host) has source and
confidential null, and the NOTICE asks to keep the model confidential unless the lineage of the run (`pai runs
lineage`) shows that none of its data is PhysicalAI-AV: it fails closed. --data-of: the run.json of the run whose model
this run starts from (an AlpaGym driver); the records of its licence.data join this run's, so that its sources and
their confidentiality carry over. A run.json that does not read, or that has no valid licence.data, is one input of
unknown source.

Exit codes: 0 written; 2 refused, nothing written (a snapshot without LICENSE or README.md, a card licence that is not
in LICENCES, a LICENSE that does not have the pinned sha256 of that licence's text or no such pin in the environment, a
card without a licence section, a licence section or origin lines too long to quote in full, a bad argument). A runner calls it before its GPU work, so a refusal costs no training.
Standard library only; Python 3.9 and newer.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# The licence field of a model card -> (the licence's name, the PIN_ name of the sha256 of its text). A card that names
# another licence, or a LICENSE with another text, stops the run: check that licence (THIRD_PARTY_LICENSES.md) before a
# pin moves to it
LICENCES = {"openmdw-1.1": ("OpenMDW-1.1", "PIN_OPENMDW_1_1_SHA256")}
_SHA256 = re.compile(r"[0-9a-f]{64}")
ATTRIBUTION = "Built on NVIDIA Cosmos"  # COSMOS_ATTRIBUTION of run_manifest.py: the Alpamayo models build on Cosmos
NOTICE = "NOTICE"
LICENCE_JSON = "licence.json"
# The catalogue's source record of a source (stacks/layout.py template "source")
SOURCE_RECORD = "catalog/sources/{}.json"
MAX_FILE = 256 * 1024  # bytes read of the LICENSE and of the card
MAX_LINES = 8  # lines of each group of the card: more in the licence section or the origin lines stops the run
MAX_LINE = 600  # characters of one line: a longer licence or origin line stops the run (the NOTICE quotes them whole)
_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
_REV = re.compile(r"[0-9a-f]{40}")
_RUN = re.compile(r"[a-z0-9][a-z0-9-]{0,40}/[0-9A-Za-z._-]{1,80}")
_FOLDER = re.compile(r"[A-Za-z0-9._=/-]{1,200}/")
_SOURCE = re.compile(r"[a-z0-9][a-z0-9-]{1,31}")  # a catalogue source (sources.py _SOURCE_KEY)
_HEADING = re.compile(r"#{1,6}\s")
_LICENCE_HEADING = re.compile(r"#{1,6}\s+licen[cs]e\b", re.I)
_ORIGIN = re.compile(r"\bdeveloped (?:by|based on)\b", re.I)
_USE = re.compile(r"\bcommercial\b", re.I)


class Refused(Exception):
    """The snapshot or an argument does not pass the checks: nothing is written."""


def _sources():
    """sources.py next to this file (the runner downloads both from code/scripts/lineage/)."""
    spec = importlib.util.spec_from_file_location("_pai_lineage_sources", os.path.join(HERE, "sources.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read(path: str) -> bytes:
    """A file of the snapshot (a file of a Hugging Face cache snapshot is a link to its blob)."""
    if not os.path.isfile(path):
        raise Refused(f"{path}: no such file in the snapshot")
    with open(path, "rb") as f:
        data = f.read(MAX_FILE + 1)
    if len(data) > MAX_FILE:
        raise Refused(f"{path}: more than {MAX_FILE} bytes")
    return data


def card_parts(text: str) -> dict:
    """The parts of a Hugging Face model card that the NOTICE quotes: its licence field (front matter), the lines of
    its licence section (a heading that starts with License, with its sub-headings, to the next heading of the same or
    a higher level), its origin lines (developed by or developed based on) and its lines on commercial use. Each group
    keeps all its lines; check() refuses a licence section or origin lines that the NOTICE cannot quote in full."""
    lines = text.splitlines()
    front, body = {}, lines
    if lines and lines[0].strip() == "---":
        end = next((i for i, x in enumerate(lines[1:], 1) if x.strip() == "---"), None)
        if end is not None:
            for x in lines[1:end]:
                m = re.fullmatch(r"license:\s*['\"]?([A-Za-z0-9._-]+)['\"]?\s*", x)
                if m:
                    front["license"] = m.group(1).lower()
            body = lines[end + 1 :]
    section, level = [], 0  # level: the heading level of the licence section, 0 outside it
    for x in body:
        if _HEADING.match(x):
            n = len(x) - len(x.lstrip("#"))
            if level and n > level:  # a sub-heading of the licence section is part of it
                section.append(x.strip())
                continue
            level = n if _LICENCE_HEADING.match(x) else 0
        elif level and x.strip():
            section.append(x.strip())

    def pick(rule) -> list:
        return [x.strip() for x in body if rule.search(x) and not _HEADING.match(x)]

    return {"license": front.get("license"), "section": section, "origin": pick(_ORIGIN), "use": pick(_USE)}


def check(snapshot: str) -> tuple[bytes, dict, str]:
    """(the LICENSE bytes, the card parts, the licence name) of a snapshot, or Refused."""
    if not os.path.isdir(snapshot):  # an empty value (a download that printed no path) is no snapshot
        raise Refused(f"--snapshot {snapshot[:200]!r}: not a folder")
    lic = _read(os.path.join(snapshot, "LICENSE"))
    try:
        card = card_parts(_read(os.path.join(snapshot, "README.md")).decode("utf-8"))
    except UnicodeDecodeError:
        raise Refused("README.md: not UTF-8 text") from None
    known = LICENCES.get(card["license"] or "")
    if known is None:
        raise Refused(
            f"the model card's licence field is {card['license']!r}: this tool writes the licence files of "
            f"{', '.join(LICENCES)} only (check the licence first: THIRD_PARTY_LICENSES.md)"
        )
    name, pin = known
    want = os.environ.get(pin, "")
    if not _SHA256.fullmatch(want):
        raise Refused(f"{pin} is not set (the runner loads pins.env first)")
    got = hashlib.sha256(lic).hexdigest()
    if got != want:
        raise Refused(
            f"LICENSE: sha256 {got}, not the text of {name} ({pin[4:]} in pins/pins.toml: check the licence first)"
        )
    if not card["section"]:
        raise Refused("README.md: no licence section (a heading that starts with License)")
    # OpenMDW-1.1 asks a distribution to keep the notices of origin: quote them whole, or write nothing
    for group, what in (("section", "licence section"), ("origin", "origin lines")):
        if len(card[group]) > MAX_LINES or any(len(x) > MAX_LINE for x in card[group]):
            raise Refused(
                f"README.md: the {what} of the model card is longer than {MAX_LINES} lines of {MAX_LINE} characters, "
                "which the NOTICE quotes in full (check the card, then raise MAX_LINES or MAX_LINE in "
                "scripts/lineage/model_licence.py)"
            )
    return lic, card, name


UNKNOWN = {"source": None, "record": None, "confidential": None, "inputs": 1}  # an input of unknown source


def _record_ok(d) -> bool:
    """A record of licence.data as data_records writes it."""
    if not isinstance(d, dict) or d.get("confidential") not in (True, False, None):
        return False
    src, rec, n = d.get("source"), d.get("record"), d.get("inputs")
    return (
        (src is None or (isinstance(src, str) and bool(_SOURCE.fullmatch(src))))
        and (rec is None or (src is not None and rec == SOURCE_RECORD.format(src)))
        and isinstance(n, int)
        and not isinstance(n, bool)
        and n >= 1
    )


def parent_records(path: str) -> list:
    """The records of licence.data in the run.json of the run whose model this run starts from, fail closed: a file
    that does not read, or a run.json without valid records, is one input of unknown source."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)["licence"]["data"]
    except (OSError, ValueError, KeyError, TypeError):
        return [dict(UNKNOWN)]
    if not isinstance(data, list) or not all(_record_ok(d) for d in data):
        return [dict(UNKNOWN)]
    return [{k: d.get(k) for k in UNKNOWN} for d in data]


def data_records(inputs: list, parents: list = ()) -> list:
    """One record per source of the training inputs and of the parent's records (the module doc), in the order of
    their first input. PhysicalAI-AV data is one confidential record, also under the key of another source."""
    SRC = _sources()
    out: dict = {}

    def add(key, confidential, n):
        rec = out.setdefault(key, {"source": key[0], "record": key[1], "confidential": confidential, "inputs": 0})
        rec["inputs"] += n

    for uri in inputs:
        got = SRC.source_drive(uri)
        if (got and got[0] == SRC.PHYSICALAI_AV) or SRC.confidential_source(uri):
            add((SRC.PHYSICALAI_AV, None), True, 1)
        elif got:
            add((got[0], SOURCE_RECORD.format(got[0])), False, 1)
        else:
            add((None, None), None, 1)
    for d in parents:
        if d["source"] == SRC.PHYSICALAI_AV or d["confidential"]:
            add((SRC.PHYSICALAI_AV, None), True, d["inputs"])
        else:
            add((d["source"], d["record"]), d["confidential"], d["inputs"])
    return list(out.values())


def _data_lines(data: list, run: str) -> list:
    if not data:
        return ["  none: this run trained on no data"]
    lines = []
    for d in data:
        n = f"{d['inputs']} input{'s' if d['inputs'] != 1 else ''}"
        if d["confidential"]:
            lines.append(
                f"  - physicalai-av ({n}): PhysicalAI-AV data (the NVIDIA Autonomous Vehicle Dataset License). Keep "
                "this model, its outputs and its benchmark results confidential: in the account's private buckets "
                "and on the desktop only (the NOTICE of the toolchain)"
            )
        elif d["source"]:
            lines.append(f"  - {d['source']} ({n}): the catalogue's source record {d['record']} (pai data sources)")
        else:
            lines.append(
                f"  - {n} whose key names no source (the output of another run, a checkpoint or a folder on the host). "
                "Keep this model, its outputs and its benchmark results confidential, as PhysicalAI-AV data, unless "
                f"pai runs lineage {run} shows that none of this data is PhysicalAI-AV"
            )
    return lines


def notice(model: str, revision: str, name: str, lic_sha: str, card: dict, run: str, made: str, data: list) -> str:
    url = f"https://huggingface.co/{model}/blob/{revision}/README.md"
    out = [
        f"A model made from {model} by the Physical AI Toolchain for Autonomous Vehicles on AWS",
        "",
        f"What it is: {made} (run {run}).",
        "",
        f"Base model:  {model}",
        f"Revision:    {revision} (Hugging Face)",
        f"Model card:  {url}",
        f"Licence:     {name} (the card's licence field), the text in LICENSE.{name} of this folder: the LICENSE file",
        f"             of the base model at this revision, sha256 {lic_sha}",
        "",
        "The licence section of the model card:",
        *(f"  {x}" for x in card["section"]),
    ]
    if card["origin"]:
        out += ["", "The notices of origin in the model card:", *(f"  {x}" for x in card["origin"])]
    if card["use"]:
        use = [x[:MAX_LINE] for x in card["use"][:MAX_LINES]]
        if len(card["use"]) > MAX_LINES:
            use.append(f"({len(card['use']) - MAX_LINES} more lines on commercial use: the model card)")
        out += ["", "The model card also says:", *(f"  {x}" for x in use)]
    out += [
        "",
        ATTRIBUTION,
        "",
        "The training data (the licence records of this run's inputs and of the model that it starts from;",
        "licence.data of its run.json):",
        *_data_lines(data, run),
        "",
        "Keep this file and the licence file with the model when you copy it. Check with your legal team that your use",
        "fits the licence and the model card.",
    ]
    return "\n".join(out) + "\n"


def write(a) -> dict:
    if not _REPO.fullmatch(a.model):
        raise Refused(f"--model {a.model[:100]!r}: not a Hugging Face repository name")
    if not _REV.fullmatch(a.revision):
        raise Refused(f"--revision {a.revision[:60]!r}: not a 40-hex commit")
    if not _RUN.fullmatch(a.run):
        raise Refused(f"--run {a.run[:100]!r}: not <stage>/<run-id>")
    made = " ".join(a.made.split())
    if not 0 < len(made) <= 500:
        raise Refused("--made: one line of at most 500 characters")
    lic, card, name = check(a.snapshot)
    lic_sha = hashlib.sha256(lic).hexdigest()
    data = data_records(a.input, parent_records(a.data_of) if a.data_of else [])
    block = {
        "base_model": a.model,
        "revision": a.revision,
        "licence": name,
        "licence_sha256": lic_sha,
        "card": f"https://huggingface.co/{a.model}/blob/{a.revision}/README.md",
        "files": [f"LICENSE.{name}", NOTICE],
        "folders": [],
        "attribution": ATTRIBUTION,
        "data": data,
    }
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"LICENSE.{name}"), "wb") as f:
        f.write(lic)
    with open(os.path.join(a.out, NOTICE), "w", encoding="utf-8") as f:
        f.write(notice(a.model, a.revision, name, lic_sha, card, a.run, made, data))
    with open(os.path.join(a.out, LICENCE_JSON), "w", encoding="utf-8") as f:
        f.write(json.dumps(block, separators=(",", ":"), ensure_ascii=False) + "\n")
    return block


def record(a) -> str:
    """The licence block of licence.json in --out with the folders of --at: one JSON line for `run_record licence`."""
    bad = [f for f in a.at if not _FOLDER.fullmatch(f) or ".." in f.split("/")]
    if not a.at or bad:
        raise Refused(f"--at: a folder of the run that ends in / (got {(bad or ['none'])[0][:100]!r})")
    try:
        with open(os.path.join(a.out, LICENCE_JSON), encoding="utf-8") as f:
            block = json.load(f)
    except (OSError, ValueError):
        raise Refused(f"{a.out}/{LICENCE_JSON}: does not read (write runs first)") from None
    if not isinstance(block, dict):
        raise Refused(f"{a.out}/{LICENCE_JSON}: not a licence block")
    return json.dumps({**block, "folders": list(dict.fromkeys(a.at))}, separators=(",", ":"), ensure_ascii=False)


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    for k in ("snapshot", "model", "revision", "run", "made", "out"):
        w.add_argument(f"--{k}", required=True)
    w.add_argument("--input", action="append", default=[])
    w.add_argument("--data-of")
    r = sub.add_parser("record")
    r.add_argument("--out", required=True)
    r.add_argument("--at", action="append", default=[])
    a = ap.parse_args(argv)
    try:
        if a.cmd == "record":
            print(record(a))
            return 0
        block = write(a)
    except Refused as e:
        print(f"model_licence: {e}", file=sys.stderr)
        return 2
    print(f"model_licence: {block['base_model']}@{block['revision'][:12]} {block['licence']}: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
