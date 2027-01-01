#!/usr/bin/env python3
"""resume.py: the state that lets the next attempt of a run (or the run that RESUME_FROM names) continue after a Spot
interruption. scripts/resume.sh calls it. Design: docs/design/spot-resume.md.

The state is only under resume/ of the run's folder (runs/stage=<stage>/dt=<dt>/run_id=<run-id>/). Only the attempts of that run read it; RESUME_FROM first finds the
folder of the run that it names (layout.py find_run_folder, so a run of another day is found too), copies the state
into the run's own prefix, then reads it:

  state.json      The pointer. One PutObject writes it after all the data is in S3 (PutObject never shows a
                  partial object). An empty object = no state (after a success, or after a state of another
                  identity was dropped).
  sets/<tag>/...  A checkpoint set (one checkpoint = a file or a directory, + config/ and so on). A set that the
                  pointer no longer names is overwritten with empty objects. The run role cannot delete; the
                  bucket's 30-day rule for noncurrent versions removes the old versions.
  items/...       The data of the done items of a stage with many items (Transfer), and the evidence of each
                  attempt (<name>-a<N>.<ext>).
  done/<item>.json  The marker of each item. It is written after the item's data and evidence are uploaded.

A phase is only a pointer to a prefix that the runner uploads anyway (aux/ or output/); nothing is copied.
To use a phase of another run again (reuse-find / reuse-index; the NuRec aux), an index per phase identity,
state/reuse/stage=<stage>/name=<name>/<sha256>.json, names the run that uploaded the phase and the prefix in its folder
(see below).
A run continues only when the identity matches completely. Otherwise it starts from the beginning and records the
reason in run.json. A saved state that cannot be read or breaks the rules is an error, not "no state".

Subcommands: identity / fingerprint / begin / restore / phase / save / loop / mark / release / records /
reuse-find / reuse-index
S3 reads and writes go through the aws CLI (only calls that also work with the CLI v1 of the Batch containers).
The script never deletes. Standard library only (the DLAMI's python3.10 / the Ubuntu python3 of the Batch
containers), and stacks/layout.py, loaded by path from next to this file (resume.sh copies it there), else from the
checkout's stacks/.
"""

from __future__ import annotations

import argparse
import datetime as dt
import functools
import glob
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

SCHEMA = "physical-ai/spot-resume"
VERSION = 1
STATE = "resume/state.json"
SETS = "resume/sets/"
ITEMS = "resume/items/"
DONE = "resume/done/"
HEX64 = re.compile(r"[0-9a-f]{64}")
NAME = re.compile(r"[a-z][a-z0-9_-]{0,31}")
# One segment of a key in the state ('.' and '..' are refused in _key_ok)
SEGMENT = re.compile(r"[A-Za-z0-9._=+,@-]{1,255}")
MAX_LISTED = 1000  # objects per fingerprinted prefix (as run_manifest.py MAX_OBJECTS; above it: unresolved)
CLI_TIMEOUT = 120  # seconds for one small aws call, not for large uploads
NO_CHECKPOINT = "no complete checkpoint yet"
TICK_S = 5  # seconds between checks for an interruption notice
QUIET_S = 60  # seconds without a change before a checkpoint is complete
EXIT_REFUSED = 4  # a state exists but cannot be used: the runner stops (other failures: no resume or save)


class Refused(Exception):
    """A saved state exists (or RESUME_FROM names one), but it cannot be read, breaks the rules or has another
    identity."""


@functools.lru_cache(maxsize=None)
def layout():
    """stacks/layout.py by path: next to this file (resume.sh copies it there; a host's scripts/ has it), else the
    checkout's stacks/. It names a run's folder. Without it the helper fails (ImportError), which is not
    a refused state: the run neither resumes nor saves."""
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, "layout.py"), os.path.join(here, "..", "stacks", "layout.py")):
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("_pai_resume_layout", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError(f"layout.py is not next to {here} (pai infra deploy PhysicalAiAutoBase)")


def run_folder(stage: str, run_id: str, exists) -> str | None:
    """The folder of a run of the folder family stage in the artifacts bucket if exists(folder) is true, else None.
    Refused for a value that names no run folder."""
    try:
        return layout().find_run_folder(stage, run_id, "artifacts", exists)
    except ValueError as e:
        raise Refused(str(e)) from None


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canon(obj) -> str:
    # the canonical form of the run identity (docs/orchestration.md)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# --- Identity ---------------------------------------------------------------------------------------------
def identity(rows: list[tuple[str, str]]) -> dict:
    """The identity of a list of (part, value). Each part gets the sha256 of its set of values. The whole gets the
    sha256 of the canonical form of the part digests (the order of the list does not matter). A request value is
    KEY=VALUE and is also kept in plain text (the Step Functions Validate compares it with the request). An empty
    value of another part = unresolved (for example a version that is not pinned): the identity is incomplete, and
    the run neither continues nor saves."""
    parts: dict[str, list[str]] = {}
    request: dict[str, str] = {}
    unresolved: set[str] = set()
    for part, value in rows:
        parts.setdefault(part, []).append(value)
        if part == "request":
            k, _, v = value.partition("=")
            request[k] = v
        elif value == "":
            unresolved.add(part)
    digests = {p: _sha(_canon(sorted(v))) for p, v in parts.items()}
    return {
        "sha256": _sha(_canon(digests)),
        "complete": not unresolved,
        "unresolved": sorted(unresolved),
        "parts": digests,
        "request": request,
    }


def fresh_reason(saved: dict, current: dict) -> str | None:
    """None if the saved identity equals the current one. Otherwise the reason to start from the beginning (the names
    of the parts that differ; for request, also the keys)."""
    if not current.get("complete"):
        return "identity incomplete: " + ", ".join(current.get("unresolved") or ["?"])
    a, b = saved.get("parts") or {}, current.get("parts") or {}
    diff = sorted(p for p in set(a) | set(b) if a.get(p) != b.get(p))
    if not diff:
        return None
    # The identity of an item marker has no plain-text request: then only the part names.
    ra, rb = saved.get("request"), current.get("request") or {}
    keys = sorted(k for k in set(ra) | set(rb) if ra.get(k) != rb.get(k)) if isinstance(ra, dict) else []
    return "identity differs: " + ", ".join(
        f"request ({', '.join(keys)})" if p == "request" and keys else p for p in diff
    )


def read_rows(path: str) -> list[tuple[str, str]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            part, sep, value = line.rstrip("\n").partition("\t")
            if sep and NAME.fullmatch(part):
                rows.append((part, value))
    return rows


# --- State rules (as stages.py resume_state_errors: a test checks both with one table) ----------------------------
def _key_ok(key, prefix: bool = False) -> bool:
    if not isinstance(key, str) or not key or key.startswith("/") or (prefix != key.endswith("/")):
        return False
    segs = key[:-1].split("/") if prefix else key.split("/")
    return all(SEGMENT.fullmatch(s) and s not in (".", "..") for s in segs)


def _entry_ok(f) -> bool:
    """[<relative key>, <size in bytes>]"""
    return (
        isinstance(f, list)
        and len(f) == 2
        and _key_ok(f[0])
        and isinstance(f[1], int)
        and not isinstance(f[1], bool)
        and f[1] >= 0
    )


def _group_errors(label: str, g, is_set: bool) -> list[str]:
    if not isinstance(g, dict):
        return [f"{label}: not an object"]
    err = []
    prefix = g.get("prefix")
    if not _key_ok(prefix, prefix=True):
        err.append(f"{label}: prefix {prefix!r} must be a key prefix inside the run (no '..', ends with '/')")
    elif is_set != prefix.startswith(SETS) or (not is_set and prefix.startswith("resume/")):
        err.append(f"{label}: prefix {prefix!r} must be " + ("under resume/sets/" if is_set else "outside resume/"))
    files = g.get("files")
    if not isinstance(files, list) or not files:
        return err + [f"{label}: no files"]
    for f in files:
        if not _entry_ok(f):
            err.append(f"{label}: file entry {f!r} must be [<key inside the prefix>, <size in bytes>]")
            break
    return err


def state_errors(state, stage: str, run_id: str) -> list[str]:
    """Can state.json serve as the state of the run that holds it (runs/<stage>/<run_id>/)? Empty = yes."""
    if not isinstance(state, dict):
        return ["not a JSON object"]
    err = []
    if state.get("schema") != SCHEMA or state.get("v") != VERSION:
        err.append(f"schema {state.get('schema')!r} v{state.get('v')!r}, expected {SCHEMA!r} v{VERSION}")
    if state.get("stage") != stage:
        err.append(f"stage {state.get('stage')!r}, expected {stage!r}")
    if state.get("run_id") != run_id:
        err.append(f"run_id {state.get('run_id')!r} is not the run whose prefix holds it ({run_id!r})")
    ident = state.get("identity")
    if not (
        isinstance(ident, dict)
        and isinstance(ident.get("sha256"), str)
        and HEX64.fullmatch(ident["sha256"])
        and ident.get("complete") is True
        and isinstance(ident.get("parts"), dict)
        and isinstance(ident.get("request", {}), dict)
    ):
        err.append("identity: needs a complete identity (sha256, parts, request)")
    phases = state.get("phases", {})
    if not isinstance(phases, dict):
        err.append("phases: not an object")
        phases = {}
    for name, g in phases.items():
        if not NAME.fullmatch(str(name)):
            err.append(f"phase name {name!r} must match {NAME.pattern}")
        err += _group_errors(f"phase {name}", g, False)
    if state.get("set") is not None:
        err += _group_errors("set", state["set"], True)
    if not phases and state.get("set") is None:
        err.append("nothing saved (no phase, no set)")
    return err


def marker_errors(m, item: str) -> list[str]:
    """Can resume/done/<item>.json serve as the marker of the item? Empty = yes. All keys are relative to
    resume/items/."""
    if not isinstance(m, dict):
        return ["not a JSON object"]
    err = []
    if m.get("v") != VERSION:
        err.append(f"v{m.get('v')!r}, expected v{VERSION}")
    if m.get("item") != item or not _key_ok(item):
        err.append(f"item {m.get('item')!r} is not the marker's name {item!r}")
    ident = m.get("identity")
    if not (
        isinstance(ident, dict)
        and isinstance(ident.get("sha256"), str)
        and HEX64.fullmatch(ident["sha256"])
        and isinstance(ident.get("parts"), dict)
    ):
        err.append("identity: needs sha256 and parts")
    a = m.get("attempt")
    if not (isinstance(a, int) and not isinstance(a, bool) and a >= 1):
        err.append(f"attempt {a!r} must be a whole number from 1")
    files, evidence = m.get("files"), m.get("evidence")
    if not (isinstance(files, list) and files and all(_entry_ok(f) for f in files)):
        err.append("files: needs [<key under resume/items/>, <size in bytes>] entries")
    if not (isinstance(evidence, list) and all(_key_ok(e) for e in evidence)):
        err.append("evidence: needs keys under resume/items/")
    return err


# --- S3 (aws CLI) -----------------------------------------------------------------------------------------
def split_uri(uri: str) -> tuple[str, str]:
    bucket, _, key = uri[len("s3://") :].partition("/")
    return bucket, key


def _aws(args: list[str], timeout: float | None = CLI_TIMEOUT) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["aws", *args], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        return subprocess.CompletedProcess(["aws", *args], 1, "", str(e))


def head(bucket: str, key: str) -> dict | None:
    """HeadObject. 404 = None. Any other failure (403, KMS, network) raises Refused: an unreadable state is not "no
    state"."""
    r = _aws(["s3api", "head-object", "--bucket", bucket, "--key", key, "--output", "json"])
    if r.returncode == 0:
        return json.loads(r.stdout or "{}")
    if re.search(r"\(404\)|Not Found|NoSuchKey", r.stderr):
        return None
    raise Refused(f"s3://{bucket}/{key} unreadable: {(r.stderr.strip().splitlines() or ['?'])[-1][:200]}")


def listing(bucket: str, prefix: str, limit: int | None = None) -> list[dict] | None:
    """The objects under prefix (Key / Size / ETag). None on a failure, and None above limit (the fingerprint is
    unresolved)."""
    args = ["s3api", "list-objects-v2", "--bucket", bucket, "--prefix", prefix, "--output", "json"]
    if limit:
        args += ["--max-items", str(limit + 1)]
    r = _aws(args, timeout=CLI_TIMEOUT * 2)
    if r.returncode != 0:
        return None
    try:
        out = (json.loads(r.stdout) if r.stdout.strip() else {}).get("Contents") or []
    except ValueError:
        return None
    return None if limit and len(out) > limit else out


def put_empty(bucket: str, key: str) -> bool:
    return _aws(["s3api", "put-object", "--bucket", bucket, "--key", key]).returncode == 0


def cp(src: str, dst: str, timeout: float | None = None) -> bool:
    return _aws(["s3", "cp", src, dst, "--only-show-errors"], timeout=timeout).returncode == 0


def fingerprint(uri: str) -> str:
    """The fingerprint of the prefix's content, list:<sha256 of the sorted key<TAB>ETag lines> (the same form as
    docs/orchestration.md "Run identity"). Empty (unresolved) if the listing fails or has more than MAX_LISTED objects."""
    bucket, key = split_uri(uri)
    objs = listing(bucket, key, MAX_LISTED)
    if not objs:
        return ""
    lines = sorted(f"{o['Key']}\t{str(o.get('ETag') or '').strip(chr(34))}" for o in objs)
    return "list:" + _sha("\n".join(lines))


def read_state(bucket: str, key: str, tmp: str) -> dict | None:
    """The saved state.json. None if it is missing or empty (emptied after a success). Refused if it is not JSON."""
    h = head(bucket, key)
    if h is None or not h.get("ContentLength"):
        return None
    if not cp(f"s3://{bucket}/{key}", tmp, timeout=CLI_TIMEOUT):
        raise Refused(f"s3://{bucket}/{key} unreadable (download failed)")
    try:
        with open(tmp, encoding="utf-8") as f:
            return json.load(f)
    except ValueError:
        raise Refused(f"s3://{bucket}/{key} is not JSON") from None


# --- State in the work directory -------------------------------------------------------------------------------
class Work:
    """RESUME_DIR (the runner's work area). state.json is a copy of the pointer that was written (or read) last."""

    def __init__(self, d: str, run_uri: str):
        self.d = d
        self.run_uri = run_uri.rstrip("/") + "/"
        self.bucket, self.run_key = split_uri(self.run_uri)
        os.makedirs(d, exist_ok=True)

    def path(self, name: str) -> str:
        return os.path.join(self.d, name)

    def load(self, name: str) -> dict:
        with open(self.path(name), encoding="utf-8") as f:
            return json.load(f)

    def dump(self, name: str, obj: dict) -> None:
        tmp = self.path(name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1, ensure_ascii=False)
        os.replace(tmp, self.path(name))

    def event(self, **kv) -> None:
        with open(self.path("events.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({**kv, "at": _now()}) + "\n")

    def write_state(self, state: dict) -> bool:
        """Write the pointer (after all the data is uploaded). One PutObject."""
        state = {**state, "written_at": _now()}
        self.dump("state.json", state)
        return cp(self.path("state.json"), self.run_uri + STATE, timeout=CLI_TIMEOUT)

    def retire_state(self) -> bool:
        """Drop the current state (empty state.json). Empty the sets that are no longer named after that."""
        return put_empty(self.bucket, self.run_key + STATE)

    def prune(self, keep: str | None) -> int:
        """Overwrite with empty objects every non-empty object under resume/sets/ outside keep (the prefix of the named
        set)."""
        objs = listing(self.bucket, self.run_key + SETS) or []
        n = 0
        for o in objs:
            if o.get("Size") and not (keep and o["Key"].startswith(self.run_key + keep)):
                n += put_empty(self.bucket, o["Key"])
        return n


def _attempt(env=os.environ) -> int:
    """The attempt number (from 1): RUN_ATTEMPT for a Step Functions EC2 restart, AWS_BATCH_JOB_ATTEMPT for a Batch
    retry."""
    for k in ("RUN_ATTEMPT", "AWS_BATCH_JOB_ATTEMPT"):
        v = env.get(k, "")
        if v.isdigit() and int(v) > 0:
            return int(v)
    return 1


def _groups(state: dict) -> list[dict]:
    return [*state.get("phases", {}).values(), *([state["set"]] if state.get("set") else [])]


def new_state(stage: str, run_id: str, attempt: int, ident: dict) -> dict:
    return {
        "schema": SCHEMA,
        "v": VERSION,
        "stage": stage,
        "run_id": run_id,
        "attempt": attempt,
        "identity": ident,
        "phases": {},
        "set": None,
    }


def begin(w: Work, stage: str, run_id: str, ident: dict, src: str | None = None, items: bool = False) -> dict:
    """Decide where this attempt continues (Refused = the runner stops). own = the state of this run. from = the
    state of the RESUME_FROM run, copied into this run's prefix. Otherwise from the beginning (fresh holds the
    reason). If the identity is incomplete, nothing is saved. items = also read the markers of done items (only
    those with the same identity from earlier attempts; have then lists items)."""
    try:
        own_id = layout().parse_run_ref(w.run_uri)[1]
    except ValueError:
        own_id = None
    if own_id != run_id:
        raise Refused(f"run URI {w.run_uri} is not the run folder of the run ID {run_id}")
    attempt = _attempt()
    saving = bool(ident.get("complete"))
    out = {
        "attempt": attempt,
        "source": "none",
        "fresh": "",
        "saving": int(saving),
        "identity": f"{ident.get('sha256', '')} {int(saving)}",
    }
    own = read_state(w.bucket, w.run_key + STATE, w.path("own-state.json"))
    state = None
    if own is not None:
        errs = state_errors(own, stage, run_id)
        if errs:
            raise Refused(f"resume state unreadable: {w.run_uri}{STATE}: " + "; ".join(errs))
        why = fresh_reason(own["identity"], ident)
        if why:
            out["fresh"] = why
        else:
            state, out["source"] = {**own, "attempt": attempt}, "own"
    elif src:
        state, folder = seed_from(w, stage, run_id, ident, src, attempt)
        out["source"], out["from_uri"] = "from", f"s3://{w.bucket}/{folder}"
    else:
        out["fresh"] = "no saved state"
    if state is None:
        state = new_state(stage, run_id, attempt, ident)
        if saving and own is not None:  # a state of another identity: empty the pointer first, then the sets
            if not w.retire_state():
                raise Refused(f"cannot retire the saved state of another identity ({w.run_uri}{STATE})")
            w.prune(None)
    elif saving:
        w.prune(state["set"]["prefix"] if state.get("set") else None)  # a set left by an earlier attempt's save
    mine = []
    if items and saving:
        other = None
        for m in read_markers(w):
            if m["identity"]["sha256"] != ident["sha256"]:
                other = other or m
            elif m["attempt"] < attempt:  # its evidence names (-a<N>) do not clash with this attempt's
                mine.append(m)
        w.dump("items.json", {"markers": mine})
        if mine and out["source"] == "none":
            out["source"], out["fresh"] = "own", ""
        elif not mine and other and out["fresh"] == "no saved state":
            out["fresh"] = fresh_reason(other["identity"], ident) or "identity differs"
    w.dump("state.json", state)
    out["have"] = ",".join(
        [*state.get("phases", {}), *(["set"] if state.get("set") else []), *(["items"] if mine else [])]
    )
    out["set_file"] = (state.get("set") or {}).get("checkpoint", "")
    out["set_tag"] = (state.get("set") or {}).get("tag", "")
    w.dump("begin.json", out)
    return out


def seed_from(w: Work, stage: str, run_id: str, ident: dict, src: str, attempt: int) -> tuple[dict, str]:
    """RESUME_FROM: check the state of another run (of the same stage), copy only the named files server-side to the
    same relative keys in this run's prefix, then write this run's pointer. After that, only this run's state is
    used. The other run's folder is the one that holds its state, so it can be of another day than this run's. Returns (the state, that folder)."""
    if src == run_id:
        raise Refused(f"RESUME_FROM={src} is this run")
    if not ident.get("complete"):
        raise Refused(
            f"RESUME_FROM={src}: this run's identity is incomplete ({', '.join(ident.get('unresolved') or [])})"
        )
    family = layout().parse_run_ref(w.run_uri)[0]  # the folder family of this run (transfer for transfer-mv)
    src_key = run_folder(family, src, lambda p: head(w.bucket, p + STATE) is not None)
    if src_key is None:
        raise Refused(f"RESUME_FROM={src}: no saved state in a {family} run folder in s3://{w.bucket}/")
    theirs = read_state(w.bucket, src_key + STATE, w.path("from-state.json"))
    if theirs is None:
        raise Refused(f"RESUME_FROM={src}: no saved state at s3://{w.bucket}/{src_key}{STATE}")
    errs = state_errors(theirs, stage, src)
    if errs:
        raise Refused(f"RESUME_FROM={src}: s3://{w.bucket}/{src_key}{STATE}: " + "; ".join(errs))
    why = fresh_reason(theirs["identity"], ident)
    if why:
        raise Refused(f"RESUME_FROM={src}: {why}")
    for g in _groups(theirs):
        for rel, _size in g["files"]:
            k = g["prefix"] + rel
            if not cp(f"s3://{w.bucket}/{src_key}{k}", f"s3://{w.bucket}/{w.run_key}{k}"):
                raise Refused(f"RESUME_FROM={src}: cannot copy {k}")
    state = {**theirs, "run_id": run_id, "attempt": attempt, "resumed_from": src}
    if not w.write_state(state):
        raise Refused(f"RESUME_FROM={src}: cannot write {w.run_uri}{STATE}")
    return state, src_key


# --- Restore, phases, save ----------------------------------------------------------------------------------
def restore(w: Work, name: str, dest: str) -> str | None:
    """Restore a phase (name) or the set (set) to dest. If a size differs, remove what was restored and return the
    reason. A restored file gets the current time, so the runner's aws s3 sync uploads it again as an upload of
    this attempt (the window of the declared outputs)."""
    if name == "items":
        return restore_items(w, dest)
    state = w.load("state.json")
    g = state.get("set") if name == "set" else state.get("phases", {}).get(name)
    if not g:
        return f"{name}: not saved"
    done = []
    for rel, size in g["files"]:
        local = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
        ok = cp(w.run_uri + g["prefix"] + rel, local) and os.path.getsize(local) == size
        if not ok:
            for p in [*done, local]:
                if os.path.isfile(p):
                    os.remove(p)
            return f"{name}: {rel} missing or not {size} bytes"
        os.utime(local, None)
        done.append(local)
    return None


def local_files(root: str) -> list[list]:
    out = []
    for d, _dirs, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            if os.path.isfile(p):
                out.append([os.path.relpath(p, root).replace(os.sep, "/"), os.path.getsize(p)])
    return sorted(out)


def phase(w: Work, name: str, prefix: str, root: str, only: list[str] | None = None) -> str | None:
    """Record a prefix that the runner uploaded as a phase (only = only those files under root). If the S3 listing
    does not have every file at the same size, write nothing."""
    files = [f for f in local_files(root) if not only or f[0] in only]
    if not files:
        return f"{name}: no files under {root}"
    s3 = {o["Key"][len(w.run_key + prefix) :]: o.get("Size") for o in listing(w.bucket, w.run_key + prefix) or []}
    missing = [rel for rel, size in files if s3.get(rel) != size]
    if missing:
        return f"{name}: not uploaded to {w.run_uri}{prefix}: {', '.join(missing[:3])}"
    state = w.load("state.json")
    state.setdefault("phases", {})[name] = {"prefix": prefix, "files": files, "at": _now()}
    if state_errors(state, state["stage"], state["run_id"]):
        return f"{name}: " + "; ".join(state_errors(state, state["stage"], state["run_id"]))
    return None if w.write_state(state) else f"{name}: cannot write {w.run_uri}{STATE}"


# --- Reuse of a phase of another run (the NuRec aux, D12) --------------------------------------------------------
# The phase identity holds only the parts that decide its output. Only the run that uploaded the phase writes its
# index (the role of the same stage). The last writer wins: with the same identity, any run's phase is the same.
REUSE_SCHEMA = "physical-ai/phase-reuse"
RUN_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
ETAG = re.compile(r"[0-9A-Za-z_-]{1,128}")


def reuse_key(stage: str, name: str, sha: str) -> str:
    """The index of a phase identity: state/reuse/stage=<stage>/name=<name>/<sha256>.json of the artifacts bucket
    (stacks/layout.py). ValueError for a value that the layout refuses, ImportError without layout.py."""
    return layout().key_for("reuse", "artifacts", stage=stage, name=name, sha256=sha)


def _reuse_entry_ok(f) -> bool:
    """[<relative key>, <size in bytes>, <ETag>]"""
    return (
        isinstance(f, list)
        and len(f) == 3
        and _entry_ok(f[:2])
        and isinstance(f[2], str)
        and bool(ETAG.fullmatch(f[2]))
    )


def reuse_errors(doc, stage: str, name: str, ident: dict) -> list[str]:
    """The reasons why the index cannot be used (empty = usable). The run must have the form of a run ID, and the
    prefix and files must be inside that run's prefix."""
    if not isinstance(doc, dict):
        return ["not an object"]
    errs = []
    if doc.get("schema") != REUSE_SCHEMA or doc.get("v") != VERSION:
        errs.append("schema / version")
    if doc.get("stage") != stage or doc.get("name") != name:
        errs.append(f"not a {stage} {name} index")
    if not isinstance(doc.get("run_id"), str) or not RUN_ID.fullmatch(doc["run_id"]):
        errs.append("run_id")
    if not _key_ok(doc.get("prefix"), prefix=True) or str(doc.get("prefix", "")).startswith("resume/"):
        errs.append("prefix")
    files = doc.get("files")
    if not isinstance(files, list) or not files or not all(_reuse_entry_ok(f) for f in files):
        errs.append("files")
    i = doc.get("identity")
    if not isinstance(i, dict) or i.get("sha256") != ident.get("sha256") or i.get("parts") != ident.get("parts"):
        errs.append("identity differs")
    return errs


def _uploaded(bucket: str, stage: str, run_id: str, prefix: str) -> tuple[str, list[dict]]:
    """(the run's folder, the listing of <folder><prefix>). Refused for a value that names no run folder."""
    try:
        folder = layout().run_prefix(stage, run_id, "artifacts")
    except ValueError as e:
        raise Refused(str(e)) from None
    return folder, listing(bucket, folder + prefix) or []


def reuse_find(
    bucket: str, stage: str, name: str, ident: dict, dest: str, tmp: str
) -> tuple[str | None, str | None, str, int]:
    """(run ID of the run used, its folder, '', number of files copied) or (None, None, reason for no reuse, 0). Copy to
    dest only when every file of the index has the same size and ETag in the listing (if one differs, nothing stays).
    An unreadable index also means "no reuse": reuse only saves time and must not stop the run."""
    if not ident.get("complete"):
        return None, None, "identity incomplete: " + ", ".join(ident.get("unresolved") or ["?"]), 0
    try:
        key = reuse_key(stage, name, ident["sha256"])
    except (ImportError, ValueError) as e:
        return None, None, str(e), 0
    try:
        doc = read_state(bucket, key, tmp)
    except Refused as e:
        return None, None, str(e), 0
    if doc is None:
        return None, None, "no earlier run with this identity", 0
    errs = reuse_errors(doc, stage, name, ident)
    if errs:
        return None, None, f"s3://{bucket}/{key}: " + "; ".join(errs), 0
    src = doc["run_id"]
    try:
        folder, objs = _uploaded(bucket, stage, src, doc["prefix"])
    except (Refused, ImportError) as e:
        return None, None, f"run {src}: {e}", 0
    prefix = folder + doc["prefix"]
    have = {o["Key"][len(prefix) :]: (o.get("Size"), str(o.get("ETag") or "").strip('"')) for o in objs}
    changed = [rel for rel, size, etag in doc["files"] if have.get(rel) != (size, etag)]
    if changed:
        return None, None, f"run {src}: {', '.join(changed[:3])} missing or changed", 0
    done: list[str] = []
    for rel, size, _etag in doc["files"]:
        local = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
        if not (cp(f"s3://{bucket}/{prefix}{rel}", local) and os.path.getsize(local) == size):
            for p in [*done, local]:
                if os.path.isfile(p):
                    os.remove(p)
            return None, None, f"run {src}: {rel} download failed or not {size} bytes", 0
        done.append(local)
    return src, folder, "", len(done)


def reuse_index(
    bucket: str, stage: str, name: str, ident: dict, run_id: str, prefix: str, root: str, tmp: str
) -> str | None:
    """Put the phase that this run uploaded to prefix (the files under root) in the index. None = written, else the
    reason for not writing it."""
    if not ident.get("complete"):
        return "identity incomplete: " + ", ".join(ident.get("unresolved") or ["?"])
    files = local_files(root)
    if not files:
        return f"no files under {root}"
    try:
        folder, objs = _uploaded(bucket, stage, run_id, prefix)
        key = reuse_key(stage, name, ident["sha256"])
    except (Refused, ImportError, ValueError) as e:
        return str(e)
    run_prefix = folder + prefix
    s3 = {o["Key"][len(run_prefix) :]: o for o in objs}
    missing = [rel for rel, size in files if (s3.get(rel) or {}).get("Size") != size]
    if missing:
        return f"not uploaded to s3://{bucket}/{run_prefix}: {', '.join(missing[:3])}"
    doc = {
        "schema": REUSE_SCHEMA,
        "v": VERSION,
        "stage": stage,
        "name": name,
        "run_id": run_id,
        "prefix": prefix,
        "identity": {k: ident[k] for k in ("sha256", "parts", "request")},
        "files": [[rel, size, str(s3[rel].get("ETag") or "").strip('"')] for rel, size in files],
        "written_at": _now(),
    }
    errs = reuse_errors(doc, stage, name, ident)
    if errs:
        return "; ".join(errs)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
    return None if cp(tmp, f"s3://{bucket}/{key}", timeout=CLI_TIMEOUT) else f"cannot write s3://{bucket}/{key}"


def checkpoint_complete(path: str) -> bool:
    """For the torch.save default (zip), the end of central directory must be there. For a file that is not a zip,
    this check cannot decide, so only the write pause (QUIET_S) decides."""
    with open(path, "rb") as f:
        if f.read(4) != b"PK\x03\x04":
            return True
        size = f.seek(0, os.SEEK_END)
        f.seek(max(0, size - 65536 - 22))
        return b"PK\x05\x06" in f.read()


def _files_under(path: str) -> list[str]:
    """A file: only that file. A directory: all the files under it."""
    if os.path.isfile(path):
        return [path]
    return sorted(os.path.join(d, f) for d, _dirs, files in os.walk(path) for f in files)


def complete(path: str, require: list[str]) -> bool:
    """Is the checkpoint complete? A file: checkpoint_complete. A directory: only if each glob of require (the markers
    that the trainer writes last: cosmos-rl's cosmos_config and .rank_<r>_complete, transformers'
    trainer_state.json) matches at least one file. A directory without defined markers does not count."""
    if os.path.isfile(path):
        return checkpoint_complete(path)
    return os.path.isdir(path) and bool(require) and all(glob.glob(os.path.join(glob.escape(path), r)) for r in require)


def pick(
    root: str, pattern: str, since: float, now: float, quiet_s: float = QUIET_S, require: list[str] | None = None
) -> str | None:
    """The latest complete checkpoint (no change for quiet_s) that the training of this attempt wrote (since or
    later). It is a file or a directory; the time of a directory is that of its latest file. A ** in pattern
    matches any depth (for a trainer that takes the output location from its config)."""
    best = None
    for p in glob.glob(os.path.join(glob.escape(root), pattern), recursive=True):
        try:
            t = max(os.stat(f).st_mtime for f in _files_under(p))
        except (OSError, ValueError):  # removed (the trainer prunes) or an empty directory
            continue
        if t < since or now - t < quiet_s or not complete(p, require or []):
            continue
        if best is None or t > best[0]:
            best = (t, os.path.relpath(p, root).replace(os.sep, "/"))
    return best[1] if best else None


def _stat(p: str) -> tuple[int, int]:
    """(size in bytes, latest mtime_ns). A directory: the sum and the latest of all files under it."""
    sts = [os.stat(f) for f in _files_under(p)]
    return sum(s.st_size for s in sts), max(s.st_mtime_ns for s in sts)


def save(
    w: Work,
    root: str,
    pattern: str,
    with_dir: str,
    since: float,
    trigger: str,
    quiet_s: float = QUIET_S,
    require: list[str] | None = None,
) -> dict:
    """Upload a checkpoint set to a new key (resume/sets/<tag>/). When all of it is there, write the pointer and empty
    the sets that are no longer named. The local files are first fixed with hard links (or copies), so the
    trainer's pruning cannot remove them. If a file changes during the upload, the pointer names nothing new."""
    state = w.load("state.json")
    ckpt = pick(root, pattern, since, time.time(), quiet_s, require)
    if not ckpt:
        return {"skipped": NO_CHECKPOINT}
    cur = state.get("set") or {}
    if cur.get("source") == [ckpt, *_stat(os.path.join(root, ckpt))]:
        return {"skipped": "unchanged"}
    extra = [r for r, _s in local_files(os.path.join(root, with_dir))] if with_dir else []
    rels = [os.path.relpath(f, root).replace(os.sep, "/") for f in _files_under(os.path.join(root, ckpt))]
    rels += [f"{with_dir.rstrip('/')}/{r}" for r in extra]
    tag = f"a{state['attempt']}-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    if tag == cur.get("tag"):  # a second save in the same second: do not write to the named set
        tag += "-1"
    stage_dir = w.path(f"stage/{tag}")
    shutil.rmtree(w.path("stage"), ignore_errors=True)
    staged = {}
    for rel in rels:
        src, dst = os.path.join(root, rel), os.path.join(stage_dir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)  # another file system (for example a Batch container's bind mount)
        staged[rel] = _stat(dst)
    t0, total = time.time(), 0
    try:
        for rel, (size, _m) in staged.items():
            key = f"{w.run_key}{SETS}{tag}/{rel}"
            if not cp(os.path.join(stage_dir, rel), f"s3://{w.bucket}/{key}"):
                return {"failed": f"upload of {rel}"}
            h = head(w.bucket, key) or {}
            if h.get("ContentLength") != size:
                return {"failed": f"{rel}: S3 has {h.get('ContentLength')} bytes, expected {size}"}
            total += size
        if any(_stat(os.path.join(stage_dir, rel)) != v for rel, v in staged.items()):
            return {"failed": "a file changed during the upload"}
        state["set"] = {
            "tag": tag,
            "prefix": f"{SETS}{tag}/",
            "checkpoint": ckpt,
            "files": [[rel, size] for rel, (size, _m) in staged.items()],
            "source": [ckpt, *_stat(os.path.join(stage_dir, ckpt))],
            "at": _now(),
        }
        step = re.search(r"step=(\d+)", ckpt)
        if step:
            state["set"]["step"] = int(step.group(1))
        if not w.write_state(state):
            return {"failed": f"cannot write {w.run_uri}{STATE}"}
        w.prune(state["set"]["prefix"])
        return {"tag": tag, "bytes": total, "seconds": round(time.time() - t0, 1), "trigger": trigger}
    except Refused as e:
        return {"failed": str(e)}
    finally:
        shutil.rmtree(w.path("stage"), ignore_errors=True)


def release(w: Work) -> int:
    """After a success: overwrite every non-empty object under resume/ with an empty object (the pointer first).
    Nothing is deleted."""
    n = int(put_empty(w.bucket, w.run_key + STATE))
    for o in listing(w.bucket, w.run_key + "resume/") or []:
        if o.get("Size") and o["Key"] != w.run_key + STATE:
            n += put_empty(w.bucket, o["Key"])
    return n


# --- Done items (a stage with many items, D6) ------------------------------------------------------------------
# The stage's command prints its done items as JSON lines ({"item", "files", "evidence"}, relative to root)
def _load_or(w: Work, name: str) -> dict:
    try:
        return w.load(name)
    except (OSError, ValueError):
        return {}


def _attempt_name(rel: str, attempt: int) -> str:
    """The evidence name per attempt (p/debug.log -> p/debug-a2.log): the log of a later attempt must not overwrite
    the evidence of an earlier one."""
    base, ext = os.path.splitext(rel)
    return f"{base}-a{attempt}{ext}"


def _done_ok(d) -> bool:
    return (
        isinstance(d, dict)
        and _key_ok(d.get("item"))
        and isinstance(d.get("files"), list)
        and bool(d["files"])
        and all(_key_ok(f) for f in d["files"])
        and isinstance(d.get("evidence"), list)
        and all(_key_ok(e) for e in d["evidence"])
    )


def read_markers(w: Work) -> list[dict]:
    """The markers in resume/done/. An empty object (emptied after a success) does not count. A failed listing (403
    and so on), an unreadable marker or a marker that breaks the rules raises Refused: an unreadable state is not
    "no state"."""
    objs = listing(w.bucket, w.run_key + DONE)
    if objs is None:
        raise Refused(f"{w.run_uri}{DONE} cannot be listed")
    out = []
    for o in objs:
        name = o["Key"][len(w.run_key + DONE) :]
        if not o.get("Size") or not name.endswith(".json"):
            continue
        uri = f"s3://{w.bucket}/{o['Key']}"
        if not cp(uri, w.path("marker.json"), timeout=CLI_TIMEOUT):
            raise Refused(f"{uri} unreadable (download failed)")
        try:
            m = w.load("marker.json")
        except ValueError:
            raise Refused(f"{uri} is not JSON") from None
        errs = marker_errors(m, name[: -len(".json")])
        if errs:
            raise Refused(f"{uri}: " + "; ".join(errs))
        out.append(m)
    return out


def restore_items(w: Work, dest: str) -> str | None:
    """Restore the items of the markers that begin chose, with their evidence, to dest (sizes checked, current
    time). For an item that cannot be restored, remove what was restored, so the stage makes it again. The restored
    markers go to restored.json. If no item is restored, return the reason."""
    have, restored, failed = {}, [], []

    def get(rel: str, size: int | None = None) -> bool:
        local = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
        ok = cp(w.run_uri + ITEMS + rel, local) and (size is None or os.path.getsize(local) == size)
        if ok:
            os.utime(local, None)
        return ok

    for m in _load_or(w, "items.json").get("markers", []):
        for rel in m["evidence"]:
            if rel not in have:
                have[rel] = get(rel)
        ok, got = all(have[rel] for rel in m["evidence"]), []
        for rel, size in m["files"] if ok else []:
            got.append(os.path.join(dest, rel))
            if not get(rel, size):
                ok = False
                break
        if ok:
            restored.append(m)
            continue
        for p in got:
            if os.path.isfile(p):
                os.remove(p)
        failed.append(m["item"])
    w.dump("restored.json", {"markers": restored})
    if failed:
        print(f"[resume] {len(failed)} finished item(s) not restored, redone: {', '.join(failed[:5])}", flush=True)
    return None if restored else "items: none restored"


def mark(w: Work, root: str, done: list[dict]) -> dict:
    """One cycle for the done items without a marker. Upload this attempt's evidence first (only what changed, also
    for items that have a marker, so the next attempt sees lines written later), then the item's data, then one
    marker per item. The marker goes last (PutObject never shows a partial object). After a failure, the rest waits
    for the next cycle."""
    if not all(_done_ok(d) for d in done):
        return {"failed": "the done command printed an entry outside the rules"}
    ident, attempt = w.load("identity.json"), w.load("begin.json")["attempt"]
    marked = _load_or(w, "marked.json")  # item -> its evidence (relative to root)
    sent = _load_or(w, "evidence.json")  # evidence -> [size in bytes, mtime_ns] at upload
    new = [d for d in done if d["item"] not in marked]
    for rel in sorted({e for ev in [*marked.values(), *(d["evidence"] for d in new)] for e in ev}):
        st = list(_stat(os.path.join(root, rel)))
        if sent.get(rel) == st:
            continue
        shutil.copyfile(os.path.join(root, rel), w.path("evidence.snap"))  # copy a log that still grows
        if not cp(w.path("evidence.snap"), w.run_uri + ITEMS + _attempt_name(rel, attempt)):
            return {"failed": f"upload of {rel}"}
        sent[rel] = st
        w.dump("evidence.json", sent)
    for d in new:
        files = [[rel, os.path.getsize(os.path.join(root, rel))] for rel in d["files"]]
        for rel, _size in files:
            if not cp(os.path.join(root, rel), w.run_uri + ITEMS + rel):
                return {"failed": f"upload of {rel}"}
        w.dump(
            "marker.json",
            {
                "v": VERSION,
                "item": d["item"],
                "identity": {"sha256": ident["sha256"], "parts": ident["parts"]},
                "attempt": attempt,
                "files": files,
                "evidence": [_attempt_name(e, attempt) for e in d["evidence"]],
            },
        )
        if not cp(w.path("marker.json"), f"{w.run_uri}{DONE}{d['item']}.json", timeout=CLI_TIMEOUT):
            return {"failed": f"marker of {d['item']}"}
        marked[d["item"]] = d["evidence"]
        w.dump("marked.json", marked)
    return {"marked": len(new)}


def items_cycle(w: Work, trigger: str) -> dict:
    """Run one cycle with items.args (root and the stage command that prints the done items, NUL-separated) and
    record the result in events."""
    try:
        with open(w.path("items.args"), encoding="utf-8") as f:
            root, *cmd = f.read().split("\0")[:-1]
        # The stage's own command, from resume.sh resume_items_start
        # nosemgrep: dangerous-subprocess-use-audit - the argv that the runner wrote to its own work folder, no shell
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=CLI_TIMEOUT)
        if r.returncode != 0:
            res = {"failed": f"done command exit {r.returncode}: {(r.stderr.strip().splitlines() or [''])[-1][:200]}"}
        else:
            res = mark(w, root, [json.loads(x) for x in r.stdout.splitlines() if x.strip()])
    except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as e:
        res = {"failed": f"{type(e).__name__}: {e}"}
    if res.get("marked"):
        w.event(event="items", n=res["marked"], trigger=trigger)
        print(f"[resume] saved {res['marked']} finished item(s) ({trigger})", flush=True)
    elif "failed" in res:
        w.event(event="save_skipped", reason=res["failed"][:200])
        print(f"[resume] items not saved: {res['failed']}", flush=True)
    return res


# --- Spot interruption notice (IMDSv2 spot/instance-action) -------------------------------------------------------
IMDS = "http://169.254.169.254/latest"


def notice_from(status: int, body: bytes) -> dict | None:
    """The notice from an IMDS answer: {action, time} for a 200 with JSON that has action and time, else None (404 =
    no notice)."""
    if status != 200:
        return None
    try:
        d = json.loads(body)
    except ValueError:
        return None
    if isinstance(d, dict) and isinstance(d.get("action"), str) and isinstance(d.get("time"), str):
        return {"action": d["action"][:32], "time": d["time"][:32]}
    return None


class Imds:
    """IMDSv2 (urllib, so the token is not on a command line). ok=False if there is no token (outside EC2 or
    unreachable)."""

    def __init__(self):
        self.token = None
        # Plain HTTP to the IMDS address, no proxy: any other URL type (file:, ftp:, data:, …) fails as unknown
        self._opener = urllib.request.OpenerDirector()
        for h in (
            urllib.request.HTTPHandler(),
            urllib.request.UnknownHandler(),
            urllib.request.HTTPDefaultErrorHandler(),
            urllib.request.HTTPErrorProcessor(),
        ):
            self._opener.add_handler(h)
        self.ok = self._refresh()

    def _refresh(self) -> bool:
        try:
            req = urllib.request.Request(
                f"{IMDS}/api/token", method="PUT", headers={"X-aws-ec2-metadata-token-ttl-seconds": "21600"}
            )
            with self._opener.open(req, timeout=2) as r:
                self.token = r.read().decode()
            return bool(self.token)
        except (OSError, urllib.error.URLError):
            return False

    def get(self, path: str) -> tuple[int, bytes]:
        for _ in range(2):
            try:
                req = urllib.request.Request(
                    f"{IMDS}/meta-data/{path}", headers={"X-aws-ec2-metadata-token": self.token}
                )
                with self._opener.open(req, timeout=2) as r:
                    return r.status, r.read()
            except urllib.error.HTTPError as e:
                if e.code != 401 or not self._refresh():
                    return e.code, b""
            except Exception:  # a network failure or a partial read: try again next tick
                return 0, b""
        return 0, b""


def loop(w: Work, watch: bool, save_args: dict | None, every_s: float, items: bool = False) -> None:
    """One background process (resume.sh starts it with setsid and stops its whole process group). watch = look for
    the interruption notice and write it to notice.json. save_args = save the checkpoint every every_s, or at once
    when notice.json appears (only this process saves, so the pointer has one writer). Without a complete checkpoint
    (none yet, or the newest changed less than QUIET_S ago) it tries again at each tick. items = mark done items at
    the same interval (items_cycle)."""
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    imds = Imds() if watch else None
    if imds is not None and not imds.ok:
        print("[resume] IMDS not reachable: no Spot interruption notice in this run", flush=True)
        imds = None
        if save_args is None and not items:
            return
    notice_path, handled = w.path("notice.json"), os.path.exists(w.path("notice.json"))
    last, waiting = time.time(), None  # waiting = the trigger that found no complete checkpoint
    while True:
        if imds is not None:
            n = notice_from(*imds.get("spot/instance-action"))
            if n:
                w.dump("notice.json", {**n, "seen_at": _now()})
                w.event(event="notice", **n)
                print(f"[resume] SPOT interruption notice: {n['action']} at {n['time']}", flush=True)
                imds = None  # the notice comes only once
        if save_args is not None or items:
            now_notice = not handled and os.path.exists(notice_path)
            if now_notice or time.time() - last >= every_s:
                handled = handled or now_notice
                trigger = "notice" if now_notice else "interval"
                if items:
                    items_cycle(w, trigger)
                else:
                    r = save(w, trigger=trigger, **save_args)
                    if r.get("skipped") == NO_CHECKPOINT:
                        if waiting != trigger:
                            print(f"[resume] {NO_CHECKPOINT} ({trigger}): trying again every {TICK_S} s", flush=True)
                        waiting, handled = trigger, handled and not now_notice
                        time.sleep(TICK_S)
                        continue
                    waiting = None
                    if "tag" in r:
                        w.event(event="save", **r)
                        print(
                            f"[resume] saved {r['tag']} ({r['bytes']} bytes, {r['seconds']} s, {r['trigger']})",
                            flush=True,
                        )
                    elif "failed" in r:
                        w.event(event="save_skipped", reason=r["failed"][:200])
                        print(f"[resume] save failed: {r['failed']}", flush=True)
                last = time.time()
        time.sleep(TICK_S)


def records(w: Work) -> list[list[str]]:
    """events.jsonl -> run_record resume lines (the resume block of run.json)."""
    rows = []
    try:
        with open(w.path("events.jsonl"), encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get("event") == "save":
                    rows.append(["save", e["tag"], str(e["bytes"]), str(e["seconds"]), e["trigger"]])
                elif e.get("event") == "save_skipped":
                    rows.append(["save_skipped", e.get("reason", "")])
                elif e.get("event") == "items":
                    rows.append(["items_saved", str(e["n"])])
                elif e.get("event") == "notice":
                    rows.append(["notice", e["action"], e["time"], e["at"]])
    except OSError:
        pass
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("identity")
    p.add_argument("--parts", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("fingerprint")
    p.add_argument("uri")
    for name in ("reuse-find", "reuse-index"):
        p = sub.add_parser(name)
        for arg in ("--parts", "--bucket", "--stage", "--name"):
            p.add_argument(arg, required=True)
        if name == "reuse-find":
            p.add_argument("--dest", required=True)
        else:
            p.add_argument("--run-id", required=True)
            p.add_argument("--prefix", required=True)
            p.add_argument("--root", required=True)
    for name in ("begin", "restore", "phase", "save", "loop", "mark", "release", "records"):
        p = sub.add_parser(name)
        p.add_argument("--dir", required=True)
        p.add_argument("--run-uri", required=True)
        if name == "begin":
            p.add_argument("--stage", required=True)
            p.add_argument("--run-id", required=True)
            p.add_argument("--from", dest="src")
            p.add_argument("--items", action="store_true", help="also read the markers of finished items")
        if name in ("restore", "phase"):
            p.add_argument("--name", required=True)
            p.add_argument("--dest" if name == "restore" else "--root", required=True)
        if name == "phase":
            p.add_argument("--prefix", required=True)
            p.add_argument("files", nargs="*", help="only these files under --root (default: all)")
        if name in ("save", "loop"):
            p.add_argument("--root")
            p.add_argument("--pick", default="checkpoints/*.ckpt")
            p.add_argument("--with", dest="with_dir", default="config")
            p.add_argument("--since", type=float, default=0.0)
            p.add_argument(
                "--require",
                action="append",
                default=[],
                help="a directory checkpoint is complete once this glob matches inside it (repeatable)",
            )
        if name == "loop":
            p.add_argument("--watch", action="store_true")
            p.add_argument("--items", action="store_true", help="mark finished items (items.args), not checkpoints")
            p.add_argument("--every-min", type=float, default=30.0)
            p.add_argument("--every-s", type=float, help="the interval in seconds (in place of --every-min)")
    a = ap.parse_args(argv)

    if a.cmd == "identity":
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(identity(read_rows(a.parts)), f, indent=1, ensure_ascii=False)
        return 0
    if a.cmd == "fingerprint":
        print(fingerprint(a.uri))
        return 0
    if a.cmd in ("reuse-find", "reuse-index"):
        if not (NAME.fullmatch(a.stage) and NAME.fullmatch(a.name)):
            ap.error("--stage and --name are lower-case names")
        ident = identity(read_rows(a.parts))
        print(f"identity={ident['sha256']} {int(ident['complete'])}")
        fd, tmp = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        try:
            if a.cmd == "reuse-find":
                src, folder, why, n = reuse_find(a.bucket, a.stage, a.name, ident, a.dest, tmp)
                print(f"source={src}\nfolder={folder}\nfiles={n}" if src else f"reason={why}")
                return 0 if src else 1
            why = reuse_index(a.bucket, a.stage, a.name, ident, a.run_id, a.prefix, a.root, tmp)
            print(f"reason={why}" if why else f"index=s3://{a.bucket}/{reuse_key(a.stage, a.name, ident['sha256'])}")
            return 1 if why else 0
        finally:
            os.remove(tmp)
    w = Work(a.dir, a.run_uri)
    try:
        if a.cmd == "begin":
            for k, v in begin(w, a.stage, a.run_id, w.load("identity.json"), a.src, a.items).items():
                print(f"{k}={v}")
            return 0
        if a.cmd in ("restore", "phase"):
            why = restore(w, a.name, a.dest) if a.cmd == "restore" else phase(w, a.name, a.prefix, a.root, a.files)
            if why:
                print(why, file=sys.stderr)
            return 1 if why else 0
    except Refused as e:
        print(f"resume: {e}", file=sys.stderr)
        return EXIT_REFUSED
    save_args = (
        {"root": a.root, "pattern": a.pick, "with_dir": a.with_dir, "since": a.since, "require": a.require}
        if a.cmd in ("save", "loop") and a.root
        else None
    )
    if a.cmd == "save":
        r = save(w, trigger="manual", **save_args)
        print(json.dumps(r))
        return 0 if "tag" in r else 1
    if a.cmd == "loop":
        loop(w, a.watch, save_args, a.every_s or a.every_min * 60, a.items)
        return 0
    if a.cmd == "mark":
        return 1 if "failed" in items_cycle(w, "final") else 0
    if a.cmd == "release":
        print(release(w))
        return 0
    for row in records(w):
        print("\t".join(x.replace("\t", " ").replace("\n", " ") for x in row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
