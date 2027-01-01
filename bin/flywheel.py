#!/usr/bin/env python3
"""flywheel.py: the CLI's flywheel verbs (pai flywheel …): the registry (init, approve, reject), mine, review,
generate, cycle, export, verdict, scenes, candidate, gate and the judge check

  [REGION=<gpu region>] [DRY_RUN=1] python3 -I bin/flywheel.py init
  COMPONENT=<c> VERSION=<key|run> EVIDENCE=<run ref> [NOTE=…] [OVERRIDE=…] [RETRY=…] [DRY_RUN=1] \
      python3 -I bin/flywheel.py approve | reject
  SOURCE=<alpasim-batch or alpasim run ref> [RULES=<file>] [SRC_REGION=<data lake region>] [DRY_RUN=1] \
      python3 -I bin/flywheel.py mine
  MINE_RUN=<flywheel-mine run ref> [KEEP="<scene> …"] [DROP="<scene>:<reason> …"] [NOTE=…] [LABELS_FILE=<file>] \
      [DRY_RUN=1] python3 -I bin/flywheel.py review
  REVIEW_RUN=<flywheel-review run ref> PRESET=<p>[,<p>] [NCORE_SECONDS=<1-20>] [SRC_REGION=…] [DRY_RUN=1] \
      python3 -I bin/flywheel.py generate
  CYCLE_RUNS="<stage>/<run-id> …" [PIPELINE=<pipeline id>] [DIFF=<json>] [LOOP=outer] [SRC_REGION=…] [DRY_RUN=1] \
      python3 -I bin/flywheel.py cycle
  ROLE=selector|generator|verifier SINCE=<YYYY-MM-DD> NAME=<dataset> [DRY_RUN=1] python3 -I bin/flywheel.py export
  VERDICT_RUN=<run-id> LIBRARY=<library.yaml> [EXECUTION=<name>] [DRY_RUN=1] python3 -I bin/flywheel.py verdict
  MINE_RUN=<flywheel-mine run ref> | SEARCH_RUN=<run-id> SCENE_SPLIT=<split.csv> [SRC_REGION=…] \
      python3 -I bin/flywheel.py scenes
  COMPONENT=<c> [NOTE=…] [RETRY=…] [ALLOW_MULTIPLE=1] [SRC_REGION=…] [DRY_RUN=1] \
      python3 -I bin/flywheel.py candidate
  COMPONENT=<c> DRIVER_PLUGIN=<s3 uri> DRIVER_PLUGIN_SHA256=<hex> DRIVER=<name> DRIVER_WEIGHTS=<s3 uri> \
      DRIVER_WEIGHTS_SHA256=<hex> [DRIVER_DATA=<s3 uri> DRIVER_DATA_SHA256=<hex>] \
      [DRIVER_PLUGIN_REQUIREMENTS_SHA256=<hex>] [TYPES="<instance type> …"] TRAINED_ON=<DATASET_REF> [NOTE=…] \
      [RETRY=…] [DRY_RUN=1] python3 -I bin/flywheel.py candidate
  COMPONENT=<c> CANDIDATE=<flywheel-candidate run ref> [REPORT=<gate folder>] [CPU_DECODE=1] [SRC_REGION=…] \
      [DRY_RUN=1] \
      python3 -I bin/flywheel.py gate
  SOURCE=<alpasim-batch or alpasim run ref> N=<n> SEED=<s> NAME=<name> [SRC_REGION=…] [DRY_RUN=1] \
      python3 -I bin/flywheel.py judge-sample
  SAMPLE_RUN=<flywheel-label-sample run ref> [LABELS="<item>:<outcome>[:<mode>[:<fault>]] …"] [LABELS_FILE=<file>] \
      [DRY_RUN=1] python3 -I bin/flywheel.py judge-labels
  LABELS=<verifier-labels reference> JUDGE_RUN=<rollout-judge run ref> CRITERIA=<file> [REPEAT_RUN=<rollout-judge run
      ref>] [REVIEW_RUN=<flywheel-review run ref>] [SRC_REGION=…] [DRY_RUN=1] \
      python3 -I bin/flywheel.py judge-agreement

The registry is in the artifacts bucket of the home GPU region (registry.py home_region); the deployed pins.env and the
evidence runs are in the artifacts bucket of REGION. Writes use the operator's credentials: a new file with
If-None-Match, a change with If-Match. No verb prints a metric value, a rate or a row (R-CONF). approve and reject are
the human gate: gate never approves. The register records of mine, review and cycle runs (data lake of SRC_REGION)
name the scenes' NuRec runs and drives, so the erase of a drive finds them. export ROLE=policy takes REVIEW_RUN,
CRITERIA and LIBRARY instead of SINCE, and a version of class unredacted needs ALLOW_UNREDACTED=1. A harness
candidate overrides pins only: the runner scripts stay the deployed ones, so a scripts/ change needs a deploy.
DRY_RUN=1 (the plan): the same reads and checks, then each write it would make. Exit codes: 0 done, 1 an AWS call
failed or a record changed meanwhile, 2 refused (nothing was written); gate: 0 GO, 3 NO-GO, 6 INCONCLUSIVE.
"""

from __future__ import annotations

import datetime as dt
import functools
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RC = _load("pai_run_catalog", "scripts/run_catalog.py")
FW = _load("pai_flywheel_registry", "scripts/flywheel/registry.py")
MINING = _load("pai_flywheel_mining", "scripts/flywheel/mining.py")
CY = _load("pai_flywheel_cycle", "scripts/flywheel/cycle.py")
VERDICT = _load("pai_flywheel_verdict", "scripts/flywheel/verdict.py")
RM = _load("pai_run_manifest", "scripts/lineage/run_manifest.py")
RD = _load("pai_run_diff", "scripts/lineage/run_diff.py")
SPEC, L = FW.SPEC, FW.LAYOUT
# The command name in the hint lines: the runner's PIPELINE_CLI, else pipeline_cli/core/repo.py cli_name (by path)
CLI = FW.cli_name(os.environ)
VERBS = (
    "init",
    "approve",
    "reject",
    "mine",
    "review",
    "generate",
    "cycle",
    "export",
    "verdict",
    "scenes",
    "candidate",
    "gate",
    "judge-sample",
    "judge-labels",
    "judge-agreement",
)
JUDGE_VERBS = VERBS[-3:]
SAMPLE, AGREEMENT = "flywheel-label-sample", "flywheel-agreement"  # judge_check.SAMPLE, AGREEMENT
AGREEMENTS_MAX = 200  # agreement runs that judge-agreement reads
JSON_MAX = 1 << 20  # bytes of an evidence run.json or gates.json that are read
SOURCE_MAX = 16 << 20  # bytes of a runs.json, results-summary.json, split.csv or failures.json that are read
MINE, REVIEW, CYCLE, GENERATE = "flywheel-mine", "flywheel-review", "flywheel-cycle", "flywheel-generate"
IMPROVE = "improve"  # the improve loop's verdict run
BATCH_DONE = (0, 3, 6)  # exit codes of a batch that ran every launch (scripts/alpasim_batch.py finish)
WAIT_MIN = 5  # the one attempt of a mine, review or cycle (seconds in practice)
CYCLES_MAX = 1000  # cycle records that one export reads
REVIEWS_MAX = 5000  # review.json keys that scenes lists
DATASET_DONE = "COMPLETE"
BASE = "PhysicalAiAutoBase"
CANDIDATE, GATE = "flywheel-candidate", FW.GATE
PATCHES_KEY = "code/scripts/patches/"  # the deployed AlpaSim patch files
BUILD_KEY = "code/scripts/lineage/_build.json"  # the deployed scripts' digest (stacks/build_info.py scripts_sha256)
GATE_OUT = ROOT / "build" / "flywheel-gate"  # a gate's two batches (REPORT= reads it)
GATE_WAIT_MIN = 7 * 24 * 60  # a gate runs two batches from this computer; each launch has its own billing guard
GATE_EXIT = {0: "GO", 3: "NO-GO", 6: "INCONCLUSIVE"}  # by the candidate batch's exit code
BATCH_PY = ROOT / "scripts" / "alpasim_batch.py"
contract = FW.contract  # (bin/lib/contract.sh)
# mine, review and cycle run on the operator's computer; the Outer loop's job sets its own (scripts/flywheel/outer.py)
RUNNER = {"launcher": "bin/flywheel.py", "backend": "local", "compute": {}}


@functools.cache
def pins():
    """stacks/pins.py, loaded on first use: it reads pins/, which the Outer loop's job (mine, cycle) does not ship."""
    return _load("pai_pins", "stacks/pins.py")


@functools.cache
def judge_check():
    """scripts/flywheel/judge_check.py, for the judge verbs and the approval of an agreement (see pins)."""
    return _load("pai_flywheel_judge_check", "scripts/flywheel/judge_check.py")


@functools.cache
def tag_rule():
    """(tag_schema.py, its schema): the search index's rule for generate's kept classes (see pins)."""
    T = _load("pai_tag_schema", "containers/search_tags/tag_schema.py")
    return T, T.load()


@functools.cache
def generator():
    """scripts/flywheel/generate.py, for generate (see pins)."""
    return _load("pai_flywheel_generate", "scripts/flywheel/generate.py")


@functools.cache
def dataset_version():
    """scripts/dataset_version.py, for export (see pins)."""
    return _load("pai_dataset_version", "scripts/dataset_version.py")


class Bucket(NamedTuple):
    """An artifacts bucket: its store and its name."""

    store: object
    name: str


class Store(RC.Boto3Store):
    """Boto3Store with the paged listing of an export and the reads of a plugin candidate's objects."""

    def keys(self, prefix: str, limit: int = 1000) -> list:
        out, kw = [], {"Bucket": self.bucket, "Prefix": prefix}
        while True:
            r, _ = self._call("list_objects_v2", **kw)
            out += [o["Key"] for o in r.get("Contents") or ()]
            if len(out) >= limit or not r.get("IsTruncated"):
                return out[:limit]
            kw["ContinuationToken"] = r["NextContinuationToken"]

    def head(self, key: str) -> dict | None:
        """{size, checksum, type, modified} of an object (HeadObject, ChecksumMode ENABLED); None when it is missing."""
        r, _ = self._call("head_object", missing_ok=True, Bucket=self.bucket, Key=key, ChecksumMode="ENABLED")
        if r is None:
            return None
        return {
            "size": r.get("ContentLength"),
            "checksum": r.get("ChecksumSHA256"),
            "type": r.get("ChecksumType"),
            "modified": r.get("LastModified"),
        }

    def download(self, key: str, path: Path, limit: int) -> None:
        """The object at key into path. Refused when it is not there or over limit bytes (a partial file stays)."""
        r, _ = self._call("get_object", missing_ok=True, Bucket=self.bucket, Key=key)
        if r is None:
            raise RC.Refused(f"s3://{self.bucket}/{key} is not there")
        n = 0
        with open(path, "wb") as f:
            for part in iter(lambda: r["Body"].read(1 << 20), b""):
                n += len(part)
                if n > limit:
                    raise RC.Refused(f"s3://{self.bucket}/{key}: larger than {limit >> 20} MiB")
                f.write(part)


def _json(store, key: str):
    got = store.get(key, limit=JSON_MAX)
    if got is None:
        return None
    try:
        return json.loads(got[0][: JSON_MAX + 1].decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None


def read_record(store, key: str) -> tuple:
    """(record, ETag) at key; (None, None) without one. Refused when it is not a registry record of its key."""
    got = store.get(key)
    if got is None:
        return None, None
    rec = RC._loads(got[0], key)
    errs = FW.record_errors(rec, key)
    if errs:
        raise RC.Refused(f"{key}: {'; '.join(errs)} (repair it by hand, or delete it and decide again)")
    return rec, got[1]


def deployed_pins(store) -> tuple:
    """({PIN_<name>: value} of the deployed pins.env, its PIN_SOURCE_SHA256); (None, None) without one."""
    got = store.get(FW.PINS_ENV_KEY, limit=JSON_MAX)
    if got is None:
        return None, None
    env = FW.pins_env(got[0].decode("utf-8", errors="replace"))
    return env, env.get("PIN_SOURCE_SHA256")


def evidence_of(store, bucket: str, ref: str) -> tuple:
    """({run, uri, verdict}, its run.json) of an evidence run of the artifacts bucket. Refused otherwise."""
    try:
        stage, run_id = L.parse_run_ref(ref)
    except ValueError as e:
        raise RC.Refused(f"EVIDENCE: {e}") from None
    if stage is None or L.stage_bucket(stage) != "artifacts":
        raise RC.Refused(f"EVIDENCE={ref[:80]!r}: name a run of the artifacts bucket as <stage>/<run-id>")
    folder = L.run_prefix(stage, run_id, "artifacts")
    record = _json(store, folder + "run.json")
    if not isinstance(record, dict) or record.get("run_id") != run_id:
        raise RC.Refused(f"EVIDENCE {stage}/{run_id}: no readable run.json at s3://{bucket}/{folder}")
    files = {"alpasim-batch": "gates.json", GATE: "gate.json", AGREEMENT: "agreement.json"}  # each one's verdict
    gates = _json(store, folder + files[stage]) if stage in files else None
    out = {
        "run": f"{stage}/{run_id}",
        "uri": f"s3://{bucket}/{folder}",
        "verdict": FW.evidence_verdict(stage, record, gates),
    }
    if stage == AGREEMENT:  # the judge version that the check scored (bind)
        g = gates if isinstance(gates, dict) else {}
        record = {**record, "agreement": {"judge": g.get("judge") if isinstance(g.get("judge"), dict) else {}}}
    if stage == GATE:  # what the gate judged (bind)
        g = gates if isinstance(gates, dict) else {}
        record = {
            **record,
            "gate": {
                **{k: g.get(k) for k in ("component", "version_key", "live_version_key")},
                "diff": (g.get("diff") if isinstance(g.get("diff"), dict) else {}).get("verdict"),
            },
        }
    return out, record


def _launch(store):
    """read(run_id) -> the run.json of an AlpaSim launch (registry.ran_harness)."""
    return lambda rid: _json(store, L.run_prefix("alpasim", rid, "artifacts") + "run.json")


def batch_version(store, comp: dict, evidence: dict, record: dict, deployed: dict | None) -> str | None:
    """The version of a pin component that an alpasim-batch evidence ran: its candidate's, else the deployed one when
    each launch recorded the deployed pins. "?" when unknown, so bind fails closed; None when not a batch of pins."""
    if comp["artefact"] or not comp["pins"] or not evidence["run"].startswith("alpasim-batch/"):
        return None
    h = record.get("harness") if isinstance(record.get("harness"), dict) else {}
    cid = h.get("candidate")
    if cid:
        doc = (
            _json(store, RC.stages().harness_doc_key(cid))
            if isinstance(cid, str) and L.RUN_ID_RE.fullmatch(cid)
            else None
        )
        if not isinstance(doc, dict) or not doc.get("component"):
            return "?"
        if doc["component"] == comp["name"]:
            return doc["version_key"] if FW.is_key(doc.get("version_key")) else "?"
    if not FW.ran_harness(record, {"pins_sha256": (deployed or {}).get("PIN_SOURCE_SHA256")}, _launch(store)):
        return "?"
    return live_key(comp, deployed) or "?"  # no candidate of comp, on the deployed pins: the deployed version ran


def bind(
    comp: dict, evidence: dict, record: dict, key: str | None = None, ran: str | None = None, live: str | None = None
) -> dict:
    """The evidence, with "other" when a PASS or GO does not gate this version against the live one, so that its
    approval needs an override (registry.decide). For the rollout judge, any PASS or GO but its agreement check
    measured the Policy. pai ui's Decision panel refuses a gate against another live version, or with runs that are
    not comparable, outright."""
    if comp.get("artefact") == "external_run" and evidence["verdict"] in FW.PASSING:
        return {**evidence, "other": "no verdict of this repository on an external run (its result.json is the tool's)"}
    agreement = record.get("agreement")
    if agreement is None and comp.get("contract") and evidence["verdict"] in FW.PASSING:
        return {
            **evidence,
            "other": f"evidence that is not the judge's agreement check with people ({AGREEMENT}/<run-id>)",
        }
    if agreement is not None:
        if evidence["verdict"] not in FW.PASSING:
            return evidence
        jc = judge_check()
        ran_key = (
            jc.judge_version(SPEC, agreement["judge"])
            if comp.get("contract") and comp["pins"] == [jc.CORE.load_contract()["model_pin"]]
            else None
        )
        if ran_key is None or ran_key != key:
            return {
                **evidence,
                "other": "an agreement check of another judge version (its model revision and "
                "contract), or of a component that is not the rollout judge",
            }
        return evidence
    gate = record.get("gate")
    if gate is not None:  # gate refuses another library
        if evidence["verdict"] not in FW.PASSING:
            return evidence
        if (gate.get("component"), gate.get("version_key")) != (comp["name"], key):
            return {**evidence, "other": "a gate of another component version"}
        if gate.get("live_version_key") != live:
            return {**evidence, "other": "a gate against another live version than the deployed one (gate it again)"}
        if gate.get("diff") == "not comparable":
            return {**evidence, "other": "a gate whose runs are not comparable"}
        return evidence
    if evidence["verdict"] not in FW.PASSING:
        return evidence
    if ran is not None and ran != key:
        if comp["artefact"] == "driver_plugin":
            other = "evidence that did not run every value of this version (its driver and the sha256 of its objects)"
        elif comp["artefact"]:
            other = "evidence that did not evaluate this version (the record's AlpaGym run and its driver/ digest)"
        else:
            other = "a batch of another component version (its harness candidate's, or the deployed one)"
        return {**evidence, "other": other}
    lib = comp.get("library_file")
    if not lib:
        return evidence
    if (record.get("params") or {}).get("library_sha256") == SPEC.sha256_file(lib):
        return evidence
    return {**evidence, "other": f"a batch of another file than the library {Path(lib).name}"}


# value of a driver_plugin version -> its run.json input name (scripts/driver_plugin.sh)
PLUGIN_INPUTS = {
    "driver_plugin": "driver_plugin",
    "driver_weights": "driver_weights",
    "driver_data": "driver_data",
    "requirements": "driver_plugin_requirements",
}


def plugin_ran(values: dict, record, renderer: str = "nurec") -> str | None:
    """Why one AlpaSim launch's run.json did not run the driver_plugin version of values; None when it did. A
    world-model launch is no Policy evidence (docs/design/generative-simulation.md D34)."""
    if not isinstance(record, dict) or record.get("stage") != "alpasim":
        return "no run.json of an alpasim launch"
    params = record.get("params") if isinstance(record.get("params"), dict) else {}
    if params.get("driver") != values["driver"]:
        return f"param driver {str(params.get('driver'))[:64]!r}, not {values['driver']}"
    if (params.get("renderer") or "nurec") != renderer:
        return (
            f"param renderer {str(params.get('renderer'))[:40]!r}, not {renderer}: a world-model run is no Policy "
            "evidence (library scenarios render with NuRec): give a NuRec alpasim run or the library batch of this "
            "version"
        )
    got: dict = {}
    for e in record.get("inputs") or []:
        if isinstance(e, dict) and e.get("name") in PLUGIN_INPUTS.values():
            got.setdefault(e["name"], []).append(e.get("sha256"))
    for value, name in PLUGIN_INPUTS.items():
        want = values[value]
        if got.get(name, []) != ([want] if want else []):
            return f"input {name}" + (f" with sha256 {want[:12]}" if want else ", which the version names null")
    return None


def plugin_evidence(values: dict, record: dict, read) -> str | None:
    """Why the evidence did not run the driver_plugin version of values; None when it did. A batch needs a launch of a
    candidate of that version, each checked by plugin_ran. read(stage, run_id, file): a run file's JSON or None."""
    stage = record.get("stage")
    if stage == "alpasim":
        return plugin_ran(values, record)
    if stage != "alpasim-batch":
        return f"a {str(stage)[:40]} run: the evidence of a plugin version is an alpasim or alpasim-batch run"
    key, launches, docs = SPEC.version_key(values), {}, {}
    for r in record.get("results") or []:
        label = r.get("driver") if isinstance(r, dict) else None
        cid = MINING.AL.candidate_of(label) if isinstance(label, str) else ""
        if not (L.RUN_ID_RE.fullmatch(cid) and MINING.AL.driver_parts(label)[0] == values["driver"]):
            continue
        if cid not in docs:  # one read per candidate, not per scenario
            docs[cid] = read(CANDIDATE, cid, "candidate.json")
        if isinstance(docs[cid], dict) and docs[cid].get("version_key") == key:
            for x in r.get("runs") or []:
                if isinstance(x, str):  # the scenario's renderer (both sides run it)
                    launches.setdefault(x, str(r.get("renderer") or "nurec"))
    if not launches:
        return f"no launch of a driver {values['driver']}@candidate:<run-id> of this version"
    for rid, renderer in launches.items():
        got = read("alpasim", rid, "run.json") if L.RUN_ID_RE.fullmatch(rid) else None
        # a run.json that names another run reads as none (alpasim_batch.fetch_record)
        why = plugin_ran(values, got if isinstance(got, dict) and got.get("run_id") == rid else None, renderer)
        if why:
            return f"launch alpasim/{rid[:40]}: {why}"
    return None


def artefact_version(comp: dict, value: str, record: dict, read=None) -> tuple:
    """(key, values_ref) of an artefact version: the AlpaGym run of VERSION with its driver/ digest from the evidence,
    or the candidate run of a driver_plugin whose values the evidence ran. Refused otherwise."""
    if comp["artefact"] == "driver_plugin":
        try:
            _, cid = L.parse_run_ref(value, CANDIDATE)
        except ValueError as e:
            raise RC.Refused(
                f"VERSION: a version key (64 hex) or the candidate run of the plugin ({CANDIDATE}/<run-id>; {e})"
            ) from None
        doc = read(CANDIDATE, cid, "candidate.json") if read else None
        try:
            plugin = doc.get("plugin") if isinstance(doc, dict) else None
            values = SPEC.plugin_values(plugin) if isinstance(plugin, dict) else None
        except SPEC.SpecError:
            values = None
        if (
            values is None
            or (doc.get("component"), doc.get("artefact")) != (comp["name"], "driver_plugin")
            or doc.get("version_key") != SPEC.version_key(values)
        ):
            raise RC.Refused(
                f"{CANDIDATE}/{cid}: no candidate.json of a driver plugin of {comp['name']} whose values give its "
                f"version key ({CLI} flywheel candidate create {comp['name']} --driver-plugin …)"
            )
        why = plugin_evidence(values, record, read)
        if why:
            raise RC.Refused(f"the evidence did not run every value of {CANDIDATE}/{cid}: {why}")
        return doc["version_key"], {"from": "candidate", "run": f"{CANDIDATE}/{cid}"}
    if comp["artefact"] == "external_run":
        return external_version(comp, value, read)
    try:
        _, gym = L.parse_run_ref(value, "alpagym")
    except ValueError as e:
        raise RC.Refused(
            f"VERSION: a version key (64 hex) or the AlpaGym run that the evidence evaluated ({e})"
        ) from None
    entry = next(
        (e for e in record.get("inputs") or [] if isinstance(e, dict) and e.get("name") == f"alpagym_driver:{gym}"),
        None,
    )
    if entry is None:
        raise RC.Refused(
            f"the evidence did not evaluate alpagym/{gym} (its run.json has no alpagym_driver:{gym} input)"
        )
    (_, digest), ok = RM._input_row(entry)
    if not ok:
        raise RC.Refused(f"the evidence's listing of alpagym/{gym} driver/ is not resolved: no version digest")
    values = SPEC.artefact_values(comp, gym, digest)
    return SPEC.version_key(values), {"run": f"alpagym/{gym}", "digest": digest}


def external_version(comp: dict, value: str, read=None) -> tuple:
    """(key, values_ref) of an external_run version: the stage run of VERSION and the digest of its run.json's models.
    Refused for a model without a pinned revision (an equal value could hide a change)."""
    try:
        _, rid = L.parse_run_ref(value, comp["stage"])
    except ValueError as e:
        raise RC.Refused(
            f"VERSION: a version key (64 hex) or a run of {comp['stage']} ({comp['stage']}/<run-id>; {e})"
        ) from None
    doc = read(comp["stage"], rid, "run.json") if read else None
    if not isinstance(doc, dict) or doc.get("run_id") != rid:
        raise RC.Refused(f"{comp['stage']}/{rid}: no readable run.json of that run")
    rows = [RM._model_row(x) for x in RM._dicts(doc.get("models"))]
    if not rows or not all(ok for _, ok in rows):
        raise RC.Refused(f"{comp['stage']}/{rid}: its run.json records no model, or one without a pinned revision")
    digest = SPEC.external_digest([r for r, _ in rows])
    return SPEC.version_key(SPEC.artefact_values(comp, rid, digest)), {
        "run": f"{comp['stage']}/{rid}",
        "digest": digest,
    }


def artefact_ran(comp: dict, rec: dict, record: dict, read=None) -> str:
    """The artefact version that the evidence evaluated for the run of a record's values_ref; "?" otherwise, so bind
    fails closed."""
    ref = rec.get("values_ref") if isinstance(rec.get("values_ref"), dict) else {}
    run = ref.get("run")
    try:
        return artefact_version(comp, run, record, read)[0] if isinstance(run, str) else "?"
    except RC.Refused:
        return "?"


def live_key(comp: dict, deployed: dict | None) -> str | None:
    """The version key of a pin component in the deployed pins.env; None when it cannot be read."""
    values = SPEC.pin_values(comp, deployed) if deployed is not None and comp["pins"] else None
    return SPEC.version_key(values) if values else None


def _write(store, key: str, rec: dict, etag: str | None) -> None:
    if etag is None:
        RC._put(store, key, rec, if_none_match=True)
    else:
        RC._put(store, key, rec, if_match=etag)


def init(spec: dict, here: Bucket, reg: Bucket, dry: bool) -> int:
    deployed, sha = deployed_pins(here.store)
    if deployed is None:
        raise RC.Refused(
            f"s3://{here.name}/{FW.PINS_ENV_KEY} is not there: deploy {BASE} first ({CLI} infra deploy {BASE})"
        )
    todo = []  # check every component first: a refusal writes nothing
    for c in spec["components"]:
        if c["artefact"]:
            print(
                f"skip {c['name']}: an artefact ({c['artefact']}) has no deployed version; approve a run of it with "
                "evidence"
            )
            continue
        k = live_key(c, deployed)
        if k is None:
            raise RC.Refused(f"{c['name']}: a pin of it is not in the deployed pins.env: deploy {BASE} first")
        key = L.registry_key(c["name"], k)
        rec, _ = read_record(reg.store, key)
        if rec is not None:
            print(f"keep {c['name']} {k[:12]}: {rec['state']} already")
            continue
        todo.append((c, k, key))
    at, made = FW.now(), 0
    for c, k, key in todo:
        new = FW.decide(
            FW.new_record(c, k, {"pins_sha256": sha, "from": "deployed"}, spec),
            "approved",
            evidence=[],
            at=at,
            note=FW.INIT_NOTE,
            init=True,
        )
        if dry:
            print(
                f"[dry-run] would write {c['name']} {k[:12]}: approved ({FW.INIT_NOTE}) to s3://{reg.name}/{key} "
                "(If-None-Match)"
            )
            made += 1
            continue
        try:
            _write(reg.store, key, new, None)
        except (RC.PreconditionFailed, RC.Conflict):
            print(f"keep {c['name']} {k[:12]}: written meanwhile")
            continue
        print(f"{c['name']} {k[:12]}: approved ({FW.INIT_NOTE})")
        made += 1
    print(
        ("[dry-run] " if dry else "") + f"{made} record(s){' to write' if dry else ' written'}; "
        f"next: {CLI} flywheel registry list"
    )
    return 0


def decision(verb: str, spec: dict, here: Bucket, reg: Bucket, environ, dry: bool) -> int:
    new = "approved" if verb == "approve" else "rejected"
    comp = SPEC.component(spec, environ.get("COMPONENT", ""))
    value = environ.get("VERSION", "")
    # the CLI sends every key, an empty one when not given
    note, override, retry = (FW.text(n, environ.get(n.upper()) or None) for n in ("note", "override", "retry"))
    if verb == "reject" and override:
        raise RC.Refused("--override is only for an approval")
    evidence, record = evidence_of(here.store, here.name, environ.get("EVIDENCE", ""))
    params = record.get("params") if isinstance(record.get("params"), dict) else {}
    if verb == "approve" and evidence["run"].startswith("alpasim-batch/") and params.get("split_set") == "train":
        # a driver may train on the scenes of a train library: never held-out evidence
        raise RC.Refused(
            f"EVIDENCE {evidence['run']}: a batch of a train library is never the evidence of an approval, also "
            "with --override: name a batch of a validation or gold library"
        )
    deployed, sha = deployed_pins(here.store)

    def read(stage: str, run_id: str, name: str):
        # a candidate run is in the home GPU region, with the registry; the evidence's launches are in --region's
        return _json(reg.store if stage == CANDIDATE else here.store, L.run_prefix(stage, run_id, "artifacts") + name)

    if FW.is_key(value):
        k, values_ref = value, None
    elif comp["artefact"]:
        k, values_ref = artefact_version(comp, value, record, read)
    else:
        raise RC.Refused(f"VERSION={value[:80]!r}: a version key (64 hex: {CLI} flywheel registry show {comp['name']})")
    key = L.registry_key(comp["name"], k)
    rec, etag = read_record(reg.store, key)
    ran = batch_version(here.store, comp, evidence, record, deployed)
    if comp["artefact"] and values_ref is None and rec is not None:
        # the evidence must have run the record's AlpaGym run or plugin candidate
        ran = artefact_ran(comp, rec, record, read)
    if verb == "approve" and comp["artefact"] == "external_run" and ran not in (None, k):
        # no verdict here, so an override would hide this; a reject of that key stays possible
        raise RC.Refused(
            f"{comp['name']} {k[:12]}: {rec['values_ref'].get('run')} records other models than the record's (it "
            "trained on since), or its run.json does not read: approve it by its run, a version of its own"
        )
    evidence = bind(comp, evidence, record, k, ran, live_key(comp, deployed))
    if rec is None:
        if values_ref is None and comp["artefact"]:
            raise RC.Refused(
                f"{comp['name']} {k[:12]}: not in the registry: name the "
                + (
                    f"candidate run of the plugin ({CANDIDATE}/<run-id>)"
                    if comp["artefact"] == "driver_plugin"
                    else f"run of {comp['stage']} ({comp['stage']}/<run-id>)"
                    if comp["artefact"] == "external_run"
                    else "AlpaGym run that the evidence evaluated (alpagym/<run-id>)"
                )
            )
        if values_ref is None and live_key(comp, deployed) != k:
            raise RC.Refused(
                f"{comp['name']} {k[:12]}: not in the registry, and not the deployed version of its pins "
                f"(s3://{here.name}/{FW.PINS_ENV_KEY}): a version that is not deployed gets its record "
                f"from a harness candidate ({CLI} flywheel candidate create {comp['name']}), then its gate"
            )
        rec = FW.new_record(comp, k, values_ref or {"pins_sha256": sha, "from": "deployed"}, spec)
    old = rec["state"]
    # a plugin's code can change the metrics of its own run: its evidence says so
    graded = "plugin" if comp["artefact"] == "driver_plugin" else None
    got = FW.decide(
        rec, new, evidence=[evidence], at=FW.now(), note=note, override=override, retry=retry, graded_by=graded
    )
    what = (
        f"{comp['name']} {k[:12]}: {old or 'no record'} -> {new}; evidence {evidence['run']} "
        f"({evidence['verdict'] or 'no verdict'}{', ' + evidence['other'] if evidence.get('other') else ''})"
        + (f"; graded_by: {graded}" if graded else "")
        + (f"; override: {override}" if override else "")
        + (f"; retry: {retry}" if retry else "")
    )
    if dry:
        print(f"[dry-run] {what}")
        print(
            f"[dry-run] would write s3://{reg.name}/{key} ({'If-Match ' + etag if etag else 'If-None-Match'}); "
            "nothing was written"
        )
        return 0
    try:
        _write(reg.store, key, got, etag)
    except (RC.PreconditionFailed, RC.Conflict):
        print(
            f"ERROR: {key} changed since it was read: run the plan again ({CLI} flywheel registry show "
            f"{comp['name']} {k})",
            file=sys.stderr,
        )
        return 1
    print(what)
    if new == "approved" and comp["pins"] and live_key(comp, deployed) != k:
        # the deploy is the swap: only now, after the gate and the approval
        print(
            f"next: land the pin change in pins/ (the commit that made the candidate) in the branch that you deploy, "
            f"then {CLI} infra deploy {BASE} (the plan), then {CLI} flywheel registry check"
        )
    else:
        print(f"next: {CLI} flywheel registry check")
    return 0


class Unsaved(Exception):
    """A write after the run ID was allocated failed (exit 1)."""


def _doc(store, key: str, what: str, missing_ok: bool = False) -> tuple:
    """(JSON document, its bytes) at key; (None, None) when missing and missing_ok. Refused otherwise."""
    got = store.get(key, limit=SOURCE_MAX)
    if got is None and missing_ok:
        return None, None
    if got is None:
        raise RC.Refused(f"no {what} at {key}")
    if len(got[0]) > SOURCE_MAX:
        raise RC.Refused(f"{key}: larger than {SOURCE_MAX >> 20} MiB")
    try:
        return json.loads(got[0].decode("utf-8")), got[0]
    except (UnicodeDecodeError, ValueError):
        raise RC.Refused(f"{key}: not JSON") from None


def _sha(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def mine_source(here: Bucket, ref: str) -> tuple:
    """(source, launches, split) of SOURCE, an alpasim-batch or alpasim run. A batch with a split needs the split.csv
    of its recorded seal."""
    try:
        stage, run_id = L.parse_run_ref(ref)
    except ValueError as e:
        raise RC.Refused(f"SOURCE: {e}") from None
    if stage not in MINING.SOURCES:
        raise RC.Refused(f"SOURCE={ref[:80]!r}: an alpasim-batch or alpasim run as <stage>/<run-id>")
    folder = L.run_prefix(stage, run_id, "artifacts")
    record = _json(here.store, folder + "run.json")
    if not isinstance(record, dict) or record.get("stage") != stage or record.get("run_id") != run_id:
        raise RC.Refused(f"{stage}/{run_id}: no run.json of that run at s3://{here.name}/{folder}")
    params = record.get("params") if isinstance(record.get("params"), dict) else {}
    split, facts_in = None, {}
    if stage == "alpasim-batch":
        name = "runs.json"
        results, body = _doc(here.store, folder + name, "runs.json of the batch")
        odd = {
            sc["key"].rpartition("/")[2]: sc.get("odd")
            for sc in record.get("scenarios") or []
            if isinstance(sc, dict) and isinstance(sc.get("key"), str)
        }
        launches = MINING.batch_launches(results, odd)
        if params.get("split_seal"):
            got = here.store.get(folder + "split.csv", limit=SOURCE_MAX)
            if got is None or len(got[0]) > SOURCE_MAX:
                raise RC.Refused(f"{stage}/{run_id}: no readable split.csv in its folder (its library has a split)")
            split = MINING.AL.load_split(Path("split.csv"), got[0])
            if split["seals"].get(params.get("split_set")) != params["split_seal"]:
                raise RC.Refused(f"{stage}/{run_id}: its split.csv does not give the seal that its run.json records")
    else:
        name = "aggregate/results-summary.json"
        summary, body = _doc(here.store, folder + name, "results-summary.json of the run")
        # without the GPU host's rollout-facts.json, a failure names its video but no time
        try:
            facts, got = _doc(here.store, folder + MINING.RF.FILE, MINING.RF.FILE, missing_ok=True)
        except RC.Refused as e:
            print(f"WARNING: {e}: no event times", file=sys.stderr)
            facts, got = None, None
        if got is not None:
            facts_in = {"facts": {"uri": f"s3://{here.name}/{folder}{MINING.RF.FILE}", "sha256": _sha(got)}}
        launches = MINING.run_launches(record, summary, f"s3://{here.name}/{folder}", MINING.RF.check(facts))
    library = (
        {k: params.get(k) for k in ("library", "library_version", "library_sha256")} if params.get("library") else None
    )
    return (
        {
            "run": f"{stage}/{run_id}",
            "uri": f"s3://{here.name}/{folder}{name}",
            "sha256": _sha(body),
            "library": library,
            **facts_in,
        },
        launches,
        split,
    )


def _reader(store):
    """read(run_id) -> a nurec run's run.json, cached (seal() and training_problems ask twice)."""
    seen: dict = {}

    def read(rid: str):
        if rid not in seen:
            try:
                key = L.run_prefix("nurec", rid, "artifacts") + "run.json"
            except ValueError:
                seen[rid] = None
            else:
                seen[rid] = _json(store, key)
        return seen[rid]

    return read


def fill_uuids(store, doc: dict) -> None:
    """The artifact uuid of each NVIDIA scene without one, from its first failure's launch (what loaded)."""
    for s in doc["scenes"]:
        launch = next((f["launch"] for f in s["failures"] if f["launch"]), None)
        if s["uuid"] or launch is None or not MINING.CLIPGT.fullmatch(s["key"]):
            continue
        rec = _json(store, L.run_prefix("alpasim", launch.split("/", 1)[1], "artifacts") + "run.json")
        s["uuid"] = MINING.scene_uuid(rec, s["key"])


def register_params(scenes: list) -> dict:
    """NUREC_RUN and DRIVE of a mine or review run's scenes, for its register record: pai data erase must find the run
    by the drive or the NuRec run."""
    nurec = sorted({s["key"].removeprefix("nurec:") for s in scenes if str(s.get("key")).startswith("nurec:")})
    drives = sorted({d for s in scenes for d in s.get("drives") or [] if isinstance(d, str)})
    return {k: " ".join(v) for k, v in (("NUREC_RUN", nurec), ("DRIVE", drives)) if v}


def save_run(
    stage: str,
    command: str,
    here: Bucket,
    lake: Bucket,
    region: str,
    name: str,
    doc: dict,
    records: list,
    params: dict,
    *,
    prepare=None,
    wait_min: int = WAIT_MIN,
) -> str:
    """A run on the operator's computer that writes <name> once, then run.json; its run ID. prepare(run ID) does the
    work and returns {"doc", "records", "exit_code"}. Unsaved when a write after the allocation fails."""
    sha, dirty = RC._code()
    got = RC.allocate(
        lake.store,
        stage=stage,
        job=stage,
        region=region,
        launcher=RUNNER["launcher"],
        command=command,
        backend=RUNNER["backend"],
        wait_min=wait_min,
        max_skew_s=RC.stages().CLOCK_SKEW_S,
        params=params,
        code_sha=sha,
        dirty=dirty,
    )
    rid, rec, started, work = got.run_id, None, FW.now(), None
    folder = L.run_prefix(stage, rid, "artifacts")
    uri = f"s3://{here.name}/{folder}"
    try:
        rec, _ = RC.claim(lake.store, stage, rid, compute=dict(RUNNER["compute"]))
        # Before the work: a gate's batches echo their launches' RUN_ID= lines, and a caller takes the first
        print(f"RUN_ID={rid}", flush=True)
        print(f"RUN_URI={uri}", flush=True)
        if prepare is not None:
            try:
                work = prepare(rid)
            except BaseException:  # a batch that failed, or Ctrl-C: the run ends failed
                RC.conclude(lake.store, stage, rid, attempt=rec["attempt"], succeeded=False)
                raise
            doc, records = {**doc, **work.get("doc", {})}, [*records, *work.get("records", [])]
        ids = {"run_id": rid, **({"cycle_id": rid} if "cycle_id" in doc else {})}
        body = (json.dumps({**doc, **ids}, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            here.store.put(folder + name, body, if_none_match=True)
        except RC.CatalogError:
            RC.conclude(lake.store, stage, rid, attempt=rec["attempt"], succeeded=False)
            raise
        m = RM.build(
            [*records, ["output", uri + name, name.split(".")[0]]],
            stage=stage,
            run_id=rid,
            run_uri=uri,
            started=started,
            exit_code=int((work or {}).get("exit_code") or 0),
            status=None,
            build_info={"git_sha": sha, "git_dirty": dirty},
            resolve=False,
        )
        RC.finish(lake.store, here.store, stage, rid, attempt=rec["attempt"], run_json=m)
    except (RC.CatalogError, ValueError) as e:
        # an allocated run that no claim took shows as overdue
        stays = (
            f"; the run {stage}/{rid} stays allocated: {CLI} runs cancel {stage}/{rid} ends it" if rec is None else ""
        )
        raise Unsaved(f"{str(e)[:300]}{stays}") from None
    return rid


def _plan_end(stage: str, name: str, here: Bucket, lake: Bucket) -> None:
    RC.check_clock(lake.store, RC.stages().CLOCK_SKEW_S)
    print(
        f"[dry-run] then: a run ID from scripts/run_catalog.py allocate (the clock check, then the register record in "
        f"s3://{lake.name}/catalog/runs/), s3://{here.name}/runs/stage={stage}/dt=<dt>/run_id=<run-id>/{name}, "
        "run.json and the final status record (nothing was written)"
    )


def mine(here: Bucket, lake: Bucket, region: str, environ, dry: bool) -> int:
    mine_run(here, lake, region, environ, dry)
    return 0


def mine_run(here: Bucket, lake: Bucket, region: str, environ, dry: bool) -> tuple | None:
    """(run ID, failure set) once saved; None for the plan (scripts/flywheel/outer.py takes both)."""
    rules = MINING.load_rules(environ["RULES"]) if environ.get("RULES") else MINING.default_rules()
    source, launches, split = mine_source(here, environ.get("SOURCE", ""))
    doc = MINING.mine(launches, rules)
    MINING.seal(doc, split, _reader(here.store))
    fill_uuids(here.store, doc)
    print(f"mine {source['run']}")
    for line in MINING.lines(doc):
        print(("[dry-run] " if dry else "") + line)
    if dry:
        _plan_end(MINE, "failures.json", here, lake)
        return None
    out = {"v": MINING.FAILURES_V, "source": source, "contract": MINING.CONTRACT["version"], **doc}
    records = [
        ["input", source["uri"], "mine_source", f"sha256:{source['sha256']}"],
        *(
            [["input", source["facts"]["uri"], "rollout_facts", f"sha256:{source['facts']['sha256']}"]]
            if source.get("facts")
            else []
        ),
        ["param", "source", source["run"]],
        ["param", "rules", rules["source"]],
        ["param", "rules_sha256", rules["sha256"] or ""],
        ["param", "metric_contract", str(MINING.CONTRACT["version"])],
    ]
    rid = save_run(
        MINE, "flywheel mine", here, lake, region, "failures.json", out, records, register_params(doc["scenes"])
    )
    if doc["scenes"]:
        print(
            f"next: {CLI} flywheel review {MINE}/{rid} --keep SCENE --drop SCENE:REASON (the plan; reasons "
            f"{', '.join(MINING.REASONS)}) | {CLI} flywheel library new --mine-run {MINE}/{rid} --split SPLIT.csv"
        )
    return rid, doc


def review(here: Bucket, lake: Bucket, region: str, environ, dry: bool) -> int:
    try:
        _, mid = L.parse_run_ref(environ.get("MINE_RUN", ""), MINE)
    except ValueError as e:
        raise RC.Refused(f"MINE_RUN: {e}") from None
    key = L.run_prefix(MINE, mid, "artifacts") + "failures.json"
    failures, body = _doc(here.store, key, "failures.json of the mine run")
    MINING.check_failures(failures)
    drop = [MINING.drop_word(w) for w in environ.get("DROP", "").split()]
    path, labels = environ.get("LABELS_FILE") or "", []
    if path:
        try:
            labels = MINING.label_file(Path(path).read_bytes())
        except OSError as e:
            raise RC.Refused(f"--labels {path}: {e.strerror or e}") from None
    note = MINING.note_text(environ.get("NOTE"))
    doc = MINING.review(failures, environ.get("KEEP", "").split(), drop, note, labels)
    print(f"review {MINE}/{mid}")
    for line in MINING.review_lines(doc):
        print(("[dry-run] " if dry else "") + line)
    if dry:
        _plan_end(REVIEW, "review.json", here, lake)
        return 0
    out = {"v": MINING.REVIEW_V, "mine_run": f"{MINE}/{mid}", "failures_sha256": _sha(body), **doc}
    records = [
        ["input", f"s3://{here.name}/{key}", "failures", f"sha256:{_sha(body)}"],
        ["param", "mine_run", f"{MINE}/{mid}"],
        ["param", "labels", str(len(doc["labels"]))],
    ]
    save_run(
        REVIEW, "flywheel review", here, lake, region, "review.json", out, records, register_params(failures["scenes"])
    )
    if not doc["complete"]:
        print(
            f"next: decide the undecided scenes in another review, with every decision and label: {CLI} flywheel "
            f"review {MINE}/{mid} --keep SCENE --drop SCENE:REASON [--labels FILE]"
        )
    return 0


# --- generate: Transfer jobs from the kept failures of a review ------------------------------------------------------
PIPELINE_RUN = ROOT / "bin" / "pipeline-run.sh"
GENERATE_KEYS = ("REVIEW_RUN", "PRESET", "NCORE_SECONDS", "DRY_RUN")  # never a job's
# Step Functions returns after the start (direct EC2 follows its instance). No reservation: it would serve only the
# first of the jobs, which start without waiting
JOB_LAUNCH = {"ORCH": "1", "WAIT": "0", "RESERVATION": "none"}
JOB_TIMEOUT_S = 600  # one job's dry run or start


def transfer_stage(env: dict) -> tuple:
    """(exit code, {run_id, run_uri, arn}, last line) of one bin/pipeline-run.sh stage transfer with env."""
    try:
        # nosemgrep: dangerous-subprocess-use-audit - this checkout's launcher under /bin/bash, an argv list, no shell
        p = subprocess.run(
            ["/bin/bash", str(PIPELINE_RUN), "stage", "transfer"],
            env=env,
            cwd=ROOT,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=JOB_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, {}, type(e).__name__
    seen = {}
    for line in p.stdout.splitlines():
        for k, pre in (("run_id", "RUN_ID="), ("run_uri", "RUN_URI="), ("arn", "started: ")):
            if line.startswith(pre):
                seen[k] = line[len(pre) :].strip()
    last = [x for x in (p.stderr if p.returncode else p.stdout).splitlines() if x.strip()]
    return p.returncode, seen, MINING._CTRL.sub(" ", last[-1])[:200] if last else ""


def start_offset(store, launch, seen: dict) -> int | None:
    """START_OFFSET_US of an AlpaSim launch from its run.json; None when it records none."""
    if launch not in seen:
        rid = launch.split("/", 1)[1] if isinstance(launch, str) and launch.startswith("alpasim/") else ""
        rec = (
            _json(store, L.run_prefix("alpasim", rid, "artifacts") + "run.json") if L.RUN_ID_RE.fullmatch(rid) else None
        )
        v = str(
            ((rec or {}).get("params") if isinstance((rec or {}).get("params"), dict) else {}).get("start_offset_us")
            or ""
        )
        seen[launch] = int(v) if v.isdigit() else None
    return seen[launch]


def walk_read(here: Bucket, lake: Bucket):
    """read(stage, run ID) -> (register record, run.json) for sources.py ancestors; None for the restricted bucket."""

    def read(stage: str, rid: str):
        b = L.stage_bucket(stage)
        if b == "restricted":
            return None
        where = here if b == "artifacts" else lake
        return (
            _json(lake.store, L.register_key(rid)),
            _json(where.store, L.run_prefix(stage, rid, b) + "run.json") if b else None,
        )

    return read


def window_classes(lake: Bucket, drive, camera: str, offset: float, start: int, secs: int) -> list:
    """The class words of the counted tags of the clips that a window covers at the camera (layout.tags_count)."""
    G, words = generator(), []
    for k in G.clip_numbers(offset, start, secs):
        try:
            key = L.clip_dir(drive[0], drive[1], k) + f"{camera}.tags.json"
        except ValueError:
            return []
        doc = _json(lake.store, key)
        clips = doc.get("clips") if isinstance(doc, dict) and isinstance(doc.get("clips"), dict) else {}
        entry = clips.get(f"{camera}.mp4")
        if not isinstance(entry, dict) or not isinstance(entry.get("tags"), dict):
            continue
        caption = L.caption_text(_json(lake.store, key[: -len("tags.json")] + "captions.json"), f"{camera}.mp4")
        if not L.tags_count(entry, caption is not None):
            continue
        T, schema = tag_rule()
        words += G.tag_classes(T.read(schema, entry["tags"]))
    return list(dict.fromkeys(words))


def generate_jobs(
    here: Bucket, lake: Bucket, failures: dict, kept: list, secs: int, names: list, labels: dict | None = None
) -> tuple:
    """(jobs, refused, kept scenes with their drives) of a failure set's kept scenes, with the review's labels."""
    G, labels = generator(), labels or {}
    by = {s["key"]: s for s in failures["scenes"]}
    found, refused, offsets, scenes = [], [], {}, []
    for key in kept:
        s = by.get(key)
        rid = key.removeprefix("nurec:") if key.startswith("nurec:") else ""
        rec = (
            _json(here.store, L.run_prefix("nurec", rid, "artifacts") + "run.json")
            if L.RUN_ID_RE.fullmatch(rid)
            else None
        )
        src, camera, why = G.scene_source(key, rec) if s else (None, None, "not a scene of the failure set")
        if why:
            refused.append({"scene": key, "why": why})
            continue
        fails = G.reviewed(s.get("failures") or [], key, labels)
        if not fails and s.get("failures"):  # the words name no label outcome (R-CONF)
            refused.append({"scene": key, "why": "the review's labels leave no failure"})
            continue
        timed = [(f, G.event_s(f, start_offset(here.store, f.get("launch"), offsets) if rid else 0)) for f in fails]
        timed = [(f, t) for f, t in timed if t is not None]
        if not timed:
            why = f"{G.untimed(fails)}; a review label can give the event time ({CLI} flywheel review --labels FILE)"
            refused.append({"scene": key, "why": why})
            continue
        clip, copy, offset, span, drive = "clip_id" in src, G.ncore_copy(src), 0.0, None, None
        if clip:  # an imported PhysicalAI-AV clip: windows from the clip's start
            drive = (G.PHYSICALAI_AV, f"{G.PHYSICALAI_AV}-{src['clip_id']}")
        elif copy and copy[0] == here.name:
            offset, span = G.copy_window(_json(here.store, L.ncore_checks_key(*copy[1:])))
            drive = copy[1:3]
        # a dataset import's NCore copy of a PhysicalAI-AV clip is that 20 s clip (its checks.json has no window)
        bounded = clip or bool(copy and copy[1] == G.PHYSICALAI_AV)
        secret = (
            G.SRC.reason(G.SRC.ancestors("nurec", rid, walk_read(here, lake), doc=rec)) is not None if rid else True
        )  # an NVIDIA scene is PhysicalAI-AV data
        params = rec.get("params") if isinstance(rec, dict) and isinstance(rec.get("params"), dict) else {}
        scenes.append({"key": key, "drives": [*(s.get("drives") or []), *([drive[1]] if copy and drive else [])]})
        for f, t in sorted(timed, key=lambda x: x[1]):  # the earliest event of a group sets its window
            start, n = G.window(t, secs, span, bounded)
            j = next(
                (
                    x
                    for x in found
                    if x["scene"] == key and (x["start_s"] == start or G.joins(t, x["start_s"], x["seconds"]))
                ),
                None,
            )
            if j is None:
                j = {
                    "scene": key,
                    "source": src,
                    "camera": camera,
                    "event_s": t,
                    "start_s": start,
                    "seconds": n,
                    "time_base": "assumed" if G.CLIPGT.fullmatch(key) else "launch",
                    "confidential": secret,
                    "failures": [],
                    "_drive": drive,
                    "_offset": offset,
                    "_tracks": params.get("scene_tracks_by_class"),
                }
                found.append(j)
            j["failures"].append(
                {
                    "launch": f.get("launch"),
                    "rollout": f.get("rollout"),
                    "event_s": t,
                    "metrics": sorted(m for m in f.get("metrics") or {} if isinstance(m, str)),
                    **({"labelled": True} if f.get("labelled") is True else {}),
                }
            )
    if len(found) > G.MAX_JOBS:
        raise RC.Refused(
            f"{len(found)} jobs: generate starts at most {G.MAX_JOBS} (keep fewer scenes in the review, "
            "or give a longer --seconds: a job takes each event of its scene in the middle half of its "
            "window)"
        )
    if not found:
        raise RC.Refused("no job: " + "; ".join(f"{x['scene']}: {x['why']}" for x in refused[:3]))
    jobs = []
    for n, j in enumerate(sorted(found, key=lambda x: (x["scene"], x["start_s"])), 1):
        words = (
            window_classes(lake, j["_drive"], j["camera"] or G.CAMERA, j["_offset"], j["start_s"], j["seconds"])
            if j["_drive"]
            else []
        )
        frm = G.TAGS if words else None
        if not words:  # the tags name no class (car is no tag): the scene's tracks
            words = G.track_classes(j["_tracks"])
            frm = G.TRACKS if words else None
        job = {
            "n": n,
            **{k: v for k, v in j.items() if not k.startswith("_")},
            "keep_classes": G.keep(words),
            "classes_from": frm,
            "run": None,
            "started": False,
        }
        job["env"] = G.job_env(job, names)
        jobs.append(job)
    return jobs, refused, scenes


def generate(here: Bucket, lake: Bucket, region: str, environ, dry: bool) -> int:
    G = generator()
    names, secs = G.presets(environ.get("PRESET", "")), G.seconds(environ.get("NCORE_SECONDS"))
    try:
        _, rvid = L.parse_run_ref(environ.get("REVIEW_RUN", ""), REVIEW)
    except ValueError as e:
        raise RC.Refused(f"REVIEW_RUN: {e}") from None
    rv_key = L.run_prefix(REVIEW, rvid, "artifacts") + "review.json"
    rv, rv_body = _doc(here.store, rv_key, "review.json of the review run")
    try:
        _, mid = L.parse_run_ref(rv.get("mine_run") if isinstance(rv, dict) else "", MINE)
    except (TypeError, ValueError):
        raise RC.Refused(f"{REVIEW}/{rvid}: its review.json names no mine run") from None
    f_key = L.run_prefix(MINE, mid, "artifacts") + "failures.json"
    failures, f_body = _doc(here.store, f_key, "failures.json of the mine run")
    MINING.check_failures(failures)
    if rv.get("failures_sha256") != _sha(f_body):
        raise RC.Refused(f"{MINE}/{mid}: its failures.json is not the one that {REVIEW}/{rvid} reviewed")
    kept = [x["key"] for x in rv.get("kept") or [] if isinstance(x, dict) and isinstance(x.get("key"), str)]
    if not kept:
        raise RC.Refused(f"{REVIEW}/{rvid} kept no scene: nothing to make variants of")
    jobs, refused, scenes = generate_jobs(here, lake, failures, kept, secs, names, MINING.labels_of(rv))
    doc = {
        "v": G.GENERATE_V,
        "kind": GENERATE,
        "review_run": f"{REVIEW}/{rvid}",
        "mine_run": f"{MINE}/{mid}",
        "failures_sha256": _sha(f_body),
        "presets": names,
        "seconds": secs,
        "jobs": jobs,
        "refused": refused,
        "started": 0,
    }
    print(f"generate {REVIEW}/{rvid}")
    for line in G.lines(doc):
        print(("[dry-run] " if dry else "") + line)
    base = {k: v for k, v in environ.items() if k not in GENERATE_KEYS}

    def why(last: str) -> str:  # the launcher's words name the job's inputs
        return f": {last}" if last else ""

    if dry:
        bad = 0
        for j in jobs:
            code, _, last = transfer_stage({**base, **j["env"], **JOB_LAUNCH, "DRY_RUN": "1"})
            bad += code != 0
            print(
                f"[dry-run]   job {j['n']}: the launcher's dry run (launch transfer, Step Functions): "
                + ("ok" if code == 0 else f"refused (exit {code}){why(last)}")
            )
        if bad:
            print(f"ERROR: {bad} job(s) refused by their launcher's dry run (nothing was written)", file=sys.stderr)
            return 2
        _plan_end(GENERATE, "generate.json", here, lake)
        return 0

    def start(rid: str) -> dict:
        code = 0
        for j in jobs:
            got, seen, last = transfer_stage({**base, **j["env"], **JOB_LAUNCH, "RUN_TAG": f"{GENERATE}:{rid}"})
            if got != 0:
                left = sum(not x["started"] for x in jobs) - 1
                print(
                    f"ERROR: job {j['n']} did not start (exit {got}){why(last)}; {left} job(s) after it were not "
                    "started",
                    file=sys.stderr,
                )
                code = 1
                break
            j["started"] = True
            if L.RUN_ID_RE.fullmatch(seen.get("run_id", "")):
                j["run"] = f"transfer/{seen['run_id']}"
                print(f"  job {j['n']}: started {j['run']}")
            else:  # it started but declared no run ID: generate.json cannot name it
                print(
                    f"WARNING: job {j['n']} started without a RUN_ID= line: {CLI} runs list shows its run",
                    file=sys.stderr,
                )
        return {"doc": {"jobs": jobs, "started": sum(j["started"] for j in jobs)}, "exit_code": code}

    records = [
        ["input", f"s3://{here.name}/{rv_key}", "review", f"sha256:{_sha(rv_body)}"],
        ["input", f"s3://{here.name}/{f_key}", "failures", f"sha256:{_sha(f_body)}"],
        ["param", "review_run", f"{REVIEW}/{rvid}"],
        ["param", "presets", ",".join(names)],
        ["param", "ncore_seconds", str(secs)],
        ["param", "jobs", str(len(jobs))],
    ]
    rid = save_run(
        GENERATE,
        "flywheel generate",
        here,
        lake,
        region,
        "generate.json",
        doc,
        records,
        register_params(scenes),
        prepare=start,
    )
    own = any(j["started"] and "NCORE_OUT" in j["env"] for j in jobs)  # only a variant of operator data is synced
    print(
        "next: when the jobs end, "
        + (f"the variants of your own data: {CLI} data sync-ncore transfer/<run-id> (the plan); then " if own else "")
        + f"{CLI} flywheel cycle close … {GENERATE}/{rid} (the plan)"
    )
    return 1 if any(not j["started"] for j in jobs) else 0


def read_run(here: Bucket, lake: Bucket, ref: str) -> dict:
    """One run of a cycle: its cycle.FILES with their sha256. Refused for a missing required file or another run's
    run.json."""
    stage, rid = L.parse_run_ref(ref)
    where = lake if L.stage_bucket(stage) == "datalake" else here
    folder = L.run_prefix(stage, rid, L.stage_bucket(stage))
    files, shas = {}, {}
    for name, required in CY.FILES[stage]:
        files[name], body = _doc(where.store, folder + name, f"{name} of {stage}/{rid}", missing_ok=True)
        if body is None and required:
            raise RC.Refused(f"{stage}/{rid}: no {name} at s3://{where.name}/{folder} (has the run ended?)")
        if body is not None:
            shas[name] = _sha(body)
    rec = files.get("run.json")
    if rec is not None and not (isinstance(rec, dict) and rec.get("stage") == stage and rec.get("run_id") == rid):
        raise RC.Refused(f"{stage}/{rid}: its run.json is not that run's")
    return {
        "ref": f"{stage}/{rid}",
        "stage": stage,
        "run_id": rid,
        "uri": f"s3://{where.name}/{folder}",
        "files": files,
        "sha256": shas,
    }


def cycle(here: Bucket, lake: Bucket, region: str, environ, dry: bool) -> int:
    cycle_run(here, lake, region, environ, dry)
    return 0


def cycle_run(here: Bucket, lake: Bucket, region: str, environ, dry: bool) -> tuple | None:
    """(run ID, cycle.json) once saved; None for the plan (scripts/flywheel/outer.py takes both)."""
    refs = CY.check_refs(environ.get("CYCLE_RUNS", "").split())
    diff = CY.check_diff(environ.get("DIFF"))
    pipeline = environ.get("PIPELINE") or None
    if pipeline is not None and not L.RUN_ID_RE.fullmatch(pipeline):
        raise RC.Refused(f"PIPELINE={pipeline[:80]!r}: a pipeline ID (a ULID)")
    loop = environ.get("LOOP") or None  # outer: the scheduled Outer loop
    runs = [read_run(here, lake, ref) for ref in refs]
    for _ in range(3):  # a review's mine run, then its batch, then a gate's baseline: each a link of the one before
        more = CY.links(runs, loop)
        if not more:
            break
        runs += [{**read_run(here, lake, ref), "linked": True} for ref in more]  # never an evaluation batch
    doc = CY.build(runs, pipeline=pipeline, diff=diff, loop=loop)
    params = CY.register_params(doc)
    print("close " + " ".join(r["ref"] for r in runs))
    for line in CY.lines(doc):
        print(("[dry-run] " if dry else "") + line)
    if dry:
        _plan_end(CYCLE, "cycle.json", here, lake)
        return None
    e = CY.edges(doc)
    records = [
        ["input", r["uri"] + name, f"{r['stage']}:{name}", f"sha256:{sha}"]
        for r in runs
        for name, sha in r["sha256"].items()
    ]
    records += [
        ["param", "loop", doc["loop"]],
        ["param", "cycle_used", " ".join(e["used"])],
        ["param", "cycle_produced", " ".join(e["produced"])],
        ["param", "pipeline", pipeline or ""],
    ]
    rid = save_run(CYCLE, "flywheel cycle close", here, lake, region, "cycle.json", doc, records, params)
    print(
        f"next: {CLI} flywheel cycle list | {CLI} flywheel export selector|generator|verifier --since "
        f"{L.run_dt(rid)} (the plan)"
    )
    return rid, doc


def _version(key: str, prefix: str) -> int | None:
    m = re.fullmatch(re.escape(prefix) + r"version=v([0-9]{3})/.+", key)
    return int(m.group(1)) if m else None


@functools.cache
def policy_failures():
    """scripts/flywheel/policy_failures.py, for export ROLE=policy (see pins)."""
    return _load("pai_flywheel_policy_failures", "scripts/flywheel/policy_failures.py")


STEPS_INDEX = "steps/index.json"  # of a launch with KEEP_STEPS=1 (scripts/flywheel/rollout_steps.py)
STEPS_OUTPUT = "rollout_steps"  # the run.json output of steps/, with the sha256 of its index.json (run_alpasim.sh)
POLICY_NOT_CYCLES = (
    "ROLE=policy exports the kept failures of a review (REVIEW_RUN, CRITERIA, LIBRARY), not the cycle records "
    "since a date (SINCE)"
)
NO_STEPS = (
    "no steps: its launch ran without --keep-steps. A second launch with --keep-steps makes other rollouts: mine and "
    "review their failures before an export takes them"
)
# another launch with the same cause keeps no steps either
STEPS_LOST = (
    f"its launch ran with --keep-steps but uploaded no steps/: the WARNING line of its log ({CLI} runs logs) says why"
)
# a non-identity egomotion error (rollout_steps.py egomotion_error_model)
ERROR_MODEL = (
    "its rollout ran with an egomotion error model: the label (logged.jsonl, true) and the state (ego.jsonl, "
    "estimated) would be in other frames"
)
# The owner names the flag; the CLI puts it into its start line from the plan's WARNING (docs/design/byo-models.md D4)
ALLOW_UNREDACTED = "--allow-unredacted"
UNREDACTED = (
    "the version is of class unredacted: a trainer outside the account gets the frames of your drives, which can show "
    "faces and number plates"
)
# The plugin launch params that a row's driver records, when present (docs/design/byo-models.md D6)
PLUGIN_KEYS = (
    "driver_plugin_dist",
    "driver_plugin_sha256",
    "driver_weights_sha256",
    "driver_data_sha256",
    "driver_plugin_requirements_sha256",
)


def _launch_steps(store, folder: str) -> tuple:
    """(steps/index.json, run.json, why) of a launch folder: the index only when run.json records its sha256. run.json
    is read up to RC.RUN_JSON_MAX_BYTES: its outputs list up to 1000 objects of steps/."""
    got = store.get(folder + "run.json", limit=RC.RUN_JSON_MAX_BYTES)
    try:
        record = json.loads(got[0].decode("utf-8")) if got and len(got[0]) <= RC.RUN_JSON_MAX_BYTES else None
    except (UnicodeDecodeError, ValueError):
        record = None
    record = record if isinstance(record, dict) else {}
    got = store.get(folder + STEPS_INDEX, limit=SOURCE_MAX)  # up to rollout_steps.py MAX_ROLLOUTS entries
    if got is None:
        req = record.get("request") if isinstance(record.get("request"), dict) else {}
        asked = isinstance(req.get("params"), dict) and req["params"].get("KEEP_STEPS") == "1"
        return None, record, STEPS_LOST if asked else NO_STEPS
    pins = {
        e.get("sha256") for e in record.get("outputs") or [] if isinstance(e, dict) and e.get("name") == STEPS_OUTPUT
    }
    try:
        index = json.loads(got[0][: SOURCE_MAX + 1].decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        index = None
    if pins != {_sha(got[0])} or not isinstance(index, dict):
        return None, record, f"its {STEPS_INDEX} is not the one that its run.json records ({STEPS_OUTPUT})"
    return index, record, None


def _step_entry(index, clip: str, roll: str) -> dict | None:
    """The entry of one rollout in a launch's steps/index.json, when it has the sha256 of its SHA256SUMS."""
    for e in (index or {}).get("rollouts") or [] if isinstance(index, dict) else []:
        if isinstance(e, dict) and (e.get("clipgt_id"), e.get("rollout_id")) == (clip, roll):
            return e if policy_failures().SHA256.fullmatch(str(e.get("sha256"))) else None
    return None


def policy_rows(here: Bucket, lake: Bucket, rv: dict, rvid: str, failures: dict, split: dict) -> tuple:
    """(rows, refused) of export ROLE=policy: each kept failure of operator data with verified steps and no egomotion
    error model (docs/design/byo-models.md D4)."""
    PF, G = policy_failures(), generator()
    by, labels = {s["key"]: s for s in failures["scenes"]}, MINING.labels_of(rv)
    walk, nurec = walk_read(here, lake), _reader(here.store)
    rows, refused, steps_of = [], [], {}
    for key in [x["key"] for x in rv.get("kept") or [] if isinstance(x, dict) and isinstance(x.get("key"), str)]:
        s, rid = by.get(key), key.removeprefix("nurec:") if key.startswith("nurec:") else ""
        rec = nurec(rid) if L.RUN_ID_RE.fullmatch(rid) else None
        if s is None:
            refused.append({"scene": key, "why": "not a scene of the failure set"})
            continue
        nodes = G.SRC.ancestors("nurec", rid, walk, doc=rec) if rid else []
        confidential = G.SRC.reason(nodes) if rid else None
        if not rid or confidential is not None:
            why = "not operator data (an NVIDIA scene, or data from PhysicalAI-AV)"
            refused.append({"scene": key, "why": f"{why}: {confidential[:160]}" if confidential else why})
            continue
        # The drives and sources of the walk too: a scene that no split names keeps its catalogue drive (the erase and
        # a trainer's split rules), and a scene of an imported dataset names its source (its licence is the owner's)
        src = MINING.AL.nurec_sources(rec, rid) or set()
        drives = {*(s.get("drives") or []), *(split["drives"][k] for k in (key, *src) if k in split["drives"])}
        drives |= {d for n in nodes for d in n["drive_ids"]}
        facts = CY._facts(sorted(drives), [], [x for n in nodes for x in n["sources"]], "train")
        for f in s.get("failures") or []:
            label = labels.get((key, f.get("launch"), f.get("rollout"))) if isinstance(f, dict) else None
            if label and label["outcome"] == "pass":
                refused.append({"scene": key, "launch": f.get("launch"), "why": "the review's label leaves it out"})
                continue
            where = PF.failure_steps(f) if isinstance(f, dict) else None
            if where is None or where[0] != here.name:
                refused.append({"scene": key, "why": "a failure without a rollout of this bucket"})
                continue
            _, folder, clip, roll = where
            p = L.parse_key("artifacts", folder + "run.json")
            if not (p and p["template"] == "run" and p["stage"] == "alpasim" and p["path"] == "run.json"):
                refused.append({"scene": key, "why": "a failure whose video is not in an alpasim run folder"})
                continue
            if folder not in steps_of:
                steps_of[folder] = _launch_steps(here.store, folder)
            index, rl, why = steps_of[folder]
            entry = _step_entry(index, clip, roll) if index is not None else None
            prefix = PF.steps_prefix(folder, clip, roll)
            sums = here.store.get(prefix + PF.SUMS, limit=PF.MAX_SUMS) if entry else None
            if entry is not None and (sums is None or _sha(sums[0]) != entry["sha256"]):
                why, entry = f"its steps/ in S3 have no {PF.SUMS}, or another one than its {STEPS_INDEX}", None
            if entry is not None and entry.get("egomotion_error_model") is True:
                why, entry = ERROR_MODEL, None
            if entry is None:
                why = why or f"its {STEPS_INDEX} has no steps of this rollout (refused on the GPU host)"
                refused.append({"scene": key, "launch": f.get("launch"), "why": why})
                continue
            params = rl.get("params") if isinstance(rl.get("params"), dict) else {}
            offset = str(params.get("start_offset_us") or "")
            plugin = {k: params[k] for k in PLUGIN_KEYS if k in params}
            harness = rl.get("harness") if isinstance(rl.get("harness"), dict) else {}
            if harness.get("metric_contract") is None and failures.get("contract") is not None:
                # a launch's run.json names no metric contract: mining read the metrics with the failure set's
                harness = {**harness, "metric_contract": str(failures["contract"])}
            rows.append(
                PF.row(
                    s,
                    f,
                    facts=facts,
                    review={"run": f"{REVIEW}/{rvid}", "note": rv.get("note"), "label": label},
                    steps={
                        "prefix": prefix,
                        "sums_sha256": entry["sha256"],
                        "steps": entry.get("steps"),
                        "frames": entry.get("frames"),
                    },
                    launch={
                        "nurec_run": f"nurec/{rid}",
                        "start_us": int(offset) if offset.isdigit() else None,
                        "scene_source": G.scene_source(key, rec)[0],
                        "driver": {"name": f.get("driver"), **plugin},
                        "harness": harness,
                    },
                )
            )
    return rows, refused


def export_policy(here: Bucket, lake: Bucket, environ, dry: bool) -> int:
    """export ROLE=policy: a policy-failures version of a complete review's kept failures of operator data, with their
    steps, the criteria and the held-out library sealed in it (docs/design/byo-models.md D3-D5)."""
    PF = policy_failures()
    if environ.get("SINCE"):
        raise RC.Refused(POLICY_NOT_CYCLES)
    name = environ.get("NAME", "")
    base = L.dataset_prefix(PF.KIND, name, 1).rsplit("version=", 1)[0]  # refuses a name that is no layout name
    try:
        _, rvid = L.parse_run_ref(environ.get("REVIEW_RUN", ""), REVIEW)
    except ValueError as e:
        raise RC.Refused(f"REVIEW_RUN: {e}") from None
    if not environ.get("CRITERIA") or not environ.get("LIBRARY"):
        raise RC.Refused("CRITERIA and LIBRARY: the criteria and the held-out library, declared before training")
    criteria = VERDICT.criteria(environ["CRITERIA"], environ["LIBRARY"])
    split = MINING.AL.load_split(Path(VERDICT.split_path(environ["LIBRARY"])))
    rv_key = L.run_prefix(REVIEW, rvid, "artifacts") + "review.json"
    rv, rv_body = _doc(here.store, rv_key, "review.json of the review run")
    try:
        _, mid = L.parse_run_ref(rv.get("mine_run") if isinstance(rv, dict) else "", MINE)
    except (TypeError, ValueError):
        raise RC.Refused(f"{REVIEW}/{rvid}: its review.json names no mine run") from None
    f_key = L.run_prefix(MINE, mid, "artifacts") + "failures.json"
    failures, f_body = _doc(here.store, f_key, "failures.json of the mine run")
    MINING.check_failures(failures)
    if rv.get("failures_sha256") != _sha(f_body):
        raise RC.Refused(f"{MINE}/{mid}: its failures.json is not the one that {REVIEW}/{rvid} reviewed")
    if rv.get("complete") is not True:
        raise RC.Refused(f"{REVIEW}/{rvid} is not complete: decide every training candidate first, as for training")
    # an older review can keep a scene that the owner dropped since
    newest, _ = newest_review(here, mid)
    if newest != rvid:
        raise RC.Refused(
            f"{REVIEW}/{rvid} is not the newest review of {MINE}/{mid}: {REVIEW}/{newest} decided its scenes again, "
            "as training takes them (export that review)"
        )
    by = {s["key"]: s for s in failures["scenes"]}
    kept = [by[x["key"]]["scene"] for x in rv.get("kept") or [] if isinstance(x, dict) and x.get("key") in by]
    if not kept:
        raise RC.Refused(f"{REVIEW}/{rvid} kept no scene: nothing to export")
    problems = MINING.AL.training_problems(split, kept, _reader(here.store), walk=walk_read(here, lake))
    if problems:
        raise RC.Refused(f"a kept scene is held out by the split of LIBRARY: {'; '.join(problems[:3])}")
    rows, refused = policy_rows(here, lake, rv, rvid, failures, split)
    n = _version_after(here, base)
    folder = L.dataset_prefix(PF.KIND, name, n)
    pre = "[dry-run] " if dry else ""
    for line in PF.lines(rows, refused, f"v{n:03d}"):
        print(pre + line)
    if not rows:
        raise RC.Refused(f"no kept failure of {REVIEW}/{rvid} has its steps and operator data: nothing to export")
    manifest = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")
    if len(rows) > PF.MAX_ROWS or len(manifest) > PF.MAX_MANIFEST:  # the reader's limits (open_version)
        raise RC.Refused(
            f"{len(rows)} rows of {len(manifest)} bytes: the reader opens at most {PF.MAX_ROWS} rows and "
            f"{PF.MAX_MANIFEST} bytes (export a review of fewer scenes)"
        )
    crit = (json.dumps(criteria, indent=1, sort_keys=True) + "\n").encode("utf-8")
    pii = min((r["pii"] for r in rows), key=L.PII_CLASSES.index)
    if pii == "unredacted" and environ.get("ALLOW_UNREDACTED") != "1":
        if not dry:
            raise RC.Refused(f"{UNREDACTED}: name {ALLOW_UNREDACTED} (ALLOW_UNREDACTED=1) to export it")
        print(f"WARNING: {UNREDACTED}: its start needs {ALLOW_UNREDACTED}")
    version = {
        "v": PF.V,
        "kind": PF.KIND,
        "schema": PF.SCHEMA,
        "role": "policy",
        "dataset": name,
        "version": f"v{n:03d}",
        "created_at": FW.now(),
        "review_run": f"{REVIEW}/{rvid}",
        "review_sha256": _sha(rv_body),
        "mine_run": f"{MINE}/{mid}",
        "failures_sha256": _sha(f_body),
        "rows": len(rows),
        "refused": len(refused),
        "pii": sorted({r["pii"] for r in rows}),
        "criteria": "criteria.json",
        "criteria_sha256": _sha(crit),
        "manifest": "manifest.jsonl",
        "manifest_sha256": _sha(manifest),
    }
    if dry:
        print(
            f"[dry-run] would write s3://{here.name}/{folder}: version.json (If-None-Match), criteria.json, "
            f"manifest.jsonl, then {DATASET_DONE} last, tagged {L.PII_TAG}={pii} (nothing was written)"
        )
        return 0
    files = [
        ("version.json", (json.dumps(version, indent=1) + "\n").encode("utf-8")),
        ("criteria.json", crit),
        ("manifest.jsonl", manifest),
        (DATASET_DONE, (version["manifest_sha256"] + "\n").encode()),
    ]
    tags = {L.PII_TAG: pii}
    try:
        here.store.put(folder + files[0][0], files[0][1], if_none_match=True, tags=tags)
    except (RC.PreconditionFailed, RC.Conflict):
        print(f"ERROR: another export took {folder} meanwhile: run the plan again", file=sys.stderr)
        return 1
    try:
        for fname, body in files[1:]:
            here.store.put(folder + fname, body, if_none_match=True, tags=tags)
    except RC.CatalogError as e:
        raise Unsaved(
            f"{str(e)[:300]}; {folder} stays without {DATASET_DONE}, so no loader opens it: run the export "
            "again (it takes the next version)"
        ) from None
    print(f"DATASET=s3://{here.name}/{folder}")
    dref = dataset_version().ref(PF.KIND, name, n, version["manifest_sha256"])
    print(f"DATASET_REF={dref}")
    print(
        "next: train on it: docs/flywheel-ops.md, A trainer of your own (the reader "
        f"scripts/flywheel/policy_failures.py opens {dref}); then {CLI} flywheel candidate create policy "
        "--driver-plugin <s3-uri> --driver-plugin-sha256 <hex> --driver <name> --driver-weights <s3-uri> "
        f"--driver-weights-sha256 <hex> --trained-on {dref} (the plan)"
    )
    return 0


def _version_after(here: Bucket, base: str) -> int:
    """The next version number of a dataset (v001 when it has none)."""
    have = [v for v in (_version(k, base) for k in here.store.keys(base, limit=10_000)) if v is not None]
    n = max(have, default=0) + 1
    if n > 999:
        raise RC.Refused(f"s3://{here.name}/{base} has v999: give another --name")
    return n


def export(here: Bucket, environ, dry: bool) -> int:
    role = environ.get("ROLE", "")
    kind = L.FLYWHEEL_EXPORTS.get(role)
    if kind is None:
        raise RC.Refused(f"ROLE={role[:40]!r}: one of {', '.join(L.FLYWHEEL_EXPORTS)}")
    if role == "policy":  # main() gives it to export_policy
        raise RC.Refused(POLICY_NOT_CYCLES)
    since = CY.check_since(environ.get("SINCE"))
    name = environ.get("NAME", "")
    base = L.dataset_prefix(kind, name, 1).rsplit("version=", 1)[0]  # refuses a name that is no layout name
    cycles, skipped = [], []
    for key in here.store.keys(f"runs/stage={CYCLE}/", limit=CYCLES_MAX * 8):
        p = L.parse_key("artifacts", key)
        if not (
            p and p["template"] == "run" and p["stage"] == CYCLE and p["path"] == "cycle.json" and p["dt"] >= since
        ):
            continue
        try:
            doc, _ = _doc(here.store, key, "cycle.json")
            cycles.append(CY.check_cycle(doc))
        except (RC.Refused, CY.Refused):
            skipped.append(key)
    if len(cycles) > CYCLES_MAX:
        raise RC.Refused(f"more than {CYCLES_MAX} cycles since {since}: give a later --since")
    rows = CY.rows(kind, cycles)
    for key in skipped:
        print(f"skip {key}: not a cycle record of flywheel cycle close")
    if not rows:
        raise RC.Refused(f"no {kind} row in the {len(cycles)} cycle(s) since {since}: nothing to export")
    n = _version_after(here, base)
    folder = L.dataset_prefix(kind, name, n)
    manifest = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")
    pii = min((r["pii"] for r in rows), key=L.PII_CLASSES.index)  # the highest class of the rows
    version = {
        "v": CY.EXPORT_V,
        "kind": kind,
        "role": role,
        "dataset": name,
        "version": f"v{n:03d}",
        "since": since,
        "created_at": FW.now(),
        "cycles": sorted(c["cycle_id"] for c in cycles),
        "rows": len(rows),
        "pii": sorted({r["pii"] for r in rows}),
        "manifest": "manifest.jsonl",
        "manifest_sha256": _sha(manifest),
    }
    pre = "[dry-run] " if dry else ""
    for line in CY.export_lines(kind, rows, len(cycles), since):
        print(pre + line)
    if dry:
        print(
            f"[dry-run] would write s3://{here.name}/{folder}: version.json (If-None-Match), manifest.jsonl, then "
            f"{DATASET_DONE} last, tagged {L.PII_TAG}={pii} (nothing was written)"
        )
        return 0
    tags = {L.PII_TAG: pii}
    try:
        here.store.put(
            folder + "version.json",
            (json.dumps(version, indent=1) + "\n").encode("utf-8"),
            if_none_match=True,
            tags=tags,
        )
    except (RC.PreconditionFailed, RC.Conflict):
        print(f"ERROR: another export took {folder} meanwhile: run the plan again", file=sys.stderr)
        return 1
    try:
        here.store.put(folder + "manifest.jsonl", manifest, if_none_match=True, tags=tags)
        here.store.put(
            folder + DATASET_DONE, (version["manifest_sha256"] + "\n").encode(), if_none_match=True, tags=tags
        )
    except RC.CatalogError as e:
        raise Unsaved(
            f"{str(e)[:300]}; {folder} stays without {DATASET_DONE}, so no loader opens it: run the export "
            "again (it takes the next version)"
        ) from None
    print(f"DATASET=s3://{here.name}/{folder}")
    print(f"DATASET_REF={dataset_version().ref(kind, name, n, version['manifest_sha256'])}")
    print(f"next: {CLI} flywheel cycle list")
    return 0


# --- the rollout judge's agreement check (scripts/flywheel/judge_check.py) ------------------------------------------
def _read_json(store):
    """read(key) for rollout_judge/core.py: the JSON at key; None when missing or not JSON."""
    jc = judge_check()

    def read(key: str):
        got = store.get(key, limit=jc.CORE.READ_MAX)
        if got is None or len(got[0]) > jc.CORE.READ_MAX:
            return None
        try:
            return json.loads(got[0].decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return None

    return read


def _scene_facts(split, read):
    """facts_of(scene key) of a sample's rows (cycle._facts), with the scene's drives and set in the split. A scene key
    of another form is unredacted (fail closed)."""
    jc = judge_check()

    def facts(scene: str) -> dict:
        held = split["sets"].get(scene) if split else None
        if jc.CY._CLIPGT.fullmatch(scene):
            return jc.CY._facts([], [], [jc.CY.PHYSICALAI_AV], held)
        rid = scene.removeprefix("nurec:") if scene.startswith("nurec:") else None
        src = (MINING.AL.nurec_sources(read(rid), rid) if rid else None) or set()
        drives = {split["drives"][k] for k in (scene, *src) if k in split["drives"]} if split else set()
        return jc.CY._facts(sorted(drives), [], [], held)

    return facts


def judge_sample(here: Bucket, lake: Bucket, region: str, environ, dry: bool) -> int:
    jc = judge_check()
    ref = environ.get("SOURCE", "")
    try:
        stage, rid = L.parse_run_ref(ref)
    except ValueError as e:
        raise RC.Refused(f"SOURCE: {e}") from None
    if stage not in jc.SOURCES:
        raise RC.Refused(
            f"SOURCE={ref[:80]!r}: an alpasim-batch or alpasim run as <stage>/<run-id> (a failure set is "
            "no sample of the rollouts that the judge will gate)"
        )
    try:
        n, seed = int(environ.get("N", "")), int(environ.get("SEED", ""))
    except ValueError:
        raise RC.Refused("N and SEED: whole numbers") from None
    name = environ.get("NAME", "")
    L.dataset_prefix(jc.KIND, name, 1)  # the labels' dataset: refuses a name that is no layout name
    source, launches, split = mine_source(here, f"{stage}/{rid}")
    scene_of = {
        ln["launch"]: MINING.AL.scene_key(ln["scene"])
        for ln in launches
        if ln.get("launch") and not str(ln["scene"]).startswith("suite:")
    }
    fams = jc.CORE.families(pins().env().get("PIN_POLICY_FAMILIES"))
    read = _read_json(here.store)
    try:
        got = jc.CORE.items(f"{stage}/{rid}", read, fams, cap=False)
    except jc.CORE.Refused as e:
        raise RC.Refused(str(e)) from None
    nurec = _reader(here.store)
    doc = {
        "v": jc.SAMPLE_V,
        "name": name,
        "source": source,
        "seed": seed,
        "n": n,
        "dev_share": jc.DEV_SHARE,
        "split": {"file": split["file"], "sha256": split["sha256"]} if split else None,
        **jc.sample(got, n, seed, scene_of, _scene_facts(split, nurec)),
    }
    print(f"judge sample {source['run']} -> verifier-labels/{name}")
    for line in jc.sample_lines(doc):
        print(("[dry-run] " if dry else "") + line)
    if dry:
        _plan_end(SAMPLE, f"{jc.SAMPLE_FILE} (and {jc.TEMPLATE_FILE}, the blind labels file)", here, lake)
        return 0
    scenes = sorted({x["scene"] for x in doc["items"]})
    drives = sorted({d for x in doc["items"] for d in x["facts"]["drive_ids"]})
    params = {
        "SOURCE_RUN": source["run"],
        **{
            k: " ".join(v)
            for k, v in (
                ("NUREC_RUN", [s.removeprefix("nurec:") for s in scenes if s.startswith("nurec:")]),
                ("DRIVE", drives),
            )
            if v
        },
    }
    records = [
        ["input", source["uri"], "sample_source", f"sha256:{source['sha256']}"],
        ["parent", stage, rid, f"s3://{here.name}/{L.run_prefix(stage, rid, 'artifacts')}"],
        ["param", "source", source["run"]],
        ["param", "n", str(n)],
        ["param", "seed", str(seed)],
        ["param", "name", name],
    ]

    def blind(run_id: str) -> dict:  # the labels file to fill in: item IDs and videos only
        key = L.run_prefix(SAMPLE, run_id, "artifacts") + jc.TEMPLATE_FILE
        here.store.put(key, jc.template(doc), if_none_match=True)
        return {"records": [["output", f"s3://{here.name}/{key}", "labels_template"]]}

    rid_new = save_run(
        SAMPLE, "flywheel judge sample", here, lake, region, jc.SAMPLE_FILE, doc, records, params, prepare=blind
    )
    print(
        f"next: fill in {jc.TEMPLATE_FILE} of the run folder (watch each video with its metrics table, top right, "
        "covered; the owner's words only; on NVIDIA or PhysicalAI-AV scenes the videos and the file stay on the "
        f"desktop), then {CLI} flywheel judge labels {SAMPLE}/{rid_new} --labels FILE (the plan); judge the sample: "
        f"{CLI} launch rollout-judge --source-run {SAMPLE}/{rid_new} (the plan)"
    )
    return 0


def _sample_of(store, ref: str) -> tuple:
    """(sample.json, its sha256, its reference) of a flywheel-label-sample run."""
    jc = judge_check()
    try:
        _, rid = L.parse_run_ref(ref, SAMPLE)
    except ValueError as e:
        raise RC.Refused(f"the sample: {e}") from None
    doc, body = _doc(store, L.run_prefix(SAMPLE, rid, "artifacts") + jc.SAMPLE_FILE, f"{jc.SAMPLE_FILE} of the sample")
    try:
        return jc.check_sample(doc), _sha(body), f"{SAMPLE}/{rid}"
    except jc.Refused as e:
        raise RC.Refused(f"{SAMPLE}/{rid}: {e}") from None


def _newest_labels(here: Bucket, name: str) -> tuple:
    """(next version number, (version.json, rows) of the newest open version or None) of labels dataset NAME."""
    jc, dv = judge_check(), dataset_version()
    base = L.dataset_prefix(jc.KIND, name, 1).rsplit("version=", 1)[0]
    have = sorted({v for v in (_version(k, base) for k in here.store.keys(base, limit=10_000)) if v is not None})
    for v in reversed(have):
        prefix = L.dataset_prefix(jc.KIND, name, v)
        if dv.is_open(here.store, prefix):
            try:
                doc, _, rows, _ = dv.open_version(here.store, prefix, recorded_by="the newest version")
            except dv.Refused as e:
                raise RC.Refused(str(e)) from None
            return max(have) + 1, (doc, rows or [])
    return max(have, default=0) + 1, None


def judge_labels(here: Bucket, environ, dry: bool) -> int:
    jc = judge_check()
    doc, sha, ref = _sample_of(here.store, environ.get("SAMPLE_RUN", ""))
    c = jc.contract()
    new = [jc.label_word(w, c) for w in environ.get("LABELS", "").split()]
    path = environ.get("LABELS_FILE") or ""
    if path:
        try:
            new += jc.label_file(Path(path).read_bytes(), c)
        except OSError as e:
            raise RC.Refused(f"--labels {path}: {e.strerror or e}") from None
    name = doc["name"]
    n, prev = _newest_labels(here, name)
    if prev is not None and prev[0].get("sample") != {"run": ref, "sha256": sha}:
        raise RC.Refused(
            f"{jc.KIND}/{name}: its newest version holds other labels than those of {ref} (an export, or "
            "another sample of this name)"
        )
    if n > 999:
        raise RC.Refused(f"{jc.KIND}/{name} has v999")
    rows, counts = jc.labels(doc, {"run": ref, "sha256": sha}, prev[1] if prev else None, new)
    folder = L.dataset_prefix(jc.KIND, name, n)
    manifest = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")
    pii = min((r["pii"] for r in rows), key=L.PII_CLASSES.index)  # the highest class of the rows
    version = {
        "v": jc.LABELS_V,
        "kind": jc.KIND,
        "row_kind": jc.ROW_KIND,
        "dataset": name,
        "version": f"v{n:03d}",
        "sample": {"run": ref, "sha256": sha},
        "previous": prev[0]["version"] if prev else None,
        "entry": "file" if path else "label",
        "created_at": FW.now(),
        "rows": len(rows),
        "pii": sorted({r["pii"] for r in rows}),
        "manifest": "manifest.jsonl",
        "manifest_sha256": _sha(manifest),
    }
    pre = "[dry-run] " if dry else ""
    print(f"{pre}judge labels {ref} -> {jc.KIND}/{name}@v{n:03d}")
    for line in jc.labels_lines(counts):
        print(pre + line)
    if dry:
        print(
            f"[dry-run] would write s3://{here.name}/{folder}: version.json (If-None-Match), manifest.jsonl, then "
            f"{DATASET_DONE} last, tagged {L.PII_TAG}={pii} (nothing was written)"
        )
        return 0
    tags = {L.PII_TAG: pii}
    try:
        here.store.put(
            folder + "version.json",
            (json.dumps(version, indent=1) + "\n").encode("utf-8"),
            if_none_match=True,
            tags=tags,
        )
    except (RC.PreconditionFailed, RC.Conflict):
        print(f"ERROR: another write took {folder} meanwhile: run the plan again", file=sys.stderr)
        return 1
    try:
        here.store.put(folder + "manifest.jsonl", manifest, if_none_match=True, tags=tags)
        here.store.put(
            folder + DATASET_DONE, (version["manifest_sha256"] + "\n").encode(), if_none_match=True, tags=tags
        )
    except RC.CatalogError as e:
        raise Unsaved(
            f"{str(e)[:300]}; {folder} stays without {DATASET_DONE}, so no reader opens it: save the labels "
            "again (they take the next version)"
        ) from None
    dref = dataset_version().ref(jc.KIND, name, n, version["manifest_sha256"])
    print(f"DATASET=s3://{here.name}/{folder}")
    print(f"DATASET_REF={dref}")
    print(f"next: {CLI} flywheel judge agreement {dref} --judge-run rollout-judge/<run-id> --criteria FILE (the plan)")
    return 0


def _judge_run(store, ref: str, what: str) -> tuple:
    """({run, model, revision, contract, family, source}, judge_rows of its outcomes.jsonl) of a rollout-judge run."""
    jc = judge_check()
    try:
        _, rid = L.parse_run_ref(ref, "rollout-judge")
    except ValueError as e:
        raise RC.Refused(f"{what}: {e}") from None
    folder = L.run_prefix("rollout-judge", rid, "artifacts")
    rec = _json(store, folder + "run.json")
    if not isinstance(rec, dict) or rec.get("run_id") != rid:
        raise RC.Refused(f"{what} rollout-judge/{rid}: no run.json (has the run ended?)")
    got = store.get(folder + jc.CORE.OUTCOMES_FILE, limit=SOURCE_MAX)
    if got is None or len(got[0]) > SOURCE_MAX:
        raise RC.Refused(f"{what} rollout-judge/{rid}: no readable {jc.CORE.OUTCOMES_FILE}")
    p = rec.get("params") if isinstance(rec.get("params"), dict) else {}
    info = {
        "run": f"rollout-judge/{rid}",
        "model": p.get("judge_model"),
        "revision": p.get("judge_revision"),
        "contract": p.get("rollout_judge_contract"),
        "family": p.get("judge_family"),
        "source": p.get("source_run"),
        "outcomes_sha256": _sha(got[0]),
    }
    info["version_key"] = jc.judge_version(SPEC, info)
    if info["version_key"] is None:
        raise RC.Refused(f"{what} rollout-judge/{rid}: its run.json names no judge revision and contract sha256")
    return info, jc.judge_rows(got[0].decode("utf-8", "replace"))


def _prior_agreements(here: Bucket, sample_ref: str, holdout: str) -> list:
    """(run ID, agreement.json) of the earlier agreement runs of one holdout key or sample run, oldest first."""
    jc = judge_check()
    found = []
    for key in here.store.keys(f"runs/stage={AGREEMENT}/", limit=AGREEMENTS_MAX * 4):
        p = L.parse_key("artifacts", key)
        if p and p["template"] == "run" and p["stage"] == AGREEMENT and p["path"] == jc.AGREEMENT_FILE:
            found.append((p["run_id"], key))
    if len(found) > AGREEMENTS_MAX:
        raise RC.Refused(
            f"more than {AGREEMENTS_MAX} agreement runs: the holdout's earlier criteria cannot all be read"
        )
    out = []
    for rid, key in sorted(found):
        doc, _ = _doc(here.store, key, jc.AGREEMENT_FILE)
        if isinstance(doc, dict) and (
            (doc.get("holdout") or {}).get("sha256") == holdout or (doc.get("sample") or {}).get("run") == sample_ref
        ):
            out.append((rid, doc))
    return out


def judge_agreement(here: Bucket, lake: Bucket, region: str, environ, dry: bool) -> int:
    jc, dv = judge_check(), dataset_version()
    m = dv.ref_re(jc.KIND).fullmatch(environ.get("LABELS", ""))
    if not m or not m.group(2):
        raise RC.Refused(
            f"LABELS={environ.get('LABELS', '')[:80]!r}: {jc.KIND}/<name>@v<NNN>[#sha256:<hex>] (the "
            "DATASET_REF= of judge labels)"
        )
    name, n, want = m.group(1), int(m.group(2)), m.group(3)
    prefix = L.dataset_prefix(jc.KIND, name, n)
    try:
        version, body, rows, _ = dv.open_version(here.store, prefix, expect_sha256=want, recorded_by="LABELS")
    except dv.Refused as e:
        raise RC.Refused(str(e)) from None
    if version.get("row_kind") != jc.ROW_KIND or not isinstance(version.get("sample"), dict):
        raise RC.Refused(f"{jc.KIND}/{name}@v{n:03d}: no labels of a judge sample (rows of kind {jc.ROW_KIND})")
    doc, sha, sref = _sample_of(here.store, version["sample"].get("run") or "")
    if sha != version["sample"].get("sha256"):
        raise RC.Refused(f"{sref}: its {jc.SAMPLE_FILE} is not the one that the labels recorded")
    path = environ.get("CRITERIA") or ""
    try:
        crit = jc.criteria(Path(path).read_text(encoding="utf-8"), Path(path).name)
    except OSError as e:
        raise RC.Refused(f"--criteria {path}: {e.strerror or e}") from None
    judge, judged = _judge_run(here.store, environ.get("JUDGE_RUN", ""), "--judge-run")
    if judge["source"] not in (doc["source"]["run"], sref):
        raise RC.Refused(
            f"{judge['run']}: a judge run of {judge['source']}, not of the sample ({sref}) or its source "
            f"({doc['source']['run']})"
        )
    repeat, again = None, None
    if environ.get("REPEAT_RUN"):
        repeat, again = _judge_run(here.store, environ["REPEAT_RUN"], "--repeat-run")
        if (
            repeat["run"] == judge["run"]
            or repeat["source"] not in (doc["source"]["run"], sref)
            or (repeat["revision"], repeat["contract"]) != (judge["revision"], judge["contract"])
        ):
            raise RC.Refused(
                f"--repeat-run {repeat['run']}: another run of the same judge version on the sample or "
                "its source (with --no-reuse)"
            )
    review = None
    if environ.get("REVIEW_RUN"):
        try:
            _, rvid = L.parse_run_ref(environ["REVIEW_RUN"], REVIEW)
        except ValueError as e:
            raise RC.Refused(f"--review-run: {e}") from None
        rv_key = L.run_prefix(REVIEW, rvid, "artifacts") + "review.json"
        rv, rv_body = _doc(here.store, rv_key, "review.json of the review run")
        labels = MINING.labels_of(rv)
        if not labels:
            raise RC.Refused(
                f"--review-run {REVIEW}/{rvid}: no label of a single rollout ({CLI} flywheel review --labels FILE)"
            )
        review = (rvid, rv_key, rv_body, labels)
    hkey = jc.holdout_key(doc)
    prior = _prior_agreements(here, sref, hkey)
    if prior and (prior[0][1].get("criteria") or {}).get("sha256") != crit["sha256"]:
        first = (prior[0][1].get("criteria") or {}).get("sha256") or "-"
        raise RC.Refused(
            f"{sref}: its holdout was first scored against criteria {first[:12]} "
            f"({AGREEMENT}/{prior[0][0]}), not {crit['sha256'][:12]}: a holdout keeps its criteria (other "
            f"criteria need another holdout: {CLI} flywheel judge sample with another seed or batch)"
        )
    contracts = sorted(
        {x[1].get("judge", {}).get("contract") for x in prior if x[1].get("judge")} - {None} | {judge["contract"]}
    )
    try:
        got = jc.evaluate(doc, rows or [], judged, crit["criteria"], repeat=again, seed=doc["seed"])
    except jc.Refused as e:
        raise RC.Refused(f"{jc.KIND}/{name}@v{n:03d}: {e}") from None
    if review:  # apart from the verdict: the reviewer saw the mining result
        got["review"] = jc.review_agreement(f"{REVIEW}/{review[0]}", review[3], judged, crit["criteria"])
    out = {
        "v": jc.AGREEMENT_V,
        "sample": {"run": sref, "sha256": sha, "source": doc["source"]["run"]},
        "labels": {
            "ref": dv.ref(jc.KIND, name, n, version["manifest_sha256"]),
            "dataset": name,
            "version": f"v{n:03d}",
            "manifest_sha256": version["manifest_sha256"],
        },
        "judge": judge,
        "repeat": repeat,
        "criteria": crit,
        "holdout": {"sha256": hkey, "runs": [f"{AGREEMENT}/{r}" for r, _ in prior], "contracts": len(contracts)},
        **got,
    }
    pre = "[dry-run] " if dry else ""
    print(
        f"{pre}judge agreement {judge['run']} on {out['labels']['ref'].split('#')[0]} (holdout of {sref}; criteria "
        f"{crit['sha256'][:12]}; judge contracts scored on this holdout: {len(contracts)})"
    )
    for line in jc.lines(got):
        print(pre + line)
    if dry:
        _plan_end(AGREEMENT, jc.AGREEMENT_FILE, here, lake)
        return 0
    runs = [(SAMPLE, sref.split("/", 1)[1]), *(tuple(j["run"].split("/", 1)) for j in (judge, repeat) if j)]
    runs += [(REVIEW, review[0])] if review else []
    at = {r: f"s3://{here.name}/{L.run_prefix(st, r, 'artifacts')}" for st, r in runs}
    records = [
        ["input", f"s3://{here.name}/{prefix}manifest.jsonl", "labels", f"sha256:{version['manifest_sha256']}"],
        ["input", at[runs[0][1]] + jc.SAMPLE_FILE, "sample", f"sha256:{sha}"],
        *(
            [
                "input",
                at[j["run"].split("/", 1)[1]] + jc.CORE.OUTCOMES_FILE,
                "outcomes",
                f"sha256:{j['outcomes_sha256']}",
            ]
            for j in (judge, repeat)
            if j
        ),
        *([["input", f"s3://{here.name}/{review[1]}", "review", f"sha256:{_sha(review[2])}"]] if review else []),
        *(["parent", st, r, at[r]] for st, r in runs),
        ["param", "labels", out["labels"]["ref"]],
        ["param", "judge_run", judge["run"]],
        ["param", "criteria_sha256", crit["sha256"]],
        ["param", "verdict", got["verdict"]],
    ]
    params = {"SOURCE_RUN": " ".join([sref, judge["run"], *([repeat["run"]] if repeat else [])])}
    rid = save_run(AGREEMENT, "flywheel judge agreement", here, lake, region, jc.AGREEMENT_FILE, out, records, params)
    if got["verdict"] == "PASS":
        print(
            f"{AGREEMENT}/{rid}: the judge agrees with your labels on this holdout; it stays advisory in this "
            "sample (a gate on it is an organisation step: docs/organisation-rollout.md)"
        )
    return 0


def heldout_batch(path: Path, baseline, gym: str) -> dict:
    """The batch document of a held-out verdict: the library, each scenario driven by the loop's baseline and its
    AlpaGym weights, its split an absolute path."""
    doc = VERDICT.parse(path.read_text(encoding="utf-8"), path.name)
    runs = doc.get("runs") if isinstance(doc, dict) else None
    if not isinstance(runs, list) or not all(isinstance(r, dict) for r in runs):
        raise RC.Refused(f"{path.name}: a scenario library with a runs: list")
    if any(r.get("consistency") for r in runs):
        raise RC.Refused(
            f"{path.name}: a consistency scenario drives the logged path: a held-out library evaluates the Policy only"
        )
    drv = RC.stages().ALPAGYM_DRIVER
    defaults = {**(doc.get("defaults") or {}), "drivers": [baseline, {"driver": drv, "alpagym_run": gym}]}
    lib = {**doc["library"], "split": str((path.parent / doc["library"]["split"]).resolve())}
    return {
        **doc,
        "library": lib,
        "defaults": defaults,
        "runs": [{k: v for k, v in r.items() if k != "drivers"} for r in runs],
    }


def _rollouts(results: list, label: str) -> list | None:
    """The metrics of each OK rollout of one driver label in a batch's runs.json; None without one. A rollout with no
    other road user gets back its null obstacle metric, so the verdict counts no collision measure of it."""
    gone = {VERDICT.MC.OBSTACLE_METRIC: None}
    rows = [
        {**x["metrics"], **gone} if x.get("actors_seen") is False else x["metrics"]
        for r in results
        if isinstance(r, dict) and r.get("driver") == label and r.get("status") == "OK"
        for x in r.get("per_rollout") or []
        if isinstance(x, dict) and not x.get("error") and isinstance(x.get("metrics"), dict)
    ]
    return rows or None


def _batch_file(outdir: Path, batch: dict) -> Path:
    """heldout-batch.json in outdir (JSON: alpasim_batch.py reads it without PyYAML)."""
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "heldout-batch.json"
    path.write_text(json.dumps(batch, indent=1) + "\n", encoding="utf-8")
    return path


def verdict(here: Bucket, region: str, environ, dry: bool) -> int:
    rid = environ.get("VERDICT_RUN", "")
    if not L.RUN_ID_RE.fullmatch(rid):
        raise RC.Refused(f"VERDICT_RUN={rid[:80]!r}: the run ID of an improve loop's verdict (a ULID)")
    folder = L.run_prefix(IMPROVE, rid, "artifacts")
    uri = f"s3://{here.name}/{folder}"
    raw, body = _doc(here.store, folder + "criteria.json", "criteria.json of the verdict run")
    crit = VERDICT.check(raw)
    declared = crit["eval_library"]
    if declared is None:
        raise RC.Refused(f"{IMPROVE}/{rid}: no criterion has scope heldout: verdict.json is the whole verdict")
    library = Path(environ.get("LIBRARY", ""))
    got = VERDICT.eval_library(library)
    if got != declared:
        raise RC.Refused(
            f"{library.name}: not the held-out library that the criteria declared ({declared['name']} "
            f"v{declared['version']}, sha256 {declared['sha256'][:12]}, {declared['set']} seal "
            f"{declared['seal'][:12]})"
        )
    loop, _ = _doc(
        here.store,
        folder + "verdict.json",
        "verdict.json of the verdict run (the loop writes it after the trained AlpaSim run)",
    )
    base = (loop.get("baseline") or {}).get("driver") if isinstance(loop, dict) else None
    gym = (loop.get("trained") or {}).get("alpagym_run") if isinstance(loop, dict) else None
    # with init_alpagym_run, the baseline drives the starting weights (handler.py verdict)
    bgym = (loop.get("baseline") or {}).get("alpagym_run") if isinstance(loop, dict) else None
    if not (
        isinstance(base, str)
        and MINING.AL.DRIVER_RE.fullmatch(base)
        and isinstance(gym, str)
        and L.RUN_ID_RE.fullmatch(gym)
        and (bgym is None or (isinstance(bgym, str) and L.RUN_ID_RE.fullmatch(bgym)))
    ):
        raise RC.Refused(f"{uri}verdict.json: no baseline driver and AlpaGym run of the loop")
    if here.store.get(folder + "heldout.json") is not None:
        raise RC.Refused(f"{uri}heldout.json is there: a held-out verdict is written once")
    drv = RC.stages().ALPAGYM_DRIVER
    trained = MINING.AL.driver_label(drv, gym)
    entry = {"driver": drv, "alpagym_run": bgym} if bgym else base
    base = MINING.AL.driver_label(drv, bgym) if bgym else base
    batch = heldout_batch(library, entry, gym)
    held = [c["name"] for c in crit["criteria"] if c["scope"] == "heldout"]
    pre = "[dry-run] " if dry else ""
    print(
        f"{pre}verdict {IMPROVE}/{rid}: {len(held)} heldout criteria on {declared['name']} v{declared['version']} "
        f"({declared['set']}): drivers {base} and {trained}"
    )
    if dry:
        # the plan's batch file lives only while --plan reads it
        with tempfile.TemporaryDirectory(prefix="pai-verdict-") as d:
            path = _batch_file(Path(d), batch)
            rc = run_batch([str(path), "--plan"])
        if rc:
            raise RC.Refused("the batch's plan refused it (above)")
        print(
            f"[dry-run] then: the batch of {path.name} (its own run ID), then {uri}heldout.json (If-None-Match); "
            "nothing was written"
        )
        return 0
    outdir = ROOT / "build" / "flywheel-verdict" / rid
    path = _batch_file(outdir, batch)
    # --no-values: the batch prints no means (R-CONF)
    rc = run_batch([str(path), "--region", region, "--out", str(outdir / "batch"), "--no-values"])
    results_file = outdir / "batch" / "runs.json"
    if rc not in BATCH_DONE or not results_file.is_file():
        print(f"ERROR: the batch did not complete (exit {rc}): no heldout.json; run the plan again", file=sys.stderr)
        return 1
    results = json.loads(results_file.read_text(encoding="utf-8"))
    gates = outdir / "batch" / "gates.json"
    bid = json.loads(gates.read_text(encoding="utf-8")).get("run_id") if gates.is_file() else None
    doc = VERDICT.heldout(
        crit,
        _rollouts(results, base),
        _rollouts(results, trained),
        criteria_sha256=_sha(body),
        ids={
            "run_id": rid,
            "batch": {
                "run": f"alpasim-batch/{bid}" if bid else None,
                "sha256": _sha(path.read_bytes()),
                "exit_code": rc,
            },
            "baseline": {"driver": base, **({"alpagym_run": bgym} if bgym else {})},
            "trained": {"driver": trained, "alpagym_run": gym},
        },
    )
    try:
        here.store.put(
            folder + "heldout.json",
            (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("utf-8"),
            if_none_match=True,
        )
    except (RC.PreconditionFailed, RC.Conflict):
        print(f"ERROR: {uri}heldout.json was written meanwhile: it is kept", file=sys.stderr)
        return 1
    for line in VERDICT.lines(doc):
        print(line)
    print(f"HELDOUT_URI={uri}heldout.json")
    print(f"next: {CLI} pipeline show {environ.get('EXECUTION') or '<execution>'} | {CLI} ui (the values)")
    return 0


def newest_review(here: Bucket, mine_id: str) -> tuple:
    """(run ID, review.json) of the newest review of a mine run. Refused without one, or when it is not complete."""
    keys = here.store.keys(f"runs/stage={REVIEW}/", limit=REVIEWS_MAX)
    got = (L.parse_run_folder("artifacts", k) for k in keys if k.endswith("/review.json"))
    for rid in sorted(
        {g["run_id"] for g in got if g and g["stage"] == REVIEW and g["path"] == "review.json"}, reverse=True
    ):
        doc, _ = _doc(
            here.store, L.run_prefix(REVIEW, rid, "artifacts") + "review.json", "review.json", missing_ok=True
        )
        if isinstance(doc, dict) and doc.get("mine_run") == f"{MINE}/{mine_id}":
            if doc.get("complete") is not True or not isinstance(doc.get("kept"), list):
                raise RC.Refused(
                    f"{REVIEW}/{rid}, the newest review of {MINE}/{mine_id}, is not complete: its undecided "
                    f"scenes block training ({CLI} flywheel review {MINE}/{mine_id} with every decision)"
                )
            return rid, doc
    raise RC.Refused(
        f"{MINE}/{mine_id} has no review: {CLI} flywheel review {MINE}/{mine_id} --keep SCENE --drop "
        "SCENE:REASON (the plan)"
    )


def scenes(here: Bucket, lake: Bucket, environ) -> int:
    mine_ref, search_ref = environ.get("MINE_RUN", ""), environ.get("SEARCH_RUN", "")
    if bool(mine_ref) == bool(search_ref):
        raise RC.Refused("set one of MINE_RUN, SEARCH_RUN")
    out: dict = {}
    if mine_ref:
        try:
            _, mid = L.parse_run_ref(mine_ref, MINE)
        except ValueError as e:
            raise RC.Refused(f"MINE_RUN: {e}") from None
        rid, doc = newest_review(here, mid)
        keys = [x.get("key") for x in doc["kept"] if isinstance(x, dict) and isinstance(x.get("key"), str)]
        notes = [f"the kept scenes of {REVIEW}/{rid}, the newest review of {MINE}/{mid}"]
        out.update(MINE_RUN=mid, REVIEW_RUN=rid)
    else:
        sid = L.run_id_of(search_ref)
        if not L.RUN_ID_RE.fullmatch(sid):
            raise RC.Refused(f"SEARCH_RUN={search_ref[:80]!r}: the RUN_ID of a search (a ULID)")
        if not environ.get("SCENE_SPLIT"):
            raise RC.Refused(
                "SEARCH_RUN needs SCENE_SPLIT (or --eval-library, whose split is the default): the split "
                "lists the reconstructed scenes of each drive and its set"
            )
        split = MINING.AL.load_split(Path(environ["SCENE_SPLIT"]))
        result, _ = _doc(
            lake.store, L.run_prefix("search-query", sid, "datalake") + "result.json", "result.json of the search"
        )
        keys, notes = MINING.search_training(result, split)
        out["SEARCH_RUN"] = sid
    env, more = MINING.training_scenes(keys)
    for line in notes + more:
        print(f"note: {line}", file=sys.stderr)
    for k, v in {**env, **out}.items():
        print(f"{k}={','.join(v) if isinstance(v, list) else v}")
    return 0


# --- harness candidates (version canaries) and their gate -----------------------------------------------------------
def pins_status() -> tuple:
    """(git sha, [changed or untracked paths under pins/]) of the checkout. Refused without git."""

    def git(*args: str):
        try:
            r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return r.stdout if r.returncode == 0 else None

    sha, status = git("rev-parse", "HEAD"), git("status", "--porcelain", "--", "pins/")
    if not sha or status is None:
        raise RC.Refused("a candidate's values come from a commit of the checkout's pins/ (git rev-parse HEAD failed)")
    return sha.strip(), [line[3:] for line in status.splitlines() if line.strip()]


def home_only(region: str, environ, what: str) -> None:
    home = FW.home_region(region, environ) or region
    if home != region:
        raise RC.Refused(
            f"a harness {what} runs in the home GPU region {home}, where the registry is and where Validate "
            f"reads it: give --region {home}"
        )


def overrides_of(comp: dict, mine: dict) -> dict:
    """{pin: value} that a run with HARNESS gets from the checkout's pins.env (mine). Refused for a pin that no run can
    override (stages.py HARNESS_PINS) or a value that no run takes."""
    table = RC.stages().HARNESS_PINS
    fixed = [p for p in comp["pins"] if p not in table]
    if fixed or comp["checkpoint"]:
        raise RC.Refused(
            f"{comp['name']}: no run can override {', '.join(fixed) or 'a checkpoint'} "
            "(stacks/sfn_runner/stages.py HARNESS_PINS): a change of it needs a deploy, and its gate comes "
            f"after the deploy ({CLI} infra deploy {BASE}, the plan)"
        )
    over = SPEC.pin_values(comp, mine)["pins"]
    for p, v in over.items():
        if not re.fullmatch(table[p][2], v):
            raise RC.Refused(f"{p}={v[:80]!r} in pins/ is not a value that a run takes ({table[p][2]})")
    return over


def open_record(store, comp: dict, key: str) -> tuple:
    """(record, ETag) of a version that can become a candidate; (None, None) without one. Refused for a candidate,
    confounded or approved version (one candidate per version)."""
    rkey = L.registry_key(comp["name"], key)
    rec, etag = read_record(store, rkey)
    if rec is not None and rec["state"] in ("candidate", "confounded", "approved"):
        made = [
            e.get("run")
            for ev in rec["events"]
            for e in ev.get("evidence") or []
            if str(e.get("run") or "").startswith(CANDIDATE + "/")
        ]
        if rec["state"] != "approved":
            # a plugin candidate has no harness gate
            why = ": gate that candidate" if comp["pins"] else ": run its library driver entry, then decide on it"
        else:
            why = ": land it (the pin change, then the deploy plan)" if comp["pins"] else ""
        raise RC.Refused(
            f"{comp['name']} {key[:12]} is {rec['state']} in the registry already"
            + (f" ({made[-1]})" if made else "")
            + why
        )
    return rec, etag


# --- a trained driver plugin as a Policy candidate (docs/design/byo-models.md D6) ------------------------------------
PLUGIN_ENV = (
    "DRIVER_PLUGIN",
    "DRIVER_PLUGIN_SHA256",
    "DRIVER",
    "DRIVER_WEIGHTS",
    "DRIVER_WEIGHTS_SHA256",
    "DRIVER_DATA",
    "DRIVER_DATA_SHA256",
    "DRIVER_PLUGIN_REQUIREMENTS_SHA256",
)
WHEEL_MAX = 1 << 30  # bytes of a plugin wheel to inspect (its weights are apart)
REQUIREMENTS_MAX = 1 << 20  # bytes of its <stem>.requirements.txt


@functools.cache
def driver_plugin():
    """scripts/driver_plugin.py, for a plugin candidate (see pins)."""
    return _load("pai_driver_plugin", "scripts/driver_plugin.py")


def plugin_env(environ, bucket: str) -> dict:
    """{launch variable: value} of a plugin candidate, checked by the rules of the runner and of Validate. Refused
    otherwise."""
    DP, ST = driver_plugin(), RC.stages()
    env = {k: environ[k] for k in PLUGIN_ENV if environ.get(k)}
    errs = DP.plugin_errors(env, bucket)
    if not env.get("DRIVER_PLUGIN"):
        errs.insert(0, "DRIVER_PLUGIN: a Policy candidate names its wheel (with DRIVER_PLUGIN_SHA256 and DRIVER)")
    if not errs:
        try:
            ST.check_locations("alpasim", ST.validate_params("alpasim", env), bucket)
        except ST.InvalidInput as e:
            errs.append(str(e))
    if not env.get("DRIVER_WEIGHTS"):
        errs.append("DRIVER_WEIGHTS: a Policy candidate names its weights (one object, with DRIVER_WEIGHTS_SHA256)")
    errs += [
        f"{k}: one object, not a prefix: a Policy version pins its bytes ({k}_SHA256)"
        for k in ("DRIVER_WEIGHTS", "DRIVER_DATA")
        if env.get(k, "").endswith("/")
    ]
    if errs:
        raise RC.Refused("; ".join(DP.printable(e) for e in errs[:4]))
    SPEC.plugin_values(env)  # every sha256 that the version needs
    return env


def plugin_types(environ, env: dict) -> list:
    """TYPES of a plugin candidate's launches ([] for the plugin default), checked as `launch alpasim --types` does."""
    ST, types = RC.stages(), (environ.get("TYPES") or "").split()
    try:
        got = ST.instance_types("alpasim", env, types or None)
    except ST.InvalidInput as e:
        raise RC.Refused(f"TYPES: {e}") from None
    return got if types else []


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def plugin_object(here: Bucket, uri: str, pin: str) -> tuple:
    """(HeadObject facts, the line of its check) of one plugin object. Refused when missing or its full-object checksum
    is not its pin; a composite or missing one passes, as the runner checks each download."""
    got = here.store.head(uri.removeprefix(f"s3://{here.name}/"))
    if got is None:
        raise RC.Refused(f"{uri} is not there (upload it first: docs/nurec-alpasim-extras.md §6)")
    rc, line = driver_plugin().s3_checksum(str(got.get("checksum") or "None"), str(got.get("type") or "None"), pin)
    if rc:
        raise RC.Refused(f"{uri}: {line} (a wrong pin, or the object was replaced)")
    return got, line


def plugin_wheel(here: Bucket, env: dict, head: tuple) -> tuple:
    """(the wheel's facts, the plan's lines) of a plugin candidate: download, pin check and inspection, which runs no
    code of it. The runner's configs step refuses a wheel without <configs>/driver/<DRIVER>.yaml."""
    DP, whl = driver_plugin(), env["DRIVER_PLUGIN"]
    got, line = head
    if isinstance(got.get("size"), int) and got["size"] > WHEEL_MAX:
        raise RC.Refused(f"{whl}: larger than {WHEEL_MAX >> 20} MiB (a wheel holds code; weights go apart)")
    lines = [f"wheel {whl}: {line}"]
    req = whl.removesuffix(".whl") + ".requirements.txt"
    pin = env.get("DRIVER_PLUGIN_REQUIREMENTS_SHA256")
    with tempfile.TemporaryDirectory(prefix="pai-plugin-candidate-") as d:
        path = Path(d) / whl.rsplit("/", 1)[1]
        here.store.download(whl.removeprefix(f"s3://{here.name}/"), path, WHEEL_MAX)
        sha = _sha_file(path)
        if sha != env["DRIVER_PLUGIN_SHA256"]:
            raise RC.Refused(
                f"{path.name} has sha256 {sha}, not DRIVER_PLUGIN_SHA256 (a wrong pin, or a replaced wheel)"
            )
        try:
            info, errs = DP.inspect_wheel(str(path))
        # RuntimeError: an encrypted member or another compression method
        except (zipfile.BadZipFile, OSError, ValueError, EOFError, RuntimeError) as e:
            info, errs = None, [f"{path.name}: unreadable member ({e})"]
        if errs:
            raise RC.Refused("the wheel is refused: " + "; ".join(DP.printable(e) for e in errs[:4]))
        config = f"{info['configs_dir']}driver/{env['DRIVER']}.yaml"
        with zipfile.ZipFile(path) as zf:
            if config not in zf.namelist():
                raise RC.Refused(f"{path.name} has no {config}: DRIVER={env['DRIVER']} is not a driver config of it")
        lines.append(
            f"  {DP.printable(info['dist'])}=={DP.printable(info['version'])} (licence "
            f"{DP.printable(info['license'])}): inspected, no code of it ran; models "
            f"{', '.join(sorted(info['models']))}"
            + (f"; post_eval hooks {', '.join(info['post_eval'])}" if info["post_eval"] else "")
        )
        if pin:
            _, line = plugin_object(here, req, pin)
            rpath = Path(d) / "requirements.txt"
            here.store.download(req.removeprefix(f"s3://{here.name}/"), rpath, REQUIREMENTS_MAX)
            if _sha_file(rpath) != pin:
                raise RC.Refused(f"{req} has another sha256 than DRIVER_PLUGIN_REQUIREMENTS_SHA256")
            _, errs = DP.parse_requirements(rpath.read_text(encoding="utf-8", errors="replace"))
            if errs:
                raise RC.Refused(f"{req} is refused: " + "; ".join(DP.printable(e) for e in errs[:4]))
            lines.append(f"requirements {req}: {line}")
        elif here.store.head(req.removeprefix(f"s3://{here.name}/")) is not None:
            raise RC.Refused(
                f"{req} is next to the wheel: give its sha256 (--driver-plugin-requirements-sha256), so that "
                "the version names it"
            )
        else:
            lines.append(f"requirements: none ({req.rsplit('/', 1)[1]} is not there)")
    return info, lines


def trained_on(here: Bucket, ref: str) -> dict:
    """The Policy export of DATASET_REF that a candidate trained on, opened with its manifest sha256 and criteria.json.
    Refused otherwise."""
    PF, DV = policy_failures(), dataset_version()
    m = DV.ref_re(PF.KIND).fullmatch(ref or "")
    if not m or not m.group(2) or not m.group(3):
        raise RC.Refused(
            f"TRAINED_ON={str(ref)[:120]!r}: the DATASET_REF of a Policy export "
            f"({PF.KIND}/<name>@v<NNN>#sha256:<manifest sha256>, as {CLI} flywheel export policy prints it)"
        )
    name, n, sha = m.group(1), int(m.group(2)), m.group(3)
    prefix = L.dataset_prefix(PF.KIND, name, n)

    def get(key: str):
        got = here.store.get(key, limit=PF.MAX_MANIFEST)
        return None if got is None else got[0]

    try:
        DV.open_version(here.store, prefix, expect_sha256=sha, recorded_by="TRAINED_ON", manifest_max=PF.MAX_MANIFEST)
        got = PF.open_version(get, prefix)
    except (DV.Refused, PF.Refused) as e:
        raise RC.Refused(f"TRAINED_ON: {e}") from None
    done = here.store.head(prefix + DV.DONE)
    return {
        "ref": DV.ref(PF.KIND, name, n, sha),
        "dataset": f"s3://{here.name}/{prefix}",
        "manifest_sha256": sha,
        "criteria_sha256": got["version"]["criteria_sha256"],
        "rows": len(got["rows"]),
        "complete_at": _modified(done, f"s3://{here.name}/{prefix}{DV.DONE}"),
    }


def _modified(head: dict | None, uri: str) -> str:
    """The S3 LastModified of Store.head facts, as UTC ISO 8601. Refused when it does not read (fail closed)."""
    t = (head or {}).get("modified")
    if not isinstance(t, dt.datetime) or t.tzinfo is None:
        raise RC.Refused(f"{uri}: its S3 LastModified does not read, so its time is not known")
    return t.astimezone(dt.timezone.utc).isoformat(timespec="seconds")


def trained_after(trained: dict, heads: dict) -> list:
    """The plan's lines: each of heads ({name: (S3 URI, Store.head facts)}) must be newer than the export's COMPLETE,
    so that its criteria existed first. Refused otherwise. That the trainer read no row before the export is the
    operator's word: no S3 time shows it (docs/design/byo-models.md D5)."""
    done = trained["complete_at"]
    for k, (uri, head) in heads.items():
        at = _modified(head, uri)
        if dt.datetime.fromisoformat(at) <= dt.datetime.fromisoformat(done):
            raise RC.Refused(
                f"{k}={uri}: its S3 LastModified {at} is not newer than the COMPLETE of {trained['ref']} ({done}): "
                "the files of a candidate come from a training on an export that sealed its criteria first (export, "
                "train on that version, then upload)"
            )
    return [
        f"its COMPLETE ({done}) is older than the wheel and the weights (S3 LastModified); that the trainer read no "
        "row before the export is your word"
    ]


def plugin_candidate(spec: dict, comp: dict, here: Bucket, lake: Bucket, region: str, environ, dry: bool) -> int:
    """candidate of a driver_plugin component: a trained plugin, its weights and data, and the export that it trained
    on (docs/design/byo-models.md D6). Every read comes before the first write."""
    note, retry = (FW.text(n, environ.get(n.upper()) or None) for n in ("note", "retry"))
    if environ.get("ALLOW_MULTIPLE") == "1":
        raise RC.Refused("--allow-multiple is for a candidate of pins: a plugin candidate moves one component")
    env = plugin_env(environ, here.name)
    values = SPEC.plugin_values(env)
    key = SPEC.version_key(values)
    types = plugin_types(environ, env)
    rec, etag = open_record(here.store, comp, key)
    base = rec or FW.new_record(comp, key, {"from": "candidate", "run": f"{CANDIDATE}/<run-id>"}, spec)
    # the registry's refusals before any read of the objects
    FW.decide(base, "candidate", evidence=[{"run": f"{CANDIDATE}/<run-id>", "verdict": None}], at=FW.now(), retry=retry)
    # the small reads refuse before the wheel's download
    trained = trained_on(here, environ.get("TRAINED_ON", ""))
    heads = {
        k: plugin_object(here, env[k], env[f"{k}_SHA256"])
        for k in ("DRIVER_PLUGIN", "DRIVER_WEIGHTS", "DRIVER_DATA")
        if k in env
    }
    order = trained_after(trained, {k: (env[k], heads[k][0]) for k in ("DRIVER_PLUGIN", "DRIVER_WEIGHTS")})
    weights = [heads[k][1] for k in ("DRIVER_WEIGHTS", "DRIVER_DATA") if k in heads]
    info, lines = plugin_wheel(here, env, heads["DRIVER_PLUGIN"])
    pre = "[dry-run] " if dry else ""
    rkey = L.registry_key(comp["name"], key)
    print(
        f"{pre}candidate {comp['name']} {key[:12]}: {base['state'] or 'no record'} -> candidate; the driver plugin "
        f"{values['driver']} (artefact driver_plugin)"
    )
    for line in [*lines, *(f"{k.lower()} {env[k]}: {w}" for k, w in zip(("DRIVER_WEIGHTS", "DRIVER_DATA"), weights))]:
        print(f"{pre}  {line}")
    if "DRIVER_DATA" not in env:
        print(f"{pre}  driver_data: none (the version names it null)")
    print(
        f"{pre}  instance types {' '.join(types or RC.stages().instance_types('alpasim', env))}"
        + (" (--types" if types else " (the default of a plugin")
        + "; candidate.json keeps them, not the version key: the library launches of the candidate take them)"
    )
    print(
        f"{pre}  trained on {trained['ref']}: {trained['rows']} row(s); its criteria.json "
        f"(sha256 {trained['criteria_sha256'][:12]}) was sealed before training"
    )
    for line in order:
        print(f"{pre}    {line}")
    print(
        f"{pre}record: s3://{here.name}/{rkey}: candidate, its evidence the candidate run ({'If-Match' if etag else 'If-None-Match'})"
    )
    if dry:
        _plan_end(CANDIDATE, "candidate.json", here, lake)
        return 0
    doc = {
        "v": 1,
        "component": comp["name"],
        "artefact": "driver_plugin",
        "version_key": key,
        "state": "candidate",
        "values": values,
        "plugin": env,
        # not a value of the version: a launch on other GPUs runs the same bytes
        "types": types,
        "wheel": {k: info[k] for k in ("dist", "version", "license", "models", "scorers", "post_eval")},
        "trained_on": trained,
        "spec": {k: spec[k] for k in ("name", "version", "sha256")},
        "note": note,
    }
    records = [
        ["param", "component", comp["name"]],
        ["param", "version_key", key],
        ["param", "state", "candidate"],
        ["param", "artefact", "driver_plugin"],
        ["param", "driver", values["driver"]],
        # under the input names of a plugin launch (scripts/driver_plugin.sh)
        *(
            ["input", uri, name, f"sha256:{sha}"]
            for uri, name, sha in (
                (env["DRIVER_PLUGIN"], "driver_plugin", env["DRIVER_PLUGIN_SHA256"]),
                (env["DRIVER_WEIGHTS"], "driver_weights", env["DRIVER_WEIGHTS_SHA256"]),
                (env.get("DRIVER_DATA"), "driver_data", env.get("DRIVER_DATA_SHA256")),
                (
                    env["DRIVER_PLUGIN"].removesuffix(".whl") + ".requirements.txt",
                    "driver_plugin_requirements",
                    env.get("DRIVER_PLUGIN_REQUIREMENTS_SHA256"),
                ),
            )
            if sha
        ),
        ["input", f"{trained['dataset']}manifest.jsonl", "trained_on", f"sha256:{trained['manifest_sha256']}"],
    ]
    rid = save_run(CANDIDATE, "flywheel candidate create", here, lake, region, "candidate.json", doc, records, {})
    ev = {
        "run": f"{CANDIDATE}/{rid}",
        "uri": f"s3://{here.name}/{L.run_prefix(CANDIDATE, rid, 'artifacts')}",
        "verdict": None,
    }
    new = {**base, "values_ref": {"from": "candidate", "run": f"{CANDIDATE}/{rid}"}} if rec is None else base
    try:
        _write(here.store, rkey, FW.decide(new, "candidate", evidence=[ev], at=FW.now(), note=note, retry=retry), etag)
    except (RC.PreconditionFailed, RC.Conflict):
        print(
            f"ERROR: {rkey} changed since it was read: {CANDIDATE}/{rid} has no record: run the plan again "
            f"({CLI} flywheel candidate create {comp['name']} …)",
            file=sys.stderr,
        )
        return 1
    print(f"{comp['name']} {key[:12]}: candidate ({CANDIDATE}/{rid})")
    print(
        f"next: a scenario library with the driver entry {{driver: {values['driver']}, policy_candidate: {rid}}} "
        f"({CLI} launch alpasim-batch <library.yaml>, the plan; docs/nurec-alpasim-extras.md §4), then "
        f"{CLI} flywheel registry approve {comp['name']} {CANDIDATE}/{rid} --evidence alpasim-batch/<run-id> (the plan)"
    )
    return 0


def candidate(spec: dict, here: Bucket, lake: Bucket, region: str, environ, dry: bool) -> int:
    comp = SPEC.component(spec, environ.get("COMPONENT", ""))
    given = [k for k in (*PLUGIN_ENV, "TYPES", "TRAINED_ON") if environ.get(k)]
    if comp["artefact"] == "driver_plugin":
        return plugin_candidate(spec, comp, here, lake, region, environ, dry)
    if given:
        raise RC.Refused(
            f"{', '.join(given)}: the values of a driver plugin, for a component with artefact: driver_plugin "
            f"(not {comp['name']})"
        )
    if not comp["pins"]:
        raise RC.Refused(
            f"{comp['name']}: an artefact component ({comp['artefact']}) has no harness candidate: approve "
            "the AlpaGym run with the batch that evaluated it"
        )
    note, retry = (FW.text(n, environ.get(n.upper()) or None) for n in ("note", "retry"))
    sha, dirty = pins_status()
    if dirty:
        raise RC.Refused(
            f"pins/ has {len(dirty)} uncommitted or untracked change(s) ({', '.join(dirty[:5])}"
            f"{' …' if len(dirty) > 5 else ''}): commit them, so that the candidate's values are a commit's"
        )
    deployed, _ = deployed_pins(here.store)
    if deployed is None:
        raise RC.Refused(
            f"s3://{here.name}/{FW.PINS_ENV_KEY} is not there: deploy {BASE} first ({CLI} infra deploy {BASE})"
        )
    mine = FW.pins_env(pins().env_file())
    over = overrides_of(comp, mine)
    key, live = SPEC.version_key({"pins": over}), live_key(comp, deployed)
    if key == live:
        raise RC.Refused(
            f"{comp['name']}: its pins in pins/ equal the deployed ones (version {key[:12]}): change them "
            "in pins/ and commit, then make the candidate"
        )
    for name in (over.get("ALPASIM_PATCHES") or "").split():
        if here.store.get(PATCHES_KEY + name, limit=1) is None:
            raise RC.Refused(
                f"s3://{here.name}/{PATCHES_KEY}{name} is not deployed: a new patch file comes with a deploy "
                f"first ({CLI} infra deploy {BASE}, the plan; it changes nothing for the live version, "
                "whose list does not name it)"
            )
    others = [
        c["name"]
        for c in spec["components"]
        if c["pins"] and c["name"] != comp["name"] and live_key(c, deployed) != live_key(c, mine)
    ]
    if others and environ.get("ALLOW_MULTIPLE") != "1":
        raise RC.Refused(
            f"the pins of {', '.join(others)} also differ from the deployed ones: one change per Meta cycle; "
            "--allow-multiple records this version confounded (its landing deploy moves more than one "
            "component, so its result is never attributed to one)"
        )
    state = "confounded" if others else "candidate"
    rkey = L.registry_key(comp["name"], key)
    rec, etag = open_record(here.store, comp, key)
    base = rec or FW.new_record(comp, key, {"pins_sha256": mine.get("PIN_SOURCE_SHA256"), "from": "candidate"}, spec)
    # the registry's refusals before any write
    FW.decide(
        base, state, evidence=[{"run": f"{CANDIDATE}/<run-id>", "verdict": None}], at=FW.now(), note=note, retry=retry
    )
    stages_of = sorted({RC.stages().HARNESS_PINS[p][0] for p in over})
    pre = "[dry-run] " if dry else ""
    print(
        f"{pre}candidate {comp['name']} {key[:12]} (live {str(live)[:12]}): {base['state'] or 'no record'} -> {state}; "
        f"the values of pins/ at commit {sha[:12]}"
    )
    for p in comp["pins"]:
        old = deployed.get("PIN_" + p)
        print(f"{pre}  {p}: {'-' if old is None else old} -> {over[p]}" + (" (unchanged)" if old == over[p] else ""))
    if others:
        print(f"{pre}  also changed in pins/: {', '.join(others)} (confounded: its landing deploy moves them too)")
    print(
        f"{pre}a run of {' and '.join(stages_of)} with HARNESS=<run-id> gets these values as its pin overrides and "
        "nothing else; the runner scripts stay the deployed ones (a scripts/ change needs a deploy)"
    )
    print(
        f"{pre}record: s3://{here.name}/{rkey}: {state}, its evidence the candidate run "
        f"({'If-Match' if etag else 'If-None-Match'})"
    )
    if dry:
        _plan_end(CANDIDATE, "candidate.json", here, lake)
        return 0
    doc = {
        "v": 1,
        "component": comp["name"],
        "version_key": key,
        "live_version_key": live,
        "state": state,
        "pins": comp["pins"],
        "overrides": over,
        "live": {p: deployed.get("PIN_" + p) for p in comp["pins"]},
        "also_changed": others,
        "git_sha": sha,
        "spec": {k: spec[k] for k in ("name", "version", "sha256")},
        "note": note,
    }
    records = [["param", "component", comp["name"]], ["param", "version_key", key], ["param", "state", state]]
    rid = save_run(CANDIDATE, "flywheel candidate create", here, lake, region, "candidate.json", doc, records, {})
    ev = {
        "run": f"{CANDIDATE}/{rid}",
        "uri": f"s3://{here.name}/{L.run_prefix(CANDIDATE, rid, 'artifacts')}",
        "verdict": None,
    }
    try:
        _write(here.store, rkey, FW.decide(base, state, evidence=[ev], at=FW.now(), note=note, retry=retry), etag)
    except (RC.PreconditionFailed, RC.Conflict):
        print(
            f"ERROR: {rkey} changed since it was read: {CANDIDATE}/{rid} has no record, so no run takes it: run the "
            f"plan again ({CLI} flywheel candidate create {comp['name']})",
            file=sys.stderr,
        )
        return 1
    print(f"{comp['name']} {key[:12]}: {state} ({CANDIDATE}/{rid})")
    if comp["library"] and stages_of == ["alpasim"]:
        print(f"next: {CLI} flywheel gate {comp['name']} --candidate {CANDIDATE}/{rid} (the plan)")
    else:
        print(f"next: {CLI} launch {stages_of[0]} --harness {rid} (the plan): this component has no gate")
    return 0


def gate_library(comp: dict) -> Path:
    """The library that gates comp. Refused without one, or for pins that are not AlpaSim's."""
    stages_of = {RC.stages().HARNESS_PINS.get(p, ("",))[0] for p in comp["pins"] or ()}
    if not comp.get("library_file") or stages_of != {"alpasim"}:
        raise RC.Refused(
            f"{comp['name']}: a gate runs the component's scenario library with HARNESS on AlpaSim; "
            "a component without a library, or whose pins are not AlpaSim's (a reconstructor), has no gate: a "
            "reconstructor is approved after its deploy, with a batch of its scenes against a batch of the approved "
            f"version ({CLI} pipeline library <library> --baseline alpasim-batch/<run-id>, the plan)"
        )
    return Path(comp["library_file"])


def batch_mod():
    """scripts/alpasim_batch.py, loaded on first use."""
    return _load("pai_alpasim_batch", "scripts/alpasim_batch.py")


def run_batch(argv: list, env: dict | None = None) -> int:
    """The exit code of one scripts/alpasim_batch.py call with this Python (sys.executable)."""
    # nosemgrep: dangerous-subprocess-use-audit - sys.executable with this checkout's alpasim_batch.py, no shell
    return subprocess.run([sys.executable, "-I", str(BATCH_PY), *argv], cwd=ROOT, env=env).returncode


def candidate_run(here: Bucket, ref: str, comp: dict) -> tuple:
    """(run ID, candidate.json) of a flywheel-candidate run of comp. Refused otherwise."""
    try:
        _, cid = L.parse_run_ref(ref, CANDIDATE)
    except ValueError as e:
        raise RC.Refused(f"CANDIDATE: {e}") from None
    doc, _ = _doc(here.store, RC.stages().harness_doc_key(cid), "candidate.json of the candidate")
    if not isinstance(doc, dict) or doc.get("component") != comp["name"] or not FW.is_key(doc.get("version_key")):
        raise RC.Refused(f"{CANDIDATE}/{cid} is not a candidate of {comp['name']}")
    return cid, doc


def deployed_harness(store, pins_sha: str | None) -> tuple | None:
    """(scripts_sha256, PIN_SOURCE_SHA256) that a launch on this deploy records; None when one cannot be read."""
    build = _json(store, BUILD_KEY)
    scripts = build.get("scripts_sha256") if isinstance(build, dict) else None
    ok = all(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x) for x in (scripts, pins_sha))
    return (scripts, pins_sha) if ok else None


def same_decode(here: Bucket, rj: dict, cpu_decode: bool) -> bool:
    """Whether every launch of a batch asked for this image decode: a gate compares batches of one decode only."""

    def read(rid: str) -> dict | None:
        doc = _launch(here.store)(rid)
        if not isinstance(doc, dict):
            return None
        req = doc.get("request") if isinstance(doc.get("request"), dict) else {}
        params = req.get("params") if isinstance(req.get("params"), dict) else {}
        return {"harness": {"cpu_decode": params.get("CPU_DECODE") == "1"}}

    return FW.ran_harness(rj, {"cpu_decode": cpu_decode}, read)


def on_harness(here: Bucket, rj: dict, harness: tuple | None) -> bool:
    """Whether every launch of a batch recorded these harness digests: the relative gate's identity check does not
    cover a deploy that changed the runner scripts or another component's pins."""
    return harness is not None and FW.ran_harness(
        rj, dict(zip(("scripts_sha256", "pins_sha256"), harness)), _launch(here.store)
    )


def reusable_baseline(
    here: Bucket, live_rec: dict, lib_sha: str, harness: tuple | None, cpu_decode: bool = False
) -> str | None:
    """The newest PASS or GO alpasim-batch of the live version's approval that matches this gate's library, contract,
    decode and harness; None: the gate runs a new baseline."""
    runs = {
        e.get("run")
        for ev in live_rec["events"]
        if ev.get("state") == "approved"
        for e in ev.get("evidence") or []
        if e.get("verdict") in FW.PASSING
    }
    for ref in sorted((r for r in runs if isinstance(r, str) and r.startswith("alpasim-batch/")), reverse=True):
        rid = ref.split("/", 1)[1]
        if not L.RUN_ID_RE.fullmatch(rid):
            continue
        rj = _json(here.store, L.run_prefix("alpasim-batch", rid, "artifacts") + "run.json")
        h = (rj or {}).get("harness") if isinstance((rj or {}).get("harness"), dict) else {}
        if (
            isinstance(rj, dict)
            and (rj.get("params") or {}).get("library_sha256") == lib_sha
            and str(h.get("metric_contract")) == str(MINING.CONTRACT["version"])
            and not h.get("candidate")
            and on_harness(here, rj, harness)
            and same_decode(here, rj, cpu_decode)
        ):
            return rid
    return None


def _local(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _batch_id(d: Path) -> str | None:
    rid = (_local(d / "run.json") or {}).get("run_id") or (_local(d / "gates.json") or {}).get("run_id")
    return rid if isinstance(rid, str) and L.RUN_ID_RE.fullmatch(rid) else None


def gate_states(rel) -> list:
    """Each metric of a relative gate.json as its state, pairs, scenarios and flip counts: no value."""
    out = []
    for m in (rel or {}).get("metrics") or []:
        f = m.get("flips") or {}
        out.append(
            {
                "metric": m.get("metric"),
                "tier": m.get("tier"),
                "stat": m.get("stat"),
                "pairs": m.get("pairs"),
                **{k: m[k] for k in ("scenarios", "indicative") if k in m},
                "state": m.get("state"),
                "pass_to_fail": len(f.get("pass_to_fail") or []),
                "fail_to_pass": len(f.get("fail_to_pass") or []),
            }
        )
    return out


def gate_warm_up(rel) -> dict | None:
    """warm_up of a relative gate.json (seconds per side, same, missing sides); None when it has none in that form."""
    w = rel.get("warm_up") if isinstance(rel, dict) else None
    if not (
        isinstance(w, dict)
        and w.get("same") in (True, False, None)
        and all(
            isinstance(w.get(s), list) and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in w[s])
            for s in ("baseline", "candidate")
        )
        and isinstance(w.get("missing"), list)
    ):
        return None
    return {
        **{k: w[k] for k in ("baseline", "candidate", "same")},
        "missing": [s for s in ("baseline", "candidate") if s in w["missing"]],
    }


def gate_graded_by(rel) -> dict | None:
    """graded_by of a relative gate.json ({side: {driver: "plugin"}}); None when it has none in that form."""
    g = rel.get("graded_by") if isinstance(rel, dict) else None
    if not (isinstance(g, dict) and all(isinstance(g.get(s), dict) for s in ("baseline", "candidate"))):
        return None
    plugin = MINING.AL.PLUGIN_GRADED
    return {
        s: {d: plugin for d, by in sorted(g[s].items()) if isinstance(d, str) and by == plugin}
        for s in ("baseline", "candidate")
    }


def one_pair(base_dir: Path, cand_dir: Path) -> tuple | None:
    """(baseline launch, candidate launch) run IDs of the first scenario, driver and repeat that both batches ran OK."""
    b, c = (_local(d / "runs.json") or [] for d in (base_dir, cand_dir))

    def ok(r) -> bool:
        return isinstance(r, dict) and r.get("status") == "OK" and bool(L.RUN_ID_RE.fullmatch(str(r.get("run_id"))))

    for r in filter(ok, c):
        x = next(
            (
                x
                for x in filter(ok, b)
                if (x.get("scenario"), x.get("driver"), x.get("repeat"))
                == (r.get("scenario"), r.get("driver"), r.get("repeat"))
            ),
            None,
        )
        if x:
            return x["run_id"], r["run_id"]
    return None


def pair_diff(here: Bucket, pair) -> dict:
    """runs diff of one baseline and one candidate launch's run.json: no value."""
    if pair is None:
        return {"pair": None, "verdict": None, "changes": [], "line": "no scenario ran OK in both batches"}
    docs = [_json(here.store, L.run_prefix("alpasim", rid, "artifacts") + "run.json") for rid in pair]
    refs = {"baseline": f"alpasim/{pair[0]}", "candidate": f"alpasim/{pair[1]}"}
    if not all(isinstance(d, dict) for d in docs):
        return {"pair": refs, "verdict": None, "changes": [], "line": "a run.json of the pair is not readable"}
    d = RD.diff_records(*docs)
    return {"pair": refs, "verdict": d["verdict"], "changes": d["changes"], "line": d["line"]}


def gate_lines(doc: dict) -> list:
    """What a gate prints: states, counts and IDs, never a value (R-CONF)."""
    b, c = doc["baseline"], doc["candidate_batch"]
    lines = [
        f"gate {doc['component']} {doc['version_key'][:12]} ({doc['candidate']}): {doc['verdict']}",
        f"  baseline {b['run'] or '-'} ({'reused: an approval of the live version names it' if b['reused'] else 'new'}"
        f"), candidate {c['run'] or '-'} (HARNESS); library {doc['library']['name']} v{doc['library']['version']}",
    ]
    for m in doc["metrics"]:
        flips = (
            f", flips {m['pass_to_fail']} pass->fail / {m['fail_to_pass']} fail->pass"
            if m["pass_to_fail"] or m["fail_to_pass"]
            else ""
        )
        over = MINING.AL.scenarios_text(m)
        lines.append(
            f"  {m['metric']} ({m['tier']}, {m['stat']}): {m['state']}, {m['pairs']} pairs"
            f"{f' ({over})' if over else ''}{flips}"
        )
    d = doc.get("diff") or {}
    if d.get("pair"):
        lines.append(f"  runs diff {d['pair']['baseline']} {d['pair']['candidate']}: {d['line']}")
    # the gate's evidence is only as good as the plugins' code
    graded = MINING.AL.graded_line({"graded_by": gate_graded_by(doc)})
    if graded:
        lines.append("  " + graded)
    # a simulator candidate can change the warm-up, so it only warns: its deltas are not the driver's alone
    w = gate_warm_up(doc)
    if w and MINING.AL.warm_up_warns(w):
        lines.append("  WARNING: " + MINING.AL.warm_up_line(w))
    return lines


def gate_next(doc: dict, rid: str) -> str:
    """The plan of the owner's decision, never with --yes: approve on GO, else reject."""
    comp, key, ev = doc["component"], doc["version_key"], f"{GATE}/{rid}"
    if doc["state"] == "confounded":
        return (
            f"note: {comp} {key[:12]} is confounded (another component changed too): the registry approves no "
            f"confounded version; next: {CLI} flywheel registry reject {comp} {key} --evidence {ev} --note TEXT "
            "(the plan), then a candidate of one change"
        )
    if doc["verdict"] == "GO":
        return f"next: the owner decides: {CLI} flywheel registry approve {comp} {key} --evidence {ev} (the plan)"
    return (
        f"next: the owner decides: {CLI} flywheel registry reject {comp} {key} --evidence {ev} --note TEXT (the "
        "plan); an approval of it needs --override TEXT"
    )


def gate(spec: dict, here: Bucket, lake: Bucket, region: str, environ, dry: bool) -> int:
    comp = SPEC.component(spec, environ.get("COMPONENT", ""))
    lib = gate_library(comp)
    cid, cdoc = candidate_run(here, environ.get("CANDIDATE", ""), comp)
    key = cdoc["version_key"]
    rkey = L.registry_key(comp["name"], key)
    rec, _ = read_record(here.store, rkey)
    if rec is None or rec["state"] not in ("candidate", "confounded"):
        raise RC.Refused(
            f"{comp['name']} {key[:12]} is {rec['state'] if rec else 'not in the registry'}: a gate takes a "
            "candidate (or confounded) version"
        )
    deployed, pins_sha = deployed_pins(here.store)
    if deployed is None or FW.pins_env(pins().env_file()) != deployed:
        raise RC.Refused(
            f"the checkout's pins/ are not the deployed s3://{here.name}/{FW.PINS_ENV_KEY}: every launch of "
            "the gate compares them; check out the deployed commit (the candidate's values come from its "
            f"candidate.json, commit {str(cdoc.get('git_sha'))[:12]})"
        )
    live = live_key(comp, deployed)
    live_rec = read_record(here.store, L.registry_key(comp["name"], live))[0] if live else None
    if not live_rec or live_rec["state"] != "approved":
        raise RC.Refused(
            f"the live version of {comp['name']} ({str(live)[:12]}) is not approved: a gate compares with "
            f"the approved version ({CLI} flywheel registry check)"
        )
    lib_sha = SPEC.sha256_file(lib)
    cpu_decode = environ.get("CPU_DECODE") == "1"  # run_batch's environment gives it to every launch
    reused = reusable_baseline(here, live_rec, lib_sha, deployed_harness(here.store, pins_sha), cpu_decode)
    AB = batch_mod()
    items = AB.load_batch(lib)
    runs = AB.expand(items)
    library = AB.load_library(lib, items, runs)
    if not (library and library.get("policy")):
        raise RC.Refused(f"{lib.name}: no gate_policy: block (the relative gate against the approved version)")
    pairs = sum(max(int(r["requested_rollouts"] or 1), 1) for r in runs if not r["consistency"])
    pre = "[dry-run] " if dry else ""
    print(
        f"{pre}gate {comp['name']} {key[:12]} ({cdoc.get('state')}; {CANDIDATE}/{cid}) against the approved live "
        f"version {live[:12]} on {library['name']} v{library['version']} ({lib.name}, sha256 {lib_sha[:12]})"
    )
    print(
        f"{pre}baseline: "
        + (
            f"alpasim-batch/{reused} (an approval of the live version names it: PASS or GO, this "
            "library file and metric contract, the deployed scripts and pins)"
            if reused
            else f"a new batch of {len(runs)} launch(es) on the deployed version"
        )
    )
    print(
        f"{pre}candidate: a batch of {len(runs)} launch(es) with HARNESS={cid} (its pins: "
        f"{', '.join(sorted(cdoc.get('overrides') or {}))}); up to {pairs} pair(s) per metric"
        + (f": fewer than {AB.L.P.MIN_PAIRS}, so the verdict is INCONCLUSIVE" if pairs < AB.L.P.MIN_PAIRS else "")
    )
    print(
        f"{pre}image decode: {'the CPU' if cpu_decode else 'the default of AlpaSim'}, in both batches\n"
        f"{pre}the first launch of a new AlpaSim commit builds its image on the GPU instance (more GPU time; the build "
        "stops after 60 min), then caches it in ECR for the later launches; the runner scripts stay the deployed ones"
    )
    if dry:
        sys.stdout.flush()  # the plan lines before the batch's own
        if run_batch([str(lib), "--plan", "--harness", cid, *(["--baseline", reused] if reused else [])]):
            raise RC.Refused("the batch's plan refused it (above)")
        RC.check_clock(lake.store, RC.stages().CLOCK_SKEW_S)
        print(
            f"[dry-run] then: a run ID from scripts/run_catalog.py allocate (s3://{lake.name}/catalog/runs/), "
            f"{'' if reused else 'the baseline batch, then '}the candidate batch (each launch bills its GPU), "
            f"gate.json and run.json in s3://{here.name}/runs/stage={GATE}/…; nothing was written"
        )
        return 0

    out = {}

    def prepare(rid: str) -> dict:
        d = GATE_OUT / rid
        d.mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items() if k not in ("HARNESS", "DRY_RUN")}
        base_dir, rc_b, bid = d / "baseline", None, reused
        print(f"gate run {GATE}/{rid}: its batches in {d}/", flush=True)
        if not reused:
            rc_b = run_batch([str(lib), "--region", region, "--out", str(base_dir), "--no-values"], env)
            bid = _batch_id(base_dir)
            if rc_b not in BATCH_DONE or bid is None:
                raise Unsaved(f"the baseline batch did not complete (exit {rc_b}): no candidate batch, no gate.json")
        rc_c = run_batch(
            [
                str(lib),
                "--region",
                region,
                "--out",
                str(d / "candidate"),
                "--no-values",
                "--harness",
                cid,
                "--baseline",
                str(base_dir) if not reused else reused,
            ],
            env,
        )
        cbid = _batch_id(d / "candidate")
        verdict = GATE_EXIT.get(rc_c, "FAILED")
        pair = one_pair(d / "candidate" / "baseline" if reused else base_dir, d / "candidate")
        rel = _local(d / "candidate" / "gate.json")
        doc = {
            "component": comp["name"],
            "version_key": key,
            "candidate": f"{CANDIDATE}/{cid}",
            "state": rec["state"],
            "live_version_key": live,
            "library": {"name": library["name"], "version": library["version"], "sha256": lib_sha, "file": lib.name},
            "contract": MINING.CONTRACT["version"],
            "min_pairs": AB.L.P.MIN_PAIRS,
            "baseline": {"run": f"alpasim-batch/{bid}" if bid else None, "reused": bool(reused), "exit_code": rc_b},
            "candidate_batch": {"run": f"alpasim-batch/{cbid}" if cbid else None, "exit_code": rc_c},
            "verdict": verdict,
            "metrics": gate_states(rel),
            "warm_up": gate_warm_up(rel),
            "graded_by": gate_graded_by(rel),
            "values": (
                f"s3://{here.name}/{L.run_prefix('alpasim-batch', cbid, 'artifacts')}gate.json" if cbid else None
            ),
            "diff": pair_diff(here, pair),
        }
        (d / "gate.json").write_text(json.dumps({**doc, "run_id": rid}, indent=1) + "\n", encoding="utf-8")
        out.update(doc=doc, dir=d, rc=rc_c)
        records = [
            ["param", "component", comp["name"]],
            ["param", "version_key", key],
            ["param", "candidate", f"{CANDIDATE}/{cid}"],
            ["param", "library_sha256", lib_sha],
            *(
                ["parent", "alpasim-batch", x, f"s3://{here.name}/{L.run_prefix('alpasim-batch', x, 'artifacts')}"]
                for x in (bid, cbid)
                if x
            ),
            ["parent", CANDIDATE, cid, f"s3://{here.name}/{L.run_prefix(CANDIDATE, cid, 'artifacts')}"],
        ]
        return {"doc": doc, "records": records, "exit_code": 0 if rc_c in GATE_EXIT else 1}

    rid = save_run(
        GATE,
        "flywheel gate",
        here,
        lake,
        region,
        "gate.json",
        {"v": 1},
        [],
        {},
        prepare=prepare,
        wait_min=GATE_WAIT_MIN,
    )
    for line in gate_lines(out["doc"]):
        print(line)
    print(f"local: {out['dir']}/ (the values: {CLI} ui, or gate.md of the candidate batch)")
    print(gate_next(out["doc"], rid))
    return out["rc"] if out["rc"] in GATE_EXIT else 1


def gate_report(spec: dict, environ) -> int:
    """REPORT=<gate folder>: the gate again on its local batches with the library as it is now; it writes only
    <folder>/report-<UTC>/."""
    comp = SPEC.component(spec, environ.get("COMPONENT", ""))
    lib = gate_library(comp)
    d = Path(environ["REPORT"])
    local = _local(d / "gate.json")
    if not isinstance(local, dict) or local.get("component") != comp["name"]:
        raise RC.Refused(f"{d}: no gate.json of a gate of {comp['name']} (a folder of build/flywheel-gate/)")
    if environ.get("CANDIDATE"):
        try:
            _, cid = L.parse_run_ref(environ["CANDIDATE"], CANDIDATE)
        except ValueError as e:
            raise RC.Refused(f"CANDIDATE: {e}") from None
        if local.get("candidate") != f"{CANDIDATE}/{cid}":
            raise RC.Refused(f"{d}: the gate of {local.get('candidate')}, not of {CANDIDATE}/{cid}")
    cand = d / "candidate"
    base = d / "baseline" if (d / "baseline" / "runs.json").is_file() else cand / "baseline"
    report = d / ("report-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    rc = run_batch([str(lib), "--report", str(cand), "--baseline", str(base), "--no-values", "--out", str(report)])
    if rc == 2:
        raise RC.Refused("the batch's report refused it (above)")
    rel = _local(report / "gate.json")
    doc = {
        **local,
        "verdict": GATE_EXIT.get(rc, "FAILED"),
        "metrics": gate_states(rel),
        "warm_up": gate_warm_up(rel),
        "graded_by": gate_graded_by(rel),
    }
    for line in gate_lines(doc):
        print(line)
    print(f"local: {report}/ (nothing uploaded; the gate's run keeps its own gate.json)")
    return rc if rc in GATE_EXIT else 1


def _bucket(region: str, what: str) -> str:
    bucket = contract("artifacts", "bucket", region)
    if not bucket:
        raise RC.Refused(
            f"the artifacts bucket{what} (SSM /pai-auto/artifacts/bucket) could not be read in "
            f"{region or 'the default region'}: PhysicalAiAutoArtifacts is not deployed there, or AWS "
            "was not reached (the warning above)"
        )
    return bucket


def main(argv=None, environ=None, store_factory=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    environ = os.environ if environ is None else environ
    verb = argv[0] if len(argv) == 1 else ""
    if verb not in VERBS:
        print(
            "usage: flywheel.py init | approve | reject | mine | review | generate | cycle | export | verdict | "
            "scenes | candidate | gate | judge-sample | judge-labels | judge-agreement (the env of the module doc)",
            file=sys.stderr,
        )
        return 2
    dry = environ.get("DRY_RUN") == "1"
    try:
        if verb in ("candidate", "gate"):  # runs of their own, in the home GPU region (the registry's)
            path = FW.spec_path(environ)
            if path is None:
                raise RC.Refused(
                    "no Spec: set [tools.flywheel] spec in pai.toml (the template: "
                    "scripts/flywheel/flywheel.example.yaml)"
                )
            spec = SPEC.load(path, pins())
            if verb == "gate" and environ.get("REPORT"):  # local files only: no AWS call
                if dry:
                    raise RC.Refused("REPORT= starts nothing: it has no plan")
                return gate_report(spec, environ)
            region = environ.get("REGION", "")
            home_only(region, environ, verb)
            factory = store_factory or Store
            bucket = _bucket(region, "")
            lake_region = environ.get("SRC_REGION") or region
            lake_bucket = contract("datalake", "bucket", lake_region)
            if not lake_bucket:
                raise RC.Refused(
                    f"the data lake bucket (SSM /pai-auto/datalake/bucket) could not be read in "
                    f"{lake_region or 'the default region'}: its register records need it"
                )
            here = Bucket(factory(bucket, region), bucket)
            lake = here if lake_bucket == bucket else Bucket(factory(lake_bucket, lake_region), lake_bucket)
            return (candidate if verb == "candidate" else gate)(spec, here, lake, region, environ, dry)
        if verb == "export" and environ.get("ROLE") == "policy":  # also the data lake: the walk of sources.py
            region = environ.get("REGION", "")
            factory = store_factory or Store
            bucket = _bucket(region, "")
            lake_region = environ.get("SRC_REGION") or region
            lake_bucket = contract("datalake", "bucket", lake_region)
            if not lake_bucket:
                raise RC.Refused(
                    f"the data lake bucket (SSM /pai-auto/datalake/bucket) could not be read in "
                    f"{lake_region or 'the default region'}: the walk of the scenes' sources needs it"
                )
            here = Bucket(factory(bucket, region), bucket)
            lake = here if lake_bucket == bucket else Bucket(factory(lake_bucket, lake_region), lake_bucket)
            return export_policy(here, lake, environ, dry)
        if verb in ("export", "judge-labels"):  # a dataset version of the artifacts bucket: no run, no Spec
            region = environ.get("REGION", "")
            bucket = _bucket(region, "")
            return (export if verb == "export" else judge_labels)(
                Bucket((store_factory or Store)(bucket, region), bucket), environ, dry
            )
        if verb == "verdict":  # a file of the improve loop's verdict run; the batch has its own run
            region = environ.get("REGION", "")
            bucket = _bucket(region, "")
            return verdict(Bucket((store_factory or RC.Boto3Store)(bucket, region), bucket), region, environ, dry)
        if verb in ("mine", "review", "generate", "cycle", "scenes", "judge-sample", "judge-agreement"):
            # runs of their own (scenes: reads): no Spec, no registry
            region = environ.get("REGION", "")
            factory = store_factory or (Store if verb in ("scenes", "judge-agreement") else RC.Boto3Store)
            bucket = _bucket(region, "")
            lake_region = environ.get("SRC_REGION") or region
            lake_bucket = contract("datalake", "bucket", lake_region)
            if not lake_bucket:
                raise RC.Refused(
                    f"the data lake bucket (SSM /pai-auto/datalake/bucket) could not be read in "
                    f"{lake_region or 'the default region'}: its register records need it"
                )
            here = Bucket(factory(bucket, region), bucket)
            lake = here if lake_bucket == bucket else Bucket(factory(lake_bucket, lake_region), lake_bucket)
            if verb == "scenes":
                return scenes(here, lake, environ)
            return {
                "mine": mine,
                "review": review,
                "generate": generate,
                "cycle": cycle,
                "judge-sample": judge_sample,
                "judge-agreement": judge_agreement,
            }[verb](here, lake, region, environ, dry)
        path = FW.spec_path(environ)
        if path is None:
            raise RC.Refused(
                "no Spec: set [tools.flywheel] spec in pai.toml (the template: scripts/flywheel/flywheel.example.yaml)"
            )
        spec = SPEC.load(path, pins())
        region = environ.get("REGION", "")
        home = FW.home_region(region, environ) or ""
        factory = store_factory or RC.Boto3Store
        bucket = _bucket(region, "")
        here = Bucket(factory(bucket, region), bucket)
        reg = here
        if home != region:  # the one registry, in the home GPU region
            home_bucket = _bucket(home, " of the home GPU region")
            reg = Bucket(factory(home_bucket, home), home_bucket)
            print(f"registry: s3://{home_bucket}/registry/ (the home GPU region {home})")
        if verb == "init":
            return init(spec, here, reg, dry)
        return decision(verb, spec, here, reg, environ, dry)
    except Unsaved as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except (RC.Refused, FW.Refused, SPEC.SpecError, CY.Refused, ValueError, OSError) as e:  # judge_check: ValueError
        print(f"ERROR: {e} (nothing was written)", file=sys.stderr)
        return 2
    except RC.CatalogError as e:
        print(f"ERROR: {str(e)[:300]}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
