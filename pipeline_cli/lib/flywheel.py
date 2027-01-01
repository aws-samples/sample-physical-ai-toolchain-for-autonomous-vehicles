"""Flywheel Ops: the component registry, the run command requests, the library skeleton and the cycle funnel. Reads
only: bin/flywheel.py writes. A read prints states, verdict words, run IDs, counts and the owner's texts, never a
metric value. review_view and generate_view hold results for pai ui only (flywheel-ops D9)."""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import shutil
import urllib.parse
from dataclasses import replace
from pathlib import Path

from pipeline_cli.core import aws as core_aws, hints, prefixes, repo
from pipeline_cli.core.errors import BadKey, Forbidden, NotFound
from pipeline_cli.lib import desktop as lib_desktop
from pipeline_cli.lib import pins as lib_pins
from pipeline_cli.lib import runs as lib_runs
from pipeline_cli.lib import search as lib_search
from pipeline_cli.lib.reader import Reader
from pipeline_cli.lib.sfn import IMPROVE_MACHINE, LIBRARY_MACHINE, OUTER_MACHINE, SUFFIX as SFN_SUFFIX
from pipeline_cli.lib.store import KEEP, RARE_TTL, fresh, version

FW = repo.load("scripts/flywheel/registry.py")
MINING = repo.load("scripts/flywheel/mining.py")
CY = repo.load("scripts/flywheel/cycle.py")
VERDICT = repo.load("scripts/flywheel/verdict.py")
GEN = repo.load("scripts/flywheel/generate.py")
AL = repo.load("scripts/alpasim_library.py")
JC = repo.load("scripts/flywheel/judge_check.py")  # a person's label of a rollout: the closed lists
SPEC = FW.SPEC
MINE, REVIEW = "flywheel-mine", "flywheel-review"  # the run folders of bin/flywheel.py mine and review
GENERATE = GEN.STAGE  # bin/flywheel.py generate
CYCLE = "flywheel-cycle"  # bin/flywheel.py cycle
IMPROVE = "improve"  # the improve loop's verdict run
VERDICT_FILES = ("criteria", "verdict", "heldout")
CYCLES_MAX = 1000  # cycle records that cycle list reads
EXPORT_NAME = "flywheel"  # the dataset name of an export without --name
layout = repo.layout()
LAUNCHER = "bin/flywheel.py"
LIST_MAX = 1000  # records of one listing (components x versions)
ENV_MAX = 1 << 20  # bytes of the deployed pins.env that are read
ENV_TTL = RARE_TTL  # seconds that a Reader keeps the deployed pins.env (a deploy writes it)
BUILD_KEY = "code/scripts/lineage/_build.json"  # the deployed harness digests that each launch records
BATCH = "alpasim-batch"
APPROVED = "approved"  # launch alpasim-batch --baseline approved


def spec() -> dict:
    """The checked Spec. NotFound when the settings name none, BadKey when it breaks a rule of spec.py."""
    try:
        path = FW.spec_path()
    except ValueError as e:  # pai.toml is wrong
        raise BadKey(str(e)) from None
    if path is None:
        raise NotFound(
            "no Spec: set [tools.flywheel] spec in pai.toml (the template: scripts/flywheel/flywheel.example.yaml)"
        )
    try:
        return SPEC.load(path, lib_pins.loader())
    except SPEC.SpecError as e:
        raise BadKey(str(e)) from None


def home(reader):
    """The Reader of the home GPU region (the first of gpuRegions), where the one registry is."""
    try:
        region = FW.home_region(reader.aws.region)
    except ValueError as e:  # pai.toml is wrong, or its first gpu_regions entry is no region
        raise BadKey(str(e)) from None
    if not region or region == reader.aws.region:
        return reader
    # one Reader per region, so that what it read once stays read
    return reader.cache.get(
        ("home", region), KEEP, lambda: Reader(core_aws.session(replace(reader.aws.env, region=region)))
    )


def deployed(reader) -> tuple[dict | None, str | None]:
    """({PIN_<name>: value} of the deployed pins.env, its PIN_SOURCE_SHA256), or (None, None). Kept ENV_TTL seconds, as
    the Flywheel band reads it on every poll. Inside fresh_reads() (a decision's plan and start) it is read from S3, so
    a deploy just before an approval counts."""
    bucket = reader.bucket_or_404("gpu")

    def fetch() -> bytes | None:
        try:
            return (
                reader.aws.client("s3", "gpu")
                .get_object(Bucket=bucket, Key=FW.PINS_ENV_KEY, Range=f"bytes=0-{ENV_MAX - 1}")["Body"]
                .read()
            )
        except Exception as e:  # noqa: BLE001
            if core_aws.code(e) in ("NoSuchKey", "404", "NotFound"):
                return None
            raise

    body = fetch() if fresh() else reader.cache.get(("pins.env", bucket), ENV_TTL, fetch)
    if body is None:
        return None, None
    try:
        env = FW.pins_env(body.decode("utf-8", errors="replace"))
    except FW.Refused as e:
        raise BadKey(str(e)) from None
    return env, env.get("PIN_SOURCE_SHA256")


def records(reader, component: str | None = None) -> dict:
    """The records under registry/ (or one component's), each at its listed version: a decision writes its record
    again. A record that is not its key's is listed as invalid."""
    prefix = layout.registry_prefix(component)
    # a listing older than 15 s is read again now, so a rebuild never shows a record as it was one rebuild before
    ls = reader.list_prefix("gpu", prefix, delimiter=False, limit=LIST_MAX, recheck=15, wait=True)
    found = [o for o in ls["objects"] if o["key"].endswith("/record.json") and layout.parse_key("artifacts", o["key"])]
    for o in found:
        reader.check_key("gpu", o["key"])
    out, bad = [], []
    for key, rec in zip(
        (o["key"] for o in found), reader.pool.map(lambda o: reader.json_at("gpu", o["key"], version(o)), found)
    ):
        if FW.record_errors(rec, key):
            bad.append(key)
        else:
            out.append(rec)
    return {"records": out, "invalid": bad, "truncated": ls["truncated"]}


def _newest(rec: dict) -> str:
    return max((e.get("at") or "" for e in rec["events"]), default="")


def _summary(rec: dict) -> dict:
    last = rec["events"][-1]
    return {
        "version": rec["version_key"],
        "state": rec["state"],
        "at": last.get("at"),
        "note": last.get("note"),
        "override": last.get("override"),
        "retry": last.get("retry"),
        # plugin: a driver plugin's version measured the evidence (byo-models D9)
        "graded_by": last.get("graded_by"),
        "evidence": [{"run": e.get("run"), "verdict": e.get("verdict")} for e in last.get("evidence") or []],
        "values_ref": rec.get("values_ref"),
        "events": len(rec["events"]),
    }


def registry(reader) -> dict:
    """`registry list`: each Spec component with its live version, that version's state and its versions per state."""
    return _registry(reader, spec())[0]


def _registry(reader, sp: dict) -> tuple[dict, list]:
    """(registry()'s document, the valid records): the pai ui page reads the records once for both."""
    env, sha = deployed(reader)
    reg = home(reader)
    got = records(reg)
    by = {(r["component"], r["version_key"]): r for r in got["records"]}
    live = {r["component"]: r for r in FW.live_rows(sp, env, lambda c, k: by.get((c, k)))}
    rows = []
    for c in sp["components"]:
        mine = [r for r in got["records"] if r["component"] == c["name"]]
        counts = {s: sum(r["state"] == s for r in mine) for s in FW.STATES if any(r["state"] == s for r in mine)}
        # An artefact has no deployed version: the one in use is its newest approved run (what a trainer takes)
        ok = sorted((r for r in mine if r["state"] == "approved"), key=_newest, reverse=True)
        rows.append(
            {
                "component": c["name"],
                "role": c["role"],
                "pins": c["pins"],
                "artefact": c["artefact"],
                "library": c["library"],
                **{k: live[c["name"]][k] for k in ("live", "state", "ok", "why")},
                "current": ok[0]["version_key"] if c["artefact"] and ok else None,
                "versions": counts,
            }
        )
    return {
        "spec": {k: sp[k] for k in ("path", "sha256", "name", "version")},
        "pins_sha256": sha,
        "registry_region": reg.aws.region,
        "components": rows,
        "invalid": got["invalid"],
        "truncated": got["truncated"],
    }, got["records"]


def show(reader, component: str, version: str | None = None) -> dict:
    """`registry show`: one component's versions, newest first, or one version with its events and approve_hint."""
    sp = spec()
    try:
        c = SPEC.component(sp, component)
    except SPEC.SpecError as e:
        raise BadKey(str(e)) from None
    env, _ = deployed(reader)
    values = SPEC.pin_values(c, env) if env is not None and c["pins"] else None
    live = SPEC.version_key(values) if values else None
    reg = home(reader)
    if version is not None:
        if not FW.is_key(version):
            raise BadKey(f"{version[:80]!r}: a version key (64 hex, as registry list and show print it)")
        key = layout.registry_key(component, version)
        reg.check_key("gpu", key)
        rec = reg.read_json("gpu", key)
        if rec is None:
            raise NotFound(
                f"no record of {component} {version[:12]} (registry/ of the artifacts bucket of {reg.aws.region})"
            )
        if FW.record_errors(rec, key):
            raise BadKey(f"{key}: not a registry record of its key")
        hint = approve_hint(rec)
        return {
            "component": component,
            "role": c["role"],
            "live": live,
            "record": rec,
            **({"next": hint} if hint else {}),
        }
    got = records(reg, component)
    versions = sorted(got["records"], key=_newest, reverse=True)
    cur = next((r["version_key"] for r in versions if r["state"] == "approved"), None) if c["artefact"] else None
    return {
        "component": component,
        "role": c["role"],
        "live": live,
        "versions": [
            {**_summary(r), "live": r["version_key"] == live, "current": r["version_key"] == cur} for r in versions
        ],
        "invalid": got["invalid"],
        "truncated": got["truncated"],
    }


def approve_hint(rec: dict) -> str | None:
    """The approve plan of a candidate whose newest evidence is PASS or GO (a hint never carries --yes)."""
    if rec.get("state") != "candidate":
        return None
    ev = (rec["events"][-1].get("evidence") or [None])[-1]
    if not ev or ev.get("verdict") not in FW.PASSING:
        return None
    return hints.cmd(["flywheel", "registry", "approve"], rec["component"], rec["version_key"], evidence=ev["run"])


def live_check(reader) -> dict:
    """`registry check`: the rows of registry.live_rows, and code 4 when a live version is not approved."""
    sp = spec()
    env, _ = deployed(reader)
    reg, by = home(reader), {}

    def record_of(c: str, k: str):
        key = layout.registry_key(c, k)
        if key not in by:
            reg.check_key("gpu", key)
            rec = reg.read_json("gpu", key)
            by[key] = None if FW.record_errors(rec, key) else rec
        return by[key]

    rows = FW.live_rows(sp, env, record_of)
    code, line = FW.check_line(rows, hints.prog())
    return {"rows": rows, "code": code, "line": line}


def _gate_batches(reader, run_id: str, approved: set) -> list[str]:
    """The batches of a harness gate that ran an approved version: the candidate batch, and the baseline batch while
    its live version is approved (the gate refuses one that is not). gate.json is written once, so it is kept for
    good."""
    g = reader.get_json("gpu", layout.run_prefix(GATE, run_id, "artifacts") + "gate.json", ttl=KEEP)
    if not isinstance(g, dict) or g.get("run_id") != run_id:
        return []
    live = (g.get("component"), g.get("live_version_key")) in approved
    refs = [
        (g.get(k) or {}).get("run") if isinstance(g.get(k), dict) else None
        for k in ("candidate_batch", *(["baseline"] if live else []))
    ]
    return [
        r
        for r in refs
        if isinstance(r, str) and r.partition("/")[0] == BATCH and prefixes.RUN_ID.fullmatch(r.partition("/")[2])
    ]


def approved_runs(reader, gates: bool = True) -> dict[str, list[str]]:
    """{<stage>/<run-id>: [component, …]}: each PASS or GO evidence run of an approved version and, with gates, its
    harness gate's batches. A benchmark takes such a run as its suite's reference."""
    recs = records(home(reader))["records"]
    ok = {(r["component"], r["version_key"]) for r in recs if r["state"] == "approved"}
    out: dict[str, list[str]] = {}
    for rec in recs:
        if rec["state"] != "approved":
            continue
        for ev in rec["events"]:
            if ev.get("state") != "approved":
                continue
            for e in ev.get("evidence") or []:
                stage, _, run_id = str(e.get("run") or "").partition("/")
                if not (
                    e.get("verdict") in FW.PASSING
                    and layout.STAGE_RE.fullmatch(stage)
                    and prefixes.RUN_ID.fullmatch(run_id)
                ):
                    continue
                more = _gate_batches(reader, run_id, ok) if gates and stage == GATE else []
                for ref in (f"{stage}/{run_id}", *more):
                    names = out.setdefault(ref, [])
                    if rec["component"] not in names:
                        names.append(rec["component"])
    return out


def approved_baseline(reader, library_sha256: str) -> str:
    """`launch alpasim-batch --baseline approved`: the newest PASS or GO evidence batch of this library file on today's
    deployed harness, so not one of a version that a deploy replaced. NotFound when there is none."""
    build = reader.read_json("gpu", BUILD_KEY)
    want = {k: build.get(k) if isinstance(build, dict) else None for k in ("scripts_sha256", "pins_sha256")}

    def launch(run_id: str):
        return reader.read_json("gpu", layout.run_prefix("alpasim", run_id, "artifacts") + "run.json")

    runs = {ref.partition("/")[2] for ref in approved_runs(reader, gates=False) if ref.partition("/")[0] == BATCH}
    for run_id in sorted(runs, reverse=True):  # a ULID sorts by its time first
        rj = reader.read_json("gpu", layout.run_prefix(BATCH, run_id, "artifacts") + "run.json")
        h = rj.get("harness") if isinstance(rj, dict) and isinstance(rj.get("harness"), dict) else {}
        if (
            isinstance(rj, dict)
            and (rj.get("params") or {}).get("library_sha256") == library_sha256
            and not h.get("candidate")
            and FW.ran_harness(rj, want, launch)
        ):
            return run_id
    raise NotFound(
        "no approved version has a PASS or GO batch of this library file on the deployed harness (its "
        "launches on the deployed scripts and pins, no candidate) as its evidence: run the "
        "library on the approved version, then record that batch with "
        + hints.cmd(["flywheel", "registry", "approve"], "COMPONENT", "VERSION", evidence=f"{BATCH}/RUN_ID")
    )


def ran_copy(folder: str) -> str:
    """The batch.<yaml|yml|csv|json> copy that ran in a batch folder: what --report compares a baseline with."""
    copies = [p for p in Path(folder).glob("batch.*") if p.suffix.lower() in (".yaml", ".yml", ".csv", ".json")]
    if len(copies) != 1:
        raise BadKey(f"{folder}: expected one batch.<yaml|yml|csv|json>, the copy that ran")
    return str(copies[0])


def _is_ref(text: str, stage: str) -> bool:
    try:
        layout.parse_run_ref(text, stage)
    except ValueError:
        return False
    return True


def _is_ext(text: str) -> bool:
    """A run of an external stage (<ext-stage>/<run-id>): the version of an external_run component."""
    try:
        stage, _ = layout.parse_run_ref(text)
    except ValueError:
        return False
    return layout.ext_stage(stage) is not None


def decision_request(
    component: str,
    version: str,
    evidence: str,
    note: str | None = None,
    override: str | None = None,
    retry: str | None = None,
) -> dict[str, str]:
    """The env of bin/flywheel.py approve|reject: every key, empty when not given, so an exported NOTE never reaches
    it. BadKey for a form that the launcher refuses too."""
    try:
        layout.registry_prefix(component)
    except ValueError:
        raise BadKey(f"{component[:80]!r}: a component name of the Spec ([a-z][a-z0-9-]{{0,31}})") from None
    if not FW.is_key(version) and not any(_is_ref(version, s) for s in ("alpagym", CANDIDATE)) and not _is_ext(version):
        raise BadKey(
            f"{version[:80]!r}: a version key (64 hex), or for an artefact component the AlpaGym run that the "
            "evidence evaluated (alpagym/<run-id>), the candidate run of a driver plugin (flywheel-candidate/<run-id>) "
            "or a run of an external_run component's stage (ext<N>-<name>/<run-id>)"
        )
    try:
        stage, _ = layout.parse_run_ref(evidence)
    except ValueError as e:
        raise BadKey(f"--evidence: {e}") from None
    if stage is None:
        raise BadKey("--evidence: name the run as <stage>/<run-id>")
    try:
        texts = {n.upper(): FW.text(n, v) or "" for n, v in (("note", note), ("override", override), ("retry", retry))}
    except FW.Refused as e:
        raise BadKey(str(e)) from None
    return {"COMPONENT": component, "VERSION": version, "EVIDENCE": evidence, **texts}


# --- harness candidates (version canaries) and their gate (bin/flywheel.py candidate and gate) ----------------------
CANDIDATE, GATE = "flywheel-candidate", FW.GATE
# The pipelines that a harness gate should not overlap: a Meta update goes into an idle window of the loops
BUSY_MACHINES = (IMPROVE_MACHINE, "transfer" + SFN_SUFFIX)


def _component(name: str) -> None:
    try:
        layout.registry_prefix(name)
    except ValueError:
        raise BadKey(f"{name[:80]!r}: a component name of the Spec ([a-z][a-z0-9-]{{0,31}})") from None


# A driver plugin candidate's values (byo-models D6). TYPES: space-separated instance types
PLUGIN_KEYS = (
    "DRIVER_PLUGIN",
    "DRIVER_PLUGIN_SHA256",
    "DRIVER",
    "DRIVER_WEIGHTS",
    "DRIVER_WEIGHTS_SHA256",
    "DRIVER_DATA",
    "DRIVER_DATA_SHA256",
    "DRIVER_PLUGIN_REQUIREMENTS_SHA256",
    "TYPES",
    "TRAINED_ON",
)


def candidate_request(
    component: str,
    note: str | None = None,
    retry: str | None = None,
    allow_multiple: bool = False,
    plugin: dict | None = None,
) -> dict[str, str]:
    """The env of bin/flywheel.py candidate: every key, empty when not given. The launcher checks the plugin values."""
    _component(component)
    try:
        texts = {n.upper(): FW.text(n, v) or "" for n, v in (("note", note), ("retry", retry))}
    except FW.Refused as e:
        raise BadKey(str(e)) from None
    got = {k: (plugin or {}).get(k) or "" for k in PLUGIN_KEYS}
    return {"COMPONENT": component, **texts, "ALLOW_MULTIPLE": "1" if allow_multiple else "", **got}


def gate_request(reader, component: str, candidate: str, report: str | None = None) -> tuple[dict[str, str], list]:
    """The env of bin/flywheel.py gate, and a warning for each improve loop or Transfer pipeline that runs now (none
    with --report, a local read)."""
    _component(component)
    _, run_id = _ref(candidate, CANDIDATE, "--candidate")
    notes = []
    if report is None:
        for key in BUSY_MACHINES:
            for x in reader.executions(key):
                if x["status"] == "RUNNING":
                    notes.append(
                        f"warning: {x['name']} ({key.removesuffix(SFN_SUFFIX)}) is running: run a harness "
                        "gate in an idle window, when no improve loop or Transfer pipeline runs"
                    )
    return {"COMPONENT": component, "CANDIDATE": f"{CANDIDATE}/{run_id}", "REPORT": report or ""}, notes


# --- failure mining (bin/flywheel.py mine and review) and the library skeleton --------------------------------------
def _ref(text: str, stage: str | None, what: str) -> tuple[str, str]:
    try:
        got = layout.parse_run_ref(text, stage)
    except ValueError as e:
        raise BadKey(f"{what}: {e}") from None
    if got[0] is None:
        raise BadKey(f"{what}: name the run as <stage>/<run-id>")
    return got


def mine_request(ref: str, rules: str | None = None) -> dict[str, str]:
    """The env of bin/flywheel.py mine. RULES is empty for the default rules."""
    stage, run_id = _ref(ref, None, "REF")
    if stage not in MINING.SOURCES:
        raise BadKey(f"REF: an alpasim-batch or alpasim run as <stage>/<run-id>, not a run of {stage}")
    if rules:
        try:
            MINING.load_rules(rules)
        except (OSError, MINING.Refused) as e:
            raise BadKey(f"--rules: {e}") from None
    return {"SOURCE": f"{stage}/{run_id}", "RULES": rules or ""}


# The launcher opens the stdin labels as a path
LABELS_STDIN = "/dev/stdin"


def review_request(
    mine_run: str,
    drops=(),
    keeps=(),
    note: str | None = None,
    labels_file: str | None = None,
    *,
    stdin_labels: bytes | None = None,
) -> dict[str, str]:
    """The env of bin/flywheel.py review: every key, empty when not given. BadKey also for a review that decides and
    labels nothing. The labels stay a path, so the plan line prints no label. stdin_labels: the page's labels, which
    the launcher reads on its stdin, never from a file."""
    _, run_id = _ref(mine_run, MINE, "MINE_RUN")
    try:
        drop = [MINING.drop_word(d) for d in drops]
        keep = [MINING.scene_word(k) for k in keeps]
        text = MINING.note_text(note)
        raw = stdin_labels if stdin_labels is not None else Path(labels_file).read_bytes() if labels_file else None
        labels = MINING.label_file(raw) if raw else []
    except MINING.Refused as e:
        raise BadKey(str(e)) from None
    except OSError as e:
        raise BadKey(f"--labels {labels_file}: {e.strerror or e}") from None
    if not drop and not keep and not labels:
        raise BadKey("name at least one scene with --keep or --drop, or label its rollouts with --labels FILE")
    return {
        "MINE_RUN": f"{MINE}/{run_id}",
        "KEEP": " ".join(keep),
        "DROP": " ".join(f"{s}:{r}" for s, r in drop),
        "NOTE": text or "",
        "LABELS_FILE": LABELS_STDIN if stdin_labels is not None else labels_file or "",
    }


def generate_request(review: str, presets: str, seconds: int | None = None) -> dict[str, str]:
    """The env of bin/flywheel.py generate, the preset list normalised."""
    _, run_id = _ref(review, REVIEW, "--review")
    try:
        names = GEN.presets(presets)
        secs = GEN.seconds(str(seconds)) if seconds is not None else None
    except GEN.Refused as e:
        raise BadKey(str(e)) from None
    return {"REVIEW_RUN": f"{REVIEW}/{run_id}", "PRESET": ",".join(names), "NCORE_SECONDS": str(secs or "")}


def generate_view(reader, run: str) -> dict:
    """A flywheel-generate run's checked generate.json. Its event seconds are results, for pai ui only."""
    _, rid = _ref(run, GENERATE, "generate run")
    doc = reader.json_object("gpu", reader.run_base("gpu", GENERATE, rid) + "generate.json")
    try:
        GEN.check(doc)
    except GEN.Refused as e:
        raise BadKey(str(e)) from None
    keys = (
        "n",
        "scene",
        "source",
        "event_s",
        "start_s",
        "seconds",
        "time_base",
        "confidential",
        "failures",
        "keep_classes",
        "classes_from",
        "run",
        "started",
    )
    return {
        "run": f"{GENERATE}/{rid}",
        "review_run": _run_ref(doc.get("review_run"), REVIEW),
        "mine_run": _run_ref(doc.get("mine_run"), MINE),
        "presets": doc.get("presets"),
        "seconds": doc.get("seconds"),
        "jobs": [{k: j.get(k) for k in keys} for j in doc["jobs"]],
        "refused": [{"scene": x.get("scene"), "why": x.get("why")} for x in doc["refused"] if isinstance(x, dict)],
        "transfer_runs": GEN.runs(doc),
    }


def _metric(m) -> dict | None:
    return MINING.MC.entry(MINING.CONTRACT, m) if isinstance(m, str) and MINING.AL.METRIC_RE.fullmatch(m) else None


def _mined(reader, run_id: str) -> tuple[list, list, list]:
    """(candidates, drivers, event metrics) of a mine run's failures.json: each scene with its uuid and ODD tags."""
    doc = reader.json_object("gpu", reader.run_base("gpu", MINE, run_id) + "failures.json")
    try:
        MINING.check_failures(doc)
    except MINING.Refused as e:
        raise BadKey(str(e)) from None
    cands = []
    for s in doc["scenes"]:
        names = [m for m in s["metrics"] if _metric(m) or m in (MINING.FELL_BEHIND, *MINING.IS_CLASSES)]
        n = len(s["failures"]) if isinstance(s.get("failures"), list) else 0
        cands.append(
            {
                "scene": s["scene"],
                "uuid": s.get("uuid"),
                "odd": s["odd"],
                "from": f"{n} failure(s): {', '.join(names) or MINING.FAILED}",
            }
        )
    drivers = list(
        dict.fromkeys(
            d for s in doc["scenes"] for d in s["drivers"] if isinstance(d, str) and MINING.AL.DRIVER_RE.fullmatch(d)
        )
    )
    events = sorted({m for s in doc["scenes"] for m in s["metrics"] if (_metric(m) or {}).get("kind") == "event"})
    return cands, drivers, events


def _searched(reader, run_id: str, split: dict) -> tuple[list, list]:
    """(candidates, notes) of a search: for each hit's drive, its runnable scenes of the split, with the ODD tags of
    the drive's first hit."""
    result = lib_search.read_result(reader, run_id)
    by_drive: dict = {}
    for k, d in split["drives"].items():
        if MINING.runnable(k):
            by_drive.setdefault(d, []).append(k)
    out, notes, seen = [], [], set()
    for rank, h in enumerate(result.get("hits") if isinstance(result.get("hits"), list) else [], 1):
        key = h.get("id") if isinstance(h, dict) else None
        p = layout.parse_clip_file("datalake", key) if isinstance(key, str) else None
        if not p or p["kind"] != "mp4" or p["drive_id"] in seen:
            continue
        drive = p["drive_id"]
        seen.add(drive)
        if drive not in by_drive:
            notes.append(
                f"hit {rank}: drive {drive} has no NuRec or NVIDIA scene in {split['file']}: reconstruct it "
                f"(the plan: {hints.cmd(['launch', 'nurec'])} …) and list nurec:<run-id> under {drive}"
            )
            continue
        tags_key = key[: -len("mp4")] + "tags.json"
        reader.check_key("lake", tags_key)
        tags = reader.read_json("lake", tags_key)
        clips = tags.get("clips") if isinstance(tags, dict) and isinstance(tags.get("clips"), dict) else {}
        clip = clips.get(f"{p['camera']}.mp4")
        odd = MINING.odd_of_tags(clip.get("tags") if isinstance(clip, dict) else None)
        out += [
            {"scene": s, "uuid": None, "odd": odd, "from": f"search hit {rank}, drive {drive}"}
            for s in sorted(by_drive[drive])
        ]
    return out, notes


def transfer_variants(summary: dict | None, run: dict | None) -> dict:
    """Whether each sample of one `transfer` run (not Cosmos 3) counts as a variant. Advisory: reason words only."""
    keep, rows = CY.keeps(run), []
    samples = summary.get("samples") if isinstance(summary, dict) else None
    for s in samples if isinstance(samples, list) else []:
        if isinstance(s, dict):
            counted, why = CY.variant(s, keep)
            rows.append(
                {
                    "sample": f"{s.get('clip_id')}_{s.get('preset')}",
                    "preset": s.get("preset"),
                    "counted": counted,
                    "why": why,
                }
            )
    return {"counted": sum(r["counted"] for r in rows), "total": len(rows), "samples": rows}


def _variant_why(reader, nurec_run: str) -> str | None:
    """Why a NuRec run's scene is a Transfer variant that does not count, or None."""
    w = lib_desktop.ncore_out(reader, nurec_run)
    if not w or w["stage"] != "transfer":
        return None
    ref, base = f"transfer/{w['transfer_run']}", reader.run_base("gpu", "transfer", w["transfer_run"])
    summary, rec = (reader.get_json("gpu", base + f) for f in ("summary.json", "run.json"))
    row = next(
        (
            r
            for r in transfer_variants(summary, rec)["samples"]
            if r["preset"] == w["preset"] and r["sample"] == w["stem"]
        ),
        None,
    )
    if row is None:
        return f"{ref} {w['stem']}: not in its summary.json"
    return None if row["counted"] else f"{ref} {w['stem']}: {row['why']}"


def _variants(reader, cands: list) -> tuple[list, list]:
    """(candidates, notes) without the Transfer variants that do not count. Advisory: a skeleton is the owner's
    draft."""
    out, notes = [], []
    for c in cands:
        key = MINING.AL.scene_key(c["scene"])
        run = key.removeprefix("nurec:")
        why = _variant_why(reader, run) if key.startswith("nurec:") and prefixes.RUN_ID.fullmatch(run) else None
        if why:
            notes.append(f"{key}: a Transfer variant that does not count ({why}): left out")
        else:
            out.append(c)
    return out, notes


def library_new(
    reader, *, split: str, mine_run: str | None = None, search_run: str | None = None, name: str | None = None
) -> dict:
    """`flywheel library new`: a scenario library skeleton on one held-out set of the split, from a mine run or a
    search. BadKey without exactly one source, or when no scene is left."""
    if (mine_run is None) == (search_run is None):
        raise BadKey("give one of --mine-run or --search-run")
    try:
        sp = MINING.AL.load_split(Path(split))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise BadKey(f"--split: {e}") from None
    drivers = events = None
    if mine_run is not None:
        _, rid = _ref(mine_run, MINE, "--mine-run")
        source, base, notes = f"{MINE}/{rid}", "mined", []
        cands, drivers, events = _mined(reader, rid)
    else:
        rid = layout.run_id_of(search_run)
        source, base = f"search-query/{rid}", "search"
        cands, notes = _searched(reader, rid, sp)
    cands, more = _variants(reader, cands)
    notes = [*notes, *more]
    try:
        text, notes = MINING.skeleton(
            cands,
            sp,
            name=name or f"{base}-{rid[:10]}",
            source=source,
            cli=hints.prog(),
            drivers=drivers or None,
            metrics=events or None,
            notes=notes,
        )
    except MINING.Refused as e:  # its text keeps the notes: why no scene is left
        raise BadKey(str(e)) from None
    return {"yaml": text, "notes": notes, "source": source}


# --- cycle records (bin/flywheel.py cycle and export) and the funnel -----------------------------------------------
def _execution_runs(reader, text: str) -> tuple[str, list[str], list[str]]:
    """(pipeline ID, [<stage>/<run-id>], notes) of a pipeline execution. Of an ended execution, a run with no run.json
    never started: it is left out with a note. The search that chose an improve loop's scenes is added: its hits are
    the cycle's selection."""
    arn = reader.find_execution(text)
    x = reader.execution(arn)
    kids = reader.pipeline_children(x["machine"], arn)
    if not kids:
        raise BadKey(
            f"{text[:80]!r}: not an execution of a pipeline (loop, transfer, improve loop) with run IDs: name "
            "its runs as <stage>/<run-id>"
        )
    refs, notes = [], []
    for c in kids["runs"]:
        ref = f"{c['dir']}/{c['run_id']}"
        if (
            x["status"] != "RUNNING"
            and reader.head("gpu", layout.run_prefix(c["dir"], c["run_id"], "artifacts") + "run.json") is None
        ):
            notes.append(
                f"{ref} ({c['step']}): no run.json, the {str(x['status']).lower()} execution never started it: left out"
            )
            continue
        refs.append(ref)
    sid = kids.get("search_run")
    if isinstance(sid, str) and layout.RUN_ID_RE.fullmatch(sid):
        if reader.head("lake", layout.run_prefix("search-query", sid, "datalake") + "result.json") is None:
            notes.append(f"search-query/{sid}: no result.json of the search of the loop's scenes: left out")
        else:
            refs.append(f"search-query/{sid}")
    return kids["pipeline_id"], refs, notes


def cycle_request(reader, items, outer: bool = False) -> tuple[dict[str, str], list[str]]:
    """The env of bin/flywheel.py cycle and the notes for stderr. items: runs, and at most one execution. DIFF: `runs
    diff` of the evaluation batch against its baseline. outer: the Outer loop's cycle, closed by hand."""
    refs, pipeline, notes = [], "", []
    for text in items:
        try:
            stage, rid = layout.parse_run_ref(text)
        except ValueError:
            stage = rid = None
        if stage:
            refs.append(f"{stage}/{rid}")
            continue
        if rid:
            raise BadKey(f"{text[:80]!r}: name the run as <stage>/<run-id>")
        pid, runs, skipped = _execution_runs(reader, text)
        if pipeline and pid != pipeline:
            raise BadKey("name one execution: a cycle is one loop iteration")
        pipeline = pid
        refs += runs
        notes += skipped
    try:
        refs = CY.check_refs(refs)
    except CY.Refused as e:
        raise BadKey(str(e)) from None
    gated = {}  # batch -> its baseline batch (gates.json)
    for ref in refs:
        if not ref.startswith(BATCH + "/"):
            continue
        gates = reader.read_json("gpu", layout.run_prefix(BATCH, ref.split("/", 1)[1], "artifacts") + "gates.json")
        base = ((gates or {}).get("baseline") or {}).get("run_id") if isinstance(gates, dict) else None
        if isinstance(base, str) and layout.RUN_ID_RE.fullmatch(base):
            gated[ref] = f"{BATCH}/{base}"
    diffs = []
    for ref, base in gated.items():
        if ref in gated.values():  # the baseline of another named batch
            continue
        d = lib_runs.diff(reader, base, ref)
        diffs.append({"changed": d["changes"], "verdict": d["verdict"]})
        notes.append(f"runs diff {base} {ref}: {d['line']}")
    if len(diffs) > 1:
        raise BadKey(f"{len(diffs)} batches with a baseline: a cycle is evaluated on one sealed set, so name one")
    if outer and not any(ref.startswith(BATCH + "/") for ref in refs):
        raise BadKey(f"--outer: name the Outer loop's batch ({BATCH}/<run-id>) and its mine run")
    return {
        "CYCLE_RUNS": " ".join(refs),
        "PIPELINE": pipeline,
        "DIFF": json.dumps(diffs[0], separators=(",", ":")) if diffs else "",
        "LOOP": "outer" if outer else "",
    }, notes


def cycles(reader, since: str | None = None, limit: int = CYCLES_MAX) -> dict:
    """`cycle list`: the newest `limit` cycle records (since a date) and their funnel. A record is written once, so a
    Reader keeps it for good."""
    if since is not None:
        try:
            CY.check_since(since)
        except CY.Refused as e:
            raise BadKey(str(e)) from None
    ls = reader.list_prefix("gpu", f"runs/stage={CYCLE}/", delimiter=False, limit=CYCLES_MAX * 8)
    keys = []
    for o in ls["objects"]:
        p = layout.parse_key("artifacts", o["key"])
        if (
            p
            and p["template"] == "run"
            and p["stage"] == CYCLE
            and p["path"] == "cycle.json"
            and (since is None or p["dt"] >= since)
        ):
            keys.append((o["key"], version(o)))
    found = sorted(keys, reverse=True)[:limit]  # a run ID sorts by its time first
    docs, bad = [], []
    for (key, _), doc in zip(found, reader.pool.map(lambda f: reader.json_at("gpu", *f), found)):
        try:
            docs.append(CY.check_cycle(doc))
        except CY.Refused:
            bad.append(key)
    rows = [
        {
            "cycle": d["cycle_id"],
            "loop": d["loop"],
            "verdict": d["evaluation"].get("verdict"),
            "attributable": d.get("attributable"),
            "changed": len(d.get("changed") or []),
            "changes": [c for c in d.get("changed") or [] if isinstance(c, str)][:8],
            "runs": len(d["runs"]),
            "stages": CY.stages(d),
            "refs": cycle_refs(d),
            "at": lib_runs.name_time(d["cycle_id"]),
        }
        for d in docs
    ]
    return {
        "cycles": rows,
        "funnel": CY.funnel(docs),
        "invalid": bad,
        "truncated": ls["truncated"] or len(found) == limit,
    }


def cycle_refs(d: dict) -> dict:
    """The runs of a checked cycle.json by role. The evaluation batch is the one with a baseline, else the first."""
    sel, ev = d["selection"], d["evaluation"]
    one = lambda x, stage: _run_ref(x.get("run"), stage) if isinstance(x, dict) else None  # noqa: E731
    batches = [b for b in ev.get("batches") or [] if isinstance(b, dict)]
    gated = next((b for b in batches if b.get("baseline")), batches[0] if batches else None)
    gen = next((r["run"] for r in d["runs"] if str(r.get("run")).startswith(GENERATE + "/")), None)
    refs = {
        "failure_set": one(sel.get("failure_set"), MINE),
        "review": one(sel.get("review"), REVIEW),
        "generate": _run_ref(gen, GENERATE),
        "training": one(d.get("training"), "alpagym"),
        "evaluation": one(gated, BATCH),
        "improve": one(ev.get("improve"), IMPROVE),
    }
    return {k: v for k, v in refs.items() if v}


POLICY = "policy"  # the role whose export is a review's kept failures, not cycle records (byo-models D3)


def export_request(
    role: str,
    since: str | None,
    name: str | None = None,
    review: str | None = None,
    criteria: str | None = None,
    library: str | None = None,
    allow_unredacted: bool = False,
) -> dict[str, str]:
    """The env of bin/flywheel.py export. A cycle role takes --since. policy takes --review, --criteria and
    --eval-library (what the export seals) and --allow-unredacted."""
    if role not in layout.FLYWHEEL_EXPORTS:
        raise BadKey(f"{role[:40]!r}: one of {', '.join(layout.FLYWHEEL_EXPORTS)}")
    try:
        layout.dataset_prefix(layout.FLYWHEEL_EXPORTS[role], name or EXPORT_NAME, 1)
        if role == POLICY:
            if since or not (review and criteria and library):
                raise BadKey("policy takes --review, --criteria and --eval-library, and no --since")
            layout.parse_run_ref(review, REVIEW)
            return {
                "ROLE": role,
                "NAME": name or EXPORT_NAME,
                "REVIEW_RUN": review,
                "CRITERIA": criteria,
                "LIBRARY": library,
                **({"ALLOW_UNREDACTED": "1"} if allow_unredacted else {}),
            }
        if allow_unredacted:
            raise BadKey(f"{role} takes no --allow-unredacted: only a policy export holds the frames of your drives")
        if review or criteria or library or not since:
            raise BadKey(f"{role} takes --since (the cycles of runs from that date), not --review")
        CY.check_since(since)
    except (CY.Refused, ValueError) as e:
        raise BadKey(str(e)) from None
    return {"ROLE": role, "SINCE": since, "NAME": name or EXPORT_NAME}


# --- the improve loop's verdict (scripts/flywheel/verdict.py) ------------------------------------------------------
def improve_verdict(reader, children) -> dict | None:
    """An improve loop's verdict run with its VERDICT_FILES as they are, or None without criteria. Once the run is
    final, a file is kept for good. A missing one is read again: `flywheel verdict` writes heldout.json later."""
    run = next((c for c in children or [] if c.get("dir") == IMPROVE), None)
    if run is None:
        return None
    folder = layout.run_prefix(IMPROVE, run["run_id"], "artifacts")
    try:
        final = lib_runs.run_done(reader.get_json("gpu", folder + "run.json"))
    except Exception:  # noqa: BLE001  the files are read as they are
        final = False

    def read(name: str):
        key = f"{folder}{name}.json"
        try:
            if not final:
                return reader.read_json("gpu", key)
            return reader.cache.get(
                ("verdict-file", key),
                lambda v: KEEP if v is not None else 0,
                lambda: reader.read_json("gpu", key),
                stale=False,
            )
        except Exception:  # noqa: BLE001  a denied read: the execution still shows, the file as not readable
            return {"_unreadable": True}

    return {
        "run": f"{IMPROVE}/{run['run_id']}",
        "run_id": run["run_id"],
        "folder": folder,
        **{n: read(n) for n in VERDICT_FILES},
    }


def verdict_states(v: dict | None) -> dict | None:
    """What pipeline show prints of improve_verdict: states only. unreadable: verdict.json is not a verdict."""
    if v is None:
        return None
    return {
        "run": v["run"],
        "verdict": VERDICT.states(v["verdict"]),
        "heldout": VERDICT.states(v["heldout"]),
        "unreadable": v["verdict"] is not None and VERDICT.states(v["verdict"]) is None,
    }


def verdict_summary(v: dict | None) -> dict | None:
    """An improve loop's verdict in one line for pai ui: the overall state, heldout.json's rows in place of the
    held-out ones, and how many criteria passed. overall None: no verdict."""
    if v is None:
        return None
    ver, held = (v[n] if isinstance(v[n], dict) and not v[n].get("_unreadable") else {} for n in ("verdict", "heldout"))
    rows = [
        c
        for c in (
            *(c for c in ver.get("criteria") or [] if not held or c.get("scope") != "heldout"),
            *(held.get("criteria") or []),
        )
        if isinstance(c, dict) and c.get("status") in VERDICT.STATUSES
    ]
    # a scene that the trained run lost fails the verdict also when no criterion row is readable
    decided = rows or VERDICT.lost(ver.get("scenes"))
    return {
        "run": v["run"],
        "overall": VERDICT.overall(rows, ver.get("scenes")) if decided and ver.get("kind") == "verdict" else None,
        "passed": sum(c["status"] == "PASS" for c in rows),
        "criteria": len(rows),
    }


def verdict_request(reader, execution: str, library: str) -> dict[str, str]:
    """The env of bin/flywheel.py verdict: an improve loop's verdict run and the held-out library (an absolute path).
    BadKey for another machine, a loop without criteria, or no verdict.json yet."""
    arn = reader.find_execution(execution)
    x = reader.execution(arn)
    if x["machine"] != IMPROVE_MACHINE:
        raise BadKey(f"{execution[:80]!r}: not an execution of the improve loop (pai-auto-improve-loop)")
    v = improve_verdict(reader, (reader.pipeline_children(x["machine"], arn) or {}).get("runs"))
    if v is None:
        raise BadKey(
            f"{x['name']}: an improve loop without criteria has no verdict: start one with "
            + hints.cmd(["pipeline", "improve"], "...", "--criteria", "FILE", "--eval-library", "LIB")
        )
    if not isinstance(v["verdict"], dict) or v["verdict"].get("_unreadable"):
        raise BadKey(
            f"{x['name']} ({x['status']}): no readable verdict.json in {v['run']} yet: the loop writes it "
            "after the trained AlpaSim run"
        )
    return {"VERDICT_RUN": v["run_id"], "LIBRARY": str(Path(library).resolve()), "EXECUTION": x["name"]}


# --- pai ui: the Flywheel band and page, the component page, a gate's Decision panel and the mining review ----------
UI_RUNS = 20  # newest runs of each flywheel run folder that the page reads
UI_LIST = 4000  # objects listed under one runs/stage=<flywheel stage>/
# NO-GO is evidence that ran (the candidate did not improve); only FAILED, a run that did not complete, is failed
VERDICT_LAMP = {"GO": "ok", "NO-GO": "negative", "INCONCLUSIVE": "caution", "FAILED": "failed"}
OPEN = ("candidate", "confounded")  # the states that wait for the owner's decision once a gate has run
DEPLOY = "PhysicalAiAutoBase"  # the deploy that lands an approved pin version


def _files(reader, stage: str, name: str, limit: int = UI_RUNS) -> list[tuple[str, dict]]:
    """(run ID, its file `name` as a JSON object) of the newest runs of stage, newest first. The file is written once,
    so the Reader keeps it for good."""
    prefix = f"runs/stage={stage}/"
    reader.check_key("gpu", prefix)
    found = []
    for o in reader.list_prefix("gpu", prefix, delimiter=False, limit=UI_LIST)["objects"]:
        p = layout.parse_key("artifacts", o["key"])
        if p and p["template"] == "run" and p["stage"] == stage and p["path"] == name:
            found.append((p["run_id"], o["key"], version(o)))
    found = sorted(found, reverse=True)[:limit]  # a ULID sorts by its time first
    docs = reader.pool.map(lambda f: reader.json_at("gpu", f[1], f[2]), found)
    return [(rid, d) for (rid, _, _), d in zip(found, docs) if isinstance(d, dict) and not d.get("_unreadable")]


def _run_ref(value, stage: str | None = None) -> str | None:
    """<stage>/<run-id> of a reference that names its stage (of `stage` when given), else None."""
    try:
        got = layout.parse_run_ref(value, stage) if isinstance(value, str) else (None, None)
    except ValueError:
        return None
    return f"{got[0]}/{got[1]}" if got[0] else None


# A gate.json metric state as a lamp. A FAIL is a metric that did not pass, not a failed run
METRIC_LAMP = {
    "PASS": ("ok", "Pass"),
    "FAIL": ("negative", "Did not pass"),
    "INSUFFICIENT_EVIDENCE": ("caution", "Few pairs"),
    "MISSING": ("caution", "Missing"),
    "ERROR": ("caution", "Error"),
    "NO_MAP": ("caution", "No map"),
    "NO_ACTORS": ("caution", "No road users"),
    "PENDING": ("idle", "Pending"),
}


def gate_warnings(g: dict) -> list[tuple[str, str]]:
    """The warnings of a gate.json, each (a few words for a row, the run page's sentence). A warm_up without its
    missing list is not read, as bin/flywheel.py reads none."""
    out = []
    if g.get("state") == "confounded":
        out.append(
            (
                "another component changed too",
                "Another component changed too (confounded): the registry approves no confounded version. "
                "Reject it, then gate a candidate of one change",
            )
        )
    diff = g.get("diff") if isinstance(g.get("diff"), dict) else {}
    if diff.get("verdict") == "not comparable":
        out.append(
            (
                "the pair of launches is not comparable",
                "The pair of launches is not comparable (the runs diff above): its verdict is not evidence of "
                "this component",
            )
        )
    warm = g.get("warm_up") if isinstance(g.get("warm_up"), dict) else {}
    finite = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)  # noqa: E731
    sides = {
        s: [x for x in warm.get(s) or [] if finite(x)][:4] if isinstance(warm.get(s), list) else []
        for s in ("baseline", "candidate")
    }
    missing = [s for s in sides if s in warm["missing"]] if isinstance(warm.get("missing"), list) else None
    w = {**sides, "same": False if warm.get("same") is False and all(sides.values()) else None, "missing": missing}
    if missing is not None and AL.warm_up_warns(w):
        short = "the warm-ups differ" if w["same"] is False else "a warm-up is not recorded"
        out.append((short, warm_up_say(w)))
    return out


def warm_up_say(w: dict) -> str:
    """A gate's warm-up warning for the page. The sides go apart by ";", as a side can list several."""

    def side(s: str) -> str:
        if s not in w["missing"]:
            return AL.seconds_text(w[s])
        return f"{AL.seconds_text(w[s])} on some launches, not recorded on others" if w[s] else "not recorded"

    head = f"Warm-up on the logged path: baseline {side('baseline')}; candidate {side('candidate')}"
    if w["same"] is False:
        return f"{head}: they differ, so a delta can come from the warm-up (it sets the first scored step)."
    return (
        f"{head}: a wizard-config.yaml of the {' and the '.join(w['missing'])} has no force_gt_duration_us, so the "
        "record does not say which warm-up ran (a delta can come from it)."
    )


# A metric row's state after its name (wrong_lane has too few pairs)
METRIC_SAYS = {
    "FAIL": "did not pass",
    "INSUFFICIENT_EVIDENCE": "has too few pairs",
    "MISSING": "is missing",
    "ERROR": "has an error",
    "NO_MAP": "has no map",
    "NO_ACTORS": "has no road users",
    "PENDING": "is pending",
}


def gate_checks(g: dict) -> list[str]:
    """A gate's metric rows that did not pass, in words. gate.json's text goes onto the page and into a confirmation,
    so a name that is no metric name shows as the page's own words. The row still counts, so no failure hides."""
    from pipeline_cli.lib import bench as lib_bench  # lib.bench imports this module

    word = lambda v: METRIC_SAYS[v] if isinstance(v, str) and v in METRIC_SAYS else "has an unknown state"  # noqa: E731
    name = lambda v: (  # noqa: E731
        lib_bench.metric_words("library", v)["label"]
        if AL.METRIC_RE.fullmatch(v)
        else "a metric with a name that cannot be shown"
    )
    # too few pairs: how many of the least that a decision needs (a count, no value)
    least = g.get("min_pairs") if _is_count(g.get("min_pairs")) else AL.P.MIN_PAIRS
    few = lambda m: f" ({m['pairs']} of {least})" if _is_count(m.get("pairs")) else ""  # noqa: E731
    return [
        f"{name(m['metric'])} {word(m.get('state'))}{few(m) if m.get('state') == 'INSUFFICIENT_EVIDENCE' else ''}"
        for m in _open_rows(g)
    ]


def _is_count(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _open_rows(g: dict) -> list[dict]:
    """The metric rows of a harness gate that did not pass, in the file's order."""
    rows = [m for m in g.get("metrics") or [] if isinstance(m, dict)] if isinstance(g.get("metrics"), list) else []
    return [m for m in rows if isinstance(m.get("metric"), str) and m.get("state") != "PASS"]


def gate_checks_word(g: dict) -> str | None:
    """The metric rows that did not pass, in a few words by state, or None. Too few pairs is no verdict: a GO with one
    must not read as a metric that did not pass."""
    rows = _open_rows(g)
    if not rows:
        return None
    fails = sum(m.get("state") == "FAIL" for m in rows)
    few = sum(m.get("state") == "INSUFFICIENT_EVIDENCE" for m in rows)
    # an error, or a state this page does not know, is not a row that was only left out
    bad = sum(m.get("state") not in METRIC_SAYS or m.get("state") == "ERROR" for m in rows)
    parts = [
        (fails, "did not pass"),
        (bad, "with an error"),
        (few, "with too few pairs"),
        (len(rows) - fails - few - bad, "not checked"),
    ]
    said = [(n, w) for n, w in parts if n]
    return ", ".join(f"{_plural(n, 'metric') if i == 0 else n} {w}" for i, (n, w) in enumerate(said))


def gate_runs(reader, component: str | None = None, limit: int = UI_RUNS) -> list[dict]:
    """The newest harness gates, newest first, as rows of words, states and run IDs."""
    out = []
    for rid, d in _files(reader, GATE, "gate.json", limit):
        comp, key = d.get("component"), d.get("version_key")
        if not isinstance(comp, str) or not FW.is_key(key) or component not in (None, comp):
            continue
        cb = d.get("candidate_batch") if isinstance(d.get("candidate_batch"), dict) else {}
        out.append(
            {
                "run": f"{GATE}/{rid}",
                "run_id": rid,
                "component": comp,
                "version": key,
                "verdict": d.get("verdict") if d.get("verdict") in VERDICT_LAMP else None,
                "gate_live": d.get("live_version_key") if FW.is_key(d.get("live_version_key")) else None,
                "warnings": [short for short, _ in gate_warnings(d)],
                "checks": gate_checks(d),
                "checks_word": gate_checks_word(d),
                "candidate": _run_ref(d.get("candidate"), CANDIDATE),
                "batch": _run_ref(cb.get("run"), BATCH),
                "at": lib_runs.name_time(rid),
            }
        )
    return out


def _reviews(reader) -> dict:
    """{mine run: its newest review}: the run, complete and the counts."""
    out = {}
    for rid, d in _files(reader, REVIEW, "review.json", UI_RUNS * 2):
        mine = _run_ref(d.get("mine_run"), MINE)
        if mine and mine not in out:  # newest first
            out[mine] = {
                "run": f"{REVIEW}/{rid}",
                "run_id": rid,
                "complete": d.get("complete") is True,
                **{k: len(d[k]) if isinstance(d.get(k), list) else 0 for k in ("kept", "dropped", "undecided")},
                "at": lib_runs.name_time(rid),
            }
    return out


def newest_review_run(reader, mine_run: str) -> str | None:
    """The newest review of a failure set, else None, from a listing read again now: a review saved a moment ago
    counts, as the page's save refuses to undo it."""
    reader.list_prefix("gpu", f"runs/stage={REVIEW}/", delimiter=False, limit=UI_LIST, recheck=0, wait=True)
    got = _reviews(reader).get(_run_ref(mine_run, MINE))
    return got["run"] if got else None


def mine_runs(reader, limit: int = UI_RUNS) -> list[dict]:
    """The newest failure sets, newest first: the source run, the scenes, the training candidates (a held-out scene is
    none) and the newest review."""
    reviews, out = _reviews(reader), []
    for rid, d in _files(reader, MINE, "failures.json", limit):
        try:
            MINING.check_failures(d)
        except MINING.Refused:
            continue
        ref = f"{MINE}/{rid}"
        out.append(
            {
                "run": ref,
                "run_id": rid,
                "source": _run_ref((d.get("source") or {}).get("run")),
                "scenes": len(d["scenes"]),
                "candidates": sum(s["training"] is not False for s in d["scenes"]),
                "review": reviews.get(ref),
                "at": lib_runs.name_time(rid),
            }
        )
    return out


def generate_runs(reader, limit: int = UI_RUNS) -> list[dict]:
    """The newest flywheel-generate runs, newest first: their review and mine runs, jobs and Transfer runs. IDs and
    counts only."""
    out = []
    for rid, d in _files(reader, GENERATE, "generate.json", limit):
        try:
            GEN.check(d)
        except GEN.Refused:
            continue
        out.append(
            {
                "run": f"{GENERATE}/{rid}",
                "run_id": rid,
                "review_run": _run_ref(d.get("review_run"), REVIEW),
                "mine_run": _run_ref(d.get("mine_run"), MINE),
                "jobs": len(d["jobs"]),
                "transfer": GEN.runs(d),
                "at": lib_runs.name_time(rid),
            }
        )
    return out


# --- The step navigator of #/flywheel and the Flywheel's record pages (turn_steps) ---------------------------------
INNER_STEPS = (
    ("mine", "Mine"),
    ("review", "Review"),
    ("variants", "Variants"),
    ("export", "Export"),
    ("train", "Train"),
    ("test", "Test"),
    ("decide", "Decide"),
    ("registry", "Registry"),
    ("cycle", "Cycle"),
)
# the gate step has its run page's name (ui/app_common.py EXTRA_STEPS)
META_STEPS = (
    ("candidate", "Candidate"),
    ("gate", "Upgrade gate"),
    ("decide", "Decide"),
    ("deploy", "Deploy"),
    ("cycle", "Cycle"),
)
OPTIONAL_STEPS = ("variants", "export")
TURNS_SHOWN = 6  # a record page finds its turn among them
RUNNING_BATCHES = 5  # the newest library batch runs whose run.json the page reads
NOT_RECORDED = "Not recorded"
NOT_STARTED = "Not started"
# A NO-GO is a gate that completed with a negative verdict, not a failed job
VERDICT_STEP = {"GO": "done", "NO-GO": "negative", "INCONCLUSIVE": "caution", "FAILED": "failed"}
TRANSFER_STAGE = f"transfer-stage{SFN_SUFFIX}"  # an execution named by its run ID
VERSIONS = "fw-versions"  # a decision's step jumps to this section of a component's page


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _href(ref: str | None) -> str | None:
    """pai ui's page of a run <stage>/<run-id>: a cycle opens on the Flywheel."""
    if not ref:
        return None
    stage, _, rid = ref.partition("/")
    return f"#/flywheel/cycle/{rid}" if stage == CYCLE else f"#/run/gpu/{stage}/{rid}"


def _exec_href(x: dict) -> str:
    return "#/exec/" + urllib.parse.quote(x["arn"], safe="")


def _step(state: str, word: str, **kw) -> dict:
    """A turn's step: states, counts and IDs only. plan: the next command. jump: the section of its page."""
    return {"state": state, "word": word, **{k: v for k, v in kw.items() if v is not None}}


def _verdict_step(verdict, **kw) -> dict:
    return _step(VERDICT_STEP.get(verdict, "todo"), verdict or "No verdict", **kw)


def running_now(reader) -> dict:
    """What runs now: the running executions of each loop, and the library batch runs that run."""
    live = lambda key: [  # noqa: E731
        {"name": x["name"], "arn": x["arn"], "started": x.get("started")}
        for x in reader.executions(key)
        if x["status"] == "RUNNING"
    ]
    folders = sorted(reader.run_folders_listed("gpu", BATCH)["folders"], reverse=True)[:RUNNING_BATCHES]
    docs = reader.pool.map(lambda f: reader.get_json("gpu", f[1] + "run.json", ttl=20), folders)
    batches = [
        {"run": f"{BATCH}/{rid}"}
        for (rid, _), rj in zip(folders, docs)
        if isinstance(rj, dict)
        and rj.get("status") == "RUNNING"
        and reader.run_status("gpu", BATCH, rid)["status"] == "RUNNING"
    ]
    return {
        "improve": live(IMPROVE_MACHINE),
        "outer": live(OUTER_MACHINE),
        "library": live(LIBRARY_MACHINE),
        "transfer": live(TRANSFER_STAGE),
        "batches": batches,
    }


def _number(steps: list[dict], names: tuple) -> list[dict]:
    """Each step with its number, key, name and optional. A step without a record is Not started when no later step
    has one, or Optional. Not recorded stays for a gap: its record is outside the runs that the page reads."""
    out = [
        {"n": i + 1, "key": k, "name": n, "optional": k in OPTIONAL_STEPS, **s}
        for i, ((k, n), s) in enumerate(zip(names, steps))
    ]
    later = False
    for s in reversed(out):
        if s["word"] != NOT_RECORDED:
            later = later or bool(s.get("ref") or s.get("at")) or s["state"] not in ("todo", "optional")
        elif s["optional"]:
            s["word"] = "Optional"
        elif not later:
            s["word"] = NOT_STARTED
    return out


def turn_steps(d: dict, recs: list, exports: list | None, running: dict) -> dict:
    """The steps of each loop's turns for pai ui. An Inner turn is a failure set: its Test is its cycle's library
    batch, its Decide the policy decision that names that batch. A Meta turn is a pin component's candidate version.
    steps holds each loop's current turn, turns the others, newest first. exports None: they did not read."""
    waiting = d["waiting"]
    reviews = {w["mine_run"]: w for w in waiting if w["kind"] == "review"}
    decides = {(w["component"], w["version"]): w for w in waiting if w["kind"] == "decide" and not w.get("batch")}
    drift = {w["component"] for w in waiting if w["kind"] == "drift"}
    comps = {c["component"]: c for c in d["components"]}
    policy = [c for c in d["components"] if c["role"] == POLICY]
    by_mine: dict = {}
    for c in d["cycles"]:
        by_mine.setdefault(c["refs"].get("failure_set"), c)
    gens: dict = {}
    for g in d["generate_runs"]:
        gens.setdefault(g["mine_run"], g)
    decided: dict = {}  # evidence run -> its policy decision
    for r in recs:
        if (comps.get(r["component"]) or {}).get("role") != POLICY:
            continue
        for e in r["events"]:
            for ev in e.get("evidence") or []:
                if isinstance(ev, dict) and isinstance(ev.get("run"), str):
                    decided[ev["run"]] = (r["component"], r["version_key"], r["state"], e.get("at"))
    deploy = hints.cmd(["infra", "deploy"], DEPLOY)

    def land(comp: str, version: str, state: str, at) -> dict:
        """Registry / Deploy: an approved version that is live, or due for its deploy. An artefact has none."""
        c = comps.get(comp) or {}
        href = f"#/flywheel/component/{comp}"
        if comp in drift:
            return _step("waits", "Waits for you", sub="the live version is not approved", href=href)
        if state == "rejected" and c.get("live") != version:  # a rejected version is never deployed
            return _step("optional", "Not deployed", sub="rejected", href=href)
        if c.get("live") == version and state != "approved":
            return _step("todo", "Live, not approved", href=href)
        if state != "approved":
            return _step("todo", "After approval", href=href)
        if c.get("artefact"):
            return _step("done", "Approved", sub="no deploy: an artefact", href=href, at=at)
        if c.get("live") == version:
            return _step("done", "Live", href=href)
        return _step("todo", "Deploy due", href=href, plan=deploy)

    def inner(m: dict) -> list[dict]:
        ref, rv, cyc = m["run"], m["review"], by_mine.get(m["run"])
        refs, st = (cyc or {}).get("refs") or {}, (cyc or {}).get("stages") or {}
        complete, kept = bool(rv and rv["complete"]), bool(rv and rv["kept"])
        page = f"#/flywheel/review/{m['run_id']}"
        w = reviews.get(ref)
        if w and cyc:
            # A closed cycle took the review as it was: its undecided scenes no longer wait
            review = _step(
                "optional",
                f"Closed with {w['undecided']} undecided",
                sub="the cycle took the kept scenes",
                href=page,
                ref=rv and rv["run"],
                at=w["at"],
            )
        elif w:
            review = _step(
                "waits",
                "Waits for you",
                sub=_plural(w["undecided"], "undecided scene"),
                href=page,
                ref=rv and rv["run"],
                at=w["at"],
            )
        elif complete:
            review = _step(
                "done",
                "Complete",
                sub=f"{rv['kept']} kept · {rv['dropped']} dropped",
                href=page,
                ref=rv["run"],
                at=rv["at"],
            )
        else:
            review = _step(
                "optional",
                "Nothing to review",
                sub="no failure" if not m["scenes"] else "every scene held out",
                href=page,
            )
        g = gens.get(ref)
        if g:
            ids = {t.split("/", 1)[1] for t in g["transfer"]}
            live = [x for x in running["transfer"] if x["name"] in ids]
            # Only the cycle record says whether a variant counted. A generate run says only that its jobs started
            failed = not live and st.get("generated") is False
            variants = _step(
                "running" if live else "failed" if failed else "done",
                "Running" if live else "Failed" if failed else "Done",
                sub=_plural(g["jobs"], "Transfer job"),
                href=_href(g["run"]),
                ref=g["run"],
                at=g["at"],
            )
        else:
            variants = _step(
                "optional",
                NOT_RECORDED,
                plan=hints.cmd(["flywheel", "generate"], review=rv["run"], preset="<presets>")
                if kept and complete
                else None,
            )
        mine_exports = [v for v in exports or [] if v.get("mine_run") == ref]
        if exports is None:
            export = _step("optional", "Not read", sub="the exports did not read")
        elif mine_exports:
            # the rows list by dataset, then version: take the newest export over all datasets
            v = max(mine_exports, key=lambda x: str(x.get("created_at") or ""))
            name = f"{v['dataset']}@{v['version']}"
            state, word = {
                "complete": ("done", "Complete"),
                "open": ("caution", "Not ended"),
                "revoked": ("optional", "Revoked"),
            }.get(v["state"], ("failed", "Does not open"))
            export = _step(state, word, sub=name, href=f"#/flywheel/export/{name}", at=v.get("created_at"))
        else:
            export = _step(
                "optional",
                NOT_RECORDED,
                plan=hints.cmd(
                    ["flywheel", "export", "policy"],
                    review=rv["run"],
                    criteria="<criteria.yaml>",
                    eval_library="<library.yaml>",
                )
                if kept and complete
                else None,
            )
        # A running improve loop or library batch is no step until its cycle record links it (loose, below)
        if cyc and refs.get("training"):
            train = _step(
                "done" if st.get("trained") else "failed",
                "Done" if st.get("trained") else "Failed",
                href=_href(refs["training"]),
                ref=refs["training"],
                at=cyc["at"],
            )
        elif cyc:
            train = _step("todo", "Not run", sub="the cycle has no training")
        else:
            train = _step(
                "todo",
                NOT_RECORDED,
                plan=hints.cmd(
                    ["pipeline", "improve"], mine_run=ref, criteria="<criteria.yaml>", eval_library="<library.yaml>"
                )
                if kept and complete
                else None,
            )
        tested = refs.get("evaluation") or refs.get("improve")
        if cyc:
            test = _verdict_step(cyc["verdict"], href=_href(tested), ref=tested, at=cyc["at"])
        else:
            test = _step("todo", NOT_RECORDED)
        x = decided.get(refs.get("evaluation"))
        if x:
            comp, version, state, at = x
            decide = _step(
                {"approved": "done", "rejected": "negative", "retired": "done"}.get(state, "todo"),
                state.capitalize(),
                href=f"#/flywheel/component/{comp}",
                jump=VERSIONS,
                at=at,
            )
            registry = land(comp, version, state, at)
        elif cyc and not refs.get("training"):
            decide = _step("optional", "Nothing to approve", sub="the cycle has no training")
            registry = _step("optional", "Nothing to approve", sub="the cycle has no training")
        else:
            gym = [c for c in policy if c["artefact"] == "alpagym_run"]
            ok = cyc and cyc["verdict"] == "GO" and refs.get("training") and refs.get("evaluation") and len(gym) == 1
            decide = _step(
                "todo",
                "Not decided" if cyc else NOT_RECORDED,
                plan=hints.cmd(
                    ["flywheel", "registry", "approve"],
                    gym[0]["component"],
                    refs["training"],
                    evidence=refs["evaluation"],
                )
                if ok
                else None,
            )
            registry = _step("todo", "After approval" if cyc else NOT_RECORDED)
        if cyc:
            cycle = _verdict_step(
                cyc["verdict"], href=_href(f"{CYCLE}/{cyc['cycle']}"), ref=f"{CYCLE}/{cyc['cycle']}", at=cyc["at"]
            )
        else:
            cycle = _step(
                "todo",
                NOT_RECORDED,
                plan=hints.cmd(["flywheel", "cycle", "close"], rv["run"], "<improve-execution>") if complete else None,
            )
        mine = _step("done", "Done", sub=_plural(m["scenes"], "scene"), href=_href(ref), ref=ref, at=m["at"])
        return _number([mine, review, variants, export, train, test, decide, registry, cycle], INNER_STEPS)

    def outer_turn(x: dict) -> list[dict]:
        """The turn of a running Outer loop before its failure set is written."""
        first = _step("running", "Running", sub="the Outer loop", href=_exec_href(x))
        return _number([first, *(_step("todo", NOT_RECORDED) for _ in INNER_STEPS[1:])], INNER_STEPS)

    def meta(comp: str, version: str, g: dict | None, rec: dict | None) -> list[dict]:
        state = rec["state"] if rec else None
        last = ((rec or {}).get("events") or [{}])[-1]
        ev = [_run_ref(e.get("run"), CANDIDATE) for e in last.get("evidence") or [] if isinstance(e, dict)]
        cand = (g or {}).get("candidate") or next((r for r in ev if r), None)
        at = last.get("at")
        candidate = _step(
            "caution" if state == "confounded" else "done",
            "Confounded" if state == "confounded" else "Done",
            sub=f"{comp} {version[:12]}",
            href=_href(cand),
            ref=cand,
        )
        if g:
            n, cs = len(g["warnings"]), len(g["checks"])
            word = (g["verdict"] or "No verdict") + (f", {_plural(n, 'warning')}" if n else "")
            gstate = VERDICT_STEP.get(g["verdict"], "todo")
            gate = _step(
                "caution" if gstate == "done" and (n or cs) else gstate,
                word,
                sub=g.get("checks_word") if cs else None,
                href=_href(g["run"]),
                ref=g["run"],
                at=g["at"],
            )
        else:
            gate = _step(
                "todo", NOT_RECORDED, plan=hints.cmd(["flywheel", "gate"], comp, candidate=cand) if cand else None
            )
        if (comp, version) in decides:
            decide = _step(
                "waits",
                "Waits for you",
                href=_href(g["run"]) if g else None,
                jump="run-decision",
                at=decides[(comp, version)]["at"],
            )
        elif state in ("approved", "rejected", "retired"):
            decide = _step(
                {"rejected": "negative"}.get(state, "done"),
                state.capitalize(),
                href=f"#/flywheel/component/{comp}",
                jump=VERSIONS,
                at=at,
            )
        else:
            decide = _step("todo", "Not decided" if g else NOT_RECORDED)
        cy = next(
            (
                c
                for c in d["cycles"]
                if c["loop"] == "meta" and g and g["batch"] and c["refs"].get("evaluation") == g["batch"]
            ),
            None,
        )
        if cy:
            cycle = _verdict_step(
                cy["verdict"], href=_href(f"{CYCLE}/{cy['cycle']}"), ref=f"{CYCLE}/{cy['cycle']}", at=cy["at"]
            )
        else:
            closed = g and g["batch"] and state in ("approved", "rejected")
            cycle = _step(
                "todo", NOT_RECORDED, plan=hints.cmd(["flywheel", "cycle", "close"], g["batch"]) if closed else None
            )
        return _number([candidate, gate, decide, land(comp, version, state, at), cycle], META_STEPS)

    turns = {"inner": [], "meta": []}
    mines = d["mine_runs"][:TURNS_SHOWN]
    for x in running["outer"]:
        if not mines or (x.get("started") or "") > (mines[0]["at"] or ""):
            turns["inner"].append(outer_turn(x))
            break
    turns["inner"] += [inner(m) for m in mines]
    by_key = {(r["component"], r["version_key"]): r for r in recs}
    seen: set = set()
    for g in d["gates"]:  # newest first: each version once, with its newest gate
        k = (g["component"], g["version"])
        if k not in seen:
            seen.add(k)
            turns["meta"].append((g["at"] or "", meta(*k, g, by_key.get(k))))
    for k, r in by_key.items():  # a candidate without a gate yet
        if k not in seen and r["state"] in OPEN and not (comps.get(k[0]) or {}).get("artefact"):
            turns["meta"].append((_newest(r), meta(*k, None, r)))
    turns["meta"] = [s for _, s in sorted(turns["meta"], key=lambda t: t[0], reverse=True)][:TURNS_SHOWN]
    out = d["loops"]["outer"]
    # A run that no record links yet goes in the rail's head, so no step claims a run that another turn may own
    loose = []
    if running["improve"]:
        loose.append({"name": "Improve loop", "href": _exec_href(running["improve"][0])})
    if running["batches"] or running["library"]:
        b = running["batches"][0] if running["batches"] else None
        loose.append({"name": "Library batch", "href": _href(b["run"]) if b else _exec_href(running["library"][0])})
    return {
        "steps": {
            **{loop: _current(ts)[0] for loop, ts in turns.items()},
            "outer": {
                "state": out["state"],
                "word": out["word"],
                **({"href": _exec_href(running["outer"][0])} if running["outer"] else {}),
            },
            "running": loose,
        },
        "turns": {loop: _current(ts)[1] for loop, ts in turns.items()},
    }


def _current(turns: list) -> tuple[list, list]:
    """(the current turn: the newest that waits for you, else the newest; the other turns)."""
    i = next((n for n, t in enumerate(turns) if any(s["state"] == "waits" for s in t)), 0)
    return (turns[i] if turns else []), turns[:i] + turns[i + 1 :]


def decide_waits(d: dict, waits: list[dict]) -> dict:
    """d's steps with each waiting driver plugin decision in the Decide step of the Inner turn that tests its batch.
    Any other wait stays in Waiting for you only."""
    by = {w["batch"]: w for w in waits}

    def turn(steps: list[dict]) -> list[dict]:
        test = next((s for s in steps if s["key"] == "test"), {})
        w = by.get(test.get("ref"))
        if not w:
            return steps
        wait = _step(
            "waits",
            "Waits for you",
            sub=f"{w['verdict'] or 'no verdict'}, graded by plugin",
            href=_href(w["batch"]),
            jump="run-decision",
            at=w["at"],
        )
        own = ("n", "key", "name", "optional")
        return [{**{k: s[k] for k in own}, **wait} if s["key"] == "decide" else s for s in steps]

    st, tu = d["steps"], d["turns"]
    return {
        **d,
        "steps": {**st, "inner": turn(st["inner"])},
        "turns": {**tu, "inner": [turn(t) for t in tu["inner"]]},
    }


def _loop(newest: dict | None, n: int) -> dict:
    """A loop's lamp from its newest cycle: its verdict word, or none yet."""
    if newest is None:
        return {"state": "idle", "word": "No cycles yet", "cycle": None, "cycles": 0}
    v = newest["verdict"]
    return {
        "state": VERDICT_LAMP.get(v, "idle"),
        "word": v or "No verdict",
        "cycle": newest["cycle"],
        "at": newest["at"],
        "cycles": n,
    }


def drift_next(c: dict) -> dict:
    """{say, cmd} for a live version that is not approved, cmd None for a decision on the page. A live version with no
    record next to others is gated, not recorded: init would approve it with no evidence."""
    why, state = str(c.get("why") or ""), c.get("state")
    if "pins.env" in why:
        return {
            "say": f"Deploy {DEPLOY}, so that its pins.env holds the pins of the checkout",
            "cmd": hints.cmd(["infra", "deploy", DEPLOY]),
        }
    if not state and not c.get("versions"):
        return {
            "say": "Record the deployed versions in the registry",
            "cmd": hints.cmd(["flywheel", "registry", "init"]),
        }
    if not state:
        # deployed before its gate (ADR-011): approve or reject it on a gate's evidence, a person's decision
        return {
            "say": f"Gate the live version and decide it on its evidence, or pin an approved version and deploy {DEPLOY}",
            "cmd": None,
        }
    if state in OPEN:
        return {"say": "Decide the live version on its gate (its component page links it)", "cmd": None}
    return {
        "say": f"Pin an approved version in pins/, then deploy {DEPLOY}",
        "cmd": hints.cmd(["infra", "deploy", DEPLOY]),
    }


def overview(reader, exports=None) -> dict:
    """pai ui's Flywheel band and page: the registry, the waiting list (decisions, reviews, then live versions not
    approved), each loop's lamp, the state counts, the newest records and turn_steps. setup False without a good Spec.
    exports: called for the Export step's rows, Not read when it fails."""
    try:
        sp = spec()
    except NotFound as e:
        return {"setup": False, "why": str(e), "next": hints.cmd(["flywheel", "registry", "init"])}
    except BadKey as e:
        return {"setup": False, "error": str(e)}
    reg, recs = _registry(reader, sp)
    gates, mines, cyc = gate_runs(reader), mine_runs(reader), cycles(reader, limit=UI_RUNS)
    states_of = {(r["component"], r["version_key"]): r["state"] for r in recs}
    gates = [
        {**g, "decided": s if (s := states_of.get((g["component"], g["version"]))) not in (None, *OPEN) else None}
        for g in gates
    ]
    open_ = {(r["component"], r["version_key"]): r["state"] for r in recs if r["state"] in OPEN}
    live_of = {c["component"]: c["live"] for c in reg["components"]}
    waiting, gated = [], set()
    for g in gates:  # newest first: each open version once
        k = (g["component"], g["version"])
        if k in open_ and k not in gated:
            gated.add(k)
            waiting.append(
                {
                    "kind": "decide",
                    "component": g["component"],
                    "version": g["version"],
                    "state": open_[k],
                    "gate": g["run"],
                    "verdict": g["verdict"],
                    "warnings": g["warnings"],
                    "checks": g["checks"],
                    "checks_word": g.get("checks_word"),
                    "at": g["at"],
                    # the live version changed since this gate ran: run the gate again
                    "stale": bool(g["gate_live"] and live_of.get(k[0]) and live_of[k[0]] != g["gate_live"]),
                    "commands": {
                        "approve": hints.cmd(["flywheel", "registry", "approve"], *k, evidence=g["run"]),
                        "reject": hints.cmd(["flywheel", "registry", "reject"], *k, evidence=g["run"], note="<why>"),
                    },
                }
            )
    for m in mines:
        rv = m["review"]
        if m["candidates"] and not (rv and rv["complete"]):
            waiting.append(
                {
                    "kind": "review",
                    "mine_run": m["run"],
                    "source": m["source"],
                    "scenes": m["scenes"],
                    "undecided": rv["undecided"] if rv else m["candidates"],
                    "reviewed": bool(rv),
                    "at": m["at"],
                }
            )
    waiting += [
        {
            "kind": "drift",
            "component": c["component"],
            "role": c["role"],
            "live": c["live"],
            "state": c["state"],
            "why": c["why"],
            "next": drift_next(c),
        }
        for c in reg["components"]
        if c["ok"] is False
    ]

    now = running_now(reader)

    def newest(loop: str):
        return next((c for c in cyc["cycles"] if c["loop"] == loop), None)

    n = {loop: sum(c["loop"] == loop for c in cyc["cycles"]) for loop in CY.LOOPS}
    loops = {
        "inner": {
            **_loop(newest("inner"), n["inner"]),
            **({"state": "running", "word": "Running"} if now["improve"] else {}),
        }
    }
    if not reader.machine_arn(OUTER_MACHINE):
        loops["outer"] = {
            "state": "inactive",
            "word": "Off",
            "gate": "[tools.flywheel] schedule = true",
            "cycles": n["outer"],
        }
    else:
        loops["outer"] = {
            **_loop(newest("outer"), n["outer"]),
            **({"state": "running", "word": "Running"} if now["outer"] else {}),
        }
    decide = sum(w["kind"] == "decide" for w in waiting)
    ungated = len(open_) - len(gated)
    loops["meta"] = {
        **_loop(newest("meta"), n["meta"]),
        # a decision waits and nothing is broken: info, not caution
        **({"state": "info", "word": "Waits for you", "decide": decide} if decide else {}),
        **({"ungated": ungated} if ungated else {}),
    }
    states = {s: sum(r["state"] == s for r in recs) for s in FW.STATES}
    d = {
        "setup": True,
        **{k: reg[k] for k in ("spec", "registry_region", "components", "invalid", "truncated")},
        "states": {s: x for s, x in states.items() if x},
        "waiting": waiting,
        "loops": loops,
        "cycles": cyc["cycles"],
        "funnel": cyc["funnel"],
        "mine_runs": mines,
        "gates": gates,
        "generate_runs": generate_runs(reader),
        "contract": MINING.CONTRACT["version"],
        "commands": [hints.cmd(["flywheel", "registry", "check"]), hints.cmd(["flywheel", "cycle", "list"])],
    }
    try:
        got = exports() if exports else None
    except Exception:  # noqa: BLE001  a denied or failed read of datasets/: the Export step says Not read
        got = None
    return {**d, **turn_steps(d, recs, got, now)}


def component_view(reader, name: str) -> dict:
    """pai ui's component page: its versions, the Spec's component, its library's gate policy and its newest gates."""
    sp = spec()
    try:
        c = SPEC.component(sp, name)
    except SPEC.SpecError as e:
        raise NotFound(str(e)) from None
    got = show(reader, name)
    policy = []
    if c["library_file"]:
        try:
            raw = SPEC.read_yaml(Path(c["library_file"])).get("gate_policy")
            parsed = SPEC.P.parse_policy(
                raw, lambda m: SPEC.MC.entry(MINING.CONTRACT, m), lambda m: SPEC.MC.rollout_entry(MINING.CONTRACT, m)
            )
            policy = [
                {"metric": m, **{k: r[k] for k in ("tier", "stat", "max_drop", "direction")}}
                for m, r in parsed["metrics"].items()
            ]
        except (SPEC.SpecError, ValueError, OSError):  # a file changed since the Spec's check shows none
            policy = []
    return {
        "component": name,
        "role": c["role"],
        "pins": c["pins"],
        "artefact": c["artefact"],
        "checkpoint": c["checkpoint"],
        "contract": c["contract"],
        "library": c["library"],
        "library_file": Path(c["library_file"]).name if c["library_file"] else None,
        "stage": c.get("stage"),
        "continue": c.get("continue"),
        "options": c.get("options"),
        "policy": policy,
        "live": got["live"],
        "versions": got["versions"],
        "invalid": got["invalid"],
        "gates": gate_runs(reader, name),
        "spec": {k: sp[k] for k in ("name", "version", "sha256")},
        "commands": [
            hints.cmd(["flywheel", "registry", "show"], name),
            *([hints.cmd(["flywheel", "candidate", "create"], name)] if c["pins"] else []),
        ],
    }


def decision_view(reader, gate: str) -> dict:
    """A gate run page's Decision panel. A verdict that is not GO needs an override. NotFound without gate.json, which
    the gate writes last."""
    _, rid = _ref(gate, GATE, "gate")
    try:
        doc = reader.json_object("gpu", reader.run_base("gpu", GATE, rid) + "gate.json")
    except NotFound:
        raise NotFound(
            f"{GATE}/{rid} has no gate.json: the gate ended before its verdict (a batch did not complete, "
            "or the gate was stopped), so there is nothing to decide. Its log says why; then gate the "
            f"candidate again: {hints.cmd(['flywheel', 'gate'], 'COMPONENT', candidate='RUN')}"
        ) from None
    comp, key = doc.get("component"), doc.get("version_key")
    if not isinstance(comp, str) or not FW.is_key(key):
        raise BadKey(f"{GATE}/{rid}: gate.json names no component version")
    _component(comp)
    try:
        c = SPEC.component(spec(), comp)
    except SPEC.SpecError as e:
        raise BadKey(str(e)) from None
    env, _ = deployed(reader)
    values = SPEC.pin_values(c, env) if env is not None and c["pins"] else None
    live = SPEC.version_key(values) if values else None
    reg = home(reader)
    rkey = layout.registry_key(comp, key)
    reg.check_key("gpu", rkey)
    rec = reg.read_json("gpu", rkey)
    state = rec.get("state") if isinstance(rec, dict) and not FW.record_errors(rec, rkey) else None
    verdict = doc.get("verdict") if doc.get("verdict") in VERDICT_LAMP else None
    diff = doc.get("diff") if isinstance(doc.get("diff"), dict) else {}
    gate_live = doc.get("live_version_key") if FW.is_key(doc.get("live_version_key")) else None
    evidence = f"{GATE}/{rid}"
    return {
        "gate": evidence,
        "component": comp,
        "version": key,
        "verdict": verdict,
        # as the waiting list says it (states only)
        "warnings": [short for short, _ in gate_warnings(doc)],
        "checks": gate_checks(doc),
        "checks_word": gate_checks_word(doc),
        "state": state,
        "live": live,
        "gate_live": gate_live,
        "stale": bool(gate_live and live and live != gate_live),
        "comparable": diff.get("verdict") != "not comparable",
        "diff": diff.get("verdict"),
        "approve": state == "candidate",
        "reject": state in OPEN,
        "override": verdict not in FW.PASSING,
        "commands": {
            "approve": hints.cmd(["flywheel", "registry", "approve"], comp, key, evidence=evidence),
            "reject": hints.cmd(["flywheel", "registry", "reject"], comp, key, evidence=evidence, note="<why>"),
        },
        "deploy": hints.cmd(["infra", "deploy", DEPLOY]),
    }


_VIDEOS_PATH = re.compile(r"videos/(?:[A-Za-z0-9@=._-]{1,160}/[A-Za-z0-9@=._-]{1,160}/)?")


def _is_videos(got) -> bool:
    path = got["path"] if got and got["stage"] == "alpasim" else ""
    return bool(_VIDEOS_PATH.fullmatch(path)) and not {".", ".."} & set(path.split("/"))


def _videos_key(uri) -> str | None:
    m = (
        re.fullmatch(r"s3://[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]/(runs/.+/videos/(?:.+/)?)", uri)
        if isinstance(uri, str)
        else None
    )
    return m.group(1) if m and _is_videos(layout.parse_run_folder("artifacts", m.group(1))) else None


def rollout_video(reader, videos: str) -> dict:
    """The review card's Play rollout: the first video key under a videos/ folder, or None. AlpaSim uploads
    videos/<scene>/<rollout>/<name>.mp4, so the listing goes into the subfolders."""
    got = layout.parse_run_folder("artifacts", videos) if isinstance(videos, str) else None
    if not _is_videos(got):
        raise BadKey("prefix: the videos/ folder of an alpasim run, or a rollout's folder in it")
    reader.check_key("gpu", videos)
    ls = reader.list_prefix("gpu", videos, delimiter=False, limit=UI_LIST)
    return {"videos": videos, "key": min((o["key"] for o in ls["objects"] if o["kind"] == "video"), default=None)}


def _cue_of(failure: dict) -> dict:
    """{metric, at_s, video_s} of a failure's first timed event, each None without one."""
    times = failure.get("times") if isinstance(failure.get("times"), dict) else {}
    num = lambda v: v if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else None  # noqa: E731
    at, vs = num(failure.get("at_s")), num(failure.get("video_s"))
    hit = [
        m
        for m, c in times.items()
        if at is not None and (_metric(m) or m == MINING.LEFT_PATH) and isinstance(c, dict) and c.get("at_s") == at
    ]
    # one crash is several collision metrics at one time: the card names the at-fault one
    metric = min(hit, key=lambda m: m != "collision_at_fault", default=None)
    return {"metric": metric, "at_s": at, "video_s": vs}


def _fired(failure: dict) -> list[str]:
    """The names of the rules that fired on one failure (metrics and all_of groups), never a value."""
    metrics = failure.get("metrics") if isinstance(failure.get("metrics"), (dict, list)) else []
    groups = failure.get("groups") if isinstance(failure.get("groups"), list) else []
    names = [n for n in (*metrics, *groups) if isinstance(n, str)]
    return [n for n in dict.fromkeys(names) if MINING.AL.METRIC_RE.fullmatch(n) or MINING.AL.NAME_RE.fullmatch(n)]


def _video_len(v) -> float | None:
    """A rollout video's length in seconds, else None."""
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0 else None


def review_view(reader, mine_run: str) -> dict:
    """pai ui's mining review: each scene with the names that fired, its launches, up to 5 failures with videos and
    cues, and the newest review. at_s, video_s and the labels are results, for pai ui only (flywheel-ops D9)."""
    _, rid = _ref(mine_run, MINE, "mine run")
    ref = f"{MINE}/{rid}"
    doc = reader.json_object("gpu", reader.run_base("gpu", MINE, rid) + "failures.json")
    try:
        MINING.check_failures(doc)
    except MINING.Refused as e:
        raise BadKey(str(e)) from None
    words = lambda v: [x for x in v if isinstance(x, str)] if isinstance(v, list) else []  # noqa: E731
    scenes = []
    for s in doc["scenes"]:
        fails = [f for f in s["failures"] if isinstance(f, dict)] if isinstance(s.get("failures"), list) else []
        launches, rollouts = {}, []
        for f in fails:
            run = _run_ref(f.get("launch"), "alpasim")
            if run and run not in launches and len(launches) < 5:
                launches[run] = _videos_key(f.get("videos"))
            video = _videos_key(f.get("video"))
            if run and video and len(rollouts) < 5:
                rollouts.append(
                    {
                        "run": run,
                        "rollout": f["rollout"] if type(f.get("rollout")) is int else None,
                        "video": video,
                        **_cue_of(f),
                        # for its label form: the rules that fired (names only) and the video length, a bound of video_s
                        "fired": _fired(f),
                        "video_len_s": _video_len(f.get("video_len_s")),
                    }
                )
        scenes.append(
            {
                "scene": s["scene"],
                "key": s["key"],
                "uuid": s.get("uuid"),
                "odd": words(s["odd"]),
                "metrics": [
                    m
                    for m in words(s["metrics"])
                    if _metric(m) or m in (MINING.FAILED, MINING.FELL_BEHIND, *MINING.IS_CLASSES)
                ],
                "groups": [g for g in words(s.get("groups")) if MINING.AL.NAME_RE.fullmatch(g)],
                "drivers": words(s["drivers"]),
                "failures": len(fails),
                "rear_only": sum(map(MINING.rear_contact_only, fails)),
                "training": s["training"],
                "held_out": words(s.get("held_out")),
                "launches": [{"run": r, "videos": v} for r, v in launches.items()],
                "rollouts": rollouts,
            }
        )
    review = None
    newest = _reviews(reader).get(ref)
    if newest:
        rv = reader.get_json("gpu", reader.run_base("gpu", REVIEW, newest["run_id"]) + "review.json") or {}
        dicts = lambda k: [x for x in rv.get(k) or [] if isinstance(x, dict)] if isinstance(rv.get(k), list) else []  # noqa: E731
        review = {
            **newest,
            "keep": [x.get("key") for x in dicts("kept")],
            "drop": [
                {"key": x.get("key"), "reason": x.get("reason")}
                for x in dicts("dropped")
                if x.get("reason") in MINING.REASONS
            ],
            "note": rv.get("note"),
            "labels": [
                {"key": k, "launch": launch, "rollout": n, **label}
                for (k, launch, n), label in MINING.labels_of(rv).items()
            ],
        }
    split = doc.get("split") if isinstance(doc.get("split"), dict) else {}
    counts = doc.get("counts") if isinstance(doc.get("counts"), dict) else {}
    return {
        "mine_run": ref,
        "run_id": rid,
        "source": _run_ref((doc.get("source") or {}).get("run")),
        "rules": (doc.get("rules") or {}).get("source") if isinstance(doc.get("rules"), dict) else None,
        "split": {"checked": split.get("checked") is True, "file": split.get("file")},
        "counts": {
            k: counts[k] for k in ("launches", "read", "rollouts", "failures") if isinstance(counts.get(k), int)
        },
        "scenes": scenes,
        "review": review,
        "reasons": list(MINING.REASONS),
        # a label's closed lists: the rollout judge's (contract.json)
        "label_lists": {**{k: JC.contract()[k] for k in ("outcomes", "modes")}, "faults": ["ego", "unclear"]},
        "command": hints.cmd(["flywheel", "review"], ref),
    }


def review_labels_body(reader, mine_run: str, keep: list, drop: list, labels: list) -> bytes:
    """The review page's rollout labels as LABELS_FILE JSONL, checked as bin/flywheel.py review checks it. A refusal
    names the rollout."""
    _, rid = _ref(mine_run, MINE, "mine run")
    body = "\n".join(json.dumps(x, separators=(",", ":"), sort_keys=True) for x in labels).encode()

    def who(m: re.Match) -> str:
        i = int(m[1]) - 1
        x = labels[i] if 0 <= i < len(labels) and isinstance(labels[i], dict) else {}
        return f"the label of {x.get('launch')} rollout {x.get('rollout')}" if x else m[0]

    try:
        got = MINING.label_file(body)
        doc = reader.json_object("gpu", reader.run_base("gpu", MINE, rid) + "failures.json")
        MINING.check_failures(doc)
        decided = {k: None for k in keep} | {k: r for k, _, r in (w.rpartition(":") for w in drop)}
        MINING.review_labels(doc, decided, got)
    except MINING.Refused as e:
        raise BadKey(re.sub(r"the labels file, line (\d+)", who, str(e))) from None
    return body


# --- the runs of an external Training stage (docs/design/external-stages.md) ---------------------------------------
EXT_RESULT_SCHEMA = "physical-ai/result"  # result.json of an external run
COMPARE_BLOCKS = 4  # the blocks of one run that a compare shows


def _ext_ref(ref: str) -> tuple[str, str]:
    d, rid = prefixes.parse_ref(ref)
    if lib_runs.layout.ext_stage(d) is None:
        raise BadKey(f"{d}/{rid}: a run of an external stage ext<N>-<name> (docs/design/external-stages.md)")
    return d, rid


def compare_external(reader, a: str, b: str) -> dict:
    """`flywheel compare`: two runs of one external stage: `runs diff`, and each run's status and its blocks marked
    "compare": true, raw (the UI's finish_results masks and cuts them). confidential: either lineage is on
    PhysicalAI-AV data (fail closed), so the CLI prints states only."""
    (da, ra), (db, rb) = _ext_ref(a), _ext_ref(b)
    if da != db:
        raise BadKey(f"{da} and {db}: two runs of one external stage")
    from pipeline_cli.lib import bench as lib_bench  # the lineage walk's modules load only here

    d = lib_runs.diff(reader, f"{da}/{ra}", f"{db}/{rb}")
    out: dict = {"stage": da, "diff": d, "notes": []}
    for side, rid in (("a", ra), ("b", rb)):
        try:
            doc = reader.json_object("gpu", reader.run_base("gpu", da, rid) + "result.json")
        except (NotFound, BadKey):  # a note, not a failed compare
            doc = None
        ok = isinstance(doc, dict) and doc.get("schema") == EXT_RESULT_SCHEMA and doc.get("version") == 1
        if not ok:
            out["notes"].append(f"{side}: {da}/{rid} has no result.json of {EXT_RESULT_SCHEMA} version 1")
        raw = doc.get("blocks") if ok else None
        blocks = [x for x in raw if isinstance(x, dict) and x.get("compare") is True] if isinstance(raw, list) else []
        if ok and not blocks:
            out["notes"].append(f'{side}: its result.json marks no block to compare ("compare": true)')
        out[side] = {
            "ref": f"{da}/{rid}",
            "status": doc.get("status") if ok and isinstance(doc.get("status"), dict) else None,
            "blocks": blocks[:COMPARE_BLOCKS],
        }
    out["titles"] = list(dict.fromkeys(str(x.get("title") or "")[:80] for s in ("a", "b") for x in out[s]["blocks"]))
    try:
        out["confidential"] = any(lib_bench.lineage_confidential(reader, da, r) for r in (ra, rb))
    except Exception:  # noqa: BLE001 - a walk that does not read keeps the values out (fail closed)
        out["confidential"] = True
    return out


def external_component(stage: str) -> dict:
    """The Spec's external_run component of an external stage. NotFound when the Spec has none."""
    comps = [c for c in spec()["components"] if c["artefact"] == "external_run" and c["stage"] == stage]
    if not comps:
        raise NotFound(
            f"the Spec has no component with artefact: external_run and stage: {stage} "
            "(scripts/flywheel/flywheel.example.yaml)"
        )
    return comps[0]


# The statuses of a run that has a next round: a trial or experiment stays RUNNING between its rounds
CONTINUES = ("SUCCEEDED", "RUNNING")


def continue_argv(reader, ref: str, options: tuple = ()) -> dict:
    """`flywheel continue`: the argv of the external tool's next-round command, from the Spec, never from S3. The run
    needs a run.json and a status in CONTINUES. The external plan checks the step itself. Only the command adds
    --yes."""
    d, rid = _ext_ref(ref)
    comp = external_component(d)
    if not comp["continue"]:
        raise NotFound(f"component {comp['name']}: no continue: in the Spec (the external tool's next-round command)")
    bad = [o for o in options if o not in (comp["options"] or [])]
    if bad:
        raise BadKey(
            f"--option {bad[0][:80]!r}: not an option of {comp['name']} (the Spec lists: "
            f"{', '.join(comp['options'] or []) or 'none'})"
        )
    # The program runs with the operator's credentials: only from a Spec that no one else can change
    path = Path(spec()["path"])
    for p in (path, path.parent):
        if p.stat().st_mode & 0o022:
            raise Forbidden(f"{p}: group or others can write it, so its continue: could start anything: chmod go-w")
    # Found on PATH once, so the plan and the start run the same file. which() can give a relative path, which the
    # runner would resolve in the repo root
    program = shutil.which(comp["continue"][0])
    if not program:
        raise NotFound(f"component {comp['name']}: {comp['continue'][0]!r} is not on PATH (continue: in the Spec)")
    program = os.path.abspath(program)
    doc = reader.run_json("gpu", d, rid)
    if not isinstance(doc, dict) or doc.get("run_id") != rid:
        raise NotFound(f"{d}/{rid}: no run.json of that run")
    if doc.get("status") not in CONTINUES:
        raise BadKey(
            f"{d}/{rid} is {str(doc.get('status'))[:40]}: only a SUCCEEDED or RUNNING run continues to a next round"
        )
    return {
        "argv": [program, *comp["continue"][1:], "--run", rid, *dict.fromkeys(options)],
        "component": comp["name"],
        "ref": f"{d}/{rid}",
        "status": doc["status"],
    }


# The words that the external plan's start line may add. Any other word would reach the external CLI unlisted
PLANNED = {"--step": re.compile(r"[a-z][a-z0-9-]{0,39}"), "--round": re.compile(r"[0-9]{1,4}")}


def planned_words(text: str) -> list[str]:
    """The words of `--planned TEXT`: pairs `--step <name>` and `--round <n>`, each key once, no --yes. BadKey
    otherwise."""
    try:
        ws = shlex.split(text or "")
    except ValueError:
        ws = None
    pairs = list(zip(ws[::2], ws[1::2])) if ws is not None and len(ws) % 2 == 0 else None
    if (
        pairs is None
        or len({k for k, _ in pairs}) != len(pairs)
        or not all(k in PLANNED and PLANNED[k].fullmatch(v) and not v.startswith("--yes") for k, v in pairs)
    ):
        raise BadKey(f"--planned {str(text)[:80]!r}: only --step <name> and --round <n>, the plan's start line words")
    return ws


def planned_from(lines, argv: list[str]) -> list[str] | None:
    """The words that the external plan's newest `start it:` line adds after argv, so the start is the plan. None
    without such a line: the plan starts nothing now."""
    for line in reversed(list(lines)):
        if not line.startswith("start it: "):
            continue
        try:
            ws = shlex.split(line[len("start it: ") :])
        except ValueError:
            continue
        if len(ws) < 2 or ws[-1] != "--yes" or Path(ws[0]).name != Path(argv[0]).name or ws[1 : len(argv)] != argv[1:]:
            continue
        return planned_words(shlex.join(ws[len(argv) : -1]))
    return None
