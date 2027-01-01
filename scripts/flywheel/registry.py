#!/usr/bin/env python3
"""The Flywheel registry's records, states and decisions (pai flywheel registry). Standard library, loaded by path,
Python 3.10+. A record holds no pin value and no metric value. Only the operator's credentials write it: bin/flywheel.py
creates it with If-None-Match and changes it with If-Match (docs/design/s3-layout.md).

`registry.py check <artifacts-bucket> <region>` (bin/smoke.sh, bin/setup.sh, reads only): with a Spec it prints one
line and exits 0 when every live version is approved, 4 when one is not, 1 when a read failed. Without a Spec it
prints nothing and exits 10.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RECORD_V = 1
# confounded: a harness candidate whose pins differ from the deployed ones in more than one component of the Spec
STATES = ("candidate", "approved", "rejected", "retired", "confounded")
# None: no record yet. approved -> approved adds evidence (a batch that a later candidate is compared with).
ALLOWED = {
    None: ("candidate", "approved", "rejected", "confounded"),
    "candidate": ("approved", "rejected", "confounded"),
    "approved": ("approved", "rejected", "retired"),
    "rejected": ("candidate", "approved"),
    "retired": ("approved", "rejected"),
    "confounded": ("rejected", "retired"),
}
RETRY = {("rejected", "candidate"), ("rejected", "approved")}
# Who measured the evidence when the harness alone did not: a driver plugin's code ran next to the metrics of its own
# run (docs/design/byo-models.md D9)
GRADED_BY = ("plugin",)
# what an approval takes without an override
PASSING = ("PASS", "GO")
REL_VERDICTS = ("GO", "NO-GO", "INCONCLUSIVE")
GATE = "flywheel-gate"  # a harness gate's run: gate.json holds the verdict
# the rollout judge's agreement check: agreement.json holds the verdict
AGREEMENT, AGREEMENT_VERDICTS = "flywheel-agreement", ("PASS", "FAIL", "INSUFFICIENT_EVIDENCE")
EVENTS_MAX = 100
TEXT_MAX = 300
_CTRL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")  # also line breaks: no forged output line
_HEX64 = re.compile(r"[0-9a-f]{64}")
PINS_ENV_KEY = "code/scripts/pins.env"
SPEC_SETTING = "flywheelSpec"  # [tools.flywheel] spec (stacks/config.py)
REGIONS_SETTING = "gpuRegions"  # [global] gpu_regions: the first is the home (primary) GPU region (app.py)
_REGION = re.compile(r"[a-z]{2}(-gov)?-[a-z]+-[0-9]")  # pipeline_cli/core/env.py REGION_RE
INIT_NOTE = "baseline at init"


class Refused(ValueError):
    """A decision that the registry's rules refuse. The text is one line."""


def _load(name: str, *paths: Path):
    for p in paths:
        if p.is_file():
            spec = importlib.util.spec_from_file_location(name, p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError(f"{paths[0].name} not found")


SPEC = _load("_pai_fw_spec", HERE / "spec.py")
LAYOUT = SPEC.LAYOUT


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def text(name: str, value) -> str | None:
    """An operator's note, override or retry text, or None. Refused when empty, too long or with a control character:
    a record and a terminal show it as it is."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > TEXT_MAX or _CTRL.search(value):
        raise Refused(f"--{name}: 1 to {TEXT_MAX} characters, no control characters")
    return value.strip()


def is_key(value) -> bool:
    return isinstance(value, str) and bool(_HEX64.fullmatch(value))


def pins_env(text_: str) -> dict:
    """{PIN_<name>: value} of a pins.env text. Refused without its last line PIN__END=1 (a cut copy)."""
    got = dict(re.findall(r"^(PIN_[A-Z0-9_]+)='([^'\n]*)'$", text_, re.M))
    if "PIN__END=1" not in text_.splitlines():
        raise Refused(f"{PINS_ENV_KEY} has no PIN__END=1 line (a cut copy): redeploy PhysicalAiAutoBase")
    return got


def evidence_verdict(stage: str, run_json, gates) -> str | None:
    """The verdict word of an evidence run, by the rule of scripts/alpasim_batch.py finish (batch_lamp of
    pipeline_cli/ui). None: a stage with no verdict, or no gates file."""
    if stage in (GATE, AGREEMENT):
        v = gates.get("verdict") if isinstance(run_json, dict) and isinstance(gates, dict) else None
        return v if v in ((*REL_VERDICTS, "FAILED") if stage == GATE else AGREEMENT_VERDICTS) else None
    if stage != "alpasim-batch" or not isinstance(run_json, dict):
        return None
    if run_json.get("exit_code") not in (0, None):
        return "FAILED"
    if not isinstance(gates, dict):
        return None
    rel = gates.get("baseline") if isinstance(gates.get("baseline"), dict) else {}
    checks = gates.get("checks") if isinstance(gates.get("checks"), list) else []
    status = gates.get("status") if isinstance(gates.get("status"), str) else None
    if rel.get("verdict") in REL_VERDICTS and (status == "PASS" or not checks):
        return rel["verdict"]
    return status


def ran_harness(run_json, want: dict, read) -> bool:
    """Whether every launch of a batch has the harness digests of want (read(run_id): its run.json or None). False
    without a launch or with a None in want."""
    if not isinstance(run_json, dict) or not want or any(v is None for v in want.values()):
        return False
    ids = [
        x
        for r in run_json.get("results") or []
        if isinstance(r, dict)
        for x in (r.get("runs") if isinstance(r.get("runs"), list) else [])
    ]
    ids += [
        p.get("run_id") for p in run_json.get("parents") or [] if isinstance(p, dict) and p.get("stage") == "alpasim"
    ]
    if not ids:
        return False
    for rid in dict.fromkeys(str(x) for x in ids):
        got = read(rid) if LAYOUT.RUN_ID_RE.fullmatch(rid) else None
        h = got.get("harness") if isinstance(got, dict) and isinstance(got.get("harness"), dict) else {}
        if any(h.get(k) != v for k, v in want.items()):
            return False
    return True


def new_record(component: dict, key: str, values_ref: dict, spec: dict) -> dict:
    """A record with no event yet (decide() adds the first)."""
    return {
        "v": RECORD_V,
        "component": component["name"],
        "role": component["role"],
        "version_key": key,
        "pins": component["pins"],
        "artefact": component["artefact"],
        "values_ref": values_ref,
        "state": None,
        "spec": {"name": spec["name"], "version": spec["version"], "sha256": spec["sha256"]},
        "events": [],
    }


def decide(
    rec: dict,
    new: str,
    *,
    evidence: list,
    at: str,
    note=None,
    override=None,
    retry=None,
    init: bool = False,
    graded_by: str | None = None,
) -> dict:
    """rec with the decision `new` appended as an event. init allows an approval without evidence."""
    if graded_by is not None and graded_by not in GRADED_BY:
        raise Refused(f"graded_by {str(graded_by)[:40]!r}: one of {', '.join(GRADED_BY)}")
    old = rec.get("state")
    if new not in STATES or new not in ALLOWED.get(old, ()):
        raise Refused(f"{rec['component']} {rec['version_key'][:12]}: {old or 'no record'} cannot become {new}")
    if (old, new) in RETRY and not retry:
        raise Refused(
            f"{rec['component']} {rec['version_key'][:12]} was rejected: --retry TEXT says why it is tried "
            "again (the record keeps it)"
        )
    if retry and (old, new) not in RETRY:
        raise Refused("--retry is only for a version that was rejected")
    if new == "approved":
        if not evidence and not init:
            raise Refused("an approval needs --evidence: the run that shows the version passed")
        # "other": a PASS or GO of another library file does not gate this component
        weak = [e for e in evidence if e.get("verdict") not in PASSING or e.get("other")]
        if weak and not override:
            what = ", ".join(f"{e['run']} is {e.get('other') or e.get('verdict') or 'without a verdict'}" for e in weak)
            raise Refused(
                f"the evidence is not PASS or GO of this component's gate ({what}): approve it only with "
                "--override TEXT, which the record keeps"
            )
        if override and not weak:
            raise Refused("--override is only for evidence that is not PASS or GO of this component's gate")
    elif override:
        raise Refused("--override is only for an approval")
    if new == "rejected" and not note:
        raise Refused("a rejection needs --note TEXT: why (the record keeps it, so the same attempt is not repeated)")
    if len(rec["events"]) >= EVENTS_MAX:
        raise Refused(f"{rec['component']} {rec['version_key'][:12]} has {EVENTS_MAX} events: the record is full")
    event = {"at": at, "state": new, "evidence": list(evidence), "note": note, "override": override, "retry": retry}
    if graded_by:
        event["graded_by"] = graded_by
    return {**rec, "state": new, "events": [*rec["events"], event]}


def record_errors(rec, key: str) -> list:
    """What is wrong with a record read from key (a reader trusts the key over the record)."""
    if not isinstance(rec, dict):
        return ["not a JSON object"]
    got = LAYOUT.parse_key("artifacts", key) or {}
    errs = []
    if rec.get("v") != RECORD_V:
        errs.append(f"v is {rec.get('v')!r}, not {RECORD_V}")
    if rec.get("component") != got.get("component") or rec.get("version_key") != got.get("version_key"):
        errs.append("its component or version_key differs from its key")
    if rec.get("state") not in STATES:
        errs.append(f"state {rec.get('state')!r}")
    if not isinstance(rec.get("events"), list) or not rec["events"]:
        errs.append("no events")
    return errs


def live_rows(spec: dict, deployed: dict | None, record_of) -> list:
    """One row per Spec component: its live version (of the deployed pins.env), the record's state and whether it is
    approved. An artefact has no live version (ok None)."""
    rows = []
    for c in spec["components"]:
        row = {"component": c["name"], "role": c["role"], "live": None, "state": None, "ok": None, "why": ""}
        if c["artefact"]:
            row["why"] = f"an artefact ({c['artefact']}): no deployed version"
        elif deployed is None:
            row.update(ok=False, why=f"no deployed {PINS_ENV_KEY}")
        else:
            values = SPEC.pin_values(c, deployed)
            if values is None:
                row.update(ok=False, why="a pin of it is not in the deployed pins.env")
            else:
                key = SPEC.version_key(values)
                rec = record_of(c["name"], key)
                state = rec.get("state") if isinstance(rec, dict) else None
                row.update(
                    live=key,
                    state=state,
                    ok=state == "approved",
                    why=""
                    if state == "approved"
                    else (f"live version is {state}" if state else "live version is not in the registry"),
                )
        rows.append(row)
    return rows


def check_line(rows: list, cli: str) -> tuple:
    """(exit code, one line) of live_rows for the account checks."""
    bad = [r for r in rows if r["ok"] is False]
    if not bad:
        n = sum(1 for r in rows if r["ok"])
        return 0, f"flywheel registry: the live version of {n} component(s) is approved"
    what = "; ".join(f"{r['component']} {(r['live'] or '')[:12]} {r['why']}".replace("  ", " ") for r in bad[:4])
    return 4, (
        f"flywheel registry: {len(bad)} component(s) not approved ({what}{' …' if len(bad) > 4 else ''}): "
        f"{cli} flywheel registry check"
    )


def _settings(environ=None, root: Path = ROOT) -> dict:
    """The effective settings (stacks/config.py). ValueError when pai.toml is wrong."""
    return _load("_pai_fw_config", root / "stacks" / "config.py").effective(root, environ)


def spec_path(environ=None, root: Path = ROOT) -> Path | None:
    """The Spec file of [tools.flywheel] spec (relative to the checkout, or absolute), or None."""
    value = _settings(environ, root).get(SPEC_SETTING)
    if not value:
        return None
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else root / p


def home_region(region: str | None, environ=None, root: Path = ROOT) -> str | None:
    """The home GPU region, where the one registry is: the first gpuRegions entry (app.py's primary GPU region), else
    region. ValueError when that entry is not a region name."""
    value = _settings(environ, root).get(REGIONS_SETTING)
    names = [
        str(r).strip() for r in (value if isinstance(value, list) else str(value or "").split(",")) if str(r).strip()
    ]
    if not names:
        return region
    if not _REGION.fullmatch(names[0]):
        raise ValueError(f"[global] gpu_regions: {names[0][:40]!r} is not a region name")
    return names[0]


def contract(component: str, key: str, region: str | None) -> str:
    """A value of the SSM contract (bin/lib/contract.sh, a read) in region, '' when it cannot be read."""
    env = {**os.environ, **({"AWS_REGION": region, "AWS_DEFAULT_REGION": region} if region else {})}
    got = subprocess.run(
        ["bash", str(ROOT / "bin/lib/contract.sh"), "get", component, key], env=env, stdout=subprocess.PIPE, text=True
    )
    return got.stdout.strip() if got.returncode == 0 else ""


def cli_name(environ) -> str:
    """The CLI's name for a hint. repo.py loads by path: -I puts no repository on sys.path."""
    return environ.get("PIPELINE_CLI") or runpy.run_path(str(ROOT / "pipeline_cli/core/repo.py"))["cli_name"]()


def _read_record(store, rc, key: str):
    got = store.get(key)
    if got is None:
        return None
    try:
        rec = rc._loads(got[0], key)
    except rc.BadRecord:
        return None
    return None if record_errors(rec, key) else rec


def main(argv=None, environ=None, store_factory=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    environ = os.environ if environ is None else environ
    if len(argv) != 3 or argv[0] != "check":
        print("usage: registry.py check <artifacts-bucket> <region>", file=sys.stderr)
        return 2
    bucket, region = argv[1], argv[2]
    try:
        path = spec_path(environ)
        home = home_region(region, environ) if path is not None else region
    except ValueError as e:  # ConfigError: pai.toml is wrong
        print(f"flywheel registry: the settings cannot be read ({e})")
        return 1
    if path is None:
        return 10
    rc = _load("_pai_fw_run_catalog", ROOT / "scripts" / "run_catalog.py")
    pins = _load("_pai_fw_pins", ROOT / "stacks" / "pins.py")
    factory = store_factory or rc.Boto3Store
    try:
        spec = SPEC.load(path, pins)
        store = factory(bucket, region)
        # live versions from this region's pins.env, the one registry in the home GPU region
        home_bucket = bucket if home == region else contract("artifacts", "bucket", home)
        if not home_bucket:
            print(f"flywheel registry: not read (the artifacts bucket of the home GPU region {home})")
            return 1
        reg = store if home_bucket == bucket else factory(home_bucket, home)
        got = store.get(PINS_ENV_KEY, limit=1 << 20)
        deployed = pins_env(got[0].decode("utf-8", errors="replace")) if got else None
        rows = live_rows(spec, deployed, lambda c, k: _read_record(reg, rc, LAYOUT.registry_key(c, k)))
    except (SPEC.SpecError, Refused) as e:
        print(f"flywheel registry: {e}")
        return 1
    except rc.CatalogError as e:
        print(f"flywheel registry: not read ({str(e)[:200]})")
        return 1
    code, line = check_line(rows, cli_name(environ))
    print(line)
    return code


if __name__ == "__main__":
    sys.exit(main())
