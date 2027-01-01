#!/usr/bin/env python3
"""The Flywheel Spec of a deployment (pai.toml [tools.flywheel] spec, template flywheel.example.yaml) and its check.
Standard library, loaded by path, Python 3.10+. A component's version is the SHA-256 of its resolved values
(version_key): the registry stores the key, never a value (docs/design/byo-models.md D6).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROLES = ("policy", "selector", "generator", "verifier", "reconstructor", "simulator", "converter", "eval")
# artefact -> its roles. Its version comes from a run or a candidate, not from pins.
ARTEFACTS = {"alpagym_run": ("policy",), "driver_plugin": ("policy",), "external_run": ("policy",)}
# An argv word of continue: or options:, never through a shell: no shell character and no --yes (pai flywheel
# continue adds it only when given)
WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:=-]{0,79}|--[a-z][a-z0-9-]{0,39}(=[A-Za-z0-9._:-]{1,40})?")
WORDS_MAX = 8
PLUGIN_VALUES = ("driver_plugin", "driver", "driver_weights", "driver_data", "requirements")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_DRIVER = re.compile(r"[a-z][a-z0-9_]{1,63}")  # scripts/driver_plugin.py FORMATS DRIVER
FIELDS = {"flywheel", "components"}
HEAD_FIELDS = {"name", "version"}
COMPONENT_FIELDS = {
    "name",
    "role",
    "pins",
    "artefact",
    "library",
    "checkpoint",
    "contract",
    "stage",
    "continue",
    "options",
}
EXTERNAL_FIELDS = ("stage", "continue", "options")  # an external_run component's own fields
HELD_OUT = ("validation", "gold")
COMPONENTS_MAX = 32
# a folder of a pinned repository that holds several models (nvidia/alpajudge)
CHECKPOINT_RE = re.compile(r"[a-z][a-z0-9-]{0,63}")
# A Verifier's JSON file under scripts/, the checkout's: bin/run-gpu.sh refuses a launch whose deployed copy differs
CONTRACT_RE = re.compile(r"[a-z][a-z0-9_]{0,63}(/[a-z][a-z0-9_]{0,63}){0,3}\.json")
SCRIPTS = HERE.parent
SPEC_MAX = 256 * 1024  # bytes of a Spec file


class SpecError(ValueError):
    """The Spec breaks a rule. The text is one line."""


def _load(name: str, *paths: Path):
    for p in paths:
        if p.is_file():
            spec = importlib.util.spec_from_file_location(name, p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError(f"{paths[0].name} not found")


MY = _load("_pai_fw_mini_yaml", HERE / "mini_yaml.py")
P = _load("_pai_fw_pairs", HERE / "pairs.py")
MC = _load("_pai_fw_metric_contract", HERE / "metric_contract.py")
# the rule of a component name (the registry key's)
LAYOUT = _load("_pai_fw_layout", HERE.parent / "layout.py", HERE.parent.parent / "stacks" / "layout.py")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(values: dict) -> bytes:
    """The canonical JSON of a version's values: sorted keys, no spaces, UTF-8."""
    return json.dumps(values, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def version_key(values: dict) -> str:
    """A component version: the SHA-256 of the canonical JSON of its resolved values."""
    return hashlib.sha256(canonical(values)).hexdigest()


def pin_values(component: dict, pins_env: dict) -> dict | None:
    """The values of a pin component in one pins.env, or None when a pin is not in it. A checkpoint names its
    config.json at the pinned revision, so also its score contract."""
    got = {}
    for name in component["pins"]:
        value = pins_env.get("PIN_" + name)
        if value is None:
            return None
        got[name] = value
    return {
        "pins": got,
        **({"checkpoint": component["checkpoint"]} if component.get("checkpoint") else {}),
        **({"contract": component["contract_sha256"]} if component.get("contract") else {}),
    }


def external_digest(rows: list) -> str:
    """The digest of an external run's models (run_manifest.py _model_row): a run that trained one more round is
    another version."""
    return version_key({"models": sorted(rows)})


def artefact_values(component: dict, run_id: str, digest: str) -> dict:
    """The values of an artefact component: the run and the list: digest of its driver/ folder, or of its models."""
    return {component["artefact"]: run_id, "digest": digest}


def plugin_values(env: dict) -> dict:
    """The values of a driver_plugin version from a plugin's launch values. A version pins the bytes of each object,
    so the weights, and the data when the plugin has data, need their sha256. SpecError on a missing value."""
    got = {k: str(env.get(k) or "") for k in (*_PLUGIN_ENV.values(), "DRIVER_DATA")}
    out = {}
    for name, key in _PLUGIN_ENV.items():
        v = got[key]
        if name == "driver":
            if not _DRIVER.fullmatch(v):
                raise SpecError(f"{key}={v[:80]!r}: the driver config name of the plugin ([a-z][a-z0-9_]{{1,63}})")
        elif v and not _SHA256.fullmatch(v):
            raise SpecError(f"{key}: the sha256 of one object (64 lower-case hex)")
        elif not v and name in ("driver_plugin", "driver_weights"):
            raise SpecError(f"{key}: a Policy version pins the bytes of its {name.replace('_', ' ')} (one object)")
        elif not v and name == "driver_data" and got["DRIVER_DATA"]:
            raise SpecError(f"{key}: a Policy version pins the bytes of its data (one object), as of its weights")
        out[name] = v or None
    return out


# PLUGIN_VALUES -> the launch variable of each value (scripts/driver_plugin.py PLUGIN_KEYS)
_PLUGIN_ENV = {
    "driver_plugin": "DRIVER_PLUGIN_SHA256",
    "driver": "DRIVER",
    "driver_weights": "DRIVER_WEIGHTS_SHA256",
    "driver_data": "DRIVER_DATA_SHA256",
    "requirements": "DRIVER_PLUGIN_REQUIREMENTS_SHA256",
}


def read_yaml(path: Path) -> dict:
    try:
        raw = Path(path).read_bytes()
    except OSError as e:
        raise SpecError(f"{path}: {e.strerror or e}") from None
    if len(raw) > SPEC_MAX:
        raise SpecError(f"{path}: larger than {SPEC_MAX // 1024} KB")
    try:
        doc = MY.load(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise SpecError(f"{path}: not the YAML subset of scripts/flywheel/mini_yaml.py ({e})") from None
    if not isinstance(doc, dict):
        raise SpecError(f"{path}: not a YAML mapping")
    return doc


def check_library(path: Path) -> dict:
    """The library: block of a scenario library that gates a component. The batch checks the rest
    (scripts/alpasim_library.py)."""
    doc = read_yaml(path)
    block = doc.get("library")
    if not isinstance(block, dict):
        raise SpecError(f"{path}: no library: block (a scenario library, docs/nurec-alpasim-extras.md §4)")
    split, sset = block.get("split"), block.get("set")
    if not isinstance(split, str) or sset not in HELD_OUT:
        raise SpecError(f"{path}: a library that gates a component needs split: <CSV> and set: validation or gold")
    if not (Path(path).parent / split).is_file():
        raise SpecError(f"{path}: its split {split} is not there (relative to the library)")
    if "gate_policy" not in doc:
        raise SpecError(f"{path}: no gate_policy: block (the relative gate against the approved version)")
    contract = MC.load()
    try:
        P.parse_policy(doc["gate_policy"], lambda m: MC.entry(contract, m), lambda m: MC.rollout_entry(contract, m))
    except ValueError as e:
        raise SpecError(f"{path}: {e}") from None
    return {"name": block.get("name"), "version": block.get("version"), "set": sset}


def _component(c, n: int, base: Path, records: set, env_names: set) -> dict:
    where = f"components[{n}]"
    if not isinstance(c, dict) or set(c) - COMPONENT_FIELDS:
        raise SpecError(f"{where}: a mapping with {sorted(COMPONENT_FIELDS)}")
    name = c.get("name")
    try:
        LAYOUT.registry_prefix(name if isinstance(name, str) else "")
    except ValueError:
        raise SpecError(f"{where}: name must match [a-z][a-z0-9-]{{0,31}}") from None
    where = f"component {name}"
    role = c.get("role")
    if role not in ROLES:
        raise SpecError(f"{where}: role must be one of {', '.join(ROLES)}")
    pins, artefact = c.get("pins"), c.get("artefact")
    if (pins is None) == (artefact is None):
        raise SpecError(f"{where}: give pins: [<pin name>, ...] or artefact: {' | '.join(ARTEFACTS)}, not both")
    if artefact is not None:
        if artefact not in ARTEFACTS:
            raise SpecError(f"{where}: artefact must be one of {', '.join(ARTEFACTS)}")
        if role not in ARTEFACTS[artefact]:
            raise SpecError(f"{where}: artefact {artefact} is a {' or '.join(ARTEFACTS[artefact])} component")
    else:
        if (
            not isinstance(pins, list)
            or not pins
            or not all(isinstance(p, str) for p in pins)
            or len(set(pins)) != len(pins)
        ):
            raise SpecError(f"{where}: pins must list one or more pin names, each once")
        for p in pins:
            if p not in records:
                raise SpecError(f"{where}: no pin {p} in pins/ (pai pins list)")
            if p not in env_names:
                raise SpecError(f"{where}: pin {p} is not in pins.env, so the deployed value cannot be read")
    stage = c.get("stage")
    if artefact == "external_run":
        if LAYOUT.ext_stage(stage) is None:
            raise SpecError(f"{where}: stage must be an external stage ext<N>-<name> (docs/design/external-stages.md)")
    elif any(c.get(k) is not None for k in EXTERNAL_FIELDS):
        raise SpecError(f"{where}: {', '.join(EXTERNAL_FIELDS)} are fields of an artefact: external_run component")
    words = {}
    for k in ("continue", "options"):
        v = c.get(k)
        if v is not None and (
            not isinstance(v, list)
            or not 0 < len(v) <= WORDS_MAX
            or not all(isinstance(w, str) and WORD_RE.fullmatch(w) and not w.startswith("--yes") for w in v)
            or (k == "options" and not all(w.startswith("--") for w in v))
        ):
            raise SpecError(
                f"{where}: {k} must list 1 to {WORDS_MAX} words (letters, digits, ._/:=-; options start with --; "
                "no --yes)"
            )
        words[k] = list(v) if v else None
    if words["options"] and not words["continue"]:
        raise SpecError(f"{where}: options are words of continue: give continue too")
    checkpoint = c.get("checkpoint")
    if checkpoint is not None and (
        pins is None or not isinstance(checkpoint, str) or not CHECKPOINT_RE.fullmatch(checkpoint)
    ):
        raise SpecError(
            f"{where}: checkpoint must be a checkpoint folder name ([a-z][a-z0-9-]{{0,63}}) of a pin component"
        )
    contract = c.get("contract")
    if contract is not None:
        path = SCRIPTS / contract if isinstance(contract, str) and CONTRACT_RE.fullmatch(contract) else None
        if pins is None or path is None or not path.is_file():
            raise SpecError(
                f"{where}: contract must be a JSON file under scripts/ (rollout_judge/contract.json) of a pin component"
            )
    out = {
        "name": name,
        "role": role,
        "pins": list(pins) if pins else None,
        "artefact": artefact,
        "library": None,
        "library_file": None,
        "checkpoint": checkpoint,
        "contract": contract,
        "contract_sha256": sha256_file(SCRIPTS / contract) if contract else None,
        "stage": stage if artefact == "external_run" else None,
        **words,
    }
    lib = c.get("library")
    if lib is not None:
        if not isinstance(lib, str) or not lib:
            raise SpecError(f"{where}: library must be a file path, relative to the Spec")
        path = (base / lib).resolve()
        out.update(library=check_library(path), library_file=str(path))
    return out


def load(path, pins) -> dict:
    """The checked Spec at path, else SpecError. pins: stacks/pins.py, loaded by path."""
    path = Path(path).resolve()
    doc = read_yaml(path)
    if set(doc) - FIELDS:
        raise SpecError(f"{path.name}: unknown top-level key(s) {sorted(set(doc) - FIELDS)} (only {sorted(FIELDS)})")
    head = doc.get("flywheel")
    if (
        not isinstance(head, dict)
        or set(head) != HEAD_FIELDS
        or not isinstance(head.get("name"), str)
        or isinstance(head.get("version"), bool)
        or not isinstance(head.get("version"), int)
        or head["version"] < 1
    ):
        raise SpecError(f"{path.name}: flywheel: needs name and version (an integer, 1 or more)")
    items = doc.get("components")
    if not isinstance(items, list) or not items or len(items) > COMPONENTS_MAX:
        raise SpecError(f"{path.name}: components: must list 1 to {COMPONENTS_MAX} components")
    records = {r.name for r in pins.records()}
    env_names = {k[4:] for k in pins.env()}
    comps, owner = [], {}
    for n, c in enumerate(items):
        got = _component(c, n, path.parent, records, env_names)
        if any(x["name"] == got["name"] for x in comps):
            raise SpecError(f"{path.name}: component {got['name']} is listed twice")
        for p in got["pins"] or ():
            # Several checkpoints of one pinned repository, or one model under several contracts (R2_REV), are
            # components of their own. With checkpoints, each component of the pin names one.
            mine, others = (got["checkpoint"], got["contract"]), list(owner.get(p, {}).values())
            cps = [c for c, _ in others] + [got["checkpoint"]]
            if others and (mine in others or (any(cps) and not all(cps))):
                raise SpecError(
                    f"{path.name}: pin {p} is in {', '.join(owner[p])} and {got['name']}: one component per "
                    "pin, or one per checkpoint: or contract: of it"
                )
            owner.setdefault(p, {})[got["name"]] = mine
        comps.append(got)
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "name": head["name"],
        "version": head["version"],
        "components": comps,
    }


def component(spec: dict, name: str) -> dict:
    """One component of a loaded Spec; SpecError when the Spec has none of that name."""
    for c in spec["components"]:
        if c["name"] == name:
            return c
    raise SpecError(
        f"the Spec {Path(spec['path']).name} has no component {name!r} "
        f"({', '.join(c['name'] for c in spec['components'])})"
    )
