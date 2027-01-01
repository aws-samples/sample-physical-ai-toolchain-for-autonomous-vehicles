#!/usr/bin/env python3
"""AlpaGym's reward as a harness file (standard library, Python 3.10+). A metric term must be in the metric contract:
a reward cannot name a metric that the pinned AlpaSim does not produce. run_alpagym.sh runs `group` (REWARD_FILE) or
`terms` (a shipped group): each prints the canonical terms (run.json reward_terms), then their sha256, or exits 2.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MC = _load("_pai_reward_metric_contract", HERE / "metric_contract.py")
MY = _load("_pai_reward_mini_yaml", HERE / "mini_yaml.py")
KINDS = {"metric": {"kind", "metric_name", "scale"}, "distance_to_gt": {"kind", "scale"}}
MAX_BYTES = 16 * 1024  # bytes of a terms file
MAX_TERMS = 16
MAX_SCALE = 1e6


class Refused(ValueError):
    """A terms file that the rules refuse. The text is one line."""


def parse(data: bytes) -> object:
    """The document of a terms file: JSON when it starts with '{', else YAML."""
    if len(data) > MAX_BYTES:
        raise Refused(f"larger than {MAX_BYTES} bytes")
    try:
        text = data.decode("utf-8")
        return json.loads(text) if text.lstrip().startswith("{") else MY.load(text)
    except (UnicodeDecodeError, ValueError) as e:
        raise Refused(f"not UTF-8 JSON or YAML: {str(e)[:120]}") from None


def _scale(v, where: str) -> float:
    try:
        x = float(v) if not isinstance(v, bool) else math.nan
    except (TypeError, ValueError):
        x = math.nan
    if not (math.isfinite(x) and abs(x) <= MAX_SCALE):
        raise Refused(f"{where}: scale must be a number from -{MAX_SCALE:g} to {MAX_SCALE:g}")
    return x


def check(doc, contract: dict | None = None) -> list:
    """The checked terms of a reward document {terms: [...]}."""
    contract = MC.load() if contract is None else contract
    if not isinstance(doc, dict) or set(doc) != {"terms"} or not isinstance(doc["terms"], list):
        raise Refused("expected one key, terms: a list of {kind, scale} and for kind metric metric_name")
    if not 1 <= len(doc["terms"]) <= MAX_TERMS:
        raise Refused(f"terms: 1 to {MAX_TERMS} terms")
    out = []
    for i, t in enumerate(doc["terms"], 1):
        where = f"term {i}"
        kind = t.get("kind") if isinstance(t, dict) else None
        if kind not in KINDS:
            raise Refused(f"{where}: kind must be one of {', '.join(KINDS)}")
        extra = sorted(set(t) - KINDS[kind])
        if extra or "scale" not in t:
            raise Refused(
                f"{where}: kind {kind} takes {', '.join(sorted(KINDS[kind]))} only"
                + (f" (not {', '.join(map(str, extra))})" if extra else "")
            )
        term = {"kind": kind, "scale": _scale(t["scale"], where)}
        if kind == "metric":
            m = t.get("metric_name")
            if not (isinstance(m, str) and MC.METRIC_RE.fullmatch(m) and MC.entry(contract, m)):
                raise Refused(
                    f"{where}: metric_name {str(m)[:96]!r} is not a metric of the metric contract "
                    f"(scripts/flywheel/metric_contract.json, version {contract.get('version')})"
                )
            term["metric_name"] = m
        out.append(term)
    return out


def canonical(terms: list) -> str:
    return json.dumps(terms, sort_keys=True, separators=(",", ":"))


def _num(x: float) -> str:
    """A float that YAML 1.1 reads as a float too (1e-05 -> 1.0e-05)."""
    s = repr(float(x))
    return s.replace("e", ".0e") if "e" in s and "." not in s else s


def render(terms: list) -> str:
    """AlpaGym's reward group file (conf/reward/<name>.yaml: the episode reward is the sum of the terms). It holds only
    the checked terms, so nothing else of the operator's file reaches Hydra."""
    lines = [
        "# @package reward",
        "# Written by run_alpagym.sh from REWARD_FILE: the checked terms only (scripts/flywheel/reward.py)",
        "",
        "terms:",
    ]
    for t in terms:
        lines.append(f"  - kind: {t['kind']}")
        if "metric_name" in t:
            lines.append(f"    metric_name: {t['metric_name']}")
        lines.append(f"    scale: {_num(t['scale'])}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    try:
        if len(argv) == 4 and argv[0] == "group":
            data = Path(argv[1]).read_bytes()[: MAX_BYTES + 1]
            got = hashlib.sha256(data).hexdigest()
            if got != argv[2]:
                raise Refused(f"its sha256 is {got}, REWARD_FILE_SHA256 says {argv[2][:64]}")
            terms = check(parse(data))
            Path(argv[3]).write_text(render(terms), encoding="utf-8")
        elif len(argv) == 2 and argv[0] == "terms":
            terms = check(parse(Path(argv[1]).read_bytes()[: MAX_BYTES + 1]))
        else:
            print("usage: reward.py group FILE SHA256 OUT.yaml | terms GROUP.yaml", file=sys.stderr)
            return 2
    except (OSError, Refused) as e:
        print(f"reward: {e}", file=sys.stderr)
        return 2
    text = canonical(terms)
    print(text)
    print(hashlib.sha256(text.encode("utf-8")).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
