"""A Flywheel component's version in words (AlpaSim v2026.12, AlpaSim v2026.12 → 9b9b9b9b9b9b). The caller gives the
values: the registry holds none. Names and values of pins only, never a result."""

from __future__ import annotations

import functools
import re

from pipeline_cli.ui.common import pins
from pipeline_cli.ui.results_words import nvidia_model

# owner/name in lower case → the UI's name (js/parts.js RUN_MODEL). Another repository goes by its name
_TOOL = {
    "nvlabs/alpasim": "AlpaSim",
    "nvlabs/alpagym": "AlpaGym",
    "nvidia/nurec": "NuRec",
    "nvidia/ncore": "NCore",
    "nvlabs/alpajudge": "AlpaJudge",
    "nvidia/alpajudge": "AlpaJudge",
    "nvidia-cosmos/cosmos-transfer2.5": "Cosmos (Transfer 2.5)",
}
_REPO = re.compile(r"(?:https://github\.com/)?([\w.-]{1,100}/[\w.-]{1,100}?)(?:\.git)?/?", re.A)
_HEX = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}", re.A)
SHORT = 12  # hex characters of a commit that a page shows (the Flywheel pages' keys)
# NVIDIA's name drops the variant (448p), but a version names the exact checkpoint, so its words keep it
_VARIANT = re.compile(r"nvidia/Cosmos-Embed\d+-(\d+p)", re.I | re.A)
TAIL = 6  # run ID characters that tell two trained drivers apart, as js/bench.js subjectText (…hwr1a)


@functools.cache
def _records() -> dict:
    return {r.name: r for r in pins.records()}


def _repo(pin: str) -> str | None:
    rec = _records().get(pin)
    repo = rec.meta.get("repo") if rec else None
    m = _REPO.fullmatch(repo) if isinstance(repo, str) else None
    return m[1] if m else None


def tool_of(pin: str) -> str | None:
    """The tool or model that a pin pins (Cosmos Embed (Embed1 448p)). None without a repository (patch files)."""
    repo = _repo(pin)
    if not repo:
        return None
    name = nvidia_model(repo)
    if name and (v := _VARIANT.fullmatch(repo)) and name.endswith(")"):
        name = f"{name[:-1]} {v[1]})"
    return _TOOL.get(repo.lower()) or name or repo.rsplit("/", 1)[-1]


def trained_words(ref: str, model) -> dict:
    """An artefact version's run, as a Benchmarks board names a driver (Alpamayo (1.5) from AlpaGym …hwr1a)."""
    stage, _, rid = ref.partition("/")
    name = nvidia_model(model) if isinstance(model, str) else None
    where = "AlpaGym" if stage == "alpagym" else stage
    return {
        "text": f"{name + ' from ' if name else ''}{where} …{rid[-TAIL:]}",
        "tool": name,
        "run": ref,
        "title": ref + (f", {model}" if isinstance(model, str) and model else ""),
        "href": f"#/run/gpu/{stage}/{rid}",
    }


def kind_of(pin: str) -> str:
    """model: a Hugging Face revision; tool: anything else."""
    rec = _records().get(pin)
    return "model" if rec and rec.kind == "hf" else "tool"


def _checkout(pin: str) -> str | None:
    rec = _records().get(pin)
    if rec is None:
        return None
    return " ".join(map(str, rec.value)) if isinstance(rec.value, list) else str(rec.value)


def value_word(pin: str, value) -> tuple[str, bool]:
    """(a short form of a pin's value, whether it is a tag): the checkout's tag when the value is the checkout's."""
    v = str(value)
    rec = _records().get(pin)
    tag = rec.meta.get("tag") if rec else None
    if isinstance(tag, str) and tag and v == _checkout(pin):
        return tag, True
    if _HEX.fullmatch(v):
        return v[:SHORT], False
    if pin.endswith("_PATCHES"):
        n = len([p for p in v.split() if p != "none"])
        return ("no patch" if not n else f"{n} patch" if n == 1 else f"{n} patches"), False
    return (v if len(v) <= 24 else v[:23] + "…"), False


def _main(names: list, values: dict) -> str | None:
    """The first pin with a repository and a value."""
    return next((p for p in names if p in values and tool_of(p)), None)


def tool_name(names) -> dict | None:
    """The tool or model of the first pin with a repository."""
    main = next((p for p in names or [] if tool_of(p)), None)
    return {"name": tool_of(main), "kind": kind_of(main), "repo": _repo(main), "pin": main} if main else None


def _say(tool: str | None, word: str, tagged: bool) -> str:
    return f"{tool} {word}" if tool and tagged else f"{tool} at {word}" if tool else word


def version_words(names, values: dict | None) -> dict | None:
    """A pin component's version from {pin: value}, else None."""
    names = list(names or [])
    if not isinstance(values, dict) or not any(p in values for p in names):
        return None
    main = _main(names, values) or next(p for p in names if p in values)
    word, tagged = value_word(main, values[main])
    tool = tool_of(main)
    return {
        "text": _say(tool, word, tagged),
        "tool": tool,
        "at": word,
        "title": "; ".join(f"{p} {values[p]}" for p in names if p in values),
    }


def upgrade_words(names, old: dict | None, new: dict | None) -> dict | None:
    """An upgrade from the pin values old to new, else None. The text leads with the tool's pin when it changed, else
    with the first that changed."""
    names = list(names or [])
    if not isinstance(new, dict) or not any(p in new for p in names):
        return None
    old = old if isinstance(old, dict) else {}
    changed = [p for p in names if p in new and old.get(p) != new[p]]
    main = _main(names, new)
    tool = tool_of(main) if main else None
    lead = main if main in changed else changed[0] if changed else main or next(p for p in names if p in new)
    to, to_tag = value_word(lead, new[lead])
    frm = value_word(lead, old[lead])[0] if lead in old else None
    # patch files say their count. Another pin that is not the tool's own goes by its name
    what = tool if lead == main or (tool and lead.endswith("_PATCHES")) else f"{tool} ({lead})" if tool else lead
    more = len(changed) - 1 if lead in changed else 0
    text = f"{what} {frm} → {to}" if frm else _say(what, to, to_tag)
    return {
        "text": text + (f", and {more} more pin{'' if more == 1 else 's'}" if more > 0 else ""),
        "tool": tool,
        "from": frm,
        "to": to,
        "changed": changed,
        "title": "; ".join(f"{p} {old.get(p, '-')} → {new[p]}" for p in changed) or None,
    }
