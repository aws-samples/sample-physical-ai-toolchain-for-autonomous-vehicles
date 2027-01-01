#!/usr/bin/env python3
"""The YAML subset of the batch files, scenario libraries and specs, for a Python without PyYAML (a `pip install -e .`
CLI has none). Standard library, loaded by path, Python 3.10+. scripts/alpasim_batch.py, flywheel/spec.py,
scenario/spec.py and their tests read the same files with both parsers.
"""

from __future__ import annotations

import re


def _scalar(v: str):
    v = v.strip()
    if len(v) >= 2 and v[0] == v[-1] == "'":
        return v[1:-1].replace("''", "'")  # YAML's one escape in single quotes
    if len(v) >= 2 and v[0] == v[-1] == '"':
        if "\\" in v:  # YAML decodes escapes in double quotes, the subset does not
            raise ValueError(f"an escape in {v[:40]}: write the value in single quotes")
        return v[1:-1]
    if v.lower() in ("true", "yes", "on"):
        return True
    if v.lower() in ("false", "no", "off"):
        return False
    if re.fullmatch(r"-?\d+", v):
        return int(v)
    if v.startswith("[") and v.endswith("]"):
        inner = v[1:-1].strip()
        return [_scalar(x) for x in _flow_split(inner)] if inner else []
    if v.startswith("{") and v.endswith("}"):
        out = {}
        for part in _flow_split(v[1:-1].strip()) if v[1:-1].strip() else []:
            k, sep, x = part.partition(":")
            if not sep or not k.strip():
                raise ValueError(f"bad entry {part.strip()!r} in {v}: expected key: value")
            out[k.strip()] = _scalar(x)
        return out
    return v


def _flow_split(inner: str) -> list[str]:
    """The entries of a flow list or mapping, split at the top-level commas. A quote opens only at an entry's start."""
    out, cur, depth, quote = [], "", 0, None
    for ch in inner:
        if quote:
            quote = None if ch == quote else quote
        elif ch in "'\"" and not cur.strip():
            quote = ch
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        elif ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
            continue
        cur += ch
    return [*out, cur.strip()]


def _strip_comment(line: str) -> str:
    # '#' starts a comment only at line start or after whitespace and outside quotes
    out, quote = [], None
    for i, ch in enumerate(line):
        if quote:
            quote = None if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            break
        out.append(ch)
    return "".join(out).rstrip()


def mini_yaml(text: str) -> dict:
    """Parse the subset: top-level keys that hold a mapping, a list of flat mappings (block or flow items) or a value
    on their own line. Values are scalars, [a, b], {k: v} (nested flows too), block lists, or in a top-level mapping
    one level of block mapping."""
    root: dict = {}
    top = None  # current top-level key
    inline = False  # top's value is on its own line: no indented line may follow
    item = None  # current mapping (list item, or the mapping under `top`)
    pending = None  # key whose value is a block list, or a block mapping under a top-level mapping
    pending_col = 0  # a deeper key: value line belongs to the pending key's mapping
    sub_indent = 0  # indent of that mapping's keys
    for n, raw in enumerate(text.splitlines(), 1):
        line = _strip_comment(raw)
        if not line.strip() or line.strip() == "---":
            continue
        indent = len(line) - len(line.lstrip(" "))
        s = line.strip()
        if indent == 0:
            k, sep, v = s.partition(":")
            if not sep or not k.strip() or (v and not v.startswith(" ")):
                raise ValueError(f"line {n}: expected a top-level 'key:'")
            top, inline = k.strip(), bool(v.strip())
            root[top] = _scalar(v) if inline else None
            item = pending = None
            continue
        if top is None:
            raise ValueError(f"line {n}: indented line before any top-level key")
        if inline:
            raise ValueError(f"line {n}: {top!r} has its value on its own line, so no indented line follows it")
        if s.startswith("- "):
            body = s[2:].strip()
            if (
                pending is not None
                and item is not None
                and indent > item.get("__indent__", -1)
                and isinstance(item[pending], list)
            ):
                item[pending].append(_scalar(body))
                continue
            if root[top] is None:
                root[top] = []
            if not isinstance(root[top], list):
                raise ValueError(f"line {n}: list item under a mapping")
            pending = None
            if body.startswith("{") and body.endswith("}"):
                root[top].append(_scalar(body))
                item = None
                continue
            item = {"__indent__": indent}
            root[top].append(item)
            if body:
                s = body
            else:
                continue
        if ":" not in s:
            raise ValueError(f"line {n}: expected 'key: value'")
        k, v = s.split(":", 1)
        k = k.strip()
        if item is None:
            if isinstance(root[top], list):
                raise ValueError(f"line {n}: a 'key: value' line after a flow mapping item (- {{k: v}})")
            if root[top] is None:
                root[top] = {}
            item = root[top]
        # below a pending key of a top-level mapping: that key holds a mapping
        if (
            pending is not None
            and "__indent__" not in item
            and indent > pending_col
            and (item[pending] == [] or isinstance(item[pending], dict))
        ):
            if item[pending] == []:
                item[pending], sub_indent = {}, indent
            if indent != sub_indent:
                raise ValueError(f"line {n}: a mapping two levels down: write {pending} entries as key: {{k: v, ...}}")
            item[pending][k] = _scalar(v) if v.strip() else None
            continue
        if v.strip():
            item[k] = _scalar(v)
            pending = None
        else:
            item[k] = []
            pending, pending_col = k, indent
    for v in root.values():
        for it in v if isinstance(v, list) else [v] if isinstance(v, dict) else []:
            if isinstance(it, dict):  # a top-level flow list holds scalars
                it.pop("__indent__", None)
    return root


def load(text: str):
    """PyYAML's safe_load when it is installed, else mini_yaml(). ValueError (one line) for a text that neither reads:
    a PyYAML error is not a ValueError."""
    try:
        import yaml  # type: ignore
    except ImportError:
        return mini_yaml(text)
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ValueError(" ".join(str(e).split())[:300]) from None
