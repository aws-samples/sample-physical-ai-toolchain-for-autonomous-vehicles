"""The checks that alpamayo_edge runs before it starts pai_action_loop (docs/design/alpamayo-export.md D7, D11).

Standard library only: the tests call them without AlpaSim. The plugin uses AlpaSim's Alpamayo1Model internals at
export.json alpasim_ref, so it does not start if a method or an _init_common argument that it uses is missing.
"""

from __future__ import annotations

import inspect
import os

from . import tree_digest

# AlpamayoBaseModel.predict calls _create_chat_message, apply_chat_template, helper.to_device and _run_inference in
# this order (alpamayo_base.py at alpasim_ref).
ALPASIM_METHODS = (
    ("AlpamayoBaseModel", "from_config"),
    ("AlpamayoBaseModel", "_variant_init_kwargs"),
    ("AlpamayoBaseModel", "_init_common"),
    ("AlpamayoBaseModel", "predict"),
    ("AlpamayoBaseModel", "_preprocess_images"),
    ("AlpamayoBaseModel", "_run_inference"),
    ("Alpamayo1Model", "_create_chat_message"),
)
INIT_COMMON_PARAMS = (
    "model",
    "processor",
    "helper_module",
    "device",
    "camera_ids",
    "context_length",
    "num_traj_samples",
    "top_p",
    "temperature",
    "force_determinism",
    "selection_strategy",
    "max_num_distance_points",
    "skip_first_n_distance_points",
)


def alpasim_errors(classes: dict, alpasim_ref: str) -> list[str]:
    """classes = {"AlpamayoBaseModel": <class>, "Alpamayo1Model": <class>}"""
    err = []
    for cls_name, method in ALPASIM_METHODS:
        cls = classes.get(cls_name)
        if cls is None or not callable(getattr(cls, method, None)):
            err.append(f"{cls_name}.{method}")
    base = classes.get("AlpamayoBaseModel")
    init = getattr(base, "_init_common", None)
    if callable(init):
        try:
            params = inspect.signature(init).parameters
        except (TypeError, ValueError):
            params = {}
        err += [f"AlpamayoBaseModel._init_common({p}=…)" for p in INIT_COMMON_PARAMS if p not in params]
    if err:
        return [
            f"AlpaSim's driver lacks {', '.join(err)}: alpamayo_edge follows AlpaSim's internals at {alpasim_ref} "
            "(export.json alpasim_ref; docs/nurec-alpasim-extras.md §6 'Exported Alpamayo')"
        ]
    return []


def _listing(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        sha, sep, rel = line.partition("  ")
        if sep:
            out[rel] = sha
    return out


def tree_errors(name: str, root: str, want: str | None) -> list[str]:
    if not want:
        return [f"export.json has no digest for {name}"]
    if not os.path.isdir(root):
        return [f"{name}: {root} is not a directory"]
    try:
        names = [r for r in tree_digest.files(root) if r != tree_digest.NAME]
    except tree_digest.TreeError as e:
        return [f"{name}: {e}"]
    text = tree_digest.sums(root, names)
    got = tree_digest.digest(text)
    if got == want:
        return []
    detail = ""
    try:
        with open(os.path.join(root, tree_digest.NAME), encoding="utf-8") as f:
            listed_text = f.read()
    except OSError:
        listed_text = ""
    if listed_text and tree_digest.digest(listed_text) == want:
        listed, now = _listing(listed_text), _listing(text)
        changed = sorted(p for p in now if p in listed and listed[p] != now[p])
        extra, missing = sorted(set(now) - set(listed)), sorted(set(listed) - set(now))
        parts = [
            f"{k}: {', '.join(v[:5])}" for k, v in (("changed", changed), ("extra", extra), ("missing", missing)) if v
        ]
        detail = f" ({'; '.join(parts)})" if parts else ""
    return [f"{name}: the tree digest is {got}, not {want} (export.json trees){detail}"]
