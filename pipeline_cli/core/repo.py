"""The checkout the CLI runs from: its root, the CLI's name, and the stdlib-only repo modules it reuses.
Repo modules load by path, so their folders never stay on sys.path and the CDK app's aws_cdk imports never run."""

from __future__ import annotations

import functools
import importlib.util
import os
import re
import sys
import threading
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
FALLBACK_NAME = "python3 -m pipeline_cli"
# The agent guard copies this rule. No tomllib and no 3.10+ syntax: bin/lib/checklist.py runs this file with python3
# 3.9 too
_SCRIPT = re.compile(r"""^\s*["']?([A-Za-z0-9._-]+)["']?\s*=\s*["']pipeline_cli[.:]""", re.M)


@functools.cache
def cli_name() -> str:
    """The console-script name from pyproject.toml, else `python3 -m pipeline_cli`."""
    try:
        text = (ROOT / "pyproject.toml").read_text()
    except OSError:
        return FALLBACK_NAME
    m = re.search(r"^\[project\.scripts\]\s*$(.*?)(?=^\[|\Z)", text, re.M | re.S)
    found = _SCRIPT.search(m.group(1)) if m else None
    return found.group(1) if found else FALLBACK_NAME


# A load swaps sys.path and sys.modules, so two first loads at once (pai ui's threads) drop each other's folders.
# Reentrant: a module may load another as it loads
_LOADING = threading.RLock()


def _one_at_a_time(fn):
    """fn cached, each call under _LOADING. __wrapped__ is fn itself, uncached."""
    once = functools.cache(fn)

    @functools.wraps(fn)
    def call(*args, **kw):
        with _LOADING:
            return once(*args, **kw)

    return call


@_one_at_a_time
def load(relpath: str, path: tuple[str, ...] = ()) -> ModuleType:
    """A stdlib-only repo module by its path under ROOT, loaded once.
    path: folders on sys.path while it loads. The modules loaded from them then leave sys.modules, so a later import
    of the same name finds its own module, not this sibling."""
    file = ROOT / relpath
    if not file.is_file():  # a non-editable install has no checkout next to it
        raise RuntimeError(f"{file} not found: run the CLI from the checkout (pip install -e .)")
    name = "pipeline_cli._repo." + re.sub(r"\W", "_", relpath.removesuffix(".py"))
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    saved, before, dirs = list(sys.path), set(sys.modules), [str(ROOT / p) for p in path]
    sys.path[:0] = dirs
    sys.modules[name] = mod  # dataclasses look their module up while the class body runs
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        del sys.modules[name]
        raise
    finally:
        added = tuple(os.path.join(p, "") for p in (set(sys.path) - set(saved)) | set(dirs) if p)
        sys.path[:] = saved
        for m in set(sys.modules) - before - {name}:
            if added and str(getattr(sys.modules[m], "__file__", "") or "").startswith(added):
                del sys.modules[m]
    return mod


def stages() -> ModuleType:
    return load("stacks/sfn_runner/stages.py")


def network() -> ModuleType:
    """aws_cdk is imported only inside its CDK functions."""
    return load("stacks/network.py")


def config() -> ModuleType:
    """The deployment settings. It imports tomllib only when it reads a pai.toml."""
    return load("stacks/config.py")


def constants() -> ModuleType:
    """Shared with the CDK code."""
    return load("stacks/constants.py")


def layout() -> ModuleType:
    """The S3 layout and the ULID run IDs."""
    return load("stacks/layout.py")


def modalities() -> ModuleType:
    """The AV data modalities and the dataset profiles (datasets D10)."""
    return load("stacks/modalities.py")


def tag_schema() -> ModuleType:
    return load("containers/search_tags/tag_schema.py")


def run_catalog() -> ModuleType:
    """For the rules of the run records only. The CLI writes no record: only the script's Boto3Store imports boto3."""
    return load("scripts/run_catalog.py")
