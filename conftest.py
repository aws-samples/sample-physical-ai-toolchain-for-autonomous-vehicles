"""Root conftest.py — isolate per-module 'stacks' packages.

Each CDK module (ncore, autolabelling, …) has its own ``stacks/`` package.
When pytest collects tests across modules, the first ``stacks`` import gets
cached in ``sys.modules`` and subsequent modules fail.  This conftest clears
the cached ``stacks`` entries before each test module's directory changes.
"""
import sys


def pytest_collectstart(collector):
    """Clear cached module-specific stacks packages when entering a new test directory."""
    for mod_name in list(sys.modules):
        if (mod_name in ("stacks", "tests")
            or mod_name.startswith(("stacks.", "tests."))
            or mod_name.endswith("_stacks")
            or "_stacks." in mod_name):
            del sys.modules[mod_name]
