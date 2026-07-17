"""Synth smoke test for FiftyoneDashboardStack (D6)."""
import importlib.util
from pathlib import Path

import aws_cdk as cdk
from aws_cdk.assertions import Template

_STACKS_DIR = Path(__file__).resolve().parent.parent / "fiftyone_stacks"


def _load_dashboard_stack_module():
    """Load by path to avoid namespace conflicts with sibling modules (see conftest.py)."""
    spec = importlib.util.spec_from_file_location(
        "fiftyone_stacks.dashboard_stack", _STACKS_DIR / "dashboard_stack.py",
        submodule_search_locations=[],
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fiftyone_dashboard_stack_synthesizes_one_dashboard() -> None:
    mod = _load_dashboard_stack_module()
    app = cdk.App()
    stack = mod.FiftyoneDashboardStack(
        app, "TestFiftyoneDash",
        env=cdk.Environment(account="123456789012", region="us-east-2"),
    )
    Template.from_stack(stack).resource_count_is("AWS::CloudWatch::Dashboard", 1)
