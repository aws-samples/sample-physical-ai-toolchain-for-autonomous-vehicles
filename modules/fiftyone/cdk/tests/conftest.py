"""Shared test fixtures for FiftyOne CDK stacks."""
import importlib.util
import sys
from pathlib import Path

import aws_cdk as cdk
from aws_cdk.assertions import Template
import pytest

_STACKS_DIR = Path(__file__).resolve().parent.parent / "fiftyone_stacks"


def _load_stack_module(name: str):
    """Load a stack module by file path to avoid namespace conflicts with other modules."""
    spec = importlib.util.spec_from_file_location(
        f"fiftyone_stacks.{name}", _STACKS_DIR / f"{name}.py",
        submodule_search_locations=[],
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def workstation_template() -> Template:
    """Synthesize WorkstationStack with mock context for VPC lookup."""
    mod = _load_stack_module("workstation_stack")
    app = cdk.App(context={
        "allowed_cidrs": ["10.0.0.1/32"],
        # TEST-ONLY documentation-range CIDR (RFC 5737). The stack now raises a
        # ValueError when gateway_cidr is unset (Task 7 hardening), so the fixture
        # must supply one. This is NOT the old hardcoded operator IP.
        "gateway_cidr": "203.0.113.1/32",
        "ami_ssm_param": "/aws/service/deeplearning/ami/x86_64/oss-nvidia-driver-gpu-pytorch-2.6-ubuntu-22.04/latest/ami-id",
    })
    stack = mod.WorkstationStack(
        app, "TestWorkstation",
        env=cdk.Environment(account="123456789012", region="us-east-2"),
    )
    return Template.from_stack(stack)


@pytest.fixture(scope="module")
def annotation_template() -> Template:
    """Synthesize AnnotationStack with mock context.

    Bundling is skipped (aws:cdk:bundling-stacks=[]) because layer builds
    require Docker which may not be available in CI/test environments.
    """
    mod = _load_stack_module("annotation_stack")
    app = cdk.App(context={"aws:cdk:bundling-stacks": []})
    stack = mod.AnnotationStack(
        app, "TestAnnotation",
        env=cdk.Environment(account="123456789012", region="us-east-2"),
    )
    return Template.from_stack(stack)
