"""Shared pytest fixtures for alpasim module CDK tests."""
import sys
from pathlib import Path

import pytest
import aws_cdk as cdk

# Ensure alpasim_stacks package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Ensure shared constructs are importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent.parent / "shared"))


@pytest.fixture
def app():
    """CDK App with standard alpasim context."""
    return cdk.App(context={
        "alpasim:instance_type": "g6e.12xlarge",
        "alpasim:ami_ssm_param": "/aws/service/deeplearning/ami/x86_64/oss-nvidia-driver-gpu-pytorch-2.6-ubuntu-22.04/latest/ami-id",
    })


@pytest.fixture
def env():
    """CDK Environment with test account/region."""
    return cdk.Environment(account="123456789012", region="us-east-2")


@pytest.fixture
def stack(app, env):
    """SimulationStack instance for testing."""
    from alpasim_stacks.simulation_stack import SimulationStack  # local import: broken stack fails only this fixture
    return SimulationStack(app, "idp-alpasim", env=env)
