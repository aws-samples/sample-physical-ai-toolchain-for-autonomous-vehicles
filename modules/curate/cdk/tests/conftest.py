"""Shared pytest fixtures for curate module CDK tests."""
import sys
from pathlib import Path

import pytest
import aws_cdk as cdk

# Ensure curate_stacks package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Ensure shared constructs are importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent.parent / "shared"))


@pytest.fixture
def app():
    """CDK App with standard curate context."""
    return cdk.App(context={
        "cluster_name": "test-curate-cluster",
        "controller_instance_type": "ml.m7i.4xlarge",
        "worker_instance_type": "ml.g6e.24xlarge",
        "chunk_start": "0",
        "chunk_end": "10",
        "sensors": "all",
        "auto_destroy": True,
        "bedrock_region": "us-east-1",
        "bedrock_model_id": "us.anthropic.claude-sonnet-4-6",
        "max_concurrency": "25",
        "curate:download:gateway_ip": "203.0.113.1/32",
    })


@pytest.fixture
def env():
    """CDK Environment with test account/region."""
    return cdk.Environment(account="123456789012", region="us-east-2")
