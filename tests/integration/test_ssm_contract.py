"""SSM contract test — asserts every `Consumed` SSM param is live under /idp/
in the target deployment region.

Scope: SSM wiring only (cross-module end-to-end tests are deferred to the
end-to-end tests). No CFN or CDK calls from this file.

The EXPECTED_CONSUMED and EXPECTED_PRODUCED dicts defined below are the
authoritative in-repo source of truth for the SSM contract graph. If a
module adds a new Consumed or Produced row, update those dicts in the same
change.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

REGION = "us-east-2"

# Map: consumer_module -> list of SSM params it reads at deploy-time via
# SSMRegistry.get / SSMRegistry.lookup. This is the authoritative in-repo
# definition of the consume side of the SSM contract graph (R9.3 — derived
# directly from the modules' CDK source in this repository, not from any
# external facts sheet).
#
# Scope/convention:
#   * Includes deploy-time reads of MODULE-PUBLISHED params — i.e. every entry
#     here is published by some module in EXPECTED_PRODUCED (cross-module read)
#     or by the consuming module itself (intra-module self-read, e.g. a
#     dashboard stack reading its own pipeline's params).
#   * EXCLUDES operator-provided prerequisite namespaces that no module
#     publishes: runtime SecureString fetches under /idp/credentials/* and the
#     /idp/shared/* operator params (e.g. /idp/shared/key-pair-name). These are
#     created by the operator per the prerequisites docs, not by a module's
#     SSMRegistry.publish, so they are not part of the inter-module wiring
#     contract and would have no "upstream publisher" to validate against.
#   * EXCLUDES dynamic reads whose path is supplied at synth-time via CDK
#     context (e.g. NCore's optional replication_destinations loop), since the
#     param name is not statically known.
EXPECTED_CONSUMED: dict[str, list[str]] = {
    "ncore": [
        "/idp/curate/aoss-collection-arn",
        "/idp/curate/aoss-endpoint",
        "/idp/curate/aoss-index-metadata",
        "/idp/curate/aoss-index-ncore",
        "/idp/curate/output-bucket",
        "/idp/curate/source-bucket",
        "/idp/ncore/input-bucket",        # intra-module self-read (dashboard)
        "/idp/ncore/output-bucket",       # intra-module self-read (dashboard)
        "/idp/ncore/state-machine-arn",   # intra-module self-read (dashboard)
    ],
    "autolabelling": [
        "/idp/autolabelling/models-bucket",  # intra-module self-read
        "/idp/ncore/output-bucket",
    ],
    "nurec": [
        "/idp/ncore/output-bucket",
        "/idp/nurec/cluster-name",       # intra-module self-read (dashboard)
        "/idp/nurec/input-bucket",       # intra-module self-read (dashboard)
        "/idp/nurec/output-bucket",      # intra-module self-read (dashboard)
        "/idp/nurec/state-machine-arn",  # intra-module self-read (dashboard)
    ],
    "fiftyone": [
        "/idp/curate/aoss-collection-arn",
        "/idp/curate/aoss-endpoint",
        "/idp/curate/aoss-index-caption",
        "/idp/curate/aoss-index-metadata",
        "/idp/curate/aoss-index-visual",
        "/idp/curate/output-bucket",
        "/idp/curate/source-bucket",
        "/idp/fiftyone/annotation-sfn-arn",  # intra-module self-read (dashboard)
        "/idp/fiftyone/input-bucket",        # intra-module self-read (dashboard)
        "/idp/fiftyone/output-bucket",       # intra-module self-read
        "/idp/ncore/input-bucket",
        "/idp/ncore/output-bucket",
        "/idp/ncore/replication-role-arn",   # conditional (enable_replication_destination)
        "/idp/ncore/state-machine-arn",
        "/idp/nurec/input-bucket",
        "/idp/nurec/state-machine-arn",
    ],
    "transfer": [
        "/idp/ncore/output-bucket",
        "/idp/transfer/cluster-name",       # intra-module self-read (dashboard)
        "/idp/transfer/input-bucket",       # intra-module self-read (dashboard)
        "/idp/transfer/output-bucket",      # intra-module self-read (dashboard)
        "/idp/transfer/state-machine-arn",  # intra-module self-read (dashboard)
        "/idp/transfer/work-bucket",        # intra-module self-read (dashboard)
    ],
    "curate": [
        # intra-module cross-stack reads (self-reads); all publishers = curate itself
        "/idp/curate/aoss-collection-arn",
        "/idp/curate/aoss-endpoint",
        "/idp/curate/aoss-index-metadata",
        "/idp/curate/aoss-index-visual",
        "/idp/curate/enrichment-bucket",
        "/idp/curate/models-bucket",
        "/idp/curate/output-bucket",
        "/idp/curate/source-bucket",
        "/idp/curate/source-enrichment-sfn-arn",
        "/idp/curate/tag-extraction-sfn-arn",
    ],
    "alpasim": [
        # bucket names via SSMRegistry.lookup (synth-time) with CDK context
        # fallback; aoss-collection-arn via SSMRegistry.get (deploy-time).
        "/idp/alpasim/asg-name",         # intra-module self-read (dashboard)
        "/idp/alpasim/input-bucket",     # intra-module self-read (dashboard)
        "/idp/alpasim/output-bucket",    # intra-module self-read (dashboard)
        "/idp/curate/aoss-collection-arn",
        "/idp/curate/output-bucket",
        "/idp/nurec/output-bucket",
    ],
}

# Map: producer_module -> list of SSM params it publishes via SSMRegistry.publish.
# Validates the publish side of the contract: every declared param must be live
# in SSM after the module deploys. Includes params with runtime-only consumers
# (e.g. aoss-index-caption is read by fiftyone's av-search plugin at runtime
# with a hardcoded fallback — no deploy-time consumer, but still a published
# contract that downstream runtime readers rely on).
EXPECTED_PRODUCED: dict[str, list[str]] = {
    "curate": [
        "/idp/curate/aoss-collection-arn",
        "/idp/curate/aoss-endpoint",
        "/idp/curate/aoss-index-caption",
        "/idp/curate/aoss-index-metadata",
        "/idp/curate/aoss-index-ncore",
        "/idp/curate/aoss-index-visual",
        "/idp/curate/aoss-ingest-lambda-role-arn",
        "/idp/curate/enrichment-bucket",
        "/idp/curate/image-pipeline-arn",
        "/idp/curate/models-bucket",
        "/idp/curate/output-bucket",
        "/idp/curate/pipeline-launch-template-id",
        "/idp/curate/pipeline-sfn-arn",
        "/idp/curate/source-bucket",
        "/idp/curate/source-enrichment-lambda-role-arn",
        "/idp/curate/source-enrichment-query-lambda-role-arn",
        "/idp/curate/source-enrichment-sfn-arn",
        "/idp/curate/tag-extraction-lambda-role-arn",
        "/idp/curate/tag-extraction-sfn-arn",
    ],
    "ncore": [
        # NOTE: /idp/ncore/copy-lambda-role-arn intentionally NOT listed — the
        # NCore CopyLambda was removed (direct-read architecture), so the param
        # is no longer published.
        "/idp/ncore/index-lambda-arn",
        "/idp/ncore/index-lambda-role-arn",
        "/idp/ncore/input-bucket",
        "/idp/ncore/output-bucket",
        "/idp/ncore/replication-role-arn",  # published only when replication_destinations context set
        "/idp/ncore/resolve-lambda-role-arn",
        "/idp/ncore/state-machine-arn",
    ],
    "fiftyone": [
        "/idp/fiftyone/annotation-sfn-arn",
        "/idp/fiftyone/input-bucket",
        "/idp/fiftyone/instance-role-arn",
        "/idp/fiftyone/output-bucket",
        "/idp/fiftyone/workstation-asg-name",
    ],
    "autolabelling": [
        "/idp/autolabelling/models-bucket",
    ],
    "transfer": [
        "/idp/transfer/cluster-name",
        "/idp/transfer/cluster-name-multiview-t1",
        "/idp/transfer/configs-bucket",
        "/idp/transfer/input-bucket",
        "/idp/transfer/model-bucket",
        "/idp/transfer/output-bucket",
        "/idp/transfer/state-machine-arn",
        "/idp/transfer/work-bucket",
    ],
    "nurec": [
        "/idp/nurec/cluster-name",
        "/idp/nurec/ecr-repo-uri",
        "/idp/nurec/input-bucket",
        "/idp/nurec/output-bucket",
        "/idp/nurec/state-machine-arn",
    ],
    "alpasim": [
        "/idp/alpasim/asg-name",
        "/idp/alpasim/input-bucket",
        "/idp/alpasim/key-pair-name",
        "/idp/alpasim/output-bucket",
        "/idp/alpasim/security-group-id",
    ],
}


def _aws_credentials_available() -> tuple[bool, str]:
    """Best-effort preflight: `aws sts get-caller-identity`.

    Returns (ok, message). We shell out rather than using boto3 so we
    don't pay boto3 import cost / create a client when creds aren't set.
    """
    try:
        result = subprocess.run(
            ["aws", "sts", "get-caller-identity", "--region", REGION],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except FileNotFoundError:
        return False, "aws CLI not installed"
    except subprocess.TimeoutExpired:
        return False, "aws sts get-caller-identity timed out"
    if result.returncode != 0:
        return False, f"aws sts get-caller-identity failed: {result.stderr.strip()[:200]}"
    return True, "ok"


@pytest.fixture(scope="module")
def live_ssm_params() -> set[str]:
    """Enumerate every live SSM param under /idp/ in us-east-2.

    Skips the whole test module cleanly if AWS credentials are missing —
    this file is meant to run against a real account after deploy.
    """
    ok, msg = _aws_credentials_available()
    if not ok:
        pytest.skip(f"AWS credentials not configured ({msg}); run `source scripts/setup-credentials.sh`")

    # Import boto3 only after the skip check — avoids ImportError derailing
    # collection on a box without boto3 installed (unlikely given prior
    # phases, but cheap insurance).
    import boto3

    ssm = boto3.client("ssm", region_name=REGION)
    names: set[str] = set()
    paginator = ssm.get_paginator("get_parameters_by_path")
    for page in paginator.paginate(Path="/idp/", Recursive=True, WithDecryption=False):
        for p in page.get("Parameters", []):
            names.add(p["Name"])
    return names


@pytest.mark.integration
@pytest.mark.parametrize(
    ("consumer", "param"),
    [
        (mod, p)
        for mod, params in EXPECTED_CONSUMED.items()
        for p in params
    ],
    ids=lambda v: v if isinstance(v, str) else repr(v),
)
def test_consumed_param_is_published(consumer: str, param: str, live_ssm_params: set[str]) -> None:
    """Every Consumed param (per the in-repo EXPECTED_CONSUMED contract) must
    exist live in SSM.

    This is the cross-module wiring contract: a consumer that calls
    SSMRegistry.get(<param>) will fail synth/deploy if <param> isn't
    published upstream first. The harness verifies the live SSM tree
    matches the declared graph after all modules deploy.
    """
    assert param in live_ssm_params, (
        f"Module `{consumer}` declares a deploy-time read of `{param}` "
        f"(per the EXPECTED_CONSUMED contract defined in this file), but the "
        f"parameter is NOT present in live SSM under /idp/ in {REGION}. "
        f"Upstream publisher was not deployed, or the param name drifted."
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("producer", "param"),
    [
        (mod, p)
        for mod, params in EXPECTED_PRODUCED.items()
        for p in params
    ],
    ids=lambda v: v if isinstance(v, str) else repr(v),
)
def test_produced_param_is_published(producer: str, param: str, live_ssm_params: set[str]) -> None:
    """Every Produced param (per in-code graph) must exist live in SSM.

    This is the publish side of the contract: any module that declares a
    SSMRegistry.publish(<param>) must actually make that param appear in
    live SSM after deploy. Covers runtime-only consumer params (e.g.
    aoss-index-caption) that EXPECTED_CONSUMED deliberately excludes.
    """
    assert param in live_ssm_params, (
        f"Module `{producer}` declares a publish of `{param}`, but the "
        f"parameter is NOT present in live SSM under /idp/ in {REGION}. "
        f"Module stack was not deployed, or the param name drifted."
    )


# test_facts_sheet_graph_matches_source_file removed for OSS —
# it referenced an internal handoff path that is not part of the public
# repository. The EXPECTED_CONSUMED dict above is the authoritative source
# of truth for the SSM contract graph.
