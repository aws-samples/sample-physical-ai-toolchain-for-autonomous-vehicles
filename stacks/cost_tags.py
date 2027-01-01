"""Cost allocation tags Project, Application, Environment, CostCenter and Component on every taggable resource
(docs/cost-model.md#cost-allocation-tags). Project must match the IAM conditions of the self-terminate of LineageStack
and SearchStack and of TerminateOwnRunners. Resources made outside CloudFormation also get Stage and RunId.
"""

from __future__ import annotations

import re

import aws_cdk as cdk
import jsii
from aws_cdk import aws_batch as batch
from constructs import IConstruct

from stacks import config
from stacks.constants import APPLICATION, COST_TAG_KEYS, COST_TAG_RUNTIME_KEYS, PAI_PROJECT

# Shared with the launchers and the CLI
PROJECT_TAG = PAI_PROJECT
# RUNTIME_KEYS: the keys of resources made outside CloudFormation (launchers, Batch jobs)
KEYS = COST_TAG_KEYS
RUNTIME_KEYS = COST_TAG_RUNTIME_KEYS
# The --run-tag label of a run (empty without one). Not in RUNTIME_KEYS: it is optional, and PhysicalAiAutoOps
# activates RUNTIME_KEYS only.
LABEL_KEY = "RunLabel"
DEFAULT_ENVIRONMENT = "default"
DEFAULT_COST_CENTER = "unassigned"
# The launchers pass the values as they are in --tag-specifications shorthand: no spaces, commas or brackets
VALUE_RE = re.compile(r"[A-Za-z0-9._:/+@=-]{1,128}")

# stack ID -> Component
COMPONENTS = {
    "PhysicalAiAutoNetwork": "network",
    "PhysicalAiAutoDataLake": "datalake",
    "PhysicalAiAutoArtifacts": "artifacts",
    "PhysicalAiAutoIngest": "ingest",
    "PhysicalAiAutoLakeCacheFill": "lake-cache-fill",
    "PhysicalAiAutoQuery": "query",
    "PhysicalAiAutoSearch": "search",
    "PhysicalAiAutoLineage": "lineage",
    "PhysicalAiAutoSearchRuntime": "search-runtime",
    "PhysicalAiAutoBase": "base",
    "PhysicalAiAutoNuRec": "nurec",
    "PhysicalAiAutoAlpamayo": "alpamayo",
    "PhysicalAiAutoAlpaSim": "alpasim",
    "PhysicalAiAutoTransfer": "transfer",
    "PhysicalAiAutoDesktop": "desktop",
    "PhysicalAiAutoGpuBatch": "gpu-batch",
    "PhysicalAiAutoCacheFill": "cache-fill",
    "PhysicalAiAutoOrchestration": "orchestration",
    "PhysicalAiAutoCurate": "curate",
    "PhysicalAiAutoAutolabel": "autolabel",
    "PhysicalAiAutoAnnotation": "annotation",
    "PhysicalAiAutoAutolabelTrain": "autolabel-train",
    "PhysicalAiAutoTransferMultiview": "transfer-mv",
    "PhysicalAiAutoCosmos3": "cosmos3",
    "PhysicalAiAutoAlpamayoExport": "alpamayo-export",
    "PhysicalAiAutoRolloutJudge": "rollout-judge",
    "PhysicalAiAutoHyperPod": "hyperpod",
    "PhysicalAiAutoOps": "ops",
    "PhysicalAiAutoTracking": "tracking",
    "PhysicalAiAutoScenario": "scenario",
}
# Their tags are createOnly, so a new tag replaces them: they keep Project only. The Batch hosts get all keys through
# ComputeResources.Tags (batch_hosts); a new anomaly monitor restarts its model.
CREATE_ONLY_TAG_TYPES = ["AWS::Batch::ComputeEnvironment", "AWS::CE::AnomalyMonitor", "AWS::CE::AnomalySubscription"]
# Types that CloudFormation can tag but whose L1 (or plain CfnResource) has no tags -> their tag property
OVERRIDE_TYPES = {
    "AWS::IAM::Role": "Tags",
    "AWS::Lambda::Function": "Tags",
    "AWS::S3Files::FileSystem": "Tags",
    "AWS::S3Tables::TableBucket": "Tags",
    "AWS::CloudWatch::Dashboard": "Tags",
    "AWS::Budgets::Budget": "ResourceTags",
    "AWS::SageMaker::MlflowApp": "Tags",
    "AWS::S3Vectors::VectorBucket": "Tags",
    "AWS::S3Vectors::Index": "Tags",
}


def _value(app: cdk.App, name: str, default: str) -> str:
    v = app.node.try_get_context(name)
    v = default if v in (None, "") else str(v)
    if not VALUE_RE.fullmatch(v):
        raise ValueError(
            f"{config.label(name)} = {config.toml_value(v)}: tag values are 1-128 chars of [A-Za-z0-9._:/+@=-]"
        )
    return v


def settings(app: cdk.App) -> dict[str, str]:
    """The values that all stacks share (Project and Component are per stack)."""
    return {
        "Application": APPLICATION,
        "Environment": _value(app, "environment", DEFAULT_ENVIRONMENT),
        "CostCenter": _value(app, "costCenter", DEFAULT_COST_CENTER),
    }


def batch_hosts(ce: batch.ManagedEc2EcsComputeEnvironment, stage: str) -> None:
    """The Stage tag of the Batch hosts, in ComputeResources.Tags only (the CE's own Tags are createOnly). No RunId:
    jobs share a host, so Step Functions tags the job."""
    ce.tags.set_tag("Stage", stage)


@jsii.implements(cdk.IAspect)
class _Fill:
    """Sets the keys where CDK tag propagation does not go: ComputeResources.Tags and the OVERRIDE_TYPES."""

    def __init__(self, common: dict[str, str], projects: dict[str, str]) -> None:
        self.common, self.projects = common, projects

    def _tags(self, node: IConstruct) -> dict[str, str] | None:
        sid = cdk.Stack.of(node).stack_name
        if sid not in self.projects:
            return None
        return {"Project": self.projects[sid], **self.common, "Component": COMPONENTS[sid]}

    def visit(self, node: IConstruct) -> None:
        if isinstance(node, batch.ManagedEc2EcsComputeEnvironment):
            tags = self._tags(node)
            for k, v in (tags or {}).items():
                node.tags.set_tag(k, v)
        elif (
            isinstance(node, cdk.CfnResource)
            and node.cfn_resource_type in OVERRIDE_TYPES
            and not cdk.TagManager.is_taggable(node)
        ):
            tags = self._tags(node)
            if tags:
                node.add_property_override(
                    OVERRIDE_TYPES[node.cfn_resource_type], [{"Key": k, "Value": v} for k, v in tags.items()]
                )


def apply(app: cdk.App) -> dict[str, str]:
    """Tag every stack of the app (Project on the createOnly types too); return the shared values."""
    common = settings(app)
    cdk.Tags.of(app).add("Project", PROJECT_TAG)
    for k, v in common.items():
        cdk.Tags.of(app).add(k, v, exclude_resource_types=CREATE_ONLY_TAG_TYPES)
    stacks = [c for c in app.node.children if isinstance(c, cdk.Stack)]
    for s in stacks:
        if s.stack_name not in COMPONENTS:
            raise ValueError(f"{s.stack_name}: add it to stacks/cost_tags.py COMPONENTS")
        cdk.Tags.of(s).add("Component", COMPONENTS[s.stack_name], exclude_resource_types=CREATE_ONLY_TAG_TYPES)
    cdk.Aspects.of(app).add(_Fill(common, {s.stack_name: PROJECT_TAG for s in stacks}))
    return common
