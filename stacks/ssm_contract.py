"""The SSM parameter contract: the stacks publish their values as String parameters /pai-auto/<component>/<key>.

bin/*.sh, the CLI and the tests read these, not the CloudFormation outputs. CONTRACT is the one definition of the keys,
and tests/test_ssm_contract.py compares it with the templates both ways. The values are not secret: CloudFormation
cannot make a SecureString, so a secret stays in Secrets Manager. A key stays stable for the life of a deployment
(docs/naming-conventions.md).
"""

from __future__ import annotations

import re

from aws_cdk import Stack, aws_iam as iam, aws_ssm as ssm
from constructs import Construct

from stacks.constants import PREFIX  # the CLI shares the namespace

# component (the stack's Component tag) -> its keys
CONTRACT: dict[str, dict[str, str]] = {
    "network": {
        "vpc-id": "The region's VPC ID (PhysicalAiAutoNetwork; no network stack in attach mode)",
        "private-subnet-ids": "The region's private subnet IDs, comma-separated, one per AZ in AZ order",
    },
    "artifacts": {
        "bucket": "Artifacts bucket name (code/scripts/, code/config/, datasets/, clips/, runs/; PhysicalAiAutoArtifacts, or "
        "[storage] artifacts_bucket)",
        "key-arn": "KMS key ARN of the artifacts bucket (or [storage] artifacts_key_arn)",
        "metadata-key-arn": "KMS key ARN of the S3 Metadata tables of this region (only with S3 Metadata on, the default)",
    },
    "base": {
        "ngc-secret-arn": "Secrets Manager ARN of the NGC API key (the value is set by bin/bootstrap-secrets.sh)",
        "hf-secret-arn": "Secrets Manager ARN of the Hugging Face token (the value is set by `secrets set hf`)",
        "secrets-key-arn": "KMS key ARN of SecretsKey, the key of the pipeline's secrets (only with [global] "
        "secrets_key = true, the default)",
        "vpc-id": "VPC ID of the GPU side (network/vpc-id, or the attached VPC)",
        "private-subnet-ids": "Private subnet IDs of the GPU side, comma-separated (network/private-subnet-ids, or the "
        "attached subnets)",
        "gpu-sg-id": "GPU worker security group (no ingress)",
        "preflight-check-function": "Lambda that `preflight` invokes (bin/lib/net_check.sh): the network path, the "
        "HF token and the NGC key checked from the GPU subnets with the GPU worker security group",
        "gpu-instance-role-arn": "GPU runtime instance role ARN (Transfer / NuRec / Curate / Autolabel)",
        "alpasim-instance-role-arn": "AlpaSim runtime instance role ARN",
        "cache-mode": "writable (default: runtimes fill cache/ and push alpasim-base) or read-only ([tools.cache] "
        "read_only = true: only CodeBuild fills)",
        "cache-fs-id": "S3 Files cache file system ID (only with S3 Files enabled)",
        "runs-fs-id": "S3 Files runs/ file system ID (only with S3 Files enabled)",
        "data-lake-clips-bucket": "Data lake bucket whose clips/ the GPU roles may read (only with [storage] "
        "data_lake_read = true)",
        "environment": "Environment cost-allocation tag value ([global] environment, default default; "
        "bin/lib/cost-tags.sh)",
        "cost-center": "CostCenter cost-allocation tag value ([global] cost_center, default unassigned; "
        "bin/lib/cost-tags.sh)",
        "gpu-regions": "All GPU regions of this app, comma-separated, primary first ([global] gpu_regions; "
        "bin/transfer-hunter.sh, run-gpu.sh)",
    },
    "datalake": {
        "bucket": "Data lake bucket name (raw/, validated/, clips/, pipeline/; PhysicalAiAutoDataLake, or [storage] "
        "datalake_bucket)",
        "key-arn": "KMS key ARN of the data lake bucket (alias/pai-auto-datalake, or [storage] datalake_key_arn)",
        "restricted-bucket": "Restricted bucket name: the data before anonymisation (raw/, extracted/, ncore/; or "
        "[storage] restricted_bucket)",
        "restricted-key-arn": "KMS key ARN of the restricted bucket (no Bucket Key; or [storage] restricted_key_arn)",
        "metadata-key-arn": "KMS key ARN of the S3 Metadata tables of this region (only with S3 Metadata on, the default)",
    },
    "query": {
        "glue-database": "Glue database over the catalogue of the data lake (pai_auto; Athena workgroup pai-auto)",
    },
    "ingest": {
        "vpc-id": "VPC ID of the ingest jobs (network/vpc-id, or the attached VPC)",
        "private-subnet-ids": "Private subnet IDs of the ingest jobs, comma-separated (network/private-subnet-ids, or "
        "the attached subnets)",
        "job-queue-name": "Fargate Batch queue of QC / split",
        "job-definition": "QC job definition",
        "split-job-definition": "Split job definition",
        "caption-job-queue": "On-demand-only GPU Batch queue of the Stage 3b captions (not with [stages.captions] "
        "enabled = false)",
        "caption-spot-job-queue": "Spot-only GPU Batch queue of the Stage 3b captions (not with [stages.captions] "
        "enabled = false)",
        "caption-job-definition": "Stage 3b caption job definition (not with [stages.captions] enabled = false)",
        "caption-state-machine-arn": "pai-auto-caption: the Stage 3b caption job of a drive, from its clips.json or "
        "`launch caption` (not with [stages.captions] enabled = false)",
        "caption-image-tag": "The tag of pai-auto/cache/caption that the caption job definition runs; the data-lake "
        "fill builds it (not with [stages.captions] enabled = false)",
        "caption-tags": "The caption job definition, when that job also writes the search tags (only with "
        "[stages.captions] tags = true; the deploy guard reads it, bin/lib/checklist.py CHANGES)",
        "anonymise-job-queue": "On-demand-only GPU Batch queue of the Stage 2 face and licence-plate anonymisation (only "
        "with [stages.anonymise] enabled = true)",
        "anonymise-spot-job-queue": "Spot-only GPU Batch queue of the Stage 2 anonymisation (only with "
        "[stages.anonymise] enabled = true)",
        "anonymise-job-definition": "Stage 2 anonymisation job definition (only with [stages.anonymise] enabled = "
        "true)",
        "anonymise-state-machine-arn": "pai-auto-anonymise: the anonymisation job of a camera's QC pass (only with "
        "[stages.anonymise] enabled = true)",
        "recording-job-queue": "Fargate on-demand queue of the recording and NCore jobs (only with [stages.recordings] "
        "enabled = true)",
        "ncore-job-definition": "NCore conversion job definition of the operator's recordings, submitted by "
        "`data ncore` (only with [stages.recordings] enabled = true)",
        "ncore-export-job-definition": "NCore export job definition, submitted by `data ncore-export`: a PASS NCore "
        "run into the artifacts bucket of a GPU Region (only with [stages.recordings] enabled = true)",
        "ncore-samples-job-definition": "NCore samples job definition, submitted by `data samples`: a bench sample set "
        "from a PASS NCore run, on the export job's role (only with [stages.recordings] enabled = true)",
        "dataset-import-job-queue": "Fargate on-demand queue of the dataset import jobs (only with "
        "[stages.dataset-import] enabled = true)",
        "dataset-import-job-definition": "Dataset import job definition, submitted by `data import` as one array job per "
        "import (only with [stages.dataset-import] enabled = true)",
    },
    "search": {
        "embed-launch-template-id": "Launch template of the search instance (bin/search.sh query)",
        "embed-job-queue": "On-demand-only GPU Batch queue of the Stage 4 embed job",
        "embed-spot-job-queue": "Spot-only GPU Batch queue of the Stage 4 embed job",
        "embed-job-definition": "Batch job definition of the Stage 4 embed job (run_embed.sh)",
        "embed-state-machine-arn": "pai-auto-embed: the Stage 4 embed job (`search embed` starts it with its run ID)",
        "tags-function-name": "Tag-enrichment Lambda (only with [stages.search] tags = true)",
        "tags-failed-queue-url": "Tag-enrichment failure queue (only with [stages.search] tags = true)",
        "tags-model-id": "Bedrock model of the tag enrichment (only with [stages.search] tags = true)",
        "vector-bucket-name": "S3 Vectors bucket of the clip index (run_query.sh and the search runtime read it)",
        "vector-index-arn": "S3 Vectors live index of the clips (PhysicalAiAutoSearchRuntime reads it at deploy)",
        "vector-index-name": "Name of the live index, clips-cosmos-embed1-<contract> of the pinned model "
        "(containers/search/index_version.py)",
        "vector-indexes": "Names of every index of the vector bucket, the live one first, space separated "
        "([stages.search] index_versions adds the labelled ones)",
        "vector-index-arns": "ARNs of every index, the live one first, comma separated (PhysicalAiAutoSearchRuntime "
        "grants its role the reads on them at deploy)",
        "vector-key-arn": "KMS key of the S3 Vectors bucket (PhysicalAiAutoSearchRuntime grants its role Decrypt at "
        "deploy)",
    },
    "search-runtime": {
        "runtime-arn": "AgentCore Runtime ARN of the clip search (`search query` calls InvokeAgentRuntime on it)",
        "role-arn": "Execution role of the search runtime (it reads the S3 Vectors index only)",
    },
    "lineage": {
        "table-bucket-arn": "S3 Tables bucket ARN",
        "neptune-endpoint": "Neptune Serverless cluster endpoint",
        "athena-workgroup": "Athena workgroup",
    },
    "nurec": {"launch-template-id": "NuRec (Stage 6) launch template"},
    "alpasim": {"launch-template-id": "AlpaSim / AlpaGym (Stage 7-8) launch template"},
    "alpamayo": {"launch-template-id": "Alpamayo (Stage 7) launch template"},
    "transfer": {"launch-template-id": "Cosmos (Transfer 2.5) launch template (Stage 5)"},
    "transfer-mv": {
        "launch-template-id": "Cosmos (Transfer 2.5) multiview launch template (Stage 5, 8 GPU) "
        "(only with [stages.transfer-mv] enabled = true)"
    },
    "curate": {"launch-template-id": "Cosmos Curator (Stage 3) launch template"},
    "autolabel": {"launch-template-id": "lidar auto-labelling (Stage 3) launch template"},
    "annotation": {
        "launch-template-id": "auto-label overlay rendering launch template ([stages.annotation] enabled = true)",
        "instance-role-arn": "AnnotationInstanceRole ARN (writes runs/annotation/ only; passed to EC2 by `launch annotation`)",
    },
    "autolabel-train": {
        "launch-template-id": "lidar auto-labelling training (Stage 3, CenterPoint fine-tune) launch template "
        "([stages.autolabel-train] enabled = true)",
        "instance-role-arn": "AutolabelTrainInstanceRole ARN (writes runs/stage=autolabel-train/* only; PassRole target of the launchers)",
    },
    "cosmos3": {
        "launch-template-id": "Cosmos 3 (cosmos3 prediction, cosmos3-wsm controls, cosmos3-auto camera views, "
        "cosmos3-caption caption A/B, cosmos3-transfer Stage 5 transfer) launch template "
        "([stages.cosmos3] enabled = true)",
        "instance-role-arn": "Cosmos3InstanceRole ARN (writes runs/cosmos3/* only; PassRole target of Step Functions)",
    },
    "rollout-judge": {
        "launch-template-id": "Rollout judge (rollout-judge) launch template ([stages.rollout-judge] enabled = true)",
        "instance-role-arn": "RolloutJudgeInstanceRole ARN (writes runs/stage=rollout-judge/* only; PassRole target of "
        "Step Functions)",
    },
    "alpamayo-export": {
        "launch-template-id": "Alpamayo (1) export (alpamayo-export) launch template ([stages.alpamayo-export] "
        "enabled = true)",
        "instance-role-arn": "AlpamayoExportInstanceRole ARN (writes runs/stage=alpamayo-export/* only; PassRole target of "
        "Step Functions)",
    },
    "desktop": {
        "launch-template-id": "GPU desktop (NICE DCV) launch template",
        "search-results-bucket": "Data lake bucket whose runs/search-query/ and clips/ the desktop may read (only with "
        "[stages.search] enabled = true and [storage] data_lake_read = true)",
        "bedrock-models": "Comma-separated Bedrock model / inference-profile ARNs the desktop may invoke (only with "
        "[tools.desktop] bedrock = true)",
    },
    "gpu-batch": {
        "job-queue-name": "GPU Batch queue",
        "alpasim-job-definition": "AlpaSim Batch job definition",
        "nurec-av-job-definition": "NuRec AV (run_nurec.sh) Batch job definition; the NuRec images of private ECR "
        "pulled with its execution role",
        "transfer-job-definition": "Cosmos (Transfer 2.5) Batch job definition (run_transfer.sh)",
        "spot-job-queue-name": "Spot-only g6e queue (cancels capacity-blocked jobs; Step Functions resubmits on demand)",
        "ondemand-job-queue-name": "On-demand-only g6e queue (capacity fallback)",
        "transfer-spot-job-queue-name": "Spot-only Transfer queue (instance types: [stages.transfer] batch_types)",
        "transfer-ondemand-job-queue-name": "On-demand-only Transfer queue (instance types: [stages.transfer] "
        "batch_types)",
    },
    "cache-fill": {
        "project-name": "CodeBuild project that fills cache/hf/ and pushes alpasim-base ([tools.cache-fill] enabled = "
        "true)",
    },
    "lake-cache-fill": {
        "project-name": "CodeBuild project of the data-lake fill: the word lists of the captions' text guardrail and "
        "the caption image (PhysicalAiAutoLakeCacheFill, while a caption path runs)",
        "hf-secret-arn": "Secrets Manager ARN of LakeHfToken, the Hugging Face token of the data-lake fill (the value is "
        "set by `secrets set hf`)",
    },
    "orchestration": {
        "loop-state-machine-arn": "Step Functions Stage 6 -> 8 (NuRec -> AlpaSim on the reconstructed scene) on Batch "
        "([stages.orchestration] enabled = true)",
        "transfer-state-machine-arn": "Step Functions multi-clip Stage 5 (Map over clips) on Batch "
        "([stages.orchestration] enabled = true)",
        "improve-loop-state-machine-arn": "Step Functions NuRec -> AlpaSim -> AlpaGym -> AlpaSim on one scene (per-stage backend)",
        "alpasim-library-state-machine-arn": "Step Functions scenario library batch: a Map of AlpaSim stage executions, then "
        "the Report job on Batch (`pipeline library`)",
        "alpasim-library-report-sha256": "The sha256 of the library Report job's code (stages.LIBRARY_REPORT_FILES): "
        "`pipeline library` refuses a checkout with other code",
        "runner-code-sha256": "The sha256 of the runner Lambda's code (stages.runner_files): the plan of a stage start "
        "warns when the checkout's differs",
        "flywheel-outer-state-machine-arn": "Step Functions scheduled Flywheel Outer loop: the approved Policy's library, "
        "mine and cycle (only with [tools.flywheel] schedule = true)",
        "transfer-stage-state-machine-arn": "Step Functions Stage 5 Cosmos (Transfer 2.5), backend ec2 | batch",
        "nurec-stage-state-machine-arn": "Step Functions Stage 6 NuRec, backend ec2 | batch",
        "nurec-render-stage-state-machine-arn": "Step Functions Stage 6 NuRec rendering and Harmonizer, backend ec2",
        "nurec-serve-stage-state-machine-arn": "Step Functions Stage 6 NuRec render service, backend ec2",
        "alpasim-stage-state-machine-arn": "Step Functions Stage 8 AlpaSim, backend ec2 | batch",
        "alpagym-stage-state-machine-arn": "Step Functions Stage 7 AlpaGym, backend ec2 | hyperpod "
        "([stages.orchestration] hyperpod = true)",
        "alpasim-env-stage-state-machine-arn": "Step Functions Stage 8 AlpaSim environment API, backend ec2",
        "curate-stage-state-machine-arn": "Step Functions Stage 3 Cosmos Curator, backend ec2 (only with "
        "[stages.curate] enabled = true)",
        "autolabel-stage-state-machine-arn": "Step Functions Stage 3 lidar auto-labelling, backend ec2 (only with "
        "[stages.autolabel] enabled = true)",
        "annotation-stage-state-machine-arn": "Step Functions auto-label overlay rendering, backend ec2 (only with "
        "[stages.annotation] enabled = true)",
        "autolabel-train-stage-state-machine-arn": "Step Functions Stage 3 lidar auto-labelling training, backend ec2 "
        "(only with [stages.autolabel-train] enabled = true)",
        "transfer-mv-stage-state-machine-arn": "Step Functions Stage 5 Cosmos (Transfer 2.5) multiview, backend ec2 "
        "(only with [stages.transfer-mv] enabled = true)",
        "cosmos3-stage-state-machine-arn": "Step Functions Cosmos 3 future prediction, backend ec2 (only with "
        "[stages.cosmos3] enabled = true)",
        "cosmos3-wsm-stage-state-machine-arn": "Step Functions World Scenario Map controls, backend ec2 (only with "
        "[stages.cosmos3] enabled = true)",
        "cosmos3-auto-stage-state-machine-arn": "Step Functions Cosmos 3 (Nano Transfer-Auto), backend ec2 (only with "
        "[stages.cosmos3] enabled = true)",
        "cosmos3-caption-stage-state-machine-arn": "Step Functions Cosmos 3 caption A/B, backend ec2 (only with "
        "[stages.cosmos3] enabled = true)",
        "cosmos3-transfer-stage-state-machine-arn": "Step Functions Cosmos 3 transfer (Stage 5, cosmos3-transfer), "
        "backend ec2 (only with [stages.cosmos3] enabled = true)",
        "alpamayo-export-stage-state-machine-arn": "Step Functions Alpamayo (1) export, backend ec2 "
        "(only with [stages.alpamayo-export] enabled = true)",
        "rollout-judge-stage-state-machine-arn": "Step Functions rollout judge, backend ec2 "
        "(only with [stages.rollout-judge] enabled = true)",
    },
    "hyperpod": {"cluster-name": "SageMaker HyperPod cluster"},
    "scenario": {
        "job-queue": "Batch job queue of the scenario preview job (`scenario preview`; [stages.scenario] enabled = "
        "true)",
        "job-definition": "Batch job definition of the scenario preview job (scripts/scenario/job.py on Fargate)",
        "code-sha256": "The sha256 of the preview job's code (stages.scenario_job_files): `scenario preview` refuses a "
        "checkout with other code",
        "image-tag": "The tag of pai-auto/cache/scenario that the job definition runs (stacks/pins.py "
        "scenario_image(); `cache fill --fill scenario` builds it)",
    },
    "tracking": {
        "tracking-uri": "MLflow App ARN (`track log` / `track ui`; [tools.tracking] enabled = true)",
        "results": "true / false: [tools.tracking] results, the owner's switch for metrics in the App "
        "(scripts/track.py reads it)",
    },
    "ops": {
        "alerts-topic-arn": "SNS topic of the ops alerts",
        "alerts-key-arn": "KMS key of that topic (a publisher's role needs it: the Flywheel Outer loop's notice)",
        "dashboard-name": "CloudWatch dashboard",
    },
}

# The one name outside the contract that a stack makes: pai-run reads it to know if it has the rights.
LEGACY_MARKERS = {"/pai-auto/desktop-trigger"}  # PhysicalAiAutoDesktop -c desktopTrigger=true

# Names that the operator or a script writes. They must not overlap the contract paths.
OPERATOR_PARAMS = {
    "/pai-auto/desktop/ami-id",  # bin/desktop.sh image
}
# The desktop's per-instance SecureStrings, /pai-auto/desktop/<instance-id>/<key>. Only the operator's credentials read
# them: deny_parameter_reads blocks every runtime role, the desktop's too, as IAM cannot limit a name to the caller's
# instance ID. They must not overlap the contract names.
DESKTOP_SECRET_PREFIX = PREFIX + "/desktop/i-"
DESKTOP_SECRET_PATTERN = DESKTOP_SECRET_PREFIX + "*"
# The shell copies: bin/lib/contract.sh PAI_DESKTOP_SECRET_KEYS and scripts/desktop/lib.sh DESKTOP_SECRET_KEYS
# (tests/test_desktop_auth.py compares them).
DESKTOP_SECRET_KEYS = ("dcv-token", "password", "cvat-password")
# GetParametersByPath --recursive on a parent returns the values under it even with a Deny on their names (the SSM API
# reference), so the parents get a Deny too.
DESKTOP_SECRET_ANCESTORS = ("/", PREFIX, PREFIX + "/", PREFIX + "/desktop", PREFIX + "/desktop/")

_SEGMENT = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def param_name(component: str, key: str) -> str:
    """The contract's parameter name. ValueError for a name that is not in it, so the synth stops on a typo."""
    if component not in CONTRACT or key not in CONTRACT[component]:
        raise ValueError(f"{PREFIX}/{component}/{key} is not in stacks/ssm_contract.py CONTRACT")
    if not (_SEGMENT.match(component) and _SEGMENT.match(key)):
        raise ValueError(f"contract segments must be kebab-case: {component}/{key}")
    return f"{PREFIX}/{component}/{key}"


def pascal(s: str) -> str:
    """kebab-case / snake_case -> PascalCase (for logical IDs and SIDs: autolabel-train -> AutolabelTrain)."""
    return "".join(p.capitalize() for p in s.replace("_", "-").split("-"))


def publish(scope: Construct, component: str, key: str, value: str) -> ssm.StringParameter:
    """Puts value into /pai-auto/<component>/<key> (String, Standard tier: free)."""
    name = param_name(component, key)
    return ssm.StringParameter(
        scope,
        f"Contract{pascal(component)}{pascal(key)}",  # no collision if one stack publishes several components
        parameter_name=name,
        string_value=value,
        description=f"pai-auto contract: {CONTRACT[component][key]}",
    )


def publish_all(scope: Construct, component: str, values: dict[str, str]) -> None:
    for key, value in values.items():
        publish(scope, component, key, value)


def read(scope: Construct, component: str, key: str) -> str:
    """Resolves at deploy a value that another stack published, with no export, so the publisher can change without
    a lock. The caller must add_dependency on the publisher. A changed value needs a deploy of the reader: the CDK CLI
    always updates a stack with SSM-type parameters unless the description has [cdk:skip]."""
    return ssm.StringParameter.value_for_string_parameter(scope, param_name(component, key))


# GetParametersByPath and GetParameterHistory return values too
SSM_VALUE_READS = ["ssm:GetParameter", "ssm:GetParameters", "ssm:GetParametersByPath", "ssm:GetParameterHistory"]


def deny_parameter_reads(role: iam.IRole, *, outside_namespace: bool = False, host: bool = False) -> None:
    """Explicit Denies, once per role: the desktop's per-instance secrets in every Region. outside_namespace: also
    every name outside {PREFIX}/* but the AWS public ones, as AmazonSSMManagedInstanceCore allows ssm:GetParameter(s)
    on "*": this keeps other workloads' SecureStrings out of reach. host: every name but the public ones (a Batch host
    role: only the job roles read parameters)."""
    done = getattr(role, "_pai_ssm_denies", set())
    stack = Stack.of(role)
    param = lambda name, account=None: stack.format_arn(  # noqa: E731
        service="ssm", region="*", account=account, resource="parameter", resource_name=name
    )
    public = param("aws/service/*", account="")
    if host:
        if "host" not in done:
            role.add_to_principal_policy(
                iam.PolicyStatement(
                    sid="DenyParameterReads", effect=iam.Effect.DENY, actions=SSM_VALUE_READS, not_resources=[public]
                )
            )
            done.add("host")
        role._pai_ssm_denies = done
        return
    if "desktop" not in done:
        # The per-instance paths and their values. The second Deny blocks the reads by path from the parents.
        role.add_to_principal_policy(
            iam.PolicyStatement(
                sid="DenyDesktopSecrets",
                effect=iam.Effect.DENY,
                actions=SSM_VALUE_READS,
                resources=[param(DESKTOP_SECRET_PATTERN.lstrip("/"))],
            )
        )
        role.add_to_principal_policy(
            iam.PolicyStatement(
                sid="DenyDesktopSecretsByPath",
                effect=iam.Effect.DENY,
                actions=["ssm:GetParametersByPath"],
                resources=[param(p[1:]) for p in DESKTOP_SECRET_ANCESTORS],
            )
        )
        done.add("desktop")
    if outside_namespace and "outside" not in done:
        role.add_to_principal_policy(
            iam.PolicyStatement(
                sid="DenyParametersOutsideNamespace",
                effect=iam.Effect.DENY,
                actions=SSM_VALUE_READS,
                not_resources=[param(PREFIX.lstrip("/") + "/*"), public],
            )
        )
        done.add("outside")
    role._pai_ssm_denies = done


def grant_namespace_read(stack: Stack, role: iam.IRole) -> None:
    """ssm:GetParameter on the whole namespace, with the Deny on the desktop secrets."""
    role.add_to_principal_policy(
        iam.PolicyStatement(
            actions=["ssm:GetParameter"],
            resources=[stack.format_arn(service="ssm", resource="parameter", resource_name=PREFIX.lstrip("/") + "/*")],
        )
    )
    deny_parameter_reads(role)
