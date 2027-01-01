"""The cdk-nag AwsSolutions checks (-c nag=true) and the suppressions, each with its reason. Fix a new finding first.
A stack-wide suppression only for a narrow appliesTo; Resource "*", deletes and bucket-wide permissions only on their
construct, so nag reports a new role with them. tests/test_iam_least_privilege.py pins the IAM scope.
"""

from __future__ import annotations

import re

import aws_cdk as cdk
from cdk_nag import AwsSolutionsChecks, NagPackSuppression, NagSuppressions, RegexAppliesTo

from stacks.ssm_contract import DESKTOP_SECRET_KEYS


# An ARN's partition in a template: the literal of a stack with a concrete region (enablePartitionLiterals), or the
# token (cdk-nag shows it as <AWS::Partition>)
PARTITION = r"(<AWS::Partition>|aws[a-z-]*)"


def _re(pattern: str) -> RegexAppliesTo:
    """A regex appliesTo. Write the partition of an ARN as arn:<AWS::Partition>: (both forms match)."""
    return RegexAppliesTo(regex="/" + pattern.replace("arn:<AWS::Partition>:", f"arn:{PARTITION}:") + "/g")


def _s(rule: str, reason: str, applies_to: list | None = None) -> NagPackSuppression:
    return NagPackSuppression(id=rule, reason=reason, applies_to=applies_to)


MANAGED = "Policy::arn:<AWS::Partition>:iam::aws:policy/"


def _ingest_job(what: str, restricted: str, scope: str) -> NagPackSuppression:
    """A restricted-bucket job: its prefixes there, and its fence and write-once register in the data lake."""
    return _s(
        "AwsSolutions-IAM5",
        f"{what}: in the restricted bucket it {scope} (no delete, no SSM; RestrictedKey only for those object "
        "ARNs through S3); in the data lake it reads the drive records catalog/drives/* (the fence) and reads "
        "and writes the register record of its event's run ID in catalog/runs/* (write-once: "
        "DenyRegisterOverwrite); its code and status records are covered by the common "
        "suppression.",
        [
            _re(
                r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautodatalakerestrictedbucket[0-9A-F]+"
                r"Parameter>\/(" + restricted + r")$"
            ),
            _re(
                r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautodatalakebucket[0-9A-F]+"
                r"Parameter>\/catalog\/(drives|runs)\/\*$"
            ),
        ],
    )


# --- every stack: narrow, role-independent ------------------------------------------------------------
COMMON = [
    _s(
        "AwsSolutions-IAM4",
        "AmazonSSMManagedInstanceCore is the only operator access path (Session Manager / SendCommand); "
        "instances have no SSH, no public IP and no inbound rules.",
        [MANAGED + "AmazonSSMManagedInstanceCore"],
    ),
    _s(
        "AwsSolutions-IAM4",
        "AWSLambdaBasicExecutionRole on CDK-provided custom-resource handlers (BucketDeployment, bucket "
        "notifications, AwsCustomResource): CloudWatch Logs only.",
        [MANAGED + "service-role/AWSLambdaBasicExecutionRole"],
    ),
    _s(
        "AwsSolutions-IAM5",
        "Action groups emitted by CDK bucket/key grants (grant_read / grant_put): the resources are one "
        "bucket's prefixes and that bucket's KMS key; tests/test_iam_least_privilege.py pins the prefixes.",
        [
            "Action::s3:GetObject*",
            "Action::s3:GetBucket*",
            "Action::s3:List*",
            "Action::s3:Abort*",
            "Action::kms:GenerateDataKey*",
            "Action::kms:ReEncrypt*",
        ],
    ),
    _s(
        "AwsSolutions-IAM5",
        "Prefix-scoped object grants: GPU runtimes read code/scripts/ code/config/ datasets/ clips/ runs/ "
        "cache/ and ncore/ (the NCore runs that the operator exports) and write only the runs/stage=<stage>/ run folders of their runners "
        "and the NuRec runtimes the reuse index state/reuse/stage=nurec/; a narrow read names "
        "the run folders of its own stages, runs/stage=<stage>/; the AlpaSim runtimes and the desktop also "
        "read models/alpasim/ (custom drivers the operator uploads), the Alpamayo export only datasets/alpamayo/ "
        "of datasets/; ingest jobs read and write their own stage prefixes (anonymised/ with -c anonymise=true). "
        "No delete.",
        [
            _re(
                r"^Resource::(arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautoartifactsbucket[0-9A-F]+Parameter>|arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautodatalakebucket[0-9A-F]+Parameter>)\/(code\/scripts|code\/config|datasets|datasets\/alpamayo|clips|ncore|runs|runs\/[a-z0-9-]+|runs\/stage=[a-z0-9-]+|"
                r"state\/reuse\/stage=[a-z0-9-]+|cache|models\/alpasim|pipeline\/ingest|raw|validated|quarantine|anonymised|lineage\/neptune)\/\*$"
            )
        ],
    ),
    _s(
        "AwsSolutions-IAM5",
        "The status records of the catalogue: a runner role reads and writes "
        "catalog/status/stage=<stage>/* of its own stages only (If-Match writes of scripts/run_catalog.py), in the data "
        "lake of the home region (by its name in a GPU region, by the SSM contract in the data lake region); no "
        "delete. tests/test_iam_least_privilege.py pins the stages of each role.",
        [_re(r"^Resource::arn:<AWS::Partition>:s3:::[^/]+\/catalog\/status\/stage=[a-z0-9-]+\/\*$")],
    ),
    _s(
        "AwsSolutions-IAM5",
        "SSM parameters under /pai-auto/ (HF token, file-system IDs, search endpoint).",
        [_re(r"^Resource::arn:<AWS::Partition>:ssm:[a-z0-9-]+:\d{12}:parameter\/pai-auto\/\*$")],
    ),
    _s(
        "AwsSolutions-IAM5",
        "-c dataLakeRead=true: GPU runtimes and the desktop (pai-cds sync) read (GetObject only, no write / delete) "
        "the data lake clips/* resolved from /pai-auto/datalake/bucket; "
        "tests/test_iam_least_privilege.py pins it.",
        [
            _re(
                r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautodatalakebucket[0-9A-F]+"
                r"Parameter>\/clips\/\*$"
            )
        ],
    ),
    _s(
        "AwsSolutions-IAM5",
        "The map.xodr of each drive that a dataset import wrote, maps/source=*/drive_id=*/run_id=*/map.xodr of the "
        "artifacts bucket (a SCENE_MAP): read only, those files only, by the AlpaSim runtimes (EC2 and Batch), the "
        "desktop's alpasim-drive and the Step Functions Lambda's Validate (HeadObject); a drive's ID is known only "
        "at run time. tests/test_iam_least_privilege.py pins the readers.",
        [
            _re(
                r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautoartifactsbucket[0-9A-F]+"
                r"Parameter>\/maps\/source=\*\/drive_id=\*\/run_id=\*\/map\.xodr$"
            )
        ],
    ),
]

# --- per construct (construct ID prefix -> suppressions; applied to it and its children) ----------------
BUCKET_DEPLOYMENT = [
    _s(
        "AwsSolutions-IAM5",
        "CDK BucketDeployment: reads the CDK assets bucket and syncs (with prune) its destination prefix; the "
        "bucket-wide grant is inherent to the construct.",
        [
            "Action::s3:DeleteObject*",
            _re(
                r"^Resource::(arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautoartifactsbucket[0-9A-F]+Parameter>|arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautodatalakebucket[0-9A-F]+Parameter>)\/\*$"
            ),
            _re(r"^Resource::arn:<AWS::Partition>:s3:::cdk-[a-z0-9]+-assets-\d{12}-[a-z0-9-]+\/\*$"),
        ],
    )
]


def _star(reason: str) -> NagPackSuppression:
    return _s("AwsSolutions-IAM5", reason + " (allowlisted in tests/test_iam_least_privilege.py)", ["Resource::*"])


_GPU_STAR = _star("Resource '*' only for ec2:DescribeTags / ecr:GetAuthorizationToken (no resource-level permissions)")
# The push or pull of an image cache
_ECR_TOKEN_STAR = _star("Resource '*' only for ecr:GetAuthorizationToken (no resource-level permissions)")
# HfToken of PhysicalAiAutoBase and LakeHfToken of PhysicalAiAutoLakeCacheFill hold the same token
_HF_TOKEN_ROTATION = _s(
    "AwsSolutions-SMG4",
    "Hugging Face token is issued by Hugging Face; it cannot be rotated by a Lambda here. Rotate "
    "it on huggingface.co and run `secrets set hf --overwrite`.",
)
# The runner roles that claim a run's status record (stacks/base_stack.py grant_status_records)
_RUNNER_STAR = _star(
    "Resource '*' only for ec2:DescribeTags / ecr:GetAuthorizationToken and the claim's proof that "
    "the previous attempt stopped, ec2:DescribeInstances or batch:DescribeJobs (no resource-level "
    "permissions)"
)
_STATUS_KEY = _s(
    "AwsSolutions-IAM5",
    "The data lake key of the catalogue in the home region (a GPU region cannot read its SSM contract): "
    "Decrypt and GenerateDataKey on key/* of that region only where kms:ResourceAliases has "
    "alias/pai-auto-datalake, and only through S3 of that region (kms:ViaService).",
    [_re(r"^Resource::arn:<AWS::Partition>:kms:[a-z0-9-]+:(\d{12}|<AWS::AccountId>):key\/\*$")],
)
_STATUS = [_RUNNER_STAR, _STATUS_KEY]
# The readers of the secrets (stacks/base_stack.py grant_secrets_read)
_SECRETS_KEY = _s(
    "AwsSolutions-IAM5",
    "SecretsKey of PhysicalAiAutoBase (-c secretsKey): kms:Decrypt on key/* of the "
    "role's region only through Secrets Manager (kms:ViaService) and only for the secrets that the role "
    "reads (kms:EncryptionContext:SecretARN); the grant names no key ARN, so no stack imports the key.",
    [_re(r"^Resource::arn:<AWS::Partition>:kms:[a-z0-9-]+:(\d{12}|<AWS::AccountId>):key\/\*$")],
)
_READER = [*_STATUS, _SECRETS_KEY]
_TAG_TERMINATE = _star("Resource '*' only for the tag-conditioned ec2:TerminateInstances")
_SFN_LOGS_STAR = _star(
    "Resource '*' only for the CloudWatch Logs delivery and X-Ray actions Step Functions logging / "
    "tracing need (no resource-level permissions)"
)
# The S3 Files sync roles (CacheSyncRole / RunsSyncRole of PhysicalAiAutoBase)
_SYNC = [
    _s(
        "AwsSolutions-IAM5",
        "S3 Files sync role (AWS-documented policy): object sync limited to cache/* or runs/* of this bucket; "
        "EventBridge rule management limited to DO-NOT-DELETE-S3-Files* and conditioned on "
        "events:ManagedBy=elasticfilesystem.amazonaws.com.",
        [
            "Action::s3:PutObject*",
            "Action::s3:DeleteObject*",
            _re(r"^Resource::arn:<AWS::Partition>:events:\*:\*:rule\/(DO-NOT-DELETE-S3-Files)?\*$"),
        ],
    )
]
# stacks/log_groups.py ServiceLogGroup
_SERVICE_LOGS = [
    _s(
        "AwsSolutions-IAM5",
        "ServiceLogGroup: CreateLogGroup, DeleteLogGroup and PutRetentionPolicy on the one log group "
        "that the service makes for the runtime or cluster of this stack (AgentCore, HyperPod); the :* "
        "form of its ARN, which IAM also matches for these actions.",
        [
            _re(
                r"^Resource::arn:<AWS::Partition>:logs:[a-z0-9-]+:\d{12}:log-group:\/aws\/"
                r"(bedrock-agentcore\/runtimes\/<Runtime\.AgentRuntimeId>-DEFAULT|"
                r"sagemaker\/Clusters\/pai-auto-hyperpod\/\{\"Fn::Select\".*\}):\*$"
            )
        ],
    )
]

# The LambdaInvoke of Step Functions (CDK also allows the versioned ARN <fn>:*)
_LAMBDA_VERSIONS = _re(r"^Resource::<Ec2Runner[0-9A-F]{8}\.Arn>:\*$")
# The Batch state machines (stacks/stage_machine.py grant_batch_sync)
_BATCH_SM_STAR = _star(
    "Resource '*' only for the CloudWatch Logs delivery and X-Ray actions Step Functions logging / "
    "tracing need, batch:DescribeJobs (.sync) and batch:ListJobs (the capacity clock reads its job "
    "and queue); no resource-level permissions"
)
# The Batch state machines of PhysicalAiAutoOrchestration (pai-auto-loop / pai-auto-transfer)
_BATCH_SM = [
    _BATCH_SM_STAR,
    _s(
        "AwsSolutions-IAM5",
        "SubmitJob on the named job definitions (every revision, name:*) and the Spot / on-demand queues only; "
        "TerminateJob on job/* because job IDs exist only at run time (used when an execution is stopped, and by the "
        "capacity clock for a job that cannot start).",
        [
            _re(
                r"^Resource::arn:<AWS::Partition>:batch:[a-z0-9-]+:\d{12}:job-definition\/"
                r"<SsmParameterValuepaiautogpubatch[a-z]+jobdefinition[0-9A-F]+Parameter>:\*$"
            ),
            _re(r"^Resource::arn:<AWS::Partition>:batch:[a-z0-9-]+:\d{12}:job\/\*$"),
        ],
    ),
]
# The data lake region's Batch state machines (stage_machine.batch_job_machine), each with its one job definition
_LAKE_BATCH_SM = [
    _BATCH_SM_STAR,
    _s(
        "AwsSolutions-IAM5",
        "SubmitJob on its one job definition (every revision, name:*) and its on-demand-only and Spot-only queues only; "
        "TerminateJob on job/* because job IDs exist only at run time (used when an execution is stopped, and by the "
        "capacity clock for a job that cannot start).",
        [
            _re(
                r'^Resource::arn:(aws|<AWS::Partition>):batch:[a-z0-9-]+:\d{12}:job-definition\/\{"Fn::Select":\[1,'
                r'\{"Fn::Split":\["\/",\{"Fn::Select":\[5,\{"Fn::Split":\[":",\{"Ref":"[A-Za-z]+JobDef[0-9A-F]{8}"\}\]\}\]'
                r"\}\]\}\]\}:\*$"
            ),
            _re(r"^Resource::arn:(aws|<AWS::Partition>):batch:[a-z0-9-]+:\d{12}:job\/\*$"),
        ],
    ),
]
_DERIVE_INVOKE = [
    _s(
        "AwsSolutions-IAM5",
        "LambdaInvoke on the EC2 runner function and its versions (<function>:*), generated by CDK; one "
        "function only (action derive: the checks of each child, and the run IDs of the input or derived "
        "from the execution).",
        [_LAMBDA_VERSIONS],
    )
]
BY_CONSTRUCT: dict[str, dict[str, list[NagPackSuppression]]] = {
    "PhysicalAiAutoBase": {
        "Custom::CDKBucketDeployment": BUCKET_DEPLOYMENT,
        "GpuInstanceRole": _READER,
        "AlpamayoInstanceRole": _READER,
        "AlpaSimInstanceRole": _READER,
        "CacheSyncRole": _SYNC,
        "RunsSyncRole": _SYNC,
        # The preflight check from the GPU subnets
        "PreflightCheckRole": [
            _star(
                "Resource '*' only for ec2:DescribeNetworkInterfaces / DescribeSubnets, the two reads a VPC Lambda "
                "needs (no resource-level permissions), and ec2:DeleteNetworkInterface, which Lambda's check at "
                "CreateFunction accepts only on '*'; the function code is denied them (lambda:SourceFunctionArn)"
            ),
            _s(
                "AwsSolutions-IAM5",
                "The network-interface writes of a VPC Lambda (Create, Assign / UnassignPrivateIpAddresses) on "
                "the interfaces of this account and region (their IDs exist only at run time); CreateNetworkInterface "
                "also names the function's subnets and GpuSg. The function code is denied them "
                "(lambda:SourceFunctionArn).",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:ec2:[a-z0-9-]+:(\d{12}|<AWS::AccountId>):network-interface\/\*$"
                    )
                ],
            ),
            _SECRETS_KEY,
        ],
        "NgcApiKey": [
            _s(
                "AwsSolutions-SMG4",
                "NGC API key is issued by NVIDIA NGC; it cannot be rotated by a Lambda here. Rotate it "
                "at NGC and put-secret-value.",
            )
        ],
        "HfToken": [_HF_TOKEN_ROTATION],
    },
    "PhysicalAiAutoDesktop": {
        "DesktopInstanceRole": [
            _GPU_STAR,
            _SECRETS_KEY,
            _s(
                "AwsSolutions-IAM5",
                "Desktop reads the AWS-managed NICE DCV licence bucket (dcv-license.<region>/*, required by DCV on EC2).",
                [_re(r"^Resource::arn:<AWS::Partition>:s3:::dcv-license\.[a-z0-9-]+\/\*$")],
            ),
            _s(
                "AwsSolutions-IAM5",
                "Desktop reads the repository bundle under desktop/repo-* and writes only its own logs under "
                "desktop/logs/* and the label sets under runs/desktop/labels/*. No delete there.",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautoartifactsbucket[0-9A-F]+Parameter>"
                        r"\/(desktop\/repo-|desktop\/logs\/|runs\/desktop\/labels\/)\*$"
                    ),
                ],
            ),
            _s(
                "AwsSolutions-IAM5",
                "Desktop writes only its own workspace backup desktop/workspace/${aws:userid}/* (the IAM policy variable "
                "resolves to <role-id>:<instance-id>; outside runs/, so no GPU runner can read it; no read, no delete).",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautoartifactsbucket[0-9A-F]+Parameter>\/desktop\/workspace\/<aws:userid>\/\*$"
                    )
                ],
            ),
            _s(
                "AwsSolutions-IAM5",
                "Desktop puts and deletes its per-launch SecureStrings desktop/<instance-id>/<key> (DCV token, OS "
                "password). IAM cannot match a parameter name to the calling instance, so the name is desktop/i-*/<key>; "
                "no role can read them (DenyDesktopSecrets), only the operator does.",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:ssm:[a-z0-9-]+:\d{12}:parameter\/pai-auto\/desktop\/"
                        r"i-\*\/(" + "|".join(map(re.escape, DESKTOP_SECRET_KEYS)) + r")$"
                    )
                ],
            ),
        ],
        "DesktopTriggerPolicy": [
            _star("Resource '*' only for ec2:Describe* and batch:Describe*/ListJobs (no resource-level permissions)"),
            _s(
                "AwsSolutions-IAM5",
                "Opt-in ([tools.desktop] trigger = true): RunInstances only from the runner "
                "launch templates (ec2:LaunchTemplate condition), allow-listed instance types, the GPU VPC subnets, "
                "Amazon-owned images; the Spot request (no ec2:LaunchTemplate key) only within such a launch; "
                "CreateTags only on launch; DescribeStacks of PhysicalAiAutoBase (its stack ID ends in a "
                "generated suffix) and the Batch job logs that the CLI reads (/pai-auto/batch/ingest, /aws/batch/job).",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:ec2:[a-z0-9-]+:\d{12}:(instance|volume|network-interface|"
                        r"spot-instances-request|subnet)\/\*$"
                    ),
                    _re(r"^Resource::arn:<AWS::Partition>:ec2:[a-z0-9-]+::image\/\*$"),
                    _re(
                        r"^Resource::arn:<AWS::Partition>:cloudformation:[a-z0-9-]+:\d{12}:stack\/PhysicalAiAutoBase\/\*$"
                    ),
                    _re(
                        r"^Resource::arn:<AWS::Partition>:logs:\*:\d{12}:log-group:(\/aws\/batch\/job|"
                        r"\/pai-auto\/batch\/ingest):\*$"
                    ),
                ],
            ),
        ],
        "DesktopAnnotationTriggerPolicy": [
            _s(
                "AwsSolutions-IAM5",
                "Opt-in ([tools.desktop] trigger = true and [stages.annotation] enabled = true): "
                "RunInstances of instances only from the annotation launch template (ec2:LaunchTemplate condition) "
                "with its allow-listed instance types; PassRole of AnnotationInstanceRole to EC2 only.",
                [_re(r"^Resource::arn:<AWS::Partition>:ec2:[a-z0-9-]+:\d{12}:instance\/\*$")],
            )
        ],
        "DesktopSearchReadPolicy": [
            _s(
                "AwsSolutions-IAM5",
                "With [stages.search] enabled = true and [storage] data_lake_read = true: the FiftyOne search plugin "
                "reads (GetObject only) `search query` "
                "results under the data lake runs/stage=search-query/* (and clips/*, covered above); listing is limited to those prefixes.",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautodatalakebucket"
                        r"[0-9A-F]+Parameter>\/runs\/stage=search-query\/\*$"
                    )
                ],
            )
        ],
        "DesktopCatalogPolicy": [
            _s(
                "AwsSolutions-IAM5",
                "Opt-in ([tools.desktop] trigger = true): pai-run allocates the run IDs of its "
                "starts, so it writes their records in the catalogue of the home region: GetObject / PutObject / "
                "PutObjectTagging on catalog/runs/* (write-once: DenyRegisterOverwrite), catalog/status/* and, with "
                "[stages.orchestration] enabled = true, catalog/pipelines/* (conditional writes of "
                "scripts/run_catalog.py); no delete. Decrypt / GenerateDataKey on key/* of that region only where "
                "kms:ResourceAliases has alias/pai-auto-datalake, and only through S3 of that region (kms:ViaService).",
                [
                    _re(r"^Resource::arn:<AWS::Partition>:s3:::[^/]+\/catalog\/(runs|status|pipelines)\/\*$"),
                    _re(r"^Resource::arn:<AWS::Partition>:kms:[a-z0-9-]+:(\d{12}|<AWS::AccountId>):key\/\*$"),
                ],
            )
        ],
        "DesktopAutolabelTrainTriggerPolicy": [
            _s(
                "AwsSolutions-IAM5",
                "Opt-in ([tools.desktop] trigger = true and [stages.autolabel-train] enabled = true): "
                "RunInstances "
                "of instance/* only from the PhysicalAiAutoAutolabelTrain launch template (ec2:LaunchTemplate condition) "
                "and its allow-listed instance types; PassRole only of AutolabelTrainInstanceRole to EC2.",
                [_re(r"^Resource::arn:<AWS::Partition>:ec2:[a-z0-9-]+:\d{12}:instance\/\*$")],
            )
        ],
        "DesktopPipelinePolicy": [
            _s(
                "AwsSolutions-IAM5",
                "With [stages.orchestration] enabled = true: DescribeExecution / GetExecutionHistory on the executions "
                "of the named "
                "pai-auto-* state machines only (execution names are generated per run, so the ARN ends in '*'); "
                "StartExecution is on the state machine ARNs themselves.",
                [_re(r"^Resource::arn:<AWS::Partition>:states:[a-z0-9-]+:\d{12}:execution:pai-auto-[a-z0-9-]+:\*$")],
            )
        ],
    },
    # -c annotationRender=true
    "PhysicalAiAutoAnnotation": {
        "AnnotationInstanceRole": [
            _s(
                "AwsSolutions-IAM5",
                "Overlay rendering runner: reads its own code under code/scripts/annotation/* and the "
                "run.json helper under code/scripts/lineage/* (written by the CDK BucketDeployment only); writes runs/stage=annotation/* "
                "only and reads it (the end step reads run.json back; pinned in tests/test_iam_least_privilege.py).",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautoartifactsbucket[0-9A-F]+Parameter>\/code\/scripts\/(annotation|lineage)\/\*$"
                    )
                ],
            ),
            *_READER,
        ],
    },
    "PhysicalAiAutoAutolabelTrain": {"AutolabelTrainInstanceRole": _READER},
    "PhysicalAiAutoCosmos3": {"Cosmos3InstanceRole": _READER},
    "PhysicalAiAutoAlpamayoExport": {"AlpamayoExportInstanceRole": _READER},
    "PhysicalAiAutoRolloutJudge": {"RolloutJudgeInstanceRole": _READER},
    "PhysicalAiAutoOps": {
        "Collector": [
            _star(
                "Resource '*' only for ec2:DescribeInstances / batch:DescribeJobQueues / "
                "batch:ListJobs (no resource-level permissions) and cloudwatch:PutMetricData "
                "conditioned on cloudwatch:namespace"
            )
        ],
        # -c activateCostTags=true
        "CostAllocationTags": [
            _star(
                "Resource '*' only for ce:UpdateCostAllocationTagsStatus (account-level billing "
                "setting, no resource types in the IAM reference)"
            )
        ],
    },
    "PhysicalAiAutoGpuBatch": {
        "EcsInstanceRole": [
            _s(
                "AwsSolutions-IAM4",
                "AmazonEC2ContainerServiceforEC2Role is required for the Batch ECS container instances.",
                [MANAGED + "service-role/AmazonEC2ContainerServiceforEC2Role"],
            )
        ],
        "NuRecJobRole": _READER,
        "TransferJobRole": _READER,
        "AlpaSimJobRole": _READER,
        "NuRecAvExecutionRole": [_ECR_TOKEN_STAR],  # the NuRec image pulls
    },
    # -c curate=true: GpuInstanceRole pulls the Curator image cache (pull only)
    "PhysicalAiAutoCurate": {
        "CuratorImageRead": [_ECR_TOKEN_STAR],
    },
    # -c cacheFill=true: CodeBuild is the only writer of cache/hf/ and alpasim-base
    "PhysicalAiAutoCacheFill": {
        "CacheFillRole": [
            _ECR_TOKEN_STAR,
            _SECRETS_KEY,
            _s(
                "AwsSolutions-IAM5",
                "CodeBuild fill role: object read/write limited to cache/* and its fill markers cache-fill/markers/* (no "
                "delete) and two script objects of the artifacts bucket (named through the SSM contract); CodeBuild's own log "
                "group and report groups of this project.",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautoartifactsbucket[0-9A-F]+Parameter>"
                        r"\/(cache|cache-fill\/markers)\/\*$"
                    ),
                    _re(
                        r"^Resource::arn:<AWS::Partition>:(codebuild|logs):[a-z0-9-]+:\d{12}:"
                        r"(report-group\/<CacheFill[0-9A-F]{8}>-\*|log-group:\/aws\/codebuild\/<CacheFill[0-9A-F]{8}>:\*)$"
                    ),
                ],
            ),
        ],
    },
    # The data-lake fill's role names exact keys; only the push's registry-level token needs '*'
    # (docs/design/cache-fill.md D14)
    "PhysicalAiAutoLakeCacheFill": {
        "LakeCacheFillRole": [_ECR_TOKEN_STAR],
        "LakeHfToken": [_HF_TOKEN_ROTATION],
    },
    # -c orchestration=true
    "PhysicalAiAutoOrchestration": {
        # Their first state derives the run IDs of a start without them (handler.py derive)
        "LoopStateMachine": _BATCH_SM + _DERIVE_INVOKE,
        "TransferStateMachine": _BATCH_SM + _DERIVE_INVOKE,
        # The per-stage state machines (backend choice)
        "Stage": _BATCH_SM
        + [
            _s(
                "AwsSolutions-IAM5",
                "LambdaInvoke on the EC2 runner function and its versions (<function>:*), generated by CDK; one function only.",
                [_LAMBDA_VERSIONS],
            )
        ],
        "ImproveLoopStateMachine": [
            _SFN_LOGS_STAR,
            _s(
                "AwsSolutions-IAM5",
                "StartExecution.sync:2 of the stage machines: DescribeExecution / StopExecution on their executions "
                "(execution:<stage machine name>:*, generated by CDK); execution names exist only at run time.",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:states:[a-z0-9-]+:\d{12}:execution:.*Stage[A-Za-z]+StateMachine"
                        r"[0-9A-F]{8}.*\*$"
                    )
                ],
            ),
            _s(
                "AwsSolutions-IAM5",
                "ValidateImprove: LambdaInvoke on the EC2 runner function and its versions (<function>:*), generated by CDK; "
                "one function only (action validate_improve checks every child's input before any GPU starts).",
                [_LAMBDA_VERSIONS],
            ),
        ],
        # pai-auto-alpasim-library
        "LibraryStateMachine": [
            _BATCH_SM_STAR,
            _s(
                "AwsSolutions-IAM5",
                "StartExecution.sync:2 of pai-auto-stage-alpasim: DescribeExecution / StopExecution on its executions "
                "(execution:<stage machine name>:*, generated by CDK); execution names exist only at run time.",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:states:[a-z0-9-]+:\d{12}:execution:.*StageAlpasimStateMachine"
                        r"[0-9A-F]{8}.*\*$"
                    )
                ],
            ),
            _s(
                "AwsSolutions-IAM5",
                "Expand and CanaryCheck: LambdaInvoke on the EC2 runner function and its versions (<function>:*), "
                "generated by CDK; one function only.",
                [_LAMBDA_VERSIONS],
            ),
            _s(
                "AwsSolutions-IAM5",
                "SubmitJob on the Report job's one job definition (every revision, name:*) and its one queue; "
                "TerminateJob on job/* because job IDs exist only at run time (used when an execution is stopped).",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:batch:[a-z0-9-]+:\d{12}:job-definition\/"
                        r"pai-auto-alpasim-library-report:\*$"
                    ),
                    _re(r"^Resource::arn:<AWS::Partition>:batch:[a-z0-9-]+:\d{12}:job\/\*$"),
                ],
            ),
        ],
        # Library/ReportJobRole: the common suppressions cover the rest
        "Library": [_STATUS_KEY],
        # The scheduled Outer loop (-c flywheelSchedule=true)
        "OuterStateMachine": [
            _BATCH_SM_STAR,
            _s(
                "AwsSolutions-IAM5",
                "StartExecution.sync:2 of pai-auto-alpasim-library: DescribeExecution / StopExecution on its executions "
                "(execution:<library machine name>*, generated by CDK); execution names exist only at run time.",
                [
                    _re(
                        r'^Resource::arn:(aws|<AWS::Partition>):states:[a-z0-9-]+:\d{12}:execution:\{"Fn::Select":\[6,'
                        r'\{"Fn::Split":\[":",\{"Ref":"LibraryStateMachine[0-9A-F]{8}"\}\]\}\]\}\*$'
                    )
                ],
            ),
            _s(
                "AwsSolutions-IAM5",
                "ReadPlan: GetObject on state/flywheel-outer/* (the plan that its own job wrote, named by the execution's "
                "UUID); SubmitJob on the Outer loop job's one job definition (every revision, name:*); TerminateJob on "
                "job/* because job IDs exist only at run time (used when an execution is stopped).",
                [
                    _re(
                        r"^Resource::arn:(aws|<AWS::Partition>):s3:::<SsmParameterValuepaiautoartifactsbucket[0-9A-F]+"
                        r"Parameter>\/state\/flywheel-outer\/\*$"
                    ),
                    _re(
                        r"^Resource::arn:(aws|<AWS::Partition>):batch:[a-z0-9-]+:\d{12}:job-definition\/"
                        r"pai-auto-flywheel-outer:\*$"
                    ),
                    _re(r"^Resource::arn:(aws|<AWS::Partition>):batch:[a-z0-9-]+:\d{12}:job\/\*$"),
                ],
            ),
        ],
        # Outer/JobRole: the common suppressions cover its runs/ reads and run folder writes.
        "Outer": [
            _STATUS_KEY,
            _s(
                "AwsSolutions-IAM5",
                "The Outer loop's job: GetObject and the listing of registry/* (read only: the approved Policy; only the "
                "operator writes it), Get / Put of its plan state/flywheel-outer/* (If-None-Match), and GetObject / "
                "PutObject / PutObjectTagging on catalog/runs/* (write-once: DenyRegisterOverwrite) and "
                "catalog/pipelines/* of the catalogue for the runs that it allocates (conditional writes of "
                "scripts/run_catalog.py); no delete.",
                [
                    _re(
                        r"^Resource::arn:(aws|<AWS::Partition>):s3:::<SsmParameterValuepaiautoartifactsbucket[0-9A-F]+"
                        r"Parameter>\/(registry|state\/flywheel-outer)\/\*$"
                    ),
                    _re(r"^Resource::arn:(aws|<AWS::Partition>):s3:::[^/]+\/catalog\/(runs|pipelines)\/\*$"),
                ],
            ),
        ],
        # The Lambda of the EC2 backend. tests/test_iam_least_privilege.py pins it.
        "Ec2Runner": [
            _star(
                "Resource '*' only for ec2:DescribeInstances / DescribeSubnets / DescribeInstanceTypeOfferings / "
                "DescribeCapacityReservations (no resource-level permissions)"
            ),
            _s(
                "AwsSolutions-IAM5",
                "RunInstances on instance / volume / network-interface / spot-instances-request / subnet / image wildcards, "
                "each conditioned on the runner launch templates (ec2:LaunchTemplate), the instance-type allowlist, the "
                "contract's private subnets (ec2:SubnetID) or Amazon-owned images, except the Spot request, which has no "
                "ec2:LaunchTemplate key and is allowed only in a call whose instance passes those conditions; "
                "RunInstances on capacity-reservation/* of this account only with aws:ResourceTag/Project of this "
                "deployment (a reservation that the operator tagged for it); CreateTags only on RunInstances; "
                "TerminateInstances on instance/* only with the Project and SfnExecution tags (instances this Lambda "
                "launched).",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:ec2:[a-z0-9-]+:(\d{12})?:(instance|volume|network-interface|"
                        r"spot-instances-request|subnet|image|capacity-reservation)\/\*$"
                    )
                ],
            ),
            _s(
                "AwsSolutions-IAM5",
                "Run manifests and inputs: GetObject on the artifacts bucket runs/*, clips/*, datasets/*, ncore/*, models/alpasim/*, "
                "code/scripts/transfer_presets/* and code/scripts/cosmos3_presets/* (read only; Validate checks the inputs exist before a "
                "GPU starts); the Flywheel registry registry/* (read only: the state of a HARNESS candidate); the concurrency slots state/orchestration/runner-slots/* (Get / Put / Delete, conditional writes); with "
                "-c orchestrationHyperPod=true PutObject on state/hyperpod/inbox/* and state/hyperpod/cancel/* only, and GetObject on the "
                "failure markers state/hyperpod/rejected/* and state/hyperpod/failed/* and on the job records state/hyperpod/jobs/*.",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautoartifactsbucket[0-9A-F]+Parameter>"
                        r"\/(runs|clips|datasets|ncore|models\/alpasim|state\/hyperpod\/inbox|state\/hyperpod\/cancel|state\/hyperpod\/rejected|state\/hyperpod\/failed|"
                        r"state\/hyperpod\/jobs|code\/scripts\/transfer_presets|"
                        r"code\/scripts\/cosmos3_presets|registry|"
                        r"state\/orchestration\/runner-slots)\/\*$"
                    )
                ],
            ),
            # Ec2RunnerCatalogPolicy
            _s(
                "AwsSolutions-IAM5",
                "The run records of the IDs that it derives for a start without them, in the catalogue of the home "
                "region: GetObject / PutObject / PutObjectTagging on catalog/runs/* (write-once: DenyRegisterOverwrite), "
                "catalog/status/* and catalog/pipelines/* (conditional writes of scripts/run_catalog.py); no delete. "
                "Decrypt / GenerateDataKey on key/* of that region only where kms:ResourceAliases has "
                "alias/pai-auto-datalake, and only through S3 of that region (kms:ViaService).",
                [
                    _re(r"^Resource::arn:<AWS::Partition>:s3:::[^/]+\/catalog\/(runs|status|pipelines)\/\*$"),
                    _re(r"^Resource::arn:<AWS::Partition>:kms:[a-z0-9-]+:(\d{12}|<AWS::AccountId>):key\/\*$"),
                ],
            ),
        ],
    },
    "PhysicalAiAutoHyperPod": {
        "ClusterLogs": _SERVICE_LOGS,
        "ClusterExecRole": [
            _s(
                "AwsSolutions-IAM4",
                "AmazonSageMakerClusterInstanceRolePolicy is required for HyperPod cluster nodes.",
                [MANAGED + "AmazonSageMakerClusterInstanceRolePolicy"],
            ),
            _s(
                "AwsSolutions-IAM5",
                "The Step Functions queue prefixes state/hyperpod/inbox|cancel|submitted|cancelled|rejected|failed/* "
                "(sfn_inbox.sh moves requests: Put on all, DeleteObject on inbox / cancel / submitted only, no "
                "DeleteObjectVersion) and the job records state/hyperpod/jobs/* (Get / Put). The run folder writes and "
                "GPU reads are covered by the common suppression.",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautoartifactsbucket[0-9A-F]+Parameter>\/state\/hyperpod\/(inbox|cancel|submitted|cancelled|rejected|"
                        r"failed|jobs)\/\*$"
                    )
                ],
            ),
            _STATUS_KEY,
            _SECRETS_KEY,
            _s(
                "AwsSolutions-IAM5",
                "-c hyperpodLake=true / -c hyperpodLakeBucket=: Stage 3 (sbatch_curator.sh) reads the data lake "
                "pipeline/ingest/* clips/* catalog/drives/* (the fence) runs/caption/* runs/stage=caption/* and writes "
                "clips/*.captions.json and runs/stage=caption/* "
                "(PutObject and PutObjectTagging: the class tag goes with each PUT; same scope as CaptionJobRole; no "
                "delete; KMS only via S3), the class tag of clips/*.mp4 "
                "(GetObjectTagging: a caption takes its clip's class), and the register record of the run ID "
                "that it derives in catalog/runs/* (write-once: DenyRegisterOverwrite).",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::(<SsmParameterValuepaiautodatalakebucket"
                        r"[0-9A-F]+Parameter>|[a-z0-9.-]+)\/(pipeline\/ingest\/\*|clips\/\*|runs\/caption\/\*|runs\/stage=caption\/\*|"
                        r"clips\/\*\.captions\.json|clips\/\*\.mp4|catalog\/(runs|drives)\/\*)$"
                    )
                ],
            ),
        ],
    },
    # The scenario preview job (-c scenario=true)
    "PhysicalAiAutoScenario": {
        "ScenarioJobRole": [
            _STATUS_KEY,
            _s(
                "AwsSolutions-IAM5",
                "The scenario preview job reads the compiled scenarios datasets/scenarios/* and the OpenDRIVE maps "
                "datasets/*.xodr of the artifacts bucket (GetObject only; a scenario's name and a map's path exist only "
                "at run time); its runs/ reads and writes are its own stage's and the NuRec runs'. "
                "tests/test_scenario_stack.py pins the statements.",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautoartifactsbucket[0-9A-F]+"
                        r"Parameter>\/(datasets\/scenarios\/\*|datasets\/\*\.xodr)$"
                    )
                ],
            ),
        ],
        # The execution role pulls from ScenarioImageCache
        "ScenarioContainer": [_ECR_TOKEN_STAR],
    },
    # -c tracking=true
    "PhysicalAiAutoTracking": {
        "TrackingAppRole": [
            _s(
                "AwsSolutions-IAM5",
                "The MLflow App's artefact store: GetObject / PutObject on the artifacts bucket's mlflow/* only (named through the "
                "SSM contract), never widened: the App reads a model version's source with this role.",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautoartifactsbucket[0-9A-F]+"
                        r"Parameter>\/mlflow\/\*$"
                    )
                ],
            )
        ],
    },
    "PhysicalAiAutoIngest": {
        "Custom::CDKBucketDeployment": BUCKET_DEPLOYMENT,
        # The pai-auto-caption machine (autoCaption, on by default)
        "CaptionStateMachine": _LAKE_BATCH_SM,
        "CaptionHostRole": [
            _s(
                "AwsSolutions-IAM4",
                "AmazonEC2ContainerServiceforEC2Role is required for the Batch ECS container instances.",
                [MANAGED + "service-role/AmazonEC2ContainerServiceforEC2Role"],
            )
        ],
        "CaptionJobRole": [
            _s(
                "AwsSolutions-IAM5",
                "Caption job: writes only clips/*.captions.json (beside each clip) and its own runs/stage=caption/* folders "
                "(no delete); reads pipeline/ingest/* and clips/* (common suppression), the tar of the word lists of the "
                "text guardrail at its exact model key (models/…/blocklist.tar, no wildcard), the class tag of "
                "clips/*.mp4 "
                "(GetObjectTagging: a caption takes its clip's class) and the drive records "
                "catalog/drives/* (the fence); reads and writes the register record of the run ID that it derives from its "
                "event in catalog/runs/* (write-once: DenyRegisterOverwrite).",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautodatalakebucket[0-9A-F]+Parameter>\/(clips\/\*\.captions\.json|clips\/\*\.mp4|runs\/stage=caption\/\*|catalog\/(runs|drives)\/\*)$"
                    )
                ],
            ),
            _RUNNER_STAR,
        ],
        # The execution role pulls from CaptionImageCache
        "CaptionContainer": [_ECR_TOKEN_STAR],
        # -c anonymise=true: GPU Batch face and licence-plate anonymisation of validated/*.mp4.qc.json
        # The pai-auto-anonymise machine: a camera's QC pass starts it
        "AnonymiseStateMachine": _LAKE_BATCH_SM,
        "AnonymiseHostRole": [
            _s(
                "AwsSolutions-IAM4",
                "AmazonEC2ContainerServiceforEC2Role is required for the Batch ECS container instances.",
                [MANAGED + "service-role/AmazonEC2ContainerServiceforEC2Role"],
            )
        ],
        "AnonymiseJobRole": [
            _ingest_job(
                "Anonymise job",
                r"validated\/\*\.mp4\.qc\.json|raw\/\*\.mp4|extracted\/\*\/cameras\/\*\.mp4|runs\/stage=anonymise\/\*",
                "reads the camera manifests validated/*.mp4.qc.json and the videos that they name (raw/*.mp4, and with "
                "-c recordings=true extracted/*/cameras/*.mp4), and reads and writes only its runs/stage=anonymise/* "
                "folder",
            ),
            _s(
                "AwsSolutions-IAM5",
                "Anonymise job: the models and self-test images that the operator uploads under "
                "models/anonymise/* (read only, sha256-checked before use).",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautodatalakebucket[0-9A-F]+Parameter>\/models\/anonymise\/\*$"
                    )
                ],
            ),
            _s(
                "AwsSolutions-IAM5",
                "Anonymise job: GetObject only on the source records catalog/sources/*, whose "
                "private_places gives the class of a video (one record per source; no list, no write).",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautodatalakebucket[0-9A-F]+Parameter>\/catalog\/sources\/\*$"
                    )
                ],
            ),
            _RUNNER_STAR,
        ],
        "QcJobRole": [
            _ingest_job(
                "QC job",
                r"raw\/\*\.mp4|(validated|quarantine)\/\*\.mp4\.qc\.json",
                "reads raw/*.mp4 and writes only its validated/ or quarantine/*.mp4.qc.json",
            )
        ],
        # -c recordings=true
        "ProbeJobRole": [
            _ingest_job(
                "Probe job",
                r"raw\/\*\.(mcap|bag|db3)|(validated|quarantine)\/\*\.(mcap|bag|db3)\.qc\.json",
                "reads raw/*.{mcap,bag,db3} and writes only their validated/ or quarantine/*.qc.json verdicts",
            )
        ],
        "RecordingJobRole": [
            _ingest_job(
                "Recording job",
                r"raw\/\*|private\/drives\/\*|runs\/stage=extract\/\*|extracted\/\*|validated\/\*\.mp4\.qc\.json",
                "reads raw/* and the private drive records, and writes only extracted/* (each run in its own run_id= folder), "
                "its runs/stage=extract/* folder, the private record's start and end (If-Match) and the camera manifests "
                "validated/*.mp4.qc.json that start split",
            )
        ],
        "NcoreJobRole": [
            _ingest_job(
                "NCore job (`data ncore`)",
                r"extracted\/\*|ncore\/\*|runs\/stage=ncore\/\*",
                "reads the extraction runs extracted/* by key (with -c anonymise=true DenyCameraReads denies it their camera "
                "videos and it reads anonymised/* of the data lake instead) and writes only ncore/* (each run in its own "
                "run_id= folder) and its runs/stage=ncore/* folder",
            ),
            _s(
                "AwsSolutions-IAM5",
                "NCore job: with -c anonymise=true the blurred camera videos anonymised/* of the "
                "data lake (read only).",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautodatalakebucket[0-9A-F]+Parameter>\/anonymised\/\*$"
                    )
                ],
            ),
        ],
        # pai data ncore-export
        "NcoreExportJobRole": [
            _ingest_job(
                "NCore export job (`data ncore-export`)",
                r"ncore\/\*|runs\/stage=ncore-export\/\*",
                "reads only the NCore runs ncore/* and reads and writes its runs/stage=ncore-export/* folder",
            ),
            _s(
                "AwsSolutions-IAM5",
                "NCore export job: writes only ncore/* of the artifacts bucket of each GPU Region (PutObject and the abort "
                "of its multipart upload; no delete; its one read there is the samples job's below), and that Region's "
                "key/* only through S3 of that Region "
                "and only for that bucket (kms:EncryptionContext:aws:s3:arn: the artifacts buckets have a Bucket Key; "
                "ArtifactsKey has no alias).",
                [
                    _re(r"^Resource::arn:<AWS::Partition>:s3:::[^/]+\/ncore\/\*$"),
                    _re(r"^Resource::arn:<AWS::Partition>:kms:[^:]+:[^:]+:key\/\*$"),
                ],
            ),
            _s(
                "AwsSolutions-IAM5",
                "The samples job of `data samples --sequence-s3` (the export job's role): GetObject only, no list, on the "
                "NCore store files (*.zarr.itar) of ncore/*/sequence/ and datasets/ and the sequence.sha256 and "
                "checks/checks.json of ncore/ in the artifacts bucket of each GPU Region, with an explicit Deny of the "
                "keys of PhysicalAI-AV data. The folder is the operator's choice at the start, so the keys have "
                "wildcards; the plan reads the folder's meta .json and names the stores to the job "
                "(SAMPLES_SEQUENCE_READS, SAMPLES_PHYSICALAI_AV_DENY).",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::[^/]+\/(ncore\/\*\/sequence\/\*\.zarr\.itar|"
                        r"ncore\/\*\/sequence\/sequence\.sha256|ncore\/\*\/checks\/checks\.json|datasets\/\*\.zarr\.itar)$"
                    ),
                ],
            ),
        ],
        # -c datasetImport=true
        "DatasetImportJobRole": [
            _s(
                "AwsSolutions-IAM5",
                "Dataset import job (`data import`): in the restricted bucket it reads the staged origins "
                "raw/source=*/origin/* and the drives' upload.json, and for an unredacted source's scene it only creates "
                "(If-None-Match, the condition s3:if-none-match) raw/source=*/drive_id=*/*.mp4, its upload.json and "
                "private/drives/* (RestrictedKey only for those object ARNs through S3). In the "
                "data lake it reads the source, licence and erasure records (the source tombstone), the register "
                "catalog/runs/* (no write: the launcher allocated each run) and the drive records catalog/drives/*, which "
                "it creates only with If-None-Match, so it never changes the record of a drive that is there.",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautodatalakerestrictedbucket[0-9A-F]+"
                        r"Parameter>\/(raw\/source=\*\/origin\/\*|raw\/source=\*\/drive_id=\*\/(\*\.mp4|upload\.json)"
                        r"|private\/drives\/\*)$"
                    ),
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautodatalakebucket[0-9A-F]+"
                        r"Parameter>\/catalog\/(drives|runs|sources|licences|erasures)\/\*$"
                    ),
                ],
            ),
            _s(
                "AwsSolutions-IAM5",
                "Dataset import job: writes only ncore/* (--ncore) and maps/* (the maps of the drives) of the artifacts "
                "bucket of each GPU Region (no read, no delete), and that Region's key/* only through S3 of that Region "
                "and only for that bucket (kms:EncryptionContext:aws:s3:arn: the artifacts buckets have a Bucket Key; "
                "ArtifactsKey has no alias).",
                [
                    _re(r"^Resource::arn:<AWS::Partition>:s3:::[^/]+\/(ncore|maps)\/\*$"),
                    _re(r"^Resource::arn:<AWS::Partition>:kms:[^:]+:[^:]+:key\/\*$"),
                ],
            ),
        ],
        # Its execution role reads the HF token (an ECS secret)
        "DatasetImportContainer": [_SECRETS_KEY],
        "SplitJobRole": [
            _ingest_job(
                "Split job",
                r"validated\/\*\.mp4\.qc\.json|raw\/\*\.mp4|extracted\/\*\/cameras\/\*\.mp4",
                "reads only the camera manifests validated/*.mp4.qc.json and the videos that they name (raw/*.mp4, and "
                "with -c recordings=true extracted/*/cameras/*.mp4) and writes nothing; with -c anonymise=true it has no "
                "grant there and reads anonymised/* of the data lake",
            )
        ],
    },
    "PhysicalAiAutoDataLake": {
        # -c replicateClips=true
        "ClipsReplicationRole": [
            _s(
                "AwsSolutions-IAM5",
                "S3 replication role: reads the data lake's clips/* for replication and replicates objects (and tags) "
                "into the artifacts bucket's clips/* only; no ReplicateDelete, delete markers are not replicated.",
                [
                    _re(r"^Resource::arn:<AWS::Partition>:s3:::[a-z0-9.-]+\/clips\/\*$"),
                    _re(r"^Resource::<DataLake[0-9A-F]{8}\.Arn>\/clips\/\*$"),
                ],
            )
        ],
    },
    "PhysicalAiAutoSearch": {
        "Custom::CDKBucketDeployment": BUCKET_DEPLOYMENT,
        "EmbedRole": [
            _star(
                "Resource '*' only for the tag-conditioned ec2:TerminateInstances and the "
                "claim's proof that the previous attempt stopped, ec2:DescribeInstances (no resource-level "
                "permissions)"
            ),
            _s(
                "AwsSolutions-IAM5",
                "EmbedRole (the search instance, run_query.sh) reads pipeline/search/* (its code), the drive "
                "records catalog/drives/* (pai-pii=none: the vehicle and rig of each vector's metadata) and clips/* "
                "(common suppression); it reads and writes its own run folders runs/stage=search-query/ (the end step "
                "reads the run's evidence back; no delete). Its S3 Vectors grant names the one index.",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautodatalakebucket[0-9A-F]+Parameter>"
                        r"\/(pipeline\/search|catalog\/drives)\/\*$"
                    )
                ],
            ),
        ],
        # The pai-auto-embed machine (`search embed` starts it) and its GPU Batch job
        "EmbedStateMachine": _LAKE_BATCH_SM,
        "EmbedHostRole": [
            _s(
                "AwsSolutions-IAM4",
                "AmazonEC2ContainerServiceforEC2Role is required for the Batch ECS container instances.",
                [MANAGED + "service-role/AmazonEC2ContainerServiceforEC2Role"],
            )
        ],
        "EmbedJobRole": [
            _RUNNER_STAR,
            _s(
                "AwsSolutions-IAM5",
                "The embed job reads pipeline/search/* (its code), the drive records catalog/drives/* "
                "(pai-pii=none: the vehicle and rig of each vector's metadata) and clips/* (common suppression); it "
                "reads and writes its own run folders runs/stage=search/ and their status records (no delete). Its S3 "
                "Vectors grant names the one index.",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautodatalakebucket[0-9A-F]+Parameter>"
                        r"\/(pipeline\/search|catalog\/drives)\/\*$"
                    )
                ],
            ),
        ],
        # -c searchTags=true: <camera>.captions.json -> Bedrock -> <camera>.tags.json
        "TagsFnRole": [
            _s(
                "AwsSolutions-IAM4",
                "AWSLambdaVPCAccessExecutionRole: ENI management for the VPC Lambda (ec2:*NetworkInterface*); "
                "no data-plane permissions.",
                [MANAGED + "service-role/AWSLambdaVPCAccessExecutionRole"],
            ),
            _s(
                "AwsSolutions-IAM5",
                "Object grants limited to clips/*.captions.json (read) and clips/*.tags.json (read/write, no "
                "delete) in the data lake; Bedrock InvokeModel on one foundation model in any region only "
                "through the configured cross-region inference profile (bedrock:InferenceProfileArn condition).",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautodatalakebucket[0-9A-F]+Parameter>\/clips\/\*\.(captions|tags)\.json$"
                    ),
                    _re(r"^Resource::arn:<AWS::Partition>:bedrock:\*::foundation-model\/[a-z0-9.:-]+$"),
                ],
            ),
        ],
        "TagsFailed": [
            _s(
                "AwsSolutions-SQS3",
                "This queue is itself the failure destination / DLQ of the tag Lambda and its "
                "EventBridge rule; messages are reprocessed with `search tags`.",
            )
        ],
    },
    # -c searchRuntime=true
    "PhysicalAiAutoSearchRuntime": {
        "RuntimeLogs": _SERVICE_LOGS,
        "SearchRuntimeRole": [
            _star("ecr:GetAuthorizationToken for the image pull (registry-level token, no resource-level permissions)"),
            _s(
                "AwsSolutions-IAM5",
                "AgentCore Runtime execution role: logs only in the runtime's own log groups "
                "/aws/bedrock-agentcore/runtimes/pai_auto_clip_search-* (their streams; DescribeLogGroups on log-group:* "
                "as AWS documents for the role). Its model reads name each pinned file (no wildcard).",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:logs:[a-z0-9-]+:\d{12}:log-group:"
                        r"(\/aws\/bedrock-agentcore\/runtimes\/pai_auto_clip_search-\*(:log-stream:\*)?|\*)$"
                    )
                ],
            ),
        ],
    },
    "PhysicalAiAutoLineage": {
        "Custom::CDKBucketDeployment": BUCKET_DEPLOYMENT,
        "RunnerRole": [
            _TAG_TERMINATE,
            _s(
                "AwsSolutions-IAM5",
                "RunnerRole reads validated/ quarantine/ clips/ runs/ catalog/status/ (the status records that name the runs) and its code pipeline/lineage/* (it only lists "
                "raw/ and anonymised/), and "
                "writes lineage/* only (no delete). The S3 Tables actions are the Iceberg REST catalog's namespace, "
                "table and table-data operations on this stack's table bucket (no bucket or table policy, encryption, "
                "maintenance or bucket delete); neptune-db:* is limited to this stack's Neptune cluster.",
                [
                    "Action::neptune-db:*",
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::<SsmParameterValuepaiautodatalakebucket[0-9A-F]+Parameter>\/(lineage|pipeline\/lineage|catalog\/status)\/\*$"
                    ),
                    "Resource::<LineageTableBucket.TableBucketARN>/*",
                    _re(
                        r"^Resource::arn:<AWS::Partition>:neptune-db:[a-z0-9-]+:\d{12}:<LineageGraph\.ClusterResourceId>\/\*$"
                    ),
                ],
            ),
            _s(
                "AwsSolutions-IAM5",
                "Reads only the run records runs/<stage>/<run-id>/run.json of the artifacts bucket (GetObject; list "
                "conditioned on s3:prefix runs/*; KMS decrypt only via S3).",
                [
                    _re(
                        r"^Resource::arn:<AWS::Partition>:s3:::(<SsmParameterValuepaiautoartifactsbucket[0-9A-F]+"
                        r"Parameter>|[a-z0-9.-]+)\/runs\/\*\/run\.json$"
                    )
                ],
            ),
        ],
        "LineageGraph": [
            _s("AwsSolutions-N2", "Demo graph (-c lineage=true, Neptune Serverless always-on cost): single instance."),
            _s("AwsSolutions-N3", "Demo graph rebuilt from the data lake by the runner; default backup retention."),
        ],
    },
}


def apply_nag(app: cdk.App, stacks: list[cdk.Stack]) -> None:
    for stack in stacks:
        NagSuppressions.add_stack_suppressions(stack, COMMON)
        rules = BY_CONSTRUCT.get(stack.stack_name, {})
        for node in stack.node.find_all():
            if node is stack:
                continue
            for prefix, sups in rules.items():
                # One ID can be a prefix of another ("Name" of "NameRole"): an exact match applies, else only the
                # longest matching prefix.
                if node.node.id == prefix or (
                    node.node.id.startswith(prefix)
                    and not any(node.node.id.startswith(p) and len(p) > len(prefix) for p in rules)
                ):
                    NagSuppressions.add_resource_suppressions(node, sups, apply_to_children=True)
    cdk.Aspects.of(app).add(AwsSolutionsChecks(verbose=True))
