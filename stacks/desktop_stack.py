"""DesktopStack: the GPU developer desktop (NICE DCV) for AlpaSim manual driving, the NuRec viewer and pipeline work.
No public IP and no inbound rule: DCV (127.0.0.1:8443) is reached through SSM port forwarding (bin/desktop.sh
connect). DCV checks a per-launch token (SECRET_KEYS); with DCV_AUTH=none, IAM ssm:StartSession is the only gate.
"""

import re
from dataclasses import dataclass, field

from aws_cdk import (
    ArnFormat,
    CfnOutput,
    Stack,
    aws_ec2 as ec2,
    aws_iam as iam,
    aws_secretsmanager as sm,
    aws_ssm as ssm,
)
from constructs import Construct

from stacks import solution_adoption_metrics, ssm_contract
from stacks.base_stack import (
    GPU_READ_PREFIXES,
    NUREC_RUN_REPO,
    grant_alpasim_image_cache,
    grant_alpasim_models_read,
    grant_cache_client,
    grant_nurec_images_pull,
    grant_runs_reader,
    grant_scene_maps_read,
    grant_secrets_read,
    run_read_prefixes,
)
from stacks.buckets import deny_list_versions, lake_clips_read, lake_read_condition
from stacks.constants import DESKTOP_ROOT_VOLUME_GB, DESKTOP_ROOT_VOLUME_IOPS, DESKTOP_ROOT_VOLUME_THROUGHPUT
from stacks.datalake_stack import DATALAKE_KEY_ALIAS
from stacks.launch_template import (
    IMDS_REGION,
    gpu_launch_template,
    instance_role,
    pass_runner_roles,
    publish_launch_template,
    runner_launch_statements,
)
from stacks.log_groups import BATCH_DEFAULT_LOG_GROUP, JOB_LOG_GROUPS
from stacks.orchestration_stack import catalog_prefix
from stacks.sfn_runner import stages as gpu_stages
from stacks.storage import Store

# The gp3 root volume: bin/desktop.sh status's monthly estimate uses the same values.
ROOT_VOLUME_GB = DESKTOP_ROOT_VOLUME_GB
ROOT_VOLUME_IOPS = DESKTOP_ROOT_VOLUME_IOPS
ROOT_VOLUME_THROUGHPUT = DESKTOP_ROOT_VOLUME_THROUGHPUT  # MiB/s
# -c desktopVolumeInitRate (MiB/s): the EBS volume initialization rate from the AMI snapshot. Opt-in: it costs extra
# (the default is lazy loading).
VOLUME_INIT_RATE_RANGE = (100, 300)
# The model ARN forms that -c desktopBedrock=true allows
BEDROCK_ARN_RE = (
    r"^arn:aws[a-z-]*:bedrock:[a-z0-9-]*:[0-9]{0,12}:"
    r"(foundation-model|inference-profile|application-inference-profile)/[A-Za-z0-9._:/-]+$"
)
# The per-instance SecureStrings: the DCV token and the ubuntu OS password. The desktop puts them at each launch and
# start, and deletes them at each stop.
SECRET_KEYS = ssm_contract.DESKTOP_SECRET_KEYS
# The repository bundle of pai desktop launch (the desktop only reads it). Not desktop/*: that would let a desktop
# read the others' workspace copies and logs.
REPO_BUNDLE_PREFIX = "desktop/repo-"
# The setup log and the files that the desktop hands to the operator. Outside runs/, so no runner role reads them.
DESKTOP_WRITE_PREFIX = "desktop/logs/"
# The reviewed label sets of pai-fiftyone labels-export
LABELS_WRITE_PREFIX = "runs/desktop/labels/"
# The workspace copy at each stop, which can include an untracked .env: outside runs/, so no runner role reads it.
# ${aws:userid} (<role ID>:<instance-id>) limits the writes to the instance's own prefix. No read or delete: an
# empty file overwrites an older copy, and pai desktop pull drops it.
WORKSPACE_PREFIX = "desktop/workspace/"
WORKSPACE_OWN_PATTERN = WORKSPACE_PREFIX + "${aws:userid}/*"
# The search-query run folders that the FiftyOne search plugin reads
SEARCH_RESULTS_PREFIXES = [p[:-1] for p in run_read_prefixes("search-query")]
DATA_LAKE_CLIPS_PREFIX = "clips/"
# The default types of pai launch transfer / nurec / alpasim / alpagym (TYPES of bin/run-gpu.sh)
TRIGGER_INSTANCE_TYPES = [
    "g6e.4xlarge",
    "g6e.8xlarge",
    "g6e.12xlarge",
    "g6e.24xlarge",
    "g7e.2xlarge",
    "g7e.4xlarge",
    "g7e.8xlarge",
    "g7e.12xlarge",
    "p5.4xlarge",
]
# The runners that the desktop starts, with the "types" of stacks/sfn_runner/stages.py (the one place, also the
# allowlist of Step Functions; the tests compare it with the default TYPES of bin/run-gpu.sh). They are not mixed
# with the list above: each is allowed for its runner's launch template only.
DIRECT_RUNNERS = ("curate", "autolabel", "annotation", "autolabel-train")
RUNNER_INSTANCE_TYPES: dict[str, list[str]] = {st: list(gpu_stages.STAGES[st]["types"]) for st in DIRECT_RUNNERS}
# The runners with a role outside PhysicalAiAutoBase -> the SSM contract key of the role ARN. Their PassRole is a
# separate statement, to EC2 only.
RUNNER_ROLE_CONTRACT: dict[str, tuple[str, str]] = {
    st: gpu_stages.ROLE_CONTRACT[gpu_stages.STAGES[st]["role"]]
    for st in DIRECT_RUNNERS
    if gpu_stages.ROLE_CONTRACT[gpu_stages.STAGES[st]["role"]][0] != "base"
}


# The roles that the desktop can pass to a runner (/pai-auto/base/<key>)
TRIGGER_ROLE_KEYS = ["gpu-instance-role-arn", "alpasim-instance-role-arn"]


@dataclass
class DesktopTrigger:
    """-c desktopTrigger=true: start the GPU runners from the desktop. A start runs with the runner role's permissions.

    runners: the SSM contract components of the runners; app.py adds a dependency on their stacks."""

    runners: list[str]
    instance_types: list[str] = field(default_factory=lambda: list(TRIGGER_INSTANCE_TYPES))
    # -c desktopTriggerTypes is set: this list also replaces the DIRECT_RUNNERS types
    types_overridden: bool = False


class DesktopStack(Stack):
    def __init__(
        self,
        scope: Construct,
        cid: str,
        *,
        artifacts: Store,
        ngc_secret: sm.ISecret,
        hf_secret: sm.ISecret,
        instance_sg: ec2.ISecurityGroup,
        cache_fs_id: str | None = None,
        runs_fs_id: str | None = None,
        cache_writable: bool = True,
        trigger: DesktopTrigger | None = None,
        catalog: tuple | None = None,
        volume_init_rate: int | None = None,
        **kw,
    ) -> None:
        """catalog: (bucket, Region, the key ARN of a brought data lake, else None), where pai-run registers its runs
        with -c desktopTrigger=true."""
        super().__init__(scope, cid, **kw)
        bucket = artifacts.bucket(self)  # through the SSM contract

        # The SSM agent's managed policy is enough for the Session Manager port forwarding too.
        self.role = role = instance_role(self, "DesktopInstanceRole")
        # KMS goes through the bucket grants.
        for p in GPU_READ_PREFIXES + [REPO_BUNDLE_PREFIX + "*"]:
            bucket.grant_read(role, p)
        deny_list_versions(bucket, role)  # it writes no run folder, so it lists no version
        for p in (DESKTOP_WRITE_PREFIX + "*", LABELS_WRITE_PREFIX + "*"):
            bucket.grant_put(role, p)
        # The AlpaSim custom drivers, for the sha256 check of pai launch alpasim --driver-plugin. Only the operator
        # writes them.
        grant_alpasim_models_read(bucket, role)
        grant_scene_maps_read(bucket, role)
        bucket.grant_put(role, WORKSPACE_OWN_PATTERN)
        if cache_fs_id:
            # With -c cacheReadOnly=true scripts/cache.sh keeps the writable caches local.
            grant_cache_client(self, bucket, role, cache_fs_id, writable=cache_writable)
        if runs_fs_id:
            grant_runs_reader(self, bucket, role, runs_fs_id)  # runs/ read-only at /mnt/runs
        # NGC: the NGC base of the CDS images (pai-install cds). HF: the gated NVIDIA scenes and PhysicalAI-AV clips.
        grant_secrets_read(
            self, role, ngc_secret.secret_arn, hf_secret.secret_arn, key=hf_secret.encryption_key is not None
        )
        ssm_contract.grant_namespace_read(self, role)  # a Deny covers the per-instance secrets
        # The per-instance secrets: put (overwrite) and delete only. No read, list or tag.
        role.add_to_policy(
            iam.PolicyStatement(
                sid="OwnDesktopSecrets",
                actions=["ssm:PutParameter", "ssm:DeleteParameter"],
                resources=[
                    self.format_arn(
                        service="ssm",
                        resource="parameter",
                        resource_name=f"{ssm_contract.DESKTOP_SECRET_PATTERN.lstrip('/')}/{k}",
                    )
                    for k in SECRET_KEYS
                ],
            )
        )
        # Pull only: the CodeBuild fill role and the AlpaSim run role in the default writable mode push.
        grant_alpasim_image_cache(self, role, push=False, layer_cache=False)
        # alpasim-drive's renderer (the NuRec run image), pull only. bin/desktop.sh
        # image removes it before an AMI (THIRD_PARTY_LICENSES.md)
        grant_nurec_images_pull(self, role, repos=(NUREC_RUN_REPO,))
        # The NICE DCV licence check on EC2 (an AWS-managed bucket per Region)
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["s3:GetObject"], resources=[f"arn:{self.partition}:s3:::dcv-license.{self.region}/*"]
            )
        )

        self.trigger_policy: iam.ManagedPolicy | None = None
        self._trigger = trigger
        self._catalog_records: iam.PolicyStatement | None = None
        if trigger:
            self.trigger_policy = self._add_trigger_policy(role, instance_sg, trigger)
            if catalog:
                self._add_catalog_policy(role, catalog)

        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            "set -uo pipefail",
            "shutdown -h +720  # worst-case hard limit; idle shutdown and DESKTOP_HOURS are handled by the script",
            *IMDS_REGION,
            f"BUCKET={bucket.bucket_name}",
            "aws s3 cp s3://$BUCKET/code/scripts/desktop_setup.sh /opt/desktop_setup.sh || { shutdown -h +2; exit 1; }",
            # bin/desktop.sh launch replaces this user data (IDLE_MINUTES, DESKTOP_HOURS, DCV_GL, ...).
            f"setsid nohup env BUCKET=$BUCKET SECRET_ARN={ngc_secret.secret_arn} "
            "AWS_DEFAULT_REGION=$AWS_DEFAULT_REGION bash /opt/desktop_setup.sh > /var/log/desktop.launch.log 2>&1 &",
        )

        # The default shutdown behaviour is terminate; only a PERSIST=1 launch of bin/desktop.sh sets stop.
        lt = gpu_launch_template(
            self,
            "DesktopLt",
            name="pai-auto-desktop",
            role=role,
            sg=instance_sg,  # egress only; DCV through SSM port forwarding
            user_data=user_data,
            # RT cores for AlpaSim's NuRec renderer; one GPU is enough for manual driving. The launch selects the type.
            instance_type="g6e.4xlarge",
            hop_limit=2,
            ebs_gb=ROOT_VOLUME_GB,
            iops=ROOT_VOLUME_IOPS,
            throughput=ROOT_VOLUME_THROUGHPUT,
            delete_on_termination=True,
        )
        if volume_init_rate is not None:
            lo, hi = VOLUME_INIT_RATE_RANGE
            if not lo <= volume_init_rate <= hi:
                raise ValueError(f"[tools.desktop] volume_init_rate must be {lo}-{hi} (MiB/s), got {volume_init_rate}")
            # The L2 BlockDeviceVolume.ebs lacks this field.
            lt.node.default_child.add_property_override(
                "LaunchTemplateData.BlockDeviceMappings.0.Ebs.VolumeInitializationRate", volume_init_rate
            )
        publish_launch_template(self, "desktop", lt)

    def _add_trigger_policy(self, role: iam.Role, sg: ec2.ISecurityGroup, trigger: DesktopTrigger) -> iam.ManagedPolicy:
        """Allows only the APIs that bin/run-gpu.sh calls (pai launch transfer / nurec / alpasim / alpagym).
        caption, search-embed, sync-clips, desktop, desktop-image and deploys stay with the operator."""

        def arn(service: str, resource: str, name: str) -> str:
            return self.format_arn(service=service, resource=resource, resource_name=name)

        lt_arns = [
            arn("ec2", "launch-template", ssm_contract.read(self, c, "launch-template-id")) for c in trigger.runners
        ]
        run = runner_launch_statements(
            self,
            lt_arns=lt_arns,
            subnet_ids=ssm_contract.read(self, "base", "private-subnet-ids"),
            sg_id=sg.security_group_id,
        )
        # allow_trigger_runner adds launch templates to these statements
        self._trigger_lt_arns = list(lt_arns)
        self._run_from_lts, self._run_lt_resources = run["RunFromRunnerTemplates"], run["RunTemplateResources"]
        solution_adoption_metrics.tag(self, "desktop-trigger")
        policy = iam.ManagedPolicy(
            self,
            "DesktopTriggerPolicy",
            description="PhysicalAiAutoDesktop [tools.desktop] trigger = true: launch the GPU runner launch templates, "
            "read status",
            roles=[role],
            statements=[
                # The network check before a start (bin/lib/net_check.sh) reads PhysicalAiAutoBase only.
                iam.PolicyStatement(
                    sid="ReadStacks",
                    actions=["cloudformation:DescribeStacks"],
                    resources=[arn("cloudformation", "stack", "PhysicalAiAutoBase/*")],
                ),
                iam.PolicyStatement(  # Describe* cannot be limited per resource
                    sid="DescribeEc2",
                    actions=[
                        "ec2:DescribeInstances",
                        "ec2:DescribeInstanceStatus",
                        "ec2:DescribeSubnets",
                        "ec2:DescribeInstanceTypeOfferings",
                        "ec2:DescribeImages",
                        "ec2:DescribeLaunchTemplates",
                        "ec2:DescribeLaunchTemplateVersions",
                        "ec2:DescribeAvailabilityZones",
                        "ec2:DescribeSpotInstanceRequests",
                    ],
                    resources=["*"],
                ),
                run["RunFromRunnerTemplates"],
                iam.PolicyStatement(
                    sid="RunAllowedInstanceTypes",
                    actions=["ec2:RunInstances"],
                    resources=[arn("ec2", "instance", "*")],
                    conditions={
                        "ArnEquals": {"ec2:LaunchTemplate": lt_arns},
                        "StringEquals": {"ec2:InstanceType": trigger.instance_types},
                    },
                ),
                run["RunTemplateResources"],
                run["RunInGpuVpc"],
                run["RunWithGpuSg"],
                run["RunAmazonImages"],
                run["TagOnLaunch"],
                pass_runner_roles("PassRunnerRoles", [ssm_contract.read(self, "base", k) for k in TRIGGER_ROLE_KEYS]),
                # pai-status (the data lake can be in another Region)
                iam.PolicyStatement(
                    sid="ReadBatch",
                    actions=[
                        "batch:DescribeJobQueues",
                        "batch:ListJobs",
                        "batch:DescribeJobs",
                        "batch:DescribeJobDefinitions",
                        "batch:DescribeComputeEnvironments",
                    ],
                    resources=["*"],
                ),
                # The job logs of pai runs job and the pipeline UI: the ingest group, and the Batch default group of a
                # job definition without a log configuration. No desktop tool reads the PhysicalAiAutoGpuBatch group.
                iam.PolicyStatement(
                    sid="ReadBatchLogs",
                    actions=["logs:GetLogEvents", "logs:FilterLogEvents", "logs:DescribeLogStreams"],
                    resources=[
                        f"arn:{self.partition}:logs:*:{self.account}:log-group:{g}:*"
                        for g in (BATCH_DEFAULT_LOG_GROUP, JOB_LOG_GROUPS["ingest"])
                    ],
                ),
            ],
        )
        # A marker that tells pai-run that the permission exists (not a secret; /pai-auto/* is read-only)
        ssm.StringParameter(
            self,
            "TriggerEnabledParam",
            parameter_name="/pai-auto/desktop-trigger",
            string_value="enabled",
            description="PhysicalAiAutoDesktop was deployed with [tools.desktop] trigger = true",
        )
        CfnOutput(self, "TriggerPolicyArn", value=policy.managed_policy_arn)
        return policy

    def _add_catalog_policy(self, role: iam.Role, catalog: tuple) -> None:
        """pai-run allocates run IDs: it writes their register (write-once) and status records in the home Region's
        catalogue. A managed policy of its own: DesktopTriggerPolicy is near its size limit."""
        bucket, region, key_arn = catalog
        cond: dict = {"StringEquals": {"kms:ViaService": f"s3.{region}.amazonaws.com"}}
        if key_arn is None:
            cond["ForAnyValue:StringEquals"] = {"kms:ResourceAliases": DATALAKE_KEY_ALIAS}
        self._catalog_arn = f"arn:{self.partition}:s3:::{bucket}"
        self._catalog_records = iam.PolicyStatement(
            sid="CatalogRecords",
            actions=["s3:GetObject", "s3:PutObject", "s3:PutObjectTagging"],
            resources=[f"{self._catalog_arn}/{catalog_prefix(t)}*" for t in ("register", "status")],
        )
        iam.ManagedPolicy(
            self,
            "DesktopCatalogPolicy",
            description="PhysicalAiAutoDesktop [tools.desktop] trigger = true: the run records of the runs that "
            "pai-run starts",
            roles=[role],
            statements=[
                self._catalog_records,
                iam.PolicyStatement(
                    sid="CatalogStatusList",
                    actions=["s3:ListBucket"],
                    resources=[self._catalog_arn],
                    conditions={"StringLike": {"s3:prefix": ["catalog/status/*"]}},
                ),
                iam.PolicyStatement(
                    sid="CatalogKey",
                    actions=["kms:Decrypt", "kms:GenerateDataKey"],
                    conditions=cond,
                    resources=[
                        key_arn or self.format_arn(service="kms", region=region, resource="key", resource_name="*")
                    ],
                ),
            ],
        )

    def allow_trigger_runner(self, component: str) -> None:
        """Adds the launch of a DIRECT_RUNNERS runner, with its types for its own launch template only.

        app.py must add the dependency (the deploy reads the launch template ID from the SSM contract). A runner with
        its own role gets the PassRole of that role only. A managed policy has 6,144 characters at most and
        DesktopTriggerPolicy is near it: put statements that grow in separate managed policies."""
        if self.trigger_policy is None or self._trigger is None:
            raise ValueError("allow_trigger_runner needs [tools.desktop] trigger = true")
        if component not in RUNNER_INSTANCE_TYPES:
            raise ValueError(f"no instance types for runner {component!r} (RUNNER_INSTANCE_TYPES)")
        types = self._trigger.instance_types if self._trigger.types_overridden else RUNNER_INSTANCE_TYPES[component]

        def arn(resource: str, name: str) -> str:
            return self.format_arn(service="ec2", resource=resource, resource_name=name)

        lt = arn("launch-template", ssm_contract.read(self, component, "launch-template-id"))
        sid = ssm_contract.pascal(component)
        # The shared statements have no instance types, so they do not widen. The types go in a statement for this
        # launch template only.
        self._trigger_lt_arns.append(lt)
        self._run_from_lts.add_resources(lt)
        self._run_lt_resources.add_condition("ArnEquals", {"ec2:LaunchTemplate": list(self._trigger_lt_arns)})
        types_stmt = iam.PolicyStatement(
            sid=f"Run{sid}InstanceTypes",
            actions=["ec2:RunInstances"],
            resources=[arn("instance", "*")],
            conditions={"ArnEquals": {"ec2:LaunchTemplate": [lt]}, "StringEquals": {"ec2:InstanceType": types}},
        )
        if component in RUNNER_ROLE_CONTRACT:
            iam.ManagedPolicy(
                self,
                f"Desktop{sid}TriggerPolicy",
                description=f"PhysicalAiAutoDesktop [tools.desktop] trigger = true: launch the {component} launch "
                "template with its own role",
                roles=[self.role],
                statements=[
                    types_stmt,
                    pass_runner_roles(f"Pass{sid}Role", [ssm_contract.read(self, *RUNNER_ROLE_CONTRACT[component])]),
                ],
            )
        else:
            self.trigger_policy.add_statements(types_stmt)
        self._trigger.runners.append(component)

    def allow_bedrock(self, model_arns: list[str]) -> None:
        """-c desktopBedrock=true: Claude Code calls Amazon Bedrock, only on model_arns.

        For a cross-Region inference profile, give the profile ARN and the foundation model ARNs of each Region that it
        routes to: Bedrock checks both. pai-install uses the first ARN as ANTHROPIC_MODEL and does not set Claude
        Code's permissions.defaultMode."""
        solution_adoption_metrics.tag(self, "desktop-bedrock")
        if not model_arns:
            raise ValueError(
                '[tools.desktop] bedrock = true needs [tools.desktop] bedrock_models = ["<model or inference-profile '
                'ARN>", …]'
            )
        for a in model_arns:
            if "*" in a or not re.match(BEDROCK_ARN_RE, a):
                raise ValueError(
                    f"[tools.desktop] bedrock_models: not an explicit Bedrock model / inference-profile ARN: {a!r}"
                )
        iam.ManagedPolicy(
            self,
            "DesktopBedrockPolicy",
            description="PhysicalAiAutoDesktop [tools.desktop] bedrock = true: invoke the listed Bedrock models / "
            "inference profiles",
            roles=[self.role],
            statements=[
                iam.PolicyStatement(
                    sid="InvokeListedModels",
                    actions=["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
                    resources=list(model_arns),
                )
            ],
        )
        ssm_contract.publish(self, "desktop", "bedrock-models", ",".join(model_arns))

    def allow_lake_clips(self, lake: tuple[str, str]) -> None:
        """-c dataLakeRead=true: pai-cds sync copies the data lake's clips/ to the host, with the GPU roles' reads only.

        The clips/ overlap with DesktopSearchReadPolicy does no harm. lake = (bucket name, KMS key ARN); app.py adds
        the dependency on PhysicalAiAutoIngest."""
        solution_adoption_metrics.tag(self, "data-lake-read")
        bucket_name, key_arn = lake
        bucket_arn = f"arn:{self.partition}:s3:::{bucket_name}"
        iam.ManagedPolicy(
            self,
            "DesktopLakeClipsPolicy",
            description="PhysicalAiAutoDesktop [storage] data_lake_read = true: read the data lake clips/ (pai-cds "
            "sync, read only)",
            roles=[self.role],
            statements=[
                # tag-conditioned only with -c anonymise or -c piiStrictReads
                lake_clips_read(self, bucket_arn, sid="ReadLakeClips"),
                iam.PolicyStatement(
                    sid="ListLakeClips",
                    actions=["s3:ListBucket"],
                    resources=[bucket_arn],
                    conditions={"StringLike": {"s3:prefix": [f"{DATA_LAKE_CLIPS_PREFIX}*"]}},
                ),
                iam.PolicyStatement(
                    sid="DecryptDataLakeViaS3",
                    actions=["kms:Decrypt"],
                    resources=[key_arn],
                    conditions={"StringEquals": {"kms:ViaService": f"s3.{self.region}.amazonaws.com"}},
                ),
            ],
        )

    def allow_search_results(self, lake: tuple[str, str]) -> None:
        """-c search=true -c dataLakeRead=true: the FiftyOne search plugin reads search results and their clips.

        Read only: a search run needs a PassRole of the embed role, which writes the index, so it stays with the
        operator. lake = (bucket name, KMS key ARN); app.py adds the dependency on PhysicalAiAutoIngest."""
        bucket_name, key_arn = lake
        bucket_arn = f"arn:{self.partition}:s3:::{bucket_name}"
        prefixes = [*SEARCH_RESULTS_PREFIXES, DATA_LAKE_CLIPS_PREFIX]
        cond = lake_read_condition(self)
        iam.ManagedPolicy(
            self,
            "DesktopSearchReadPolicy",
            description="PhysicalAiAutoDesktop [stages.search] enabled = true and [storage] data_lake_read = true: "
            "read pai search query results and the clips they point to (data lake, read only)",
            roles=[self.role],
            statements=[
                # Result prefixes are class none: with a read condition it goes on the clips statement only
                *(
                    [
                        iam.PolicyStatement(
                            sid="ReadSearchResults",
                            actions=["s3:GetObject"],
                            resources=[f"{bucket_arn}/{p}*" for p in SEARCH_RESULTS_PREFIXES],
                        ),
                        lake_clips_read(self, bucket_arn, sid="ReadSearchClips"),
                    ]
                    if cond
                    else [
                        iam.PolicyStatement(
                            sid="ReadSearchResultsAndClips",
                            actions=["s3:GetObject"],
                            resources=[f"{bucket_arn}/{p}*" for p in prefixes],
                        )
                    ]
                ),
                iam.PolicyStatement(
                    sid="ListSearchResultsAndClips",
                    actions=["s3:ListBucket"],
                    resources=[bucket_arn],
                    conditions={"StringLike": {"s3:prefix": [f"{p}*" for p in prefixes]}},
                ),
                iam.PolicyStatement(
                    sid="DecryptDataLakeViaS3",
                    actions=["kms:Decrypt"],
                    resources=[key_arn],
                    conditions={"StringEquals": {"kms:ViaService": f"s3.{self.region}.amazonaws.com"}},
                ),
            ],
        )
        ssm_contract.publish(self, "desktop", "search-results-bucket", bucket_name)

    def allow_state_machines(self, names: list[str]) -> None:
        """Adds StartExecution and reads of the -c orchestration=true state machines (names: their state_machine_name).

        No PassRole: an execution uses the machine's role. The ARNs come from the names, so no deploy order with
        PhysicalAiAutoOrchestration is needed."""
        if self.trigger_policy is None:
            raise ValueError("allow_state_machines needs [tools.desktop] trigger = true")
        if not names:
            return
        # pai-run pipeline run|improve writes the pipeline record after its children's records
        if self._catalog_records is not None:
            self._catalog_records.add_resources(f"{self._catalog_arn}/{catalog_prefix('pipeline')}*")
        # Its own policy (size limit)
        sms = [
            self.format_arn(
                service="states", resource="stateMachine", resource_name=n, arn_format=ArnFormat.COLON_RESOURCE_NAME
            )
            for n in names
        ]
        executions = [
            self.format_arn(
                service="states", resource="execution", resource_name=f"{n}:*", arn_format=ArnFormat.COLON_RESOURCE_NAME
            )
            for n in names
        ]
        iam.ManagedPolicy(
            self,
            "DesktopPipelinePolicy",
            description="PhysicalAiAutoDesktop [tools.desktop] trigger = true and [stages.orchestration] enabled = "
            "true: start and read the PhysicalAiAutoOrchestration executions",
            roles=[self.role],
            statements=[
                iam.PolicyStatement(
                    sid="StartPipelineExecutions",
                    actions=["states:StartExecution", "states:DescribeStateMachine", "states:ListExecutions"],
                    resources=sms,
                ),
                iam.PolicyStatement(
                    sid="ReadPipelineExecutions",
                    actions=["states:DescribeExecution", "states:GetExecutionHistory"],
                    resources=executions,
                ),
            ],
        )
