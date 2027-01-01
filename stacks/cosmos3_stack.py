"""Cosmos3Stack (-c cosmos3=true): the launch template and role of the Cosmos 3 GPU stages (scripts/run_cosmos3.sh).
The stages run third-party code on PhysicalAI-AV data, so the role writes only runs/stage=cosmos3/* and reads only
COSMOS3_READ_PREFIXES and the read-only cache (docs/design/cosmos3.md D9)."""

from aws_cdk import (
    Stack,
    CfnOutput,
    aws_ec2 as ec2,
    aws_iam as iam,
    aws_secretsmanager as sm,
)
from constructs import Construct

from stacks import ssm_contract
from stacks.buckets import grant_list_versions
from stacks.base_stack import (
    COSMOS3_WRITE_STAGES,
    grant_cache_client,
    grant_secrets_read,
    grant_status_records,
    run_read_prefixes,
    runs_write_prefixes,
    status_stages,
)
from stacks.launch_template import gpu_launch_template, instance_role, publish_launch_template
from stacks.sfn_runner.stages import COSMOS3_CLIP_PREFIXES
from stacks.storage import Store

COMPONENT = "cosmos3"
# Narrower than GPU_READ_PREFIXES: the cosmos3-wsm clips and maps come from HF. The scenario run folders hold the
# preview that cosmos3-wsm --scenario-run renders, which only the CPU scenario job writes. The operator puts the
# prediction inputs in clips/* and datasets/*, which GPU jobs cannot write.
COSMOS3_READ_PREFIXES = [
    "code/scripts/*",
    *run_read_prefixes("cosmos3", "scenario"),
    *(f"{p}*" for p in COSMOS3_CLIP_PREFIXES),
    "ncore/*",
]  # NCORE_S3 of an NCore run that pai data ncore-export copied in
# Not the cache mode: the runner sets PAI_CACHE_MODE=read-only itself (scripts/cache.sh)
COSMOS3_SSM_PARAMS = ["pai-auto/base/hf-secret-arn", "pai-auto/base/cache-fs-id"]
# The first type of STAGES "cosmos3" and "cosmos3-wsm" (stacks/sfn_runner/stages.py); the launcher gives the type.
# The EBS size is that of transfer-mv.
DEFAULT_INSTANCE_TYPE = "g7e.2xlarge"
EBS_GB = 800


class Cosmos3Stack(Stack):
    def __init__(
        self,
        scope: Construct,
        cid: str,
        *,
        artifacts: Store,
        hf_secret: sm.ISecret,
        instance_sg: ec2.ISecurityGroup,
        cache_fs_id: str | None = None,
        catalog: tuple,
        **kw,
    ) -> None:
        super().__init__(scope, cid, **kw)
        bucket = artifacts.bucket(self)  # PhysicalAiAutoArtifacts, through the SSM contract

        role = instance_role(self, "Cosmos3InstanceRole")
        for p in COSMOS3_READ_PREFIXES:
            bucket.grant_read(role, p)
        for p in runs_write_prefixes(*COSMOS3_WRITE_STAGES):  # runs/stage=cosmos3/* only
            bucket.grant_put(role, p)  # PutObject* / Abort*, no delete
        grant_list_versions(bucket, role, runs_write_prefixes(*COSMOS3_WRITE_STAGES))  # the end-of-run tags
        grant_status_records(self, role, status_stages(*COSMOS3_WRITE_STAGES), catalog, "ec2")
        if cache_fs_id:
            # Read-only: the third-party renderer must not put models, packages or code into the cache that other
            # stages load
            grant_cache_client(self, bucket, role, cache_fs_id, writable=False)
        grant_secrets_read(self, role, hf_secret.secret_arn, key=hf_secret.encryption_key is not None)
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["ssm:GetParameter"],
                resources=[
                    self.format_arn(service="ssm", resource="parameter", resource_name=n) for n in COSMOS3_SSM_PARAMS
                ],
            )
        )
        self.instance_role = role

        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            "set -uo pipefail",
            # The launcher gives the input and MODE; the default runs nothing and shuts down
            "echo 'pai-auto-cosmos3: run `launch cosmos3 --clips ...|--clip-id <uuid>`, `launch cosmos3-wsm --clip-id "
            "<uuid>` or `launch cosmos3-auto --wsm-run <run-id> --captions-s3 ...` (UserData not overridden)'",
            "shutdown -h +10",
        )

        lt = gpu_launch_template(
            self,
            "Cosmos3Lt",
            name="pai-auto-cosmos3",
            role=role,
            sg=instance_sg,
            user_data=user_data,
            instance_type=DEFAULT_INSTANCE_TYPE,
            hop_limit=1,  # no containers
            # the NCore clips, the environments, the models, RDS-HQ and the control videos
            ebs_gb=EBS_GB,
        )

        publish_launch_template(self, COMPONENT, lt)
        CfnOutput(self, "InstanceRoleArn", value=role.role_arn)
        # The PassRole target of Step Functions (PhysicalAiAutoOrchestration)
        ssm_contract.publish(self, COMPONENT, "instance-role-arn", role.role_arn)
        CfnOutput(
            self,
            "RunExample",
            value="`launch cosmos3 --clips s3://...mp4|--clip-id <uuid> [--preset ...]` | "
            "`launch cosmos3-wsm --clip-id <uuid> [--wsm-v3] [--mv-views ...]` | "
            "`launch cosmos3-auto --wsm-run <run-id> --captions-s3 s3://.../datasets/... "
            "[--preset ...] [--lidar-out]`",
        )
