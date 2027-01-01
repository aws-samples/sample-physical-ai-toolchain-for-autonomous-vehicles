"""AlpamayoExportStack: the launch template and own role of the Alpamayo (1) export to TensorRT Edge-LLM ONNX.
It runs third-party code (trust_remote_code=True), so it must not write other stages' outputs or the shared cache.
The desktop starts it only through Step Functions: no PassRole on this role (docs/design/alpamayo-export.md D1, D9)."""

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
    ALPAMAYO_EXPORT_WRITE_STAGES,
    grant_cache_client,
    grant_secrets_read,
    grant_status_records,
    run_read_prefixes,
    runs_write_prefixes,
    status_stages,
)
from stacks.launch_template import gpu_launch_template, instance_role, publish_launch_template
from stacks.sfn_runner.stages import ALPAMAYO_EXPORT_TYPES, S3_PREFIX
from stacks.storage import Store

COMPONENT = "alpamayo-export"
# Narrower than GPU_READ_PREFIXES. run.json reads the ETag and VersionId of the stage's own outputs. The operator puts
# ALPAMAYO_CHECKPOINT in datasets/alpamayo/, which GPU jobs cannot write.
ALPAMAYO_EXPORT_READ_PREFIXES = [
    "code/scripts/*",
    *run_read_prefixes("alpamayo-export"),
    f"{S3_PREFIX['ALPAMAYO_CHECKPOINT']}*",
]
# No cache mode: the runner sets PAI_CACHE_MODE=read-only itself.
ALPAMAYO_EXPORT_SSM_PARAMS = ["pai-auto/base/hf-secret-arn", "pai-auto/base/cache-fs-id"]
# The checkpoint copy, the ONNX, the export venv and R1, which downloads here unless a cache fill linked it.
EBS_GB = 500


class AlpamayoExportStack(Stack):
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
        bucket = artifacts.bucket(self)

        role = instance_role(self, "AlpamayoExportInstanceRole")
        for p in ALPAMAYO_EXPORT_READ_PREFIXES:
            bucket.grant_read(role, p)
        for p in runs_write_prefixes(*ALPAMAYO_EXPORT_WRITE_STAGES):
            bucket.grant_put(role, p)  # no delete
        grant_list_versions(bucket, role, runs_write_prefixes(*ALPAMAYO_EXPORT_WRITE_STAGES))  # the end-of-run tags
        grant_status_records(self, role, status_stages(*ALPAMAYO_EXPORT_WRITE_STAGES), catalog, "ec2")
        if cache_fs_id:
            # Read only in every cache mode: the roles of other stages load what the cache holds
            grant_cache_client(self, bucket, role, cache_fs_id, writable=False)
        # the gated PhysicalAI-AV clips of the accuracy check
        grant_secrets_read(self, role, hf_secret.secret_arn, key=hf_secret.encryption_key is not None)
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["ssm:GetParameter"],
                resources=[
                    self.format_arn(service="ssm", resource="parameter", resource_name=n)
                    for n in ALPAMAYO_EXPORT_SSM_PARAMS
                ],
            )
        )
        self.instance_role = role

        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            "set -uo pipefail",
            # The launcher gives the input in its own user data. This one runs nothing and shuts down.
            "echo 'pai-auto-alpamayo-export: run `launch alpamayo-export [--alpamayo-checkpoint ...]` "
            "(UserData not overridden)'",
            "shutdown -h +10",
        )

        lt = gpu_launch_template(
            self,
            "AlpamayoExportLt",
            name="pai-auto-alpamayo-export",
            role=role,
            sg=instance_sg,
            user_data=user_data,
            instance_type=ALPAMAYO_EXPORT_TYPES[0],
            hop_limit=1,  # no containers
            ebs_gb=EBS_GB,
        )

        publish_launch_template(self, COMPONENT, lt)
        CfnOutput(self, "InstanceRoleArn", value=role.role_arn)
        # The PassRole target of Step Functions
        ssm_contract.publish(self, COMPONENT, "instance-role-arn", role.role_arn)
        CfnOutput(
            self,
            "RunExample",
            value="`launch alpamayo-export [--alpamayo-checkpoint s3://.../datasets/alpamayo/"
            '<name>/ [--alpamayo-checkpoint-sha256 <hex>]] [--eval-clips "<uuid> ..." '
            "[--seed N]]`",
        )
