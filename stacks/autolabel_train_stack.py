"""AutolabelTrainStack: the CenterPoint V3 fine-tune of lidar 3D cuboid auto-labelling (OpenPCDet), on its own role.
The repository bundles no weights: the operator puts the initial weights in datasets/autolabel/model/ and must check
their licence (docs/components.md)."""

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
    AUTOLABEL_TRAIN_WRITE_STAGES,
    grant_cache_client,
    grant_secrets_read,
    grant_status_records,
    run_read_prefixes,
    runs_write_prefixes,
    status_stages,
)
from stacks.launch_template import (
    IMDS_REGION,
    INSTANCE_STORE,
    gpu_launch_template,
    instance_role,
    publish_launch_template,
)
from stacks.network import Attach, Shared, vpc as network_vpc
from stacks.sfn_runner.stages import default_guard
from stacks.storage import Store

STAGE = "autolabel-train"
# Narrower than GPU_READ_PREFIXES: no clips/, config/ or runs/ of other stages. Its own run folders hold RESUME_FROM.
TRAIN_READ_PREFIXES = ["code/scripts/*", "datasets/*", *run_read_prefixes(STAGE)]
# The HF token (the gated PhysicalAI-AV) and the S3 Files cache (scripts/cache.sh)
TRAIN_SSM_PARAMS = ["pai-auto/base/hf-secret-arn", "pai-auto/base/cache-fs-id", "pai-auto/base/cache-mode"]
INSTANCE_TYPE = "g6e.8xlarge"  # 1 x L40S 48GB, 256GB RAM, NVMe
EBS_GB = 500  # the root volume (GB)
GUARD_MIN = default_guard(STAGE)  # the billing guard of the default user data


class AutolabelTrainStack(Stack):
    def __init__(
        self,
        scope: Construct,
        cid: str,
        *,
        network: Attach | Shared,
        artifacts: Store,
        hf_secret: sm.ISecret,
        instance_sg: ec2.ISecurityGroup,
        cache_fs_id: str | None = None,
        cache_writable: bool = True,
        catalog: tuple,
        **kw,
    ) -> None:
        super().__init__(scope, cid, **kw)
        vpc = network_vpc(self, network)
        bucket = artifacts.bucket(self)

        role = instance_role(self, "AutolabelTrainInstanceRole")
        for p in TRAIN_READ_PREFIXES:
            bucket.grant_read(role, p)
        for p in runs_write_prefixes(*AUTOLABEL_TRAIN_WRITE_STAGES):
            bucket.grant_put(role, p)  # no delete
        grant_list_versions(bucket, role, runs_write_prefixes(*AUTOLABEL_TRAIN_WRITE_STAGES))  # the end-of-run tags
        grant_status_records(self, role, status_stages(*AUTOLABEL_TRAIN_WRITE_STAGES), catalog, "ec2")
        if cache_fs_id:
            grant_cache_client(self, bucket, role, cache_fs_id, writable=cache_writable)
        grant_secrets_read(self, role, hf_secret.secret_arn, key=hf_secret.encryption_key is not None)
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["ssm:GetParameter"],
                resources=[
                    self.format_arn(service="ssm", resource="parameter", resource_name=n) for n in TRAIN_SSM_PARAMS
                ],
            )
        )
        self.instance_role = role

        # The default user data runs on the default clip and initial weights. run-gpu.sh and Step Functions replace it.
        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            "set -uo pipefail",
            f"shutdown -h +{GUARD_MIN}   # billing guard (the trap of run_autolabel_train.sh stops a normal run)",
            *INSTANCE_STORE,
            *IMDS_REGION,
            f"BUCKET={bucket.bucket_name}",
            "aws s3 cp s3://$BUCKET/code/scripts/run_autolabel_train.sh /opt/run_autolabel_train.sh "
            "|| { echo 'script download failed'; shutdown -h +2; exit 1; }",
            "setsid nohup env BUCKET=$BUCKET AWS_DEFAULT_REGION=$AWS_DEFAULT_REGION HOME=/root "
            "bash /opt/run_autolabel_train.sh > /var/log/autolabel-train.launch.log 2>&1 &",
        )

        lt = gpu_launch_template(
            self,
            "AutolabelTrainLt",
            name="pai-auto-autolabel-train",
            role=role,
            sg=instance_sg,
            user_data=user_data,
            instance_type=INSTANCE_TYPE,
            hop_limit=1,  # no containers
            # the clips (about 1.5 GB each), the converted data, the GT database, torch, CUDA extensions, outputs
            ebs_gb=EBS_GB,
            delete_on_termination=True,
        )

        publish_launch_template(self, STAGE, lt)
        CfnOutput(self, "InstanceRoleArn", value=role.role_arn)
        # The PassRole target of Step Functions and of the desktop launch (-c desktopTrigger=true)
        ssm_contract.publish(self, STAGE, "instance-role-arn", role.role_arn)
        CfnOutput(self, "SubnetIds", value=",".join([s.subnet_id for s in vpc.private_subnets]))
