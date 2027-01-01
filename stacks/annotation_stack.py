"""AnnotationStack: the launch template and own role of the auto-label overlay videos (-c annotationRender=true).
A runner, not Lambda: ncore needs torch and about 1 GB per camera, more than Lambda's 15 minutes and /tmp. Its own
role cannot write the outputs of other stages."""

from aws_cdk import (
    CfnOutput,
    Stack,
    aws_ec2 as ec2,
    aws_iam as iam,
    aws_secretsmanager as sm,
)
from constructs import Construct

from stacks import ssm_contract
from stacks.buckets import grant_list_versions
from stacks.base_stack import (
    grant_secrets_read,
    grant_status_records,
    run_read_prefixes,
    runs_write_prefixes,
    status_stages,
)
from stacks.launch_template import gpu_launch_template, instance_role, publish_launch_template
from stacks.storage import Store

# The prefixes that the runner reads: its code, fetch_verified.sh (it installs the pinned uv), the HF token and licence
# check, and its own run folders (run_catalog.py finish reads run.json back). Not all of scripts/, not clips/.
ANNOTATION_READ_PREFIXES = [
    "code/scripts/annotation/*",
    "code/scripts/run_annotation.sh",
    "code/scripts/lineage/*",
    "code/scripts/fetch_verified.sh",
    "code/scripts/hf_token.sh",
    "code/scripts/hf_access.py",
    "code/scripts/hf_gated.json",
    "code/scripts/pins.env",
    "code/scripts/run_paths.sh",
    "code/scripts/layout.py",
    "code/scripts/run_catalog.py",
    "code/scripts/catalog.env",
    *run_read_prefixes("autolabel", "annotation"),
    "datasets/*",
    "ncore/*",
]


class AnnotationStack(Stack):
    def __init__(
        self,
        scope: Construct,
        cid: str,
        *,
        artifacts: Store,
        hf_secret: sm.ISecret,
        instance_sg: ec2.ISecurityGroup,
        catalog: tuple,
        **kw,
    ) -> None:
        super().__init__(scope, cid, **kw)
        bucket = artifacts.bucket(self)

        self.instance_role = instance_role(self, "AnnotationInstanceRole")
        for p in ANNOTATION_READ_PREFIXES:
            bucket.grant_read(self.instance_role, p)
        for p in runs_write_prefixes("annotation"):  # no delete
            bucket.grant_put(self.instance_role, p)
        grant_list_versions(bucket, self.instance_role, runs_write_prefixes("annotation"))  # the end-of-run tags
        grant_status_records(self, self.instance_role, status_stages("annotation"), catalog, "ec2")
        # The camera images of the gated PhysicalAI-AV clips
        grant_secrets_read(self, self.instance_role, hf_secret.secret_arn, key=hf_secret.encryption_key is not None)
        self.instance_role.add_to_policy(
            iam.PolicyStatement(
                actions=["ssm:GetParameter"],
                resources=[
                    self.format_arn(service="ssm", resource="parameter", resource_name="pai-auto/base/hf-secret-arn")
                ],
            )
        )

        # This user data runs nothing and stops: run-gpu.sh and Step Functions give AUTOLABEL_RUN in their own.
        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            "set -uo pipefail",
            "echo 'pai-auto-annotation: run `launch annotation --autolabel-run <run-id>` (user data override)'",
            "shutdown -h +2",
        )
        lt = gpu_launch_template(
            self,
            "AnnotationLt",
            name="pai-auto-annotation",
            role=self.instance_role,
            sg=instance_sg,
            user_data=user_data,
            # The CPU draws and encodes. The smallest GPU type: the DLAMI runs on it,
            # and it is in the instance-type allowlists of the Step Functions EC2 backend and the desktop's launches.
            instance_type="g6.xlarge",
            hop_limit=1,  # no containers
            ebs_gb=150,
        )  # up to 7 camera stores of about 1 GB, + frames + videos

        publish_launch_template(self, "annotation", lt)
        CfnOutput(self, "InstanceRoleArn", value=self.instance_role.role_arn)
        ssm_contract.publish(self, "annotation", "instance-role-arn", self.instance_role.role_arn)
