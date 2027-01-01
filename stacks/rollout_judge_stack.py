"""RolloutJudgeStack: the launch template and own role of the rollout judge (-c rolloutJudge=true, no idle cost;
docs/design/flywheel-ops.md D14).

It runs third-party model code on rollouts that can derive from PhysicalAI-AV, so its role reads only its sources'
and its own runs and the cache (read-only), writes only its own runs with no delete, and has no secret and no EC2,
IAM or ECR permission. The desktop can start it only through Step Functions (no PassRole).
"""

from aws_cdk import (
    Stack,
    CfnOutput,
    aws_ec2 as ec2,
    aws_iam as iam,
)
from constructs import Construct

from stacks import ssm_contract
from stacks.buckets import grant_list_versions
from stacks.base_stack import (
    ROLLOUT_JUDGE_WRITE_STAGES,
    grant_cache_client,
    grant_status_records,
    run_read_prefixes,
    runs_write_prefixes,
    status_stages,
)
from stacks.launch_template import gpu_launch_template, instance_role, publish_launch_template
from stacks.sfn_runner.stages import ROLLOUT_JUDGE_TYPES
from stacks.storage import Store

COMPONENT = "rollout-judge"
# The stages that SOURCE_RUN can name
SOURCE_STAGES = ("alpasim", "alpasim-batch", "flywheel-mine", "flywheel-label-sample")
# Its own runs too: a run reuses the rows of an earlier one by key
ROLLOUT_JUDGE_READ_PREFIXES = ["code/scripts/*", *run_read_prefixes(*SOURCE_STAGES, *ROLLOUT_JUDGE_WRITE_STAGES)]
# Not the cache mode: the runner sets PAI_CACHE_MODE=read-only itself
ROLLOUT_JUDGE_SSM_PARAMS = ["pai-auto/base/cache-fs-id"]
# The venv (torch with its CUDA wheels) and the videos of one run
EBS_GB = 200


class RolloutJudgeStack(Stack):
    def __init__(
        self,
        scope: Construct,
        cid: str,
        *,
        artifacts: Store,
        instance_sg: ec2.ISecurityGroup,
        cache_fs_id: str | None = None,
        catalog: tuple,
        **kw,
    ) -> None:
        super().__init__(scope, cid, **kw)
        bucket = artifacts.bucket(self)

        role = instance_role(self, "RolloutJudgeInstanceRole")
        for p in ROLLOUT_JUDGE_READ_PREFIXES:
            bucket.grant_read(role, p)
        for p in runs_write_prefixes(*ROLLOUT_JUDGE_WRITE_STAGES):
            bucket.grant_put(role, p)  # no delete
        grant_list_versions(bucket, role, runs_write_prefixes(*ROLLOUT_JUDGE_WRITE_STAGES))  # the end-of-run tags
        grant_status_records(self, role, status_stages(*ROLLOUT_JUDGE_WRITE_STAGES), catalog, "ec2")
        if cache_fs_id:
            # Read-only: other stages' roles load the models and packages of the shared cache
            grant_cache_client(self, bucket, role, cache_fs_id, writable=False)
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["ssm:GetParameter"],
                resources=[
                    self.format_arn(service="ssm", resource="parameter", resource_name=n)
                    for n in ROLLOUT_JUDGE_SSM_PARAMS
                ],
            )
        )
        self.instance_role = role

        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            "set -uo pipefail",
            # The launcher gives the input in the user data; this default runs nothing
            "echo 'pai-auto-rollout-judge: run `launch rollout-judge --source-run <stage>/<run-id>` "
            "(UserData not overridden)'",
            "shutdown -h +10",
        )

        lt = gpu_launch_template(
            self,
            "RolloutJudgeLt",
            name="pai-auto-rollout-judge",
            role=role,
            sg=instance_sg,
            user_data=user_data,
            instance_type=ROLLOUT_JUDGE_TYPES[0],
            hop_limit=1,  # no containers
            ebs_gb=EBS_GB,
        )

        publish_launch_template(self, COMPONENT, lt)
        CfnOutput(self, "InstanceRoleArn", value=role.role_arn)
        # Step Functions' PassRole target
        ssm_contract.publish(self, COMPONENT, "instance-role-arn", role.role_arn)
        CfnOutput(
            self,
            "RunExample",
            value="`launch rollout-judge --source-run alpasim-batch/<run-id> [--votes 3] "
            "[--milestones auto|always|off] [--order-check] [--no-reuse] "
            "[--max-rollouts N]`",
        )
