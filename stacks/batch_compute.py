"""Parts of the GPU AWS Batch compute environments of PhysicalAiAutoGpuBatch and the PhysicalAiAutoIngest captions."""

from aws_cdk import Duration, aws_batch as batch
from constructs import Construct

from stacks import cost_tags

# How long a job waits for capacity in a Spot-only or On-Demand-only queue (the Batch minimum is 600 seconds).
SPOT_CAPACITY_WAIT = Duration.minutes(20)
ONDEMAND_CAPACITY_WAIT = Duration.minutes(30)


def gpu_ce_pair(
    scope: Construct, spot_id: str, od_id: str, stage_tag: str, **cfg
) -> tuple[batch.ManagedEc2EcsComputeEnvironment, batch.ManagedEc2EcsComputeEnvironment]:
    """A GPU Spot CE (SPOT_CAPACITY_OPTIMIZED) and a GPU On-Demand CE. stage_tag: the hosts' cost tag Stage."""
    image = [batch.EcsMachineImage(image_type=batch.EcsMachineImageType.ECS_AL2_NVIDIA)]
    spot = batch.ManagedEc2EcsComputeEnvironment(
        scope,
        spot_id,
        spot=True,
        allocation_strategy=batch.AllocationStrategy.SPOT_CAPACITY_OPTIMIZED,
        images=image,
        **cfg,
    )
    od = batch.ManagedEc2EcsComputeEnvironment(scope, od_id, spot=False, images=image, **cfg)
    for ce in (spot, od):
        # Batch rejects AL2 (ECS_AL2_NVIDIA). The CDK enum has no AL2023 value, so a CFN override sets it.
        ce.node.default_child.add_property_override(
            "ComputeResources.Ec2Configuration.0.ImageType", "ECS_AL2023_NVIDIA"
        )
        cost_tags.batch_hosts(ce, stage_tag)
    return spot, od


def capacity_queue(
    scope: Construct, qid: str, ce: batch.IManagedComputeEnvironment, wait: Duration, name: str | None = None
) -> batch.JobQueue:
    """A queue of one compute environment for a stage machine (stacks/stage_machine.py batch_capacity_chain), which
    moves a job that stays RUNNABLE past wait to the next queue. Batch's cancel on INSUFFICIENT_INSTANCE_CAPACITY is a
    second guard only: Batch does not give that reason when the Spot requests fail."""
    q = batch.JobQueue(
        scope,
        qid,
        job_queue_name=name,
        job_state_time_limit_actions=[
            batch.JobStateTimeLimitAction(
                max_time=wait,
                reason=batch.JobStateTimeLimitActionsReason.INSUFFICIENT_INSTANCE_CAPACITY,
                action=batch.JobStateTimeLimitActionsAction.CANCEL,
                state=batch.JobStateTimeLimitActionsState.RUNNABLE,
            )
        ],
    )
    q.add_compute_environment(ce, 1)
    return q


def fargate_ce(
    scope: Construct, ce_id: str, *, max_vcpus: int, default_vcpus: int, **cfg
) -> batch.FargateComputeEnvironment:
    """A Fargate CE whose maxvCpus is a setting. Batch refuses an in-place change of maxvCpus, and the rollback too, so
    another value gets its own logical ID and CloudFormation replaces the CE. The default keeps ce_id."""
    own = ce_id if max_vcpus == default_vcpus else f"{ce_id}{max_vcpus}"
    return batch.FargateComputeEnvironment(scope, own, maxv_cpus=max_vcpus, **cfg)
