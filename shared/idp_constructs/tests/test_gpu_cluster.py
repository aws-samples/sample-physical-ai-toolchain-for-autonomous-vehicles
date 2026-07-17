"""Unit tests for GPUCluster construct."""

import aws_cdk as cdk
import aws_cdk.aws_autoscaling as autoscaling
import aws_cdk.aws_ec2 as ec2
import aws_cdk.aws_ecs as ecs
from aws_cdk.assertions import Template, Match

from idp_constructs import GPUCluster


def _build(
    *,
    instance_types: list[str] | None = None,
    min_capacity: int = 0,
    max_capacity: int = 2,
    use_mixed_instances: bool = False,
    key_name: str | None = "test-key",
) -> tuple[cdk.Stack, GPUCluster, Template]:
    app = cdk.App()
    stack = cdk.Stack(app, "TestStack")
    vpc = ec2.Vpc(stack, "VPC")
    cluster = GPUCluster(
        stack,
        "GPU",
        instance_types=instance_types or ["g6e.2xlarge"],
        min_capacity=min_capacity,
        max_capacity=max_capacity,
        use_mixed_instances=use_mixed_instances,
        key_name=key_name,
        vpc=vpc,
    )
    template = Template.from_stack(stack)
    return stack, cluster, template


class TestGPUClusterBasic:
    def test_creates_ecs_cluster(self) -> None:
        _, _, template = _build()
        template.resource_count_is("AWS::ECS::Cluster", 1)

    def test_creates_autoscaling_group(self) -> None:
        _, _, template = _build()
        template.resource_count_is("AWS::AutoScaling::AutoScalingGroup", 1)

    def test_min_capacity_zero(self) -> None:
        _, _, template = _build(min_capacity=0)
        template.has_resource_properties("AWS::AutoScaling::AutoScalingGroup", {
            "MinSize": "0",
        })

    def test_max_capacity(self) -> None:
        _, _, template = _build(max_capacity=20)
        template.has_resource_properties("AWS::AutoScaling::AutoScalingGroup", {
            "MaxSize": "20",
        })

    def test_key_name_applied(self) -> None:
        _, _, template = _build(key_name="my-key")
        template.has_resource_properties("AWS::AutoScaling::LaunchConfiguration", {
            "KeyName": "my-key",
        })

    def test_cluster_attribute_exposed(self) -> None:
        _, cluster, _ = _build()
        assert isinstance(cluster.cluster, ecs.Cluster)

    def test_asg_attribute_exposed(self) -> None:
        _, cluster, _ = _build()
        assert isinstance(cluster.auto_scaling_group, autoscaling.AutoScalingGroup)


class TestGPUClusterMixed:
    def test_mixed_creates_launch_template(self) -> None:
        _, _, template = _build(
            instance_types=["g6e.2xlarge", "g6e.4xlarge"],
            use_mixed_instances=True,
        )
        template.resource_count_is("AWS::EC2::LaunchTemplate", 1)

    def test_mixed_has_instances_distribution(self) -> None:
        _, _, template = _build(
            instance_types=["g6e.2xlarge", "g6e.4xlarge"],
            use_mixed_instances=True,
        )
        template.has_resource_properties("AWS::AutoScaling::AutoScalingGroup", {
            "MixedInstancesPolicy": Match.object_like({
                "InstancesDistribution": Match.object_like({
                    "OnDemandAllocationStrategy": "prioritized",
                    "SpotAllocationStrategy": "lowest-price",
                }),
            }),
        })

    def test_mixed_single_iam_role(self) -> None:
        """role= passed to ASG prevents CDK from creating a second default role."""
        _, _, template = _build(
            instance_types=["g6e.2xlarge"],
            use_mixed_instances=True,
        )
        template.resource_count_is("AWS::IAM::Role", 1)

    def test_launch_template_instance_types(self) -> None:
        _, _, template = _build(
            instance_types=["g6e.2xlarge", "g6e.4xlarge"],
            use_mixed_instances=True,
        )
        template.has_resource_properties("AWS::AutoScaling::AutoScalingGroup", {
            "MixedInstancesPolicy": Match.object_like({
                "LaunchTemplate": Match.object_like({
                    "Overrides": [
                        {"InstanceType": "g6e.2xlarge"},
                        {"InstanceType": "g6e.4xlarge"},
                    ],
                }),
            }),
        })

    def test_uses_gpu_ami(self) -> None:
        _, _, template = _build(use_mixed_instances=True)
        # CDK resolves EcsOptimizedImage GPU to an SSM parameter lookup
        params = template.find_parameters("*")
        ssm_gpu_param = any(
            p.get("Default", "").startswith("/aws/service/ecs/optimized-ami/amazon-linux-2/gpu/")
            for p in params.values()
        )
        assert ssm_gpu_param, "Expected SSM parameter for GPU AMI lookup"
