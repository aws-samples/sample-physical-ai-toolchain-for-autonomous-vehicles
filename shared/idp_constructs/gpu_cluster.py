"""Reusable ECS cluster with GPU-capable instances and auto-scaling."""

from typing import Optional

import aws_cdk as cdk
import aws_cdk.aws_autoscaling as autoscaling
import aws_cdk.aws_ec2 as ec2
import aws_cdk.aws_ecs as ecs
import aws_cdk.aws_iam as iam
import constructs


class GPUCluster(constructs.Construct):
    """ECS cluster backed by GPU instances with optional mixed-instance policy.

    Used by NuRec and Transfer for ECS-based GPU workloads.

    Callers are responsible for applying ``Tags.apply`` — this construct
    does NOT auto-tag internally.

    When *use_mixed_instances* is ``True``, a ``MixedInstancesPolicy`` is
    configured with ``on_demand_allocation_strategy='prioritized'`` and
    ``spot_allocation_strategy='lowest-price'``.

    Attrs:
        cluster: The ECS cluster.
        auto_scaling_group: The backing ASG.
    """

    def __init__(
        self,
        scope: constructs.Construct,
        construct_id: str,
        *,
        instance_types: list[str],
        min_capacity: int,
        max_capacity: int,
        use_mixed_instances: bool,
        vpc: ec2.IVpc,
        key_name: Optional[str] = None,
        on_demand_percentage: int = 100,
    ) -> None:
        """Create a GPU-backed ECS cluster.

        Args:
            scope: CDK construct scope.
            construct_id: Construct ID.
            instance_types: EC2 instance type strings, e.g. ``["g6e.2xlarge"]``.
            min_capacity: Minimum ASG size (0 for scale-to-zero).
            max_capacity: Maximum ASG size.
            use_mixed_instances: Use a MixedInstancesPolicy when ``True``.
            vpc: VPC to place the cluster in.
            key_name: EC2 key pair name. ``None`` means no SSH key
                (Session Manager only).
            on_demand_percentage: Percentage of on-demand instances in the ASG
                (0 = 100% spot, 100 = 100% on-demand). Only used when
                *use_mixed_instances* is ``True``. Default: 100.
        """
        super().__init__(scope, construct_id)

        self.cluster: ecs.Cluster = ecs.Cluster(self, "Cluster", vpc=vpc)

        machine_image = ecs.EcsOptimizedImage.amazon_linux2023(
            hardware_type=ecs.AmiHardwareType.GPU,
        )

        ec2_instance_types = [ec2.InstanceType(it) for it in instance_types]

        if use_mixed_instances:
            # ECS capacity provider requires the launch template to expose
            # both user_data and role so it can inject ECS agent config.
            role = iam.Role(
                self,
                "InstanceRole",
                assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
                managed_policies=[
                    iam.ManagedPolicy.from_aws_managed_policy_name(
                        "service-role/AmazonEC2ContainerServiceforEC2Role"
                    ),
                ],
            )

            launch_template = ec2.LaunchTemplate(
                self,
                "LaunchTemplate",
                machine_image=machine_image,
                key_name=key_name,
                instance_type=ec2_instance_types[0],
                # ECS capacity provider requires user data to be exposed
                user_data=ec2.UserData.for_linux(),
                role=role,
                block_devices=[
                    ec2.BlockDevice(
                        device_name="/dev/xvda",
                        volume=ec2.BlockDeviceVolume.ebs(
                            500, volume_type=ec2.EbsDeviceVolumeType.GP3,
                        ),
                    )
                ],
            )

            self.auto_scaling_group: autoscaling.AutoScalingGroup = (
                autoscaling.AutoScalingGroup(
                    self,
                    "ASG",
                    vpc=vpc,
                    min_capacity=min_capacity,
                    max_capacity=max_capacity,
                    mixed_instances_policy=autoscaling.MixedInstancesPolicy(
                        launch_template=launch_template,
                        instances_distribution=autoscaling.InstancesDistribution(
                            on_demand_allocation_strategy=(
                                autoscaling.OnDemandAllocationStrategy.PRIORITIZED
                            ),
                            on_demand_percentage_above_base_capacity=on_demand_percentage,
                            spot_allocation_strategy=(
                                autoscaling.SpotAllocationStrategy.LOWEST_PRICE
                            ),
                        ),
                        launch_template_overrides=[
                            autoscaling.LaunchTemplateOverrides(instance_type=it)
                            for it in ec2_instance_types
                        ],
                    ),
                )
            )
        else:
            self.auto_scaling_group = autoscaling.AutoScalingGroup(
                self,
                "ASG",
                vpc=vpc,
                instance_type=ec2_instance_types[0],
                machine_image=machine_image,
                min_capacity=min_capacity,
                max_capacity=max_capacity,
                key_name=key_name,
            )

        # Wire the ASG as an ECS capacity provider (managed scaling from zero)
        self.capacity_provider = ecs.AsgCapacityProvider(
            self,
            "AsgCapacityProvider",
            auto_scaling_group=self.auto_scaling_group,
            enable_managed_scaling=True,
            target_capacity_percent=100,
            enable_managed_termination_protection=False,
        )
        self.cluster.add_asg_capacity_provider(self.capacity_provider)
