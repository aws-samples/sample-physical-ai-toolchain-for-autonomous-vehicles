"""CDK synth smoke test — instantiates all shared constructs in one stack."""

import aws_cdk as cdk
import aws_cdk.aws_ec2 as ec2
from aws_cdk.assertions import Template

from idp_constructs import GPUCluster, SSMRegistry, Tags


class SmokeStack(cdk.Stack):
    def __init__(self, scope: cdk.App, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        SSMRegistry.publish(self, "/idp/smoke/param", "value")
        SSMRegistry.get(self, "/idp/smoke/param")
        SSMRegistry.secure_path("/idp/credentials/test")

        vpc = ec2.Vpc(self, "VPC")
        GPUCluster(
            self,
            "SmokeGPU",
            instance_types=["g6e.2xlarge"],
            min_capacity=0,
            max_capacity=1,
            use_mixed_instances=False,
            key_name="test-key",
            vpc=vpc,
        )

        Tags.apply(self, module="smoke", stage="test", environment="dev")


def test_synth_all_constructs() -> None:
    """app.synth() completes without error and template contains expected resources."""
    app = cdk.App()
    stack = SmokeStack(
        app,
        "SmokeStack",
        env=cdk.Environment(account="123456789012", region="us-east-2"),
    )
    # Synth must not raise
    app.synth()

    template = Template.from_stack(stack)
    template.resource_count_is("AWS::SSM::Parameter", 1)
    template.resource_count_is("AWS::ECS::Cluster", 1)
    template.resource_count_is("AWS::AutoScaling::AutoScalingGroup", 1)
