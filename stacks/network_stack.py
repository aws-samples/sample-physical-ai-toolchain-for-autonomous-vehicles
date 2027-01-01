"""NetworkStack: the one VPC of a Region (PhysicalAiAutoNetwork): private subnets in every AZ, one NAT gateway, no
inbound. The other stacks import it through the SSM contract, not stack exports (docs/design/network-attach.md).
"""

from aws_cdk import Stack, aws_ec2 as ec2
from constructs import Construct

from stacks import ssm_contract
from stacks.network import Shared


class NetworkStack(Stack):
    def __init__(self, scope: Construct, cid: str, **kw) -> None:
        super().__init__(scope, cid, **kw)

        # @secure_recommendation: private subnets only, no public ingress
        # GPU hosts pull tens of GB from NGC and Hugging Face, so they need NAT egress. The public subnets hold only
        # the NAT gateway; access is through SSM, not SSH (ADR-001).
        self.vpc = ec2.Vpc(
            self,
            "Vpc",
            ip_addresses=ec2.IpAddresses.cidr("10.0.0.0/16"),
            max_azs=6,  # GPU capacity differs per AZ; the launchers try each
            nat_gateways=1,
            subnet_configuration=[
                ec2.SubnetConfiguration(name="public-nat", subnet_type=ec2.SubnetType.PUBLIC, cidr_mask=24),
                ec2.SubnetConfiguration(name="private", subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS, cidr_mask=20),
            ],
        )
        # @secure_recommendation: VPC Flow Logs for network monitoring
        self.vpc.add_flow_log("FlowLog")
        # Keeps the S3 traffic off the NAT (no NAT charges)
        self.vpc.add_gateway_endpoint("S3Endpoint", service=ec2.GatewayVpcEndpointAwsService.S3)

        ssm_contract.publish_all(
            self,
            "network",
            {
                "vpc-id": self.vpc.vpc_id,
                "private-subnet-ids": ",".join(s.subnet_id for s in self.vpc.private_subnets),
            },
        )

    @property
    def shared(self) -> Shared:
        """What the Region's other stacks take to import this VPC."""
        return Shared(azs=tuple(s.availability_zone for s in self.vpc.private_subnets), stack=self)
