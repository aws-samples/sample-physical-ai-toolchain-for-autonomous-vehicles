"""SearchRuntimeStack: an Amazon Bedrock AgentCore Runtime that answers a Stage 4 search in seconds
(-c searchRuntime=true, no standing cost; docs/search-tools.md).

The image has no weights: the container checks each model file against its sha256 in pins.py, and only reads the
search indexes. The only entry is InvokeAgentRuntime with SigV4 (no JWT), from the operator's credentials. The
resource policy denies the commands, shells, user IDs and WebSockets to everyone, administrators too.
"""

import json
from pathlib import Path

from aws_cdk import (
    CfnOutput,
    CfnResource,
    Fn,
    IgnoreMode,
    Stack,
    Token,
    aws_bedrockagentcore as agentcore,
    aws_ec2 as ec2,
    aws_ecr_assets as ecr_assets,
    aws_iam as iam,
)
from constructs import Construct

from stacks import pins, ssm_contract
from stacks.log_groups import ServiceLogGroup
from stacks.network import AGENTCORE_VPC_AZ_IDS, Attach, Shared, vpc as network_vpc
from stacks.search_stack import index_key_statement
from stacks.storage import Store

REPO = Path(__file__).resolve().parent.parent
# A new name replaces the runtime. The runtime ID is <name>-<suffix>, which the log ARNs match.
RUNTIME_NAME = "pai_auto_clip_search"
# Only the files that the Dockerfile copies, so a change to another file makes no new image or snapshot.
IMAGE_FILES = [
    "search_runtime/Dockerfile",
    "search_runtime/server.py",
    "search_runtime/requirements.txt",
    "search_runtime/bert-base-uncased-config.json",
    "search/cosmos_embed.py",
    "search/clip_index.py",
    "search/index_version.py",
    "search/vector_index.py",
    "search/query.py",
    "search_tags/tag_schema.py",
    "search_tags/tag_schema_v2.json",
]
IMAGE_EXCLUDE = [
    "*",
    *(f"!{d}" for d in sorted({f.split("/")[0] for f in IMAGE_FILES})),
    *(f"!{f}" for f in IMAGE_FILES),
]
# pai search query uses one session per call.
IDLE_S, MAX_LIFETIME_S = 300, 3600
# No write. ListVectors serves a filter alone, and with returnMetadata it needs GetVectors too (the ListVectors API
# reference).
VECTOR_READER_ACTIONS = ["s3vectors:QueryVectors", "s3vectors:GetVectors", "s3vectors:ListVectors"]
# The server uses InvokeAgentRuntime only.
DENIED_ACTIONS = [
    f"bedrock-agentcore:{a}"
    for a in (
        "InvokeAgentRuntimeCommand",
        "InvokeAgentRuntimeCommandShell",
        "InvokeAgentRuntimeForUser",
        "InvokeAgentRuntimeWithWebSocketStream",
        "InvokeAgentRuntimeWithWebSocketStreamForUser",
    )
]


def model_prefix() -> str:
    """The Cosmos-Embed1 snapshot in the model cache (the layout of scripts/cache_fill.sh)."""
    return (
        f"cache/hf/hub/models--{pins.EMBED_MODEL_ID.replace('/', '--')}/snapshots/"
        f"{pins.HF_MODELS[pins.EMBED_MODEL_ID]}/"
    )


class SearchRuntimeStack(Stack):
    def __init__(
        self,
        scope: Construct,
        cid: str,
        *,
        subnet_index: int,
        lake: Store,
        model: dict | None = None,
        artifacts: Store,
        network: Attach | Shared,
        tag_extension: str = "{}",
        **kw,
    ) -> None:
        """lake: for its name only. model: the model cache's {"bucket", "key_arn", "region"}, or None for this
        Region's artifacts bucket. tag_extension: search_stack.tag_extension() as JSON, so that the runtime takes the
        search instance's filter and hit fields."""
        super().__init__(scope, cid, **kw)
        vpc = network_vpc(self, network)
        if not Token.is_unresolved(self.region) and self.region not in AGENTCORE_VPC_AZ_IDS:
            raise ValueError(
                f"[stages.search-runtime] enabled = true: {self.region} is not a region with AgentCore Runtime V2 "
                f"and VPC mode ({', '.join(sorted(AGENTCORE_VPC_AZ_IDS))})"
            )
        subnets = vpc.private_subnets
        if not 0 <= subnet_index < len(subnets):
            raise ValueError(
                f"[stages.search-runtime] subnet = {subnet_index}: the VPC has {len(subnets)} private subnets "
                f"(0-{len(subnets) - 1})"
            )
        self.model_from_contract = model is None
        if model is None:
            name, key_arn = artifacts.ref(self)
            model = {"bucket": name, "key_arn": key_arn, "region": self.region}
        # ------------------------------------------------------------------
        # Network
        # ------------------------------------------------------------------
        sg = ec2.SecurityGroup(
            self,
            "SearchRuntimeSg",
            vpc=vpc,
            allow_all_outbound=False,
            description="Search runtime (AgentCore): no ingress, egress 443 only",
        )
        sg.add_egress_rule(ec2.Peer.any_ipv4(), ec2.Port.tcp(443), "HTTPS (ECR, CloudWatch Logs, S3, S3 Vectors)")

        # ------------------------------------------------------------------
        # The image (built at deploy, no weights, no NGC)
        # ------------------------------------------------------------------
        image = ecr_assets.DockerImageAsset(
            self,
            "Image",
            directory=str(REPO / "containers"),
            file="search_runtime/Dockerfile",
            platform=ecr_assets.Platform.LINUX_ARM64,
            exclude=IMAGE_EXCLUDE,
            ignore_mode=IgnoreMode.GLOB,
            build_args={
                "BASE_IMAGE": pins.PYTHON_312_SLIM,
                "BERT_REV": pins.BERT_BASE_UNCASED[1],
                "TAG_EXTENSION": tag_extension,
            },
        )

        # ------------------------------------------------------------------
        # The execution role
        # ------------------------------------------------------------------
        role = iam.Role(
            self,
            "SearchRuntimeRole",
            assumed_by=iam.ServicePrincipal(
                "bedrock-agentcore.amazonaws.com",
                conditions={
                    "StringEquals": {"aws:SourceAccount": self.account},
                    "ArnLike": {
                        "aws:SourceArn": f"arn:{self.partition}:bedrock-agentcore:{self.region}:{self.account}:"
                        f"runtime/{RUNTIME_NAME}-*"
                    },
                },
            ),
            description="Search runtime: pulls its image, writes its logs, reads the Cosmos-Embed1 cache and searches "
            "one S3 Vectors index",
        )
        image.repository.grant_pull(role)
        log_group = (
            f"arn:{self.partition}:logs:{self.region}:{self.account}:log-group:"
            f"/aws/bedrock-agentcore/runtimes/{RUNTIME_NAME}-*"
        )
        role.add_to_policy(
            iam.PolicyStatement(actions=["logs:CreateLogGroup", "logs:DescribeLogStreams"], resources=[log_group])
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["logs:CreateLogStream", "logs:PutLogEvents"], resources=[f"{log_group}:log-stream:*"]
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["logs:DescribeLogGroups"],
                resources=[f"arn:{self.partition}:logs:{self.region}:{self.account}:log-group:*"],
            )
        )
        # The model files only, no list. With the S3 Bucket Key the encryption context is the bucket ARN, so GetObject
        # limits the objects (a list of every file would come near the inline policy size limit).
        bucket_arn = f"arn:{self.partition}:s3:::{model['bucket']}"
        prefix = f"{bucket_arn}/{model_prefix()}"
        role.add_to_policy(
            iam.PolicyStatement(actions=["s3:GetObject"], resources=[prefix + name for name in pins.EMBED_TEXT_FILES])
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["kms:Decrypt"],
                resources=[model["key_arn"]],
                conditions={
                    "StringEquals": {
                        "kms:ViaService": f"s3.{model['region']}.amazonaws.com",
                        "kms:EncryptionContext:aws:s3:arn": bucket_arn,
                    }
                },
            )
        )
        # @secure_recommendation: the declared indexes by ARN, read only, and their key through S3 Vectors only
        role.add_to_policy(
            iam.PolicyStatement(
                actions=VECTOR_READER_ACTIONS,
                resources=Fn.split(",", ssm_contract.read(self, "search", "vector-index-arns")),
            )
        )
        role.add_to_policy(
            index_key_statement(ssm_contract.read(self, "search", "vector-key-arn"), self.region, write=False)
        )
        env = {
            "VECTOR_BUCKET": ssm_contract.read(self, "search", "vector-bucket-name"),
            # A request may name a labelled index of the live index's contract
            "VECTOR_INDEXES": ssm_contract.read(self, "search", "vector-indexes"),
            "VECTOR_REGION": self.region,
            "DATA_LAKE_BUCKET": lake.ref(self)[0],  # to leave out the example drive; no data lake read
            "MODEL_BUCKET": model["bucket"],
            "MODEL_REGION": model["region"],
            "MODEL_PREFIX": model_prefix(),
            "MODEL_FILES": json.dumps(pins.EMBED_TEXT_FILES, separators=(",", ":")),
            "EMBED_MODEL_ID": pins.EMBED_MODEL_ID,
            "EMBED_MODEL_REVISION": pins.HF_MODELS[pins.EMBED_MODEL_ID],
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
        runtime = agentcore.CfnRuntime(
            self,
            "Runtime",
            agent_runtime_name=RUNTIME_NAME,
            description="Stage 4 clip search: Cosmos-Embed1 text tower on CPU, read-only S3 Vectors index, SigV4 only",
            agent_runtime_artifact=agentcore.CfnRuntime.AgentRuntimeArtifactProperty(
                container_configuration=agentcore.CfnRuntime.ContainerConfigurationProperty(
                    container_uri=image.image_uri
                )
            ),
            network_configuration=agentcore.CfnRuntime.NetworkConfigurationProperty(
                network_mode="VPC",
                network_mode_config=agentcore.CfnRuntime.VpcConfigProperty(
                    subnets=[subnets[subnet_index].subnet_id], security_groups=[sg.security_group_id]
                ),
            ),
            protocol_configuration="HTTP",
            role_arn=role.role_arn,
            environment_variables=env,
        )
        # Not in the pinned aws-cdk-lib's CfnRuntime. V2 takes a snapshot at the first healthy /ping (after the model
        # load), and each session starts from it.
        runtime.add_property_override("PlatformVersion", "V2")
        runtime.add_property_override(
            "LifecycleConfiguration", {"IdleRuntimeSessionTimeout": IDLE_S, "MaxLifetime": MAX_LIFETIME_S}
        )
        runtime.node.add_dependency(role)  # the role policy (the ECR pull) comes first
        # @secure_recommendation: an explicit Deny wins over every IAM Allow. A CfnResource: the pinned aws-cdk-lib has
        # no L1. AgentCore needs this runtime's ARN as Resource.
        CfnResource(
            self,
            "RuntimeDenyCommands",
            type="AWS::BedrockAgentCore::ResourcePolicy",
            properties={
                "ResourceArn": runtime.attr_agent_runtime_arn,
                "Policy": Stack.of(self).to_json_string(
                    {
                        "Version": "2012-10-17",
                        "Statement": [
                            {
                                "Sid": "DenyCommandsShellsAndUserDelegation",
                                "Effect": "Deny",
                                "Principal": "*",
                                "Action": DENIED_ACTIONS,
                                "Resource": runtime.attr_agent_runtime_arn,
                            }
                        ],
                    }
                ),
            },
        )

        # AgentCore makes this log group when the V2 snapshot starts the container at the create. RuntimeLogs makes it
        # the stack's (deleted with the stack).
        ServiceLogGroup(
            self,
            "RuntimeLogs",
            log_group_name=f"/aws/bedrock-agentcore/runtimes/{runtime.attr_agent_runtime_id}-DEFAULT",
        )

        CfnOutput(self, "RuntimeArn", value=runtime.attr_agent_runtime_arn)
        ssm_contract.publish_all(
            self,
            "search-runtime",
            {
                "runtime-arn": runtime.attr_agent_runtime_arn,
                "role-arn": role.role_arn,
            },
        )
