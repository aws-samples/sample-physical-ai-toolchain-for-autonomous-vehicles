"""LineageStack: lineage of all 8 stages in S3 Tables, Athena and Neptune Serverless, built by a one-shot runner.
Neptune bills even at 1 NCU, so app.py makes this stack only with -c lineage=true. CloudFormation cannot do the
one-time s3tablescatalog federation per account and Region (docs/deploy-and-run.md).
"""

from pathlib import Path

import aws_cdk as cdk
from aws_cdk import (
    RemovalPolicy,
    Stack,
    aws_athena as athena,
    aws_ec2 as ec2,
    aws_iam as iam,
    aws_neptune as neptune,
    aws_s3_deployment as s3d,
    aws_s3tables as s3tables,
)
from constructs import Construct

from stacks import pins, ssm_contract
from stacks.buckets import lake_clips_read
from stacks.constants import TABLE_BUCKET_NAME
from stacks.cost_tags import PROJECT_TAG
from stacks.launch_template import instance_role
from stacks.log_groups import handler_log_group
from stacks.network import Attach, Shared, vpc as network_vpc
from stacks.storage import Store

REPO = Path(__file__).resolve().parent.parent
# The data lake prefixes that the runner reads (catalog/status/ names the runs of every bucket and Region). It only
# lists raw/ and anonymised/, and reads clips/ through lake_clips_read with the gates' tag condition.
LINEAGE_LAKE_READ = ["validated/*", "quarantine/*", "runs/*", "catalog/status/*", "pipeline/lineage/*"]


# The S3 Tables operations of the runner's Iceberg REST catalog (pyiceberg), from AWS's "Supported Iceberg REST API
# operations" table. getConfig needs GetTableBucket, and tableExists GetTable. No policy, encryption, maintenance or
# bucket delete: the runner shares nothing with another account and does not change the whole bucket.
LINEAGE_S3TABLES_ACTIONS = [
    "s3tables:GetTableBucket",
    "s3tables:ListNamespaces",
    "s3tables:CreateNamespace",
    "s3tables:GetNamespace",
    "s3tables:ListTables",
    "s3tables:CreateTable",
    "s3tables:GetTable",
    "s3tables:DeleteTable",
    "s3tables:GetTableMetadataLocation",
    "s3tables:UpdateTableMetadataLocation",
    "s3tables:GetTableData",
    "s3tables:PutTableData",
]


class LineageStack(Stack):
    def __init__(
        self,
        scope: Construct,
        cid: str,
        *,
        lake: Store,
        runs: dict[str, str] | str | None = None,
        network: Attach | Shared,
        **kw,
    ) -> None:
        """runs: the artifacts bucket of runs/*/run.json: {"bucket", "key_arn", "region"}, "contract" (the same
        Region's SSM contract; app.py adds the dependency on PhysicalAiAutoArtifacts), or None (the data lake only)."""
        super().__init__(scope, cid, **kw)
        vpc = network_vpc(self, network)
        bucket = lake.bucket(self)
        self.runs_from_contract = runs == "contract"
        if runs == "contract":
            runs = {
                "bucket": ssm_contract.read(self, "artifacts", "bucket"),
                "key_arn": ssm_contract.read(self, "artifacts", "key-arn"),
                "region": self.region,
            }

        # ------------------------------------------------------------------
        # S3 Tables: CloudFormation makes the TableBucket only; the runner makes the namespace and tables (data plane).
        # ------------------------------------------------------------------
        table_bucket = s3tables.CfnTableBucket(
            self,
            "LineageTableBucket",
            table_bucket_name=TABLE_BUCKET_NAME.format(
                purpose="lineage", account=cdk.Aws.ACCOUNT_ID, region=cdk.Aws.REGION
            ),
            # @secure_recommendation: S3 Tables always blocks public access to a table bucket (no setting here).
            unreferenced_file_removal=s3tables.CfnTableBucket.UnreferencedFileRemovalProperty(
                status="Enabled", noncurrent_days=1, unreferenced_days=1
            ),
        )
        table_bucket.apply_removal_policy(RemovalPolicy.DESTROY)

        # ------------------------------------------------------------------
        # Amazon Neptune Serverless: the Data Lineage graph.
        # @secure_recommendation: IAM auth required, encrypted storage, private subnets.
        # ------------------------------------------------------------------
        neptune_sg = ec2.SecurityGroup(
            self,
            "NeptuneSg",
            vpc=vpc,
            allow_all_outbound=False,
            description="Neptune lineage graph - 8182 from runner only",
        )
        runner_sg = ec2.SecurityGroup(
            self, "RunnerSg", vpc=vpc, allow_all_outbound=True, description="Lineage builder runner"
        )
        neptune_sg.add_ingress_rule(runner_sg, ec2.Port.tcp(8182), "openCypher/loader from runner")
        # The bulk loader reads S3 from the Neptune instance: without 443, POST /loader never answers (the runner's
        # read times out).
        neptune_sg.add_egress_rule(
            ec2.Peer.any_ipv4(), ec2.Port.tcp(443), "HTTPS: bulk loader reads S3 (lineage/neptune/)"
        )

        subnet_group = neptune.CfnDBSubnetGroup(
            self,
            "NeptuneSubnets",
            db_subnet_group_description="lineage private subnets",
            subnet_ids=vpc.select_subnets(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS).subnet_ids,
        )

        # The bulk loader's S3 read
        loader_role = iam.Role(self, "NeptuneLoaderRole", assumed_by=iam.ServicePrincipal("rds.amazonaws.com"))
        bucket.grant_read(loader_role, "lineage/neptune/*")

        cluster = neptune.CfnDBCluster(
            self,
            "LineageGraph",
            engine_version="1.4.5.0",
            serverless_scaling_configuration=neptune.CfnDBCluster.ServerlessScalingConfigurationProperty(
                min_capacity=1.0, max_capacity=2.5
            ),
            iam_auth_enabled=True,
            storage_encrypted=True,
            deletion_protection=False,  # a demo: a destroy must be possible
            db_subnet_group_name=subnet_group.ref,
            vpc_security_group_ids=[neptune_sg.security_group_id],
            associated_roles=[neptune.CfnDBCluster.DBClusterRoleProperty(role_arn=loader_role.role_arn)],
        )
        cluster.apply_removal_policy(RemovalPolicy.DESTROY)
        instance = neptune.CfnDBInstance(
            self,
            "LineageGraphInstance",
            db_instance_class="db.serverless",
            db_cluster_identifier=cluster.ref,
        )
        instance.apply_removal_policy(RemovalPolicy.DESTROY)

        # ------------------------------------------------------------------
        # Athena: the results go to a KMS-encrypted prefix of the data lake.
        # ------------------------------------------------------------------
        wg_props = athena.CfnWorkGroup.WorkGroupConfigurationProperty(
            enforce_work_group_configuration=True,
            result_configuration=athena.CfnWorkGroup.ResultConfigurationProperty(
                output_location=f"s3://{bucket.bucket_name}/athena-results/",
                encryption_configuration=athena.CfnWorkGroup.EncryptionConfigurationProperty(
                    encryption_option="SSE_KMS", kms_key=bucket.encryption_key.key_arn
                ),
            ),
        )
        workgroup = athena.CfnWorkGroup(
            self,
            "LineageWorkGroup",
            name="pai-auto-lineage",
            recursive_delete_option=True,
            work_group_configuration=wg_props,
        )
        workgroup.apply_removal_policy(RemovalPolicy.DESTROY)

        # ------------------------------------------------------------------
        # The runner, in place of Glue ETL: a launch template only, so no idle cost. build_lineage.py loads
        # stacks/layout.py by path to read the run folders.
        # ------------------------------------------------------------------
        s3d.BucketDeployment(
            self,
            "LineageCode",
            sources=[
                s3d.Source.asset("containers/lineage", exclude=["**/__pycache__", "*.pyc"]),
                s3d.Source.data("layout.py", (REPO / "stacks/layout.py").read_text(encoding="utf-8")),
            ],
            memory_limit=1024,  # as IngestStack's PipelineCode
            destination_bucket=bucket,
            destination_key_prefix="pipeline/lineage/",
            log_group=handler_log_group(self),
        )

        runner_role = instance_role(self, "RunnerRole")
        # Writes only the bulk load's CSV files and the brief.
        for p in LINEAGE_LAKE_READ:
            bucket.grant_read(runner_role, p)
        runner_role.add_to_policy(lake_clips_read(self, bucket.bucket_arn))
        bucket.grant_put(runner_role, "lineage/*")
        # The artifacts bucket's run records only; KMS decrypt only through S3 of its Region
        runs_args = ""
        if runs:
            runs_arn = f"arn:{self.partition}:s3:::{runs['bucket']}"
            runner_role.add_to_policy(
                iam.PolicyStatement(actions=["s3:GetObject"], resources=[f"{runs_arn}/runs/*/run.json"])
            )
            runner_role.add_to_policy(
                iam.PolicyStatement(
                    actions=["s3:ListBucket"],
                    resources=[runs_arn],
                    conditions={"StringLike": {"s3:prefix": ["runs/*"]}},
                )
            )
            runner_role.add_to_policy(
                iam.PolicyStatement(
                    actions=["kms:Decrypt"],
                    resources=[runs["key_arn"]],
                    conditions={"StringEquals": {"kms:ViaService": f"s3.{runs['region']}.amazonaws.com"}},
                )
            )
            runs_args = f"--runs-bucket {runs['bucket']} --runs-region {runs['region']} "
        runner_role.add_to_policy(
            iam.PolicyStatement(
                actions=LINEAGE_S3TABLES_ACTIONS,
                resources=[table_bucket.attr_table_bucket_arn, f"{table_bucket.attr_table_bucket_arn}/*"],
            )
        )
        # Neptune IAM data access, this cluster only
        runner_role.add_to_policy(
            iam.PolicyStatement(
                actions=["neptune-db:*"],
                resources=[
                    self.format_arn(
                        service="neptune-db",
                        resource=cluster.attr_cluster_resource_id,
                        resource_name="*",
                        arn_format=cdk.ArnFormat.SLASH_RESOURCE_NAME,
                    )
                ],
            )
        )
        # Self-terminate. Every stack has the same Project tag, so the Component that bin/lineage.sh sets keeps the
        # runner off the other instances (as SearchStack's EmbedRole).
        runner_role.add_to_policy(
            iam.PolicyStatement(
                actions=["ec2:TerminateInstances"],
                resources=["*"],
                conditions={
                    "StringEquals": {"aws:ResourceTag/Project": PROJECT_TAG, "aws:ResourceTag/Component": "lineage"}
                },
            )
        )

        user_data = ec2.UserData.for_linux()
        user_data.add_commands(
            "exec > >(tee -a /tmp/lineage.log) 2>&1",  # one log for dnf, pip and the builder
            "set -x",
            # Billing guard: a 2-hour hard limit (a normal run terminates itself after a few minutes).
            "echo 'sudo shutdown -h now' | at now + 120 minutes || (sleep 7200 && shutdown -h now) &",
            # Every 30 seconds, copy the log to where pai lineage build and the UI's Lineage page show it
            f"(while sleep 30; do aws s3 cp /tmp/lineage.log s3://{bucket.bucket_name}/lineage/brief/runner.log "
            f"--quiet --region {self.region}; done) & LOGPID=$!",
            "dnf install -y python3.12 python3.12-pip at && systemctl start atd || true",  # AL2023's package, not 3.14
            "python3.12 -m " + pins.pip_install(pins.LINEAGE_PIP),
            f"aws s3 cp s3://{bucket.bucket_name}/pipeline/lineage/build_lineage.py /tmp/",
            f"aws s3 cp s3://{bucket.bucket_name}/pipeline/lineage/layout.py /tmp/",
            "TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token "
            "-H 'X-aws-ec2-metadata-token-ttl-seconds: 300')",
            'IID=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/instance-id)',
            f"export AWS_REGION={self.region}",
            f"python3.12 /tmp/build_lineage.py "
            f"--bucket {bucket.bucket_name} "
            f"--table-bucket-arn {table_bucket.attr_table_bucket_arn} "
            f"--neptune-endpoint {cluster.attr_endpoint} "
            f"--loader-role-arn {loader_role.role_arn} "
            f"{runs_args}",
            "kill $LOGPID",
            f"aws s3 cp /tmp/lineage.log s3://{bucket.bucket_name}/lineage/brief/runner.log",
            f"aws ec2 terminate-instances --region {self.region} --instance-ids $IID",
        )

        ec2.LaunchTemplate(
            self,
            "RunnerLt",
            launch_template_name="pai-auto-lineage-runner",
            instance_type=ec2.InstanceType("t3.large"),
            machine_image=ec2.MachineImage.latest_amazon_linux2023(),
            role=runner_role,
            security_group=runner_sg,
            user_data=user_data,
            require_imdsv2=True,  # @secure_recommendation: IMDSv2 required
            # The guard's shutdown -h must terminate: a stopped instance still bills for EBS.
            instance_initiated_shutdown_behavior=(ec2.InstanceInitiatedShutdownBehavior.TERMINATE),
            block_devices=[
                ec2.BlockDevice(device_name="/dev/xvda", volume=ec2.BlockDeviceVolume.ebs(30, encrypted=True))
            ],
        )

        private_subnet = vpc.select_subnets(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS).subnet_ids[0]

        cdk.CfnOutput(self, "TableBucketArn", value=table_bucket.attr_table_bucket_arn)
        cdk.CfnOutput(self, "NeptuneEndpoint", value=cluster.attr_endpoint)
        cdk.CfnOutput(self, "AthenaWorkGroup", value=workgroup.name)
        ssm_contract.publish_all(
            self,
            "lineage",
            {
                "table-bucket-arn": table_bucket.attr_table_bucket_arn,
                "neptune-endpoint": cluster.attr_endpoint,
                "athena-workgroup": workgroup.name,
            },
        )
        # Version='$Latest': a CloudFormation update of the launch template does not move its default version
        cdk.CfnOutput(
            self,
            "RunnerLaunch",
            value=(
                "aws ec2 run-instances --launch-template "
                "LaunchTemplateName=pai-auto-lineage-runner,Version='$Latest' "
                f"--subnet-id {private_subnet} --count 1"
            ),
        )
