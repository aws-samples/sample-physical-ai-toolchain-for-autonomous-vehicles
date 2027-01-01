"""GpuBatchStack: Stage 5 (Transfer), Stage 6 (NuRec) and Stage 8 (AlpaSim) on AWS Batch, with no idle cost.
scripts/batch_shim.sh runs the same runners as the EC2 launch templates. The NuRec and AlpaSim jobs start sibling
containers on the host's docker daemon, so the host paths that compose mounts are bind mounts at the same path.
"""

from aws_cdk import (
    Duration,
    Size,
    Stack,
    aws_batch as batch,
    aws_ec2 as ec2,
    aws_ecs as ecs,
    aws_iam as iam,
    aws_secretsmanager as sm,
    CfnOutput,
)
from constructs import Construct

from stacks import pins, ssm_contract
from stacks.base_stack import (
    ALPASIM_JOB_WRITE_STAGES,
    NUREC_JOB_WRITE_STAGES,
    NUREC_REPOS,
    NUREC_RUN_REPO,
    TRANSFER_JOB_WRITE_STAGES,
    grant_alpasim_image_cache,
    grant_data_lake_clips_read,
    grant_gpu_runtime_access,
    grant_nurec_images_pull,
    nurec_image_uri,
    grant_scene_maps_read,
    grant_secrets_read,
    grant_status_records,
    status_stages,
)
from stacks.batch_compute import (
    ONDEMAND_CAPACITY_WAIT,
    SPOT_CAPACITY_WAIT,
    capacity_queue as batch_capacity_queue,
    gpu_ce_pair,
)
from stacks.constants import SCENE_BATCH_TYPES, TRANSFER_BATCH_TYPES
from stacks.launch_template import ROOT_IOPS, ROOT_THROUGHPUT
from stacks.log_groups import job_log_group
from stacks.network import Attach, Shared, vpc as network_vpc
from stacks.sfn_runner import stages as gpu_stages
from stacks.storage import Store


class GpuBatchStack(Stack):
    def __init__(
        self,
        scope: Construct,
        cid: str,
        *,
        network: Attach | Shared,
        artifacts: Store,
        ngc_secret: sm.ISecret,
        hf_secret: sm.ISecret,
        instance_sg: ec2.ISecurityGroup,
        lake: Store | None = None,
        cache_writable: bool = True,
        transfer_types: list[str] | None = None,
        catalog: tuple,
        guards: dict[str, int] | None = None,
        **kw,
    ) -> None:
        """guards: the effective billing guard of each stage (stages.guards; None: the defaults)."""
        super().__init__(scope, cid, **kw)
        guards = gpu_stages.guards({}) if guards is None else guards
        vpc = network_vpc(self, network)
        bucket = artifacts.bucket(self)

        # ------------------------------------------------------------------
        # 500 GB EBS for the NuRec images, checkpoints and USDZ (as the EC2 runners), IMDSv2
        # ------------------------------------------------------------------
        def batch_lt(lid: str, user_data: ec2.UserData | None = None) -> ec2.LaunchTemplate:
            return ec2.LaunchTemplate(
                self,
                lid,
                # @secure_recommendation: IMDSv2 required. Hop limit 2 lets a container reach the host's IMDS, for the
                # diagnostics (the sibling containers use no credentials).
                require_imdsv2=True,
                http_put_response_hop_limit=2,
                user_data=user_data,
                block_devices=[
                    ec2.BlockDevice(
                        device_name="/dev/xvda",
                        # @secure_recommendation: encrypted gp3
                        volume=ec2.BlockDeviceVolume.ebs(
                            500,
                            volume_type=ec2.EbsDeviceVolumeType.GP3,
                            encrypted=True,
                            iops=ROOT_IOPS,
                            throughput=ROOT_THROUGHPUT,
                        ),
                    )
                ],
            )

        lt = batch_lt("GpuBatchLt")
        # The Step Functions CEs pull the images of dependsOn containers up front (the NuRec prefetch): the default
        # pulls them only when the dependency is met. A Batch launch template's user data must be MIME multipart.
        agent_cfg = ec2.UserData.for_linux()
        agent_cfg.add_commands("echo ECS_PULL_DEPENDENT_CONTAINERS_UPFRONT=true >> /etc/ecs/ecs.config")
        mime = ec2.MultipartUserData()
        mime.add_part(ec2.MultipartBody.from_user_data(agent_cfg))
        lt_prefetch = batch_lt("GpuBatchPrefetchLt", mime)

        # The hosts' role, separate from the job roles
        ecs_instance_role = iam.Role(
            self,
            "EcsInstanceRole",
            assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AmazonEC2ContainerServiceforEC2Role"),
                # @secure_recommendation: SSM Session Manager access, no SSH
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSSMManagedInstanceCore"),
            ],
        )
        # The managed policies allow ssm:GetParameter(s) on "*". The host reads no parameters, so a Deny blocks all
        # but the AWS public parameters.
        ssm_contract.deny_parameter_reads(ecs_instance_role, host=True)

        # ------------------------------------------------------------------
        # Spot first, then on-demand. g6e.4xlarge runs both NuRec and AlpaSim (RT cores + 48 GB VRAM).
        # ------------------------------------------------------------------
        # Private subnets with NAT, as the EC2 runners: a host without a public IP in a public subnet cannot register
        # with ECS or SSM.
        common = dict(
            vpc=vpc,
            vpc_subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS),
            security_groups=[instance_sg],
            instance_types=[ec2.InstanceType(t) for t in SCENE_BATCH_TYPES],
            launch_template=lt,
            instance_role=ecs_instance_role,
            maxv_cpus=32,  # = 2 x g6e.4xlarge: one NuRec and one AlpaSim at a time
            minv_cpus=0,  # no standing cost
        )
        # NuRec and AlpaSim share the hosts (cost tag Stage=6-8)
        ce_spot, ce_od = gpu_ce_pair(self, "CeSpot", "CeOnDemand", "6-8", **common)

        # The CLI's queue. Batch moves on from Spot only when Spot has no free maxvCpus, not on a Spot capacity error.
        queue = batch.JobQueue(self, "GpuQueue", job_queue_name="pai-auto-gpu")
        queue.add_compute_environment(ce_spot, 1)
        queue.add_compute_environment(ce_od, 2)

        # The state machine cancels a job that stays RUNNABLE past the limit for lack of capacity, then submits it to
        # the next queue. A job that waits for maxvCpus is not cancelled (stacks/batch_compute.py capacity_queue).
        def capacity_queue(qid: str, name: str, ce: batch.IManagedComputeEnvironment, wait: Duration) -> batch.JobQueue:
            return batch_capacity_queue(self, qid, ce, wait, name=name)

        # Another launch template, so separate CEs
        ce_sf_spot, ce_sf_od = gpu_ce_pair(
            self, "CeSpotPrefetch", "CeOnDemandPrefetch", "6-8", **{**common, "launch_template": lt_prefetch}
        )
        spot_queue = capacity_queue("GpuSpotQueue", "pai-auto-gpu-spot", ce_sf_spot, SPOT_CAPACITY_WAIT)
        od_queue = capacity_queue("GpuOnDemandQueue", "pai-auto-gpu-ondemand", ce_sf_od, ONDEMAND_CAPACITY_WAIT)

        # Transfer: 1-GPU types with 80 GB of VRAM or more, as Cosmos (Transfer 2.5) needs about 65 GB (run_transfer.sh):
        # not the 48 GB L40S. maxv_cpus 16 = 2 x g7e.2xlarge or 1 x p5.4xlarge.
        ce_tr_spot, ce_tr_od = gpu_ce_pair(
            self,
            "CeTransferSpot",
            "CeTransferOnDemand",
            "5",
            **{
                **common,
                "instance_types": [ec2.InstanceType(t) for t in (transfer_types or TRANSFER_BATCH_TYPES)],
                "maxv_cpus": 16,
            },
        )
        tr_spot_queue = capacity_queue("TransferSpotQueue", "pai-auto-transfer-spot", ce_tr_spot, SPOT_CAPACITY_WAIT)
        tr_od_queue = capacity_queue(
            "TransferOnDemandQueue", "pai-auto-transfer-ondemand", ce_tr_od, ONDEMAND_CAPACITY_WAIT
        )

        # ------------------------------------------------------------------
        # The EC2 gpu_instance_role's least privilege as task roles: one per runner, so no runner can write the run
        # folders of another.
        # ------------------------------------------------------------------
        job_role = iam.Role(
            self,
            "NuRecJobRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
        )
        transfer_job_role = iam.Role(
            self,
            "TransferJobRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
        )
        # Only AlpaSim jobs get pull and push on the alpasim-base image cache
        alpasim_job_role = iam.Role(
            self,
            "AlpaSimJobRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
        )
        for r, stages in (
            (job_role, NUREC_JOB_WRITE_STAGES),
            (transfer_job_role, TRANSFER_JOB_WRITE_STAGES),
            (alpasim_job_role, ALPASIM_JOB_WRITE_STAGES),
        ):
            grant_gpu_runtime_access(bucket, r, stages)
            # The status records of the job's runs: a claim reads the earlier job.
            grant_status_records(self, r, status_stages(*stages), catalog, "batch")
        # No reads of the custom drivers (models/alpasim/*): Batch takes no plugins (stages.py BATCH_ENV).
        grant_scene_maps_read(bucket, alpasim_job_role)
        # HF: gated datasets and weights. NGC: AlpaSim only, for the nvcr.io login of run_alpasim.sh (NuRec runs the
        # images of private ECR).
        keyed = hf_secret.encryption_key is not None  # SecretsKey of PhysicalAiAutoBase (-c secretsKey)
        for r in (job_role, transfer_job_role, alpasim_job_role):
            grant_secrets_read(
                self, r, hf_secret.secret_arn, *([ngc_secret.secret_arn] if r is alpasim_job_role else []), key=keyed
            )
            ssm_contract.grant_namespace_read(self, r)
        # With -c cacheReadOnly=true only PhysicalAiAutoCacheFill's CodeBuild project pushes.
        grant_alpasim_image_cache(self, alpasim_job_role, push=cache_writable)
        # AlpaSim's renderer (the NuRec run image), pull only. NuRec jobs pull the images that the prefetch did not.
        grant_nurec_images_pull(self, alpasim_job_role, repos=(NUREC_RUN_REPO,))
        grant_nurec_images_pull(self, job_role)
        # -c dataLakeRead=true: the same clips/ scope as the BaseStack instance roles
        if lake:
            ref = lake.ref(self)
            for r in (job_role, transfer_job_role, alpasim_job_role):
                grant_data_lake_clips_read(self, r, ref)

        # ------------------------------------------------------------------
        # AlpaSim and Transfer: the shim, with RUNNER to select the runner
        # ------------------------------------------------------------------
        job_logs = job_log_group(self, "gpu")
        bootstrap = (
            "export DEBIAN_FRONTEND=noninteractive && "
            "apt-get update -q >/dev/null 2>&1 && "
            "apt-get install -y -q awscli ca-certificates >/dev/null 2>&1 && "
            "aws s3 cp s3://$BUCKET/code/scripts/batch_shim.sh /opt/shim.sh && "
            "bash /opt/shim.sh"
        )

        def make_job_def(
            jid: str,
            runner: str,
            extra_env: dict,
            role: iam.IRole,
            *,
            cpu: int = 14,
            memory_gib: int = 110,
            timeout: Duration = Duration.hours(3),
            docker: bool = True,
        ) -> batch.EcsJobDefinition:
            # docker=False (Transfer): no docker socket, no shared host paths.
            container = batch.EcsEc2ContainerDefinition(
                self,
                f"{jid}Container",
                image=ecs.ContainerImage.from_registry(pins.UBUNTU_2204),  # pinned by digest
                command=["bash", "-c", bootstrap],
                cpu=cpu,  # leaves the ECS reserve of the 16 vCPUs of g6e.4xl
                memory=Size.gibibytes(memory_gib),  # leaves the OS and agent share of the 128 GiB
                gpu=1,
                job_role=role,
                logging=ecs.LogDriver.aws_logs(stream_prefix=jid.lower(), log_group=job_logs),
                environment={
                    "BUCKET": bucket.bucket_name,
                    "RUNNER": runner,
                    "AWS_DEFAULT_REGION": self.region,
                    # Not privileged, so no cache mount: scripts/cache.sh skips efs-utils and the mount wait
                    "CACHE": "0",
                    **({} if docker else {"SHIM_DOCKER": "0"}),
                    **extra_env,
                },
                volumes=[]
                if not docker
                else [
                    # Sibling containers share the host's docker daemon
                    batch.EcsVolume.host(
                        name=f"{jid}DockerSock", host_path="/var/run/docker.sock", container_path="/var/run/docker.sock"
                    ),
                    # The compose volume paths must be the same as on the host
                    batch.EcsVolume.host(name=f"{jid}Home", host_path="/home/ubuntu", container_path="/home/ubuntu"),
                ],
            )
            return batch.EcsJobDefinition(
                self,
                jid,
                job_definition_name=f"pai-auto-{jid.lower()}",
                container=container,
                propagate_tags=True,  # job tags (cost allocation) go to the ECS task
                # Billing guard (the same limit as the EC2 runners)
                timeout=timeout,
                retry_attempts=2,
                retry_strategies=[
                    batch.RetryStrategy.of(batch.Action.RETRY, batch.Reason.SPOT_INSTANCE_RECLAIMED),
                    # Batch retries a failure that matches no condition. A runner's non-zero exit (INCOMPLETE and
                    # others) must not run the whole GPU job again.
                    batch.RetryStrategy.of(batch.Action.EXIT, batch.Reason.custom(on_reason="*")),
                ],
            )

        alpasim_jd = make_job_def(
            "AlpaSimBatch",
            "run_alpasim.sh",
            {"SECRET_ARN": ngc_secret.secret_arn, "UD_GUARD_MIN": str(guards["alpasim"])},
            alpasim_job_role,
            timeout=Duration.minutes(gpu_stages.batch_timeout_min("alpasim", guards)),
        )
        # Stage 5 (Transfer): one GPU, no siblings, sized for g7e.2xlarge (8 vCPU / 64 GiB). The state machines give
        # each job the timeout and budget of its samples; UD_GUARD_MIN (one sample) guards a job without them.
        transfer_jd = make_job_def(
            "TransferBatch",
            "run_transfer.sh",
            {"UD_GUARD_MIN": str(guards["transfer"])},
            transfer_job_role,
            cpu=6,
            memory_gib=56,
            docker=False,
        )

        # ------------------------------------------------------------------
        # NuRec AV (run_nurec.sh): a multi-container job that pulls the NuRec images of private ECR first
        # ------------------------------------------------------------------
        # The ECS agent's role: it pulls the NuRec images only (no secret), separate from the job role.
        exec_role = iam.Role(self, "NuRecAvExecutionRole", assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"))
        grant_nurec_images_pull(self, exec_role)
        job_logs.grant_write(exec_role)
        av_logs = batch.CfnJobDefinition.LogConfigurationProperty(
            log_driver="awslogs",
            options={
                "awslogs-group": job_logs.log_group_name,
                "awslogs-region": self.region,
                "awslogs-stream-prefix": "nurecavbatch",
            },
        )
        nurec_av_volumes = {  # the -v of a sibling resolves on the host: same paths
            "DockerSock": "/var/run/docker.sock",
            "Home": "/home/ubuntu",
            "OptNurec": "/opt/nurec",
        }

        def small(vcpu: str = "1", mib: str = "128") -> list:
            return [
                batch.CfnJobDefinition.ResourceRequirementProperty(type="VCPU", value=vcpu),
                batch.CfnJobDefinition.ResourceRequirementProperty(type="MEMORY", value=mib),
            ]

        # hold never ends, and the prefetch containers wait for its COMPLETE, so they never start. The task stops when
        # the runner (essential) ends. hold only sleeps, in the runner's trusted pinned image.
        hold = batch.CfnJobDefinition.TaskContainerPropertiesProperty(
            name="hold",
            image=pins.UBUNTU_2204,
            essential=False,
            command=["sleep", "infinity"],
            resource_requirements=small(),
            log_configuration=av_logs,
        )
        prefetch = [  # pulled, never started (the NuRec code never runs with the task role)
            batch.CfnJobDefinition.TaskContainerPropertiesProperty(
                name=f"prefetch-{i}",
                image=nurec_image_uri(self, repo),  # the tag of the pinned NuRec commit
                essential=False,
                depends_on=[
                    batch.CfnJobDefinition.TaskContainerDependencyProperty(container_name="hold", condition="COMPLETE")
                ],
                resource_requirements=small(),
                log_configuration=av_logs,
            )
            for i, repo in enumerate(NUREC_REPOS)
        ]
        runner = batch.CfnJobDefinition.TaskContainerPropertiesProperty(
            name="runner",
            image=pins.UBUNTU_2204,
            essential=True,
            log_configuration=av_logs,
            command=["bash", "-c", bootstrap],
            environment=[
                batch.CfnJobDefinition.EnvironmentProperty(name=k, value=v)
                for k, v in {
                    "BUCKET": bucket.bucket_name,
                    "RUNNER": "run_nurec.sh",
                    "AWS_DEFAULT_REGION": self.region,
                    "CACHE": "0",
                    "NUREC_PREPULLED": "1",
                    "UD_GUARD_MIN": str(guards["nurec"]),
                }.items()
            ],
            resource_requirements=[
                batch.CfnJobDefinition.ResourceRequirementProperty(type="VCPU", value="11"),
                batch.CfnJobDefinition.ResourceRequirementProperty(type="MEMORY", value=str(106 * 1024)),
                batch.CfnJobDefinition.ResourceRequirementProperty(type="GPU", value="1"),
            ],
            mount_points=[
                batch.CfnJobDefinition.MountPointProperty(source_volume=f"NuRecAv{n}", container_path=path)
                for n, path in nurec_av_volumes.items()
            ],
        )
        nurec_av_jd = batch.CfnJobDefinition(
            self,
            "NuRecAvBatch",
            type="container",
            job_definition_name="pai-auto-nurecavbatch",
            platform_capabilities=["EC2"],
            ecs_properties=batch.CfnJobDefinition.EcsPropertiesProperty(
                task_properties=[
                    batch.CfnJobDefinition.EcsTaskPropertiesProperty(
                        containers=[hold, *prefetch, runner],
                        execution_role_arn=exec_role.role_arn,
                        task_role_arn=job_role.role_arn,
                        volumes=[
                            batch.CfnJobDefinition.VolumesProperty(
                                name=f"NuRecAv{n}", host=batch.CfnJobDefinition.VolumesHostProperty(source_path=path)
                            )
                            for n, path in nurec_av_volumes.items()
                        ],
                    )
                ]
            ),
            # Billing guard: the completion wait of the NuRec guard (the state machines set no INSTANT_NUREC or
            # HARVEST, which extend it)
            timeout=batch.CfnJobDefinition.TimeoutProperty(
                attempt_duration_seconds=gpu_stages.batch_timeout_min("nurec", guards) * 60
            ),
            # Retry only a Spot reclaim (the host ends), as the other job definitions
            retry_strategy=batch.CfnJobDefinition.RetryStrategyProperty(
                attempts=2,
                evaluate_on_exit=[
                    batch.CfnJobDefinition.EvaluateOnExitProperty(action="RETRY", on_status_reason="Host EC2*"),
                    batch.CfnJobDefinition.EvaluateOnExitProperty(action="EXIT", on_reason="*"),
                ],
            ),
            propagate_tags=True,
        )

        CfnOutput(self, "QueueName", value=queue.job_queue_name)
        CfnOutput(self, "AlpaSimJobDef", value=alpasim_jd.job_definition_name)
        ssm_contract.publish_all(
            self,
            "gpu-batch",
            {
                "job-queue-name": queue.job_queue_name,
                "alpasim-job-definition": alpasim_jd.job_definition_name,
                "nurec-av-job-definition": nurec_av_jd.job_definition_name,
                "transfer-job-definition": transfer_jd.job_definition_name,
                "spot-job-queue-name": spot_queue.job_queue_name,
                "ondemand-job-queue-name": od_queue.job_queue_name,
                "transfer-spot-job-queue-name": tr_spot_queue.job_queue_name,
                "transfer-ondemand-job-queue-name": tr_od_queue.job_queue_name,
            },
        )
        CfnOutput(
            self,
            "SubmitExample",
            value=(
                "aws batch submit-job --job-queue pai-auto-gpu "
                "--job-definition pai-auto-alpasimbatch --job-name alpasim-run1"
            ),
        )
