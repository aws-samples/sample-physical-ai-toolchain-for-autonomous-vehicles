"""IngestStack: Stages 1-3a on S3 and AWS Batch: QC of each upload to raw/, the clip split, and the optional
anonymisation, recordings, auto captions (Stage 3b) and dataset import. The jobs of a drive fence the drive (its
catalog/drives/ record must be active). The buckets and keys come from PhysicalAiAutoDataLake (SSM contract).
"""

import runpy
from pathlib import Path

import aws_cdk as cdk
from aws_cdk import (
    Duration,
    RemovalPolicy,
    Size,
    Stack,
    aws_batch as batch,
    aws_ec2 as ec2,
    aws_ecr as ecr,
    aws_ecs as ecs,
    aws_events as events,
    aws_events_targets as targets,
    aws_iam as iam,
    aws_logs as logs,
    aws_s3_deployment as s3d,
    aws_secretsmanager as sm,
)
from constructs import Construct

from stacks import build_info, cost_tags, layout, pins, solution_adoption_metrics, ssm_contract, stage_machine
from stacks.base_stack import STOPPED_PROOF, run_read_prefixes, run_write_prefix, secrets_key_decrypt, status_prefix
from stacks.batch_compute import ONDEMAND_CAPACITY_WAIT, SPOT_CAPACITY_WAIT, capacity_queue, fargate_ce, gpu_ce_pair
from stacks.buckets import lake_clip_class_read, lake_clips_read
from stacks.constants import ANONYMISE_BATCH_TYPES, CAPTION_BATCH_TYPES
from stacks.launch_template import ROOT_IOPS, ROOT_THROUGHPUT
from stacks.log_groups import handler_log_group, job_log_group
from stacks.ops_stack import LogGroupTarget
from stacks.network import Attach, Shared, vpc as network_vpc
from stacks.storage import (
    ExportTarget,
    Store,
    artifacts_deny_read,
    artifacts_put_grant,
    artifacts_read_grant,
    fixed_role_name,
    only_tag,
    restricted_grant,
)

# The prefix of the Stage 1-3b job code (PipelineCode)
CODE_PREFIX = "pipeline/ingest/"
REPO = Path(__file__).resolve().parent.parent
# The code of the data-lake fill (PhysicalAiAutoLakeCacheFill runs scripts/cache_fill.sh with SIDE=lake), which this
# stack ships beside pins.env while that stack exists (name -> source): the script, the licence check before a download,
# and the caption image's build files (caption.Dockerfile comes with containers/curation/).
LAKE_FILL_FILES = {
    "cache_fill.sh": REPO / "scripts/cache_fill.sh",
    "hf_access.py": REPO / "scripts/hf_access.py",
    "text_guard.sh": REPO / "scripts/cosmos3/text_guard.sh",
    "text_guard.py": REPO / "scripts/cosmos3/text_guard.py",
}


def lake_models() -> dict[str, dict]:
    """The models of the data-lake fill's list with their keys: the word lists that every caption job reads."""
    return {k: m for k, m in pins.lake_manifest()["models"].items() if not k.startswith("_")}


# The attempts of a job on Fargate Spot, and the status reason of a reclaimed task. Batch's "Host EC2*" is the reason of
# an EC2 host only. A queue cannot move only the last attempt to On-Demand, so the attempts cover the reclaims.
SPOT_ATTEMPTS = 4
FARGATE_RECLAIM = "Your Spot Task was interrupted*"
# The anonymise job's billing guard (its machine's timeout too). A one-hour file reaches it at the upper detection
# estimate (docs/design/anonymisation.md).
ANONYMISE_TIMEOUT = Duration.hours(6)
# The most time that Batch gives a running job at a CE infrastructure update (1-360 minutes). A longer caption limit
# fails the deploy.
CE_UPDATE_TIMEOUT_MAX = Duration.hours(6)
# The recording job's modules (the first one runs). The extraction imports qc.py (the mp4 check) and split.py
# (CLIP_SECONDS).
RECORDING_FILES = [
    "recording.py",
    "recording_s3.py",
    "recording_rig.py",
    "recording_checks.py",
    "recording_extract.py",
    "qc.py",
    "split.py",
]
# The fence and run records of a drive's jobs (drive_catalog.py loads run_catalog.py, which loads layout.py).
# s3_put.py is the write path that sets the PII tag.
CATALOG_FILES = ["drive_catalog.py", "run_catalog.py", "layout.py", "s3_put.py"]
# The NCore job's files (pai data ncore; the first one runs). ncore_lidar_render.py imports ncore_plan.py.
NCORE_FILES = [
    "run_ncore.sh",
    "ncore_convert.py",
    "ncore_write.py",
    "ncore_lidar_render.py",
    "ncore_plan.py",
    "run_manifest.sh",
    "recording_georef.py",
    *(f for f in RECORDING_FILES if f != "recording.py"),
    *CATALOG_FILES,
    "run_paths.sh",
]
# The export job's files (pai data ncore-export; ncore_export.py runs)
NCORE_EXPORT_FILES = ["ncore_export.py", "ncore_convert.py", "recording_rig.py", "recording_s3.py", *CATALOG_FILES]
# The samples job's files (pai data samples; ncore_samples.py runs). lineage_sources.py has the rule of what
# PhysicalAI-AV data is: the job refuses it.
NCORE_SAMPLES_FILES = [
    "ncore_samples.py",
    "ncore_export.py",
    "ncore_convert.py",
    "samples.py",
    "labelling_package.py",
    "lineage_sources.py",
    "recording_rig.py",
    "recording_s3.py",
    *CATALOG_FILES,
]
# The NCore copies in the artifacts buckets (the same keys as the restricted ncore/)
NCORE_COPY_PREFIX = "ncore/*"
# What the samples job reads of an artifacts sequence folder. No meta .json (the plan reads it) and no list.
SAMPLES_SEQUENCE_READS = (
    "ncore/*/sequence/*.zarr.itar",
    "ncore/*/sequence/sequence.sha256",
    "ncore/*/checks/checks.json",
    "datasets/*.zarr.itar",
)
# ... and an explicit deny of the PhysicalAI-AV key forms (scripts/lineage/sources.py). IAM matches case, so the
# plan, the job and data sync-samples refuse each form in any case.
SAMPLES_PHYSICALAI_AV_DENY = (
    "ncore/*physicalai-av*",
    "datasets/*physicalai-*",
    "datasets/*PhysicalAI-*",
    "datasets/*clip:*",
    "datasets/*clipgt-*",
)
MAPS_PREFIX = "maps/*"
# The drive records of the fence (drive_catalog.fence)
FENCE_PREFIX = "catalog/drives/*"
RECORD_PII = "none"  # the pai-pii class of a catalogue record (scripts/run_catalog.py)
# The dataset import job's files (dataset_import.py runs). pins.env and the release indexes of pins/datasets/ pin the
# origins and the NCore converters: one deploy covers a whole release. The synth reads ADAPTERS by path, so
# dataset_adapters.py uses the standard library only. The NCore files are for --ncore.
DATASET_IMPORT_FILES = [
    "dataset_import.py",
    "dataset_adapters.py",
    "dataset_clips.py",
    "dataset_origin.py",
    "dataset_maps.py",
    "dataset_nutables.py",
    "map_check.py",
    "map_georef.py",
    "split.py",
    "pins.env",
    *pins.DATASET_INDEXES,
    "modalities.py",
    *CATALOG_FILES,
    *sorted(
        {
            *runpy.run_path(str(REPO / "containers/dataset_import/dataset_adapters.py"))["ADAPTERS"].values(),
            *(p.name for p in (REPO / "containers/dataset_import").glob("adapter_*.py")),
        }
    ),
    "dataset_ncore.py",
    "ncore_write.py",
    "ncore_convert.py",
    "ncore_lidar_render.py",
    "ncore_plan.py",
    "recording_checks.py",
    "recording_rig.py",
    "recording_s3.py",
]
# The pip sets that an adapter's to_ncore needs beside the NCore job's sets: the job installs one only when the import
# names it (IMPORT_NCORE_SET, with IMPORT_NCORE=1)
DATASET_IMPORT_NCORE_SETS = {
    "ncore-nuscenes": pins.NCORE_NUSCENES_PIP,
    "ncore-av2": pins.NCORE_AV2_PIP,
    "ncore-pai": pins.NCORE_PAI_PIP,
}
# A source's staged origin (the operator puts it there)
ORIGIN_PREFIX = "raw/source=*/origin/*"
# An unredacted source's scene goes through raw/, as pai data upload writes it (create only)
RAW_IMPORT_VIDEOS = "raw/source=*/drive_id=*/*.mp4"
RAW_IMPORT_UPLOAD = "raw/source=*/drive_id=*/upload.json"
# One import child's billing guard. It also bounds an origin streamed in full (a few hundred GB through one child).
DATASET_IMPORT_TIMEOUT = Duration.hours(6)
# The maxvCpus of the first logical IDs of the Fargate CEs (batch_compute.fargate_ce). Never change it or take it from
# the schema default: a CE that kept its ID with another value gets the in-place change that fails.
FARGATE_MAX_VCPUS = 16
# The import job's one egress outside 443: the TartanDrive 2.0 object store (adapter_tartan.py HOST and PORT), https on
# port 8080 of one address. If the host moves, the import fails closed: put the new address here.
DATASET_IMPORT_EXTRA_EGRESS = (("128.237.74.20/32", 8080, "TartanDrive 2.0 object store (CMU AirLab), https"),)
# The captions beside the clips ('*' matches '/'), and with -c captionTags=true the search tags
CAPTIONS_PREFIX = "clips/*.captions.json"
TAGS_PREFIX = "clips/*.tags.json"
# The caption job's tag files with -c captionTags=true (the same as containers/search_tags/), with the deployment's
# extension as tag_extension.json
CAPTION_TAG_FILES = ["tag_schema.py", "tag_schema_v2.json", "prompt_v4.txt"]
# The anonymisation models and self-test images (only the operator puts them; docs/components.md)
ANON_MODEL_PREFIX = "models/anonymise/egoblur-gen2/"


class IngestStack(Stack):
    def __init__(
        self,
        scope: Construct,
        cid: str,
        *,
        lake: Store,
        auto_caption: bool = False,
        anonymise: dict[str, str] | None = None,
        recordings: bool = False,
        network: Attach | Shared,
        triggers: bool = True,
        export_targets: list[ExportTarget] | None = None,
        dataset_import: bool = False,
        hf_token: bool = False,
        secrets_key: bool = True,
        caption_tags: str | None = None,
        caption_timeout_hours: int,
        split_timeout_hours: int,
        disk_gib: int,
        max_vcpus: dict[str, int],
        caption_windows: int,
        lake_fill: bool = False,
        **kw,
    ) -> None:
        """The gates and limits come from -c settings; app.py checks the ranges of the numbers.
        max_vcpus: the vCPU cap of the qc, recordings and datasetImport Fargate queues (the billing rate).
        disk_gib: the disk of one QC or split job.
        caption_windows: the windows of each drive that a caption job captions (0: every window).
        anonymise: the sha256 of the face and lp models (None: no gate).
        caption_tags: the tag extension JSON when the caption job writes the search tags, else None.
        hf_token: the import job gets the HF token of PhysicalAiAutoBase as an ECS secret.
        triggers: False deploys the S3 rules disabled, so that copied data starts no job.
        export_targets: the artifacts bucket of each GPU Region (pai data ncore-export)."""
        super().__init__(scope, cid, **kw)

        # The NAT egress serves the image pulls and pip.
        # @secure_recommendation: private subnets only
        vpc = network_vpc(self, network)
        self._triggers = triggers
        self._export_targets = list(export_targets or [])
        self._hf_token, self._secrets_key = hf_token and dataset_import, secrets_key
        self._caption_tags = caption_tags is not None
        self._caption_timeout = Duration.hours(caption_timeout_hours)  # billing guard
        # QC, the probe and the split share a queue, so their register waits follow the split limit
        # (scripts/drive_catalog.py job_wait_min)
        self._split_limit = {"SPLIT_TIMEOUT_MIN": str(split_timeout_hours * 60)}
        self._max_vcpus = max_vcpus
        self._caption_windows = caption_windows
        self._containers: dict = {}  # by job ID, for their execution roles
        # The machines' job cost tags (stage_machine adds Component, Stage, RunId and RunLabel)
        self._job_tags = {"Project": cost_tags.PROJECT_TAG, **cost_tags.settings(self.node.root)}

        # The data lake grants add the KMS permissions. Grant the restricted bucket (everything before anonymisation)
        # through restricted_grant only.
        self.bucket = lake.bucket(self)
        self.restricted = lake.restricted(self)

        # Its own prefix: BucketDeployment prunes unknown objects under its prefix, so at pipeline/ it would delete
        # the pipeline/search/ and pipeline/lineage/ of other stacks.
        s3d.BucketDeployment(
            self,
            "PipelineCode",
            sources=[
                s3d.Source.asset("containers/quality_check", exclude=["**/__pycache__", "*.pyc"]),
                s3d.Source.asset("containers/curation", exclude=["**/__pycache__", "*.pyc"]),
                # They run only with -c anonymise=true
                s3d.Source.asset("containers/anonymisation", exclude=["**/__pycache__", "*.pyc"]),
                s3d.Source.asset("scripts/lineage", exclude=["**/__pycache__", "*.pyc"]),
                build_info.source("_build.json"),
                # The same content as PhysicalAiAutoBase's code/scripts/pins.env. run_caption.sh (pai launch
                # caption) sources it.
                s3d.Source.data("pins.env", pins.env_file()),
                # The pinned uv: run_caption.sh makes a Python 3.12 venv with it on an instance with an old python3.
                s3d.Source.data("fetch_verified.sh", (REPO / "scripts/fetch_verified.sh").read_text()),
                # run_catalog.py loads layout.py and stages.py from its own folder.
                s3d.Source.data("run_catalog.py", (REPO / "scripts/run_catalog.py").read_text(encoding="utf-8")),
                s3d.Source.data("drive_catalog.py", (REPO / "scripts/drive_catalog.py").read_text(encoding="utf-8")),
                s3d.Source.data("layout.py", (REPO / "stacks/layout.py").read_text(encoding="utf-8")),
                s3d.Source.data("s3_put.py", (REPO / "scripts/s3_put.py").read_text(encoding="utf-8")),
                s3d.Source.data("run_paths.sh", (REPO / "scripts/run_paths.sh").read_text(encoding="utf-8")),
                s3d.Source.data("stages.py", (REPO / "stacks/sfn_runner/stages.py").read_text(encoding="utf-8")),
                # The recording and NCore code (-c recordings=true or datasetImport=true). Without the gates the default
                # template does not change. transfer_ncore/ goes with its NOTICE.
                *(
                    [
                        s3d.Source.asset("containers/recording", exclude=["**/__pycache__", "*.pyc"]),
                        s3d.Source.asset("scripts/transfer_ncore", exclude=["**/__pycache__", "*.pyc"]),
                    ]
                    if recordings or dataset_import
                    else []
                ),
                *(
                    [
                        s3d.Source.asset(
                            "containers/dataset_import", exclude=["**/__pycache__", "*.pyc", "*.example.yaml"]
                        )
                    ]
                    if dataset_import
                    else []
                ),
                *(
                    [s3d.Source.data("ncore_write.py", (REPO / "scripts/ncore_write.py").read_text())]
                    if recordings or dataset_import
                    else []
                ),
                # For the samples job (data samples, labels export)
                *(
                    [
                        s3d.Source.data("samples.py", (REPO / "scripts/alpamayo2edge/samples.py").read_text()),
                        s3d.Source.data(
                            "labelling_package.py", (REPO / "scripts/labelling/package.py").read_text(encoding="utf-8")
                        ),
                        s3d.Source.data("lineage_sources.py", (REPO / "scripts/lineage/sources.py").read_text()),
                    ]
                    if recordings
                    else []
                ),
                # The profile vocabulary, the map check and the release indexes, whose sha256 the job checks against
                # pins.env (docs/design/datasets.md D10, D11)
                *(
                    [
                        s3d.Source.data("modalities.py", (REPO / "stacks/modalities.py").read_text(encoding="utf-8")),
                        s3d.Source.data("map_check.py", (REPO / "scripts/map_check.py").read_text(encoding="utf-8")),
                        s3d.Source.data("map_georef.py", (REPO / "scripts/map_georef.py").read_text(encoding="utf-8")),
                        *(s3d.Source.data(k, render()) for k, render in pins.DATASET_INDEXES.items()),
                    ]
                    if dataset_import
                    else []
                ),
                # -c captionTags=true
                *(
                    [
                        *(
                            s3d.Source.data(f, (REPO / "containers/search_tags" / f).read_text(encoding="utf-8"))
                            for f in CAPTION_TAG_FILES
                        ),
                        s3d.Source.data("tag_extension.json", caption_tags),
                    ]
                    if caption_tags is not None
                    else []
                ),
                # The data-lake fill's code and list (the caption job reads its word lists' key there)
                *(
                    [
                        *(s3d.Source.data(n, p.read_text(encoding="utf-8")) for n, p in LAKE_FILL_FILES.items()),
                        *(s3d.Source.data(k, render()) for k, render in pins.LAKE_GENERATED.items()),
                    ]
                    if lake_fill
                    else []
                ),
            ],
            memory_limit=1024,  # the default 128 MiB makes the sync of many small KMS objects take minutes
            destination_bucket=self.bucket,
            destination_key_prefix=CODE_PREFIX,
            log_group=handler_log_group(self),
        )

        # ------------------------------------------------------------------
        # Stage 2 QC on Fargate Spot: a job takes seconds to minutes, and an interrupted job can run again.
        # ------------------------------------------------------------------
        self.job_logs = job_log_group(self, "ingest")
        ce = fargate_ce(self, "QcCe", max_vcpus=max_vcpus["qc"], default_vcpus=FARGATE_MAX_VCPUS, vpc=vpc, spot=True)
        queue = batch.JobQueue(self, "QcQueue")
        queue.add_compute_environment(ce, 1)

        # One job role per stage, per prefix, no delete. The roles that read restricted payloads have fixed names: the
        # bucket's read deny names them (stacks/storage.py RESTRICTED_READERS).
        job_role = iam.Role(
            self,
            "QcJobRole",
            role_name=fixed_role_name("ingest", "qc", self.region),
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
        )
        self._restricted_job(job_role, "qc")
        restricted_grant(
            job_role, self.restricted, read=["raw/*.mp4"], write=["validated/*.mp4.qc.json", "quarantine/*.mp4.qc.json"]
        )

        # Without -c anonymise the payload deny exempts this fixed name.
        split_role = iam.Role(
            self,
            "SplitJobRole",
            role_name=fixed_role_name("ingest", "split", self.region),
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
        )
        self._restricted_job(split_role, "split")
        if anonymise:
            # IAM, not the code, limits the source of clips/ to anonymised/.
            self.bucket.grant_read(split_role, "anonymised/*")
        else:
            # The pass manifests and the videos that they name
            restricted_grant(
                split_role,
                self.restricted,
                read=["validated/*.mp4.qc.json", "raw/*.mp4", *(["extracted/*/cameras/*.mp4"] if recordings else [])],
            )
        # The clips, sidecars, done records and clips.json. The join reads the done records and the clips' checksums.
        self.bucket.grant_read(split_role, "clips/*")
        self.bucket.grant_put(split_role, "clips/*")

        # The PyAV wheel includes FFmpeg (no apt).
        job_def = self._fargate_job(
            "Qc",
            job_role,
            1,
            2048,
            pins.INGEST_QC_PIP,
            ["qc.py", *CATALOG_FILES],
            '--bucket "$RESTRICTED_BUCKET" --catalog "$QC_BUCKET" --key "$QC_KEY"',
            Duration.minutes(15),
            disk_gib=disk_gib,  # qc.py downloads the video
            environment=self._split_limit,
        )

        self._restore_events()

        self._on_object_created(
            "OnRawUpload", ["raw/*.mp4"], queue, job_def, "qc-auto", "QC_KEY", event_id=True, bucket=self.restricted[0]
        )

        # ------------------------------------------------------------------
        # Stage 3a: the fixed-stride clip split and h264 transcode (the CPU part of Cosmos Curator)
        # ------------------------------------------------------------------
        # The imageio-ffmpeg wheel includes a static ffmpeg (no apt).
        split_job_def = self._fargate_job(
            "Split",
            split_role,
            2,
            4096,
            pins.INGEST_SPLIT_PIP,
            ["split.py", *CATALOG_FILES],
            '--restricted "$RESTRICTED_BUCKET" --lake "$QC_BUCKET" --key "$SPLIT_QC_KEY"',
            Duration.hours(split_timeout_hours),
            disk_gib=disk_gib,  # split.py keeps the video and every clip until the upload
            environment=self._split_limit,
        )

        if recordings:
            self._recordings(vpc, queue, bool(anonymise))
        if dataset_import:
            self._dataset_import(vpc, bool(anonymise))

        # Stage 2 -> 3a: a camera's pass manifest submits split. With -c anonymise=true it starts the anonymisation,
        # and its .anon.json (the last write) starts split: the only path to split.
        if anonymise:
            anon_queue, anon_spot_queue, anon_jd, anon_machine = self._anonymise(vpc, anonymise, recordings)
            self._on_object_created_start(
                "OnValidated", ["validated/*.mp4.qc.json"], anon_machine, bucket=self.restricted[0]
            )
            self._on_object_created(
                "OnAnonymised",
                ["anonymised/*.anon.json"],
                queue,
                split_job_def,
                "split-auto",
                "SPLIT_QC_KEY",
                event_id=True,
            )
            ssm_contract.publish_all(
                self,
                "ingest",
                {
                    "anonymise-job-queue": anon_queue.job_queue_name,
                    "anonymise-spot-job-queue": anon_spot_queue.job_queue_name,
                    "anonymise-job-definition": anon_jd.job_definition_name,
                    "anonymise-state-machine-arn": anon_machine.state_machine_arn,
                },
            )
        else:
            self._on_object_created(
                "OnValidated",
                ["validated/*.mp4.qc.json"],
                queue,
                split_job_def,
                "split-auto",
                "SPLIT_QC_KEY",
                event_id=True,
                bucket=self.restricted[0],
            )

        cdk.CfnOutput(self, "JobQueueName", value=queue.job_queue_name)
        cdk.CfnOutput(self, "JobDefinitionName", value=job_def.job_definition_name)

        ssm_contract.publish_all(
            self,
            "ingest",
            {
                "vpc-id": vpc.vpc_id,
                "private-subnet-ids": ",".join(s.subnet_id for s in vpc.private_subnets),
                "job-queue-name": queue.job_queue_name,
                "job-definition": job_def.job_definition_name,
                "split-job-definition": split_job_def.job_definition_name,
            },
        )

        if auto_caption:
            cap_queue, cap_spot_queue, cap_jd = self._auto_caption(vpc)
            ssm_contract.publish_all(
                self,
                "ingest",
                {
                    "caption-job-queue": cap_queue.job_queue_name,
                    "caption-spot-job-queue": cap_spot_queue.job_queue_name,
                    "caption-job-definition": cap_jd.job_definition_name,
                    "caption-state-machine-arn": self.caption_machine.state_machine_arn,
                    # The deployed tag: the plans and checks read it, never only the checkout's render
                    "caption-image-tag": self.caption_image_tag,
                    # Only with -c captionTags=true: without the gate the job writes no tags
                    **({"caption-tags": cap_jd.job_definition_name} if self._caption_tags else {}),
                },
            )

    def _restricted_job(self, role: iam.IRole, stage: str) -> None:
        """The data lake grants of a drive's job: its code, the fence (read), the register of its derived run IDs
        (write-once: DenyRegisterOverwrite) and its stage's status records."""
        for prefix in (f"{CODE_PREFIX}*", FENCE_PREFIX, "catalog/runs/*", status_prefix(stage) + "*"):
            self.bucket.grant_read(role, prefix)
        for prefix in ("catalog/runs/*", status_prefix(stage) + "*"):
            self.bucket.grant_put(role, prefix)

    def _job_logging(self, jid: str, group: logs.ILogGroup | None = None) -> ecs.LogDriver:
        """The awslogs driver: the stack's job log group (or `group`), stream prefix <jid> in lower case."""
        return ecs.LogDriver.aws_logs(stream_prefix=jid.lower(), log_group=group or self.job_logs)

    def _fargate_job(
        self,
        jid: str,
        role: iam.IRole,
        cpu: int,
        mib: int,
        pip: list[str],
        files: list[str],
        args: str,
        timeout: Duration,
        retry_attempts: int = SPOT_ATTEMPTS,
        disk_gib: int | None = None,
        torch_cpu: bool = False,
        restricted: bool = False,
        environment: dict[str, str] | None = None,
        log_group: logs.ILogGroup | None = None,
        ncore_if: str | None = None,
        secrets: dict[str, batch.Secret] | None = None,
        ncore_sets: dict[str, list[str]] | None = None,
    ) -> batch.EcsJobDefinition:
        """A Fargate job that copies files from the code prefix to /tmp and runs the first one (bash for .sh, else
        python3). disk_gib: None is 20 GiB. torch_cpu: nvidia-ncore needs the CPU torch first. ncore_if: a job
        variable; at 1 the job also installs the CPU torch, the NCore set and the ncore_sets set that <ncore_if>_SET
        names. secrets: pip and the code download run without them (env -u); only the first file's process gets them."""
        hide = ("env " + " ".join(f"-u {k}" for k in sorted(secrets)) + " ") if secrets else ""
        cpu_torch = hide + pins.pip_install(pins.NCORE_TORCH_PIP, index_url=pins.TORCH_CPU_INDEX_URL)
        torch = (cpu_torch + " && ") if torch_cpu else ""
        ncore = (
            (
                f'if [ "${{{ncore_if}:-0}}" = 1 ]; then {cpu_torch} && {hide}{pins.pip_install(pins.INGEST_NCORE_PIP)} '
                "&& true; fi && "
            )
            if ncore_if
            else ""
        )
        # The variable is only compared with each set's fixed name: its value never reaches the command
        ncore += "".join(
            f'if [ "${{{ncore_if}:-0}}" = 1 ] && [ "${{{ncore_if}_SET:-}}" = {name} ]; then '
            f"{hide}{pins.pip_install(pkgs)} && true; fi && "
            for name, pkgs in (ncore_sets or {}).items()
            if ncore_if
        )
        run = "bash" if files[0].endswith(".sh") else "python3"
        container = batch.EcsFargateContainerDefinition(
            self,
            f"{jid}Container",
            # Public ECR (no Docker Hub rate limits), pinned by digest
            image=ecs.ContainerImage.from_registry(pins.PYTHON_312_SLIM),
            cpu=cpu,
            memory=Size.mebibytes(mib),
            job_role=role,
            ephemeral_storage_size=Size.gibibytes(disk_gib) if disk_gib else None,
            logging=self._job_logging(jid, log_group),
            command=[
                "bash",
                "-c",
                torch
                + hide
                + pins.pip_install(pip)
                + " && "
                + ncore
                + hide
                + 'python3 -c "import boto3,os;'
                + ";".join(
                    f"boto3.client('s3').download_file(os.environ['QC_BUCKET'],'{CODE_PREFIX}{f}','/tmp/{f}')"
                    for f in files
                )
                + f'" && {run} /tmp/{files[0]} {args}',
            ],
            environment={
                "QC_BUCKET": self.bucket.bucket_name,
                **({"RESTRICTED_BUCKET": self.restricted[0]} if restricted or "$RESTRICTED_BUCKET" in args else {}),
                **(environment or {}),
            },
            **({"secrets": secrets} if secrets else {}),
        )
        self._containers[jid] = container
        return batch.EcsJobDefinition(
            self,
            f"{jid}JobDef",
            propagate_tags=True,  # the job tags (cost allocation) go to the ECS task
            container=container,
            timeout=timeout,  # billing guard
            # A Fargate Spot reclaim retries. An exit code of the job itself (1 and 2: a verdict or a refusal, 137: out
            # of memory) is final. Without a match, AWS Batch retries: a task that did not start. retry_attempts=1: no
            # retry (the On-Demand jobs that take hours).
            retry_attempts=retry_attempts,
            retry_strategies=[
                batch.RetryStrategy.of(batch.Action.RETRY, batch.Reason.custom(on_status_reason=FARGATE_RECLAIM)),
                batch.RetryStrategy.of(batch.Action.EXIT, batch.Reason.custom(on_exit_code="1*")),
                batch.RetryStrategy.of(batch.Action.EXIT, batch.Reason.custom(on_exit_code="2*")),
            ],
        )

    def _restore_events(self) -> None:
        """The restricted bucket's restore events -> a log group that `pai data restore` reads. Plain resources: the CDK
        target would make the resource policy with a Lambda custom resource."""
        group = logs.LogGroup(self, "RestoreEvents", log_group_name="/aws/events/pai-auto/restore")
        rule_name = "pai-auto-restore-completed"  # fixed: a reference to the rule's ARN would loop with the policy
        rule = events.Rule(
            self,
            "OnRestoreCompleted",
            rule_name=rule_name,
            description="Physical AI: archived payload restored -> CloudWatch Logs (pai data restore)",
            event_pattern=events.EventPattern(
                source=["aws.s3"],
                detail_type=["Object Restore Completed"],
                detail={"bucket": {"name": [self.restricted[0]]}},
            ),
        )
        policy = logs.ResourcePolicy(
            self,
            "RestoreEventsPolicy",
            policy_statements=[
                iam.PolicyStatement(
                    principals=[
                        iam.ServicePrincipal("events.amazonaws.com"),
                        iam.ServicePrincipal("delivery.logs.amazonaws.com"),
                    ],
                    actions=["logs:CreateLogStream", "logs:PutLogEvents"],
                    resources=[group.log_group_arn],
                    conditions={
                        "ArnEquals": {
                            "aws:SourceArn": self.format_arn(service="events", resource="rule", resource_name=rule_name)
                        }
                    },
                )
            ],
        )
        rule.add_target(LogGroupTarget(group))
        rule.node.add_dependency(policy)

    def _on_object_created(
        self,
        rid: str,
        wildcards: list[str],
        queue: batch.IJobQueue,
        job_def: batch.IJobDefinition,
        job_name: str,
        env_name: str,
        event_id: bool = False,
        bucket: str | None = None,
    ) -> None:
        """Submits a Batch job when a key that matches wildcards appears in the bucket (default: the data lake).
        event_id: also pass the event's time and ID, so a Batch retry of the event derives the same run ID. No pattern
        holds '=': the event's key can be URL-encoded (the jobs unquote it)."""
        env = [{"Name": env_name, "Value": events.EventField.from_path("$.detail.object.key")}]
        if event_id:
            env += [
                {"Name": "PAI_EVENT_TIME", "Value": events.EventField.from_path("$.time")},
                {"Name": "PAI_EVENT_ID", "Value": events.EventField.from_path("$.id")},
            ]
        self._object_created_rule(rid, wildcards, bucket).add_target(
            targets.BatchJob(
                queue.job_queue_arn,
                queue,
                job_def.job_definition_arn,
                job_def,
                job_name=job_name,
                event=events.RuleTargetInput.from_object({"ContainerOverrides": {"Environment": env}}),
            )
        )

    def _on_object_created_start(self, rid: str, wildcards: list[str], machine, bucket: str | None = None) -> None:
        """Starts a state machine with the key and the event's time and ID (a duplicate event derives the same run ID).
        The rule's role may start this machine only."""
        self._object_created_rule(rid, wildcards, bucket).add_target(
            targets.SfnStateMachine(
                machine,
                input=events.RuleTargetInput.from_object(
                    {
                        "key": events.EventField.from_path("$.detail.object.key"),
                        "time": events.EventField.from_path("$.time"),
                        "id": events.EventField.from_path("$.id"),
                    }
                ),
            )
        )

    def _object_created_rule(self, rid: str, wildcards: list[str], bucket: str | None) -> events.Rule:
        """An Object Created rule of the bucket (default: the data lake)."""
        return events.Rule(
            self,
            rid,
            enabled=self._triggers,
            event_pattern=events.EventPattern(
                source=["aws.s3"],
                detail_type=["Object Created"],
                detail={
                    "bucket": {"name": [bucket or self.bucket.bucket_name]},
                    "object": {"key": [{"wildcard": w} for w in wildcards]},
                },
            ),
        )

    # ------------------------------------------------------------------
    # The operator's recordings (-c recordings=true; docs/design/multi-sensor-ingest.md). Each recording file starts a
    # probe on Fargate Spot. Each rig.yaml (the last file of pai data upload) starts a recording job on Fargate
    # On-Demand, whose camera manifests start split on a pass. Billed per upload.
    # ------------------------------------------------------------------
    def _recordings(self, vpc: ec2.IVpc, queue: batch.IJobQueue, anonymise: bool) -> None:
        """The probe, recording, NCore, export and samples jobs. anonymise: the NCore job reads the cameras from
        anonymised/."""
        solution_adoption_metrics.tag(self, "recordings")
        # Per prefix, no delete, no SSM. A recording is untrusted input.
        probe_role = iam.Role(
            self,
            "ProbeJobRole",
            role_name=fixed_role_name("ingest", "probe", self.region),
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
        )
        self._restricted_job(probe_role, "probe")
        units = ("mcap", "bag", "db3")
        restricted_grant(
            probe_role,
            self.restricted,
            read=[f"raw/*.{u}" for u in units],
            write=[f"{t}/*.{u}.qc.json" for t in ("validated", "quarantine") for u in units],
        )
        # The probe reads only the summary and the index, so it is small and a Spot reclaim only runs it again.
        probe = self._fargate_job(
            "Probe",
            probe_role,
            1,
            2048,
            pins.INGEST_RECORDING_PIP,
            [*RECORDING_FILES, *CATALOG_FILES],
            'probe --bucket "$RESTRICTED_BUCKET" --catalog "$QC_BUCKET" --key "$PROBE_KEY"',
            Duration.minutes(30),
            environment=self._split_limit,
        )
        self._on_object_created(
            "OnRecordingFile",
            [f"raw/*.{u}" for u in units],
            queue,
            probe,
            "probe-auto",
            "PROBE_KEY",
            event_id=True,
            bucket=self.restricted[0],
        )

        # On-Demand: one pass can take hours, and a Spot reclaim restarts it. maxv caps the billing rate. The job writes
        # videos that are not anonymised: no inbound, 443 only.
        sg = ec2.SecurityGroup(
            self,
            "RecordingSg",
            vpc=vpc,
            allow_all_outbound=False,
            description="Recording jobs: no ingress, egress 443 only (ECR / S3 / pip)",
        )
        sg.add_egress_rule(ec2.Peer.any_ipv4(), ec2.Port.tcp(443), "HTTPS")
        ce = fargate_ce(
            self,
            "RecordingCe",
            max_vcpus=self._max_vcpus["recordings"],
            default_vcpus=FARGATE_MAX_VCPUS,
            vpc=vpc,
            spot=False,
            security_groups=[sg],
        )
        rec_queue = batch.JobQueue(self, "RecordingQueue")
        rec_queue.add_compute_environment(ce, 1)
        # The private drive record gets the precise start and end (If-Match on the record that it read). The ego mask
        # is a CopyObject from raw/, inside these grants.
        rec_role = iam.Role(
            self,
            "RecordingJobRole",
            role_name=fixed_role_name("ingest", "extract", self.region),
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
        )
        self._restricted_job(rec_role, "extract")
        restricted_grant(
            rec_role,
            self.restricted,
            read=["raw/*", layout.RESTRICTED_PRIVATE, run_write_prefix("extract")],
            write=["extracted/*", "validated/*.mp4.qc.json", run_write_prefix("extract"), layout.RESTRICTED_PRIVATE],
        )
        # 8 vCPU / 32 GiB for the x264 encode per camera, 200 GiB (the Fargate maximum) for the mp4 files of a pass:
        # design values, not tuned on real drives. No retry: it only repeats hours of failure.
        rec = self._fargate_job(
            "Recording",
            rec_role,
            8,
            32768,
            pins.INGEST_RECORDING_PIP,
            [*RECORDING_FILES, *CATALOG_FILES],
            'run --bucket "$RESTRICTED_BUCKET" --catalog "$QC_BUCKET" --rig-key "$RIG_KEY"',
            Duration.hours(6),
            retry_attempts=1,
            disk_gib=200,
        )
        self._on_object_created(
            "OnRigFile",
            ["raw/*/rig.yaml"],
            rec_queue,
            rec,
            "recording-auto",
            "RIG_KEY",
            event_id=True,
            bucket=self.restricted[0],
        )

        # The NCore job (pai data ncore): one extraction run -> the restricted ncore/. With -c anonymise=true the
        # camera source is anonymised/, and DenyCameraReads keeps the unblurred cameras of extracted/ from it. The
        # claim needs no proof (no retry).
        ncore_role = iam.Role(
            self,
            "NcoreJobRole",
            role_name=fixed_role_name("ingest", "ncore", self.region),
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
        )
        self._restricted_job(ncore_role, "ncore")
        restricted_grant(
            ncore_role,
            self.restricted,
            read=["extracted/*", "ncore/*", run_write_prefix("ncore")],
            write=["ncore/*", run_write_prefix("ncore")],
        )
        if anonymise:
            self.bucket.grant_read(ncore_role, "anonymised/*")
        # The recording job's size: a sequence stays on local disk until it is read back, and a window can use up to
        # ncore_convert.DISK_SHARE of the free space. No retry (On-Demand).
        ncore = self._fargate_job(
            "Ncore",
            ncore_role,
            8,
            32768,
            pins.INGEST_NCORE_PIP,
            NCORE_FILES,
            f"--camera-source {'anonymised' if anonymise else 'extracted'}",
            Duration.hours(2),
            retry_attempts=1,
            disk_gib=200,
            torch_cpu=True,
            restricted=True,
        )

        # The export job (pai data ncore-export): a PASS NCore run -> the same keys in one GPU Region's artifacts
        # bucket, the only bucket of the compute zone that gets unredacted NCore. Its Bucket Key makes the bucket the
        # encryption context. 50 GiB holds one store at a time (docs/design/multi-sensor-ingest.md D11).
        export_role = iam.Role(
            self,
            "NcoreExportJobRole",
            role_name=fixed_role_name("ingest", "ncore-export", self.region),
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
        )
        self._restricted_job(export_role, "ncore-export")
        restricted_grant(
            export_role,
            self.restricted,
            read=["ncore/*", run_write_prefix("ncore-export")],
            write=[run_write_prefix("ncore-export")],
        )
        for n, t in enumerate(self._export_targets):
            artifacts_put_grant(export_role, t, NCORE_COPY_PREFIX, sid=f"NcoreCopy{n}")
            artifacts_read_grant(export_role, t, SAMPLES_SEQUENCE_READS, sid=f"NcoreSamplesRead{n}")
            artifacts_deny_read(export_role, t, SAMPLES_PHYSICALAI_AV_DENY, sid=f"NcoreSamplesDenyConfidential{n}")
        export = self._fargate_job(
            "NcoreExport",
            export_role,
            1,
            4096,
            pins.INGEST_CAPTION_PIP,
            NCORE_EXPORT_FILES,
            '--bucket "$RESTRICTED_BUCKET" --catalog "$QC_BUCKET"',
            Duration.hours(1),
            retry_attempts=1,
            disk_gib=50,
            environment={"NCORE_EXPORT_TARGETS": ",".join(f"{t.region}={t.bucket}" for t in self._export_targets)},
        )
        # The samples job (pai data samples): an Alpamayo 2 Edge bench sample set from a PASS NCore run or an artifacts
        # sequence folder. The export role; its own definition for the NCore reader. 50 GiB holds one window's cameras.
        samples = self._fargate_job(
            "NcoreSamples",
            export_role,
            2,
            8192,
            pins.INGEST_NCORE_PIP,
            NCORE_SAMPLES_FILES,
            '--bucket "$RESTRICTED_BUCKET" --catalog "$QC_BUCKET"',
            Duration.hours(1),
            retry_attempts=1,
            disk_gib=50,
            torch_cpu=True,
            environment={"NCORE_EXPORT_TARGETS": ",".join(f"{t.region}={t.bucket}" for t in self._export_targets)},
        )
        cdk.CfnOutput(self, "RecordingJobQueue", value=rec_queue.job_queue_name)
        cdk.CfnOutput(self, "NcoreJobDefinition", value=ncore.job_definition_name)
        ssm_contract.publish_all(
            self,
            "ingest",
            {
                "recording-job-queue": rec_queue.job_queue_name,
                "ncore-job-definition": ncore.job_definition_name,
                "ncore-export-job-definition": export.job_definition_name,
                "ncore-samples-job-definition": samples.job_definition_name,
            },
        )

    # ------------------------------------------------------------------
    # Public datasets (-c datasetImport=true): one Batch array job per import, one child per shard of scenes. Billed
    # per import (docs/design/datasets.md D2, D3).
    # ------------------------------------------------------------------
    def _dataset_import(self, vpc: ec2.IVpc, anonymise: bool) -> None:
        """The import queue, role and job definition. The fixed role name lets DenyPayloadReads exempt it: a staged
        origin can hold exact locations and times. anonymise: a raw/ scene's NCore cameras are the blurred videos."""
        stage = "dataset-import"
        solution_adoption_metrics.tag(self, stage)
        # Third-party bytes: no inbound, 443 only, and DATASET_IMPORT_EXTRA_EGRESS
        sg = ec2.SecurityGroup(
            self,
            "DatasetImportSg",
            vpc=vpc,
            allow_all_outbound=False,
            # Keep the first description: a new one replaces the group, and the Fargate CE cannot take a new group in
            # place.
            description="Dataset import jobs: no ingress, egress 443 only (S3 / ECR / pip)",
        )
        sg.add_egress_rule(ec2.Peer.any_ipv4(), ec2.Port.tcp(443), "HTTPS")
        for cidr, port, why in DATASET_IMPORT_EXTRA_EGRESS:
            sg.add_egress_rule(ec2.Peer.ipv4(cidr), ec2.Port.tcp(port), why)
        # On-Demand: a child can stream an archive for hours, and a Spot reclaim restarts it. maxv caps the children at
        # once (4 vCPU each), and so the billing rate.
        ce = fargate_ce(
            self,
            "DatasetImportCe",
            max_vcpus=self._max_vcpus["datasetImport"],
            default_vcpus=FARGATE_MAX_VCPUS,
            vpc=vpc,
            spot=False,
            security_groups=[sg],
        )
        queue = batch.JobQueue(self, "DatasetImportQueue")
        queue.add_compute_environment(ce, 1)
        role = iam.Role(
            self,
            "DatasetImportJobRole",
            role_name=fixed_role_name("ingest", stage, self.region),
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
        )
        # The data lake: its code, the source, licence and drive records, the source tombstones (an erased source is
        # never imported again), status, run folders and clips. No register write: the launcher allocated each run.
        for prefix in (
            f"{CODE_PREFIX}*",
            FENCE_PREFIX,
            "catalog/sources/*",
            "catalog/licences/*",
            "catalog/erasures/*",
            "catalog/runs/*",
            status_prefix(stage) + "*",
            run_write_prefix(stage),
            "clips/*",
        ):
            self.bucket.grant_read(role, prefix)
        for prefix in (status_prefix(stage) + "*", run_write_prefix(stage), "clips/*"):
            self.bucket.grant_put(role, prefix)
        if anonymise:  # the blurred cameras of a raw/ scene
            self.bucket.grant_read(role, "anonymised/*")
        # Create a drive record only (If-None-Match), so an erasing or erased drive stays fenced. The tag is its own
        # grant: S3 authorizes it as PutObjectTagging, which has no s3:if-none-match.
        role.add_to_policy(
            iam.PolicyStatement(
                sid="CreateDriveRecords",
                actions=["s3:PutObject"],
                resources=[self.bucket.arn_for_objects(FENCE_PREFIX)],
                conditions={"Null": {"s3:if-none-match": "false"}},
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                sid="TagDriveRecords",
                actions=["s3:PutObjectTagging"],
                resources=[self.bucket.arn_for_objects(FENCE_PREFIX)],
                conditions=only_tag(RECORD_PII),
            )
        )
        # The restricted bucket: a staged origin, never a drive's payload. The job only creates raw/ objects
        # (If-None-Match), never changes one that is there.
        restricted_grant(
            role,
            self.restricted,
            read=[ORIGIN_PREFIX, RAW_IMPORT_UPLOAD],
            create=[RAW_IMPORT_VIDEOS, RAW_IMPORT_UPLOAD, layout.RESTRICTED_PRIVATE],
            # the tag of each (dataset_import.py _raw); the private record has none
            create_tags={RAW_IMPORT_VIDEOS: "unredacted", RAW_IMPORT_UPLOAD: RECORD_PII},
        )
        # NCore sequences (--ncore) and drive maps only; the clips go to the data lake (docs/design/datasets.md D11)
        for n, t in enumerate(self._export_targets):
            artifacts_put_grant(role, t, "ncore/*", sid=f"ImportNcore{n}")
            artifacts_put_grant(role, t, MAPS_PREFIX, sid=f"ImportMaps{n}")
        # An ECS secret: only the execution role reads it, at the task start. The job takes HF_TOKEN out of its
        # environment before any other step (dataset_import.take_token).
        secrets, arn = {}, None
        if self._hf_token:
            arn = ssm_contract.read(self, "base", "hf-secret-arn")
            secrets["HF_TOKEN"] = batch.Secret.from_secrets_manager(
                sm.Secret.from_secret_complete_arn(self, "DatasetImportHfToken", arn)
            )
        # 4 vCPU / 16 GiB for 8-megapixel encodes and the NCore writer, 200 GiB (the Fargate maximum) for an origin
        # archive and one shard's frames. No retry (On-Demand, hours).
        jd = self._fargate_job(
            "DatasetImport",
            role,
            4,
            16384,
            pins.DATASET_IMPORT_PIP,
            DATASET_IMPORT_FILES,
            '--lake "$QC_BUCKET" --restricted "$RESTRICTED_BUCKET"',
            DATASET_IMPORT_TIMEOUT,
            retry_attempts=1,
            disk_gib=200,
            ncore_if="IMPORT_NCORE",
            ncore_sets=DATASET_IMPORT_NCORE_SETS,
            environment={
                "IMPORT_TARGETS": ",".join(f"{t.region}={t.bucket}" for t in self._export_targets),
                "IMPORT_CAMERA_SOURCE": "anonymised" if anonymise else "origin",
            },
            secrets=secrets,
        )
        if secrets and self._secrets_key:  # Batch grants GetSecretValue to the execution role; the key is SecretsKey
            self._containers["DatasetImport"].execution_role.add_to_principal_policy(secrets_key_decrypt(self, arn))
        cdk.CfnOutput(self, "DatasetImportJobQueue", value=queue.job_queue_name)
        ssm_contract.publish_all(
            self,
            "ingest",
            {
                "dataset-import-job-queue": queue.job_queue_name,
                "dataset-import-job-definition": jd.job_definition_name,
            },
        )

    # ------------------------------------------------------------------
    # The GPU Batch hosts and queues of the anonymisation and the auto captions
    # ------------------------------------------------------------------
    def _gpu_queue(
        self,
        vpc: ec2.IVpc,
        prefix: str,
        sg_description: str,
        instance_types: list[str],
        disk_gib: int,
        stage_tag: str,
        latest_ami: Duration | None = None,
    ) -> tuple[batch.JobQueue, batch.JobQueue]:
        """The GPU hosts and the on-demand <prefix>Queue and Spot <prefix>QueueSpot of a machine with first="ondemand".
        The names keep the <prefix>Queue prefix of BATCH_QUEUE_PREFIXES (PhysicalAiAutoOps failure alerts). latest_ami:
        the CEs take the newest ECS GPU AMI at each update, and a running job gets this time to end (None: keep the
        first AMI)."""
        sg = ec2.SecurityGroup(self, f"{prefix}Sg", vpc=vpc, allow_all_outbound=False, description=sg_description)
        sg.add_egress_rule(ec2.Peer.any_ipv4(), ec2.Port.tcp(443), "HTTPS")
        # An explicit IMDS hop limit of 1: the job container runs third-party code and must not reach the host role.
        # So run.json cannot record the instance type (the Batch CE name replaces it).
        lt = ec2.LaunchTemplate(
            self,
            f"{prefix}Lt",
            require_imdsv2=True,
            http_put_response_hop_limit=1,
            block_devices=[
                ec2.BlockDevice(
                    device_name="/dev/xvda",
                    # as the GPU runners (image pulls, torch wheels)
                    volume=ec2.BlockDeviceVolume.ebs(
                        disk_gib,
                        volume_type=ec2.EbsDeviceVolumeType.GP3,
                        encrypted=True,
                        iops=ROOT_IOPS,
                        throughput=ROOT_THROUGHPUT,
                    ),
                )
            ],
        )
        host_role = iam.Role(
            self,
            f"{prefix}HostRole",
            assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
            managed_policies=[
                iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AmazonEC2ContainerServiceforEC2Role"),
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSSMManagedInstanceCore"),
            ],
        )
        # Close the ssm:GetParameter(s) on "*" of the managed policy (the hosts read no parameters)
        ssm_contract.deny_parameter_reads(host_role, host=True)
        ce_spot, ce_od = gpu_ce_pair(
            self,
            f"{prefix}CeSpot",
            f"{prefix}CeOnDemand",
            stage_tag,
            vpc=vpc,
            vpc_subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS),
            security_groups=[sg],
            instance_types=[ec2.InstanceType(t) for t in instance_types],
            launch_template=lt,
            instance_role=host_role,
            maxv_cpus=16,  # caps the billing rate during many uploads
            minv_cpus=0,
            **({"update_to_latest_image_version": True, "update_timeout": latest_ami} if latest_ami else {}),
        )
        # On-Demand first: Batch moves a job to the next CE only when the first reaches maxv, not when it gets no
        # capacity, so Spot first could stall the upload chain without g6 Spot capacity. The machine tries on-demand,
        # then Spot, then waits and tries again.
        return (
            capacity_queue(self, f"{prefix}Queue", ce_od, ONDEMAND_CAPACITY_WAIT),
            capacity_queue(self, f"{prefix}QueueSpot", ce_spot, SPOT_CAPACITY_WAIT),
        )

    # ------------------------------------------------------------------
    # Stage 2 face and licence plate anonymisation (-c anonymise=true; docs/design/anonymisation.md)
    # EgoBlur Gen2 on GPU Batch writes the blurred mp4 to anonymised/, then the .anon.json that starts split. A failed
    # job writes no .anon.json (fail closed).
    # ------------------------------------------------------------------
    def _anonymise(
        self, vpc: ec2.IVpc, sha: dict[str, str], recordings: bool
    ) -> tuple[batch.JobQueue, batch.JobQueue, batch.EcsJobDefinition, object]:
        solution_adoption_metrics.tag(self, "anonymise")
        # One L4 24GB; maxv 16 = up to 4 x g6.xlarge or 2 x g6.2xlarge. 100GB for the torch and CUDA wheels, the image
        # and the temporary videos.
        od_queue, spot_queue = self._gpu_queue(
            vpc,
            "Anonymise",
            "Anonymise GPU hosts: no ingress, egress 443 only (ECS / ECR / S3 / pip)",
            list(ANONYMISE_BATCH_TYPES),
            100,
            "2",
        )

        # Per prefix, no delete, no SSM. It reads anonymised/ for the outputs' ETag and version in run.json, and calls
        # DescribeJobs for the claim's proof that an attempt stopped.
        role = iam.Role(
            self,
            "AnonymiseJobRole",
            role_name=fixed_role_name("ingest", "anonymise", self.region),
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
        )
        self._restricted_job(role, "anonymise")
        restricted_grant(
            role,
            self.restricted,
            read=[
                "validated/*.mp4.qc.json",
                "raw/*.mp4",
                *(["extracted/*/cameras/*.mp4"] if recordings else []),
                run_write_prefix("anonymise"),
            ],
            write=[run_write_prefix("anonymise")],
        )
        # catalog/sources/*: the source record's private_places gives the class of the video (anonymise.py out_class)
        for prefix in ("models/anonymise/*", "anonymised/*"):
            self.bucket.grant_read(role, prefix)
        role.add_to_policy(
            iam.PolicyStatement(actions=["s3:GetObject"], resources=[self.bucket.arn_for_objects("catalog/sources/*")])
        )
        self.bucket.grant_put(role, "anonymised/*")
        role.add_to_policy(iam.PolicyStatement(actions=[STOPPED_PROOF["batch"]], resources=["*"]))

        # The key check matches the EventBridge pattern and rejects '..'. Check the sha256 of the models (TorchScript
        # runs code when it loads) and self-test images before the large pip install. Only the BucketDeployment writes
        # the code prefix.
        models = f"s3://$BUCKET/{ANON_MODEL_PREFIX}"
        files = {"face.jit": sha["face"], "lp.jit": sha["lp"], **pins.ANON_SELFTEST_SHA256}
        bootstrap = (
            'set -eu; K="$ANON_QC_KEY"; '
            'case "$K" in validated/*.mp4.qc.json) ;; *) echo "unexpected key: $K"; exit 2 ;; esac; '
            'case "$K" in *..*) echo "unexpected key: $K"; exit 2 ;; esac; '
            + pins.pip_install(pins.INGEST_CAPTION_PIP)
            + " && mkdir -p /tmp/models && "
            + "".join(f'aws s3 cp "{models}{name}" /tmp/models/{name} --quiet && ' for name in files)
            + "printf '%s  %s\\n' "
            + " ".join(f"{h} /tmp/models/{name}" for name, h in files.items())
            + " | sha256sum -c --quiet - && "
            + pins.pip_install(pins.ANON_PIP)
            + " && "
            + pins.pip_install(pins.ANON_NODEPS_PIP, no_deps=True)
            + " && "
            f'aws s3 cp "s3://$BUCKET/{CODE_PREFIX}run_anonymise.sh" /tmp/run_anonymise.sh --quiet && '
            f'aws s3 cp "s3://$BUCKET/{CODE_PREFIX}anonymise.py" /tmp/anonymise.py --quiet && '
            # anonymise.py imports split.py, which loads the fence and run records
            + "".join(
                f'aws s3 cp "s3://$BUCKET/{CODE_PREFIX}{f}" /tmp/{f} --quiet && '
                for f in ("split.py", *CATALOG_FILES, "stages.py", "run_paths.sh")
            )
            + f'ANON_MODELS_DIR=/tmp/models ANON_MODELS_URI="{models.rstrip("/")}" '
            f"ANON_FACE_SHA256={sha['face']} ANON_LP_SHA256={sha['lp']} exec bash /tmp/run_anonymise.sh"
        )
        container = batch.EcsEc2ContainerDefinition(
            self,
            "AnonymiseContainer",
            image=ecs.ContainerImage.from_registry(pins.PYTHON_312_SLIM),
            command=["bash", "-c", bootstrap],
            cpu=3,  # fits on g6.xlarge (4 vCPUs) too
            memory=Size.gibibytes(12),  # leaves the ECS reserve of a 16GiB instance
            gpu=1,
            job_role=role,
            logging=self._job_logging("Anonymise"),
            environment={
                "BUCKET": self.bucket.bucket_name,
                "RESTRICTED_BUCKET": self.restricted[0],
                "AWS_DEFAULT_REGION": self.region,
            },
        )
        job_def = batch.EcsJobDefinition(
            self,
            "AnonymiseJobDef",
            propagate_tags=True,
            container=container,
            timeout=ANONYMISE_TIMEOUT,  # billing guard
            retry_attempts=2,
            retry_strategies=[
                batch.RetryStrategy.of(batch.Action.RETRY, batch.Reason.SPOT_INSTANCE_RECLAIMED),
                batch.RetryStrategy.of(batch.Action.EXIT, batch.Reason.custom(on_reason="*")),
            ],
        )
        # run_anonymise.sh derives its run ID from the event's time and ID
        machine = stage_machine.batch_job_machine(
            self,
            "Anonymise",
            "pai-auto-anonymise",
            job_def=self.format_arn(
                service="batch", resource="job-definition", resource_name=job_def.job_definition_name
            ),
            job_def_name=job_def.job_definition_name,
            queues=(spot_queue.job_queue_arn, od_queue.job_queue_arn),
            env={"ANON_QC_KEY": "$.args.key", "PAI_EVENT_TIME": "$.args.time", "PAI_EVENT_ID": "$.args.id"},
            defaults={"key": "", "time": "", "id": ""},
            stage="2",
            job_tags=self._job_tags,
            job_timeout=ANONYMISE_TIMEOUT,
            first="ondemand",
        )
        cdk.CfnOutput(self, "AnonymiseJobQueue", value=od_queue.job_queue_name)
        return od_queue, spot_queue, job_def, machine

    # ------------------------------------------------------------------
    # Stage 3b captions (off with -c autoCaption=false): a drive's clips.json starts one GPU Batch job per drive, which
    # captions the clips of the first CAPTION_WINDOWS windows. pai launch caption starts the same machine. The tags
    # come from PhysicalAiAutoSearch (-c searchTags=true) or this job (-c captionTags=true), never from both.
    # ------------------------------------------------------------------
    def _auto_caption(self, vpc: ec2.IVpc) -> tuple[batch.JobQueue, batch.JobQueue, batch.EcsJobDefinition]:
        solution_adoption_metrics.tag(self, "auto-caption")
        if self._caption_tags:
            solution_adoption_metrics.tag(self, "caption-tags")
        # L4 24GB / L40S 48GB: Cosmos Reason (Reason1-7B) fits in bf16; maxv 16 = up to 2 x g6.2xlarge or 4 x
        # g6e.xlarge. 200GB: torch, the model and the image do not fit the default 30GB root. The newest ECS GPU AMI:
        # the image's CUDA group needs a driver that an old AMI lacks. A job that runs during an update gets its time
        # limit to end (at most CE_UPDATE_TIMEOUT_MAX); it keeps its stored chunks (docs/design/cache-fill.md D13).
        od_queue, spot_queue = self._gpu_queue(
            vpc,
            "Caption",
            "Auto-caption GPU hosts: no ingress, egress 443 only (ECS / ECR / S3 / HF / pip)",
            list(CAPTION_BATCH_TYPES),
            200,
            "3b",
            latest_ami=Duration.minutes(min(self._caption_timeout.to_minutes(), CE_UPDATE_TIMEOUT_MAX.to_minutes())),
        )

        # Per prefix, no delete. No HF token: the pinned model is not gated.
        role = iam.Role(self, "CaptionJobRole", assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"))
        for prefix in (f"{CODE_PREFIX}*", FENCE_PREFIX):
            self.bucket.grant_read(role, prefix)
        role.add_to_policy(lake_clips_read(self, self.bucket.bucket_arn))
        # A caption gets the class of its clip (caption.py clip_class)
        role.add_to_policy(lake_clip_class_read(self.bucket.bucket_arn))
        # The text guardrail's word lists: the job checks every text before it stores it
        for m in lake_models().values():
            self.bucket.grant_read(role, m["key"])
        self.bucket.grant_put(role, CAPTIONS_PREFIX)
        if self._caption_tags:
            # It reads an earlier tags file through the clips read above, with its condition.
            self.bucket.grant_put(role, TAGS_PREFIX)
        for p in run_read_prefixes("caption"):  # run.json lists the run prefixes
            self.bucket.grant_read(role, p)
        self.bucket.grant_put(role, run_write_prefix("caption"))  # the layout form only
        # The register record of its derived run ID (write-once: DenyRegisterOverwrite). The read compares an earlier
        # attempt's record.
        self.bucket.grant_read(role, "catalog/runs/*")
        self.bucket.grant_put(role, "catalog/runs/*")
        # Its runs' status records (run_manifest.sh claims and finishes them with If-Match), and the earlier job of a
        # run for the claim's proof that it stopped
        self.bucket.grant_read(role, status_prefix("caption") + "*")
        self.bucket.grant_put(role, status_prefix("caption") + "*")
        role.add_to_policy(iam.PolicyStatement(actions=[STOPPED_PROOF["batch"]], resources=["*"]))

        # The key check matches the EventBridge pattern and rejects '..'. caption.py takes only a drive's clips.json.
        bootstrap = (
            'set -eu; K="$CAPTION_INDEX_KEY"; '
            'case "$K" in clips/*/clips.json) ;; *) echo "unexpected key: $K"; exit 2 ;; esac; '
            'case "$K" in *..*) echo "unexpected key: $K"; exit 2 ;; esac; '
            + pins.pip_install(pins.INGEST_CAPTION_PIP)
            + " && mkdir -p /home/ubuntu && "
            f'aws s3 cp "s3://$BUCKET/{CODE_PREFIX}run_caption.sh" /opt/run_caption.sh --quiet && '
            'CLIPS_INDEX="$K" exec bash /opt/run_caption.sh'
        )
        # PYTHON_312_SLIM with the text guardrail's environment, which PhysicalAiAutoLakeCacheFill pushes at its pinned
        # tag. No repository policy: only this job's execution role pulls. A cache: a destroy deletes it with its
        # images (docs/design/cache-fill.md D5).
        self.caption_image_tag = pins.caption_image()["tag"]
        repo = ecr.Repository(
            self,
            "CaptionImageCache",
            repository_name=pins.CAPTION_IMAGE_REPO,
            encryption=ecr.RepositoryEncryption.KMS,
            image_tag_mutability=ecr.TagMutability.IMMUTABLE,
            image_scan_on_push=True,
            lifecycle_rules=[
                ecr.LifecycleRule(
                    rule_priority=1,
                    tag_status=ecr.TagStatus.TAGGED,
                    tag_pattern_list=[self.caption_image_tag],
                    max_image_count=1,
                    description=f"keep the pinned {self.caption_image_tag}",
                ),
                ecr.LifecycleRule(rule_priority=2, max_image_count=2),
            ],
            removal_policy=RemovalPolicy.DESTROY,
            empty_on_delete=True,
        )
        container = batch.EcsEc2ContainerDefinition(
            self,
            "CaptionContainer",
            # An immutable tag, no digest: the account's build makes the image. The binding grants the pull.
            image=ecs.ContainerImage.from_ecr_repository(repo, self.caption_image_tag),
            command=["bash", "-c", bootstrap],
            cpu=3,  # fits on g6e.xlarge (4 vCPUs) too
            memory=Size.gibibytes(24),  # leaves the ECS reserve of a 32GiB instance
            gpu=1,
            job_role=role,
            logging=self._job_logging("Caption"),
            # PIN_*: the model commit and pip versions (as pins.env); run_caption.sh fails without them.
            environment={
                "BUCKET": self.bucket.bucket_name,
                "AWS_DEFAULT_REGION": self.region,
                **pins.runtime_env("ingest"),
                **({"TAGS": "1"} if self._caption_tags else {}),
                # The completion wait of the run that the job registers from its event
                "CAPTION_TIMEOUT_MIN": str(int(self._caption_timeout.to_minutes())),
                # [stages.captions] windows (0: every window), unless MAX_CLIPS (launch caption --max-clips) gives them
                "CAPTION_WINDOWS": str(self._caption_windows),
            },
        )
        job_def = batch.EcsJobDefinition(
            self,
            "CaptionJobDef",
            propagate_tags=True,
            container=container,
            timeout=self._caption_timeout,  # billing guard
            retry_attempts=2,
            retry_strategies=[
                batch.RetryStrategy.of(batch.Action.RETRY, batch.Reason.SPOT_INSTANCE_RECLAIMED),
                batch.RetryStrategy.of(batch.Action.EXIT, batch.Reason.custom(on_reason="*")),
            ],
        )

        # The event's key, time and ID (run_caption.sh derives the run ID), or the run ID of pai launch caption. An
        # event has no tags_only, max_clips or force, so the job captions the first CAPTION_WINDOWS windows and keeps
        # what is done.
        machine = stage_machine.batch_job_machine(
            self,
            "Caption",
            "pai-auto-caption",
            job_def=self.format_arn(
                service="batch", resource="job-definition", resource_name=job_def.job_definition_name
            ),
            job_def_name=job_def.job_definition_name,
            queues=(spot_queue.job_queue_arn, od_queue.job_queue_arn),
            env={
                "CAPTION_INDEX_KEY": "$.args.key",
                "PAI_EVENT_TIME": "$.args.time",
                "PAI_EVENT_ID": "$.args.id",
                "RUN_ID": "$.args.run_id",
                "TAGS_ONLY": "$.args.tags_only",
                "MAX_CLIPS": "$.args.max_clips",
                "FORCE": "$.args.force",
            },
            defaults={"key": "", "time": "", "id": "", "tags_only": "", "max_clips": "", "force": ""},
            stage="3b",
            job_tags=self._job_tags,
            job_timeout=self._caption_timeout,
            first="ondemand",
        )
        # One job per drive: only split.py's clips.json (created once) starts it, never a clip or a sidecar
        self._on_object_created_start("OnClipsIndex", ["clips/*/clips.json"], machine)
        cdk.CfnOutput(self, "CaptionJobQueue", value=od_queue.job_queue_name)
        self.caption_machine = machine
        return od_queue, spot_queue, job_def
