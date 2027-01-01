"""OrchestrationStack: Step Functions as the execution layer of the GPU stages (-c orchestration=true;
docs/orchestration.md).

A stage machine runs one stage on the backend (ec2, batch, hyperpod) that its input selects (ADR-004). The pipeline
machines start their children only with params and run IDs that a Lambda state checked or derived, never with the
raw input. A runner failure is never submitted again, because that would run the whole GPU job again.
"""

import atexit
import json
import shutil
import tempfile
from pathlib import Path

from aws_cdk import (
    ArnFormat,
    CfnOutput,
    Duration,
    Size,
    Stack,
    aws_batch as batch,
    aws_cloudwatch as cw,
    aws_ec2 as ec2,
    aws_cloudwatch_actions as cw_actions,
    aws_events as events,
    aws_ecs as ecs,
    aws_events_targets as targets,
    aws_iam as iam,
    aws_lambda as _lambda,
    aws_logs as logs,
    aws_s3_assets as s3_assets,
    aws_scheduler as scheduler,
    aws_sns as sns,
    aws_stepfunctions as sfn,
    aws_stepfunctions_tasks as tasks,
)
from constructs import Construct

from stacks import cost_tags, layout, pins, solution_adoption_metrics, ssm_contract, stage_machine
from stacks.base_stack import ALPASIM_MODELS_PREFIX, SCENE_MAPS_READ, grant_status_records
from stacks.datalake_stack import DATALAKE_KEY_ALIAS
from stacks.launch_template import pass_runner_roles, runner_launch_statements
from stacks.network import Attach, Shared, vpc as network_vpc
from stacks.sfn_runner import stages as gpu_stages
from stacks.ssm_contract import pascal
from stacks.stage_machine import BATCH_ATTEMPTS, CAPACITY_BACKOFF_S, CAPACITY_BUDGET

# tests/test_cache_supplychain.py reads these from this module
from stacks.stage_machine import CAPACITY_REASON, ONDEMAND_ATTEMPTS, SPOT_RECLAIM_REASON, STALL_REASON  # noqa: F401
from stacks.storage import Store

# bin/pipeline-run.sh checks that rounds x the time of one job stay below it.
TRANSFER_EXECUTION_HOURS = 72

# --- Per-stage state machines (backend choice) ---------------------------------------------------------------
# The launch templates that always exist (app.py adds the gated runners' stages)
DEFAULT_EC2_STAGES = ["transfer", "nurec", "nurec-render", "nurec-serve", "alpasim", "alpagym", "alpasim-env"]
# stage -> (the job definition's contract key, the queue)
BATCH_JOB_DEFS = {
    "nurec": ("nurec-av-job-definition", "gpu"),
    "alpasim": ("alpasim-job-definition", "gpu"),
    "transfer": ("transfer-job-definition", "transfer"),
}
BATCH_ECS_CONTAINER = {"nurec": "runner"}  # NuRecAvBatch is multi-container (ecsProperties)
# Concurrent GPU instances that Step Functions launches (-c orchestrationMaxRunning)
DEFAULT_MAX_RUNNING = 4
EC2_BOOT_WAIT_S = 180  # until the first check after the launch
EC2_POLL_S = 120  # the longest Transfer uses about 1/5 of the 25,000 events of Standard
HYPERPOD_POLL_S = 300
# Relaunches after a lost instance: the same limit as bin/run-gpu.sh
EC2_SPOT_RELAUNCHES = gpu_stages.SPOT_RELAUNCHES
# CheckOutputs does not retry these (handler.py exceptions and the Lambda timeout)
CHECK_OUTPUTS_FINAL = ("OutputsMissing", "RunnerFailed", "StateUnreadable", "InvalidInput", "Sandbox.Timedout")
TOO_MANY_RUNNERS_WAIT = Duration.minutes(10)
TOO_MANY_RUNNERS_ATTEMPTS = 12
# A throttled RunInstances (first wait s, backoff, attempts), with full jitter so that the launches of one burst do not
# retry together
EC2_THROTTLE_RETRY = (15, 2, 5)
IMPROVE_LOOP_NAME = "pai-auto-improve-loop"
LIBRARY_NAME = "pai-auto-alpasim-library"
LIBRARY_REPORT_JOB = "pai-auto-alpasim-library-report"  # the Report job's definition and queue
# The scheduled Outer loop (-c flywheelSchedule=true; scripts/flywheel/outer.py)
OUTER_NAME = "pai-auto-flywheel-outer"
OUTER_JOB = "pai-auto-flywheel-outer"
OUTER_STATE = "state/flywheel-outer/"  # outer.py plan writes the library's input here
OUTER_LABEL = "flywheel-outer"  # the RunLabel (outer.py LABEL)
OUTER_MAX_PARALLEL = 2  # launches at a time after the canary
DEFAULT_OUTER_CRON = "cron(0 3 * * ? *)"  # [tools.flywheel] schedule_cron
DEFAULT_OUTER_MAX_LAUNCHES = 10
REPO = Path(__file__).resolve().parent.parent
# The records that the runner Lambda allocates for a start without IDs
CATALOG_TEMPLATES = ("register", "status", "pipeline")


def catalog_prefix(template: str) -> str:
    key = layout.TEMPLATES[template].key
    return key[: key.index("{")].rsplit("/", 1)[0] + "/"


def runner_code() -> str:
    """The runner Lambda's folder, made at synth from stages.runner_files() (the files of the published digest).
    Deleted after the synth."""
    d = Path(tempfile.mkdtemp(prefix="pai-sfn-runner-"))
    atexit.register(shutil.rmtree, d, True)
    for src in gpu_stages.runner_files(REPO):
        shutil.copyfile(REPO / src, d / Path(src).name)
    return str(d)


# At their checkout paths, so that the Report job finds stacks/ and containers/. The contract holds their digest.
REPORT_FILES = gpu_stages.LIBRARY_REPORT_FILES
# The Report job's files, and bin/flywheel.py with what it loads. No pins/: bin/flywheel.py loads stacks/pins.py only
# for the Spec.
OUTER_FILES = (
    *REPORT_FILES,
    "scripts/flywheel/outer.py",
    "bin/flywheel.py",
    "scripts/flywheel/registry.py",
    "scripts/flywheel/spec.py",
    "scripts/flywheel/mining.py",
    "scripts/flywheel/cycle.py",
    "scripts/flywheel/verdict.py",
    "scripts/lineage/run_diff.py",
    # the CLI's name (registry.py cli_name: core/repo.py reads pyproject.toml)
    "pipeline_cli/core/repo.py",
    "pyproject.toml",
)


def code_command(entry: str, install: bool = True) -> list[str]:
    """A code asset's Fargate job command: install the pins, fetch CODE_BUCKET/CODE_KEY, run python3 -I on entry.
    install=False: the image has boto3."""
    return [
        "bash",
        "-c",
        (pins.pip_install(pins.INGEST_CAPTION_PIP) + " && " if install else "")
        + "python3 -c \"import boto3,os,zipfile;boto3.client('s3').download_file(os.environ['CODE_BUCKET'],"
        "os.environ['CODE_KEY'],'/tmp/code.zip');zipfile.ZipFile('/tmp/code.zip').extractall('/tmp/code')\""
        f" && exec python3 -I /tmp/code/{entry}",
    ]


def report_code(files: tuple = REPORT_FILES, prefix: str = "pai-library-report-") -> str:
    """A job's code asset folder, made at synth with the files at their checkout paths. Deleted after the synth."""
    d = Path(tempfile.mkdtemp(prefix=prefix))
    atexit.register(shutil.rmtree, d, True)
    for src in files:
        (d / src).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / src, d / src)
    return str(d)


def runner_role_arn(scope: Construct, role: str) -> str:
    """A runner role's ARN from the SSM contract. A stage with its own role has its stack publish it."""
    return ssm_contract.read(scope, *gpu_stages.ROLE_CONTRACT[role])


def stage_timeout(stage: str, backends: list[str], guards: dict[str, int] | None = None) -> Duration:
    """The longest of the stage's backends, with the capacity waits and the Spot relaunches. guards: the effective
    billing guards (None: the defaults)."""
    guards = gpu_stages.guards({}) if guards is None else guards
    capacity_ec2 = sum(CAPACITY_BACKOFF_S) // 60 + 30  # the capacity retries (with the Lambda run time)
    runners = int(TOO_MANY_RUNNERS_WAIT.to_minutes()) * TOO_MANY_RUNNERS_ATTEMPTS
    minutes = []
    if "ec2" in backends or "hyperpod" in backends:
        wait = gpu_stages.max_wait_min(stage, guards) + (gpu_stages.HYPERPOD_QUEUE_MIN if "hyperpod" in backends else 0)
        minutes.append((1 + EC2_SPOT_RELAUNCHES) * wait + capacity_ec2 + runners + 30)
    if "batch" in backends:
        job_min = (
            gpu_stages.max_wait_min(stage, guards)
            if stage == "transfer"
            else gpu_stages.batch_timeout_min(stage, guards)
        )
        minutes.append(int(job_min * BATCH_ATTEMPTS + CAPACITY_BUDGET.to_minutes() + 30))
    return Duration.minutes(max(minutes))


class OrchestrationStack(Stack):
    def __init__(
        self,
        scope: Construct,
        cid: str,
        *,
        artifacts: Store,
        catalog: tuple,
        network: Attach | Shared,
        ec2_stages: list[str] | None = None,
        hyperpod: bool = False,
        data_lake_read: bool = False,
        alerts: bool = False,
        max_running: int = DEFAULT_MAX_RUNNING,
        project_tag: str = cost_tags.PROJECT_TAG,
        guards: dict[str, int] | None = None,
        outer: dict | None = None,
        **kw,
    ) -> None:
        """catalog: (bucket, Region, key ARN or None) of the home Region's data lake, for the records of derived IDs.
        network: the Report job's VPC. guards: the effective billing guards (None: the defaults). outer: {"cron",
        "max_launches"}, or None."""
        super().__init__(scope, cid, **kw)
        self._guards = gpu_stages.guards({}) if guards is None else dict(guards)
        self._artifacts = artifacts
        self._catalog = catalog
        self._network = network
        # The chain adds Component, Stage, RunId and RunLabel. The hosts get their compute environment's tags, with no
        # RunId.
        job_tags = {"Project": project_tag, **cost_tags.settings(self.node.root)}

        def contract(key: str) -> str:
            return ssm_contract.read(self, "gpu-batch", key)

        def queue_arn(key: str) -> str:
            return self.format_arn(service="batch", resource="job-queue", resource_name=contract(key))

        def job_def_arn(key: str) -> str:
            # No revision: the latest ACTIVE one, so a job definition update needs no deploy here
            return self.format_arn(service="batch", resource="job-definition", resource_name=contract(key))

        queues = {
            "gpu": (queue_arn("spot-job-queue-name"), queue_arn("ondemand-job-queue-name")),
            "transfer": (queue_arn("transfer-spot-job-queue-name"), queue_arn("transfer-ondemand-job-queue-name")),
        }
        job_defs = {
            k: job_def_arn(k) for k in ("nurec-av-job-definition", "alpasim-job-definition", "transfer-job-definition")
        }

        def gpu_stage(
            sid: str,
            job_def: str,
            pool: str,
            env: dict[str, str],
            *,
            stage: str,
            ecs_container: str | None = None,
            timeout_path: str | None = None,
            scope: Construct | None = None,
            run_id_path: str = "$.run_id",
            label_path: str = "$.args.label",
        ) -> sfn.Chain:
            """stage_machine.batch_capacity_chain on the queues of a pool (gpu, transfer) with the job tags."""
            return stage_machine.batch_capacity_chain(
                scope or self,
                sid,
                job_def,
                queues[pool],
                env,
                stage=stage,
                job_tags=job_tags,
                ecs_container=ecs_container,
                timeout_path=timeout_path,
                run_id_path=run_id_path,
                label_path=label_path,
            )

        def normalise(sid: str, defaults: dict, scope: Construct | None = None) -> sfn.Chain:
            return stage_machine.normalise(scope or self, sid, defaults)

        def run_ids(sid: str, kind: str) -> tasks.LambdaInvoke:
            """The loop's and transfer's first state (handler.py derive): it checks each child with the stage rules and
            gives $.ids (run IDs: the input's, else derived; the checked Batch env or the Map's jobs)."""
            ids = tasks.LambdaInvoke(
                self,
                f"{sid}RunIds",
                lambda_function=self.runner_function,
                payload_response_only=True,
                result_path="$.ids",
                payload=sfn.TaskInput.from_object(
                    {
                        "action": "derive",
                        "kind": kind,
                        "args": sfn.JsonPath.object_at("$.args"),
                        "execution": sfn.JsonPath.string_at("$$.Execution.Id"),
                        "start": sfn.JsonPath.string_at("$$.Execution.StartTime"),
                        "label": sfn.JsonPath.string_at("$.args.label"),
                    }
                ),
            )
            ids.add_catch(
                sfn.Fail(self, f"{sid}InvalidInput", error="InvalidInput", cause_path="$.error.Cause"),
                errors=["States.ALL"],
                result_path="$.error",
            )
            return ids

        def machine(mid: str, name: str, definition: sfn.IChainable, timeout: Duration) -> sfn.StateMachine:
            return stage_machine.machine(self, mid, name, definition, timeout)

        # ------------------------------------------------------------------
        # The per-stage machines and the pipelines on them
        # ------------------------------------------------------------------
        stage_sms = self._stage_machines(
            gpu_stage=gpu_stage,
            normalise=normalise,
            machine=machine,
            job_defs=job_defs,
            ec2_stages=list(ec2_stages) if ec2_stages is not None else list(DEFAULT_EC2_STAGES),
            hyperpod=hyperpod,
            data_lake_read=data_lake_read,
            max_running=max_running,
            project_tag=project_tag,
        )
        improve = self._improve_loop(normalise, machine, stage_sms, hyperpod=hyperpod)
        library = self._library(normalise, stage_sms["alpasim"], job_tags)
        outer_sm = self._outer(library, job_tags, outer, alerts, max_running) if outer else None

        # ------------------------------------------------------------------
        # Stage 6 -> 8: NuRec (AV) -> AlpaSim on the reconstructed scene
        # Input: "clip_id" or "dataset_s3", and "epochs", "cameras", "driver" (strings; empty = the runner's default).
        # The default driver vavam has research-only weights (NOTICE).
        # ------------------------------------------------------------------
        # Run IDs and env from LoopRunIds ($.ids), never from the input
        nurec = gpu_stage(
            "NuRec",
            job_defs["nurec-av-job-definition"],
            "gpu",
            {
                **{k: f"$.ids.batch.nurec.{k}" for k in (*gpu_stages.BATCH_ENV["nurec"], gpu_stages.REQUEST_ENV)},
                "RUN_ID": "$.ids.run_ids.nurec",
            },
            stage="6",
            ecs_container="runner",
            run_id_path="$.ids.run_ids.nurec",
        )
        alpasim = gpu_stage(
            "AlpaSim",
            job_defs["alpasim-job-definition"],
            "gpu",
            {
                # NUREC_RUN: the loop's NuRec
                **{k: f"$.ids.batch.alpasim.{k}" for k in (*gpu_stages.BATCH_ENV["alpasim"], gpu_stages.REQUEST_ENV)},
                "RUN_ID": "$.ids.run_ids.alpasim",
            },
            stage="8",
            run_id_path="$.ids.run_ids.alpasim",
        )
        loop_def = (
            normalise("Loop", {"clip_id": "", "dataset_s3": "", "cameras": "", "epochs": "", "driver": "vavam"})
            .next(run_ids("Loop", "loop"))
            .next(nurec)
            .next(alpasim)
            .next(sfn.Succeed(self, "LoopSucceeded", comment="the run folders of run_ids.nurec and run_ids.alpasim"))
        )
        # Per stage: the job time x the Batch attempts (Spot reclaims) + the capacity wait limit
        loop_timeout = Duration.minutes(
            (
                gpu_stages.batch_timeout_min("nurec", self._guards)
                + gpu_stages.batch_timeout_min("alpasim", self._guards)
            )
            * BATCH_ATTEMPTS
            + 2 * CAPACITY_BUDGET.to_minutes()
        )
        loop = machine("LoopStateMachine", "pai-auto-loop", loop_def, loop_timeout)

        # ------------------------------------------------------------------
        # Stage 5: Cosmos (Transfer 2.5) over many clips, max_parallel jobs at a time
        # Input: {"jobs": [{"clips", "input", "clip_id", "timeout_s"}, …], "preset", "max_parallel", "ncore_control"}
        # and an optional "clips_seconds". Several clips in one job load the model once (Batch jobs cannot use the
        # shared cache). TransferRunIds gives one Map item per job, with the timeout_s of run_transfer.sh's budget
        # formula. A failed job does not stop the others; at the end any failure fails the execution.
        # ------------------------------------------------------------------
        transfer = gpu_stage(
            "Transfer",
            job_defs["transfer-job-definition"],
            "transfer",
            {
                **{
                    k: f"$.v.batch.{k}"
                    for k in (
                        *gpu_stages.BATCH_ENV["transfer"],
                        *gpu_stages.BATCH_GUARD_ENV["transfer"],
                        gpu_stages.REQUEST_ENV,
                    )
                },
                "RUN_ID": "$.v.run_id",
            },
            stage="5",
            timeout_path="$.v.timeout_s",
            run_id_path="$.v.run_id",
            label_path="$.label",
        )
        item_ok = sfn.Pass(
            self,
            "ClipSucceeded",
            parameters={
                "clips.$": "$.v.batch.CLIPS",
                "clip_id.$": "$.v.batch.CLIP_ID",
                "run_id.$": "$.v.run_id",
                "status": "SUCCEEDED",
                "job.$": "$.Transfer",
            },
        )
        item_failed = sfn.Pass(
            self,
            "ClipFailed",
            parameters={
                "clips.$": "$.v.batch.CLIPS",
                "clip_id.$": "$.v.batch.CLIP_ID",
                "run_id.$": "$.v.run_id",
                "status": "FAILED",
            },
        )
        per_clip = sfn.Parallel(self, "TransferClip", result_path="$.result", output_path="$.result[0]")
        per_clip.branch(transfer.next(item_ok))
        per_clip.add_catch(item_failed, errors=["States.ALL"], result_path="$.error")
        fan_out = sfn.Map(
            self,
            "TransferClips",
            items_path="$.ids.jobs",
            max_concurrency_path="$.ids.max_parallel",
            item_selector={"v.$": "$$.Map.Item.Value", "label.$": "$.args.label"},
            result_path="$.results",
        )
        fan_out.item_processor(per_clip)
        any_failed = (
            sfn.Choice.jsonata(self, "AnyClipFailed")
            .when(
                sfn.Condition.jsonata("{% $count($states.input.results[status = 'FAILED']) > 0 %}"),
                sfn.Fail(
                    self,
                    "SomeClipsFailed",
                    error="TransferClipsFailed",
                    cause="one or more clips failed (see the execution output: each job's run_id)",
                ),
            )
            .otherwise(sfn.Succeed(self, "TransferSucceeded"))
        )
        transfer_def = (
            normalise("Transfer", {"jobs": [], "preset": "", "max_parallel": 2, "ncore_control": "preset"})
            .next(run_ids("Transfer", "transfer"))
            .next(fan_out)
            .next(any_failed)
        )
        transfer_sm = machine(
            "TransferStateMachine", "pai-auto-transfer", transfer_def, Duration.hours(TRANSFER_EXECUTION_HOURS)
        )

        batch_users = [
            (loop, ["nurec-av-job-definition", "alpasim-job-definition"], "gpu"),
            (transfer_sm, ["transfer-job-definition"], "transfer"),
        ]
        batch_users += [
            (stage_sms[st], [BATCH_JOB_DEFS[st][0]], BATCH_JOB_DEFS[st][1]) for st in BATCH_JOB_DEFS if st in stage_sms
        ]
        for sm, keys, pool in batch_users:
            stage_machine.grant_batch_sync(sm, list(queues[pool]), [contract(k) for k in keys])

        self._cleanup_rule([*stage_sms.values(), loop, transfer_sm, improve, library])
        self._alarms(
            {
                "pai-auto-loop": loop,
                "pai-auto-transfer": transfer_sm,
                **{f"pai-auto-stage-{k}": v for k, v in stage_sms.items()},
                IMPROVE_LOOP_NAME: improve,
                LIBRARY_NAME: library,
                **({OUTER_NAME: outer_sm} if outer_sm else {}),
            },
            alerts,
        )

        ssm_contract.publish_all(
            self,
            "orchestration",
            {
                "loop-state-machine-arn": loop.state_machine_arn,
                "transfer-state-machine-arn": transfer_sm.state_machine_arn,
                "improve-loop-state-machine-arn": improve.state_machine_arn,
                "alpasim-library-state-machine-arn": library.state_machine_arn,
                # `pipeline library` refuses a checkout with other Report code
                "alpasim-library-report-sha256": gpu_stages.library_report_sha256(REPO),
                # a stage start's plan warns when the checkout's differs: the deployed runner checks with its own rules
                "runner-code-sha256": gpu_stages.runner_sha256(REPO),
                # bin/deploy.sh asks --allow-standing-cost while this is absent
                **({"flywheel-outer-state-machine-arn": outer_sm.state_machine_arn} if outer_sm else {}),
                **{f"{k}-stage-state-machine-arn": v.state_machine_arn for k, v in stage_sms.items()},
            },
        )
        CfnOutput(self, "LoopStateMachineArn", value=loop.state_machine_arn)
        CfnOutput(self, "TransferStateMachineArn", value=transfer_sm.state_machine_arn)
        CfnOutput(
            self, "RunExample", value="`pipeline run --clip-id <uuid> | --dataset-s3 s3://… | --clips clips/<drive>/`"
        )
        CfnOutput(self, "ImproveLoopStateMachineArn", value=improve.state_machine_arn)
        CfnOutput(
            self,
            "StageExample",
            value="`launch nurec --clip-id <uuid> --backend ec2|batch`  (`--orch ec2` = direct EC2)",
        )

    # ======================================================================
    # Per-stage state machines
    # ======================================================================
    def _stage_machines(
        self,
        *,
        gpu_stage,
        normalise,
        machine,
        job_defs: dict[str, str],
        ec2_stages: list[str],
        hyperpod: bool,
        data_lake_read: bool,
        max_running: int,
        project_tag: str,
    ) -> dict[str, sfn.StateMachine]:
        """pai-auto-stage-<stage>. Input: {"backend", "params": {<runner env name>: "<value>"}, "types" (ec2 only),
        "run_id" (default: the execution name), "label"}. Output: {"stage", "backend", "run_id", "run_uri", "status"}.
        Validate keeps a ULID run_id, else derives one. Every success goes through CheckOutputs."""

        def base(key: str) -> str:
            return ssm_contract.read(self, "base", key)

        bucket_name, key_arn = self._artifacts.ref(self)
        self._bucket_name, self._key_arn = bucket_name, key_arn
        runner_lts = sorted({gpu_stages.STAGES[st]["lt"] for st in ec2_stages})
        lt_ids = {c: ssm_contract.read(self, c, "launch-template-id") for c in runner_lts}
        env = {
            "BUCKET": bucket_name,
            "SECRET_ARN": base("ngc-secret-arn"),
            "SUBNET_IDS": base("private-subnet-ids"),
            "MAX_RUNNING": str(max_running),
            "PROJECT_TAG": project_tag,
            "HYPERPOD": "1" if hyperpod else "0",
            # for the records of the run IDs that it derives
            "CATALOG_BUCKET": self._catalog[0],
            "CATALOG_REGION": self._catalog[1],
            "COST_TAGS": json.dumps(cost_tags.settings(self.node.root), sort_keys=True),
            # the billing guards that differ from the stages.py defaults ([stages.<stage>] guard_min)
            gpu_stages.CONTEXT_ENV: json.dumps(gpu_stages.guard_context(self._guards), sort_keys=True),
            **{gpu_stages.lt_env(st): lt_ids[gpu_stages.STAGES[st]["lt"]] for st in ec2_stages},
        }
        if data_lake_read:
            env["LAKE_BUCKET"] = base("data-lake-clips-bucket")
        fn = _lambda.Function(
            self,
            "Ec2Runner",
            description="Physical AI Step Functions: EC2 capacity fallback launch / completion poll / cleanup",
            runtime=_lambda.Runtime.PYTHON_3_13,
            architecture=_lambda.Architecture.ARM_64,
            handler="handler.handler",
            code=_lambda.Code.from_asset(runner_code(), exclude=["**/__pycache__", "*.pyc"]),
            timeout=Duration.minutes(5),
            memory_size=256,
            environment=env,
            log_group=logs.LogGroup(self, "Ec2RunnerLogs"),
        )
        self.runner_function = fn
        self._grant_runner(
            fn,
            ec2_stages=ec2_stages,
            lt_ids=lt_ids,
            bucket_name=bucket_name,
            key_arn=key_arn,
            hyperpod=hyperpod,
            project_tag=project_tag,
        )

        machines: dict[str, sfn.StateMachine] = {}
        self.stage_backends: dict[str, list[str]] = {}  # for ValidateImprove (this deployment's backends)
        for stage, spec in gpu_stages.STAGES.items():
            backends = [
                b
                for b in spec["backends"]
                if (b == "ec2" and stage in ec2_stages)
                or (b == "batch" and stage in BATCH_JOB_DEFS)
                or (b == "hyperpod" and hyperpod)
            ]
            if not backends:
                continue
            self.stage_backends[stage] = backends
            sc = Construct(self, f"Stage{pascal(stage)}")
            check = self._check_outputs(sc, fn, stage)

            def result(b: str, run_uri_path: str, since_path: str, sc=sc, check=check) -> sfn.Chain:
                # Keeps $.v; CheckOutputs reads $.result
                return sfn.Pass(
                    sc,
                    f"{pascal(b)}Result",
                    result_path="$.result",
                    parameters={"backend": b, "run_uri.$": run_uri_path, "since.$": since_path},
                ).next(check)

            defaults = sfn.Pass(
                sc,
                "Defaults",
                result_path="$.defaults",
                parameters={
                    "backend": backends[0],
                    "params": {},
                    "types": [],
                    "reservation": "",
                    "label": "",
                    "run_id.$": "$$.Execution.Name",
                },
            )
            merged = sfn.Pass(
                sc, "Input", parameters={"args.$": "States.JsonMerge($.defaults, $$.Execution.Input, false)"}
            )
            args = sfn.Pass(sc, "Args", parameters={"args.$": "$.args", "run_id.$": "$.args.run_id"})
            validate = tasks.LambdaInvoke(
                sc,
                "Validate",
                lambda_function=fn,
                payload_response_only=True,
                result_path="$.v",
                payload=sfn.TaskInput.from_object(
                    {
                        "action": "validate",
                        "stage": stage,
                        "backend": sfn.JsonPath.string_at("$.args.backend"),
                        "run_id": sfn.JsonPath.string_at("$.run_id"),
                        "params": sfn.JsonPath.object_at("$.args.params"),
                        "types": sfn.JsonPath.list_at("$.args.types"),
                        "reservation": sfn.JsonPath.string_at("$.args.reservation"),
                        "label": sfn.JsonPath.string_at("$.args.label"),
                        "execution": sfn.JsonPath.string_at("$$.Execution.Id"),
                        "start": sfn.JsonPath.string_at("$$.Execution.StartTime"),
                    }
                ),
            )
            validate.add_catch(
                sfn.Fail(sc, "InvalidInput", error="InvalidInput", cause_path="$.error.Cause"),
                errors=["States.ALL"],
                result_path="$.error",
            )
            run_id = sfn.Pass(sc, "RunId", input_path="$.v.run_id", result_path="$.run_id")
            choose = sfn.Choice(sc, "Backend?")
            # since: the start of the attempt, the window of CheckOutputs
            if "ec2" in backends:
                choose.when(
                    sfn.Condition.string_equals("$.args.backend", "ec2"),
                    self._ec2_branch(sc, fn, stage, result("ec2", "$.poll.run_uri", "$.launch.launched_at")),
                )
            if "batch" in backends:
                jd_key, pool = BATCH_JOB_DEFS[stage]
                benv = {
                    k: f"$.v.batch.{k}"
                    for k in (
                        *gpu_stages.BATCH_ENV[stage],
                        *gpu_stages.BATCH_GUARD_ENV.get(stage, ()),
                        gpu_stages.REQUEST_ENV,
                    )
                }
                benv["RUN_ID"] = "$.run_id"
                chain = gpu_stage(
                    pascal(stage),
                    job_defs[jd_key],
                    pool,
                    benv,
                    stage=gpu_stages.STAGES[stage]["stage_tag"],
                    ecs_container=BATCH_ECS_CONTAINER.get(stage),
                    timeout_path="$.v.timeout_s" if stage == "transfer" else None,
                    scope=sc,
                )
                choose.when(
                    sfn.Condition.string_equals("$.args.backend", "batch"),
                    chain.next(result("batch", "$.v.run_uri", "$$.Execution.StartTime")),
                )
            if "hyperpod" in backends:
                choose.when(
                    sfn.Condition.string_equals("$.args.backend", "hyperpod"),
                    self._hyperpod_branch(sc, fn, stage, result("hyperpod", "$.poll.run_uri", "$.hp.submitted_at")),
                )
            choose.otherwise(
                sfn.Fail(
                    sc,
                    "UnsupportedBackend",
                    error="UnsupportedBackend",
                    cause=f"{stage}: backend must be one of {backends}",
                )
            )
            definition = defaults.next(merged).next(args).next(validate).next(run_id).next(choose)
            machines[stage] = machine(
                f"Stage{pascal(stage)}StateMachine",
                f"pai-auto-stage-{stage}",
                definition,
                stage_timeout(stage, backends, self._guards),
            )
        return machines

    def _cleanup_rule(self, machines: list[sfn.StateMachine]) -> None:
        """A stopped, timed-out or failed execution -> the runner Lambda's cleanup: it terminates the execution's
        instances, cancels its HyperPod job and closes its allocated runs."""
        rule = events.Rule(
            self,
            "RunnerCleanup",
            description="Physical AI: terminate EC2 runners and cancel never-started runs of aborted / timed-out / "
            "failed stage and pipeline executions",
            event_pattern=events.EventPattern(
                source=["aws.states"],
                detail_type=["Step Functions Execution Status Change"],
                detail={
                    "status": ["ABORTED", "TIMED_OUT", "FAILED"],
                    "stateMachineArn": [m.state_machine_arn for m in machines],
                },
            ),
        )
        rule.add_target(targets.LambdaFunction(self.runner_function, retry_attempts=8))

    def _check_outputs(self, sc: Construct, fn: _lambda.IFunction, stage: str) -> tasks.LambdaInvoke:
        """After any backend's success: check this attempt's run.json and declared outputs, then Output -> Succeeded."""
        check = tasks.LambdaInvoke(
            sc,
            "CheckOutputs",
            lambda_function=fn,
            payload_response_only=True,
            result_path="$.check",
            payload=sfn.TaskInput.from_object(
                {
                    "action": "check_outputs",
                    "stage": stage,
                    "run_id": sfn.JsonPath.string_at("$.run_id"),
                    "params": sfn.JsonPath.object_at("$.v.params"),
                    "since": sfn.JsonPath.string_at("$.result.since"),
                }
            ),
        )
        # A retry gives the same check result or timeout. Order matters: this MaxAttempts 0 retrier comes first.
        check.add_retry(errors=list(CHECK_OUTPUTS_FINAL), max_attempts=0)
        check.add_retry(errors=["States.TaskFailed"], interval=Duration.seconds(30), backoff_rate=2, max_attempts=3)
        # The execution fails with the caught error's name
        check.add_catch(
            sfn.Fail(sc, "CheckOutputsFailed", error_path="$.error.Error", cause_path="$.error.Cause"),
            errors=["States.ALL"],
            result_path="$.error",
        )
        check.next(
            sfn.Pass(
                sc,
                "Output",
                parameters={
                    "stage": stage,
                    "backend.$": "$.result.backend",
                    "run_id.$": "$.run_id",
                    "status": "SUCCEEDED",
                    "run_uri.$": "$.result.run_uri",
                },
            )
        ).next(sfn.Succeed(sc, "Succeeded"))
        return check

    def _ec2_branch(self, sc: Construct, fn: _lambda.IFunction, stage: str, ok: sfn.IChainable) -> sfn.IChainable:
        """Launch with the capacity fallback -> wait for the end -> relaunch a lost instance up to EC2_SPOT_RELAUNCHES
        times."""
        init = sfn.Pass(sc, "Ec2Init", result=sfn.Result.from_object({"n": 0}), result_path="$.ec2Try")
        # Retry only errors that surely failed before the call: a retry after a call timeout can launch two instances
        launch = tasks.LambdaInvoke(
            sc,
            "Ec2Launch",
            lambda_function=fn,
            payload_response_only=True,
            retry_on_service_exceptions=False,
            result_path="$.launch",
            payload=sfn.TaskInput.from_object(
                {
                    "action": "launch",
                    "stage": stage,
                    "run_id": sfn.JsonPath.string_at("$.run_id"),
                    "params": sfn.JsonPath.object_at("$.v.params"),
                    "types": sfn.JsonPath.list_at("$.args.types"),
                    "reservation": sfn.JsonPath.string_at("$.args.reservation"),  # RESERVATION (cr-… or "")
                    "execution": sfn.JsonPath.string_at("$$.Execution.Id"),
                    "label": sfn.JsonPath.string_at("$.args.label"),
                    # the relaunch count (the user data's RUN_ATTEMPT = this + 1)
                    "attempt": sfn.JsonPath.number_at("$.ec2Try.n"),
                }
            ),
        )
        launch.add_retry(
            errors=["GpuCapacityExhausted"],
            interval=Duration.seconds(CAPACITY_BACKOFF_S[0]),
            backoff_rate=1.5,
            max_attempts=len(CAPACITY_BACKOFF_S),
        )
        launch.add_retry(
            errors=["TooManyRunners"],
            interval=TOO_MANY_RUNNERS_WAIT,
            backoff_rate=1,
            max_attempts=TOO_MANY_RUNNERS_ATTEMPTS,
        )
        launch.add_retry(
            errors=["Ec2Throttled"],
            interval=Duration.seconds(EC2_THROTTLE_RETRY[0]),
            backoff_rate=EC2_THROTTLE_RETRY[1],
            max_attempts=EC2_THROTTLE_RETRY[2],
            jitter_strategy=sfn.JitterType.FULL,
        )
        launch.add_retry(
            errors=["Lambda.TooManyRequestsException"], interval=Duration.seconds(30), backoff_rate=2, max_attempts=4
        )
        launch.add_catch(
            sfn.Fail(sc, "Ec2LaunchFailed", error="Ec2LaunchFailed", cause_path="$.error.Cause"),
            errors=["States.ALL"],
            result_path="$.error",
        )
        boot = sfn.Wait(sc, "Ec2Boot", time=sfn.WaitTime.duration(Duration.seconds(EC2_BOOT_WAIT_S)))
        poll = tasks.LambdaInvoke(
            sc,
            "Ec2Poll",
            lambda_function=fn,
            payload_response_only=True,
            result_path="$.poll",
            payload=sfn.TaskInput.from_object(
                {
                    "action": "poll",
                    "stage": stage,
                    "run_id": sfn.JsonPath.string_at("$.run_id"),
                    "instance_id": sfn.JsonPath.string_at("$.launch.instance_id"),
                    "launched_at": sfn.JsonPath.number_at("$.launch.launched_at"),
                    "wait_min": sfn.JsonPath.number_at("$.launch.wait_min"),
                }
            ),
        )
        # Short poll failures (throttling): retry. The billing guard still stops the instance.
        poll.add_retry(errors=["States.TaskFailed"], interval=Duration.seconds(60), backoff_rate=2, max_attempts=5)
        poll.add_catch(
            sfn.Fail(sc, "Ec2PollFailed", error="Ec2PollFailed", cause_path="$.error.Cause"),
            errors=["States.ALL"],
            result_path="$.error",
        )
        again = sfn.Wait(sc, "Ec2Wait", time=sfn.WaitTime.duration(Duration.seconds(EC2_POLL_S)))
        relaunch = sfn.Pass(
            sc, "Ec2Relaunch", result_path="$.ec2Try", parameters={"n.$": "States.MathAdd($.ec2Try.n, 1)"}
        )
        check = (
            sfn.Choice(sc, "Ec2Done?")
            .when(sfn.Condition.boolean_equals("$.poll.done", False), again)
            .when(sfn.Condition.string_equals("$.poll.status", "SUCCEEDED"), ok)
            .when(
                sfn.Condition.and_(
                    sfn.Condition.or_(
                        *(sfn.Condition.string_equals("$.poll.status", s) for s in gpu_stages.RELAUNCH_STATUSES)
                    ),
                    sfn.Condition.number_less_than("$.ec2Try.n", EC2_SPOT_RELAUNCHES),
                ),
                relaunch,
            )
            .when(
                sfn.Condition.string_equals("$.poll.status", "TIMED_OUT"),
                sfn.Fail(sc, "Ec2TimedOut", error="RunnerTimedOut", cause_path="$.poll.reason"),
            )
            .otherwise(sfn.Fail(sc, "Ec2Failed", error="RunnerFailed", cause_path="$.poll.reason"))
        )
        init.next(launch)
        launch.next(boot)
        boot.next(poll)
        poll.next(check)
        again.next(poll)
        relaunch.next(launch)
        return init

    def _hyperpod_branch(self, sc: Construct, fn: _lambda.IFunction, stage: str, ok: sfn.IChainable) -> sfn.IChainable:
        """A request into state/hyperpod/inbox/, which sfn_inbox.sh on the controller runs with sbatch. run.json shows
        the end."""
        submit = tasks.LambdaInvoke(
            sc,
            "HyperPodSubmit",
            lambda_function=fn,
            payload_response_only=True,
            result_path="$.hp",
            payload=sfn.TaskInput.from_object(
                {
                    "action": "submit_hyperpod",
                    "stage": stage,
                    "run_id": sfn.JsonPath.string_at("$.run_id"),
                    "params": sfn.JsonPath.object_at("$.v.params"),
                    "execution": sfn.JsonPath.string_at("$$.Execution.Id"),
                }
            ),
        )
        submit.add_catch(
            sfn.Fail(sc, "HyperPodSubmitFailed", error="HyperPodSubmitFailed", cause_path="$.error.Cause"),
            errors=["States.ALL"],
            result_path="$.error",
        )
        wait = sfn.Wait(sc, "HyperPodWait", time=sfn.WaitTime.duration(Duration.seconds(HYPERPOD_POLL_S)))
        poll = tasks.LambdaInvoke(
            sc,
            "HyperPodPoll",
            lambda_function=fn,
            payload_response_only=True,
            result_path="$.poll",
            payload=sfn.TaskInput.from_object(
                {
                    "action": "poll_run",
                    "stage": stage,
                    "run_id": sfn.JsonPath.string_at("$.run_id"),
                    "submitted_at": sfn.JsonPath.number_at("$.hp.submitted_at"),
                    "wait_min": sfn.JsonPath.number_at("$.hp.wait_min"),
                }
            ),
        )
        poll.add_retry(errors=["States.TaskFailed"], interval=Duration.seconds(60), backoff_rate=2, max_attempts=5)
        poll.add_catch(
            sfn.Fail(sc, "HyperPodPollFailed", error="HyperPodPollFailed", cause_path="$.error.Cause"),
            errors=["States.ALL"],
            result_path="$.error",
        )
        check = (
            sfn.Choice(sc, "HyperPodDone?")
            .when(sfn.Condition.boolean_equals("$.poll.done", False), wait)
            .when(sfn.Condition.string_equals("$.poll.status", "SUCCEEDED"), ok)
            .when(
                sfn.Condition.string_equals("$.poll.status", "TIMED_OUT"),
                sfn.Fail(sc, "HyperPodTimedOut", error="RunnerTimedOut", cause_path="$.poll.reason"),
            )
            .otherwise(sfn.Fail(sc, "HyperPodFailed", error="RunnerFailed", cause_path="$.poll.reason"))
        )
        submit.next(wait)
        wait.next(poll)
        poll.next(check)
        return submit

    def _grant_runner(
        self,
        fn: _lambda.Function,
        *,
        ec2_stages: list[str],
        lt_ids: dict[str, str],
        bucket_name: str,
        key_arn: str,
        hyperpod: bool,
        project_tag: str,
    ) -> None:
        """The EC2 backend Lambda's permissions (the shape of PhysicalAiAutoDesktop's DesktopTrigger)."""

        def arn(service: str, resource: str, name: str) -> str:
            return self.format_arn(service=service, resource=resource, resource_name=name)

        lt_arns = [arn("ec2", "launch-template", i) for i in lt_ids.values()]
        roles = sorted({gpu_stages.STAGES[st]["role"] for st in ec2_stages})
        role_arns = [runner_role_arn(self, r) for r in roles]
        # RunInstances only with the runner templates, the GPU subnets and SG, and Amazon AMIs; tags only at launch
        run = runner_launch_statements(
            self,
            lt_arns=lt_arns,
            subnet_ids=ssm_contract.read(self, "base", "private-subnet-ids"),
            sg_id=ssm_contract.read(self, "base", "gpu-sg-id"),
        )
        statements = [
            # Describe* has no resource-level permissions
            iam.PolicyStatement(
                sid="DescribeEc2",
                resources=["*"],
                actions=[
                    "ec2:DescribeInstances",
                    "ec2:DescribeSubnets",
                    "ec2:DescribeInstanceTypeOfferings",
                    "ec2:DescribeCapacityReservations",
                ],
            ),
            *run.values(),
            # Only reservations that the operator tagged for this deployment, not another workload's. The statements
            # above still bind the rest of the call.
            iam.PolicyStatement(
                sid="RunInReservations",
                actions=["ec2:RunInstances"],
                resources=[arn("ec2", "capacity-reservation", "*")],
                conditions={"StringEquals": {f"aws:ResourceTag/{gpu_stages.RESERVATION_TAG}": project_tag}},
            ),
            # Only what Step Functions launched, never the CLI's direct EC2 runs or the desktop
            iam.PolicyStatement(
                sid="TerminateOwnRunners",
                actions=["ec2:TerminateInstances"],
                resources=[arn("ec2", "instance", "*")],
                conditions={
                    "StringEquals": {"aws:ResourceTag/Project": project_tag},
                    "StringLike": {
                        "aws:ResourceTag/SfnExecution": self.format_arn(
                            service="states",
                            resource="execution",
                            resource_name="pai-auto-stage-*",
                            arn_format=ArnFormat.COLON_RESOURCE_NAME,
                        )
                    },
                },
            ),
            pass_runner_roles("PassRunnerRoles", role_arns),
            # The end check (run.json, the runner log) and Validate's preset check
            iam.PolicyStatement(
                sid="ReadRunManifests",
                actions=["s3:GetObject"],
                resources=[f"arn:{self.partition}:s3:::{bucket_name}/runs/*"],
            ),
            iam.PolicyStatement(sid="DecryptRunManifests", actions=["kms:Decrypt"], resources=[key_arn]),
            # Key names only: to tell "missing" from "unreadable" after a 403, and for the declared outputs and the
            # unused run IDs
            iam.PolicyStatement(
                sid="ListRunState",
                actions=["s3:ListBucket"],
                resources=[f"arn:{self.partition}:s3:::{bucket_name}"],
                conditions={
                    "StringLike": {
                        "s3:prefix": [
                            "runs/*",
                            *(
                                ["state/hyperpod/rejected/*", "state/hyperpod/failed/*", "state/hyperpod/jobs/*"]
                                if hyperpod
                                else []
                            ),
                        ]
                    }
                },
            ),
            # The concurrent instance limit's slots (conditional writes): run and instance IDs only
            iam.PolicyStatement(
                sid="RunnerSlots",
                actions=["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
                resources=[f"arn:{self.partition}:s3:::{bucket_name}/state/orchestration/runner-slots/*"],
            ),
            iam.PolicyStatement(sid="EncryptRunnerState", actions=["kms:GenerateDataKey"], resources=[key_arn]),
            # The improve loop's verdict run (If-None-Match). The children's runs are their runners'.
            iam.PolicyStatement(
                sid="ImproveVerdictRecords",
                actions=["s3:PutObject"],
                resources=[f"arn:{self.partition}:s3:::{bucket_name}/runs/stage=improve/*"],
            ),
        ]
        if hyperpod:
            solution_adoption_metrics.tag(self, "hyperpod")
            statements += [
                iam.PolicyStatement(
                    sid="HyperPodInbox",
                    actions=["s3:PutObject"],
                    resources=[
                        f"arn:{self.partition}:s3:::{bucket_name}/state/hyperpod/inbox/*",
                        f"arn:{self.partition}:s3:::{bucket_name}/state/hyperpod/cancel/*",
                    ],
                ),
                # The markers of sfn_inbox.sh (rejected requests) and sbatch_alpagym.sh (jobs that ended before
                # run.json): poll_run fails before the wait limit
                iam.PolicyStatement(
                    sid="HyperPodFailureMarkers",
                    actions=["s3:GetObject"],
                    resources=[
                        f"arn:{self.partition}:s3:::{bucket_name}/state/hyperpod/rejected/*",
                        f"arn:{self.partition}:s3:::{bucket_name}/state/hyperpod/failed/*",
                    ],
                ),
                # sfn_inbox.sh's job records: a final SLURM state without run.json fails at once
                iam.PolicyStatement(
                    sid="HyperPodJobRecords",
                    actions=["s3:GetObject"],
                    resources=[f"arn:{self.partition}:s3:::{bucket_name}/state/hyperpod/jobs/*"],
                ),
            ]
        for st in statements:
            fn.add_to_role_policy(st)
        # For a start without IDs the Lambda allocates as pai launch does: If-None-Match, the tag pai-pii=none, and a
        # read that finds an earlier try's own record. The register is write-once. The cleanup cancels unclaimed runs
        # with If-Match. No delete. A managed policy: the role's inline policy is
        # limited to 10,240 characters.
        bucket, region, lake_key = self._catalog
        cond: dict = {"StringEquals": {"kms:ViaService": f"s3.{region}.amazonaws.com"}}
        if lake_key is None:  # by alias: the home Region's SSM contract is not read here
            cond["ForAnyValue:StringEquals"] = {"kms:ResourceAliases": DATALAKE_KEY_ALIAS}
        iam.ManagedPolicy(
            self,
            "Ec2RunnerCatalogPolicy",
            description="Physical AI Step Functions EC2 runner: the run records of the IDs that it derives",
            roles=[fn.role],
            statements=[
                iam.PolicyStatement(
                    sid="CatalogRecords",
                    actions=["s3:GetObject", "s3:PutObject", "s3:PutObjectTagging"],
                    resources=[f"arn:{self.partition}:s3:::{bucket}/{catalog_prefix(t)}*" for t in CATALOG_TEMPLATES],
                ),
                iam.PolicyStatement(
                    sid="CatalogKey",
                    actions=["kms:Decrypt", "kms:GenerateDataKey"],
                    conditions=cond,
                    resources=[
                        lake_key or self.format_arn(service="kms", region=region, resource="key", resource_name="*")
                    ],
                ),
            ],
        )
        # The input checks of Validate (reads only). As for the instance-type allowlist below, they are in a separate
        # managed policy, so the role's default policy still fits when the gates add stages and markers.
        iam.ManagedPolicy(
            self,
            "Ec2RunnerInputChecksPolicy",
            description="Physical AI Step Functions EC2 runner: read-only checks of the runner inputs and deployed scripts",
            roles=[fn.role],
            statements=[
                # validate checks that the inputs exist before any GPU starts, as run-gpu.sh does
                iam.PolicyStatement(
                    sid="CheckRunnerInputs",
                    actions=["s3:GetObject"],
                    resources=[
                        f"arn:{self.partition}:s3:::{bucket_name}/clips/*",
                        f"arn:{self.partition}:s3:::{bucket_name}/datasets/*",
                        f"arn:{self.partition}:s3:::{bucket_name}/ncore/*",
                        f"arn:{self.partition}:s3:::{bucket_name}/{ALPASIM_MODELS_PREFIX}*",
                        f"arn:{self.partition}:s3:::{bucket_name}/{SCENE_MAPS_READ}",
                    ],
                ),
                iam.PolicyStatement(
                    sid="ListRunnerInputs",
                    actions=["s3:ListBucket"],
                    resources=[f"arn:{self.partition}:s3:::{bucket_name}"],
                    conditions={
                        "StringLike": {
                            "s3:prefix": ["datasets/*", "ncore/*", "runs/nurec/*", f"{ALPASIM_MODELS_PREFIX}*"]
                        }
                    },
                ),
                # So that a rejected HARNESS version does not run. Only the operator writes registry/.
                iam.PolicyStatement(
                    sid="ReadRegistryRecords",
                    actions=["s3:GetObject"],
                    resources=[f"arn:{self.partition}:s3:::{bucket_name}/{layout.registry_prefix()}*"],
                ),
                # validate checks that the presets are deployed
                iam.PolicyStatement(
                    sid="ReadTransferPresets",
                    actions=["s3:GetObject"],
                    resources=[f"arn:{self.partition}:s3:::{bucket_name}/{gpu_stages.PRESET_DIRS['transfer']}*"],
                ),
                iam.PolicyStatement(
                    sid="ReadCosmos3Presets",
                    actions=["s3:GetObject"],
                    resources=[f"arn:{self.partition}:s3:::{bucket_name}/{gpu_stages.PRESET_DIRS['cosmos3']}*"],
                ),
                # validate's HeadObject checks and the route b scene converter's files. These keys only.
                iam.PolicyStatement(
                    sid="CheckDeployedRunnerScripts",
                    actions=["s3:GetObject"],
                    resources=[
                        f"arn:{self.partition}:s3:::{bucket_name}/{k}"
                        for k in dict.fromkeys(
                            (
                                *gpu_stages.PLUGIN_RUNNER_SCRIPTS,
                                gpu_stages.SCENE_MAP_RUNNER_SCRIPT,
                                gpu_stages.LOG_REPLAY_RUNNER_SCRIPT,
                                gpu_stages.LOGGED_HISTORY_RUNNER_SCRIPT,
                                *gpu_stages.RENDERER_RUNNER_SCRIPTS.values(),
                                gpu_stages.OMNIDREAMS_SCENE_RUNNER_SCRIPT,
                                *gpu_stages.ROUTE_B_SCENE_RUNNER_SCRIPTS,
                                gpu_stages.OPENSCENARIO_RUNNER_SCRIPT,
                                gpu_stages.SCENE_UUID_RUNNER_SCRIPT,
                                gpu_stages.RESUME_RUNNER_SCRIPT,
                                gpu_stages.REVIEWED_LABELS_RUNNER_SCRIPT,
                                gpu_stages.NUREC_TRACKS_RUNNER_SCRIPT,
                                gpu_stages.NUREC_HARVEST_RUNNER_SCRIPT,
                                gpu_stages.COSMOS3_WSM_RUNNER_SCRIPT,
                                *gpu_stages.SEQUENCE_WSM_RUNNER_SCRIPTS,
                                gpu_stages.COSMOS3_INTERFACE_SCRIPT,
                                gpu_stages.ALPAMAYO_EXPORT_RUNNER_SCRIPT,
                                gpu_stages.ALPAMAYO_EXPORT_NATIVE_SCRIPT,
                                gpu_stages.NUREC_RENDER_RUNNER_SCRIPT,
                                gpu_stages.NUREC_SERVE_RUNNER_SCRIPT,
                                gpu_stages.ALPASIM_ENV_RUNNER_SCRIPT,
                                gpu_stages.ROLLOUT_JUDGE_RUNNER_SCRIPT,
                                gpu_stages.PINS_ENV_SCRIPT,
                            )
                        )
                    ],
                ),
            ],
        )
        # One statement per launch template, and each gate adds one, so they live apart from the role's default policy:
        # CDK makes its OverflowPolicy after the synth, where the cdk-nag suppressions do not reach it.
        iam.ManagedPolicy(
            self,
            "Ec2RunnerInstanceTypesPolicy",
            description="Physical AI Step Functions EC2 runner: instance-type allowlist per runner launch template",
            roles=[fn.role],
            statements=[
                iam.PolicyStatement(
                    sid=f"RunAllowedInstanceTypes{pascal(c)}",
                    actions=["ec2:RunInstances"],
                    resources=[arn("ec2", "instance", "*")],
                    conditions={
                        "ArnEquals": {"ec2:LaunchTemplate": arn("ec2", "launch-template", lt_id)},
                        # The tested types and, for an explicit --types, any GPU type
                        "StringLike": {
                            "ec2:InstanceType": [
                                *gpu_stages.all_instance_types(
                                    [st for st in ec2_stages if gpu_stages.STAGES[st]["lt"] == c]
                                ),
                                *gpu_stages.EXPLICIT_TYPE_PATTERNS,
                            ]
                        },
                    },
                )
                for c, lt_id in sorted(lt_ids.items())
            ],
        )

    # ======================================================================
    # Improve loop
    # ======================================================================
    def _improve_loop(
        self, normalise, machine, sms: dict[str, sfn.StateMachine], *, hyperpod: bool
    ) -> sfn.StateMachine:
        """pai-auto-improve-loop: [NuRec ->] AlpaSim -> AlpaGym -> AlpaSim [-> Verdict]. Input: the string keys of
        gpu_stages.IMPROVE_KEYS and IMPROVE_SCENE_KEYS (empty = the default), the two backends, "criteria", and
        "run_ids" and "label" (bin/pipeline-run.sh adds them, else ValidateImprove derives the IDs).
        AlpaSim runs on ec2 only: the Batch queues' g6e.4xlarge cannot hold the Alpamayo 1.5 driver. A child's
        execution name is its run ID."""
        sc = Construct(self, "Improve")

        def child(sid: str, stage: str, key: str, backend_key: str | None) -> tasks.StepFunctionsStartExecution:
            rid = sfn.JsonPath.string_at(f"$.v.run_ids.{key}")
            backend = sfn.JsonPath.string_at(f"$.args.{backend_key}") if backend_key else "ec2"
            return tasks.StepFunctionsStartExecution(
                sc,
                sid,
                state_machine=sms[stage],
                integration_pattern=sfn.IntegrationPattern.RUN_JOB,
                associate_with_parent=True,
                name=rid,
                input=sfn.TaskInput.from_object(
                    {
                        "backend": backend,
                        "run_id": rid,
                        "params": sfn.JsonPath.object_at(f"$.v.params.{key}"),
                        "label": sfn.JsonPath.string_at("$.args.label"),
                    }
                ),
                result_selector={
                    "run_id.$": "$.Output.run_id",
                    "run_uri.$": "$.Output.run_uri",
                    "backend.$": "$.Output.backend",
                },
                result_path=f"$.{sid[0].lower()}{sid[1:]}",
            )

        nurec = child("NuRec", "nurec", "nurec", "nurec_backend")
        baseline = child("AlpaSimBaseline", "alpasim", "alpasim_base", None)
        train = child("AlpaGym", "alpagym", "alpagym", "alpagym_backend")
        trained = child("AlpaSimTrained", "alpasim", "alpasim_trained", None)
        new_scene = sfn.Pass(sc, "SceneFromNuRec", result_path="$.ids", parameters={"nurec_run.$": "$.nuRec.run_id"})
        given = sfn.Pass(sc, "SceneGiven", result_path="$.ids", parameters={"nurec_run.$": "$.args.nurec_run"})
        # A NuRec child only without nurec_run, scene_ids or nurec_runs
        start = (
            sfn.Choice(sc, "HaveNuRecRun?").when(sfn.Condition.is_present("$.v.params.nurec"), nurec).otherwise(given)
        )
        summary = sfn.Pass(
            sc,
            "Summary",
            parameters={
                "nurec_run.$": "$.ids.nurec_run",
                "alpasim_baseline.$": "$.alpaSimBaseline.run_uri",
                "alpagym.$": "$.alpaGym.run_uri",
                "alpasim_trained.$": "$.alpaSimTrained.run_uri",
                "verdict.$": "$.verdict.overall",
                "verdict_uri.$": "$.verdict.uri",
            },
        )
        # PASS, FAIL or PENDING: a FAIL is evidence and does not fail the execution
        judge = tasks.LambdaInvoke(
            sc,
            "Verdict",
            lambda_function=self.runner_function,
            payload_response_only=True,
            result_path="$.verdict",
            payload=sfn.TaskInput.from_object(
                {
                    "action": "verdict",
                    "run_ids": sfn.JsonPath.object_at("$.v.run_ids"),
                    "args": sfn.JsonPath.object_at("$.args"),
                }
            ),
        )
        judge.add_catch(
            sfn.Fail(sc, "VerdictFailed", error="VerdictFailed", cause_path="$.error.Cause"),
            errors=["States.ALL"],
            result_path="$.error",
        )
        no_verdict = sfn.Pass(sc, "NoCriteria", result_path="$.verdict", parameters={"uri": "", "overall": ""})
        have_criteria = (
            sfn.Choice(sc, "HaveCriteria?")
            .when(sfn.Condition.string_equals("$.args.criteria", ""), no_verdict)
            .otherwise(judge)
        )
        nurec.next(new_scene)
        new_scene.next(baseline)
        given.next(baseline)
        baseline.next(train)
        train.next(trained)
        trained.next(have_criteria)
        judge.next(summary)
        no_verdict.next(summary)
        summary.next(sfn.Succeed(sc, "ImproveSucceeded"))
        # Check all 4 steps before any child starts: else an AlpaGym input error shows only 8 hours or more later.
        # With criteria, it writes criteria.json first.
        validate = tasks.LambdaInvoke(
            sc,
            "ValidateImprove",
            lambda_function=self.runner_function,
            payload_response_only=True,
            result_path="$.v",
            payload=sfn.TaskInput.from_object(
                {
                    "action": "validate_improve",
                    "args": sfn.JsonPath.object_at("$.args"),
                    "label": sfn.JsonPath.string_at("$.args.label"),
                    "execution": sfn.JsonPath.string_at("$$.Execution.Id"),
                    "start": sfn.JsonPath.string_at("$$.Execution.StartTime"),
                    "backends": {
                        "nurec": self.stage_backends.get("nurec", []),
                        "alpagym": self.stage_backends.get("alpagym", []),
                    },
                }
            ),
        )
        validate.add_catch(
            sfn.Fail(sc, "InvalidInput", error="InvalidInput", cause_path="$.error.Cause"),
            errors=["States.ALL"],
            result_path="$.error",
        )
        definition = (
            normalise(
                "Improve",
                {
                    **dict.fromkeys((*gpu_stages.IMPROVE_KEYS, *gpu_stages.IMPROVE_SCENE_KEYS), ""),
                    "baseline_driver": gpu_stages.ALPAGYM_DRIVER,
                    "nurec_backend": "ec2",
                    "alpagym_backend": "ec2",
                    gpu_stages.IMPROVE_CRITERIA_KEY: "",
                },
                scope=sc,
            )
            .next(validate)
            .next(start)
        )
        nurec_b = gpu_stages.STAGES["nurec"]["backends"]
        alpasim_b = ["ec2"]
        alpagym_b = ["ec2"] + (["hyperpod"] if hyperpod else [])
        timeout = Duration.minutes(
            stage_timeout("nurec", nurec_b, self._guards).to_minutes()
            + 2 * stage_timeout("alpasim", alpasim_b, self._guards).to_minutes()
            + stage_timeout("alpagym", alpagym_b, self._guards).to_minutes()
        )
        return machine("ImproveLoopStateMachine", IMPROVE_LOOP_NAME, definition, timeout)

    # ======================================================================
    # The scenario library's batch
    # ======================================================================
    def _library(self, normalise, alpasim: sfn.StateMachine, job_tags: dict[str, str]) -> sfn.StateMachine:
        """pai-auto-alpasim-library: Expand -> canary -> a Map of pai-auto-stage-alpasim -> Report. The input is
        bin/pipeline_library.py's launches.json; Expand checks that, and each launch with the stage rules.
        A failed launch does not stop the others. Report runs also after a failed canary, and fails the execution when
        a launch failed or had no metrics. A NO-GO or INCONCLUSIVE verdict is evidence in gates.json, not a failure."""
        sc = Construct(self, "Library")
        report_job, queue = self._report_job(sc)
        expand = tasks.LambdaInvoke(
            sc,
            "Expand",
            lambda_function=self.runner_function,
            payload_response_only=True,
            result_path="$.v",
            payload=sfn.TaskInput.from_object(
                {
                    "action": "expand_library",
                    "args": sfn.JsonPath.object_at("$.args"),
                    "label": sfn.JsonPath.string_at("$.args.label"),
                    "execution": sfn.JsonPath.string_at("$$.Execution.Id"),
                    "start": sfn.JsonPath.string_at("$$.Execution.StartTime"),
                }
            ),
        )
        expand.add_catch(
            sfn.Fail(sc, "InvalidInput", error="InvalidInput", cause_path="$.error.Cause"),
            errors=["States.ALL"],
            result_path="$.error",
        )

        def launches(sid: str, items: str, **limit) -> sfn.Map:
            """A Map of pai-auto-stage-alpasim children with Expand's checked params."""
            child = tasks.StepFunctionsStartExecution(
                sc,
                f"{sid}Launch",
                state_machine=alpasim,
                integration_pattern=sfn.IntegrationPattern.RUN_JOB,
                associate_with_parent=True,
                name=sfn.JsonPath.string_at("$.v.run_id"),
                input=sfn.TaskInput.from_object(
                    {
                        "backend": "ec2",
                        "run_id": sfn.JsonPath.string_at("$.v.run_id"),
                        "params": sfn.JsonPath.object_at("$.v.params"),
                        "types": sfn.JsonPath.list_at("$.v.types"),
                        "label": sfn.JsonPath.string_at("$.label"),
                    }
                ),
                result_path=sfn.JsonPath.DISCARD,
            )
            child.add_catch(
                sfn.Pass(sc, f"{sid}Failed", parameters={"run_id.$": "$.v.run_id", "status": "FAILED"}),
                errors=["States.ALL"],
                result_path="$.error",
            )
            m = sfn.Map(
                sc,
                f"{sid}Launches",
                items_path=items,
                result_path=f"$.{sid.lower()}",
                item_selector={"v.$": "$$.Map.Item.Value", "label.$": "$.args.label"},
                **limit,
            )
            m.item_processor(
                child.next(
                    sfn.Pass(sc, f"{sid}Succeeded", parameters={"run_id.$": "$.v.run_id", "status": "SUCCEEDED"})
                )
            )
            return m

        canary = launches("Canary", "$.v.canary", max_concurrency=1)
        rest = launches("Rest", "$.v.rest", max_concurrency_path="$.v.max_parallel")
        check = tasks.LambdaInvoke(
            sc,
            "CanaryCheck",
            lambda_function=self.runner_function,
            payload_response_only=True,
            result_path="$.go",
            payload=sfn.TaskInput.from_object({"action": "library_canary", "canary": sfn.JsonPath.list_at("$.canary")}),
        )
        # The rest start only when the canary SUCCEEDED with metrics; a failed check starts none
        unchecked = sfn.Pass(
            sc,
            "CanaryUnchecked",
            result_path="$.go",
            result=sfn.Result.from_object({"go": False, "launched": "canary"}),
        )
        check.add_catch(unchecked, errors=["States.ALL"], result_path="$.error")
        partition = Stack.of(self).partition
        report = sfn.CustomState(
            sc,
            "Report",
            state_json={
                "Type": "Task",
                "Resource": f"arn:{partition}:states:::batch:submitJob.sync",
                "Parameters": {
                    "JobName.$": "States.Format('alpasim-library-report-{}', $.v.run_id)",
                    "JobQueue": queue,
                    "JobDefinition": report_job,
                    "ContainerOverrides": {
                        "Environment": [
                            {"Name": "BATCH_RUN_ID", "Value.$": "$.v.run_id"},
                            {"Name": "LAUNCHED", "Value.$": "$.go.launched"},
                        ]
                    },
                    "PropagateTags": True,
                    "Tags": {
                        **job_tags,
                        "Component": "alpasim-library",
                        "Stage": "8",
                        "RunId.$": "$.v.run_id",
                        f"{cost_tags.LABEL_KEY}.$": "$.args.label",
                    },
                },
                "ResultSelector": {"JobId.$": "$.JobId", "Status.$": "$.Status"},
                "ResultPath": "$.report",
            },
        )
        report.add_retry(
            errors=["Batch.AWSBatchException", "Batch.ServerException", "Batch.TooManyRequestsException"],
            interval=Duration.seconds(30),
            max_attempts=3,
            backoff_rate=2,
        )
        report.add_catch(
            sfn.Fail(sc, "LibraryFailed", error="LibraryBatchFailed", cause_path="$.error.Cause"),
            errors=["States.ALL"],
            result_path="$.error",
        )
        summary = sfn.Pass(
            sc,
            "Summary",
            parameters={
                "batch_run.$": "$.v.run_id",
                "launches.$": "$.v.launches",
                "launched.$": "$.go.launched",
                "report_job.$": "$.report.JobId",
            },
        )
        go = sfn.Choice(sc, "CanaryPassed?").when(sfn.Condition.boolean_equals("$.go.go", True), rest).otherwise(report)
        unchecked.next(go)
        rest.next(report)
        report.next(summary).next(
            sfn.Succeed(sc, "LibrarySucceeded", comment="the batch's folder: gates.json, gate.json and run.json")
        )
        definition = (
            normalise("Library", {"canary": True, "baseline": "", "max_parallel": 1}, scope=sc)
            .next(expand)
            .next(canary)
            .next(check)
            .next(go)
        )
        sm = stage_machine.machine(
            self, "LibraryStateMachine", LIBRARY_NAME, definition, Duration.hours(gpu_stages.LIBRARY_EXECUTION_HOURS)
        )
        stage_machine.grant_batch_sync(sm, [queue], [LIBRARY_REPORT_JOB])
        return sm

    def _report_job(self, sc: Construct) -> tuple[str, str]:
        """The library's Report job (ARN without a revision) and its queue. On-demand Fargate, because the job writes
        run.json once."""
        bucket, key_arn = self._bucket_name, self._key_arn
        s3 = f"arn:{self.partition}:s3:::{bucket}"
        vpc = network_vpc(self, self._network)
        sg = ec2.SecurityGroup(
            sc,
            "ReportSg",
            vpc=vpc,
            allow_all_outbound=False,
            description="Library Report job: no ingress, egress 443 only (and DNS in attach mode)",
        )
        sg.add_egress_rule(ec2.Peer.any_ipv4(), ec2.Port.tcp(443), "HTTPS (S3, PyPI, STS)")
        ce = batch.FargateComputeEnvironment(
            sc,
            "ReportCe",
            vpc=vpc,
            vpc_subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS),
            security_groups=[sg],
            spot=False,
            maxv_cpus=4,
        )
        queue = batch.JobQueue(sc, "ReportQueue", job_queue_name=LIBRARY_REPORT_JOB)
        queue.add_compute_environment(ce, 1)
        code = s3_assets.Asset(sc, "ReportCode", path=report_code(), exclude=["**/__pycache__", "*.pyc"])
        role = iam.Role(
            sc,
            "ReportJobRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
            description="Physical AI library Report job: reads the run folders, writes the batch's folder",
        )
        catalog, region = self._catalog[:2]
        for st in (
            # The launches' and the baseline's run folders, and the listing that run_manifest.py needs
            iam.PolicyStatement(sid="ReadRuns", actions=["s3:GetObject"], resources=[f"{s3}/runs/*"]),
            iam.PolicyStatement(
                sid="ListRuns",
                actions=["s3:ListBucket"],
                resources=[s3],
                conditions={"StringLike": {"s3:prefix": ["runs/*"]}},
            ),
            # The batch's gates, summaries and run.json (If-None-Match). No other run folder.
            iam.PolicyStatement(
                sid="WriteBatchFolders", actions=["s3:PutObject"], resources=[f"{s3}/runs/stage=alpasim-batch/*"]
            ),
            iam.PolicyStatement(
                sid="ArtifactsKey", actions=["kms:Decrypt", "kms:GenerateDataKey"], resources=[key_arn]
            ),
            iam.PolicyStatement(
                sid="ReadReportCode",
                actions=["s3:GetObject"],
                resources=[f"arn:{self.partition}:s3:::{code.s3_bucket_name}/{code.s3_object_key}"],
            ),
        ):
            role.add_to_policy(st)
        # The batch run's claim and end (If-Match), in its stage's status records only
        grant_status_records(self, role, ["alpasim-batch"], self._catalog)
        container = batch.EcsFargateContainerDefinition(
            sc,
            "ReportContainer",
            image=ecs.ContainerImage.from_registry(pins.PYTHON_312_SLIM),  # pinned by digest (stacks/pins.py)
            cpu=1,
            memory=Size.mebibytes(4096),
            job_role=role,
            # IDs only: --collect prints no metric value
            logging=ecs.LogDriver.aws_logs(stream_prefix="library-report", log_group=logs.LogGroup(sc, "ReportLogs")),
            command=code_command('scripts/alpasim_batch.py --collect "$BATCH_RUN_ID" --launched "$LAUNCHED"'),
            environment={
                "BUCKET": bucket,
                "REGION": self.region,
                "CATALOG_BUCKET": catalog,
                "CATALOG_REGION": region,
                "CODE_BUCKET": code.s3_bucket_name,
                "CODE_KEY": code.s3_object_key,
            },
        )
        job = batch.EcsJobDefinition(
            sc,
            "ReportJobDef",
            job_definition_name=LIBRARY_REPORT_JOB,
            container=container,
            propagate_tags=True,
            timeout=Duration.minutes(gpu_stages.LIBRARY_REPORT_MIN),
            retry_attempts=1,
        )
        job.node.add_dependency(queue)
        self._report_queue = queue  # the Outer loop's job runs on it too
        return (
            self.format_arn(service="batch", resource="job-definition", resource_name=LIBRARY_REPORT_JOB),
            self.format_arn(service="batch", resource="job-queue", resource_name=LIBRARY_REPORT_JOB),
        )

    # ======================================================================
    # The scheduled Outer loop
    # ======================================================================
    def _outer(
        self, library: sfn.StateMachine, job_tags: dict[str, str], outer: dict, alerts: bool, max_running: int
    ) -> sfn.StateMachine:
        """pai-auto-flywheel-outer: Plan -> the library -> Conclude, on a schedule (UTC). The execution's UUID names its
        plan file and is its jobs' RunId. Conclude runs also after a failed library, and then the execution fails.
        Reconstruction and training stay the operator's."""
        sc = Construct(self, "Outer")
        job = self._outer_job(sc, outer, alerts, max_running)
        queue = self.format_arn(service="batch", resource="job-queue", resource_name=LIBRARY_REPORT_JOB)
        own = self.format_arn(
            service="states",
            resource="stateMachine",
            resource_name=OUTER_NAME,
            arn_format=ArnFormat.COLON_RESOURCE_NAME,
        )
        outer_id = sfn.Pass(sc, "OuterId", parameters={"id.$": "States.UUID()"}, result_path="$.outer")
        overlap = tasks.CallAwsService(
            sc,
            "Overlap",
            service="sfn",
            action="listExecutions",
            iam_action="states:ListExecutions",
            iam_resources=[own],
            parameters={"StateMachineArn": own, "StatusFilter": "RUNNING", "MaxResults": 2},
            result_selector={"running.$": "States.ArrayLength($.Executions)"},
            result_path="$.overlap",
        )
        partition = Stack.of(self).partition

        def step(sid: str, verb: str) -> sfn.CustomState:
            st = sfn.CustomState(
                sc,
                sid,
                state_json={
                    "Type": "Task",
                    "Resource": f"arn:{partition}:states:::batch:submitJob.sync",
                    "Parameters": {
                        "JobName.$": f"States.Format('flywheel-outer-{verb}-{{}}', $.outer.id)",
                        "JobQueue": queue,
                        "JobDefinition": job,
                        "ContainerOverrides": {
                            "Environment": [
                                {"Name": "VERB", "Value": verb},
                                {"Name": "OUTER_ID", "Value.$": "$.outer.id"},
                            ]
                        },
                        "PropagateTags": True,
                        "Tags": {
                            **job_tags,
                            "Component": "flywheel-outer",
                            "Stage": "8",
                            "RunId.$": "$.outer.id",
                            cost_tags.LABEL_KEY: OUTER_LABEL,
                        },
                    },
                    "ResultSelector": {"JobId.$": "$.JobId", "Status.$": "$.Status"},
                    "ResultPath": f"$.{verb}",
                },
            )
            st.add_retry(
                errors=["Batch.AWSBatchException", "Batch.ServerException", "Batch.TooManyRequestsException"],
                interval=Duration.seconds(30),
                max_attempts=3,
                backoff_rate=2,
            )
            return st

        plan, conclude = step("Plan", "plan"), step("Conclude", "conclude")
        failed = sfn.Fail(sc, "OuterFailed", error="FlywheelOuterFailed", cause_path="$.error.Cause")
        plan.add_catch(failed, errors=["States.ALL"], result_path="$.error")
        conclude.add_catch(failed, errors=["States.ALL"], result_path="$.error")
        read = tasks.CallAwsService(
            sc,
            "ReadPlan",
            service="s3",
            action="getObject",
            iam_resources=[self._artifacts_arn(OUTER_STATE + "*")],
            parameters={
                "Bucket": self._bucket_name,
                "Key": sfn.JsonPath.format(OUTER_STATE + "{}.json", sfn.JsonPath.string_at("$.outer.id")),
            },
            additional_iam_statements=[iam.PolicyStatement(actions=["kms:Decrypt"], resources=[self._key_arn])],
            result_selector={"plan.$": "States.StringToJson($.Body)"},
            result_path="$.read",
        )
        read.add_catch(failed, errors=["States.ALL"], result_path="$.error")
        p = "$.read.plan.input."
        run = tasks.StepFunctionsStartExecution(
            sc,
            "Library",
            state_machine=library,
            integration_pattern=sfn.IntegrationPattern.RUN_JOB,
            associate_with_parent=True,
            name=sfn.JsonPath.string_at("$.read.plan.name"),
            input=sfn.TaskInput.from_object(
                {
                    "batch_file": sfn.JsonPath.string_at(p + "batch_file"),
                    "baseline": sfn.JsonPath.string_at(p + "baseline"),
                    "canary": sfn.JsonPath.string_at(p + "canary"),
                    "max_parallel": sfn.JsonPath.number_at(p + "max_parallel"),
                    "launches": sfn.JsonPath.list_at(p + "launches"),
                    "run_ids": sfn.JsonPath.object_at(p + "run_ids"),
                    "label": sfn.JsonPath.string_at(p + "label"),
                }
            ),
            result_path=sfn.JsonPath.DISCARD,
        )
        run.add_catch(conclude, errors=["States.ALL"], result_path="$.library_error")
        library_failed = sfn.Fail(
            sc,
            "LibraryFailed",
            error="LibraryBatchFailed",
            cause="the library execution failed (its batch and the cycle record are written)",
        )
        conclude.next(
            sfn.Choice(sc, "LibrarySucceeded?")
            .when(sfn.Condition.is_present("$.library_error"), library_failed)
            .otherwise(
                sfn.Succeed(
                    sc, "OuterSucceeded", comment="the batch, failures.json and cycle.json (loop outer); the notice"
                )
            )
        )
        definition = outer_id.next(overlap).next(
            sfn.Choice(sc, "AnotherRunning?")
            .when(
                sfn.Condition.number_greater_than("$.overlap.running", 1),
                sfn.Succeed(sc, "Skipped", comment="an earlier execution still runs: this one starts nothing"),
            )
            .otherwise(plan.next(read).next(run).next(conclude))
        )
        sm = stage_machine.machine(
            self,
            "OuterStateMachine",
            OUTER_NAME,
            definition,
            Duration.minutes(gpu_stages.LIBRARY_EXECUTION_HOURS * 60 + 2 * gpu_stages.LIBRARY_REPORT_MIN + 30),
        )
        stage_machine.grant_batch_sync(sm, [queue], [OUTER_JOB])
        # A failed start is not tried again: a second start of the same day would run the library twice
        role = iam.Role(
            sc,
            "SchedulerRole",
            assumed_by=iam.ServicePrincipal(
                "scheduler.amazonaws.com", conditions={"StringEquals": {"aws:SourceAccount": self.account}}
            ),
            description="Physical AI Flywheel Outer loop schedule: starts pai-auto-flywheel-outer only",
        )
        role.add_to_policy(iam.PolicyStatement(actions=["states:StartExecution"], resources=[sm.state_machine_arn]))
        solution_adoption_metrics.tag(self, "flywheel-schedule")
        scheduler.CfnSchedule(
            sc,
            "Schedule",
            name=OUTER_NAME,
            schedule_expression=outer["cron"],
            schedule_expression_timezone="UTC",
            flexible_time_window=scheduler.CfnSchedule.FlexibleTimeWindowProperty(mode="OFF"),
            state="ENABLED",
            description="Physical AI Flywheel Outer loop: the approved Policy's regression library, mine and cycle",
            target=scheduler.CfnSchedule.TargetProperty(
                arn=sm.state_machine_arn,
                role_arn=role.role_arn,
                input="{}",
                retry_policy=scheduler.CfnSchedule.RetryPolicyProperty(maximum_retry_attempts=0),
            ),
        )
        return sm

    def _artifacts_arn(self, key: str) -> str:
        return f"arn:{self.partition}:s3:::{self._bucket_name}/{key}"

    def _outer_job(self, sc: Construct, outer: dict, alerts: bool, max_running: int) -> str:
        """The Fargate job of scripts/flywheel/outer.py on the Report job's queue -> its job definition ARN (no
        revision). Its role never writes the registry."""
        bucket, key_arn = self._bucket_name, self._key_arn
        s3 = f"arn:{self.partition}:s3:::{bucket}"
        code = s3_assets.Asset(
            sc, "Code", path=report_code(OUTER_FILES, "pai-flywheel-outer-"), exclude=["**/__pycache__", "*.pyc"]
        )
        role = iam.Role(
            sc,
            "JobRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
            description="Physical AI Flywheel Outer loop job: plans the library batch, mines it, closes its cycle",
        )
        writes = [
            self._artifacts_arn(f"runs/stage={st}/*") for st in ("alpasim-batch", "flywheel-mine", "flywheel-cycle")
        ]
        catalog, region, _ = self._catalog
        for st in (
            # The runs, the registry (the operator writes it) and its own plan
            iam.PolicyStatement(
                sid="ReadRunsAndRegistry",
                actions=["s3:GetObject"],
                resources=[f"{s3}/runs/*", f"{s3}/{layout.registry_prefix()}*", self._artifacts_arn(OUTER_STATE + "*")],
            ),
            # Key names only, so that a missing key reads as 404, not as unreadable (403)
            iam.PolicyStatement(
                sid="ListRunsAndRegistry",
                actions=["s3:ListBucket"],
                resources=[s3],
                conditions={"StringLike": {"s3:prefix": ["runs/*", f"{layout.registry_prefix()}*", OUTER_STATE + "*"]}},
            ),
            # Write-once: a put without If-None-Match is refused, so it never replaces a file (the approved evidence
            # batch's, an operator's failure set or cycle)
            iam.PolicyStatement(
                sid="WriteOuterRuns",
                actions=["s3:PutObject"],
                resources=[*writes, self._artifacts_arn(OUTER_STATE + "*")],
                conditions={"Null": {"s3:if-none-match": "false"}},
            ),
            iam.PolicyStatement(
                sid="ArtifactsKey", actions=["kms:Decrypt", "kms:GenerateDataKey"], resources=[key_arn]
            ),
            iam.PolicyStatement(
                sid="ReadOuterCode",
                actions=["s3:GetObject"],
                resources=[f"arn:{self.partition}:s3:::{code.s3_bucket_name}/{code.s3_object_key}"],
            ),
            # If-None-Match, and the bucket's DenyRegisterOverwrite
            iam.PolicyStatement(
                sid="CatalogRecords",
                actions=["s3:GetObject", "s3:PutObject", "s3:PutObjectTagging"],
                resources=[
                    f"arn:{self.partition}:s3:::{catalog}/{catalog_prefix(t)}*" for t in ("register", "pipeline")
                ],
            ),
        ):
            role.add_to_policy(st)
        # Its runs and the launches that it allocates (the runners claim those)
        grant_status_records(self, role, ["alpasim-batch", "alpasim", "flywheel-mine", "flywheel-cycle"], self._catalog)
        env = {
            "BUCKET": bucket,
            "REGION": self.region,
            "CATALOG_BUCKET": catalog,
            "CATALOG_REGION": region,
            "CODE_BUCKET": code.s3_bucket_name,
            "CODE_KEY": code.s3_object_key,
            "MAX_LAUNCHES": str(outer["max_launches"]),
            "MAX_PARALLEL": str(min(OUTER_MAX_PARALLEL, max_running)),
        }
        if alerts:  # the notice: run IDs, states and counts
            topic, topic_key = (ssm_contract.read(self, "ops", k) for k in ("alerts-topic-arn", "alerts-key-arn"))
            env["TOPIC_ARN"] = topic
            role.add_to_policy(iam.PolicyStatement(sid="PublishNotice", actions=["sns:Publish"], resources=[topic]))
            role.add_to_policy(
                iam.PolicyStatement(
                    sid="AlertsKey",
                    actions=["kms:GenerateDataKey", "kms:Decrypt"],
                    resources=[topic_key],
                    conditions={"StringEquals": {"kms:ViaService": f"sns.{self.region}.amazonaws.com"}},
                )
            )
        container = batch.EcsFargateContainerDefinition(
            sc,
            "Container",
            image=ecs.ContainerImage.from_registry(pins.PYTHON_312_SLIM),  # pinned by digest
            cpu=1,
            memory=Size.mebibytes(4096),
            job_role=role,
            # outer.py prints no metric value
            logging=ecs.LogDriver.aws_logs(stream_prefix="flywheel-outer", log_group=logs.LogGroup(sc, "Logs")),
            command=code_command('scripts/flywheel/outer.py "$VERB"'),
            environment=env,
        )
        job = batch.EcsJobDefinition(
            sc,
            "JobDef",
            job_definition_name=OUTER_JOB,
            container=container,
            propagate_tags=True,
            timeout=Duration.minutes(gpu_stages.LIBRARY_REPORT_MIN),
        )
        job.node.add_dependency(self._report_queue)
        return self.format_arn(service="batch", resource="job-definition", resource_name=OUTER_JOB)

    # ======================================================================
    # CloudWatch alarms -> the Ops SNS topic
    # ======================================================================
    def _alarms(self, sms: dict[str, sfn.StateMachine], alerts: bool) -> None:
        topic = (
            sns.Topic.from_topic_arn(self, "OpsAlerts", ssm_contract.read(self, "ops", "alerts-topic-arn"))
            if alerts
            else None
        )
        five = Duration.minutes(5)

        def alarm(cid: str, name: str, metric: cw.IMetric, what: str) -> None:
            a = cw.Alarm(
                self,
                cid,
                alarm_name=name,
                metric=metric,
                threshold=1,
                evaluation_periods=1,
                comparison_operator=cw.ComparisonOperator.GREATER_THAN_OR_EQUAL_TO_THRESHOLD,
                treat_missing_data=cw.TreatMissingData.NOT_BREACHING,
                alarm_description=f"[pai-auto] {what}. Runbook: docs/runbooks/step-functions-execution-failed.md",
            )
            if topic:
                a.add_alarm_action(cw_actions.SnsAction(topic))

        for name, sm in sms.items():
            alarm(
                f"{pascal(name)}Alarm",
                f"{name}-executions-not-succeeded",
                cw.MathExpression(
                    expression="f + t + a",
                    period=five,
                    label="failed + timed out + aborted",
                    using_metrics={
                        "f": sm.metric_failed(period=five, statistic="Sum"),
                        "t": sm.metric_timed_out(period=five, statistic="Sum"),
                        "a": sm.metric_aborted(period=five, statistic="Sum"),
                    },
                ),
                f"Step Functions {name}: an execution failed, timed out or was aborted",
            )
        alarm(
            "Ec2RunnerErrorsAlarm",
            "pai-auto-sfn-ec2-runner-errors",
            self.runner_function.metric_errors(period=five, statistic="Sum"),
            "the Step Functions EC2 runner Lambda failed (cleanup failures leave instances to their billing guard)",
        )
