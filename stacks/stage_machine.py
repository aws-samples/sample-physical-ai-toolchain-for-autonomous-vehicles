"""The Step Functions parts of the stacks with GPU stage machines (Orchestration, Ingest, Search).

batch_capacity_chain retries GPU capacity (Spot, then on-demand with waits), but a runner failure goes to Fail and is
never submitted again. The RUNNABLE time limit of batch_compute.capacity_queue is the second guard."""

from aws_cdk import Duration, Stack, aws_iam as iam, aws_logs as logs, aws_stepfunctions as sfn
from constructs import Construct

from stacks import cost_tags
from stacks.batch_compute import ONDEMAND_CAPACITY_WAIT, SPOT_CAPACITY_WAIT
from stacks.sfn_runner import stages as gpu_stages

CAPACITY_BACKOFF_S = gpu_stages.CAPACITY_BACKOFF_S
CAPACITY_REASON = "*CAPACITY:INSUFFICIENT_INSTANCE_CAPACITY*"
# A Spot job whose final StatusReason is a reclaim goes to on-demand too
SPOT_RECLAIM_REASON = "*Host EC2*terminated*"
ONDEMAND_ATTEMPTS = 1 + len(CAPACITY_BACKOFF_S)  # the first submit + the resubmits after a wait
# The queue's time limit acts only on CAPACITY_REASON, which Batch leaves empty when the Spot requests fail
# (UnfulfillableCapacity), so the machine times the wait itself. A running job of the queue starts the clock again (the
# job waits for maxvCpus, not capacity); the busy tick keeps a 72 h Transfer below the 25,000 events of Standard.
CLOCK_TICK_S = 120
CLOCK_BUSY_TICK_S = 1800
STALL_REASON = "*capacity: still RUNNABLE after*"


def capacity_budget(first: str = "spot") -> Duration:
    """One job's longest capacity wait: every wait and backoff of the order that first sets."""
    spot = SPOT_CAPACITY_WAIT.to_minutes() * (ONDEMAND_ATTEMPTS if first == "ondemand" else 1)
    return Duration.minutes(
        spot + ONDEMAND_ATTEMPTS * ONDEMAND_CAPACITY_WAIT.to_minutes() + sum(CAPACITY_BACKOFF_S) // 60 + 1
    )


# One Orchestration stage, Spot first
CAPACITY_BUDGET = capacity_budget()
BATCH_ATTEMPTS = 2  # retry_attempts of the job definitions (one more try after a Spot reclaim)


def _clock(scope: Construct, prefix: str, queue_arn: str, wait: Duration, job_name: str) -> sfn.Chain:
    """The branch beside a submit: it terminates a job that was RUNNABLE for wait while no job of the queue ran, so the
    submit fails with STALL_REASON. It finds the job by name (earlier jobs of that name have ended). A failed read ends
    the clock, and the queue's time limit is then the only guard."""
    looks = int(wait.to_seconds()) // CLOCK_TICK_S
    sdk = f"arn:{Stack.of(scope).partition}:states:::aws-sdk:batch:"
    off = sfn.Succeed.jsonata(scope, f"{prefix}ClockOff", outputs={})

    def call(name: str, api: str, args: dict, assign: dict | None = None) -> sfn.CustomState:
        t = sfn.CustomState(
            scope,
            f"{prefix}{name}",
            state_json={
                "Type": "Task",
                "QueryLanguage": "JSONata",
                "Resource": sdk + api,
                "Arguments": args,
                **({"Assign": assign} if assign else {}),
                "Output": {},
            },
        )
        t.add_retry(errors=["States.TaskFailed"], interval=Duration.seconds(30), max_attempts=2, backoff_rate=2)
        t.add_catch(off, errors=["States.ALL"])
        return t

    start = sfn.Pass(scope, f"{prefix}Clock", assign={"job.$": job_name, "idle": 0, "busy": False})
    tick = sfn.Wait.jsonata(
        scope, f"{prefix}Tick", time=sfn.WaitTime.seconds(f"{{% $busy ? {CLOCK_BUSY_TICK_S} : {CLOCK_TICK_S} %}}")
    )
    waiting = "$states.result.JobSummaryList[Status in ['SUBMITTED', 'PENDING', 'RUNNABLE']].JobId"
    job = call(
        "JobState",
        "listJobs",
        {"JobQueue": queue_arn, "Filters": [{"Name": "JOB_NAME", "Values": ["{% $job %}"]}]},
        {"waiting": f"{{% [{waiting}] %}}"},
    )
    running = "$count($states.result.JobSummaryList) > 0"
    queue = call(
        "QueueState",
        "listJobs",
        {"JobQueue": queue_arn, "JobStatus": "RUNNING", "MaxResults": 1},
        {"busy": f"{{% {running} %}}", "idle": f"{{% {running} ? 0 : $idle + 1 %}}"},
    )
    cancel = call(
        "Cancel",
        "terminateJob",
        {
            "JobId": "{% $waiting[0] %}",
            "Reason": f"{STALL_REASON.strip('*')} {int(wait.to_minutes())} min, no job of the queue running",
        },
    )
    stalled = (
        sfn.Choice.jsonata(scope, f"{prefix}Stalled?")
        .when(sfn.Condition.jsonata("{% $count($waiting) = 0 %}"), off)
        .when(sfn.Condition.jsonata(f"{{% $idle >= {looks} %}}"), cancel.next(off))
        .otherwise(tick)
    )
    return sfn.Chain.start(start).next(tick).next(job).next(queue).next(stalled)


def batch_capacity_chain(
    scope: Construct,
    sid: str,
    job_def: str,
    queues: tuple[str, str],
    env: dict[str, str],
    *,
    stage: str,
    job_tags: dict[str, str],
    ecs_container: str | None = None,
    timeout_path: str | None = None,
    run_id_path: str = "$.run_id",
    label_path: str = "$.args.label",
    name_path: str | None = None,
    first: str = "spot",
) -> sfn.Chain:
    """Spot, then on-demand when capacity is short, up to ONDEMAND_ATTEMPTS times. A runner failure goes to Fail.
    queues: (Spot-only, on-demand-only) ARNs. job_def: the ARN without a revision. env: a value that starts with $ or
    States. is a path. ecs_container: the container of a multi-container job definition (EcsPropertiesOverride).
    scope: machines with the same state names need separate scopes. first="ondemand": each round tries on-demand, then
    Spot, then waits, so a Spot shortage never holds the upload chain."""
    partition = Stack.of(scope).partition
    spot_q, od_q = queues
    tries = f"$.{sid}Tries"
    env_list = [{"Name": k, ("Value.$" if v.startswith(("$", "States.")) else "Value"): v} for k, v in env.items()]
    overrides = (
        {
            "EcsPropertiesOverride": {
                "TaskProperties": [{"Containers": [{"Name": ecs_container, "Environment": env_list}]}]
            }
        }
        if ecs_container
        else {"ContainerOverrides": {"Environment": env_list}}
    )
    if timeout_path:
        overrides["Timeout"] = {"AttemptDurationSeconds.$": timeout_path}

    job_name = f"States.Format('{sid.lower()}-{{}}', {name_path or run_id_path})"

    def submit(name: str, q: str, wait: Duration) -> sfn.Parallel:
        """The .sync submit (a stopped execution stops its job) beside the queue's clock."""
        # tasks.BatchSubmitJob allows job-definition/* for a token, so the ASL is direct and grant_batch_sync limits IAM
        task = sfn.CustomState(
            scope,
            f"{sid}{name}",
            state_json={
                "Type": "Task",
                "Resource": f"arn:{partition}:states:::batch:submitJob.sync",
                "Parameters": {
                    "JobName.$": job_name,
                    "JobQueue": q,
                    "JobDefinition": job_def,
                    **overrides,
                    "PropagateTags": True,
                    "Tags": {
                        **job_tags,
                        "Component": sid.lower(),
                        "Stage": stage,
                        "RunId.$": run_id_path,
                        f"{cost_tags.LABEL_KEY}.$": label_path,
                    },
                },
                "ResultSelector": {"JobId.$": "$.JobId", "JobName.$": "$.JobName", "Status.$": "$.Status"},
                "ResultPath": "$",
            },
        )
        # Short API failures (throttling) only
        task.add_retry(
            errors=["Batch.AWSBatchException", "Batch.ServerException", "Batch.TooManyRequestsException"],
            interval=Duration.seconds(30),
            max_attempts=3,
            backoff_rate=2,
        )
        both = sfn.Parallel(
            scope,
            f"{sid}{name}Queue",
            result_path=f"$.{sid}",
            result_selector={"JobId.$": "$[0].JobId", "JobName.$": "$[0].JobName", "Status.$": "$[0].Status"},
        )
        both.branch(task)
        both.branch(_clock(scope, f"{sid}{name}", q, wait, job_name))
        return both

    failed = sfn.Fail(scope, f"{sid}Failed", error=f"{sid}JobFailed", cause_path=f"$.{sid}Error.Cause")
    exhausted = sfn.Fail(
        scope,
        f"{sid}CapacityExhausted",
        error="GpuCapacityExhausted",
        cause=f"{sid}: no Spot or on-demand GPU capacity after {ONDEMAND_ATTEMPTS} on-demand submissions",
    )
    done = sfn.Pass(scope, f"{sid}Done")

    spot = submit("Spot", spot_q, SPOT_CAPACITY_WAIT)
    od = submit("OnDemand", od_q, ONDEMAND_CAPACITY_WAIT)
    init = sfn.Pass(scope, f"{sid}Init", result=sfn.Result.from_object({"n": 0}), result_path=tries)
    bump = sfn.Pass(
        scope,
        f"{sid}Backoff",
        result_path=tries,
        parameters={
            "n.$": f"States.MathAdd({tries}.n, 1)",
            "wait.$": f"States.ArrayGetItem(States.Array({', '.join(map(str, CAPACITY_BACKOFF_S))}), {tries}.n)",
        },
    )
    wait = sfn.Wait(scope, f"{sid}Wait", time=sfn.WaitTime.seconds_path(f"{tries}.wait"))

    def capacity(cid_: str, then: sfn.IChainable, reclaim: bool = False) -> sfn.Choice:
        cause = f"$.{sid}Error.Cause"
        choice = (
            sfn.Choice(scope, cid_)
            .when(sfn.Condition.string_matches(cause, CAPACITY_REASON), then)
            .when(sfn.Condition.string_matches(cause, STALL_REASON), then)
        )
        if reclaim:
            # The Cause holds every attempt: a reclaim of attempt 1 shows also when attempt 2 failed in the runner.
            # Only the top-level StatusReason counts.
            final = f"$.{sid}Error.Job.StatusReason"
            parse = sfn.Pass(
                scope,
                f"{sid}SpotFinalReason",
                result_path=f"$.{sid}Error",
                parameters={
                    "Error.$": f"$.{sid}Error.Error",
                    "Cause.$": cause,
                    "Job.$": f"States.StringToJson({cause})",
                },
            )
            reclaimed = (
                sfn.Choice(scope, f"{sid}SpotReclaimed?")
                .when(
                    sfn.Condition.and_(
                        sfn.Condition.is_present(final), sfn.Condition.string_matches(final, SPOT_RECLAIM_REASON)
                    ),
                    then,
                )
                .otherwise(failed)
            )
            choice.when(sfn.Condition.string_matches(cause, SPOT_RECLAIM_REASON), parse.next(reclaimed))
        return choice.otherwise(failed)

    if first == "ondemand":
        retry = (
            sfn.Choice(scope, f"{sid}AttemptsLeft")
            .when(sfn.Condition.number_less_than(f"{tries}.n", len(CAPACITY_BACKOFF_S)), bump.next(wait).next(od))
            .otherwise(exhausted)
        )
        od.add_catch(
            capacity(f"{sid}OnDemandCapacity?", spot), errors=["States.TaskFailed"], result_path=f"$.{sid}Error"
        )
        spot.add_catch(
            capacity(f"{sid}SpotCapacity?", retry, reclaim=True),
            errors=["States.TaskFailed"],
            result_path=f"$.{sid}Error",
        )
    else:
        od_retry = (
            sfn.Choice(scope, f"{sid}OnDemandAttemptsLeft")
            .when(sfn.Condition.number_less_than(f"{tries}.n", len(CAPACITY_BACKOFF_S)), bump.next(wait).next(od))
            .otherwise(exhausted)
        )
        spot.add_catch(
            capacity(f"{sid}SpotCapacity?", od, reclaim=True), errors=["States.TaskFailed"], result_path=f"$.{sid}Error"
        )
        od.add_catch(
            capacity(f"{sid}OnDemandCapacity?", od_retry), errors=["States.TaskFailed"], result_path=f"$.{sid}Error"
        )
    for t in (spot, od):
        t.next(done)
    init.next(od if first == "ondemand" else spot)
    return sfn.Chain.custom(init, [done], done)


def normalise(scope: Construct, sid: str, defaults: dict) -> sfn.Chain:
    """Merges the input with the defaults (label "": the RunLabel tag of a run without one)."""
    d = sfn.Pass(
        scope, f"{sid}Defaults", result=sfn.Result.from_object({**defaults, "label": ""}), result_path="$.defaults"
    )
    m = sfn.Pass(scope, f"{sid}Input", parameters={"args.$": "States.JsonMerge($.defaults, $$.Execution.Input, false)"})
    return sfn.Chain.start(d).next(m)


def machine(scope: Construct, mid: str, name: str, definition: sfn.IChainable, timeout: Duration) -> sfn.StateMachine:
    """A Standard state machine with X-Ray, a timeout and logs without execution data."""
    log_group = logs.LogGroup(scope, f"{mid}Logs")
    return sfn.StateMachine(
        scope,
        mid,
        state_machine_name=name,
        definition_body=sfn.DefinitionBody.from_chainable(definition),
        timeout=timeout,
        tracing_enabled=True,
        logs=sfn.LogOptions(destination=log_group, level=sfn.LogLevel.ALL, include_execution_data=False),
    )


def grant_batch_sync(sm: sfn.StateMachine, queue_arns: list[str], job_def_names: list[str]) -> None:
    """The .sync Batch integration on these job definitions (every revision) and queues only, with the clock's reads
    and cancel (docs.aws.amazon.com/step-functions/latest/dg/batch-iam.html)."""
    stack = Stack.of(sm)
    job_defs = [
        stack.format_arn(service="batch", resource="job-definition", resource_name=n)
        for name in job_def_names
        for n in (name, f"{name}:*")
    ]
    sm.add_to_role_policy(iam.PolicyStatement(actions=["batch:SubmitJob"], resources=[*queue_arns, *job_defs]))
    # A tagged SubmitJob needs batch:TagResource on the job, the job definition and the queue: the chain's keys only
    sm.add_to_role_policy(
        iam.PolicyStatement(
            actions=["batch:TagResource"],
            resources=[stack.format_arn(service="batch", resource="job", resource_name="*"), *queue_arns, *job_defs],
            conditions={"ForAllValues:StringEquals": {"aws:TagKeys": [*cost_tags.RUNTIME_KEYS, cost_tags.LABEL_KEY]}},
        )
    )
    # A stopped execution and the clock stop the job, whose ID is known only at run time
    sm.add_to_role_policy(
        iam.PolicyStatement(
            actions=["batch:TerminateJob"],
            resources=[stack.format_arn(service="batch", resource="job", resource_name="*")],
        )
    )
    # No resource-level permissions
    sm.add_to_role_policy(iam.PolicyStatement(actions=["batch:DescribeJobs", "batch:ListJobs"], resources=["*"]))
    sm.add_to_role_policy(
        iam.PolicyStatement(
            actions=["events:PutTargets", "events:PutRule", "events:DescribeRule"],
            resources=[
                stack.format_arn(
                    service="events", resource="rule", resource_name="StepFunctionsGetEventsForBatchJobsRule"
                )
            ],
        )
    )


def batch_job_machine(
    scope: Construct,
    sid: str,
    name: str,
    *,
    job_def: str,
    job_def_name: str,
    queues: tuple[str, str],
    env: dict[str, str],
    defaults: dict[str, str],
    stage: str,
    job_tags: dict[str, str],
    job_timeout: Duration,
    first: str = "spot",
) -> sfn.StateMachine:
    """One Batch job of the data lake Region, env as paths into $.args. A CLI start gives the run_id that it
    allocated. An S3 event start gives none: the job derives its run ID from the event, and the job name and the RunId
    tag are the execution's name."""
    named = (
        sfn.Choice(scope, f"{sid}RunId?")
        .when(
            sfn.Condition.string_equals("$.args.run_id", ""),
            sfn.Pass(scope, f"{sid}ExecutionName", result_path="$.job", parameters={"name.$": "$$.Execution.Name"}),
        )
        .otherwise(sfn.Pass(scope, f"{sid}GivenRunId", result_path="$.job", parameters={"name.$": "$.args.run_id"}))
    )
    chain = batch_capacity_chain(
        scope,
        sid,
        job_def,
        queues,
        env,
        stage=stage,
        job_tags=job_tags,
        run_id_path="$.job.name",
        label_path="$.args.label",
        first=first,
    )
    named.afterwards().next(chain).next(sfn.Succeed(scope, f"{sid}Succeeded"))
    definition = normalise(scope, sid, {**defaults, "run_id": ""}).next(named)
    timeout = Duration.minutes(
        int(job_timeout.to_minutes() * BATCH_ATTEMPTS + capacity_budget(first).to_minutes() + 30)
    )
    sm = machine(scope, f"{sid}StateMachine", name, definition, timeout)
    grant_batch_sync(sm, list(queues), [job_def_name])
    return sm
