# Runbook: Step Functions execution failed, timed out or was aborted

Use this runbook for a `pai-auto-*` alarm, or for a `pai launch` or `pai pipeline` execution that did not succeed. For a
run on AWS Batch, see also [batch-job-failed.md](batch-job-failed.md).

## Symptom

- An SNS message: `ALARM: "pai-auto-stage-<stage>-executions-not-succeeded"` or `"pai-auto-sfn-ec2-runner-errors"`.
- `pai runs watch` or `pai launch --wait` ends with `FAILED` or `TIMED_OUT`.

## Cause

`pai pipeline show <execution>` prints the `error` and its cause (step 1):

| `error` | Fix |
|---|---|
| `InvalidInput` | Fix the option that the cause names, or deploy the stack that the plan names |
| `OutputsMissing` | Read the end of the runner log (step 2) |
| `RunnerFailed`, `StateUnreadable` | Read the runner log and `run.json` (step 2). For `FAIL: resume: …`, start again with another run ID |
| `UnsupportedBackend`, `Ec2PollFailed`, `HyperPodPollFailed`, `HyperPodSubmitFailed` | Read the cause |
| `Ec2LaunchFailed` | No capacity: [gpu-capacity-exhausted.md](gpu-capacity-exhausted.md). `VcpuLimitExceeded`: [gpu-quota-blocked.md](gpu-quota-blocked.md). `TooManyRunners`: wait, or raise `max_running` under `[stages.orchestration]` |
| `States.Timeout` | The launch usually waited too long for capacity: as `Ec2LaunchFailed` |
| `RunnerTimedOut` | The run passed its billing guard ([Prevention](#prevention)). For a HyperPod run, check that the job ended, because the cluster bills |
| `LibraryBatchFailed` | [A library batch failed](#a-library-batch-failed) |
| `FlywheelOuterFailed` | [The scheduled Outer loop failed](#the-scheduled-outer-loop-failed) |

For the alarm `pai-auto-sfn-ec2-runner-errors`, an instance can still run and bill until its guard stops it. Do step 3.

## Steps

1. Read the error, and the failed child of a pipeline:

    ```bash
    pai pipeline show <execution>
    ```

2. Read the runner log and `run.json`. The name of a stage execution is its run ID:

    ```bash
    pai runs logs <stage>/<run-id> --tail
    pai runs show <stage>/<run-id>
    ```

    If both are missing, the runner did not start. Find the newest instance, and look for a `[run-manifest] FAIL` line
    in its console output:

    ```bash
    aws ec2 describe-instances --filters "Name=tag:SfnExecution,Values=<execution-arn>" --query 'Reservations[].Instances[].[InstanceId,LaunchTime,State.Name]' --output text
    aws ec2 get-console-output --instance-id <instance-id> --output text
    ```

3. If the execution or its instances still run and you want to end them, stop the execution. The commands of this step
   have no plan:

    ```bash
    aws stepfunctions stop-execution --execution-arn <execution-arn> --cause manual
    ```

    List the instances with the first command of the last block in step 2. For a pipeline, use the ARN of each child.
    Then terminate each one that is `pending` or `running`:

    ```bash
    aws ec2 terminate-instances --instance-ids <instance-id>
    ```

4. If `pai runs list <stage>` shows a run that **Will not start**, close it
   ([runs that never start](../orchestration.md#runs-that-never-start)):

    ```bash
    pai runs cancel <stage>/<run-id>
    ```

5. Fix the cause and start the run again.

    Check: `pai pipeline list` shows no unexpected `RUNNING` execution, and the alarm is `OK`.

## A library batch failed

A library batch (`pai pipeline library`) runs many simulations and then writes a report.

1. Read why each simulation failed ([the causes](../nurec-alpasim-extras.md#why-launches-failed)):

    ```bash
    pai runs show alpasim-batch/<run-id> --causes
    ```

    If the list is empty, read the error of the Report step in `pai pipeline show <execution>`.

2. For the causes `scene_invalid` and `map_or_route`, fix the scene first, or it fails again.

3. Run only the simulations that did not end OK
   ([how it works](../nurec-alpasim-extras.md#rerun-only-the-launches-that-did-not-end-ok)). After you fixed a scene,
   add `--include-deterministic`:

    ```bash
    pai pipeline library <library.yaml> --reuse alpasim-batch/<run-id>
    ```

    If you changed the library file, leave out `--reuse`: the command refuses a changed file.

## The scheduled Outer loop failed

The [Outer loop](../orchestration.md#the-scheduled-outer-loop) tests the approved model again on a schedule. Find the
failed `Plan` or `Conclude` job in `pai pipeline show <execution>`, and read its `ERROR:` line:

```bash
aws batch describe-jobs --jobs <job-id> --region <gpu-region> --query "jobs[0].{reason:statusReason,log:container.logStreamName,group:container.logConfiguration.options.\"awslogs-group\"}"
aws logs tail <group> --log-stream-names <log> --region <gpu-region> --since 1d
```

- **No approved Policy has a `PASS` or `GO` batch.** Run a batch of the Policy's own library, with a `gate_policy`:

    ```bash
    pai launch alpasim-batch <library.yaml>
    ```

    The owner of the Policy then decides, and approves it with this batch as evidence:

    ```bash
    pai flywheel registry approve <component> <version> --evidence alpasim-batch/<run-id>
    ```

- **The library has too many launches.** Raise `schedule_max_launches` under `[tools.flywheel]`, and deploy
  `PhysicalAiAutoOrchestration`.
- **`Conclude` failed.** Finish the cycle yourself:

    ```bash
    pai flywheel mine alpasim-batch/<run-id>
    pai flywheel cycle close --outer alpasim-batch/<run-id> flywheel-mine/<mine-run-id>
    ```

## Prevention

- Size a run to its billing guard, or raise `guard_min` under `[stages.<stage>]` and deploy the stacks that
  [limits.md](../limits.md#changing-a-limit) names.
