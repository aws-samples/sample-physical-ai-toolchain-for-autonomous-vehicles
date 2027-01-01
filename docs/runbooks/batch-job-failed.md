# Runbook: Batch job FAILED, or SUCCEEDED with no outputs

Use this runbook when an AWS Batch job of this sample fails, or succeeds without its outputs. For a job that stays
`RUNNABLE`, see [gpu-quota-blocked.md](gpu-quota-blocked.md) or
[gpu-capacity-exhausted.md](gpu-capacity-exhausted.md).

## Symptom

- An SNS message: `[pai-auto] Batch job <name> (<job-id>) FAILED in <region>: <statusReason> — queue …`.
- Or the job is `SUCCEEDED`, but its outputs are missing (step 4).

## Cause

Read the job first (step 1), then find what you see. A data-lake job runs in the data-lake region: a quality check,
split, recording, import, caption or anonymisation. A GPU job is a stage that `pai launch` started in a GPU region.

| What you see | Fix |
|---|---|
| The last `PHASE` line is `INCOMPLETE` or `FAIL` | Read the log above that line |
| `Host EC2 … terminated` | Spot reclaimed the host, and Batch tries again. If it reclaimed every attempt and its execution failed, see [Spot resume](../orchestration.md#spot-resume) |
| `Your Spot Task was interrupted.` | Spot reclaimed a quality check, probe or split job on each of its attempts. Nothing is wrong with the input: submit the job again. For a split, use the `split incomplete` steps of the `pai-ingest` skill |
| `Job attempt duration exceeded timeout` | The job reached its billing guard. Give it less work, or [raise the guard](../limits.md) and deploy |
| Exit code 2 from a data-lake job | The job refused its input. Its log says why |
| A caption job has no word lists or no caption image | Run the `pai cache fill` line that the message prints, then `pai launch caption --drive <drive>` |
| An anonymisation job fails | Read its `FAIL:` lines. Another execution bills a GPU job ([anonymisation](../design/anonymisation.md#interfaces-and-contracts)) |
| A recording job fails with exit code 1 | [Fix the recording](#fix-a-recording) |
| A recording job has no verdict | Read each attempt (step 2) |

## Steps

1. Read the run of a GPU job:

    ```bash
    pai runs logs <stage>/<run-id> --tail | grep PHASE
    pai runs show <stage>/<run-id>
    ```

    For a data-lake job, use the job ID from the SNS message:

    ```bash
    pai runs job <job-id>
    ```

2. If that shows nothing, read the reason, the exit code and the log name of each attempt:

    ```bash
    aws batch describe-jobs --jobs <job-id> --query "jobs[0].{group:container.logConfiguration.options.\"awslogs-group\",attempts:attempts[].{reason:statusReason,exit:container.exitCode,log:container.logStreamName}}"
    ```

    Then read the log:

    ```bash
    aws logs tail <group> --log-stream-names <log> --since 1d
    ```

    An NVIDIA Omniverse NuRec job has several containers. Use the group `/pai-auto/batch/gpu` and the query
    `jobs[0].attempts[].taskProperties[].containers[]`.

3. Cancel the queued jobs that depend on the failed input. List the jobs of the data-lake queues, then those of a GPU
   queue:

    ```bash
    pai runs jobs
    aws batch list-jobs --job-queue <queue> --job-status RUNNABLE --region <gpu-region>
    ```

    This command cancels a job at once, with no plan:

    ```bash
    aws batch cancel-job --job-id <job-id> --reason "upstream failed" --region <region>
    ```

4. Fix the cause, start the job again, and check the result:

    ```bash
    pai runs files <stage>/<run-id>
    ```

    Check: the last `PHASE` line of the run is `SUCCESS` (a data-lake job: `pai runs job` shows `SUCCEEDED`), and the
    command lists the outputs. For an anonymisation job, add `--lake`. A caption job that logs
    `Every caption was withheld by the text check` succeeded, and stores no caption.

## Fix a recording

Read the `reasons` of the verdict:

```bash
pai data status --drive <drive>
```

| Reason | Fix |
|---|---|
| `no_summary` | Run `mcap recover` |
| `unindexed_bag` | Run `rosbag reindex` |
| `unsupported_…` | Convert the file |
| `files:…`, `rig:…`, `mp4:…`, `lidar:…` | Fix the rig file or the recording of that sensor |
| `too_long` | Split the drive |

Then upload it again. If the plan says `uploaded already`, add `--drive <new-drive-id>`:

```bash
pai data upload <dir> --rig <rig.yaml>
```

## Prevention

- Give recording jobs 8 vCPU of Fargate On-Demand quota, or they stay `RUNNABLE`.
