# Read-only AWS CLI calls

Read this before a raw AWS CLI read, for what the CLI does not cover: many runs at once, the GPU region's Batch jobs,
EC2 instances, Lambda logs, a status record or a file outside a run's folder. Use read-only calls only: `describe-`,
`list-`, `get-`, `head-`, `lookup-`, `filter-`, `batch-get-`, `s3 ls`, `s3 cp` to `-`, `logs tail` and Logs Insights.

## Many runs at once: Athena

For all failed runs of a week, or the latest good run of a clip, run an Athena `SELECT` over the tables `status`,
`runs` and `drives` of the Glue database `pai_auto`, in the workgroup `pai-auto` (`PhysicalAiAutoQuery`). A `SELECT`
is a read. The examples are in `docs/design/s3-layout.md` "How to query". A date before `[storage] catalog_start`
returns no rows.

## The buckets

The SSM contract names them: `/pai-auto/artifacts/bucket` the artifacts bucket, `/pai-auto/datalake/bucket` the data
lake. For the data lake, use the same call with that name.

```bash
aws ssm get-parameter --name /pai-auto/artifacts/bucket --query Parameter.Value --output text
```

## A result file

A text file of a run's folder, a Transfer or Cosmos 3 `summary.json` too, is a CLI read, not a raw one:

```bash
pai runs logs transfer/<RUN_ID> --file summary.json
```

It refuses a result file of a run on PhysicalAI-AV data or NVIDIA scenes ([run-reads.md](run-reads.md)). A raw read
is for a file outside a run's folder, only on the operator's own data (the rule below).

## EC2 instances

The instances of an execution:

```bash
aws ec2 describe-instances --filters "Name=tag:SfnExecution,Values=<execution-arn>" \
  --query 'Reservations[].Instances[].[InstanceId,InstanceType,State.Name,StateReason.Code]' --output table
```

A direct EC2 run's instance carries the run ID as its `RunId` tag. It terminates itself at the end or at its billing
guard.

```bash
aws ec2 describe-instances --filters Name=tag:RunId,Values=<run-id>
```

## The GPU region's Batch jobs

A job's status, reason, exit code and log stream:

```bash
aws batch describe-jobs --jobs <job-id> --query 'jobs[0].{status:status,reason:statusReason,exit:container.exitCode,
  log:container.logStreamName,group:container.logConfiguration.options."awslogs-group"}'
```

The NuRec AV job (`pai-auto-nurecavbatch`) has several containers, so `container.*` is null for it. Read each
container's exit code and log stream (prefix `nurecavbatch`, in the same job log group) from `ecsProperties`:

```bash
aws batch describe-jobs --jobs <job-id> --query 'jobs[0].ecsProperties.taskProperties[0].containers[].{name:name,
  exit:exitCode,reason:reason,log:logStreamName}'
```

## Logs

`<group>` is the job's `awslogs-group`, one of `JOB_LOG_GROUPS` in `stacks/log_groups.py`. A job definition without a
log configuration logs to `/aws/batch/job`.

```bash
aws logs tail <group> --log-stream-names <log-stream> --since 1d
```

The Lambda logs of the orchestration: find the groups, then use `logs tail` or a Logs Insights `start-query`.

```bash
aws logs describe-log-groups --log-group-name-prefix PhysicalAiAutoOrchestration
```

The desktop's setup log is `desktop/logs/<instance-id>/desktop.log`.

## The rules of a raw read

- A raw read of a result file (`summary.json`, `result.json`, `quality.json`, a gate or batch file) is only for a run
  on the operator's own data. For a run on PhysicalAI-AV or NVIDIA scenes, give the owner the states, counts and IDs
  that the CLI prints (`pai runs show`, `pai flywheel …`) and the run's `pai ui` page for the values, never the file.
  `pai runs show` and `pai runs lineage` name a run's inputs.
- The Skill rules of SKILL.md apply to every raw read: reads only, no secret reads, and the prefixes to stay off.
