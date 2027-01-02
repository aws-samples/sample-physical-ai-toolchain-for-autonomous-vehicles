# What bills

What bills while nothing runs (the idle floor), what each run bills, and how to set a budget. For an amount, use the
[AWS Pricing Calculator](https://calculator.aws/). To stop what bills, see [teardown.md](teardown.md).

## Summary

The default deployment bills also while nothing runs. These stacks bill while they exist:

| Stack | Bills while idle | Created when |
|---|---|---|
| `PhysicalAiAutoNetwork` | a NAT gateway, by the hour | always, except in an existing VPC |
| `PhysicalAiAutoDataLake`, `PhysicalAiAutoArtifacts` | KMS keys, S3 storage | always |
| `PhysicalAiAutoBase`, `PhysicalAiAutoLakeCacheFill` | secrets and their KMS key (`[global] secrets_key`), the cached images in ECR | by default |
| `PhysicalAiAutoOrchestration` | CloudWatch alarms, and the [Outer loop](#the-scheduled-outer-loop) | `[stages.orchestration] enabled` |
| `PhysicalAiAutoOps` | a KMS key and custom metrics | by default (`[ops] enabled`) |
| `PhysicalAiAutoLineage` | Neptune Serverless | `[stages.lineage] enabled` |
| `PhysicalAiAutoHyperPod` | the instances of the cluster | `[stages.hyperpod] enabled` |
| `PhysicalAiAutoTracking` | the MLflow App | `[tools.tracking] enabled` |

- The search index and ECR images bill their storage.
- These bill only when you use them: the [GPU runs](#per-run), Fargate, the NAT gateway per GB, S3 Metadata per update
  (`[storage] metadata = false` turns it off), Athena, CodeBuild, Step Functions and Lambda.
- `pai infra deploy` asks for `--allow-standing-cost` before it adds Neptune, HyperPod, the MLflow App or the Outer
  loop.

### Ingest options

These options bill for each drive or file that you bring in:

- **Captions** (on by default): a GPU Batch job for each drive. With `[stages.captions] windows = 0`, its GPU time
  grows with the drive. A job that starts before `pai cache fill` stores nothing and bills its start.
- **Anonymise**: a GPU Batch job and a copy for each camera file.
- **Recordings** and `pai data ncore`: a Fargate Spot probe for each recording file, and an On-Demand Fargate job
  (8 vCPU) for each rig upload or conversion.

## Idle floor per region

| Layout | Bills while idle |
|---|---|
| The default set, one region | the NAT gateway, KMS keys, secrets, alarms and storage |
| Each more GPU region | a NAT gateway, KMS keys, secrets and storage of its own |
| In an existing VPC (`vpc_id`) | the default set without the NAT gateway, and your egress per GB |
| Data kept (`pai infra teardown --keep-data`) | S3 storage, desktop AMI snapshots, KMS keys. With lineage tables, also Neptune and the NAT gateway ([teardown.md](teardown.md#keep-the-data-and-deploy-again)) |

An open `pai ui` page bills its AWS reads. The `resume/` folder of a failed run bills until you delete it.

## Per run

A run bills its instance or its Fargate job while it runs:

| Run | Bills |
|---|---|
| upload, QC and split | Fargate, and the disk above 20 GiB (`[stages.ingest] disk_gib`) |
| `pai search embed` | one GPU Batch job |
| `pai launch transfer`, one clip | one `g7e.2xlarge` |
| `pai launch alpagym` (smoke run) | one `g6e.12xlarge` |
| `pai launch alpasim --driver vavam` | one `g6e.4xlarge` |
| `pai launch alpasim --driver alpamayo1_5` | one `g6e.12xlarge` |

These are the first types that a run tries; its plan prints the whole list. The root volume of a GPU instance bills with
it. A run bills at most the hours of its billing guard, times the attempts that
[limits.md](limits.md#how-the-guards-work) gives. The NVIDIA Omniverse NuRec render service (`pai launch nurec-serve`)
bills until its idle time ends. A library batch of the Starter [tier](flywheel-ops.md#tiers) bills 30–60 NVIDIA AlpaSim
launches.

### The time of a run, a board and a scene

The CLI prints the hours of each instance type. For the cost, give them to the
[AWS Pricing Calculator](https://calculator.aws/). The hours leave out boot, shutdown and earlier Spot attempts.

| To see the hours of | Run |
|---|---|
| A run, its input runs and the runs that read it | `pai runs lineage <stage>/<run-id> --time` |
| A scene | The same command with the scene's NuRec run |
| Each row of a benchmark board | `pai flywheel bench show <suite>`, its `time:` lines |

### The scheduled Outer loop

With `[tools.flywheel] schedule = true`, a library batch starts at each `schedule_cron` time
([orchestration.md](orchestration.md#the-scheduled-outer-loop)). Each start bills the GPU launches of
that batch. A library larger than `schedule_max_launches` is refused. To stop the loop, set `schedule = false` and
deploy `PhysicalAiAutoOrchestration`.

### NAT data and caches

A NAT gateway bills per GB of each internet download that is not in a cache. The NVIDIA Alpamayo weights are 22–67
GB. S3 traffic to another region bills per GB too. `pai cache fill` fills the shared cache and the ECR image caches once
per pinned release, which then bill their storage.

### GPU desktop

- A running desktop bills its instance until the idle stop or the hard limit
  ([limits.md](limits.md#desktop-pai-desktop-launch)). With `--no-idle-stop`, only the hard limit ends it.
- A stopped persistent desktop (`--persist`) bills for its volume, until `pai desktop terminate`
  deletes the desktop and the volume.
- `volume_init_rate` under `[tools.desktop]` bills the volume initialisation of each launch from an image.

## Estimate your own cost

In the [AWS Pricing Calculator](https://calculator.aws/), add the idle floor, the standing stacks that you turn on
and the hours of your GPU runs. Set `budget_usd` above the total.

## Budget and alerts

To get an email when the costs rise, set both of these in `pai.toml`, deploy, and confirm the subscription mail:

```toml
[ops]
budget_usd = <monthly-limit>
alert_email = "<email>"
```

```bash
pai infra deploy PhysicalAiAutoOps
```

This adds the monthly AWS Budget `pai-auto-monthly`, which alerts at 80% and 100% of the cost and at 100% of the
forecast. It also adds a Cost Anomaly Detection monitor, which alerts above `anomaly_threshold_usd`.

- An account can have only one such monitor. If yours has one, set `cost_anomaly = false`.
- In an account with more than one deployment, set `budget_usd` in one only.
- The default `budget_scope = "account"` counts every cost of the account. `"project"` counts only the `Project` tag,
  which must be [active](#activate-the-tags), else the budget sees no cost.

Keep both settings in `pai.toml`. A deploy without them deletes the budget or the subscription.

## Cost-allocation tags

The sample tags what it creates, so that you can group its costs in AWS Cost Explorer:

| Key | Value |
|---|---|
| `Project` | `pai-auto`. IAM conditions use it: do not change it |
| `Application` | `sample-physical-ai-autonomous-vehicle-toolchain` |
| `Environment`, `CostCenter` | `[global] environment` and `cost_center`, or `PAI_ENVIRONMENT` and `PAI_COST_CENTER` for one launch outside Step Functions |
| `Component`, `Stage`, `RunId` | the stack or job, the stage and the run ID of a launch |
| `RunLabel` | the `--run-tag` of a launch |

CodeBuild builds have no tags. To tag what `pai` launches, the operator role needs `ec2:CreateTags`,
`ssm:GetParameter` and `ec2:DescribeLaunchTemplates`.

### Activate the tags

Activation is a billing setting of the whole account: get the account owner's approval first. It works only
in the payer (management) account.

1. Set `[ops] activate_cost_tags = true` in `pai.toml`, then deploy:

    ```bash
    pai infra deploy PhysicalAiAutoOps
    ```

2. Read the status:

    ```bash
    pai infra cost-tags
    ```

    Check: every key except `RunLabel` is `Active`.

A key appears up to 24 hours after it is on a resource. For the keys of the first run, set another `[ops] cost_tags_run`
and deploy again. Activate `RunLabel` in the Billing console. Cost Explorer groups by a tag only from its
activation, and the tags stay active after you destroy the stack.
