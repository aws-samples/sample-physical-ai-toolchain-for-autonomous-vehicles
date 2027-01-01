# Settings and gates of pai.toml

Read this when you turn a stack, a gate or a key of `pai.toml` on or off, or when a deploy plan names a setting.
[overview.md "Stages and stacks"](../../../../docs/overview.md#stages-and-stacks) shows every stack and its gate;
[pai.example.toml](../../../../pai.example.toml) lists every setting with its default.

## Where a setting goes

- Every gate and key goes in `pai.toml` (git-ignored), in its section: for example `enabled = true` under
  `[stages.search]`.
- `docs/pai-toml-settings-reference.md` explains every setting. `pai.example.toml` lists each with its default and a
  one-line note on its cost. `pai config show` prints each value and where it comes from; `--json` adds the full
  description.
- Keys with a value (`budget_usd` under `[ops]`, the ARNs) go in `pai.toml` too. `pai.toml` is git-ignored, so an ARN
  with the account ID can be there.

## Stacks and gates

- A deploy with no STACK takes the default set and the gates of `pai.toml`. Every other stack has one gate
  (`bin/lib/stacks.sh`) that `pai infra deploy` adds by itself for a stack that it names.
- The default set starts with `PhysicalAiAutoNetwork` (the one VPC of each region), `PhysicalAiAutoDataLake` (the
  data lake and the restricted bucket) and `PhysicalAiAutoArtifacts` (the artifacts bucket of each GPU region). CDK
  deploys them first. The other stacks find them through the SSM contract (`network/*`, `datalake/*`, `artifacts/*`).
  A stack named alone needs them deployed, or `--deps`.
- `PhysicalAiAutoLakeCacheFill` (the data-lake side of `pai cache fill`, in the data-lake region) is in the default
  set while a caption path runs: `[stages.captions] enabled` (the default) or the HyperPod captions. Its setting
  `[tools.lake-cache-fill] enabled` is on by default. If it is off while a caption path runs, the synth stops and
  names it ([cache-fill D2](../../../../docs/design/cache-fill.md)).
- The boolean gates that change a deployed stack (`[stages.anonymise] enabled`, `[stages.recordings] enabled`,
  `[stages.dataset-import] enabled`, `[stages.captions] tags`, `[stages.search] tags`, `[storage] data_lake_read`,
  `[tools.desktop] trigger` and `bedrock`), the attach keys and the storage keys go in the deployment's `pai.toml`. A
  deploy without them removes what they add, so the deploy stops while one is missing. `[stages.captions] enabled` is on
  by default: only `false` removes the captions, with a note and no stop.
- `[storage] pii_strict_reads = true` makes every lake clip read of a compute role tag-conditioned: the GPU roles
  and the desktop with `data_lake_read`, the auto-caption job, search, HyperPod Stage 3, lineage. It is off by
  default and an organisation's choice ([organisation-rollout.md](../../../../docs/organisation-rollout.md)).
- Each stack's description holds the sample's Solution Adoption ID and tags. To leave it out, set
  `[global] solution_adoption_metrics = false` in `pai.toml`, or `PAI_SOLUTION_ADOPTION_METRICS=false`, before the
  deploy ([solution-adoption-metrics.md](../../../../docs/solution-adoption-metrics.md)).

## Billing guards and log retention

- A stage's billing guard is `guard_min` (minutes) in its `[stages.<stage>]` section; the default and the range are
  in `pai.example.toml`. Direct EC2 uses it at the next launch. Step Functions and Batch use it after
  `pai infra deploy PhysicalAiAutoOrchestration` and `pai infra deploy PhysicalAiAutoGpuBatch`
  ([limits.md](../../../../docs/limits.md)).
- The log retention goes in `pai.toml` `[global]`: `log_retention_days` (default 30) and `audit_log_retention_days`
  (default 90, the VPC flow logs), each a value that CloudWatch Logs accepts. A deploy without them sets the defaults
  again, and a shorter retention deletes the older events.

## Standing costs

- The first deploy of a stack with a standing cost (Neptune, HyperPod, MLflow App) needs `--allow-standing-cost`.
  The plan warns, and its `start it:` line carries the flag. Show the operator
  [cost-model.md](../../../../docs/cost-model.md) first.
- `[tools.flywheel] schedule = true` (needs `[stages.orchestration] enabled = true`) adds the scheduled Outer loop to
  `PhysicalAiAutoOrchestration`: GPU launches at each time of `schedule_cron`, at most `schedule_max_launches`. Its
  plan warns that `PhysicalAiAutoOrchestration` with the schedule has a standing cost until it is deployed, and its
  `start it:` line carries `--allow-standing-cost`
  ([cost-model.md "The scheduled Outer loop"](../../../../docs/cost-model.md#the-scheduled-outer-loop)).
  `schedule = false` and a deploy stop it.
