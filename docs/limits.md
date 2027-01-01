# Limits: billing guards, instance types and caps

This page gives the time limit, the GPU and the caps of each run, and how to change them. The time limit, or *billing
guard*, ends a run that hangs, so that it stops billing. The plan of a run prints its guard. For what it can cost, see
[cost-model.md](cost-model.md#per-run).

## How the guards work

| Runs on | At the limit | A run can bill at most |
|---|---|---|
| A GPU instance (Amazon EC2) | A timer shuts the instance down, which terminates it | Twice its guard: after a Spot reclaim, the run starts once more under the same run ID. Without Step Functions, this needs the `pai launch` terminal to stay open |
| AWS Batch, started by Step Functions | Batch stops the job | Three times its guard: after two Spot reclaims, Step Functions runs the job once more On-Demand |
| Amazon SageMaker HyperPod | **There is no guard** | Until you [destroy the cluster](teardown.md) |

## Changing a limit

| To | Do this |
|---|---|
| Try another instance type | Add `--types <type>` to `pai launch <stage>`, once for each type. A type that is not tested can fail after it starts to bill |
| Change a guard | Set `guard_min = <minutes>` in the section of the stage in `pai.toml` (default and range: `pai.example.toml`). For `transfer`, it is the guard of one video. For Step Functions and AWS Batch, then deploy `PhysicalAiAutoOrchestration` and `PhysicalAiAutoGpuBatch` |
| Run more ingest jobs at once | Set `max_vcpus` in `[stages.ingest]`, `[stages.recordings]` or `[stages.dataset-import]` (default 16 each), and deploy `PhysicalAiAutoIngest` |

Change `max_vcpus` while no ingest job runs. Else the old compute environment and its security group can stay. Delete
them after the job, because the security group blocks the deletion of `PhysicalAiAutoNetwork`.

## Stages 1–4

A change of a setting works after a deploy. A guard without a setting is fixed.

| Job | Runs on | Guard |
|---|---|---|
| Quality check | Fargate Spot | 15 min |
| Clip split | Fargate Spot | 4 h, `[stages.ingest] split_timeout_hours` |
| Probe of a recording | Fargate Spot | 30 min |
| Extraction of a recording | Fargate On-Demand | 6 h |
| `pai data ncore` | Fargate On-Demand | 2 h |
| `pai data import` | Fargate On-Demand | 6 h for each part of the import |
| Anonymisation | GPU Batch (`g6`) | 6 h |
| Captions | GPU Batch (`g6`, `g6e`) | 8 h, `[stages.captions] timeout_hours` |
| `pai search embed` | GPU Batch (`g6`, `g5`, `g6e`) | 24 h, `[stages.search] embed_timeout_hours`. It also ends after 60 min without progress, `embed_stall_minutes` |
| `pai search query` | An EC2 instance, or the search runtime | 1.5 h. The runtime ends after 5 min idle, and after 1 h at most |
| `pai cache fill` | AWS CodeBuild | 2 h on the data-lake side, 8 h for each build on the GPU side |

- **Disk.** The video of a camera must fit on the disk of its job. A split also keeps its clips there, so it needs about
  twice the size of the video. Set `[stages.ingest] disk_gib` (default 100, 21 to 200).
- **Jobs at once.** The GPU jobs of anonymisation and of captions use up to 16 vCPUs each, and `pai search embed` 8.
- **Quota.** A recording job needs a Fargate On-Demand quota of 8 vCPUs in the data-lake region.

## GPU runners (`pai launch <stage>`)

| `pai launch` | Guard | Tries first | Needs |
|---|---|---|---|
| `transfer` | 3.3 h for one video | `g7e.2xlarge` | One GPU with about 65 GB |
| `transfer-mv` | 4 h for one preset, with the default of 3 chunks | `g7e.48xlarge` | 8 GPUs |
| `cosmos3` | 3.6 h | `g7e.2xlarge` | One GPU with 80–96 GB |
| `cosmos3-caption` | 3.3 h | `g7e.2xlarge` | One GPU with 80–96 GB |
| `cosmos3-transfer` | 4.6 h | `g7e.2xlarge` | One GPU with 80–96 GB |
| `cosmos3-wsm` | 3 h | `g7e.2xlarge` | RTX PRO 6000 |
| `cosmos3-auto` | 7 h | `p5en.48xlarge` | 8 × H200 or B200 |
| `nurec` | 5.8 h: `guard_min`, and 30 min for the quality check | `g6e.4xlarge` | RT cores (no P family), 128 GB of RAM |
| `nurec-render` | 4 h | `g6e.4xlarge` | RT cores (no P family), 128 GB of RAM |
| `nurec-serve` | 5 h | `g6e.4xlarge` | RT cores (no P family), 128 GB of RAM |
| `alpagym` | 4 h | `g6e.12xlarge` | 2 or more GPUs with RT cores and 40 GB |
| `alpamayo-export` | 8 h | `g7e.4xlarge` | RTX PRO 6000 |
| `alpasim` | 3 h | `g6e.4xlarge` with the default driver | RT cores |
| `alpasim-env` | 4 h | `g6e.4xlarge` | RT cores |
| `rollout-judge` | 5.75 h | `g6e.2xlarge` | L40S or RTX PRO 6000 |
| `curate` | 7 h | `g6e.2xlarge` | One GPU with 48 GB |
| `autolabel` | 2 h | `g6.2xlarge` | One GPU |
| `annotation` | 1.5 h | `g6.xlarge` | One GPU |
| `autolabel-train` | 10 h | `g6e.8xlarge` | One GPU |

These options make the guard longer:

| Option | Adds |
|---|---|
| `transfer` with more videos (clips × presets) | 22 min for each further video, and 10 min for each further preset |
| `transfer --input ncore` | 20 min |
| `transfer --clips-seconds 20` | 20 min for each video |
| `transfer-mv` with more presets or chunks | 30 min for each further chunk of each preset |
| `nurec --instant-nurec`, `nurec --harvest` | 30 min, 150 min |
| `alpasim` with an NVIDIA Alpamayo 2 Edge driver | 45 min |
| `alpasim --renderer omnidreams`, `--renderer sim-auto` | 60 min, 90 min |

- **More than 24 videos.** One `transfer` instance makes at most 24. For more, use `pai pipeline run`, or
  `--clips-prefix`, which starts one instance for each clip. `--max-clips` (default 20) limits their number.
- **`--renderer sim-auto`** tries `g7e` first, then 8-GPU P types that cost much more per hour and need the P-family
  quota. To stay on `g7e`, add `--types g7e.4xlarge --types g7e.8xlarge --types g7e.12xlarge`.

`pai launch alpamayo-bench` runs on Spot only, and does not start again after a Spot reclaim
([continue a bench](components.md#continue-a-bench-after-a-spot-interruption)). Its guard depends on
`--alpamayo-version`:

| `1` | `1.5` | `2` | `2sft` | `2edge` | `2edgesft` |
|---|---|---|---|---|---|
| 3 h | 4 h | 4 h | 5 h | 6 h | 13 h |

## Step Functions (`PhysicalAiAutoOrchestration`)

- Step Functions runs at most `[stages.orchestration] max_running` GPU instances at once (default 4). One more launch
  waits up to 2 hours for a free place. A HyperPod job can wait up to 2 hours in the queue of the cluster.
- `pai pipeline run` refuses a plan longer than 72 hours. Raise `--clips-per-job`, or plan fewer clips.

## Batch (`PhysicalAiAutoGpuBatch`)

- NVIDIA Omniverse NuRec and NVIDIA AlpaSim share up to two `g6e.4xlarge` instances on Spot, and two On-Demand.
- AlpaSim on AWS Batch runs the VaVAM driver only.
- `[stages.transfer] batch_types = ["<type>"]` sets the instance types of `transfer`.

## Scenario preview (`PhysicalAiAutoScenario`)

A preview is one On-Demand Fargate job with a guard of 30 minutes. Four previews can run at once.

## Desktop (`pai desktop launch`)

- **Idle limit:** 30 minutes without a DCV connection, while the desktop is not
  [busy](desktop.md#idle-and-hard-limits). Change it with `--idle-minutes`.
- **Hard limit:** 8 hours. Change it with `--hours`, up to 168.
- At a limit, the desktop terminates with its disk. With `--persist` (On-Demand only) it stops, and its disk goes on
  billing.

Without `--types`, the launch tries `g6.4xlarge`, `gr6.4xlarge`, `g5.4xlarge`, `g6.8xlarge`, `g5.8xlarge`,
`g6e.4xlarge`, `g7e.4xlarge`, then `g6e.8xlarge`.
