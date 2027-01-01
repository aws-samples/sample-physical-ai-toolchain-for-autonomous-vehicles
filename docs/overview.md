# Overview

How the pipeline works: the eight stages, the stacks behind them, and how the data moves from a drive recording to a
tested driving model. The stages follow the [reference architecture](#reference-architecture). To deploy the sample,
follow the [Quick start](../README.md#quick-start).

## Data flow

```mermaid
flowchart LR
  car(["`Vehicle recordings
camera mp4, ROS bag, MCAP`"])
  hf(["`NVIDIA PhysicalAI-AV on Hugging Face
NVIDIA NCore clips, NVIDIA scenes`"])
  subgraph restricted ["Restricted bucket"]
    raw[("raw/")]
    val[("validated/")]
    qua[("quarantine/")]
    rnc[("ncore/: your recordings")]
  end
  subgraph lake ["Data lake bucket"]
    anon[("anonymised/")]
    clips[("clips/ with captions and tags")]
    cat[("catalog/: catalogue records")]
  end
  idx[("S3 Vectors index")]
  hits(["Search hits"])
  subgraph art ["Artifacts bucket, GPU region"]
    aclips[("clips/")]
    anc[("ncore/")]
    tr[("runs/stage=transfer: variants")]
    nr[("runs/stage=nurec: USDZ scene")]
    gym[("runs/stage=alpagym: driver")]
    sim[("runs/stage=alpasim: metrics, video")]
    rj[("runs/stage=rollout-judge: advisory outcomes")]
  end
  athena["Query: Athena"]
  neptune["Lineage: Neptune"]
  car -->|"pai data upload"| raw
  raw -->|"QC pass"| val
  raw -->|"QC fail"| qua
  val -->|"split"| clips
  val -.->|"anonymise"| anon
  anon -.->|"split"| clips
  raw -.->|"recording job, pai data ncore"| rnc
  clips -.->|"pai search embed"| idx
  idx -.->|"pai search query"| hits
  clips -->|"pai data sync-clips"| aclips
  rnc -.->|"pai data ncore-export"| anc
  aclips -->|"pai launch transfer"| tr
  hits -.->|"pai pipeline run --search-run"| tr
  hf -.->|"--input ncore"| tr
  hf -->|"--clip-id"| nr
  anc -.->|"--dataset-s3"| nr
  tr -.->|"pai data sync-ncore, then --dataset-s3"| nr
  nr -->|"--nurec-run"| sim
  hf -->|"NVIDIA scenes"| gym & sim
  gym -->|"--alpagym-run"| sim
  sim -.->|"pai launch rollout-judge"| rj
  tr & nr & gym & sim -->|"catalogue records"| cat
  cat --> athena
  cat -.-> neptune
```

A dashed arrow is optional or needs a setting. An NVIDIA scene is a ready-made `clipgt-…` scene of the NVIDIA AlpaSim
suites (`--scene-ids`). An NVIDIA Omniverse NuRec scene is one that `pai launch nurec` made (`--nurec-run`). For the
figures, see the [documentation index](README.md#architecture).

## Stages and stacks

```mermaid
flowchart TB
  car(["`Vehicle recordings
camera mp4, ROS bag, MCAP`"])
  op(["`Operator
pai CLI, pai ui`"])
  subgraph lake ["Data-lake region · one VPC: PhysicalAiAutoNetwork"]
    datalake[("`Data lake and restricted bucket
PhysicalAiAutoDataLake`")]
    ingest["`Stages 1–3a: ingest, QC, clip split
Stage 3b: captions after each upload, with the text check
PhysicalAiAutoIngest`"]
    lakefill["`Stage 3b: the word lists and the caption image (pai cache fill)
PhysicalAiAutoLakeCacheFill`"]
    search["`Stage 4: embedding and search
PhysicalAiAutoSearch · [stages.search] enabled = true
PhysicalAiAutoSearchRuntime · [stages.search-runtime] enabled = true`"]
    lineage["`Layer A: lineage
PhysicalAiAutoLineage · [stages.lineage] enabled = true`"]
    query["`Catalogue: Glue and Athena
PhysicalAiAutoQuery`"]
  end
  subgraph gpu ["GPU region · one VPC: PhysicalAiAutoNetwork"]
    artifacts[("`Artifacts bucket
PhysicalAiAutoArtifacts`")]
    base["`Secrets, roles, ECR image caches, shared cache (S3 Files)
PhysicalAiAutoBase`"]
    subgraph stages ["GPU stages: one GPU instance for each run"]
      stage3["`Stage 3: curation, auto-labelling
PhysicalAiAutoCurate · [stages.curate] enabled = true
PhysicalAiAutoAutolabel · [stages.autolabel] enabled = true
PhysicalAiAutoAutolabelTrain · [stages.autolabel-train] enabled = true
PhysicalAiAutoAnnotation · [stages.annotation] enabled = true`"]
      transfer["`Stage 5: Cosmos, Cosmos 3
PhysicalAiAutoTransfer
PhysicalAiAutoTransferMultiview · [stages.transfer-mv] enabled = true
PhysicalAiAutoCosmos3 · [stages.cosmos3] enabled = true`"]
      nurec["`Stage 6: NuRec
PhysicalAiAutoNuRec`"]
      stage7["`Stage 7: NVIDIA AlpaGym, Alpamayo training and export
PhysicalAiAutoAlpaSim, PhysicalAiAutoAlpamayo
PhysicalAiAutoAlpamayoExport · [stages.alpamayo-export] enabled = true`"]
      alpasim["`Stage 8: AlpaSim, the rollout judge, the Alpamayo 2 Edge bench
PhysicalAiAutoAlpaSim, PhysicalAiAutoAlpamayo
PhysicalAiAutoRolloutJudge · [stages.rollout-judge] enabled = true`"]
    end
    scenario["`Stages 5 and 8: the scenario preview, esmini on AWS Fargate
PhysicalAiAutoScenario · [stages.scenario] enabled = true`"]
    batch["`Stages 5, 6 and 8 on AWS Batch
PhysicalAiAutoGpuBatch`"]
    hyperpod["`Stage 3b captions and Stage 7 AlpaGym on HyperPod
PhysicalAiAutoHyperPod · [stages.hyperpod] enabled = true`"]
    orch["`Step Functions for each stage
PhysicalAiAutoOrchestration · [stages.orchestration] enabled = true`"]
    desktop["`GPU desktop, Amazon DCV
PhysicalAiAutoDesktop`"]
    ops["`Dashboard, alerts, cache fill, tracking
PhysicalAiAutoOps
PhysicalAiAutoCacheFill · [tools.cache-fill] enabled = true
PhysicalAiAutoTracking · [tools.tracking] enabled = true`"]
  end
  car -->|"pai data upload: raw/"| datalake
  datalake -->|"S3 events"| ingest
  lakefill -->|"word lists, caption image"| ingest
  datalake -.->|"clips/"| search
  lineage -.->|"reads"| datalake
  query -->|"reads catalog/"| datalake
  datalake -->|"clips/ (pai data sync-clips)"| artifacts
  artifacts & base --> stages
  nurec -->|"scene"| alpasim
  stage7 -->|"trained driver"| alpasim
  op -->|"pai launch"| stages
  op -.->|"pai scenario preview"| scenario
  op -.->|"pai pipeline, pai launch --backend"| orch
  orch -.-> stages & batch & hyperpod
  search -.->|"top hits (pai pipeline run)"| orch
  op -->|"SSM port forward"| desktop
  desktop -->|"reads"| artifacts
  desktop ~~~ ops
  ops -.->|"NuRec images (pai cache fill)"| stages
```

In the figure, a stack without a setting deploys by default. A stack with an `enabled` setting is optional. To deploy
an optional stack, do one of these:

- Turn on its setting in `pai.toml`. [pai.example.toml](../pai.example.toml), which you copy to `pai.toml`, turns on
  several of them.
- Name it in `pai infra deploy <stack>`. This does not work if `pai.toml` turns it off.

For each setting, see [pai-toml-settings-reference.md](pai-toml-settings-reference.md). For the standing cost of each
stack, see [cost-model.md](cost-model.md#summary).

| Stage | What | Main command | Guide |
|---|---|---|---|
| 1–2 | Ingest, QC, your recordings to NVIDIA NCore, anonymisation, public datasets | `pai data upload`, `pai data import` | [Use your own data](deploy-and-run.md#11-use-your-own-data), [datasets.md](datasets.md) |
| 3 | Curation with NVIDIA Cosmos Curator, lidar auto-labels | `pai launch curate`, `pai launch autolabel` | [curate.md](curate.md), [autolabel.md](autolabel.md) |
| 3a | Clip split | automatic | [components.md](components.md#stages-18-and-the-desktop-inputs-outputs-and-roles) |
| 3b | Captions with NVIDIA Cosmos Reason, checked by Cosmos Guardrail | automatic | [Captions](deploy-and-run.md#camera-videos) |
| 4 | Embedding with Cosmos Embed, and search | `pai search query` | [search-tools.md](search-tools.md) |
| 5 | Augmentation with Cosmos or Cosmos 3 | `pai launch transfer` | [Create variants](deploy-and-run.md#7-create-variants), [Cosmos 3 transfer](components.md#cosmos-3-transfer) |
| 6 | Reconstruction with NuRec | `pai launch nurec` | [NuRec workflow](components.md#nurec-workflow) |
| 7 | Training with NVIDIA AlpaGym, NVIDIA Alpamayo benches and export | `pai launch alpagym`, `pai launch alpamayo-bench` | [Alpamayo versions](components.md#alpamayo-versions) |
| 8 | AlpaSim closed-loop validation, the rollout judge | `pai launch alpasim` | [NuRec and AlpaSim options](nurec-alpasim-extras.md) |
| 5–8 | Step Functions and the improve loop | `pai pipeline run` | [orchestration.md](orchestration.md) |
| Lineage | A graph of what each run used and made, and SQL over the catalogue records | `pai lineage build` | [How to query](design/s3-layout.md#how-to-query) |
| Tools | Shared cache, experiment tracking, GPU desktop | `pai cache fill`, `pai desktop launch` | [desktop.md](desktop.md), [Experiment tracking](optional-parts.md#experiment-tracking) |

Three parts of stages 1–2 are optional and have no stack of their own: recordings (`[stages.recordings]`), anonymisation
(`[stages.anonymise]`) and public datasets (`[stages.dataset-import]`). To turn one on, set `enabled = true` and
[deploy the two stacks that it changes](deployment-options.md#change-a-deployment).

## Reference architecture

This repository adds these parts to the [reference architecture](../README.md#architecture):

| Part | What this repository builds |
|---|---|
| Stage 4 search | Cosmos Embed in an Amazon S3 Vectors index, with hybrid search (`PhysicalAiAutoSearch`) |
| Lineage (Layer A) | S3 Tables, Athena and Neptune over the catalogue records (`PhysicalAiAutoLineage`) |
| Catalogue queries | Glue and Athena over `catalog/` (`PhysicalAiAutoQuery`) |
| NuRec novel views | `scripts/nurec_novel_views.sh` |
| Cosmos Sim2Real | `pai launch transfer --preset sim2real` |

## Commands

You operate the pipeline with one command line tool, `pai`. Each command has one of four kinds:

| Kind | What it does |
|---|---|
| read | Only reads from AWS |
| run | Bills, deploys, deletes, uploads or writes. Without `--yes`, it prints its plan and starts nothing |
| secret | Prints or handles a token or a password. Run it in your own terminal, not through a coding agent |
| offline | Does not call AWS |

A plan that passes ends with a `start it:` line. It adds `--yes` and any other flag that the start needs, so run that
line as it is ([ADR-007](adr/ADR-007-cli-plans-by-default.md)). One exception: `pai ui` without `--operate` starts its
local read-only page without `--yes`.

`pai commands` lists each command with its kind, and `pai <command> --help` the options of a command.

The [stage table](#stages-and-stacks) names the guides of the stage commands. The other groups have these guides:

| Commands | For | Guide |
|---|---|---|
| `pai infra`, `pai secrets` | Deploy, and store your tokens | [deploy-and-run.md](deploy-and-run.md) |
| `pai config` | The settings of `pai.toml` | [pai-toml-settings-reference.md](pai-toml-settings-reference.md#change-a-setting) |
| `pai runs` | Follow, read, compare and cancel runs | [orchestration.md](orchestration.md#pai-launch) |
| `pai ui` | The local web page | [pipeline-ui.md](pipeline-ui.md) |
| `pai flywheel` | Failures, comparisons and approvals | [flywheel-ops.md](flywheel-ops.md) |
| `pai labels` | Labels from an external tool | [autolabel.md](autolabel.md#labels-from-an-external-tool-pai-labels) |
| `pai scenario` | Scenarios from a description | [scenario-builder.md](scenario-builder.md) |
| `pai map` | Maps of simulation scenes | [NuRec and AlpaSim options](nurec-alpasim-extras.md#8-map-input-for-nurec-scenes) |
| `pai track` | Experiment tracking in MLflow | [Experiment tracking](optional-parts.md#experiment-tracking) |
| `pai pins` | The pinned versions | [pinned-dependencies.md](pinned-dependencies.md) |
| `pai agent` | What a coding agent can start | [agent-autonomy.md](design/agent-autonomy.md) |

## Tested on AWS

Each row ran end to end on AWS, on the inputs that it names. A row tests the path, not the quality of a result. Every
feature passes cdk-nag and the offline tests (`make test`) with every stack on. After each deploy, do the
[checks after deployment](checks-after-deployment.md).

| Stage | What ran | Instances |
|---|---|---|
| 1–3a | An mp4 upload, QC, split. Public datasets and your ROS and MCAP recordings, to NCore. Anonymisation | `g6.2xlarge` (anonymisation) |
| 3, 3b | Captions on EC2 and GPU Batch. Cosmos Curator. Auto-labels, their training and review | `g6e.xlarge`, `g6e.12xlarge`, `g5.2xlarge`, `g6.xlarge` |
| 4 | Embedding, queries, the search runtime, search then generate | |
| 5 | Cosmos and Cosmos 3 on mp4 and NCore clips. The `transfer-mv` run | `g7e.2xlarge`, `g7e.4xlarge`, `p5.4xlarge`, `p5.48xlarge`, `p5en.48xlarge` |
| 6 | NuRec on EC2 and Batch, with render, serve and Spot resume | `g7e.4xlarge`, `g6e.4xlarge` |
| 7 | AlpaGym on its default NVIDIA scenes. The plan refuses a scene from this pipeline's NuRec | |
| 7 | The Alpamayo export and the training benches | `p5.48xlarge`, `g7e.4xlarge` |
| 8 | AlpaSim with VaVAM and the Alpamayo drivers on NVIDIA and NuRec scenes, scenario libraries, the rollout judge | `g6e.4xlarge`, `g6e.12xlarge`, `g7e.4xlarge`, `g6e.2xlarge` (rollout judge) |
| 5–8 | Step Functions, the improve loop, Flywheel Ops | |
| Tools | Two regions, the desktop, lineage, MLflow, `pai ui`, the budget | |

The AlpaSim rows ran with the [AlpaSim patches](alpasim-patches.md), except the AWS Batch job and the desktop's manual
driving.

## Known limits

- **One account.** The tested features ran in one AWS account. No external party reviewed the sample.
- **Not measured:** the recall of the anonymisation, and how well the rollout judge agrees with people.
- **HyperPod:** the tests did not run the captions or AlpaGym on a cluster. Before you use it, do
  [its checks](orchestration.md#checks-after-deployment) and plan the [capacity](components.md#capacity-and-regions).
- **The `transfer-mv` run:** NVIDIA trained the checkpoint with World Scenario Map (WSM) controls, and the default
  `--mv-control lidar` gives lidar depth. To use WSM controls:
  1. Run `pai launch cosmos3-wsm --wsm-v3` on an NVIDIA PhysicalAI-AV clip (`--clip-id`).
  2. Add `--mv-control s3 --mv-control-s3 <run folder>/controls/wsm3/` to `pai launch transfer-mv`.
- **Inputs:** the pipeline reads camera video, ROS bag and MCAP. NuRec reads NCore, so an mp4 drive reaches it only
  through the [COLMAP path](components.md#a-scene-from-one-camera-colmap).
- **AMI IDs** resolve to the latest Deep Learning AMI at deploy time, so a deploy can change them.
