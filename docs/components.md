# Pipeline components

This page shows what each part of the pipeline reads and writes, and how to set up the parts that need more than one
setting. To run the pipeline from start to end, follow [deploy-and-run.md](deploy-and-run.md).

| To | Read |
|---|---|
| See the inputs and outputs of a stage | [What each part reads and writes](#what-each-part-reads-and-writes) |
| Use your own tool in place of a stage | [Replace a stage](#replace-a-stage) |
| Blur faces and licence plates | [Anonymisation](#face-and-licence-plate-anonymisation) |
| Make variants of a clip, with your own presets | [Stage 5](#stage-5-scenes-and-preset-files), [its quality check](#stage-5-quality-gate) |
| Generate video with NVIDIA Cosmos 3 | [Cosmos 3](#cosmos-3) |
| Rebuild a drive as a 3D scene | [The NVIDIA Omniverse NuRec workflow](#nurec-workflow) |
| Train or bench NVIDIA Alpamayo | [Alpamayo versions](#alpamayo-versions) |
| Choose or reserve a GPU | [Instance fit](#instance-fit), [Capacity and regions](#capacity-and-regions) |
| Accept the model licences | [Licences and gated models](#licences-and-gated-models) |

## Stages 1–8 and the desktop: inputs, outputs and roles

### What each part reads and writes

The parts hand over files in Amazon S3. There are three buckets: the restricted bucket (originals), the data lake
(clips) and the artifacts bucket (everything on the GPU side). For the full paths, see
[the S3 layout](design/s3-layout.md#the-tree).

| Part | Reads | Writes | Runs on |
|---|---|---|---|
| Quality check | `raw/` of the restricted bucket | A verdict in `validated/` or `quarantine/` | AWS Fargate |
| Recordings | ROS bag or MCAP files and `rig.yaml` in `raw/` | `extracted/` of the restricted bucket | AWS Fargate |
| Anonymisation | The camera videos that passed | `anonymised/` of the data lake | AWS Batch, GPU |
| Clip split | The videos that passed, or `anonymised/` | `clips/` of the data lake | AWS Fargate |
| Captions, with NVIDIA Cosmos Reason | `clips/` of the data lake | `<camera>.captions.json` beside each clip | AWS Batch, GPU |
| Curation, with NVIDIA Cosmos Curator | `clips/` or `datasets/` of the artifacts bucket | `runs/stage=curate/`: clips, vectors, captions | Amazon EC2 |
| Auto-labels | NVIDIA NCore or point clouds, and your checkpoint | `runs/stage=autolabel/`: `cuboids.json` | Amazon EC2 |
| Search, with NVIDIA Cosmos Embed | `clips/` of the data lake, with captions and tags | The Amazon S3 Vectors index | AWS Batch, GPU |
| `transfer`, with NVIDIA Cosmos | A clip or an NCore sequence | `runs/stage=transfer/`: `outputs/`, `rejected/`, `summary.json` | Amazon EC2 or AWS Batch |
| NVIDIA Cosmos 3 | A clip, an NCore sequence or a scenario | `runs/stage=cosmos3/` | Amazon EC2 |
| 3D reconstruction, with NVIDIA Omniverse NuRec | An NCore sequence | `runs/stage=nurec/`: `output/…/last.usdz` | Amazon EC2 or AWS Batch |
| Training, with NVIDIA AlpaGym | NVIDIA scenes | `runs/stage=alpagym/`: `driver/` | Amazon EC2 or HyperPod |
| NVIDIA Alpamayo export | An Alpamayo checkpoint | `runs/stage=alpamayo-export/`: `onnx/`, `engines/`, `plugin/` | Amazon EC2 |
| Simulation, with NVIDIA AlpaSim | A scene (USDZ), a driving model and a map | `runs/stage=alpasim/`: `aggregate/`, `videos/` | Amazon EC2 or AWS Batch |
| Rollout judge | An AlpaSim run | `runs/stage=rollout-judge/`: `outcomes.jsonl`, `summary.json` | Amazon EC2 |

The `runs/` folders of this table are in the artifacts bucket. The full name of a run folder is
`runs/stage=<stage>/dt=<date>/run_id=<run-id>/`.

### Replace a stage

Put the files that your tool makes where the next stage reads them:

| In place of | Do this |
|---|---|
| Ingest and clip split | Copy your videos to `datasets/<name>/` of the artifacts bucket, for `pai launch transfer --clips` or `pai launch curate --clips-prefix` |
| The conversion of recordings to NCore | [Write your own converter](nurec-alpasim-extras.md#22-an-ncore-sequence-from-your-own-converter), for `pai launch nurec --dataset-s3` |
| Auto-labels | [Bring labels from an external tool](autolabel.md#labels-from-an-external-tool-pai-labels) |
| NuRec | Copy your USDZ scene to `runs/own/<name>/` of the artifacts bucket, for [`pai launch alpasim --scene-usdz`](nurec-alpasim-extras.md#5-scene-sync-how-nurec-output-reaches-alpasim) |
| The driving model | Package it as a [driver plugin](nurec-alpasim-extras.md#6-custom-drivers-plugins) |
| Training | [Export the failures to your trainer](flywheel-ops.md#a-trainer-of-your-own) |
| The simulator | Write its runs as an [external stage](design/external-stages.md), and get camera frames from [the render service](nurec-alpasim-extras.md#19-the-nurec-render-service-pai-launch-nurec-serve) |

### Diagrams of each stage

Each diagram names the AWS service, the stack and the IAM role of a stage. A dashed line is an optional path. `RUN` is
the run ID that the command prints. In the GPU region, a folder is in the artifacts bucket unless the diagram says
"data lake". `runs/stage=caption/`, `runs/stage=search/` and `runs/stage=search-query/` are in the data lake.

**Stages 1–3a: ingest, quality check, clip split** ([steps](deploy-and-run.md#11-use-your-own-data)).

```mermaid
flowchart TB
  up(["Upload: pai data upload, with the drive record"])
  subgraph ingest ["PhysicalAiAutoIngest jobs · the restricted bucket and the data lake (PhysicalAiAutoDataLake)"]
    raw[("restricted raw/…/drive_id=DRIVE/CAMERA.mp4")]
    qc["`QC job: AWS Batch on Fargate Spot
QcJobRole`"]
    val[("restricted validated/ with a .qc.json")]
    qua[("quarantine/ with a .qc.json")]
    rec["`[stages.recordings] enabled = true: probe and recording jobs on Fargate
ProbeJobRole, RecordingJobRole`"]
    anon["`[stages.anonymise] enabled = true: EgoBlur Gen2 on GPU Batch
AnonymiseJobRole`"]
    split["`Split job: AWS Batch on Fargate Spot
SplitJobRole`"]
    clips[("data lake clips/…/drive_id=DRIVE/window=4s/ clip=NNNNNN/CAMERA.mp4, done/CAMERA.json, clips.json")]
  end
  up --> raw
  raw -->|"EventBridge OnRawUpload"| qc
  qc -->|"PASS"| val
  qc -->|"FAIL"| qua
  raw -.->|"ROS bag, MCAP: probe, then rig.yaml (last): extraction"| rec
  rec -.->|"camera mp4 in extracted/"| val
  val -->|"EventBridge OnValidated, anonymise off"| split
  val -.->|"OnValidated, anonymise on"| anon
  anon -.->|"anonymised/, OnAnonymised"| split
  split --> clips
```

Split writes a drive's clips only once. To cut a changed video again, upload it with another drive ID. An erased
drive ID stays reserved.

**Stages 3 and 3b: NVIDIA Cosmos Curator and captions** ([curate.md](curate.md),
[captions](deploy-and-run.md#camera-videos)). No caption is stored until you
[fill the cache](deploy-and-run.md#4-store-the-tokens-and-fill-the-cache).

```mermaid
flowchart LR
  subgraph lakeside ["Data-lake region: captions"]
    lake[("data lake clips/")]
    fill["`pai cache fill, the data-lake side: the word lists and the caption image
PhysicalAiAutoLakeCacheFill · LakeCacheFillRole`"]
    lists[("data lake models/: the word lists; ECR pai-auto/cache/caption")]
    cap["`pai launch caption: the same machine for one drive
pai-auto-caption · PhysicalAiAutoIngest`"]
    acap["`auto-caption (on by default): the pai-auto-caption machine, one GPU Batch job per drive's clips.json
PhysicalAiAutoIngest · CaptionJobRole`"]
    capout[("clip=NNNNNN/camera.captions.json and camera.tags.json beside the clips, runs/stage=caption/…/run_id=RUN/")]
  end
  subgraph gpuside ["GPU region: Cosmos Curator"]
    gin[("Artifacts bucket clips/ or datasets/")]
    ecr[("ECR pai-auto/cache/cosmos-curate")]
    cache[("shared cache: cache/curator/models/")]
    sec[("Secrets Manager: HF token, NGC key")]
    cur["`pai launch curate: Cosmos Curator on EC2
PhysicalAiAutoCurate · GpuInstanceRole`"]
    curout[("runs/stage=curate/…/run_id=RUN/")]
  end
  lake --> cap --> capout
  lake -.->|"EventBridge"| acap -.-> capout
  fill --> lists
  lists -->|"text check"| cap
  lists -.-> acap
  gin --> cur --> curout
  ecr -.->|"pull"| cur
  cache --> cur
  sec --> cur
```

**Stage 3: lidar auto-labelling** ([autolabel.md](autolabel.md)).

```mermaid
flowchart LR
  src[("`PhysicalAI-AV NCore on Hugging Face,
or datasets/: NCore of your drives, point clouds`")]
  w[("datasets/autolabel/model/: your checkpoint")]
  inf["`pai launch autolabel: CenterPoint V3 on EC2
PhysicalAiAutoAutolabel · GpuInstanceRole`"]
  lab[("runs/stage=autolabel/…/run_id=RUN/ cuboids.json, detections.jsonl")]
  ann["`pai launch annotation: overlay videos on EC2
PhysicalAiAutoAnnotation · AnnotationInstanceRole`"]
  annout[("runs/stage=annotation/…/run_id=RUN/")]
  desk["`FiftyOne and CVAT review on the desktop
PhysicalAiAutoDesktop · DesktopInstanceRole`"]
  rev[("runs/desktop/labels/SET/")]
  lset[("datasets/labels/SET/")]
  tr["`pai launch autolabel-train: fine-tune on EC2
PhysicalAiAutoAutolabelTrain · AutolabelTrainInstanceRole`"]
  ck[("runs/stage=autolabel-train/…/run_id=RUN/checkpoint.pth")]
  src --> inf
  w --> inf --> lab
  lab -.->|"--autolabel-run"| ann -.-> annout
  lab -.->|"pai-fiftyone load"| desk -.-> rev
  rev -.->|"the operator copies"| lset
  lset -.->|"--labels-s3"| tr
  src -.-> tr
  w -.->|"initial weights"| tr
  tr -.-> ck
  ck -.->|"--checkpoint-s3"| inf
```

**Stage 4: embedding and search** ([search-tools.md](search-tools.md)).

```mermaid
flowchart TB
  clips[("data lake clips/, with camera.captions.json and camera.tags.json beside the captioned clips")]
  embed["`pai search embed: Cosmos Embed on GPU Batch (pai-auto-embed)
PhysicalAiAutoSearch · EmbedJobRole`"]
  os[("S3 Vectors indexes pai-auto-search-index/clips-cosmos-embed1-*, SSE-KMS")]
  embout[("runs/stage=search/…/run_id=RUN/")]
  ec2q["`pai search query on EC2 without the runtime
EmbedRole`"]
  rt["`AgentCore Runtime: text tower on CPU
PhysicalAiAutoSearchRuntime · SearchRuntimeRole`"]
  model[("Artifacts bucket cache/hf/: Cosmos Embed")]
  res[("runs/stage=search-query/…/run_id=RUN/result.json")]
  tags["`[stages.search] tags = true: Lambda and Bedrock
TagsFnRole`"]
  tagout[("clip=NNNNNN/camera.tags.json")]
  clips --> embed -->|"vectors"| os
  embed --> embout
  os --> ec2q --> res
  os -.->|"query, get"| rt
  model -.-> rt
  rt -.->|"the operator's pai search query writes"| res
  clips -.->|"each camera.captions.json"| tags -.-> tagout
```

**Stage 5: Cosmos and Cosmos 3.** The outputs go through the [quality gate](#stage-5-quality-gate).

```mermaid
flowchart LR
  clips[("`clips/ (pai data sync-clips), or data lake
clips/ with [storage] data_lake_read = true`")]
  ncore[("`--input ncore: PhysicalAI-AV NCore
on Hugging Face, or datasets/`")]
  hits(["pai pipeline run --search-run …: Stage 4 top hits"])
  sec[("Secrets Manager: HF token")]
  cache[("shared cache: cache/hf/")]
  ec2["`pai launch transfer: Cosmos on EC2
PhysicalAiAutoTransfer · GpuInstanceRole`"]
  batch["`--backend batch: TransferBatch on AWS Batch
PhysicalAiAutoGpuBatch · TransferJobRole`"]
  mv["`[stages.transfer-mv] enabled = true: pai launch transfer-mv, 8 GPUs
PhysicalAiAutoTransferMultiview · GpuInstanceRole`"]
  c3["`pai launch cosmos3, cosmos3-wsm, cosmos3-auto, cosmos3-caption, cosmos3-transfer on EC2
PhysicalAiAutoCosmos3 · Cosmos3InstanceRole`"]
  out[("runs/stage=transfer/…/run_id=RUN/ outputs/, rejected/, summary.json")]
  c3out[("runs/stage=cosmos3/…/run_id=RUN/")]
  clips --> ec2 & batch
  ncore -.-> ec2 & batch
  ncore -.->|"--clip-id, --ncore-s3"| mv
  hits -.->|"Step Functions pai-auto-transfer"| batch
  sec --> ec2 & batch & mv & c3
  cache -.-> ec2 & mv & c3
  ec2 & batch --> out
  mv -.-> out
  clips -.->|"clips/ of the artifacts bucket only"| c3
  ncore -.-> c3
  c3 -.-> c3out
  c3out -.->|"cosmos3-wsm --wsm-v3: --mv-control s3 --mv-control-s3 …/controls/wsm3/"| mv
```

**Stages 6–8: NVIDIA Omniverse NuRec, NVIDIA AlpaGym, NVIDIA AlpaSim and the rollout judge**
([orchestration.md](orchestration.md), [NuRec and AlpaSim options](nurec-alpasim-extras.md)).

```mermaid
flowchart LR
  pai[("`PhysicalAI-AV on Hugging Face:
NCore clips, NuRec scenes`")]
  ds[("`datasets/: NCore of your drives,
OpenDRIVE maps`")]
  ngc[("`nvcr.io: nre-ga for AlpaGym,
NGC PyTorch for the Harmonizer,
NGC key in Secrets Manager`")]
  nurec["`pai launch nurec: NuRec on EC2, or Batch NuRecAvBatch
PhysicalAiAutoNuRec · GpuInstanceRole
PhysicalAiAutoGpuBatch · NuRecJobRole`"]
  usdz[("runs/stage=nurec/…/run_id=RUN/ output/…/last.usdz")]
  render["`pai launch nurec-render: NuRec render for a rig + Harmonizer on EC2
PhysicalAiAutoNuRec · GpuInstanceRole`"]
  frames[("runs/stage=nurec-render/…/run_id=RUN/ raw/, harmonized/, video/")]
  serve["`pai launch nurec-serve: NuRec renderer on the instance's loopback, EC2
PhysicalAiAutoAlpaSim · AlpaSimInstanceRole`"]
  client(["`Outside simulator or ROS stack:
SSM port forward, the operator's credentials`"])
  gym["`pai launch alpagym: AlpaGym RL of Alpamayo on EC2
PhysicalAiAutoAlpaSim · AlpaSimInstanceRole`"]
  hp["`[stages.orchestration] hyperpod = true: AlpaGym on Slurm
PhysicalAiAutoHyperPod · ClusterExecRole`"]
  drv[("runs/stage=alpagym/…/run_id=RUN/ driver/")]
  sim["`pai launch alpasim: AlpaSim on EC2, or Batch AlpaSimBatch
PhysicalAiAutoAlpaSim · AlpaSimInstanceRole
PhysicalAiAutoGpuBatch · AlpaSimJobRole`"]
  ecr[("ECR alpasim-base")]
  nrimg[("`ECR nurec-run, nurec-tools:
pai cache fill --fill nurec`")]
  plug[("models/alpasim/: custom drivers, EC2 only")]
  wm[("`Hugging Face: OmniDreams and Cosmos 3 weights,
Cosmos Guardrail`")]
  simout[("runs/stage=alpasim/…/run_id=RUN/ aggregate/, videos/")]
  lab[("runs/stage=autolabel/…/run_id=RUN/")]
  judge["`pai launch rollout-judge: Cosmos Reason on EC2
PhysicalAiAutoRolloutJudge · RolloutJudgeInstanceRole`"]
  jout[("runs/stage=rollout-judge/…/run_id=RUN/ outcomes.jsonl, summary.json")]
  pai -->|"--clip-id"| nurec
  ds -.->|"--dataset-s3"| nurec
  lab -.->|"--autolabel-run, a lidar scene from your drives"| nurec
  ngc -->|"pull"| gym & render
  nrimg -->|"pull"| nurec & render & sim & serve
  nurec --> usdz
  usdz -.->|"--nurec-run"| sim & render & serve
  client -.->|"gRPC render_rgb, operator data only"| serve
  ds -.->|"--rig-json"| render
  render --> frames
  pai -->|"NVIDIA scenes"| gym & sim
  gym --> drv
  hp -.-> drv
  drv -.->|"--alpagym-run"| sim
  ecr -.->|"pull, push"| gym & sim
  plug -.->|"--driver-plugin"| sim
  wm -.->|"--renderer omnidreams or sim-auto, EC2 only"| sim
  ds -.->|"--scene-map"| sim
  sim --> simout
  simout -.->|"[stages.rollout-judge] enabled = true"| judge --> jout
```

**Stage 7: NVIDIA Alpamayo training and export, and the Stage 8 bench of Alpamayo 2 Edge**
([Alpamayo versions](#alpamayo-versions), [export design](design/alpamayo-export.md)).

```mermaid
flowchart LR
  op(["`Operator: pai launch alpamayo-bench,
tag AlpamayoVersion`"])
  cfg[("code/config/alpamayo_job.env")]
  hf[("`Hugging Face: Alpamayo weights, PhysicalAI-AV;
HF token in Secrets Manager`")]
  sft["`Alpamayo SFT benches and the 2 Edge open-loop bench (Stage 8) on EC2 Spot
PhysicalAiAutoAlpamayo · AlpamayoInstanceRole`"]
  sftout[("runs/stage=alpamayo1/, stage=alpamayo15/, stage=alpamayo2super/, stage=alpamayo2edge/, stage=alpamayo2edgesft/")]
  ckpt[("datasets/alpamayo/NAME/: an R1 fine-tune the operator puts")]
  smp[("datasets/alpamayo2edge/samples/NAME/SHA256/")]
  exp["`pai launch alpamayo-export: TensorRT Edge-LLM on EC2
PhysicalAiAutoAlpamayoExport · AlpamayoExportInstanceRole`"]
  expout[("`runs/stage=alpamayo-export/…/run_id=RUN/ onnx/,
engines/sm120/, accuracy/, plugin/`")]
  models[("models/alpasim/alpamayo-edge/RUN/")]
  sim(["pai launch alpasim --driver-plugin …: Stage 8"])
  op --> sft
  cfg -.-> sft
  hf --> sft & exp
  smp -.->|"--samples, 2 Edge"| sft
  sft --> sftout
  ckpt -.->|"--alpamayo-checkpoint"| exp
  exp --> expout
  expout -.->|"--write-plugin, then pai data promote-export"| models
  models -.-> sim
```

A run that makes a model from Alpamayo weights puts `LICENSE.OpenMDW-1.1` and a `NOTICE` next to the model. Keep them
with the model when you copy it ([licence notes](../THIRD_PARTY_LICENSES.md#licence-notes-for-operators)).

**GPU desktop** ([desktop.md](desktop.md)).

```mermaid
flowchart LR
  op(["Operator: pai desktop launch"])
  subgraph desk ["PhysicalAiAutoDesktop · GPU region"]
    dcv["`GPU desktop on EC2: Amazon DCV on 127.0.0.1, tools
DesktopInstanceRole`"]
  end
  gin[("`Artifacts bucket (PhysicalAiAutoArtifacts), read: code/scripts/ code/config/ datasets/
clips/ runs/* desktop/ models/alpasim/`")]
  fs[("`S3 Files: cache/ at /mnt/cache,
runs/* read-only at /mnt/runs`")]
  ecr[("ECR alpasim-base, nurec-run")]
  sec[("Secrets Manager: NGC key, HF token")]
  ssm[("`SSM desktop/INSTANCE-ID/:
DCV token, password`")]
  dout[("`desktop/logs/INSTANCE-ID/,
runs/desktop/labels/, desktop/workspace/`")]
  lake[("data lake clips/, with [storage] data_lake_read = true")]
  cat[("data lake catalog/: the catalogue records of pai-run, with [tools.desktop] trigger = true")]
  op -->|"SSM port forward"| dcv
  gin -->|"read"| dcv
  fs --- dcv
  ecr -.->|"pull"| dcv
  sec --> dcv
  dcv -->|"writes per launch"| ssm
  dcv --> dout
  lake -.-> dcv
  dcv -.->|"writes per start"| cat
```

<a id="your-recordings-stage-12"></a>

## Your recordings (Stages 1–2)

With `[stages.recordings] enabled = true`, you can upload ROS bag and MCAP recordings. The recording job puts all
sensors of a drive on one clock and writes them to `extracted/` in the restricted bucket.

1. Turn on [anonymisation](#face-and-licence-plate-anonymisation) before the first upload. Without it, the camera videos
   reach `clips/` unblurred.
2. Split a recording that is longer than one hour. The job refuses it.
3. Follow [the steps for recordings](deploy-and-run.md#your-recording), which include the conversion to NCore
   ([recording design](design/multi-sensor-ingest.md)).

## Face and licence-plate anonymisation

Anonymisation blurs faces and licence plates in every camera video that you upload, before the pipeline cuts it into
clips. It uses Meta EgoBlur Gen2, and is off by default ([anonymisation design](design/anonymisation.md)).

> [!WARNING]
> Turn it on and deploy it before the first upload. Clips that were cut before stay unblurred. To blur them, upload the
> drive again with another drive ID.

For the licences of EgoBlur and x264, see the [licence notes](../THIRD_PARTY_LICENSES.md#licence-notes-for-operators).

### Set up the models

Do these steps once for each deployment. `pai preflight` checks each step.

1. Open [Meta's EgoBlur page](https://www.projectaria.com/tools/egoblur/) and submit your email. This accepts the
   [EgoBlur Model License Agreement](https://www.projectaria.com/tools/egoblur/license/). Download the Gen 2 face and
   licence-plate models into one folder, and name them `face.jit` and `lp.jit`.
2. Check the models. The command also downloads two test images, and does not call AWS:

   ```bash
   pai data anonymise-stage --dir <folder>
   ```

   Check: the command prints `ok` for each model. If one does not match, download it again. If Meta changed the files,
   also add the `face_sha256` and `lp_sha256` lines that the command prints in step 3.
3. Turn on anonymisation in `pai.toml`:

   ```toml
   [stages.anonymise]
   enabled = true
   ```

4. Upload the files to the data lake:

   ```bash
   pai data anonymise-upload --dir <folder> --src-region <data-lake-region>
   ```

   Check: the upload lists four files.
5. Deploy the two stacks in the data-lake region:

   ```bash
   pai preflight
   pai infra deploy PhysicalAiAutoDataLake PhysicalAiAutoIngest --region <data-lake-region>
   ```

   Check: every `PhysicalAiAutoIngest` line of `pai smoke` is PASS, with `models/anonymise/egoblur-gen2/… present`.

### Rules for the originals and the clips

| To | Do this |
|---|---|
| Let a role other than the ingest jobs read the originals, for example AWS Backup or Macie | Add it to `[storage] raw_readers` |
| Delete the originals after N days | Set `raw_retention_days = <N>` under `[storage.lifecycle]`. It also expires the copies tagged `pai-pii=unredacted`. S3 deletes the old versions after the noncurrent days of each bucket |
| Let compute roles read only clips tagged `pai-pii=redacted` or `none` | Set `[storage] pii_strict_reads = true` ([data handling](organisation-rollout.md#data-handling)) |

- Do not put originals into `datasets/`: files there skip anonymisation. Copy them from `anonymised/` or `clips/`.
- Do not put people's names or plate numbers in drive or file names. Every role that can list a bucket sees them.
- Upload camera files of one hour or less. A longer file can reach the time limit of the anonymisation job.

## Stage 5: scenes and preset files

These options are for `pai launch transfer`, which makes variants of one camera view with NVIDIA Cosmos
([steps](deploy-and-run.md#7-create-variants)).

| To | Use |
|---|---|
| Set the length of the scene around a 4 s clip | `--clips-seconds`, 4 to 20 (default 10). Copy the clips with `pai data sync-clips`, which also copies the files that the scene needs. A 20 s scene [bills longer](limits.md#gpu-runners-pai-launch-stage) |
| Control the video with lidar depth | `--input ncore --ncore-control both`, with a clip or sequence in NCore |
| Choose one of several lidars of an `--ncore-s3` sequence | `--ncore-lidar <id>`. `pai launch transfer-mv` with lidar control takes it too |

### Your preset files

A preset is a JSON file with the prompt and the controls of a variant. To write your own, copy one from
[scripts/transfer_presets/](../scripts/transfer_presets/) and change the prompt. Give the file and its `name` field the
same name, one that no other preset has. Then run it on a clip of the artifacts bucket:

```bash
pai launch transfer --clips s3://<artifacts-bucket>/<clip>.mp4 --preset-file <path>/<name>.json
```

- The name has only `a-z`, `0-9` and `_`. One run takes up to four files, of 64 KB or less each.
- A preset that computes its own depth fails on the g7e types, which a run tries first. Give it the lidar depth instead
  (`--input ncore --ncore-control both`).
- `--clips-prefix`, `pai launch transfer-mv` and Cosmos 3 take no preset files. Start the run from your own computer,
  because `pai launch` uploads the files with your credentials.

## Stage 5 quality gate

The quality gate checks each video that `pai launch transfer`, `transfer-mv`, `cosmos3` and `cosmos3-transfer` generate
([quality gate design](design/video-quality-gate.md)). A run succeeds even when the gate rejects every video. Before you
use a video, read its `verdict` in `summary.json` of the run folder:

| `verdict` | Meaning |
|---|---|
| `accept` | Every check gave a score, and none rejected the video. It is in `outputs/` |
| `reject` | A check rejected the video. It is in `rejected/<preset>/` |
| `degraded` | A check gave no score, for example because the licence of `nvidia/Cosmos-Reason2-8B` is not [accepted](#accept-the-gated-models). The video is in `outputs/` |

By default, the gate rejects only a broken video, for example a blank or frozen one. The other checks give scores, and
[labels from your own review](desktop.md#quality-gate-labels) help you set their thresholds.

`--no-quality-gate` skips the gate. The Cosmos guardrail stays on, and the billing guard still includes the minutes of
the gate.

## Cosmos 3

All Cosmos 3 commands need `[stages.cosmos3] enabled = true` and run on EC2 ([Cosmos 3 design](design/cosmos3.md)).
Third-party licences apply, [NVIDIA's dataset terms](../THIRD_PARTY_LICENSES.md#nvidia-dataset-terms) in particular.

### Cosmos 3 future prediction

Cosmos 3 (`nvidia/Cosmos3-Nano`) sees the second of the clip before `--context-end-s`, and generates what follows. Each
preset is one event, here a cut-in. The first command lists them:

```bash
pai launch presets cosmos3
pai launch cosmos3 --clips s3://<artifacts-bucket>/<clip>.mp4 --preset cut_in
```

### Cosmos 3 camera views

This makes seven camera views of one scene:

1. Make the control videos, called the World Scenario Map (WSM), from an NVIDIA PhysicalAI-AV clip:

   ```bash
   pai launch cosmos3-wsm --clip-id <clip-uuid>
   ```

   For your own drive, give its NCore sequence and its map with `--ncore-s3` and `--scene-map`. For a written scenario,
   follow [route B](scenario-builder.md#route-b-a-road-of-its-own-to-cosmos-3-camera-views), which needs no captions.
2. Write one caption for each view, `<camera>.json`
   ([format](design/cosmos3.md#d6-wsm-controls-nvidias-renderer-unmodified)), and copy them to a folder under
   `datasets/` of the artifacts bucket.
3. Generate the views on 8 GPUs (`nvidia/Cosmos3-Nano-Transfer-Auto`):

   ```bash
   pai launch cosmos3-auto --wsm-run <wsm-run-id> --captions-s3 s3://<artifacts-bucket>/datasets/<folder>/
   ```

These videos have no quality gate, so check them yourself.

To use the controls with `pai launch transfer-mv --mv-control s3` instead, add `--wsm-v3` in step 1. This works only
with a PhysicalAI-AV clip.

### Cosmos 3 transfer

`pai launch cosmos3-transfer` makes the variants of `pai launch transfer` with Cosmos 3 (`nvidia/Cosmos3-Nano`), on one
GPU. It reads 20 s of a clip at most.

It blurs the faces in each generated video, and uploads none that it could not blur. With `--input ncore`, it also
uploads the input camera video to `inputs/`, without a blur.

To write a video of both models side by side to a folder on your computer:

```bash
pai runs compare <transfer-run> <cosmos3-run>
```

The command refuses runs on PhysicalAI-AV data, and on files that you put under `datasets/` yourself. Open those on the
desktop, under `/mnt/runs`.

### Cosmos 3 captions

This captions one camera of a drive with Cosmos 3 Reasoner, and puts each caption next to the one that the pipeline
wrote. Copy the clips with `pai data sync-clips` first:

```bash
pai launch cosmos3-caption --clips-prefix clips/source=<source>/drive_id=<drive-id>/window=4s --camera <camera>
```

## NuRec workflow

`pai launch nurec` rebuilds a drive as a 3D scene for AlpaSim and Isaac Sim. The result is `last.usdz` in the run
folder, under `output/…/artifacts/`.

Before the first run, build the NuRec images: set `[tools.cache-fill] enabled = true`, and
[fill the cache](deploy-and-run.md#4-store-the-tokens-and-fill-the-cache), or only these images with
`pai cache fill --fill nurec`. Wait until `pai cache status` shows `SUCCEEDED`.

| To | Use |
|---|---|
| Rebuild a PhysicalAI-AV clip | `--clip-id <clip-uuid>` |
| Rebuild your own drive | `--dataset-s3 <NCore folder>` ([steps](deploy-and-run.md#recordings)) |
| Choose the lidar to train on | `--lidar <id>`, only one |
| Train on the cameras only | `--lidar none` |
| Set the length of the training, and so its cost | `--epochs <N>` |

For the other options, see [NuRec and AlpaSim options](nurec-alpasim-extras.md).

### A scene from one camera (COLMAP)

`scripts/colmap_to_ncore.sh` converts an undistorted one-camera COLMAP model of your video to NCore. Its images are in
`images/` next to the model, or in `IMAGES_DIR`. Run it on the desktop, where it needs no setting. On another x86-64
Linux host, set `BUCKET` so that the script reads the pins:

```bash
BUCKET=<artifacts-bucket> scripts/colmap_to_ncore.sh <colmap-dir> <out-dir>
```

Copy the sequence into its own folder in `datasets/`, then read the plan of the run. `--delete` removes the files in
that folder that are not in `<out-dir>`.

```bash
aws s3 sync --delete <out-dir>/ s3://<artifacts-bucket>/datasets/<folder>/
pai launch nurec --dataset-s3 s3://<artifacts-bucket>/datasets/<folder>/ --lidar none
```

Check: the plan names the folder and `lidar: none`.

## Alpamayo versions

`pai launch alpamayo-bench` trains or measures one Alpamayo model with NVIDIA's alpamayo-recipes, without a simulator.
`--alpamayo-version` picks the model and the bench. SFT is supervised fine-tuning.

| Model | `--alpamayo-version` | What runs |
|---|---|---|
| Alpamayo (1), 10B | `1` | SFT, stage 1 of the recipe |
| Alpamayo (1.5), 10B | `1.5` | SFT |
| Alpamayo 2 Super, 34B | `2` | A speed test of LoRA training and of inference |
| Alpamayo 2 Super, 34B | `2sft` | The recipe's single-node debug SFT. It measures the speed, and is no full training |
| Alpamayo 2 Edge, 2B | `2edge` | Open-loop inference: the model predicts the path of recorded driving |
| Alpamayo 2 Edge, 2B | `2edgesft` | SFT on one node, by default a short debug run. For the full training on your data or NVIDIA's clips, which bills 8 GPUs for hours, see the [design](design/alpamayo2-edge.md) |

To train Alpamayo (1.5) in closed loop, use `pai launch alpagym`
([settings of AlpaGym](orchestration.md#the-reward-and-the-settings-of-alpagym)).

### Alpamayo 2 Edge

- The `2edge` bench needs one GPU of 16 GB or more ([design](design/alpamayo2-edge.md)).
- To drive with the model in AlpaSim, use `pai launch alpasim --driver alpamayo2_edge`, or `alpamayo2_edge_1cam` for one
  camera ([options](nurec-alpasim-extras.md#alpamayo-2-edge)).
- `--driver a2e_robotics_1cam` is for research or evaluation only, under the NVIDIA OneWay Noncommercial License
  ([Alpamayo 2 Edge for Robotics](nurec-alpasim-extras.md#alpamayo-2-edge-for-robotics-research-or-evaluation-only)).

<a id="choosing-a-benchmark-one-tag-at-launch"></a>

### Choosing a benchmark

These commands plan a bench of Alpamayo (1.5) and one of Alpamayo 2 Edge:

```bash
pai launch alpamayo-bench --alpamayo-version 1.5
pai launch alpamayo-bench --alpamayo-version 2edge --alpamayo-args edge01
```

- A bench runs on Spot only. `2sft` needs 8 GPUs on one node.
- A bench that reads PhysicalAI-AV needs [its licence accepted](#accept-the-gated-models).
- The first word of `--alpamayo-args` is a tag, the name of the run. More words change the bench (`--help`):
  - For `1` and `1.5` on a p4d instance, add `z2off`, which moves the optimizer to the CPU.
  - For `2sft`, the words are `"<tag> [1|2] [steps] [eval]"`: the stage of the recipe, the number of steps, and an
    evaluation of the released weights.

### Bench Alpamayo 2 Edge on your own data

1. Get a sample set into the artifacts bucket:

   | You have | Do this |
   |---|---|
   | A sample set in a local folder | Run `pai data upload-samples <local-folder> --name <name>` |
   | An NCore sequence of your drive | Follow [Open loop](own-data-study.md#9-open-loop) |

   A set from a drive holds its frames, poses and places, so you confirm the copy with `--allow-unredacted`.
2. Run the bench with the `--samples` value that the upload prints:

   ```bash
   pai launch alpamayo-bench --alpamayo-version 2edge --samples <samples-uri>
   ```

This bench reads nothing from PhysicalAI-AV. Its results come from your drive data, so keep them in the artifacts
bucket. `pai data samples` refuses a folder or drive whose name has `physicalai-`, `PhysicalAI-`, `clip:` or `clipgt-`.

### Continue a bench after a Spot interruption

A bench does not start again by itself. An SFT bench (`1`, `1.5`, `2sft` or `2edgesft`) can continue if it saved
checkpoints:

1. Start the bench with `--alpamayo-save-steps <N>`. It saves a checkpoint every N steps.
2. After an interruption, run the same command again and add `--resume-from <run-id>`. Do not change the version, the
   words of `--alpamayo-args` or the number of GPUs.

The checkpoints hold fine-tuned Alpamayo weights. Keep them in the artifacts bucket.

## Optional Batch and HyperPod backends

By default, `pai launch` starts one EC2 instance for each run, Spot first, then On-Demand. Two other backends can run
some of the stages:

- **AWS Batch** runs `transfer`, NuRec, and AlpaSim with the VaVAM driver. It has no idle cost. Set
  `[stages.orchestration] enabled = true`, then add `--backend batch` ([details](orchestration.md#batch-backend)).
- **Amazon SageMaker HyperPod** (`[stages.hyperpod] enabled = true`) runs the captions and AlpaGym
  ([details](orchestration.md#hyperpod-backend)). A cluster bills by the hour while it exists, and has no billing guard.
  [Destroy it](teardown.md) after use. On p4d or p5, the captions need a Training Plan or a capacity reservation
  ([Capacity](#capacity-and-regions)).

## Instance fit

NuRec, AlpaSim and Isaac Sim need GPUs with RT cores, and NuRec also needs 128 GB of RAM. For the types that each stage
tries by default, see [limits.md](limits.md#gpu-runners-pai-launch-stage).

✅ fits. △ fits by GPU memory, not measured. ❌ does not fit.

| Instance | SFT stage 1 (10B) | SFT stage 2 (trajectory expert) | 2 Super inference (74 GB) | 2 Super LoRA | NuRec | AlpaSim |
|---|---|---|---|---|---|---|
| `p5.48xlarge` (8 × H100, 80 GB each) | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ |
| `p4d.24xlarge` (8 × A100, 40 GB each) | ✅ with `z2off` | ❌ | ❌ | ❌ | ❌ | ❌ |
| `p5.4xlarge` (1 × H100, 80 GB) | not run | not run | ✅ | △ | ❌ | ❌ |
| `g7e.2xlarge` (1 × RTX PRO 6000, 96 GB) | not run | ❌ | ✅ | △ | ❌ | △ |
| `g6e.4xlarge` (1 × L40S, 48 GB) | ❌ | ❌ | ❌ | ❌ | ✅ | ✅ |

## Capacity and regions

Not every region offers the GPU types that the sample needs. For example, `eu-west-1` has no G6, G6e and G7e.
`pai setup` and `pai preflight` tell you if a type is missing, and `pai infra deploy` stops before it changes anything.

If a run finds no Spot or On-Demand capacity, you can reserve a GPU instance:

| Reservation | What to know |
|---|---|
| On-Demand Capacity Reservation: one instance type in one Availability Zone, until you cancel it or it ends | It bills at the On-Demand rate, used or not |
| Amazon EC2 Capacity Block for ML: a fixed start time and duration | You pay in advance. EC2 starts to terminate the instances 30 minutes before the end |
| HyperPod Flexible Training Plan | It is for a HyperPod cluster only |

To run a stage in an EC2 reservation:

1. Make or buy the reservation in the GPU region. Make a Capacity Reservation with
   `--instance-match-criteria targeted`, because an `open` one also takes the other On-Demand launches of its type and
   zone. To list the Capacity Blocks on offer:

   ```bash
   aws ec2 describe-capacity-block-offerings --region <gpu-region> --instance-type <type> --instance-count 1 --capacity-duration-hours 24
   ```

2. Tag the reservation `Project=pai-auto`. A launch uses only a reservation with that tag.
3. Start the stage in it. The run takes the type and zone of the reservation:

   ```bash
   pai launch <stage> --reservation <cr-id>
   ```

   Check: the plan names the reservation. It warns you if a Capacity Block ends before the time limit of the run.

To use a reservation by default, set `gpu_reservation = "<cr-id>"` under `[global]`. `--reservation none` then runs
without it. To run in another region, see [multi-region.md](multi-region.md).

## Licences and gated models

- The runs pull the NGC images `nre-ga`, `pytorch` and `dcgm-exporter` under the NVIDIA Software License Agreement.
  Each person who uses this repository needs [their own NGC API key](deploy-and-run.md#create-an-nvidia-ngc-api-key).
- Do not share the NuRec images that `pai cache fill --fill nurec` builds into your private ECR, or an AMI that holds
  them. `pai desktop image` removes them before it makes an AMI.
- Do not copy the caption image out of the private ECR of the data-lake region.
- Hugging Face gates the Cosmos models and the PhysicalAI-AV datasets. Your organisation names one Hugging Face
  account for the pipeline, and that account [accepts the terms](#accept-the-gated-models).

For each licence, see the [licence notes](../THIRD_PARTY_LICENSES.md#licence-notes-for-operators).

### Accept the gated models

A run stops if you did not accept the licence of a model or dataset that it needs. Two parts go on without it: the
quality gate marks the videos `degraded`, and `nurec-render` skips its Harmonizer.

1. Sign in to Hugging Face as the pipeline account.
2. Open the page of each model and dataset [in this table](deploy-and-run.md#create-a-hugging-face-token). Read its
   terms and the privacy notice, tick the checkbox and select "Submit".
3. Run `pai preflight` with `HF_TOKEN` set to the token of that account.

Check: the `Licences` section shows no FAIL.
