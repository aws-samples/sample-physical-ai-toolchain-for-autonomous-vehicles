# Settings reference (`pai.toml`)

> [!WARNING]
> This page is generated from the settings schema in [stacks/config.py](../stacks/config.py). Do not edit it: the next
> run overwrites your change. To change a text here, edit the schema and run `python3 stacks/config.py write`.

This page lists every setting of `pai.toml`, the file with the settings of your deployment.

## Change a setting

1. If you have no `pai.toml` yet, copy the example:

   ```bash
   cp pai.example.toml pai.toml
   ```

2. Open `pai.toml` and find the section, for example `[stages.search]`. Remove the leading `# ` of the setting and edit
   its value:

   ```toml
   [stages.search]
   enabled = true
   ```

3. Check the result. The command prints each value and where it comes from:

   ```bash
   pai config show
   ```

4. Deploy the stack that the setting changes ([deploy-and-run.md](deploy-and-run.md#3-deploy)).

## Parts that you turn on yourself

The example leaves these three parts off, because each has a prerequisite or a standing cost:

| Section | What you get | What it needs |
|---|---|---|
| `[stages.anonymise]` | Blurred faces and licence plates. **Turn it on before you upload drives that show people or licence plates.** | The [EgoBlur models](components.md#face-and-licence-plate-anonymisation) |
| `[stages.search-runtime]` | Search answers in seconds, not minutes | Docker on your computer |
| `[stages.lineage]` | A graph of which data went into which run. Also set `runs = true` | A [standing cost](cost-model.md#summary) |

## How to read the tables

- **Default** is the value without the setting. *Example* is the value in `pai.example.toml`, if it is another one.
- *None* means that the setting has no value until you set it.
- A setting that starts with **Security** changes who can read or do what.
- The tables use short names for NVIDIA Cosmos, NVIDIA NCore, NVIDIA Omniverse NuRec, NVIDIA Alpamayo, NVIDIA AlpaSim,
  NVIDIA AlpaGym, NVIDIA TensorRT Edge-LLM and the NVIDIA PhysicalAI-AV dataset.

## Global

### `[global]`

Global: every stack.

| Setting | Type | Default | What it does |
|---|---|---|---|
| `log_retention_days` | whole number | `30` | Days that the app, job, Lambda, Step Functions and service logs keep their events (a value that CloudWatch Logs accepts; a shorter value deletes the older events). |
| `audit_log_retention_days` | whole number | `90` | Days that the security logs keep their events: the VPC flow logs. |
| `environment` | text | `"default"` | The Environment cost-allocation tag of every resource ([cost-model.md](cost-model.md)). |
| `cost_center` | text | `"unassigned"` | The CostCenter cost-allocation tag of every resource. |
| `gpu_regions` | list of text | the CLI's region | The GPU regions of Stages 5-8 (1 or 2). The first is the primary (desktop, Ops, Step Functions, HyperPod); a second region adds its own Base, runners and Batch ([multi-region.md](multi-region.md)). |
| `gpu_reservation` | text | Spot, then On-Demand | The default `--reservation` (cr-…) of each pai launch on `--backend` ec2 without `--types` (another backend, `--types` and the Transfer fan-out print a NOTE and run without it): its type and AZ only, no Spot; `--reservation` none runs without it. No stack reads it ([components.md](components.md#capacity-and-regions)). |
| `solution_adoption_metrics` | true or false | `true` | Add the sample's Solution Adoption ID and tags to each stack's description. false (or PAI_SOLUTION_ADOPTION_METRICS=false): no description ([solution-adoption-metrics.md](solution-adoption-metrics.md)). |
| `nag` | true or false | `false` | Run the cdk-nag AwsSolutions checks in the synth (make nag sets it; needs cdk-nag of requirements-dev.txt). |
| `secrets_key` | true or false | `true` | Security: the NGC key and HF token secrets use a customer-managed KMS key with rotation (SecretsKey of each `PhysicalAiAutoBase`, about $1 a month per GPU region); false: the AWS managed key aws/secretsmanager. |

## Network

### `[network]`

Network: the VPC ([network-attach.md](design/network-attach.md)).

| Setting | Type | Default | What it does |
|---|---|---|---|
| `vpc_id` | text | *None* | Attach the stacks to this existing VPC: no `PhysicalAiAutoNetwork`, no NAT gateway of the app. Set it only before the first deploy (pai infra network-context prints the values). |
| `private_subnets` | list of text | *None* | The private subnets of that VPC as \<subnet-id>:\<az>, one per AZ, 2 AZs or more. On a deployed stack set, only append. |

## Storage

### `[storage]`

Storage: the buckets ([s3-layout.md](design/s3-layout.md)).

| Setting | Type | Default | What it does |
|---|---|---|---|
| `datalake_bucket` | text | *None* | Bring the data lake bucket: `PhysicalAiAutoDataLake` makes no bucket and puts no policy on it (pai preflight checks it). Needs `datalake_key_arn`. |
| `datalake_key_arn` | text | *None* | The KMS key of that bucket (its region is the data lake region). |
| `restricted_bucket` | text | *None* | Bring the restricted bucket of the raw, extracted and NCore payloads (add the read denies that pai preflight names). Needs `restricted_key_arn`. |
| `restricted_key_arn` | text | *None* | The KMS key of that bucket. |
| `artifacts_bucket` | text | *None* | Bring the artifacts bucket of the GPU region of its key: `PhysicalAiAutoArtifacts` makes none. Needs `artifacts_key_arn`. |
| `artifacts_key_arn` | text | *None* | The KMS key of that bucket. |
| `archive` | true or false | `true` | Archive and Deep Archive tiers on the restricted payloads raw/, extracted/ and ncore/. |
| `metadata` | true or false | `true` | S3 Metadata journal and inventory tables on the data buckets (about $0.30 per million journal updates and a one-time backfill; [cost-model.md](cost-model.md)). |
| `data_lake_read` | true or false | `false` | The GPU roles (EC2, Batch) and the desktop read clips/ of the data lake (same region, read-only), so `--clips` s3://\<data lake>/clips/… works without data sync-clips. Not for cosmos3 and cosmos3-transfer: their role reads the artifacts bucket only (COSMOS3_CLIP_PREFIXES of stages.py). |
| `pii_strict_reads` | true or false | `false` | Security: every compute read of the lake's clips needs the tag pai-pii=redacted or none, so an untagged or unredacted clip is refused. |
| `raw_readers` | list of text | *None* | Security: IAM roles that can also read the restricted payloads (exceptions to its read denies). A deploy without them removes their access. |
| `catalog_start` | text | `"2025-01-01"` | The first date (YYYY-MM-DD) of the Athena partitions of the catalogue (`PhysicalAiAutoQuery`); Athena returns no rows for an earlier date. |

### `[storage.lifecycle]`

Storage: the lifecycle of the buckets in days.

| Setting | Type | Default | What it does |
|---|---|---|---|
| `restricted_noncurrent_days` | whole number | `30` | Days that the restricted bucket keeps a noncurrent version. (1 to 365) |
| `raw_retention_days` | whole number | *None* | Days until the restricted payloads and every copy tagged pai-pii=unredacted expire. The payloads are raw/, extracted/ and ncore/. No default: the owner and the legal team set it. (1 to 3650) |
| `datalake_noncurrent_days` | whole number | `90` | Days that the data lake keeps a noncurrent version. (1 to 365) |
| `artifacts_noncurrent_days` | whole number | `90` | Days that the artifacts bucket keeps a noncurrent version. (1 to 365) |
| `artifacts_clips_days` | whole number | `90` | Days that the artifacts bucket keeps clips/. (1 to 365) |
| `artifacts_cache_noncurrent_days` | whole number | `90` | Days that the artifacts bucket keeps a noncurrent version of cache/. (1 to 365) |
| `artifacts_checkpoint_noncurrent_days` | whole number | `1` | Days that the artifacts bucket keeps a noncurrent version of checkpoints/. (1 to 90) |
| `abort_multipart_days` | whole number | `7` | Days before S3 stops an unfinished multipart upload. (1 to 30) |
| `inventory_days` | whole number | `30` | Days that the S3 inventory reports stay. (1 to 365) |
| `access_log_days` | whole number | `90` | Days that the server access logs stay. (1 to 3650) |
| `archive_access_days` | whole number | `365` | Days without access before a restricted payload goes to Archive Access. (90 to 730) |
| `deep_archive_access_days` | whole number | `730` | Days without access before Deep Archive Access, more than `archive_access_days`. (180 to 730) |
| `metadata_journal_days` | whole number | `90` | Days that the S3 Metadata journal tables keep a record. (7 to 3650) |
| `athena_results_days` | whole number | `30` | Days that the Athena query results stay. (1 to 365) |

### `[storage.replica]`

Storage: clip replication to the artifacts bucket.

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `false` | S3 replication of the redacted clips of the listed sources from the data lake to the artifacts bucket (the automatic data sync-clips). Needs `[stages.anonymise]` enabled. |
| `bucket` | text | *None* | The artifacts bucket that receives them (pai infra gpu-bucket-context prints it). |
| `key_arn` | text | *None* | The KMS key of that bucket. |
| `sources` | list of text | *None* | The sources whose redacted clips replicate (lowercase letters, digits and -). |

## Operations

### `[ops]`

Ops: dashboard, alerts and budget ([cost-model.md](cost-model.md)).

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `true` | `PhysicalAiAutoOps`: the dashboard, the Batch failure alerts and the budget (almost no standing cost). |
| `collector` | true or false | `true` | The Lambda that collects the running instances and Batch jobs for the dashboard. |
| `alert_email` | text | *None* | The SNS email subscription of the alerts (confirm the link in the email). |
| `budget_usd` | number | *None* | A monthly AWS Budgets budget in USD (per account: set it in one region only). |
| `budget_scope` | text | `"account"` | account, or project: the budget counts only the resources with the Project tag (the tag must be active). |
| `cost_anomaly` | true or false | `true` | AWS Cost Anomaly Detection: a monitor of the account's AWS services (one per account; false if the account already has one). |
| `anomaly_threshold_usd` | number | `50.0` | The impact in USD that a cost anomaly needs for an alert. |
| `activate_cost_tags` | true or false | `false` | Activate the cost-allocation tags in Billing (per account; in an organization, the management account). |
| `cost_tags_run` | text | *None* | Change it and deploy again to activate a tag key that had not appeared yet ([A-Za-z0-9-], up to 32). |

## Stages

### `[stages.ingest]`

Stages 1-3a: Ingest on Fargate.

| Setting | Type | Default | What it does |
|---|---|---|---|
| `triggers` | true or false | `true` | The S3 event rules of the data lake (Ingest, the search tags). false deploys them disabled, so copied data starts no job (a pause). |
| `max_vcpus` | whole number | `16` | The vCPUs of Fargate Spot that the quality check, split and probe jobs use at once (2-256; a job has 1 or 2), a cap on the billing rate. A changed value makes a new compute environment. A job that runs goes on in the old one; when it runs for more than about 25 minutes after the deploy, the old one can stay in the account ([limits.md](limits.md)). |
| `split_timeout_hours` | whole number | `4` | The time limit of one split job in hours (1-24), its billing guard. A split cuts one camera of a drive; its time grows with the length, the resolution and the frame rate of the video. |
| `disk_gib` | whole number | `100` | The disk of one quality check or split job in GiB (21-200, the range of Fargate). A split keeps the camera's video and all its clips on it until the upload, so it needs about twice the size of the video. |

### `[stages.recordings]`

Your ROS bag and MCAP recordings ([multi-sensor-ingest.md](design/multi-sensor-ingest.md)).

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `false`; *example* `true` | A probe for each recording and a recording job for each raw/\<drive>/rig.yaml on Fargate (billed per upload). |
| `max_vcpus` | whole number | `16` | The vCPUs of Fargate that the recording, NCore and export jobs use at once (8-256; a recording job has 8), a cap on the billing rate. A changed value makes a new compute environment. A job that runs goes on in the old one; when it runs for more than about 25 minutes after the deploy, the old one can stay in the account ([limits.md](limits.md)). |

### `[stages.dataset-import]`

Datasets from public sources ([datasets.md](design/datasets.md)).

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `false` | The import job of public datasets on Fargate: pai data import \<source> writes a source's scenes as clips (billed per import). |
| `max_vcpus` | whole number | `16` | The vCPUs of Fargate that the import jobs use at once (4-256; a job has 4), a cap on the billing rate. A changed value makes a new compute environment. A job that runs goes on in the old one; when it runs for more than about 25 minutes after the deploy, the old one can stay in the account ([limits.md](limits.md)). |

### `[stages.anonymise]`

Stage 2: anonymisation ([anonymisation.md](design/anonymisation.md)).

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `false` | Blur faces and licence plates (EgoBlur Gen2, a GPU Batch job per upload) between QC and split. Keep it set: a deploy without it sends the new uploads to clips/ unblurred. |
| `face_sha256` | text | the pin in pins/pins.toml | The sha256 of face.jit, only when Meta's download differs from the pin (pai data anonymise-stage tells). |
| `lp_sha256` | text | the pin in pins/pins.toml | The sha256 of lp.jit, only when Meta's download differs from the pin. |

### `[stages.captions]`

Stage 3b: automatic captions.

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `true` | A GPU Batch caption job for each new clip (the text that search uses; billed per upload). It stores a caption only after the text guardrail, so it needs `[tools.lake-cache-fill]` and pai cache fill; the secret of `PhysicalAiAutoLakeCacheFill` and the caption image in ECR bill each month. |
| `tags` | true or false | `false` | The caption job also writes each clip's search tags with Cosmos Reason, from its caption (more GPU seconds per clip, no Bedrock call; [search-tools.md](search-tools.md)). The other writer of the tags files: not with `[stages.search]` tags. |
| `timeout_hours` | whole number | `8` | The time limit of one caption job in hours (1-24), its billing guard: the Batch job timeout and the wait of the pai-auto-caption machine. The job stores its captions chunk by chunk, so a job that reaches the limit keeps what it stored, and pai launch caption `--drive` again continues (the plan estimates the hours). |
| `windows` | whole number | `8` | The windows of each drive that a caption job captions, from its start (0-100000; 0: every window, so the GPU time of a job grows with the length of the drive). pai launch caption `--max-clips` N sets one run. |

### `[stages.curate]`

Stage 3: Cosmos Curator.

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `false`; *example* `true` | `PhysicalAiAutoCurate`: Cosmos Curator on one GPU instance (a launch template, no standing cost). |

### `[stages.autolabel]`

Stage 3: lidar 3D cuboid auto-labels.

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `false` | `PhysicalAiAutoAutolabel`: CenterPoint V3 / OpenPCDet (a launch template; the weights are not bundled). |

### `[stages.annotation]`

Stage 3: overlay videos of the auto-labels.

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `false` | `PhysicalAiAutoAnnotation`: the overlay videos of pai launch annotation (a launch template, no standing cost). |

### `[stages.autolabel-train]`

Stage 3: auto-label training.

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `false` | `PhysicalAiAutoAutolabelTrain`: a CenterPoint V3 fine-tune from weights that you supply (a launch template). |

### `[stages.search]`

Stage 4: clip search ([search-tools.md](search-tools.md)).

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `false`; *example* `true` | `PhysicalAiAutoSearch`: Cosmos Embed and an Amazon S3 Vectors index (no standing cost: billed per GB, write and query, [cost-model.md](cost-model.md)). |
| `tags` | true or false | `false` | Bedrock tags for the indexed clips (billed per model call). |
| `tags_model` | text | DEFAULT_TAG_MODEL in stacks/search_stack.py | The Bedrock inference profile ID of the tags. |
| `tags_extension` | text | *None* | A YAML file, relative to the checkout, that adds tag values and x_ fields to the tag schema (additive only; a change re-tags each clip on its next tags call, billed per model call; [search-tools.md](search-tools.md)). |
| `index_versions` | list of text | *None* | Labelled index versions next to the live index of the pinned model, for pai search eval `--index` (each an S3 Vectors index of the same contract: billed per GB, write and query; pai search embed `--index-version` LABEL fills it). |
| `embed_timeout_hours` | whole number | `24` | The hard limit of one pai search embed job in hours (1-168), its billing guard: the Batch job timeout, which the timeout of the pai-auto-embed machine follows. One run goes on until each new clip is in the index. The job writes the index in groups, so a job that reaches the limit keeps what it wrote, and the next pai search embed embeds the rest. |
| `embed_stall_minutes` | whole number | `60` | A pai search embed job stops itself, as failed, after this many minutes without progress (10-720, less than `embed_timeout_hours`): no clip, S3 call or index call ended. It keeps what it wrote. |

### `[stages.search-runtime]`

Stage 4: the search runtime ([search-tools.md](search-tools.md)).

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `false` | `PhysicalAiAutoSearchRuntime`: search answers in seconds (Bedrock AgentCore, billed per session second, no standing cost). Needs `[stages.search]` enabled and Cosmos Embed in the model cache. |
| `subnet` | whole number | `0` | The index of the ingest private subnet of the runtime (pai preflight shows the AZs that it accepts). |
| `model_bucket` | text | *None* | Only when the primary GPU region is not the data lake region: the artifacts bucket of the model cache. |
| `model_key_arn` | text | *None* | The KMS key of that bucket. |

### `[stages.transfer]`

Stage 5: Cosmos (Transfer 2.5).

| Setting | Type | Default | What it does |
|---|---|---|---|
| `batch_types` | list of text | TRANSFER_BATCH_TYPES in stacks/constants.py | The instance types of the Transfer Batch compute environment. |

### `[stages.transfer-mv]`

Stage 5: Cosmos (Transfer 2.5) multiview.

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `false` | `PhysicalAiAutoTransferMultiview`: 7 NCore cameras on one 8-GPU instance (a launch template, no standing cost). |

### `[stages.cosmos3]`

Stages 3 and 5: Cosmos 3 ([cosmos3.md](design/cosmos3.md)).

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `false`; *example* `true` | `PhysicalAiAutoCosmos3`: prediction, WSM control, captions and transfer (a launch template and its role). |

### `[stages.alpamayo-export]`

Stage 7: Alpamayo (1) export ([alpamayo-export.md](design/alpamayo-export.md)).

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `false`; *example* `true` | `PhysicalAiAutoAlpamayoExport`: the ONNX of TensorRT Edge-LLM (a launch template and its role). |

### `[stages.rollout-judge]`

Stage 8: the rollout judge, an advisory Verifier ([flywheel-ops.md](flywheel-ops.md)).

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `false` | `PhysicalAiAutoRolloutJudge`: the rollout judge, an advisory Verifier (a launch template and its role). |

### `[stages.scenario]`

The scenario preview: esmini on a written scenario ([scenario-builder.md](scenario-builder.md)).

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `false`; *example* `true` | `PhysicalAiAutoScenario`: the scenario preview job on Fargate and its image repository (no standing cost but the ECR storage of its image). |

### `[stages.orchestration]`

Step Functions ([orchestration.md](orchestration.md)).

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `false`; *example* `true` | `PhysicalAiAutoOrchestration`: the Step Functions of every GPU stage and the pipelines (no standing cost). |
| `hyperpod` | true or false | `false` | The hyperpod backend of alpagym (needs `[stages.hyperpod]` enabled and a worker with RT cores). |
| `max_running` | whole number | `4` | The most GPU instances that Step Functions runs at the same time (1-32). |

### `[stages.hyperpod]`

SageMaker HyperPod for Stages 3 and 7.

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `false` | `PhysicalAiAutoHyperPod`: a SLURM cluster that starts at once (a large standing cost: destroy it after use). |
| `worker` | text | ml.p4d.24xlarge (ml.g6e.12xlarge with orchestration hyperpod) | The instance type of the workers. |
| `lake` | true or false | `false` | The cluster reads and writes the data lake through the same-region SSM contract (the Stage 3b captions). |
| `lake_bucket` | text | *None* | Or: the data lake bucket in another region. |
| `lake_key_arn` | text | *None* | The KMS key of that bucket. |

### `[stages.lineage]`

The lineage graph.

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `false` | `PhysicalAiAutoLineage`: the lineage graph (Neptune Serverless: a standing cost). |
| `runs` | true or false | `false` | Also read runs/\*/run.json of the artifacts bucket through the same-region SSM contract. |
| `runs_bucket` | text | *None* | Or: the artifacts bucket in another region. |
| `runs_key_arn` | text | *None* | The KMS key of that bucket. |

## Tools

### `[tools.desktop]`

GPU developer desktop ([desktop.md](desktop.md)).

| Setting | Type | Default | What it does |
|---|---|---|---|
| `trigger` | true or false | `false` | Security: the desktop can start pai launch transfer / nurec / alpasim / alpagym (RunInstances of these launch templates and types only). |
| `trigger_types` | list of text | TRIGGER_INSTANCE_TYPES in stacks/desktop_stack.py | The instance types that the desktop can start. |
| `bedrock` | true or false | `false` | Security: Claude Code on the desktop through Amazon Bedrock (InvokeModel on `bedrock_models` only). Needs `bedrock_models`. |
| `bedrock_models` | list of text | *None* | The ARNs of the foundation models and inference profiles that the desktop can invoke. |
| `volume_init_rate` | whole number | the EBS default | The EBS volume initialization rate in MiB/s of a desktop made from an image (100-300; a faster first read, billed). |

### `[tools.cache]`

Shared model and package cache (S3 Files).

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `true` | The S3 Files shared cache of the models and packages in `PhysicalAiAutoBase`. |
| `read_only` | true or false | `false` | Security: the runtimes only read the cache, and `PhysicalAiAutoCacheFill` fills it. |
| `skip_azs` | list of text | S3FILES_UNSUPPORTED_AZ_IDS in app.py | The AZ names or AZ IDs of a GPU region where S3 Files makes no mount target. |

### `[tools.cache-fill]`

Cache fill (pai cache fill).

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `false`; *example* `true` | `PhysicalAiAutoCacheFill`: the GPU side of pai cache fill, a CodeBuild project in each GPU region for the model cache and the image caches (billed per build minute). |

### `[tools.lake-cache-fill]`

Data-lake cache fill (pai cache fill).

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `true` | `PhysicalAiAutoLakeCacheFill`, while a caption path runs: the data-lake side of pai cache fill, a CodeBuild project in the data lake region for the word lists of the captions' text guardrail and the caption image, with its own Hugging Face secret (billed per build minute; the secret, and its key with `[global]` `secrets_key`, bill each month). false: no stack; the synth refuses it while `[stages.captions]` enabled or the HyperPod captions are on. |

### `[tools.tracking]`

Experiment tracking ([optional-parts.md](optional-parts.md)).

| Setting | Type | Default | What it does |
|---|---|---|---|
| `enabled` | true or false | `false` | `PhysicalAiAutoTracking`: the MLflow App of SageMaker AI (pai track log; deploy asks for `--allow-standing-cost`). |
| `results` | true or false | `false` | Also put the metrics in the App (results derived from PhysicalAI-AV are NVIDIA confidential). |

### `[tools.flywheel]`

Flywheel Ops: the registry of components and the scheduled Outer loop (pai flywheel).

| Setting | Type | Default | What it does |
|---|---|---|---|
| `spec` | text | *None* | The Flywheel Spec of pai flywheel registry: the components, their pins and libraries (relative to the checkout, or absolute, ~ expanded; the template is scripts/flywheel/flywheel.example.yaml). No stack reads it. |
| `schedule` | true or false | `false` | The scheduled Outer loop in `PhysicalAiAutoOrchestration` (needs `[stages.orchestration]` enabled): at each start of `schedule_cron`, the regression library of the approved Policy on GPU instances, then its failure mining and a cycle record. A standing cost while it is on: the deploy plan asks for `--allow-standing-cost` ([orchestration.md](orchestration.md), [cost-model.md](cost-model.md)). |
| `schedule_cron` | text | `"cron(0 3 * * ? *)"` | When the Outer loop starts: an EventBridge Scheduler cron() or rate() expression, in UTC. |
| `schedule_max_launches` | whole number | `10` | The most AlpaSim launches of one Outer loop run (1-200): a larger library is refused before any GPU starts. |

## Local UI

### `[ui]`

The local UI (pai ui; [pipeline-ui.md](pipeline-ui.md)).

| Setting | Type | Default | What it does |
|---|---|---|---|
| `vew_url` | text | *None* | The https:// address of the Virtual Engineering Workbench: the GPU workbench page of pai ui shows Open Virtual Engineering Workbench only when it is set. No stack reads it. |
| `odd_file` | text | *None* | The target ODD that pai ui judges the coverage on (YAML, as pai data coverage `--odd` takes it): a path in the checkout or an absolute path under the home folder. The Overview names the requirements that the data is short of; ODD coverage starts with it. No stack reads it. |

## Billing guards of the GPU runs

`guard_min` in the section of a stage is the time limit of one run in minutes: the instance stops itself when it
is reached. A longer guard is a higher cost limit for a run that hangs. A direct EC2 run takes it at the next
launch, Step Functions and AWS Batch at the next deploy ([limits.md](limits.md)).

| Section | Default (minutes) | Range |
|---|---|---|
| `[stages.curate]` | 410 | 30 to 1440 |
| `[stages.autolabel]` | 120 | 30 to 1440 |
| `[stages.annotation]` | 90 | 30 to 1440 |
| `[stages.autolabel-train]` | 600 | 30 to 1440 |
| `[stages.transfer]` | 197 | 107 to 1440 |
| `[stages.transfer-mv]` | 180 | 130 to 1440 |
| `[stages.cosmos3]` | 215 | 30 to 1440 |
| `[stages.cosmos3-wsm]` | 180 | 30 to 1440 |
| `[stages.cosmos3-auto]` | 425 | 30 to 1440 |
| `[stages.cosmos3-caption]` | 195 | 30 to 1440 |
| `[stages.cosmos3-transfer]` | 275 | 30 to 1440 |
| `[stages.nurec]` | 320 | 30 to 1440 |
| `[stages.nurec-render]` | 240 | 30 to 1440 |
| `[stages.nurec-serve]` | 300 | 30 to 1440 |
| `[stages.alpagym]` | 240 | 30 to 1440 |
| `[stages.alpamayo-export]` | 480 | 30 to 1440 |
| `[stages.alpasim]` | 180 | 30 to 1440 |
| `[stages.alpasim-env]` | 240 | 30 to 1440 |
| `[stages.rollout-judge]` | 345 | 45 to 1440 |
