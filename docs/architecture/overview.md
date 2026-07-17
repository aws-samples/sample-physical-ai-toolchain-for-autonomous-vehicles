# IDP Platform Architecture — v3 (code-verified)

Canonical reference. When unclear, read original code under `modules/*/cdk/`.

- Last reviewed: 2026-07-16 (refreshed to current code state)
- Status: canonical reference. The server-side-copy refactor anticipated in earlier revisions is complete — NCore reads directly from curate-source (CopyLambda removed); FiftyOne owns NuRec/Transfer staging.

---

## 1. Module Inventory

The platform comprises 7 modules under `modules/`. The **Diagram** column matches the
labels in the platform architecture diagram (see the top-level `README.md`), same scheme
as the README Modules table.

| Module | Diagram | Role |
|---|---|---|
| curate | 1 | Raw ingestion + GPU cosmos-curate processing (on-demand `g6e.12xlarge` via RunInstances) + post-processing SFNs |
| fiftyone | 2 | Visualization + plugin orchestrator. The ONLY cross-module writer via FO plugin operators |
| ncore | 3 | NeuralCore zarr conversion (SFN-based) |
| nurec | 4a | Neural reconstruction (SFN-based) |
| transfer | 4b | GPU inference pipeline for sim-to-real weather augmentation (NVIDIA Cosmos Transfer). 8 ECS tasks across 2 GPU pools. Reads from its **own** `input-bucket` (FiftyOne's TransferTrigger stages NCore output into it at runtime); writes augmented clips. No deploy-time dependency on ncore. |
| alpasim | 5 | **Fully independent** interactive EC2 workstation running a UI for manual driving/simulation. Owns its own `input-bucket` and reads `.usdz` scenes exclusively from it; the operator manually syncs scenes from `nurec/output-bucket` via the UI's "Sync NuRec output" button (the single bridge to upstream). No SFN, no automated trigger, no deploy-time dependency on nurec/curate. |
| autolabelling | — | Optional 3D-labelling side-path (not a numbered module in the diagram). Sync-HTTP serving + training module. The **serving stack owns** the single `models-bucket` (read-mostly) and publishes `/idp/autolabelling/models-bucket`; the optional training stack reads that SSM param to push checkpoints. The bucket is seeded via CDK BucketDeployment at deploy time. Reads data from ncore/output-bucket directly. |

> **Interactive workstations**: The platform has exactly two interactive EC2 workstations — `fiftyone` (data search + pipeline triggering) and `alpasim` (manual simulation from nurec-reconstructed scenes). All other modules are non-interactive pipelines (SFN or ECS-based). Interactive workstations are the only places where a human is in the loop at runtime.

## 2. Bucket Ownership (per-module)

| Module | Buckets |
|---|---|
| curate | source-bucket (raw PAI ingestion edge: NVIDIA PAI zips from HuggingFace, 20s multi-modal chunks = 7 cameras + LiDAR + radar, 8 .zip per chunk) + output-bucket (cosmos-curate produced 10s clips + metadata JSONs) + enrichment-bucket (shared by av-source-enrichment and av-tag-extraction SFNs). Note: curate is the only module with 'source-bucket' naming because it is the platform's external ingestion edge; all other modules have 'input-bucket' (receiving from upstream platform modules). |
| ncore | input-bucket, output-bucket |
| nurec | input-bucket, output-bucket |
| alpasim | input-bucket (`.usdz` scenes, manually synced from nurec/output-bucket by the operator) + output-bucket (logs and videos produced during simulation runs, consumed by the alpasim UI itself). Both buckets are workstation-internal; output-bucket is published to SSM at `/idp/alpasim/output-bucket` so the UI self-configures at boot rather than hardcoding the name. |
| autolabelling | **One bucket: `models-bucket`** (read-mostly, **owned by the serving stack** and populated via CDK BucketDeployment at deploy time from `modules/autolabelling/cdk/assets/models/`). Serving publishes `/idp/autolabelling/models-bucket`; the optional training stack reads that SSM param to push checkpoints (serving-first ordering). Reads training data from `/idp/ncore/output-bucket` directly. |
| transfer | input-bucket, output-bucket, work-bucket (7d lifecycle), model-bucket, configs-bucket |
| fiftyone | Workstation-local only. No S3 writes from FO itself. |

## 3. Curate GPU Pipeline (external Docker)

Raw NVIDIA PAI data lands in `curate/source-bucket` (20s multi-modal chunks as 8 zip files per chunk: 7 camera feeds + lidar + radar).

The `idp-curate-pipeline` Step Functions launches a single GPU instance on demand
(`g6e.12xlarge`, 4× L40S) via `ec2:RunInstances`, then drives it with SSM RunCommand
(`run-curate.sh`), which invokes the `cosmos-curate:1.0.0` Docker image. Phases inside the
Docker (external to our repo):

1. **Split** — cut source clips into 10 s chunks
2. **Transcode** — normalize encoding
3. **Embed** — compute clip embeddings
4. **Caption** — cosmos_r2 VLM generates captions (`--captioning-algorithm cosmos_r2 --captioning-prompt-variant av --captioning-window 256`)

Output: `aws s3 sync` dumps the full tree to `curate/output-bucket`. The Docker also writes clip metadata + `caption_text` to the AOSS `av-clips-metadata` index.

We do NOT own this code — it is NVIDIA cosmos-curate. We own the orchestration (GPU instance lifecycle + bucket wiring).

## 4. Curate Post-Processing — Two SFNs

Both SFNs are defined in `modules/curate/cdk/curate_stacks/enrichment_stack.py` and share `curate/enrichment-bucket`.

| Aspect | av-source-enrichment | av-tag-extraction |
|---|---|---|
| State machine name | idp-curate-source-enrichment | idp-curate-tag-extraction |
| SSM parameter | /idp/curate/source-enrichment-sfn-arn | /idp/curate/tag-extraction-sfn-arn |
| SSM parameter (postprocess) | /idp/curate/postprocess-sfn-arn | — |
| CDK definition | enrichment_stack.py:570-656 | enrichment_stack.py:283-370 |
| Purpose | Source lineage + duration metadata | LLM-based tag generation from captions |
| AOSS query filter | docs missing `source_enrichment_version` | docs missing `tag_version` |
| External service | None (S3 lookups) | Bedrock Claude |
| States | Query → CheckEmpty → EnrichMap → Summary | Query → CheckEmpty → ExtractMap → Summary |
| AOSS fields written | source_bucket, duration_span_start/end, source_cameras, version, timestamp (6 fields) | 16 tag fields (weather, time_of_day, road_type, ego_maneuver, traffic_density, pedestrians, cyclists, VRUs, critical_objects, risk_indicators, scene_complexity, description, infrastructure) + version/model/timestamp |
| S3 sidecar per clip | None | output/tags/{clip_id}_tags.json |
| S3 bucket | curate/enrichment-bucket (shared) | curate/enrichment-bucket (shared) |

## 5. FiftyOne Plugin — Cross-Module Orchestrator

FiftyOne is the platform's **orchestration hub**: it reads other modules' SSM parameters (bucket names, state-machine ARNs) and triggers their Step Functions directly. The `av-search` plugin (`modules/fiftyone/backend/plugins/av-search/__init__.py`) exposes these operators:

| Operator | Role |
|---|---|
| AVSearch | AOSS semantic search |
| AVTagFilter | Filter by curate-extracted tags |
| CVATAnnotate | Send clips to CVAT for annotation |
| CVATFetchAnnotations | **TODO/partial** — fetches from CVAT, writes to local disk + FO MongoDB + AOSS boolean flag only. Does NOT persist to NCore output bucket. Real persistence is unimplemented (`ncore_writeback.py` is orphan code). |
| NCoreTrigger | Resolve clip_ids and start the NCore SFN (`idp-ncore-pipeline`). NCore reads directly from the curate-source bucket — no staging copy (see §6). |
| NCoreStatus | Poll NCore SFN status |
| NuRecTrigger | Stage ncore-output → nurec-input and start the NuRec SFN (`idp-nurec-pipeline`). |
| TransferTrigger | Stage ncore-output → transfer-input and start the Transfer SFN. |
| ViewIn3D | Visualization |

FiftyOne resolves the downstream state-machine ARNs and bucket names from SSM at runtime; it does not hardcode them. The annotation pipeline (`idp-fiftyone-annotation`) is itself an SFN that the workstation dispatches to.

## 5b. Transfer Module — Cosmos Weather Augmentation

The transfer module runs NVIDIA Cosmos Transfer models to augment NCore clips with synthetic weather conditions (sim-to-real data augmentation for AV training).

- State machine: `Transfer-Pipeline-v6` (SSM `/idp/transfer/state-machine-arn`)
- Input: reads `/idp/ncore/output-bucket` (read-only grant)
- Pipeline: `ValidateInput → Map(clips) → Preprocess (Fargate) → Map(weathers) → SV Inference (EC2 g7e) → Choice(IsMultiview) → [Trim → T1 T2W | SplitTrim → T1 ChunkA → T1 ChunkB → Concat]`
- GPU pools: `singleview` (g7e/B200), `multiview-t1` (g6e/L40S) via `GPUCluster` construct
- 8 ECS tasks total: preprocess, inference (SV), transfer1 (T2W), transfer1 (ChunkA), transfer1 (ChunkB), trim, split_trim, concat
- Credentials: `/idp/credentials/hf-token`, `/idp/credentials/ngc-api-key` (SSM GetParameter at runtime)
- Output: augmented clips in `transfer/output-bucket`; models cached in `model-bucket`; run configs in `configs-bucket`; transient intermediates in `work-bucket`

The name 'transfer' refers to the model (NVIDIA Cosmos Transfer, style/weather transfer), NOT data transfer or S3 copy.

## 6. Data Staging Pattern (current — CopyLambda removed)

The NCore CopyLambda has been **removed** (`d4f70c1`, `170c6f1`). Data staging is no longer an SFN-first-step Copy Lambda. The current pattern:

- **NCore — direct read, no copy.** NCore reads **directly** from the curate-source bucket (`ncore_input_source='curate'`, the default in `modules/ncore/cdk/cdk.json`). FiftyOne's `NCoreTrigger` operator only resolves clip IDs (server-side via AOSS) and starts the NCore SFN. This eliminates the 32GB lidar copy bottleneck and the >5GB CopyObject limit. (A `standalone` mode with a dedicated ncore-input bucket is preserved via CDK context for use without curate/FiftyOne.)
- **NuRec / Transfer — staged by FiftyOne operators.** The CopyLambdas were also removed from NuRec; staging is now owned by FiftyOne's `NuRecTrigger` and `TransferTrigger` operators, which copy from `ncore/output-bucket` into the downstream module's input bucket and then start that module's SFN. Bytes are staged via the operator's pipeline-orchestrator role, not by the FO workstation passing data through itself.
- **AlpaSim — operator-initiated.** AlpaSim is not triggered; the operator manually syncs `.usdz` scenes from `nurec/output-bucket` into `alpasim/input-bucket` via the UI's "Sync NuRec output" button.

- Plugin contract: `{clip_ids: [str]}` resolved server-side via AOSS.

## 7. AOSS av-clips-metadata Field Writers

| Writer | Fields |
|---|---|
| cosmos-curate Docker (external) | clip_id, caption_text, embeddings, metadata |
| source_enrich Lambda | source_bucket, duration_span_start, duration_span_end, source_cameras, source_enrichment_version |
| tag_extract Lambda | 16 flat tag_* fields + tag_version |
| ncore Index Lambda | ncore_v4_ready, ncore_zarr_path |
| CVATFetchAnnotations operator | ncore_v4_annotated (boolean only) |

Schema is auto-mapped (no explicit index template in code today) — this is tech debt.

## 8. Diagram A — Module Topology

```mermaid
flowchart LR
    subgraph curate[curate]
        cur_in[(source-bucket\nraw PAI 20s chunks)]
        hp[Curate GPU\ncosmos-curate Docker\nsplit→transcode→embed→caption]
        cur_out[(output-bucket)]
        cur_enr[(enrichment-bucket)]
        sfn_se[av-source-enrichment SFN]
        sfn_te[av-tag-extraction SFN]

        cur_in --> hp --> cur_out
        sfn_se --> cur_enr
        sfn_te --> cur_enr
    end

    subgraph ncore[ncore]
        nc_in[(input-bucket)]
        nc_sfn[NCore SFN]
        nc_out[(output-bucket)]
        nc_in --> nc_sfn --> nc_out
    end

    subgraph nurec[nurec]
        nr_in[(input-bucket)]
        nr_sfn[NuRec SFN]
        nr_out[(output-bucket)]
        nr_in --> nr_sfn --> nr_out
    end

    subgraph alpasim["alpasim — Interactive Workstation"]
        as_in[(input-bucket)]
        as_ws[Alpasim UI\nmanual driving/sim]
        as_in --> as_ws
    end

    subgraph transfer[transfer — Cosmos weather augmentation]
        tr_in[(input-bucket)]
        tr_proc[Transfer pipeline\nNVIDIA Cosmos Transfer]
        tr_out[(output-bucket)]
        tr_work[(work-bucket)]
        tr_model[(model-bucket)]
        tr_cfg[(configs-bucket)]
        tr_in --> tr_proc --> tr_out
    end

    nc_out -.->|"read-only grant"| tr_in

    subgraph autolabelling[autolabelling]
        al_svc[Sync-HTTP service\nNo S3 buckets]
    end

    subgraph fiftyone[fiftyone]
        fo_ws[Workstation]
        fo_ops[Operators:\nAVSearch\nAVTagFilter\nCVATAnnotate\nCVATFetchAnnotations\nNCoreTrigger\nNCoreStatus\nViewIn3D]
        fo_ws --- fo_ops
    end

    AOSS[(AOSS\nav-clips-metadata)]

    hp -->|index clips| AOSS
    sfn_se -->|enrich fields| AOSS
    sfn_te -->|tag fields| AOSS
    nc_sfn -->|ncore_v4_ready| AOSS
    fo_ops -->|ncore_v4_annotated| AOSS

    cur_out -->|"NCore reads directly (no copy)"| nc_in
    nc_out -->|"FiftyOne NuRecTrigger stages"| nr_in
    nr_out -.->|"manual sync (operator-initiated)"| as_in

    nc_out -.->|"HTTP read"| al_svc

    fo_ops -->|"NCoreTrigger: resolve IDs + start SFN"| nc_sfn
    fo_ops -->|"NuRecTrigger: stage + start SFN"| nr_sfn
    fo_ops -->|"TransferTrigger: stage + start SFN"| tr_proc
    fo_ops -->|CVATAnnotate| CVAT[CVAT]
    CVAT -.->|"TODO — unimplemented"| nc_out
```

## 9. Diagram B — One Clip's Journey

```mermaid
sequenceDiagram
    participant Raw as Raw Upload
    participant CurIn as curate/source-bucket
    participant HP as Curate GPU (cosmos-curate)
    participant CurOut as curate/output-bucket
    participant AOSS as AOSS av-clips-metadata
    participant SrcEnr as av-source-enrichment SFN
    participant TagExt as av-tag-extraction SFN
    participant EnrBkt as curate/enrichment-bucket
    participant FO as FiftyOne Workstation
    participant User as User
    participant NCIn as ncore/input-bucket
    participant NCore as NCore SFN
    participant NCOut as ncore/output-bucket
    participant NRIn as nurec/input-bucket
    participant NuRec as NuRec SFN
    participant NROut as nurec/output-bucket
    participant ASIn as alpasim/input-bucket
    participant Operator as Operator (alpasim)
    participant CVAT as CVAT

    Raw->>CurIn: upload raw PAI data
    CurIn->>HP: lifecycle triggers Docker
    HP->>HP: split → transcode → embed → caption
    HP->>CurOut: s3 sync output tree
    HP->>AOSS: index clip_id, caption_text, embeddings
    SrcEnr->>AOSS: query docs missing source_enrichment_version
    SrcEnr->>EnrBkt: write lineage metadata
    SrcEnr->>AOSS: write 6 source fields
    TagExt->>AOSS: query docs missing tag_version
    TagExt->>EnrBkt: write tags/{clip_id}_tags.json
    TagExt->>AOSS: write 16 tag fields
    User->>FO: browse / search clips
    FO->>AOSS: AVSearch semantic query
    AOSS-->>FO: matching clips
    User->>FO: trigger NCoreTrigger(clip_ids)
    FO->>NCore: resolve clip_ids (AOSS) + start SFN
    Note over FO,NCIn: No copy — NCore reads directly from curate-source bucket
    NCore->>NCOut: zarr output
    NCore->>AOSS: set ncore_v4_ready, ncore_zarr_path
    FO->>NRIn: NuRecTrigger stages from ncore/output-bucket
    NRIn->>NuRec: start SFN
    NuRec->>NROut: reconstruction output
    Operator->>ASIn: manual s3 sync from nurec/output-bucket
    Note over Operator,ASIn: Operator launches interactive session on alpasim workstation
    User->>FO: CVATAnnotate(clip_ids)
    FO->>CVAT: send clips for annotation
    CVAT-->>FO: CVATFetchAnnotations
    FO->>AOSS: set ncore_v4_annotated flag
    Note over FO,NCOut: TODO — writeback to ncore/output-bucket is unimplemented
```

## 10. Open TODOs / Tech Debt

1. CVAT writeback to NCore output-bucket — unimplemented (`ncore_writeback.py` is orphan code).
2. AOSS `av-clips-metadata` explicit schema — auto-mapped today, needs an index template.
3. ~~Curate `enrichment-bucket` SSM parameter~~ — **RESOLVED** (`3645589`: publishes `/idp/curate/enrichment-bucket` via SSMRegistry).
4. ~~Server-side copy Lambdas as the first step of each downstream SFN~~ — **SUPERSEDED.** NCore now reads directly from the curate-source bucket (no copy); NuRec/Transfer staging is owned by FiftyOne's NuRecTrigger/TransferTrigger operators. The CopyLambda was removed (`d4f70c1`, `170c6f1`). AlpaSim remains operator-initiated.
5. Autolabelling model weights — repo placeholder at `modules/autolabelling/cdk/assets/models/v3-best-model/` needs the 4 CenterPoint files committed (likely Git LFS for the .pth). CDK BucketDeployment deploys them to `autolabelling/models-bucket` at deploy time. Serving + training both resolve `/idp/autolabelling/models-bucket` via SSM.
6. Transfer module `/idp/transfer/cluster-name` publishes only the singleview cluster; multiview-t1 cluster name missing from SSM.
7. Transfer module has 5 buckets (target spec said 2) — 3 extras (work, model, configs) are legitimate for GPU pipeline but should be documented.
8. ~~alpasim output-bucket~~ — **RESOLVED** (AlpaSim publishes `/idp/alpasim/output-bucket` via SSMRegistry in `simulation_stack.py`).

### Resolved (not in original list)

9. FiftyOne AOSS endpoint SSM name mismatch — workstation was reading `/idp/curate/aoss-collection-endpoint` but curate publishes under `/idp/curate/aoss-endpoint`. Fixed in `ec405b4` (consumer renamed to match publisher). NCore also consumes the correct name.

## 11. Working Principle

> When architecture is unclear, read the original code under `modules/*/cdk/`. Each module was deployed and working somehow — behavior is in the code, not the docs. Goal: turn these into a clean, deployable, modular platform.
