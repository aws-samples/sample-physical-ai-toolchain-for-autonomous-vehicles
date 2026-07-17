# IDP Data Flow

How data moves between modules — SSM interconnect and S3 data lineage.

---

## SSM Interconnect

Every module publishes its outputs (bucket names, state-machine ARNs, endpoint
URLs) under `/idp/<module>/` in AWS SSM Parameter Store. Downstream modules
resolve those values at deploy time via the shared `SSMRegistry` construct. This
means cross-module wiring is entirely convention-based: no config files, no
hardcoded ARNs.

The deploy order (`curate → ncore → {nurec, autolabelling, transfer} → alpasim → fiftyone`)
is load-bearing — each module's `cdk deploy` reads upstream SSM params that must
already exist.

---

## Module Topology

```mermaid
flowchart LR
    subgraph curate[curate]
        cur_in[(source-bucket\nraw PAI 20s chunks)]
        hp[GPU pipeline\ncosmos-curate Docker\nsplit→transcode→embed→caption]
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
    fo_ops -.->|TransferTrigger stages| tr_in

    subgraph autolabelling[autolabelling]
        al_svc[Sync-HTTP service\nNo S3 buckets]
    end

    subgraph fiftyone[fiftyone]
        fo_ws[Workstation]
        fo_ops[Operators:\nAVSearch\nAVTagFilter\nCVATAnnotate\nCVATFetchAnnotations\nNCoreTrigger\nNCoreStatus\nNuRecTrigger\nTransferTrigger\nViewIn3D]
        fo_ws --- fo_ops
    end

    AOSS[(AOSS\nav-clips-metadata)]

    hp -->|index clips| AOSS
    sfn_se -->|enrich fields| AOSS
    sfn_te -->|tag fields| AOSS
    nc_sfn -->|ncore_v4_ready| AOSS
    fo_ops -->|ncore_v4_annotated| AOSS

    cur_in -->|"NCore reads source directly (no copy)"| nc_in
    nc_out -.->|"FiftyOne NuRecTrigger stages"| nr_in
    nr_out -.->|"operator UI: Sync NuRec output"| as_in

    nc_out -.->|"HTTP read"| al_svc

    fo_ops -->|NCoreTrigger: resolve clip_ids + start SFN| nc_sfn
    fo_ops -->|CVATAnnotate| CVAT[CVAT]
    CVAT -.->|"TODO — unimplemented"| nc_out
```

---

## One Clip's Journey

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
    FO->>NCore: resolve clip_ids (AOSS) + start SFN (NCore reads curate/source directly)
    NCore->>NCOut: zarr output
    NCore->>AOSS: set ncore_v4_ready, ncore_zarr_path
    FO->>NRIn: NuRecTrigger stages ncore/output-bucket → nurec/input-bucket
    NRIn->>NuRec: start SFN
    NuRec->>NROut: reconstruction output
    Operator->>ASIn: operator UI "Sync NuRec output" (nurec/output-bucket → alpasim/input-bucket)
    Note over Operator,ASIn: Operator launches interactive session on alpasim workstation
    User->>FO: CVATAnnotate(clip_ids)
    FO->>CVAT: send clips for annotation
    CVAT-->>FO: CVATFetchAnnotations
    FO->>AOSS: set ncore_v4_annotated flag
    Note over FO,NCOut: TODO — writeback to ncore/output-bucket is unimplemented
```

---

## S3 Data Lineage

| Stage | Source | Destination | Mechanism |
|-------|--------|-------------|-----------|
| Ingestion | External (HuggingFace PAI) | `curate/source-bucket` | Download EC2 instance |
| Curation | `curate/source-bucket` | `curate/output-bucket` | Curate GPU pipeline (cosmos-curate Docker) |
| Enrichment | `curate/output-bucket` + AOSS | `curate/enrichment-bucket` | Step Functions (2 SFNs) |
| NCore conversion | `curate/source-bucket` (read directly) | `ncore/output-bucket` | Fargate (no copy; NCore reads source directly) |
| Neural reconstruction | `ncore/output-bucket` | `nurec/input-bucket` → `nurec/output-bucket` | FiftyOne NuRecTrigger stages input + GPU EC2 |
| Weather augmentation | `ncore/output-bucket` | `transfer/input-bucket` → `transfer/output-bucket` | FiftyOne TransferTrigger stages input + ECS GPU tasks |
| Auto-labelling | `ncore/output-bucket` (read) | — | HTTP service reads directly |
| Simulation | `nurec/output-bucket` | `alpasim/input-bucket` | Manual operator `s3 sync` |
