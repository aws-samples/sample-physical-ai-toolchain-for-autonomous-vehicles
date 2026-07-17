# Pipeline Data Flow — Sensor Scope Split

**Created:** 2026-05-01  
**Context:** Crystallized by commit `bab94ac` (curate front-camera-only extraction)

## Principle

Each IDP module handles a specific subset of the sensor data. This avoids duplication, reduces processing cost, and aligns each module with its downstream consumer.

## Scope Split

```
NuPlan Source Data (HuggingFace)
├── camera_front_wide (video)
├── camera_front_left (video)
├── camera_front_right (video)
├── camera_rear (video)
├── camera_side_left (video)
├── camera_side_right (video)
├── lidar (point clouds)
├── radar (returns)
├── calibration (parquet)
├── egomotion (parquet)
└── metadata (parquet)

         ┌─────────────────────────────────────────┐
         │              CURATE MODULE               │
         │                                         │
         │  Scope: camera_front_wide ONLY          │
         │                                         │
         │  Purpose: Visual curation pipeline      │
         │  - Cosmos split (shot boundaries)       │
         │  - Cosmos captioning                    │
         │  - Cosmos embeddings (768-d)            │
         │  - AOSS indexing (visual + caption +    │
         │    metadata indexes)                    │
         │                                         │
         │  Output: Curated clips with embeddings  │
         │  Consumer: FiftyOne (search + browse)   │
         └─────────────────────────────────────────┘

         ┌─────────────────────────────────────────┐
         │              NCORE MODULE                │
         │                                         │
         │  Scope: ALL sensors                     │
         │  - All 6 cameras                        │
         │  - LiDAR (if present)                   │
         │  - Radar (if present)                   │
         │  - Calibration + egomotion              │
         │                                         │
         │  Purpose: NuScenes/PAI-v4 conversion    │
         │  - Multi-camera video → frame extract   │
         │  - Sensor calibration alignment         │
         │  - NCore format packaging               │
         │                                         │
         │  Output: PAI-v4 dataset (NCore format)  │
         │  Consumer: NuRec (3DGS reconstruction)  │
         │            → AlpaSim (driving sim)      │
         └─────────────────────────────────────────┘
```

## Why This Split

1. **Cost:** Curate's Cosmos models (captioning, embedding) are expensive GPU operations. Running them on 6 cameras × N clips would be 6× the cost with minimal additional value — front camera captures the driving scene adequately for search/browse.

2. **Latency:** Curate processes clips through a multi-stage GPU pipeline (split → caption → embed). Single camera keeps per-clip processing time bounded.

3. **Relevance:** FiftyOne users search by visual content ("find clips with pedestrians crossing"). Front camera provides the canonical driving view. Side/rear cameras add noise, not signal, for search.

4. **Separation of concerns:** NCore needs the full sensor suite for 3D reconstruction (multi-view geometry requires all cameras + LiDAR for depth). Curate needs none of that — it's purely visual-semantic.

## Source of Truth

- `features.csv` (from HuggingFace) defines which sensors exist per clip
- The **download** stages the full sensor suite into the source bucket (`--sensors all`; `minimal` fetches front-camera only)
- **Curate GPU processing** operates on the front camera only for embeddings/captions/clips (`run-curate.sh`: `CURATE_CAMERA=camera_front_wide_120fov`); the full sensor set stays in S3 for NCore
- NCore's `entrypoint.py` dynamically detects all staged sensors

## Data Flow Summary

```
HuggingFace (source)
  │
  ├──[Download EC2]──→ S3 source bucket (full sensor data, 129 GiB)
  │
  ├──[Curate pipeline]──→ front camera only ──→ AOSS indexes ──→ FiftyOne
  │
  └──[NCore pipeline]──→ all sensors ──→ PAI-v4 output ──→ NuRec ──→ AlpaSim
```
