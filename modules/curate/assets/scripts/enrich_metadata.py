#!/usr/bin/env python3
"""Post-process curate metadata JSONs: add ncore_convertible + source_clip_id.

Reads feature_presence.parquet from the raw dataset to determine which clips
have the required offline calibration for NCore V4 conversion:
  - camera_intrinsics.offline
  - sensor_extrinsics.offline

For each metadata JSON in metas/v0/, extracts source_clip_id from the
source_video path and checks offline calibration presence. Writes enriched
fields back into the JSON (idempotent — safe to re-run).

Usage:
    python3 enrich_metadata.py <raw_data_dir> <curate_output_dir>

Example:
    python3 enrich_metadata.py /opt/dlami/nvme/av-raw /opt/dlami/nvme/av-curate-output
"""
import json
import logging
import os
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

REQUIRED_OFFLINE = ["camera_intrinsics.offline", "sensor_extrinsics.offline"]


def load_feature_presence(raw_dir: Path) -> dict[str, dict[str, bool]]:
    """Load feature_presence.parquet → {clip_id: {feature: bool, ...}}."""
    fp_path = raw_dir / "metadata" / "feature_presence.parquet"
    if not fp_path.exists():
        log.error("feature_presence.parquet not found at %s", fp_path)
        sys.exit(1)

    try:
        import pandas as pd
        df = pd.read_parquet(fp_path)
        # Index should be clip_id
        if df.index.name == "clip_id":
            pass
        elif "clip_id" in df.columns:
            df = df.set_index("clip_id")
        else:
            log.error("Cannot find clip_id index/column in feature_presence.parquet")
            sys.exit(1)
        # Build lookup
        lookup = {}
        for clip_id in df.index:
            row = {}
            for col in REQUIRED_OFFLINE:
                if col in df.columns:
                    row[col] = bool(df.at[clip_id, col])
                else:
                    row[col] = False
            lookup[str(clip_id)] = row
        return lookup
    except ImportError:
        pass

    # Pure pyarrow fallback (no pandas dependency)
    import pyarrow.parquet as pq
    table = pq.read_table(fp_path)
    columns = table.column_names

    # Find clip_id column (may be index stored as column)
    if "clip_id" in columns:
        clip_ids = table.column("clip_id").to_pylist()
    elif table.schema.pandas_metadata and "index_columns" in table.schema.pandas_metadata:
        idx_cols = table.schema.pandas_metadata["index_columns"]
        if idx_cols and isinstance(idx_cols[0], str) and idx_cols[0] in columns:
            clip_ids = table.column(idx_cols[0]).to_pylist()
        else:
            clip_ids = list(range(table.num_rows))
    else:
        log.error("Cannot find clip_id in feature_presence.parquet")
        sys.exit(1)

    # Build lookup from pyarrow columns directly
    lookup = {}
    for i, clip_id in enumerate(clip_ids):
        row = {}
        for col in REQUIRED_OFFLINE:
            if col in columns:
                row[col] = bool(table.column(col)[i].as_py())
            else:
                row[col] = False
        lookup[str(clip_id)] = row

    return lookup


def is_ncore_convertible(source_clip_id: str, presence: dict[str, dict[str, bool]]) -> bool:
    """Check if a source clip has all required offline calibration."""
    if source_clip_id not in presence:
        log.warning("Source clip %s not found in feature_presence — marking non-convertible", source_clip_id)
        return False
    clip_features = presence[source_clip_id]
    return all(clip_features.get(f, False) for f in REQUIRED_OFFLINE)


def enrich_metas(curate_output_dir: Path, presence: dict[str, dict[str, bool]]) -> tuple[int, int]:
    """Enrich metadata JSONs with ncore_convertible + source_clip_id fields.

    Returns (total_enriched, non_convertible_count).
    """
    metas_dir = curate_output_dir / "metas" / "v0"
    if not metas_dir.exists():
        log.warning("metas/v0 directory not found at %s", metas_dir)
        return 0, 0

    total = 0
    non_convertible = 0

    for json_file in sorted(metas_dir.glob("*.json")):
        try:
            meta = json.loads(json_file.read_text())
        except (json.JSONDecodeError, IOError) as e:
            log.warning("Skip %s: %s", json_file.name, e)
            continue

        # Extract source_clip_id from source_video path
        # e.g. "/opt/dlami/nvme/av-data/3a5f148b-757d-4259-a707-ba0d60238062.camera_front_wide_120fov.mp4"
        source_video = meta.get("source_video", "")
        if source_video:
            basename = os.path.basename(source_video)
            # Format: {uuid}.{sensor_name}.mp4 — take first segment
            source_clip_id = basename.split(".")[0]
        else:
            source_clip_id = ""

        # Determine convertibility
        convertible = is_ncore_convertible(source_clip_id, presence) if source_clip_id else False

        # Enrich the JSON
        meta["source_clip_id"] = source_clip_id
        meta["ncore_convertible"] = convertible

        json_file.write_text(json.dumps(meta, indent=2))
        total += 1
        if not convertible:
            non_convertible += 1

    return total, non_convertible


def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <raw_data_dir> <curate_output_dir>")
        sys.exit(1)

    raw_dir = Path(sys.argv[1])
    curate_output_dir = Path(sys.argv[2])

    log.info("Loading feature_presence.parquet from %s", raw_dir)
    presence = load_feature_presence(raw_dir)
    log.info("Loaded feature presence for %d source clips", len(presence))

    log.info("Enriching metadata JSONs in %s", curate_output_dir)
    total, non_convertible = enrich_metas(curate_output_dir, presence)

    log.info("Enrichment complete: %d clips enriched, %d non-convertible (%.1f%%)",
             total, non_convertible,
             100 * non_convertible / total if total > 0 else 0)


if __name__ == "__main__":
    main()
