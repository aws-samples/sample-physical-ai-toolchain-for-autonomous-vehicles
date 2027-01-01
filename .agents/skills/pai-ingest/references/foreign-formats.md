# Logs that the recording path does not read

Read this file when the owner's logs are in another format, when a converter of their own writes NCore sequences,
or when you need the upstream NVIDIA skills.

## What the recording path reads

The recording path takes ROS 1 bags, ROS 2 bags and `ros2`-profile MCAP with the rig file's message types
(`docs/design/multi-sensor-ingest.md#rig-file`). A calibration from another source goes into the rig file (inline
`intrinsics`, `transforms`).

## Another format

For another format, or for custom or vendor message types, write no converter in this repository.

1. Point the owner at NuRec Onboard: `skills/nurec-onboard` of https://github.com/NVIDIA/NuRec, an agent workflow
   (audit, an NCore converter from its template `ncore_template/`, validation, NuRec). Or point them at NCore's
   `ncore-data-conversion` skill: adapt the nearest of its converters.
2. The operator copies the sequence folder (one meta `.json` and its `.zarr.itar` stores) into a folder of its own,
   `s3://<artifacts-bucket>/datasets/<folder>/` (`aws s3 sync --delete`). They use their own credentials, not
   `pai data sync-ncore`.
3. Plan `pai launch nurec --dataset-s3 s3://<artifacts-bucket>/datasets/<folder>/` (the `pai-launch` skill).

What the sequence needs, and the map tools (`pai map from-path`, `pai map georef`, `--scene-map`):
`docs/nurec-alpasim-extras.md` §22. The catalogue, the verdict, `pai data readiness`, the anonymise gate and
`pai data erase` do not cover such a sequence.

A bench sample set or SFT data from such a folder: `references/sample-sets.md`.

## Upstream NVIDIA skills

- [physical-ai-neural-reconstruction](https://github.com/NVIDIA/skills/tree/main/skills/physical-ai-neural-reconstruction):
  routes to `ncore-data-conversion` (the NCore format and converters) and `physical-ai-datasets`.
- [cdf-curation-and-retrieval](https://github.com/NVIDIA/skills/tree/main/skills/cdf-curation-and-retrieval): Cosmos
  Curator splitting and captioning, and Cosmos Dataset Search, on clips once they are in.
