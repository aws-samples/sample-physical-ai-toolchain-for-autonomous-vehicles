# Public datasets: records, stage, import, NCore and maps

Read this file when you plan `pai data stage`, `pai data import` or `pai data sources`, or when an import refuses a
scene. The guide `docs/datasets.md` is the full text for operators; this file keeps what an agent needs to plan.

## Prerequisites

- `enabled = true` under `[stages.dataset-import]` in `pai.toml`, deployed in `PhysicalAiAutoDataLake` and
  `PhysicalAiAutoIngest`. The import job runs on Fargate and bills per import; it has no standing cost.
- The other settings and stacks per step: `docs/datasets.md` "Deploys and gates".
- `physicalai-av` needs `PhysicalAiAutoBase` in the data lake's Region, and the HF token of an account that accepted
  the gates. The operator stores it with `pai secrets set hf` in their own terminal.

## Licences

- Each operator reads and accepts the licence of each dataset.
- The licence record is information: an ended term gives a warning, not a refusal.

## Steps

1. The records: copy `containers/dataset_import/<source>.records.example.yaml`, set `allowed_regions`, then plan
   `pai data catalog import /abs/path/records.yaml`.
2. The origin: fetched or staged (below).
3. The import: `pai data import <source>` with one of `--scenes <id>,…`, `--manifest /abs/path/ids.txt` or
   `--limit <n>`, and the options `--cameras front|all|<id>,…`, `--window 4`, `--no-caption` and `--ncore`. Examples:

   ```text
   pai data import zod --limit 2
   pai data import boreas --scenes 2021-09-02-11-42-t0460
   pai data import physicalai-av --scenes <uuid> --ncore
   pai data import argoverse2 --scenes 02678d04-cc9f-3148-9f95-1ba66347dff9 --ncore
   ```

   The plan names the licence record (a `warning:` line when its term ended), the origin, the shards, the bytes, the
   job-hour bound, the target, the map and NCore targets and the caption jobs. The start prints one `RUN_ID=` per
   shard; `pai runs watch dataset-import/<run>` follows one. Start with one or two scenes. `docs/overview.md` "Tested
   on AWS" names the imports that ran on AWS.
4. The search steps of a drive of your own (the `pai-search` skill). The captions start by themselves once the
   data-lake fill is done. Then `pai search tags --drive <drive>`, `pai search embed`, `pai search query`,
   `pai search save`.
5. `pai data sources [--json]` (read) shows each source:
   - its licence pointer (attribution, notice, citation) and term;
   - its origin kind (`hf`, `s3_public`, `https_public`, `staged`, `upload` or `unknown`);
   - its profile, what it holds: a fact or `unknown` per field (`docs/design/datasets.md` D10);
   - its drives, windows, duration, lidar, actors, NCore and map checks (`--json`: each drive's checks and the frame
     block of its NCore `checks.json`);
   - its clips' caption coverage and v2 tag distribution.

   `pai ui` shows the same data in ☰ Datasets (`#/data`).

## Fetched origins

Nothing to stage. The job checks each file against its pin in `pins/`. Each reads without credentials, except
`physicalai-av`.

- `boreas`: any whole 20 s window `<YYYY-MM-DD-HH-MM>-t<NNNN>` of a sequence of the release index
  `pins/datasets/boreas.json`, read from `s3://boreas` as of `BOREAS_AS_OF` (the release pins). The plan refuses a
  window that the index does not hold whole. `--limit` and no `--scenes` take the example windows (`EXAMPLES` in
  `containers/dataset_import/adapter_boreas.py`).
- `tartan`: the pinned recordings of `SCENES` in `containers/dataset_import/adapter_tartan.py`, from the CMU AirLab
  store. Only the import job reaches the store.
- `nuscenes`: the ten scenes of the mini split (`SCENES` in `containers/dataset_import/adapter_nuscenes.py`, for
  example `scene-0061`), from the one archive `v1.0-mini.tgz` of `s3://motional-nuscenes` (ap-northeast-1), pinned by
  its size and S3 ETag. Each shard streams the whole archive (about 4 GB).
- `argoverse2`: any whole log of the release index `pins/datasets/argoverse2.json` (train, val and test), from
  `s3://argoverse` (us-east-1). One shard per log: give `--scenes` or `--limit` (the first logs in sorted order). A
  test-split log has no annotations (no cuboids, no tracks). CC BY-NC-SA 4.0: non-commercial use only.
- `truckscenes`: the ten scenes of the MAN TruckScenes mini split (`SCENES` in
  `containers/dataset_import/adapter_truckscenes.py`, a heavy truck), from the two zips of `release/mini/` of
  `s3://man-truckscenes` (eu-central-1), each pinned by its size and S3 ETag. The job reads the metadata zip whole,
  and the files of the shard's scenes from the sensor zip by ranges.
- `physicalai-av`: three gated Hugging Face datasets at their pins. Without `--scenes`, the import takes the clips
  that have an NCore copy. The plan refuses a clip that NVIDIA withdrew.

### Add a scene to a fetched origin (maintainer work)

Boreas and Argoverse 2 pin the release, not the scene: another Boreas window or Argoverse 2 log of the release needs
only `--scenes <ID>`, no code change and no deploy. Only a TartanDrive recording needs a pin line, a line in the
adapter and a deploy. The steps and the stacks: `docs/datasets.md` "An automatic download: nothing to do"; the pin
rules: the `pai-pins` skill.

- `tartan`: only the job reaches the store, so plan `pai data import tartan --pin --scenes <recording>`. It writes the
  pin lines to `pins.txt` of its run folder and nothing else. Then import without `--pin`.
- A later release (maintainer work, a read of the public bucket): `boreas`: set `BOREAS_AS_OF`, then
  `python3 -I containers/dataset_import/adapter_boreas.py index` prints the index for `pins/datasets/boreas.json`
  (`pins --as-of <UTC time>` checks the example windows); `argoverse2`:
  `python3 containers/dataset_import/adapter_argoverse2.py index` writes the index again (only that file: every
  `*.json` in `pins/datasets/` is a release index). Read the upstream change first.
- The deploy is the operator's: plan it with `pai infra deploy` (the `pai-setup-deploy` skill).

## Staged origins

The operator downloads the dataset into an empty folder of its own, in the provider's layout. Then plan
`pai data stage <source> /abs/path/<dir>`:

- It checks the folder against the adapter's layout. It names what is missing or wrong and prints the layout.
- It refuses a symbolic link and skips a file that is there with the same size.
- It uploads the other files to `raw/source=<source>/origin/` of the restricted bucket. The operator's own
  `aws s3 sync` does the same without the checks.

Per source:

- `zod`: the operator asks Zenseact for the download link (a credential: only in their own terminal). They run
  `zod download --subset sequences --version mini` (or `--version full`). Then stage the folder that holds
  `trainval-sequences-*.json` and `sequences/`.

## Where the clips go

The source record's `pii` class decides:

- `redacted` or `none` (`zod`, `physicalai-av`, `nuscenes`, `argoverse2`, `truckscenes`): `clips/` of the
  data lake.
- `unredacted` (`boreas`, `tartan`): `raw/` of the restricted bucket, with the records of `pai data upload`. Then QC,
  EgoBlur (with the anonymise gate) and split, as for an upload of your own.

## Refusals

- `physicalai-av`: the plan refuses the import when `scripts/lineage/sources.py` has no `confidential_source()`, the
  lineage checks that treat imported copies as confidential.
- With the anonymise gate, `--ncore` on `boreas` or `tartan`: import without `--ncore` first, wait for
  `pai runs jobs --queue anonymise`, then import again with `--ncore`. The plan refuses until each scene's
  `.anon.json` is there.

## NCore (`--ncore`)

`--ncore` writes each scene as an NCore sequence into `ncore/source=<src>/drive_id=<drive>/run_id=<run>/` of the
artifacts bucket, with `checks/checks.json` last. The plan names the `pai launch nurec --dataset-s3 …/sequence/`
line; the job log prints each `DATASET_S3=`. With a camera and a lidar, `checks/` also holds the check videos
(`camera_<camera>.mp4`, `lidar_bev_<lidar>.mp4`: `references/ncore.md` "Read the checks"); the converters of
`nuscenes`, `argoverse2` and the `physicalai-av` copy write them after a passing read-back. Only the
recording job's checks (`boreas`, `tartan`, `truckscenes`) add the projection images.

- `boreas`: the job converts the window: the front camera, the poses and `lidar_top` with its lidar model for NVIDIA
  Omniverse NuRec.
- `tartan`: the camera and the `super_odom` poses; with the blur on, after the anonymise job of the first import. A
  recording of `LIDAR_SCENES` (`adapter_tartan.py`) also gets `velodyne_0` as `lidar_top`. With a measured rig
  height, the sequence also holds an estimated ego box. On `poses:jump` or `poses:foldback` warnings in `checks.json`,
  start the rollout in a span without them (`pai launch alpasim --start-offset-us`).
- `nuscenes`: NVIDIA's nuScenes converter (pip set `ncore-nuscenes`): six cameras and `lidar_top` with its lidar model
  for NuRec.
- `truckscenes`: the four cameras, the six lidars, each with a lidar model measured on its scans for NuRec, the poses
  and an estimated ego box of the tractor for AlpaSim. The import crops each camera frame to an even size
  (1980x942); `checks.json` fails a camera of an odd size (`camera_odd_resolution:<camera>:<w>x<h>`).
- `physicalai-av`: the job copies NVIDIA's NCore copy unchanged, after its checks. A clip without a copy: NVIDIA's
  PhysicalAI-AV converter (pip set `ncore-pai`) makes the sequence from the raw dataset (seven cameras, the lidar,
  poses, cuboids; no radars). The plan's `ncore:` line counts the copies; the job log names a clip that cannot be
  converted.
- `argoverse2`: the recording checks on the log (a reason refuses the conversion), then NVIDIA's own Argoverse 2
  converter (pip set `ncore-av2`): the nine cameras, `up_lidar` and `down_lidar` with a lidar model of each, the poses
  and the cuboids. Its camera IDs are `ring_…` and `stereo_…`, so:
  - NuRec: give `--cameras` with six ring cameras (for example
    `ring_front_center,ring_front_left,ring_front_right,ring_side_left,ring_side_right,ring_rear_left`). Without it,
    the run takes the first 6 of the meta order, which can hold a stereo camera and leave out ring cameras. The
    default lidar is `down_lidar`.
  - AlpaSim: `--driver alpamayo2_edge_1cam --front-camera ring_front_center`.
  - Transfer (Cosmos) and Cosmos 3: `--input ncore --ncore-camera ring_front_center` (the default camera is
    a PhysicalAI-AV camera). A lidar control (`--ncore-control lidar|both`, multiview's
    `--mv-control lidar`) also needs `--ncore-lidar up_lidar` or `--ncore-lidar down_lidar`: without it, the plan
    refuses a sequence of two lidars.

The ego box: `truckscenes`, `tartan` (with a measured rig height), `nuscenes`, `argoverse2` and `physicalai-av` hold
one. On a NuRec scene of `boreas`, AlpaSim needs the box of the source's vehicle in `--wiz-extra`: ask the
owner for the values (the `pai-launch` skill, `references/stages.md` alpasim). The front camera and the ego box of
each source: the table in `docs/datasets.md` §6.

A bench sample set from such a sequence: `references/sample-sets.md`.

## Maps

No adapter drops a map. `maps/source=<src>/drive_id=<drive>/run_id=<run>/` of the artifacts bucket holds `native/`
unchanged, `map.xodr` where the adapter converts the map, and `map_check.json`.

- `physicalai-av` keeps NVIDIA's map of the clip's NuRec scene and moves a map with a `<geoReference>` into that
  scene's frame, as AlpaSim's loader does (no `map.xodr` when it cannot).
- `argoverse2` keeps the log's `map/` files and converts the lane segments of its vector map to `map.xodr`, in the
  frame of the first ego pose (the world of its NCore sequence and NuRec scene), also without `--ncore`.

After NuRec on the drive, its `map.xodr` is the `--scene-map` of `pai launch alpasim --nurec-run <run>` (the
`pai-launch` skill). `pai data readiness <drive>` (read) prints that `--scene-map` URI in its map row when the map
check passed. The other sources' maps: `docs/datasets.md` "7. Maps for AlpaSim".
