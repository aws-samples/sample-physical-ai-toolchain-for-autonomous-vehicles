# Datasets from public sources

No drives of your own yet? This page shows how to import scenes from a public driving dataset with
`pai data import <source>`, in the same layout as your recordings. For one example from the import to the simulation,
follow [the guide](deploy-and-run.md#5-import-an-nvidia-drive).

For a simulation, the import can also store the road map of the drive, and with `--ncore` an NVIDIA NCore sequence, the
input of NVIDIA Omniverse NuRec.

## The licences

Accept each source's licence on the provider's site before you download or import its data. Third-party licences apply,
[NVIDIA's dataset terms](../THIRD_PARTY_LICENSES.md#nvidia-dataset-terms) in particular. The NVIDIA PhysicalAI-AV
agreement ends 12 months after the first download. The plan and `pai preflight` warn 365 days after the first import.
For your legal team, see [Licences and legal](organisation-rollout.md#licences-and-legal).

## The sources

"Automatic" means that the import job downloads the data. The AWS Region is where the provider's bucket is.

| Source | Licence | Download |
|---|---|---|
| `physicalai-av` (NVIDIA PhysicalAI-AV) | [NVIDIA Autonomous Vehicle Dataset License Agreement](../THIRD_PARTY_LICENSES.md#nvidia-dataset-terms), and for its maps the NuRec Dataset License Agreement | Automatic, from Hugging Face |
| `argoverse2` (Argoverse 2 Sensor Dataset) | CC BY-NC-SA 4.0 | Automatic, `us-east-1` |
| `nuscenes` (nuScenes mini) | CC BY-NC-SA 4.0 and the nuScenes Terms of Use | Automatic, `ap-northeast-1` |
| `truckscenes` (MAN TruckScenes mini) | CC BY-NC-SA 4.0 | Automatic, `eu-central-1` |
| `boreas` (Boreas) | CC BY 4.0 | Automatic, `us-west-2` |
| `tartan` (TartanDrive 2.0) | CC BY 4.0 | Automatic |
| `zod` (Zenseact Open Dataset) | CC BY-SA 4.0 and Zenseact's privacy notice | [You download it](#a-staged-origin-download-then-stage) |

A data lake in another region than the provider's bucket bills data transfer.

## Deploys and gates

1. In `pai.toml`, turn on the import:

   ```toml
   [stages.dataset-import]
   enabled = true
   ```

2. Do what your source needs:

   | For | Do |
   |---|---|
   | `--ncore`, and the maps | Deploy `PhysicalAiAutoArtifacts` in the GPU region. Give that region to the import with `--region` |
   | `physicalai-av` | See [the steps below](#nvidia-physicalai-av) |
   | `boreas` and `tartan` | These drives can show faces and licence plates. To blur them, turn on `[stages.anonymise]` and [set up the models](components.md#set-up-the-models) first. Without it, the clips stay `unredacted` ([design](design/datasets.md#d3-the-pii-class-decides-where-the-clips-go)) |

3. Deploy the two stacks that the import changes, in the data-lake region:

   ```bash
   pai infra deploy PhysicalAiAutoDataLake PhysicalAiAutoIngest --region <region>
   ```

An import runs as one AWS Batch job on Fargate, with one child for each shard, a group of scenes
([limits](limits.md#stages-14)).

### NVIDIA PhysicalAI-AV

1. Make the data-lake region the first entry of `[global] gpu_regions`.
2. Deploy `PhysicalAiAutoBase` in that region before `PhysicalAiAutoIngest`.
3. With one Hugging Face account, accept the terms of `nvidia/PhysicalAI-Autonomous-Vehicles`,
   `nvidia/PhysicalAI-Autonomous-Vehicles-NCore` and `nvidia/PhysicalAI-Autonomous-Vehicles-NuRec`
   ([how](deploy-and-run.md#create-a-hugging-face-token)).
4. In your own terminal, store the token of that account:

   ```bash
   pai secrets set hf
   ```

## 1. Record the source and its licence

You do this once for each source. Copy `containers/dataset_import/<source>.records.example.yaml` to
`<source>.records.yaml`. Set `allowed_regions` to the regions of your data lake and artifacts buckets, and import the
file:

```bash
pai data catalog import /abs/path/<source>.records.yaml
```

Check: `pai data catalog list` shows the file's records.

## 2. Get the data in

<a id="a-fetched-origin-nothing-to-stage"></a>
### An automatic download: nothing to do

Continue at [step 3](#3-import).

Only a `tartan` recording that is not in the sample's list needs more:

1. Run `pai data import tartan --pin --scenes <recording>`. The run writes `pins.txt` to its run folder.
2. Add the lines of `pins.txt` to `pins/pins.toml`, and the recording to `SCENES` in
   `containers/dataset_import/adapter_tartan.py`. `SCENES` holds at most 15: first remove an imported recording.
3. Deploy `PhysicalAiAutoIngest`.

<a id="a-staged-origin-download-then-stage"></a>
### `zod`: download, then stage

1. Ask Zenseact for the download link. It is a credential: use it only in your own terminal.
2. Download the dataset into an empty folder with the ZOD development kit:
   `zod download --subset sequences --version mini`.
3. Copy the folder that holds `sequences/` to the restricted bucket:

   ```bash
   pai data stage zod /abs/path/<dir>
   ```

The copy skips a file that is already there with the same size, even a corrected one.

## 3. Import

Choose the scenes and the cameras:

```bash
pai data import truckscenes --scenes scene-0044384af3d8494e913fb8b14915239e-3 --cameras all --ncore
```

| To | Add |
|---|---|
| Name the scenes | `--scenes <id>,<id>`, or `--manifest /abs/path/<file>` with one ID on each line |
| Take the first scenes | `--limit <n>`. Without a choice, the import takes every scene that the plan lists |
| Import more than the front camera | `--cameras all`, or a list of camera IDs |
| Prepare a 3D scene | `--ncore`. For `boreas` and `tartan`, see [step 6](#6-ncore-for-nurec) |
| Write no captions | `--no-caption` |
| Make clips of another length than 4 s | `--window <s> --no-caption` |

`boreas` and `tartan` take no `--window` and no `--no-caption`.

The start prints one `RUN_ID=` for each shard. Follow a shard:

```bash
pai runs watch dataset-import/<run-id>
```

If a shard fails, `pai runs jobs --queue dataset-import` lists its job, and `pai runs job <job-id>` shows its log
(`<job-id>:<index>` for one shard of an array job).

## 4. Captions and tags

The first import of a drive also starts one GPU Batch job that writes captions, unless you gave `--no-caption` or set
`[stages.captions] enabled = false`. It captions the first `[stages.captions] windows` windows of the drive (default 8).
If you turned on a tag writer, it tags each caption ([the two writers](search-tools.md#the-two-writers-of-the-tags)).

## 5. Embed, search and a saved set

Add the clips to the search index. This needs `[stages.search] enabled = true`:

```bash
pai search embed
```

Then search, and save the hits that you want to keep ([search-tools.md](search-tools.md)).

## 6. NCore for NuRec

With `--ncore`, each scene also becomes an NCore sequence in the artifacts bucket of `--region`. The sequence and the
maps are `unredacted`, because their poses show the drive's path. Give NuRec the `DATASET_S3=` of an `ncore PASS`
line of the job log:

```bash
pai launch nurec --region <region> \
  --dataset-s3 s3://<artifacts-bucket>/ncore/source=<source>/drive_id=<drive>/run_id=<run>/sequence/
```

In [step 7](#7-maps-for-alpasim), NVIDIA AlpaSim needs the front camera and the ego box, the size of the vehicle:

| Source | `--front-camera` | Ego box |
|---|---|---|
| `physicalai-av` | not needed | yes |
| `argoverse2` | `ring_front_center` | yes |
| `nuscenes` | `camera_front` | yes |
| `truckscenes` | `camera_left_front` | yes |
| `boreas` | `camera_front` | none |
| `tartan` | `camera_left` | yes, unless `checks/checks.json` warns `rig_height:unmeasured` |

- **`boreas` and `tartan` with anonymisation on:** import twice. Give `--ncore` in the second import, after the blur
  jobs of the first one end (`pai runs jobs --queue anonymise`).
- **`argoverse2`:** give NuRec six ring cameras, else it can take a stereo camera:
  `--cameras ring_front_center,ring_front_left,ring_front_right,ring_side_left,ring_side_right,ring_rear_left`.
- **`zod`:** the import writes no NCore sequence.
- **Variants from NCore:** with `--input ncore`, the `transfer` run and NVIDIA Cosmos 3 need `--ncore-camera` for a
  source other than `physicalai-av`, for example `ring_front_center`.
- **NVIDIA Alpamayo 2 Edge bench:** to make a sample set from the `sequence/` folder (not of `physicalai-av`), see
  [sample sets](components.md#bench-alpamayo-2-edge-on-your-own-data). It needs `[stages.recordings] enabled = true`.

## 7. Maps for AlpaSim

The import keeps every map under `maps/` of the artifacts bucket
([design](design/datasets.md#d11-a-map-is-never-discarded)). AlpaSim reads a `map.xodr`:

| Source | Map |
|---|---|
| `physicalai-av` | the map of the clip's NuRec scene, if any, and a `map.xodr` |
| `argoverse2` | the vector map of the log, and a `map.xodr` |
| `nuscenes` | a raster map, with no `map.xodr` |
| `boreas`, `tartan`, `truckscenes`, `zod` | none |

1. After the NuRec run, get the `--scene-map` value. It shows when the map check passed:

   ```bash
   pai data readiness <drive>
   ```

2. Start AlpaSim with the `--front-camera` of step 6 and the map:

   ```bash
   pai launch alpasim --nurec-run <nurec-run-id> --driver alpamayo2_edge_1cam --front-camera <camera> \
     --scene-map <scene-map>
   ```

- A sequence without an ego box needs the [ego box](nurec-alpasim-extras.md#the-ego-box) in `--wiz-extra`.
- If `checks/checks.json` warns `poses:jump:…` or `poses:foldback:…`, start after those spans with `--start-offset-us`
  ([own-data-study, step 4](own-data-study.md#4-ncore-and-the-reconstruction)).

## 8. What each source holds: `pai data sources`

`pai data sources` prints the licence, the [profile](design/datasets.md#d10-each-source-has-a-profile-of-facts), the
drives and the checks of each source. It only reads.

## 9. ODD coverage: `pai data coverage`

See how many hours of driving you have for each condition, for example rain or night, and what is missing for your
operational design domain (ODD):

```bash
pai data coverage
```

It counts the tags in the search index, as of the last `pai search embed`.

To check a target ODD, copy [examples/odd-urban-day.yaml](examples/odd-urban-day.yaml), change its `match` and
amounts, and give it with `--odd`:

```bash
pai data coverage --odd docs/examples/odd-urban-day.yaml
```

Check: each requirement shows `met` or `short by` its gap.

The Overview of `pai ui` shows the short requirements of `[ui] odd_file`, a file in the checkout or your home folder
([pipeline-ui](pipeline-ui.md#odd-coverage-pai-data-coverage)).
