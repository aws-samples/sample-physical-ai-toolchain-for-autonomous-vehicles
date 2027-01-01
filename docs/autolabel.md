# Auto-labels for lidar data

<a id="stage-3-lidar-3d-cuboid-auto-labels-centerpoint-openpcdet"></a>
This page shows how to label the objects in lidar data with 3D boxes (cuboids), review and correct the labels, and train
the labelling model on your corrections. The model is CenterPoint, and it runs in
[OpenPCDet](https://github.com/open-mmlab/OpenPCDet).

The usual order is [inference](#inference-pai-launch-autolabel), then a
[review](#review-fiftyone-on-the-desktop-and-overlay-videos) on the GPU desktop or in an
[external tool](#labels-from-an-external-tool-pai-labels), then [training](#training).

Each `pai launch` run uses a GPU instance that terminates after the job ([limits.md](limits.md)). For what ran on AWS,
see [Tested on AWS](overview.md#tested-on-aws).

## Licence and limits

- **Your checkpoint.** Upload a CenterPoint checkpoint that you have rights to: your own, or for non-commercial use one
  from the [OpenPCDet model zoo](https://github.com/open-mmlab/OpenPCDet#model-zoo), which is trained on nuScenes
  ([terms](https://www.nuscenes.org/terms-of-use)). The default config is for a V3 checkpoint with the 10 nuScenes
  classes. A checkpoint that needs Python pickle needs `--allow-pickle 1`. Pickle can run code, so use it only for a
  checkpoint that you trust.
- **Confidential data.** Third-party licences apply,
  [NVIDIA's dataset terms](../THIRD_PARTY_LICENSES.md#nvidia-dataset-terms) in particular. They cover
  checkpoints, metrics, labels, overlays, review datasets, CVAT tasks and evaluation files.

## Inference (`pai launch autolabel`)

To put the [tracks](#outputs) into an NVIDIA Omniverse NuRec scene, see
[auto-label tracks in a scene](nurec-alpasim-extras.md#17-auto-label-tracks-in-a-scene-from-your-drives-pai-launch-nurec---autolabel-run).

### Deploy and run

1. Turn the stage on in `pai.toml`, and deploy it. It has no idle cost:

   ```toml
   [stages.autolabel]
   enabled = true
   ```

   ```bash
   pai infra deploy PhysicalAiAutoBase PhysicalAiAutoAutolabel
   ```

2. Upload your checkpoint and its sha256 once. A run uses this path, or the one that `--checkpoint-s3` gives: under
   `datasets/`, or in the folder of a [training](#training) run.

   ```bash
   B=<artifacts-bucket>
   aws s3 cp centerpoint_v3.pth s3://$B/datasets/autolabel/model/centerpoint_v3.pth
   sha256sum centerpoint_v3.pth | aws s3 cp - s3://$B/datasets/autolabel/model/centerpoint_v3.pth.sha256
   ```

3. Label one [input](#input-formats), here an NVIDIA NCore sequence:

   ```bash
   pai launch autolabel --dataset-s3 s3://<artifacts-bucket>/datasets/<seq>/ --lidar-id <lidar>
   ```

   Check: the run's `manifest.json` gives the counts by class.

`pai launch autolabel --help` lists the options. Turn on `--openpcdet-build-cache 1` (the OpenPCDet build in the shared
cache) only when you trust every job that can write that cache.

### Input formats

| You have | Use |
|---|---|
| An NCore sequence, under `ncore/` or `datasets/` of the artifacts bucket | `--dataset-s3 <folder> --lidar-id <lidar>` |
| Point files, one for each frame, under `datasets/` | `--points-s3 <folder>` |
| A clip of NVIDIA PhysicalAI-AV (without an input, the run takes one such clip) | `--clip-id <uuid>` |

- **PhysicalAI-AV**: first accept the terms of
  [`nvidia/PhysicalAI-Autonomous-Vehicles-NCore`](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NCore)
  with the Hugging Face account of the token ([licences](datasets.md#the-licences)).
- **Point files** are float32 `*.npy` or `*.bin` files of `x y z intensity [...]`, z-up, in metres. `--point-dims` is
  the number of columns of a `*.bin` file, and `--frame-id` names the frame of the points. The times come from
  `timestamps.json` (`{"<file>": <µs>}`) or numeric file names (µs), else 10 Hz. An optional `poses.json` gives the
  poses.
- **Intensity and range**: the V3 checkpoint expects an intensity in [0, 1] and points within ±51.2 m. A nuScenes
  checkpoint on an NCore sequence takes `--intensity-scale 255 --input-z-offset -1.84`.

### Outputs

The run folder `runs/stage=autolabel/dt=<dt>/run_id=<run-id>/` holds the tracks in `cuboids.json`, as NCore
`CuboidTrackObservation` entries. An NCore input also gets an `ncore/` store with the `CuboidsComponent` `autolabel`.

By default, the run leaves out the classes `barrier` and `traffic_cone`. To keep one, add for example
`--class-map '{"barrier":"barrier"}'`.

## Training

`pai launch autolabel-train` fine-tunes CenterPoint from your checkpoint on one GPU, Spot first. A default run trains
on PhysicalAI-AV clips, so its outputs are confidential.

1. Turn the stage on in `pai.toml`, and deploy it:

   ```toml
   [stages.autolabel-train]
   enabled = true
   ```

   ```bash
   pai infra deploy PhysicalAiAutoBase PhysicalAiAutoAutolabelTrain
   ```

2. Upload your initial checkpoint and its `.sha256`, as for [inference](#deploy-and-run).
3. Choose the training data:

   | You have | Use |
   |---|---|
   | A [reviewed label set](#reviewed-labels---labels-s3) | `--labels-s3 s3://<artifacts-bucket>/datasets/labels/<set>/`. A set from an external tool also needs `--lidar-id <lidar>` |
   | NCore sequences with cuboids, in the subfolders `train/` and `eval/` | `--dataset-s3 s3://<artifacts-bucket>/datasets/<dir>/` |
   | PhysicalAI-AV clips | `--train-clips <uuid>` and `--eval-clips <uuid>`, once for each clip |

4. Start the training, here on a reviewed label set:

   ```bash
   pai launch autolabel-train --labels-s3 s3://<artifacts-bucket>/datasets/labels/<set>/
   ```

   Check: the run's `metrics.json` gives the mAP of both checkpoints.

5. Label with the trained checkpoint. Add your [input](#input-formats):

   ```bash
   pai launch autolabel --checkpoint-s3 s3://<artifacts-bucket>/runs/stage=autolabel-train/dt=<dt>/run_id=<run-id>/checkpoint.pth
   ```

- Training never reads the `autolabel` cuboids as ground truth. Train on corrected boxes with a reviewed set.
- **OpenPCDet: shims, not patches.** The clone stays at its pin, and `scripts/autolabel/pcdet_compat.py` adapts it.
- **Spot resume.** A run resumes from its newest epoch ([Spot resume](orchestration.md#spot-resume)).

### Reviewed labels (`--labels-s3`)

A reviewed label set replaces the ground truth of its clips on the reviewed frames. It needs a `train` and an `eval`
sequence, and no clip in both ([format](design/desktop-search-and-labels.md#interfaces-and-contracts)).

Training reads only a set under `datasets/labels/`. The desktop writes its sets to another folder, so check the set,
then copy it from your computer:

```bash
B=<artifacts-bucket>
aws s3 cp --recursive s3://$B/runs/desktop/labels/<set>/ s3://$B/datasets/labels/<set>/
```

### Labels from an external tool (`pai labels`)

A person labels your NCore sequence in a labelling tool, through an adapter such as `scripts/partner/segmentsai.py`.
The lidar points and poses of the sequence leave your account when you upload them to the tool. `pai labels` refuses a
PhysicalAI-AV sequence. For the data rules, see [external-labelling.md](design/external-labelling.md#d3-data-rules).

1. Make the package. Add `--no-cameras` unless the sequence's `checks.json` records anonymised cameras.

   ```bash
   pai labels export --sequence-s3 <sequence folder> --name <name>
   ```

2. After `pai runs watch --lake ncore-export/<run-id>` shows success, download the package. Look at `package/` first.

   ```bash
   pai labels download --sequence-s3 <sequence folder> --name <name>
   ```

3. For `segmentsai.py`, make a `pointcloud-cuboid-sequence` or `multisensor-sequence` dataset in the tool. Plan the
   upload. `--labels <cuboids.json>` of an auto-label run adds pre-labels.

   ```bash
   python3 -I scripts/partner/<tool>.py upload build/labelling/<name> --dataset <owner>/<dataset>
   ```

   Name the tool's categories after the NCore classes of the plan, then run the command again with `--yes`.

4. Label and review in the tool, with one track ID for each object. NVIDIA AlpaSim leaves out a track shorter than 3 s.
   Export a release, and convert it:

   ```bash
   python3 -I scripts/partner/<tool>.py convert <release.json> build/labelling/<name>
   ```

5. Import the reviewed samples (`--split train` or `eval`). `--min-points` (default 5) drops boxes with
   fewer lidar points.

   ```bash
   pai labels import <exchange.json> --package build/labelling/<name> --set <set> --split train
   ```

6. For a NuRec scene, label a sequence that covers the scene's time range. On the desktop, write the boxes into a copy
   of the scene's sequence ([D8](design/external-labelling.md#d8-labels-into-an-ncore-sequence-for-nurec)), and
   upload it:

   ```bash
   B=$(cat /etc/desktop-bucket)
   aws s3 cp s3://$B/datasets/labels/<set>/<sequence_id>/cuboids.json <set>.cuboids.json
   aws s3 sync s3://$B/datasets/<scene-folder>/ <scene>/
   ~/venvs/ncore/bin/python -I scripts/nurec_tracks.py labels --sequence <scene>/<seq>.json --observations <set>.cuboids.json --out <copy>
   aws s3 cp --recursive <copy>/ s3://$B/desktop/logs/<instance-id>/<folder>/
   ```

   On your computer, copy it into `datasets/` (`--delete` removes the target's other files), then start the NuRec run:

   ```bash
   B=<artifacts-bucket>
   aws s3 sync --delete s3://$B/desktop/logs/<instance-id>/<folder>/ s3://$B/datasets/<folder>/
   pai launch nurec --dataset-s3 s3://$B/datasets/<folder>/
   ```

## Review: FiftyOne on the desktop and overlay videos

FiftyOne shows the boxes on the lidar points and the camera images. It runs on the [GPU desktop](desktop.md), on
`127.0.0.1:5151` only.

> Do not copy a `pai-mcap` file of a PhysicalAI-AV clip to your computer. It is confidential.

| To | Run on the desktop |
|---|---|
| Install FiftyOne, once | `pai-install fiftyone` |
| Load an auto-label run, or a PhysicalAI-AV clip by its UUID | `pai-fiftyone load <autolabel-run-id>` |
| Load less of it | `CAMERAS=<camera> MAX_FRAMES=<n> pai-fiftyone load <autolabel-run-id>` |
| Open it | `pai-fiftyone app pai-autolabel-<autolabel-run-id>` |
| Write the same frames for Lichtblick or rerun | `pai-mcap <autolabel-run-id>`. First install the viewer: `pai-install lichtblick` or `pai-install rerun` |

### The `@pai-auto/review` plugin (`pai-fiftyone app`)

The plugin adds actions to FiftyOne. These three start a run, and ask for a confirmation on the desktop's screen
([desktop.md](desktop.md#fiftyone-review-actions-that-start-a-run)):

| Action | What it needs |
|---|---|
| **Search clips** | `AWS_PROFILE` set to your own credentials before `pai-fiftyone app`, because the desktop's role cannot start a search. To show the results: `[stages.search] enabled = true` and `[storage] data_lake_read = true` |
| **Render overlay videos** | `[tools.desktop] trigger = true` and `[stages.annotation] enabled = true` |
| **Generate variants** (`pai pipeline run --clips`, up to 20 clips) | `[tools.desktop] trigger = true` and `[stages.orchestration] enabled = true` |

### Review in CVAT and evaluation

CVAT is the labelling tool on the desktop. Install it once ([desktop.md](desktop.md#labelling-with-cvat)). Then, on the
desktop:

1. Start CVAT with `pai-cvat up`. Sign in as `pai-admin` at `http://localhost:8080` in Firefox. `pai-cvat password`
   copies the password.
2. Load the frames, and send them to CVAT:

   ```bash
   MAX_FRAMES=40 FRAME_STEP=5 pai-fiftyone load <run>
   pai-fiftyone review pai-autolabel-<run>
   ```

3. Correct the cuboids, and set each job to completed. Then load the corrections, with the run name that `review`
   printed:

   ```bash
   pai-fiftyone review-load pai-autolabel-<run> cvat_<…>
   ```

4. Evaluate the auto-labels. On a clip with its own cuboids, use `GT=ground_truth`.

   ```bash
   GT=reviewed IOU=0.5 pai-fiftyone evaluate pai-autolabel-<run>
   ```

   Check: `~/pai-fiftyone/eval/` holds the mAP (or `null`) and a report for each class.

A dataset goes to CVAT once. For a second review, load the run again under another name, with `NAME=<name>`.

To train on the review, write a [label set](#reviewed-labels---labels-s3). Give each dataset as `train` or `eval`:

```bash
pai-fiftyone labels-export road-review drive-a=train drive-b=eval
```

### `pai launch annotation`: overlay videos

This run draws the boxes into one mp4 for each camera, and into a `bev.mp4` that shows the scene from above.

1. Set `[stages.annotation] enabled = true` in `pai.toml`, then deploy:

   ```bash
   pai infra deploy PhysicalAiAutoBase PhysicalAiAutoAnnotation
   ```

2. Make the videos. For every camera, add `--cameras all`:

   ```bash
   pai launch annotation --autolabel-run <autolabel-run-id>
   ```

3. On the desktop, load the videos: `pai-fiftyone videos <annotation-run-id>`.
