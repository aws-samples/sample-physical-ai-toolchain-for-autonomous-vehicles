# Deploy and run

This guide takes you through the whole solution with one drive of the NVIDIA PhysicalAI-AV dataset: deploy, import the
drive, search it, create variants, rebuild it as a 3D scene, test a driving model in it and train on the failures. After
that, [step 11](#11-use-your-own-data) shows how to bring in your own data, and at which step to continue.

Start with the [Quick start](../README.md#quick-start), which installs the tools, deploys and runs one simulation. Then
continue here:

1. Turn on the import of public datasets ([step 1](#1-choose-the-parts-you-need)).
2. Deploy again ([step 3](#3-deploy)).
3. Go to [step 5](#5-import-an-nvidia-drive). Your tokens and the cache are ready.

A command that changes something prints its plan first. To start it, run the `start it:` line of the plan ([how it
works](../README.md#how-it-works)).

## 1. Choose the parts you need

If you have no `pai.toml` yet, copy the example:

```bash
cp pai.example.toml pai.toml
```

The example turns on most of what this guide uses, for example search. Turn on the import of public datasets yourself:

```toml
[stages.dataset-import]
enabled = true
```

The [components table](../README.md#toolchain-components) shows what each part does, and the
[settings reference](pai-toml-settings-reference.md) explains every setting. If you need only one or two parts, see
[Deploy only some parts](deployment-options.md#deploy-only-some-parts).

## 2. Create your tokens

The pipeline downloads models, datasets and container images from Hugging Face and NVIDIA. You need one token from each.

### Create a Hugging Face token

1. [Create an account](https://huggingface.co/join), or use the one of your organisation (recommended). We do not
   recommend a personal account, because the licences are accepted in its name.
2. Open the page of each model and dataset below, and accept its licence
   ([how it works](https://huggingface.co/docs/hub/models-gated#access-gated-models-as-a-user)). Whether one acceptance
   covers everyone who uses the token is a question for your legal team.

   | Accept the licence of | You need it for |
   |---|---|
   | NVIDIA Cosmos: [`Cosmos-Transfer2.5-2B`](https://huggingface.co/nvidia/Cosmos-Transfer2.5-2B), [`Cosmos-Predict2.5-2B`](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B), [`Cosmos-Guardrail1`](https://huggingface.co/nvidia/Cosmos-Guardrail1), [`Cosmos-Reason2-8B`](https://huggingface.co/nvidia/Cosmos-Reason2-8B) | Augmentation, curation, captions, NVIDIA Alpamayo |
   | NVIDIA PhysicalAI-AV: [`PhysicalAI-Autonomous-Vehicles`](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles), [`PhysicalAI-Autonomous-Vehicles-NCore`](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NCore), [`PhysicalAI-Autonomous-Vehicles-NuRec`](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec) | NVIDIA's drives and scenes, also in the Quick start |
   | Optional models: [`Cosmos-Predict2-0.6B-Text2Image`](https://huggingface.co/nvidia/Cosmos-Predict2-0.6B-Text2Image), [`omni-dreams-models`](https://huggingface.co/nvidia/omni-dreams-models) | `pai launch nurec-render`, `pai launch alpasim --renderer omnidreams` |

3. Open [Settings, Access Tokens](https://huggingface.co/settings/tokens), and create a token of the type **Read**
   ([guide](https://huggingface.co/docs/hub/security-tokens)). For a fine-grained token, turn on read access to public
   gated repositories.

### Create an NVIDIA NGC API key

1. [Sign in to NGC](https://ngc.nvidia.com/signin), or create an account there.
2. Open [Setup, API Keys](https://org.ngc.nvidia.com/setup/api-key), and generate a key with access to the NGC Catalog
   ([guide](https://docs.nvidia.com/ngc/latest/ngc-user-guide.html#generating-ngc-api-keys)).

The Harmonizer of NVIDIA Omniverse NuRec, NVIDIA AlpaGym, Cosmos Curator and Cosmos Dataset Search need it.

### Optional: models that you download yourself

Two optional parts use model files that no token gives access to. You download them once and upload them to your own
bucket:

| Part | Model | Where to get it | How to set it up |
|---|---|---|---|
| Anonymisation | Meta EgoBlur Gen2: one model for faces, one for licence plates | [Meta's EgoBlur page](https://www.projectaria.com/tools/egoblur/), after you enter an email address | [Set up the models](components.md#set-up-the-models) |
| Auto-labels | A CenterPoint checkpoint for OpenPCDet | Your own, or one from the [OpenPCDet model zoo](https://github.com/open-mmlab/OpenPCDet#model-zoo). Those are trained on nuScenes, whose [terms](https://www.nuscenes.org/terms-of-use) allow non-commercial use only | [Deploy and run](autolabel.md#deploy-and-run) |

Without these files, the rest of the pipeline works as usual.

## 3. Deploy

1. If you deployed before, see what would change. This command only reads:

   ```bash
   pai infra diff
   ```

2. Deploy everything that is turned on:

   ```bash
   pai infra deploy --all
   ```

   Check: `pai smoke` shows no FAIL.

The deployment costs [about $1–2 a day](cost-model.md#summary) while it exists, also when nothing runs. For a new
account or a second region, follow [fresh-account-setup.md](runbooks/fresh-account-setup.md), which has every check. To
change the deployment later, see [Change a deployment](deployment-options.md#change-a-deployment).

## 4. Store the tokens and fill the cache

1. Store both tokens. Run this in your own terminal, not through a coding agent. It asks for the values and stores them
   in AWS Secrets Manager:

   ```bash
   pai secrets set all
   ```

   Check: `HF licence accepted` for each repository. A run whose licence is missing stops before it costs anything.

2. Fill the cache. This downloads the models and builds the images once, so that later runs start faster:

   ```bash
   pai cache fill
   ```

   Check: `pai cache status` shows `SUCCEEDED`. Wait for this before the next step: until then, captions are not stored.

- `pai secrets set all --overwrite` replaces a stored value.
- With more than one region, `--regions` names the GPU regions and `--src-region` the data-lake region. Fill the cache
  once for each GPU region, with `--region`.
- `pai cache fill --fill nurec` (or `curator`, `scenario`) builds only that image.

## 5. Import an NVIDIA drive

A **drive** is one recording of a vehicle: here, 20 seconds with seven cameras and a lidar. Third-party licences apply,
[NVIDIA's dataset terms](../THIRD_PARTY_LICENSES.md#nvidia-dataset-terms) in particular.

1. Record where the data comes from and its licence. You do this once for each dataset. Copy the example records, and
   set `allowed_regions` in the copy to your region:

   ```bash
   cp containers/dataset_import/physicalai-av.records.example.yaml ../physicalai-av.records.yaml
   pai data catalog import ../physicalai-av.records.yaml
   ```

2. Import the drive. `--ncore` also stores it as NVIDIA NCore, the format that step 8 needs:

   ```bash
   pai data import physicalai-av --scenes 10eef229-32c8-4ef5-8a53-2e5e4b6675a0 --cameras all --ncore
   ```

   The import cuts the videos into short clips and writes captions for them. It also keeps the drive's road map.

3. Follow it with the `pai runs watch` command that the start prints. Then look at the drive:

   ```bash
   pai data status --drive physicalai-av-10eef229-32c8-4ef5-8a53-2e5e4b6675a0
   ```

   Check: `clips: every camera cut (clips.json)`.

The number in `--scenes` is the ID of the clip in the dataset. To import more clips, give more IDs, separated by commas.
The drive ID is `physicalai-av-` and the clip ID.

## 6. Find the scenes that matter

1. Add the new clips to the search index. Run this after each import or upload:

   ```bash
   pai search embed
   ```

2. Search in plain language:

   ```bash
   pai search query "traffic lights at night"
   ```

   Check: the command lists the best clips. `pai ui` shows them as video.

To search by an example clip, or to filter by camera, tag or vehicle, see [search-tools.md](search-tools.md).

## 7. Create variants

Change the weather, the light or the season of a clip, and keep the traffic as it was.

1. Copy the clips of the drive to the GPU side:

   ```bash
   pai data sync-clips --drive physicalai-av-10eef229-32c8-4ef5-8a53-2e5e4b6675a0
   ```

2. Choose a look. This lists the presets:

   ```bash
   pai launch presets transfer
   ```

3. Make a variant of one clip, here the second one of the front camera. The plan of command 1 shows the name of
   `<artifacts-bucket>` and the path of every clip:

   ```bash
   pai launch transfer --clips s3://<artifacts-bucket>/clips/source=physicalai-av/drive_id=physicalai-av-10eef229-32c8-4ef5-8a53-2e5e4b6675a0/window=4s/clip=000001/camera_front_wide_120fov.mp4 --preset real2real_rain
   ```

   Check: `pai ui` shows the variant next to the original, with its quality check.

To make variants of the best search results in one go, see
[Search, then generate](search-tools.md#search-then-generate).

## 8. Rebuild the drive as a 3D scene

A 3D scene lets a driving model take its own decisions: when it steers differently, the cameras show a different view.

1. Rebuild the scene from the NCore copy of step 5. `<import-run-id>` is the `RUN_ID=` that the import printed:

   ```bash
   pai launch nurec --dataset-s3 s3://<artifacts-bucket>/ncore/source=physicalai-av/drive_id=physicalai-av-10eef229-32c8-4ef5-8a53-2e5e4b6675a0/run_id=<import-run-id>/sequence/
   ```

   Check: the `pai runs watch` command that the start prints ends with `exit=0`.

2. See what you can do with the drive. This only reads. Its `map` line shows the `--scene-map` value for step 9:

   ```bash
   pai data readiness physicalai-av-10eef229-32c8-4ef5-8a53-2e5e4b6675a0
   ```

For other sensors and better quality, see [the NuRec workflow](components.md#nurec-workflow).

## 9. Test a driving model

The model drives through the scene in closed loop, and the simulator, NVIDIA AlpaSim, measures how well it does.

1. Run the test with the run ID of the scene and its map:

   ```bash
   pai launch alpasim --nurec-run <nurec-run-id> --scene-map <scene-map>
   ```

2. Watch the result. `pai ui` shows the video of the drive and its metrics, for example collisions and leaving the road:

   ```bash
   pai ui
   ```

Without `--driver`, the run uses VaVAM, a small model for research use only. Choose another one with `--driver`, for
example `--driver alpamayo1_5` for NVIDIA Alpamayo, or
[plug in your own model](nurec-alpasim-extras.md#6-custom-drivers-plugins). Each model has its own
[licence](../THIRD_PARTY_LICENSES.md#licence-notes-for-operators).

To test traffic that no drive recorded, [describe a scenario in words](scenario-builder.md). To test many scenes at
once, use a [scenario library](nurec-alpasim-extras.md#4-batch-runs-pai-launch-alpasim-batch).

## 10. Train on the failures

1. Collect the failures of a test:

   ```bash
   pai flywheel mine alpasim/<run-id>
   ```

2. Watch each failure in `pai ui`, and decide which ones are real. This decision is yours, not an agent's.

3. Train. NVIDIA AlpaGym trains Alpamayo on scenes that NVIDIA publishes, not on a scene that you rebuilt. For those,
   export the failures to your own trainer.

4. Test the trained model again on scenes that it has not seen, and approve it only if it is better.

[A first flywheel cycle](flywheel-ops.md#a-first-flywheel-cycle-on-nvidia-scenes) has every command of these four steps
on NVIDIA's scenes. Then start again at step 6: the failures tell you what to search for next.

When the steps work for you one by one, let [pipelines](orchestration.md) chain them.

## 11. Use your own data

You bring in your data here, and then go back to the steps above with your own `<drive-id>`. How far you can go depends
on what you have:

| You have | Continue at | You can do |
|---|---|---|
| [Camera videos](#camera-videos) | [Step 6](#6-find-the-scenes-that-matter) | Steps 6 and 7. A 3D scene also needs the position of the vehicle over time |
| [Recordings](#recordings) with cameras and odometry | [Step 6](#6-find-the-scenes-that-matter), and after the NCore conversion [step 9](#9-test-a-driving-model) | All steps |
| [Another public dataset](#another-public-dataset) | [Step 6](#6-find-the-scenes-that-matter) | All steps, for most datasets |

**Do your drives show people or licence plates?** Turn on
[anonymisation](pai-toml-settings-reference.md#parts-that-you-turn-on-yourself) and deploy it before you upload them.

### Camera videos

1. Upload a video (`.mp4`, `.mov` or `.m4v`). The upload prints the drive ID:

   ```bash
   pai data upload front.mp4 --camera front
   ```

2. The rest runs by itself: the pipeline checks the quality, blurs faces and plates if you turned that on, cuts the
   video into clips and writes captions. Follow it:

   ```bash
   pai data status --drive <drive-id>
   ```

   Check: `clips: every camera cut (clips.json)`.

Continue at [step 6](#6-find-the-scenes-that-matter).

By default, only the first windows of each drive get a caption. To caption more, change `[stages.captions] windows`, or
run `pai launch caption --drive <drive-id>`.

<a id="your-recording"></a>
### Recordings

A recording is a ROS bag or an MCAP file. It needs `[stages.recordings]`, which the example turns on.

1. Write a small file, `rig.yaml`, that says which topic is which sensor
   ([how to write it](design/multi-sensor-ingest.md#rig-file)). The first command lists the topics, the second checks
   your file:

   ```bash
   python3 -I containers/recording/recording.py probe --local-file <path>
   python3 -I containers/recording/recording_rig.py check rig.yaml <folder>
   ```

2. Upload the recording, and follow it:

   ```bash
   pai data upload <folder> --rig rig.yaml
   pai data status --drive <drive-id>
   ```

   Check: the verdict is `PASS`, and `clips: every camera cut (clips.json)`.

You can now do [step 6](#6-find-the-scenes-that-matter) and [step 7](#7-create-variants). For a 3D scene, do these steps
in place of step 8:

3. Ask what the drive can be used for. This names what is missing before you pay for a GPU:

   ```bash
   pai data readiness <drive-id>
   ```

4. Convert 20 seconds in which the vehicle moves to NCore. `--start-s` sets where they start:

   ```bash
   pai data ncore --drive <drive-id> --start-s <seconds>
   ```

5. Copy the result to the GPU side. It holds camera images and the places that you drove through, so you confirm the
   copy with `--allow-unredacted`:

   ```bash
   pai data ncore-export --drive <drive-id> --allow-unredacted
   ```

6. Rebuild the scene. The export prints the values for this command:

   ```bash
   pai launch nurec --dataset-s3 <DATASET_S3> --cameras <CAMERAS> --lidar <LIDAR>
   ```

Continue at [step 9](#9-test-a-driving-model). Without a road map, leave out `--scene-map`. For a complete study on your
own drives, with training, see [own-data-study.md](own-data-study.md).

### Another public dataset

[datasets.md](datasets.md) lists the datasets and their licences, for example nuScenes and Argoverse 2. The import works
as in [step 5](#5-import-an-nvidia-drive), with the name of the dataset:

```bash
pai data import <source> --limit 3 --ncore
```

Continue at [step 6](#6-find-the-scenes-that-matter). In steps 8 and 9, some datasets need
[another camera name](datasets.md#6-ncore-for-nurec).

## 12. Check the costs and clean up

See what is deployed and what is running:

```bash
pai status
```

GPU runs stop by themselves. The deployment goes on billing until you remove it: [teardown.md](teardown.md) removes
everything, or keeps your data. For prices, see [cost-model.md](cost-model.md).

## More options

- [Deployment options](deployment-options.md): deploy only some parts, change a deployment, use your own network or
  buckets.
- [Optional parts and commands](optional-parts.md): more stages, lineage, captions on a cluster, experiment tracking.
