# NVIDIA Omniverse NuRec and NVIDIA AlpaSim options

This page lists the options of `pai launch nurec`, which builds 3D scenes, and of `pai launch alpasim`, which tests a
driving model in them. Find what you want to do in the tables, and read only that section. For the basic commands, see
[Deploy and run](deploy-and-run.md#8-rebuild-the-drive-as-a-3d-scene).

Build and improve a 3D scene:

| To | Use | Section |
|---|---|---|
| Start the background from a feed-forward model | `pai launch nurec --instant-nurec` | [1](#1-instantnurec-seeding-pai-launch-nurec---instant-nurec) |
| Make 3D assets of the cars and other objects in a scene | `pai launch nurec --harvest` | [2](#2-asset-harvester--usdz-repackaging-pai-launch-nurec---harvest) |
| Add the other road users to a scene from your lidar | `pai launch nurec --autolabel-run` | [17](#17-auto-label-tracks-in-a-scene-from-your-drives-pai-launch-nurec---autolabel-run) |
| Render the scene as another vehicle sees it | `pai launch nurec-render` | [12](#12-rendering-for-a-target-rig-pai-launch-nurec-render) |
| Turn your recording into another street, then drive it | `pai launch transfer`, then `nurec` | [13](#13-an-augmented-scene-of-your-own-in-alpasim) |
| Use logs that the sample cannot read | Your own NVIDIA NCore converter | [22](#22-an-ncore-sequence-from-your-own-converter) |

On by default: [Spot resume](#10-spot-resume), [aux reuse](#11-aux-reuse-across-runs), a
[flat ground](#15-a-ground-mesh-for-camera-only-scenes-from-your-drives-pai-launch-alpasim---ground) for a scene without
one, and the [quality check](#16-reconstruction-quality-nurec-validation) of a scene.

Change one simulation:

| To | Use | Section |
|---|---|---|
| Choose the scene | `--nurec-run`, `--scene-usdz` | [5](#5-scene-sync-how-nurec-output-reaches-alpasim) |
| Test your own driving model, or another NVIDIA Alpamayo | `--driver`, `--driver-plugin` | [6](#6-custom-drivers-plugins) |
| Add a road map, or set where the drive starts | `--scene-map`, `--start-offset-us` | [8](#8-map-input-for-nurec-scenes) |
| Let the other road users react | `--traffic` | [9](#9-reactive-traffic-pai-launch-alpasim---traffic) |
| Script the other road users | `--openscenario` | [openscenario.md](openscenario.md) |
| Swap or remove objects | `--scene-edit` | [alpasim-scene-edit.md](alpasim-scene-edit.md) |
| Improve the camera images | `--harmonizer` | [3](#3-harmonized-frames-pai-launch-alpasim---harmonizer) |
| Render with a world model in place of NuRec | `--renderer omnidreams`, `--renderer sim-auto` | [21](#21-a-world-model-renderer-pai-launch-alpasim---renderer-omnidreams), [23](#23-a-second-world-model-renderer-pai-launch-alpasim---renderer-sim-auto) |
| See why Alpamayo drives as it does | `--reasoning-overlay` | [7](#7-reasoning-overlay-video-pai-launch-alpasim---reasoning-overlay) |
| Simulate the time that a planner needs | `--planner-delay-ms` | [14](#14-planner-latency-pai-launch-alpasim---planner-delay-ms) |
| Compare the simulator with the recording | `--ego logged` | [Log-to-sim consistency](#log-to-sim-consistency) |
| Tag a run with requirement IDs | `--requirement` | [Requirement traceability](#requirement-traceability) |

Test many scenes, train, or connect your own tools:

| To | Use | Section |
|---|---|---|
| Test many scenes and drivers from one file | `pai launch alpasim-batch` | [4](#4-batch-runs-pai-launch-alpasim-batch) |
| Decide if a new version is good enough | A scenario library with gates | [Scenario libraries](#scenario-libraries-splits-and-gates) |
| Collect failures to train on | `pai flywheel mine` | [Failure mining](#failure-mining-and-library-skeletons) |
| Keep what the driver saw and did, for your own trainer | `--keep-steps` | [18](#18-the-steps-of-a-rollout-pai-launch-alpasim---keep-steps) |
| Step a simulation from your own trainer | `pai launch alpasim-env` | [20](#20-the-environment-api-for-your-own-trainer-pai-launch-alpasim-env) |
| Send rendered frames to your own simulator | `pai launch nurec-serve` | [19](#19-the-nurec-render-service-pai-launch-nurec-serve) |
| Train on the recordings of another simulator | `pai launch cosmos3-transfer` | [24](#24-world-models-in-the-loop-transfer-before-training) |

The words on this page:

- An **NVIDIA scene** is a `clipgt-…` scene of NVIDIA's AlpaSim suites.
- A **scene from your drives** is a NuRec scene of data that you recorded or imported, not of NVIDIA PhysicalAI-AV data.
- **Operator credentials** are your own AWS credentials, not those of a GPU run or the desktop.

Most options run only on EC2, the default. With `--backend batch`, the plan refuses an option that AWS Batch cannot run.
For the billing guards, see [limits.md](limits.md#gpu-runners-pai-launch-stage).

## 1. InstantNuRec seeding (`pai launch nurec --instant-nurec`)

The InstantNuRec model makes a first version of the background, and the training of NuRec starts from it
([NVIDIA's guide](https://docs.nvidia.com/nurec/nurec/reconstruct-av-scene.html)). It needs lidar and a GPU with 30 GB
of memory or more. `--instant-nurec-model` picks the checkpoint (default `pa-front`). If this step fails, the training
goes on without it, and `instant_nurec.log` has the reason.

InstantNuRec finds moving vehicles by auto-labels only. Do not use it on a sequence with other labels, such as an
imported nuScenes or Argoverse 2 drive: moving vehicles can stay in the background.

## 2. Asset Harvester + USDZ repackaging (`pai launch nurec --harvest`)

After the training, Asset Harvester makes a 3D asset of each object in `harvest/assets/` of the run folder, and NuRec
packs them into a second copy of the scene, `repackaged/repackaged.usdz`
([NVIDIA's guide](https://docs.nvidia.com/nurec/nurec/use-ah-assets.html)). You can then
[swap or remove objects](alpasim-scene-edit.md).

- To limit the number of objects for a test, add `--harvest-max-samples <n>`.
- To limit the time, add `--harvest-timeout <minutes>m`. The billing guard grows by the same time.
- To drive in this copy, give its S3 URI to `--scene-usdz`, or `nurec:<run-id>:repackaged` in a batch file.

### Harvest objects of a finished scene

This does not train the scene again.

1. List the objects that a camera sees, each with its track ID. The first command takes a `nurec-render` run and a time
   in its video, here 6.6 s. The second takes the scene of a `nurec` run:

   ```bash
   pai runs tracks nurec-render/<run-id> --camera camera_front_wide_120fov --at 6.6
   pai runs tracks nurec/<run-id> --camera camera_front_wide_120fov
   ```

   Check: the last line is the harvest command for up to five tracks with a `whole` view.

2. Harvest the tracks that you want:

   ```bash
   pai launch nurec --harvest --nurec-run <run-id> --harvest-tracks 2,328
   ```

3. Before you use an asset, look at `3d_lifted.mp4` in `harvest/assets/<class>/<track>/`.

## 3. Harmonized frames (`pai launch alpasim --harmonizer`)

`--harmonizer` turns on NuRec's [Harmonizer](https://docs.nvidia.com/nurec/nurec/harmonizer.html), which improves the
rendered frames of a simulation. Each run downloads the checkpoint from Hugging Face (NVIDIA Open Model License). For
harmonized frames to train on, use [`pai launch nurec-render`](#12-rendering-for-a-target-rig-pai-launch-nurec-render).

## 4. Batch runs (`pai launch alpasim-batch`)

One YAML or CSV file on your computer names the scenes and the drivers. `pai launch alpasim-batch` starts one simulation
for each combination, each on its own instance, and collects the results.

Third-party licences apply, [NVIDIA's dataset terms](../THIRD_PARTY_LICENSES.md#nvidia-dataset-terms) in particular.
The batch also writes its results to the git-ignored `build/alpasim-batch/` of your checkout. Never copy them into
tracked files.

1. Copy [the example file](../scripts/alpasim_batch.example.yaml), and put in your scenes and drivers.
2. Print the plan, which lists every launch:

   ```bash
   pai launch alpasim-batch <batch>.yaml
   ```

| To | Do |
|---|---|
| Run three launches at a time | `--parallel 3`. The first launch runs alone. The others start when it succeeds with readable metrics |
| The same, without the wait for the first launch | `--parallel 3 --no-canary` |
| Go on after a failed launch, without `--parallel` | `--continue-on-error`. Otherwise the batch stops there |
| Decode the camera images on the CPU | `--cpu-decode`, for the built-in Alpamayo drivers, when the plan recommends it. Compare only batches with the same decode |
| Run a [scenario library](#scenario-libraries-splits-and-gates) in AWS, without your computer | `pai pipeline library <library>.yaml` ([orchestration.md](orchestration.md#the-scenario-library-batch)) |
| Find the cost | The cost tag `RunLabel` with the value `alpasim-batch:<run-id>` |

The statistics group by driver name, so put two versions of one driver in two batches.

### Comfort against the log (the batch's own measures)

The batch compares the comfort of each drive with that of the recorded path. No gate reads these measures. Both commands
need a batch of a [scenario library](#scenario-libraries-splits-and-gates):

```bash
pai runs show alpasim-batch/<run-id> --own
pai flywheel bench compare alpasim-batch/<run-a> alpasim-batch/<run-b>
```

On PhysicalAI-AV and NVIDIA scenes, the CLI prints only counts, and `pai ui` shows the values.

### Why launches failed

Print the counts by cause, then the cause of each launch that did not end OK:

```bash
pai runs show alpasim-batch/<run-id>
pai runs show alpasim-batch/<run-id> --causes
```

`scene_invalid` and `map_or_route` come from the scene's data, so the launch fails again. Fix the scene, or take it
out of the library.

### Rerun only the launches that did not end OK

`--reuse` keeps each launch of an earlier batch that ended OK, and runs only the others. The library file must be the
same. Plan it from your computer or on Step Functions:

```bash
pai launch alpasim-batch my_library.yaml --reuse alpasim-batch/<run-id>
pai pipeline library my_library.yaml --reuse alpasim-batch/<run-id>
```

- To also run the launches that failed on the scene's data, add `--include-deterministic`.
- Do not give the reused batch as `--baseline`.

### Scenario libraries, splits and gates

A **scenario library** is a batch file with a `library:` block. It names a versioned set of scenarios, and gates that
say which results pass ([design](design/safety-evidence.md)). Start from
[the example](../scripts/alpasim_library.example.yaml), which explains each field, and print the plan:

```bash
pai launch alpasim-batch scripts/alpasim_library.example.yaml
```

- Pin each scene with `uuid:` or `sha256:`, because a scene ID alone takes the newest version of the scene.
- To test trained weights, name them on the driver entry (`alpagym_run:`). A library ignores the options `--alpagym-run`
  and `--driver-ckpt-s3`.
- A gate on the map metrics needs a map, else it says `NO_MAP`. A gate on collisions needs another road user, else it
  says `NO_ACTORS` ([starter libraries](flywheel-ops.md#starter-libraries-for-scenes-from-your-drives)).

**Keep training and test drives apart.** A split file ([example](../scripts/alpasim_split.example.csv)) puts each drive
into `train`, `validation` or `gold`. The batch, `pai launch alpagym --scene-split <split.csv>` and
`pai pipeline improve --scene-split <split.csv>` then refuse a scene of another set.

**Compare with a baseline.** A `gate_policy:` block in the library compares a batch with an earlier batch of the same
file. Write it before the baseline runs. To run both on one GPU type, give one type in `types:` of `defaults:`.

| To | Run |
|---|---|
| Plan a batch against a baseline | `pai launch alpasim-batch my_library.yaml --baseline <batch-run-id>` |
| Take the approved batch as the baseline | `pai launch alpasim-batch my_library.yaml --baseline approved` |
| Also check the baseline, and that each launch can start | `pai launch alpasim-batch my_library.yaml --baseline <batch-run-id> --dry-run` |
| Compute the gates again, on your computer | `pai launch alpasim-batch my_library.yaml --report build/alpasim-batch/<UTC>` |
| Compute the comparison again, on your computer | `pai launch alpasim-batch my_library.yaml --report <candidate-dir> --baseline <baseline-dir>` |

A metric with fewer than 10 pairs gives `INSUFFICIENT_EVIDENCE`. For an event that can also happen by chance, use
`stat: rate_delta` with a margin.

### Failure mining and library skeletons

1. Collect the failures of a batch. The start prints the `flywheel-mine/<run-id>`:

   ```bash
   pai flywheel mine alpasim-batch/<run-id>
   ```

2. Keep or drop each failure, with a reason for a drop:

   ```bash
   pai flywheel review flywheel-mine/<run-id> --keep <scene> --drop <scene>:benign-trigger
   ```

3. Write a library with the scenes of one held-out set. Then set its rollouts and gates yourself:

   ```bash
   pai flywheel library new --mine-run flywheel-mine/<run-id> --split <split.csv> > <library>.yaml
   ```

To train on the scenes that you kept, use `pai pipeline improve --mine-run flywheel-mine/<run-id>`
([orchestration](orchestration.md#the-improve-loop)).

### Requirement traceability

`--requirement` tags a run with up to 16 requirement IDs. In a library, `requirements:` tags each scenario:

```bash
pai launch alpasim --nurec-run <run-id> --driver alpamayo1_5 --requirement REQ-AEB-001,REQ-LKA-002
```

The IDs go into the EC2 user data, `run.json` and the lineage graph, so use IDs that are not confidential. `run.json`
also records `--wiz-extra`, so never put a secret in it.

### Log-to-sim consistency

To see how far you can trust the simulator, keep the vehicle on the recorded path and score the plans of the driver
against what really happened next. The first command does this on rendered frames. The second does it on rendered and on
recorded frames:

```bash
pai launch alpasim --ego logged --nurec-run <run-id> --driver alpamayo1_5
pai launch alpasim --ego logged --renderer recorded --nurec-run <run-id> --driver alpamayo1_5
```

`--renderer recorded` needs the driver `alpamayo1` or an `alpamayo1_5*` driver, `--traffic replay`, and the original
scene of a NuRec run.

In a library, an item with `consistency: true`, a `nurec:<run-id>` scene and its own `drivers:` runs the second command.
It writes the `gap` in metres and its `noise` floor to `consistency.csv`. No gate reads them.

## 5. Scene sync (how NuRec output reaches AlpaSim)

| To drive | Give |
|---|---|
| The scene of a NuRec run | `--nurec-run <run-id>` |
| Any other scene file, for example one with harvested assets | `--scene-usdz` with a USDZ under `s3://<artifacts-bucket>/runs/` |
| An NVIDIA scene | `--scene-ids clipgt-<uuid>` |

The drivers `alpamayo1` and `alpamayo1_5*` need frames of at least 576x320. For a smaller camera, use `--driver vavam`
or `--driver alpamayo2_edge_1cam`.

## 6. Custom drivers (plugins)

| To test | Use |
|---|---|
| Your own driving model | `--driver-plugin`: [write the plugin](#contract-for-plugin-authors), then [upload and run it](#operator-upload-and-run) |
| A built-in driver with your fine-tuned checkpoint | `--driver-ckpt-s3 s3://<artifacts-bucket>/datasets/<prefix>/` |
| Alpamayo 2 Edge, also fine-tuned | [`--driver alpamayo2_edge`](#alpamayo-2-edge) |
| Alpamayo that you exported for NVIDIA TensorRT Edge-LLM | [Exported Alpamayo](#exported-alpamayo) |
| Alpamayo 2 Edge for Robotics, for research or evaluation only | [`--driver a2e_robotics_1cam`](#alpamayo-2-edge-for-robotics-research-or-evaluation-only) |

A plugin is a Python wheel for the plugin system of [AlpaSim](https://github.com/NVlabs/alpasim). These options name it:

| Option | Value |
|---|---|
| `--driver-plugin`, `--driver-plugin-sha256` | The wheel under `s3://<artifacts-bucket>/models/alpasim/<plugin>/`, and its sha256 |
| `--driver <name>` | The name of the plugin's `driver/<name>.yaml` |
| `--driver-weights`, `--driver-data` | An object or a prefix under the same folder, with `-sha256` for an object |
| `--driver-plugin-requirements-sha256` | Installs `<wheel stem>.requirements.txt` from next to the wheel |

A batch item takes the same values, such as `driver_plugin:`. If a run fails, see
[runbooks/alpasim-plugin-failures.md](runbooks/alpasim-plugin-failures.md).

### Contract for plugin authors

Follow AlpaSim's `docs/PLUGIN_SYSTEM.md` at the pin for the entry points and the model class, and these rules:

- **Wheel.** CPython 3.12, Linux x86_64, glibc 2.35 or older, and one top-level package named as the distribution.
  No `.pth`, `.data/` or scripts. The licence is in `License-Expression`.
- **Driver config.** `driver/<DRIVER>.yaml` sets `model.model_type`. `defaults:` lists only `_self_` and the plugin's
  other `driver/` files. A `# @package _global_` file sets only `runtime.*` and `eval.*`. Interpolations use only
  `${driver.…}`, `${runtime.…}`, `${eval.…}` and `${wizard.log_level}`. No model or file takes a name of AlpaSim's
  own (`src/wizard/configs/`).
- **Inputs.** The weights and data arrive in `PAI_DRIVER_WEIGHTS_DIR` and `PAI_DRIVER_DATA_DIR`. The driver gets no
  token, AWS credentials or other secrets. Do not rely on network access.
- **Dependencies.** The runner installs the wheel with `--no-deps`. Vendor the rest, or ship
  `<wheel stem>.requirements.txt` from `uv pip compile --generate-hashes`, with at most 200 binary wheels. The runner
  refuses another version of a package that the venv has.
- **Runtime.** The driver has 900 s to start, and its own GPU on a host with two or more.
- **Post-eval hooks.** Up to 8. After a completed run with `--nurec-run` or `--scene-usdz`, each hook runs once in a
  sandbox with no network. Exit 0 means scored, and 3 nothing to score. The runner uploads the `--out` file as
  `aggregate/<name>.json`.

  ```bash
  python -I -m <package>.<module> --log-dir /mnt/log --scene /mnt/scene/scene.usdz --out /mnt/out/<name>.json
  ```

### Operator: upload and run

You upload the wheel, the weights and the data once, then name them in each launch. Only operator credentials can write
to `models/alpasim/`.

Give each version its own file name, because an overwritten wheel does not match its sha256. The bucket deletes replaced
versions after `artifacts_noncurrent_days` (default 90) under `[storage.lifecycle]` in `pai.toml`.

1. Print the sha256 of each file (`shasum -a 256` on macOS), then upload the files with checksums:

   ```bash
   export AWS_REGION=<gpu-region> AWS_DEFAULT_REGION=<gpu-region>
   B=$(bash bin/lib/contract.sh get artifacts bucket)
   W=dist/my_driver-1.0.0-py3-none-any.whl
   sha256sum "$W" bank.zip
   aws s3api put-object --bucket "$B" --key "models/alpasim/my-driver/$(basename "$W")" --body "$W" --checksum-algorithm SHA256
   aws s3 cp ckpt/ "s3://$B/models/alpasim/my-driver/weights/v1/" --recursive
   aws s3api put-object --bucket "$B" --key "models/alpasim/my-driver/data/<data-sha256>/bank.zip" --body bank.zip --checksum-algorithm SHA256
   ```

2. Launch it:

   ```bash
   pai launch alpasim --driver-plugin "s3://$B/models/alpasim/my-driver/$(basename "$W")" --driver-plugin-sha256 <wheel-sha256> \
     --driver my_driver --driver-weights "s3://$B/models/alpasim/my-driver/weights/v1/" \
     --driver-data "s3://$B/models/alpasim/my-driver/data/<data-sha256>/bank.zip" --driver-data-sha256 <data-sha256> \
     --scene-ids <scene-id>
   ```

   Check: the plan names the wheel and its sha256.

### Exported Alpamayo

`pai launch alpamayo-export … --write-plugin` exports Alpamayo (`nvidia/Alpamayo-R1-10B`) for TensorRT Edge-LLM,
and writes a plugin that drives with the export ([design](design/alpamayo-export.md)).

1. Read `accuracy/summary.json` of the export. It is confidential, so do not copy it out of the artifacts bucket.
2. Copy the export to where AlpaSim reads it, with operator credentials:

   ```bash
   pai data promote-export <run-id>
   ```

3. Run the `pai launch alpasim` line that the start prints, with `--scene-ids`.

### Alpamayo 2 Edge

The model is `nvidia/Alpamayo2-Edge` ([design](design/alpamayo2-edge.md)).

| To drive | Use |
|---|---|
| On six cameras | `--driver alpamayo2_edge` |
| On the front wide camera only | `--driver alpamayo2_edge_1cam` |
| On a front camera with another name | `--driver alpamayo2_edge_1cam --front-camera <camera>` |
| With the checkpoint that a `2edgesft` run trained | Add `--a2e-checkpoint-run <run-id>` |

To measure the model without a simulation, see the [open-loop bench](components.md#alpamayo-2-edge).

### Alpamayo 2 Edge for Robotics (research or evaluation only)

The weights of Alpamayo 2 Edge for Robotics are under the NVIDIA OneWay Noncommercial License. Use the driver and its
outputs for research or evaluation only ([Licences](#licences)).

`--driver a2e_robotics_1cam` drives the model (`nvidia/Alpamayo2-Edge-Robotics`) to a goal that you give in words, up to
160 characters. With `--a2er-mode offroad`, it drives to a point on the route, without an instruction:

```bash
pai launch alpasim --driver a2e_robotics_1cam --a2er-instruction "<instruction>" --nurec-run <nurec-run-id>
```

## 7. Reasoning overlay video (`pai launch alpasim --reasoning-overlay`)

`--reasoning-overlay` adds a second video, `…_reasoning_overlay.mp4`. It shows the reasoning text of an Alpamayo
driver, with the past and the predicted path.

<a id="8-map-input-for-scenes-of-your-own"></a>

## 8. Map input for NuRec scenes

Without a map, a simulation on a NuRec scene follows the recorded route and has no off-road or wrong-lane metrics.
`--scene-map` adds an OpenDRIVE map of the same drive. NVIDIA scenes have their own map.

AlpaSim scores only what the scene holds:

- **Off-road and wrong lane** need a map.
- **Collisions** need other road users with tracks. For a drive without labels, add
  [auto-label tracks](#17-auto-label-tracks-in-a-scene-from-your-drives-pai-launch-nurec---autolabel-run).
- AlpaSim stops the scoring 4 m off the recorded path.

`pai ui` and the gates of a [scenario library](#scenario-libraries-splits-and-gates) give a check without evidence as
not scored, never as a pass.

| You have | Do |
|---|---|
| A drive that `pai data import` brought in with its map | [Use the imported map](#use-an-imported-map) |
| Your own OpenDRIVE map in the frame of the scene | [Check and use a map](#check-and-use-a-map) |
| A map from a supplier | [Move it into the frame of the scene](#supplier-maps) |
| No map | [Make one along the recorded path](#make-a-map-along-the-recorded-path) |

Open a scene of PhysicalAI-AV data only [on the desktop](#work-on-a-map-on-the-desktop).

### Check and use a map

1. Check the map against the scene. It must follow [the map contract](#the-map-contract):

   ```bash
   pai map check --scene-usdz last.usdz --scene-map map.xodr
   ```

2. Upload it with operator credentials:

   ```bash
   aws s3 cp map.xodr s3://<artifacts-bucket>/datasets/maps/<drive>/map.xodr
   ```

3. Plan a run. In a batch file, give the URI as `map:`.

   ```bash
   pai launch alpasim --nurec-run <run-id> --scene-map s3://<artifacts-bucket>/datasets/maps/<drive>/map.xodr
   ```

### Use an imported map

Print the check that the import made. Use the map only when this check passes:

```bash
aws s3 cp s3://<artifacts-bucket>/maps/source=<src>/drive_id=<drive>/run_id=<run>/map_check.json -
pai launch alpasim --nurec-run <run-id> --scene-map s3://<artifacts-bucket>/maps/source=<src>/drive_id=<drive>/run_id=<run>/map.xodr
```

### Make a map along the recorded path

`pai map from-path` writes a map with one lane along the path that the vehicle drove. The lane is 4 m wide, or as wide
as `--width` says. The map stands in for a surveyed one:

```bash
pai map from-path --scene-usdz last.usdz --scene-map map.xodr --start-offset-us <us>
```

### Choose where the drive starts

`--start-offset-us` sets the start, in µs after the first pose of the recording:

| Launch | Default start | Earliest start |
|---|---|---|
| The time of the scene starts at 0 | 0.6 s | One control step (0.1 to 0.5 s, by driver and renderer) |
| The same, with `--traffic catk` | 1 s | 1 s |
| `--ego logged` with an `alpamayo1*` or `alpamayo2` driver | 2 s | 1.4 s (0.8 s for `alpamayo1_5_1cam`) |
| Any other scene | 0, or one exposure time of the camera | — |

### Work on a map on the desktop

The desktop has the scenes in `/mnt/runs/`. Never put operator credentials on the desktop.

1. Make the map there, and drive on it. `SCENE_MAP` takes a local `.xodr`, or one under `datasets/` or `runs/`:

   ```bash
   SCENE_MAP=<map> START_OFFSET_US=<us> alpasim-drive --nurec-run <run-id>
   ```

2. Upload the map with the desktop's own role:

   ```bash
   aws s3 cp map.xodr s3://$BUCKET/desktop/logs/<instance-id>/maps/<drive>/map.xodr
   ```

3. On your computer, copy it to where a run reads it, with operator credentials:

   ```bash
   aws s3 cp s3://<artifacts-bucket>/desktop/logs/<instance-id>/maps/<drive>/map.xodr s3://<artifacts-bucket>/datasets/maps/<drive>/map.xodr
   ```

### Supplier maps

Before the first use of a supplier's HD map, check with your legal team that its licence allows the map that
`pai map georef` derives and its use in simulation. Keep both maps in `datasets/`.

`pai map georef` moves a supplier's OpenDRIVE map (tmerc or UTM) into the frame of a scene from your drives, and checks
the result. The map and the positions of the drive must use the same geodetic datum, because the command converts none:

```bash
pai map georef --scene-usdz last.usdz --supplier-map supplier.xodr --scene-map map.xodr
```

### The map contract

`pai map check` replays these rules of AlpaSim at its pin ([pinned-dependencies.md](pinned-dependencies.md#alpasim)):

- **Format.** OpenDRIVE XML in UTF-8, without a DTD, with `<line>` and `<arc>` geometry only.
- **Frame.** The world frame of the USDZ (`T_rig_worlds` in `rig_trajectories.json`), in scene metres, with no
  `<geoReference>`.
- **Coverage.** Lanes at the rig height from the rollout start to the end of the recording. Without 80 m of
  successors beyond the end, the check warns.
- **Lanes.** Right lanes (negative IDs) run along s. Widths come from `<width>`, and successors from lane links.
- **Route.** Each recorded pose takes a lane within 4 m and 22.5° of heading. For `ROUTE_SNAP`, cut the lane link that
  loops back.
- A map that you trace from a PhysicalAI-AV scene is derived data. Keep it in the artifacts bucket.

## 9. Reactive traffic (`pai launch alpasim --traffic`)

| To | Use |
|---|---|
| Replay the recorded paths of the other road users | `--traffic replay`, the default |
| Keep their paths, but let vehicles and riders brake | `--traffic track_idm` |
| Predict their paths with the CATK model | `--traffic catk`. A NuRec scene then needs a map |

The CATK weights have their own licence terms. Use `--traffic catk` beyond evaluation only when your legal team
confirms that the terms allow it ([licence record](../THIRD_PARTY_LICENSES.md)).

```bash
pai launch alpasim --driver alpamayo1_5 --scene-ids clipgt-<uuid> --traffic catk
```

A batch item takes `traffic:`. To script the other road users yourself, see [openscenario.md](openscenario.md).

## 10. Spot resume

When AWS takes back a Spot instance, the next attempt of `pai launch nurec` continues from the last saved state
([design](design/spot-resume.md)).

| To | Do |
|---|---|
| Also save the training checkpoint | `--resume-ckpt` |
| Start each attempt from the beginning | `--no-resume` |
| Continue when no attempt is left | `pai launch nurec <the same parameters> --resume-from <run-id>` |

A run that does not succeed keeps its saved state, in `resume/` of the run folder, until you delete it.

## 11. Aux reuse across runs

Before the training, NuRec makes helper data from the images, such as segmentation masks (the aux data). A run does not
make them again when it finds them, in this order:

1. From an earlier attempt of the same run ([Spot resume](#10-spot-resume)).
2. In the `--aux-s3` prefix ([runbook](runbooks/nurec-retry-aux-s3.md)). A prefix without aux files fails the run.
3. From another run with the same input, `--cameras`, `--lidar`, `--aux-args` and `--autolabel-run`.

To make the aux data again, give `--no-aux-reuse` and `--no-resume`, without `--aux-s3`.

## 12. Rendering for a target rig (`pai launch nurec-render`)

`pai launch nurec-render` makes the camera frames of a NuRec scene as the cameras of another vehicle see it. The
[Harmonizer](https://github.com/NVIDIA/harmonizer) then improves the frames, and NVIDIA Cosmos Guardrail
checks them.

1. For the Harmonizer, store the NGC key, and accept the licences of `nvidia/Cosmos-Predict2-0.6B-Text2Image` and
   `nvidia/Cosmos-Guardrail1` ([tokens](deploy-and-run.md#2-create-your-tokens)). Without them, the run keeps only the
   raw frames.
2. Plan a render. The first command takes the cameras of the scene. The second takes those of an NVIDIA rig JSON with
   `ftheta` cameras:

   ```bash
   pai launch nurec-render --nurec-run <nurec-run-id>
   pai launch nurec-render --scene-usdz s3://<artifacts-bucket>/runs/stage=nurec/dt=<dt>/run_id=<nurec-run-id>/output/<nre-run>/artifacts/last.usdz --rig-json s3://<artifacts-bucket>/datasets/rigs/<rig>.json
   ```

3. Take training frames only from `harmonized/<camera>/`, and only when `harmonize.json` passes the camera.

`--harmonize 0` renders without the Harmonizer. For the cost, see [cost-model.md](cost-model.md#per-run).

Without the shared cache, each run downloads about 14 GB of weights. If you set `read_only = true` under
`[tools.cache]`, fill the cache first, and wait until the fill ends:

```bash
pai cache fill --fill models --models harmonizer,cosmos_predict2_t2i,cosmos_guardrail1
```

<a id="13-an-augmented-scene-of-your-own-in-alpasim"></a>

## 13. An augmented scene from your drives in AlpaSim

NVIDIA Cosmos (`nvidia/Cosmos-Transfer2.5-2B`) turns your recording into another street. NuRec then rebuilds that street
as a 3D scene, and AlpaSim drives in it.

1. Convert one camera of an NCore sequence under `datasets/`, at most 20 s:

   ```bash
   pai launch transfer --input ncore --ncore-s3 s3://<artifacts-bucket>/datasets/<sequence-folder>/ --ncore-camera <camera> \
     --ncore-start-s <s> --ncore-seconds 20 --prompt-text '<street prompt>' --ncore-out
   ```

   Check: each `checks.json` says PASS.

2. Copy the sequences that passed into `datasets/ncore/`, with operator credentials. The command prints the folder and
   the start shift:

   ```bash
   pai data sync-ncore transfer/<run>
   ```

3. Rebuild the scene:

   ```bash
   pai launch nurec --dataset-s3 s3://<artifacts-bucket>/datasets/ncore/<seq>-<preset>/<run>/
   ```

   Check: a [NuRec render](#12-rendering-for-a-target-rig-pai-launch-nurec-render) still shows the obstacles.

4. Drive in it. `<µs>` is your start on the source scene minus the printed shift. For another camera, use
   `--driver alpamayo2_edge_1cam --front-camera <camera>`:

   ```bash
   pai launch alpasim --driver alpamayo1_5_1cam --nurec-run <run-id> --start-offset-us <µs> --harmonizer
   ```

### The ego box

The ego box is the size and place of your vehicle. AlpaSim refuses a scene without one
(`INVALID_SCENE … no vehicle config`). Your recordings declare it in `rig.yaml`, and some imports have one
([datasets](datasets.md#6-ncore-for-nurec)). Otherwise, add this text to `--wiz-extra` or to `alpasim-drive`. `<x>` is
the centroid x of the box minus half its length.

```text
++runtime.simulation_config.vehicle={aabb_x_m:<length>,aabb_y_m:<width>,aabb_z_m:<height>,aabb_x_offset_m:<x>}
```

<a id="14-planner-latency-pai-launch-alpasim-planner-delay-ms"></a>

## 14. Planner latency (`pai launch alpasim --planner-delay-ms`)

A real planner needs time. `--planner-delay-ms <ms>` (0 to 9999, default 0) lets the vehicle follow each plan only that
long after the step that made it. A batch item sets it in µs, with
`wiz_extra: runtime.simulation_config.planner_delay_us=<µs>`. A scenario library and a world-model renderer take no
delay.

<a id="15-a-ground-mesh-for-camera-only-scenes-from-your-drives-pai-launch-alpasim-ground"></a>

## 15. A ground mesh for camera-only scenes from your drives (`pai launch alpasim --ground`)

AlpaSim needs a ground to drive on, and a scene from cameras alone has none. `--ground auto`, the default, adds a flat
plane under the path of the vehicle. The plane has no slopes or kerbs. `--ground none` adds nothing.

To use a real ground mesh:

1. Write a binary little-endian PLY triangle mesh in the world frame of the rig poses, with `float x y z` and a
   `uchar int vertex_indices` face list.
2. Put it into a copy of the USDZ, here `scene.usdz`, then upload and run it:

   ```bash
   python3 -c "
   import sys; sys.path.insert(0, 'scripts')
   from scene_edit_usdz import rewrite_usdz
   rewrite_usdz('scene.usdz', {'mesh_ground.ply': open('ground.ply', 'rb').read()})"
   aws s3 cp scene.usdz s3://<artifacts-bucket>/runs/own/<name>/scene.usdz
   pai launch alpasim --scene-usdz s3://<artifacts-bucket>/runs/own/<name>/scene.usdz
   ```

## 16. Reconstruction quality (NuRec validation)

Each training run of `pai launch nurec` ends with
[NuRec's validation step](https://docs.nvidia.com/nurec/nurec/run-validation.html). It compares the scene with frames
that the training saw. The result is advice only: no gate reads its `quality.json`.

Read the values only on the desktop or in `pai ui`. To compare two runs frame by frame:

```bash
pai flywheel bench compare nurec/<run-a> nurec/<run-b> --subject <subject-a> --subject <subject-b>
```

## 17. Auto-label tracks in a scene from your drives (`pai launch nurec --autolabel-run`)

The [lidar auto-labeller](autolabel.md) finds the road users in your drive, and `--autolabel-run` puts them into the
scene. The tracks keep the terms of your checkpoint ([licence and limits](autolabel.md#licence-and-limits)).

1. Label the drive, and wait until the run succeeds:

   ```bash
   pai launch autolabel --dataset-s3 s3://<artifacts-bucket>/ncore/source=<source>/drive_id=<drive-id>/run_id=<ncore-run>/sequence/ --lidar-id <lidar>
   ```

2. Build the scene from the same sequence:

   ```bash
   pai launch nurec --dataset-s3 s3://<artifacts-bucket>/ncore/source=<source>/drive_id=<drive-id>/run_id=<ncore-run>/sequence/ \
     --autolabel-run autolabel/<autolabel-run>
   ```

   Check: the plan counts the tracks of each class.

## 18. The steps of a rollout (`pai launch alpasim --keep-steps`)

`--keep-steps` keeps what the driver saw and did at each step, for example to train on it
([design](design/byo-models.md#d2-the-steps-of-a-rollout-come-from-alpasims-own-log)). The frames of a run can be
gigabytes, and they stay as long as the run folder. Plan one launch or a batch:

```bash
pai launch alpasim --nurec-run <run-id> --keep-steps
pai launch alpasim-batch <batch>.yaml --keep-steps
```

Each rollout gets the folder `steps/<clipgt_id>/<rollout_id>/` with `steps.jsonl`, `ego.jsonl`, `logged.jsonl`,
`calibration.json` and `frames/<camera>/`. When you read it:

- Use only the steps with `warmup: false`.
- When `egomotion_error_model` in `calibration.json` is true, do not pair `ego.jsonl` with `logged.jsonl`.

A run whose steps are not stored 10 minutes before its billing guard keeps none. To give the steps to a trainer, see
[a trainer of your own](flywheel-ops.md#a-trainer-of-your-own).

## 19. The NuRec render service (`pai launch nurec-serve`)

`pai launch nurec-serve` renders camera frames of up to four scenes for a simulator or ROS stack of your own. Your
client calls AlpaSim's `SensorsimService`
([design](design/byo-models.md#d15-the-render-service-is-alpasims-sensor-simulation-service-on-loopback-only)).

- The frames leave the AWS account, so the service takes only scenes from your drives.
- The instance bills until no client is connected for `--idle-minutes`, until `--hours` end, or until its billing guard
  (`[stages.nurec-serve] guard_min` in `pai.toml`).
- While it runs, `pai launch alpasim` and `pai launch alpagym` on direct EC2 do not start. `--force` starts them.

1. Start the service. For several scenes, give `--nurec-runs <run-id>,<run-id>`.

   ```bash
   pai launch nurec-serve --nurec-run nurec/<run-id> --idle-minutes 30
   ```

2. Wait until `pai runs logs nurec-serve/<run-id>` says `serving …`.
3. On the computer of your client, open the connection. It uses your IAM credentials and the Session Manager plugin.
   The renderer is then on `127.0.0.1:50051`.

   ```bash
   pai runs forward nurec-serve/<run-id>
   ```

4. Render one camera with the example client. It needs a local clone of AlpaSim at the pinned commit
   (`pai pins show ALPASIM_REF`):

   ```bash
   python3 -m venv .venv-serve
   .venv-serve/bin/pip install --require-hashes -r scripts/nurec_serve/requirements.txt
   .venv-serve/bin/python scripts/nurec_serve/client_example.py --alpasim <alpasim-clone> --out <folder> --scene <scene-id>
   ```

   Check: `<folder>/<camera>/` has one PNG for each frame. For a scene after the first, add its `--scene-url` from
   `serve.json`.

In your own client, keep the gRPC channel open between requests, because the idle stop counts connections.

## 20. The environment API for your own trainer (`pai launch alpasim-env`)

`pai launch alpasim-env` runs AlpaSim without a driver. Your own reinforcement learning trainer sends the plans and gets
the frames, through an HTTP JSON API
([design](design/byo-models.md#d10-the-environment-api-is-an-external-alpasim-driver)).

- The frames leave the AWS account, so it takes only scenes from your drives.
- The instance bills until no request comes for `--idle-minutes` (default 30), or until the last of `--max-episodes`
  (default 1000) ends. It also stops 20 minutes before its billing guard (`[stages.alpasim-env] guard_min` in
  `pai.toml`).

Give 1 to 16 scenes with the same cameras, separated by commas:

```bash
pai launch alpasim-env --nurec-runs <nurec-run-id>
```

### Port forward

When the log of the run says `READY`, open the connection with your IAM credentials. The API is then on port 18765 of
your computer:

```bash
pai runs forward alpasim-env/<run-id>
```

### The client

Copy `scripts/alpasim_env/client.py` into your trainer, and give it the local port, `Env(18765)`. The text at its top
shows the training loop.

### Reset and step

- `info()` gives the `start_us` and `min_start_us` of each scene, in µs after the first pose. If `start_us` is `null`,
  leave it out of the reset.
- A plan holds up to 256 poses. The `quaternion` of a pose is `[w, x, y, z]`.
- Send one request at a time. A second one gets the error 409.

### Reward

Without a reward file, `reward` is `null`, and you compute your own from `metrics`.

To let AlpaSim compute it, give `--reward-file s3://<artifacts-bucket>/datasets/<terms>.yaml` with
`--reward-file-sha256`. The reward comes at the end of the episode: the sum of `scale` × the aggregated metric of each
term. The run refuses a `distance_to_gt` term.

<a id="21-a-world-model-renderer-pai-launch-alpasim-renderer-omnidreams"></a>

## 21. A world-model renderer (`pai launch alpasim --renderer omnidreams`)

The NVIDIA OmniDreams world model makes the image of the front wide camera in place of NuRec. Cosmos Guardrail checks
the prompts and the frames ([design](design/generative-simulation.md)). Use NuRec, not a world
model, for validation scores.

1. Accept the licences of these models and datasets with the
   [Hugging Face account of the pipeline](deploy-and-run.md#2-create-your-tokens):

   | Licence | You need it for |
   |---|---|
   | `nvidia/omni-dreams-models`, `nvidia/Cosmos-Guardrail1` | Each run |
   | `nvidia/PhysicalAI-Autonomous-Vehicles-NuRec` | NVIDIA scenes |
   | `nvidia/Cosmos-Reason2-8B` | `--driver alpamayo1_5_1cam` |

   Check: with the account's read token as `HF_TOKEN`, `pai preflight` shows PASS for each licence.

2. Plan a run with the default driver and scene. The default driver, `vavam`, is for research only
   ([licence notes](../THIRD_PARTY_LICENSES.md#licence-notes-for-operators)).

   ```bash
   pai launch alpasim --renderer omnidreams
   ```

What it takes:

- **Drivers:** `vavam`, `alpamayo1_5_1cam`, `alpamayo2_edge_1cam`, or [your own plugin](#your-own-driver-plugin).
- **Scenes:** NVIDIA scenes of `public_2601_video_model` and `public_2604`,
  [scenes from your drives](#scenes-from-your-drives), and
  [scenarios from words](scenario-builder.md#route-b-in-alpasim) with `--transfer-auto-run <run-id>`.
- **GPU:** if you choose the type yourself, two GPUs of 80 GB or more. One of 90 GB or more is enough, except for
  `alpamayo1_5_1cam`.

### The prompt of a world-model renderer

The prompt says what the world should look like. To change it for every run, edit the one line in
[omnidreams.txt](../scripts/alpasim_prompts/omnidreams.txt) or
[sim-auto.txt](../scripts/alpasim_prompts/sim-auto.txt), then run `pai infra deploy PhysicalAiAutoBase`.

To change it for one run, give the text in `--wiz-extra`. Put it in double quotes inside the single quotes, without `"`,
`${` or `;`:

```bash
pai launch alpasim --renderer omnidreams --wiz-extra 'runtime.renderer.video_model_config.text_prompt_positive="<text>"'
```

### Scenes from your drives

Give a map, because without one the world model does not know where the road and the lanes are:

```bash
pai launch alpasim --renderer omnidreams --nurec-run <run-id> \
  --scene-map s3://<artifacts-bucket>/datasets/maps/<drive>/map.xodr --start-offset-us <us>
```

### Your own driver plugin

A [driver plugin](#6-custom-drivers-plugins) runs with OmniDreams when its driver config asks only for
`camera_front_wide_120fov`. Its `context_length` and `subsample_factor` must fit the 8-frame chunks of the
renderer. Add `--renderer omnidreams` to the [launch of the plugin](#operator-upload-and-run).

<a id="22-an-ncore-sequence-from-a-converter-of-your-own"></a>

## 22. An NCore sequence from your own converter

The sample reads ROS and MCAP recordings that a rig file describes
([which logs](own-data-study.md#logs-that-the-sample-does-not-read)). For other logs, write a converter to NVIDIA NCore:

1. Write the converter, with the [NCore conventions](https://nvidia.github.io/ncore/data/conventions.html). NCore's
   [`ncore-data-conversion`](https://github.com/NVIDIA/ncore/blob/main/skills/ncore-data-conversion/SKILL.md) skill
   helps, and `scripts/ncore_write.py` is an example.
2. Copy the sequence into its own folder under `datasets/`, with operator credentials.
   **`--delete` deletes each object in that folder that is not in your local folder.**

   ```bash
   aws s3 sync --delete /abs/<sequence-dir>/ s3://<artifacts-bucket>/datasets/<folder>/
   ```

3. Build the scene:

   ```bash
   pai launch nurec --dataset-s3 s3://<artifacts-bucket>/datasets/<folder>/ --cameras <ids> --lidar <lidar-id>
   ```

The sequence needs:

- **Folder.** One meta `<name>.json` and its `<name>.ncore4*.zarr.itar` stores, with `<name>` of `[A-Za-z0-9_-]`.
- **Sensors.** IDs of `[A-Za-z0-9_]` in `component_stores[].components`. For the AlpaSim drivers, use the Hyperion
  camera IDs ([the rig](own-data-study.md#before-the-drive-the-rig)).
- **Cuboids.** Your annotations, or an empty list. For
  [`--autolabel-run`](#17-auto-label-tracks-in-a-scene-from-your-drives-pai-launch-nurec---autolabel-run),
  leave it empty and set `sequence_timestamp_interval_us`.
- **Ego box.** `generic_meta_data["vehicle-bbox"]`, or the text of [the ego box](#the-ego-box).
- **Window.** About 20 s, the length that NuRec's presets fit.

<a id="23-a-second-world-model-renderer-pai-launch-alpasim-renderer-sim-auto"></a>

## 23. A second world-model renderer (`pai launch alpasim --renderer sim-auto`)

Cosmos 3 (`nvidia/Cosmos3-Nano-Sim-Auto`) makes the image of the front wide camera in place of NuRec, with the Cosmos
guardrail ([design](design/generative-simulation.md)). It takes the drivers, scenes and options of
[OmniDreams](#21-a-world-model-renderer-pai-launch-alpasim---renderer-omnidreams), except a driver plugin.

1. Accept the licences of `nvidia/Cosmos-Guardrail1`, for NVIDIA scenes
   `nvidia/PhysicalAI-Autonomous-Vehicles-NuRec`, and for `--driver alpamayo1_5_1cam` `nvidia/Cosmos-Reason2-8B`, with
   the Hugging Face account of the pipeline. Without the licence of `nvidia/Cosmos-Guardrail1`, the check before the
   start stops the launch, before anything bills.
2. Plan a run with the default scene, or with a scene from your drives:

   ```bash
   pai launch alpasim --renderer sim-auto
   pai launch alpasim --renderer sim-auto --nurec-run <run-id> --front-camera <camera> \
     --scene-map s3://<artifacts-bucket>/datasets/maps/<drive>/map.xodr --start-offset-us <us>
   ```

   Without a map, the run draws one lane along the recorded path in its place. The off-road and wrong-lane metrics then
   measure against that lane, not a road.

**Cost.** If no G7e capacity is free, the run takes a `p5.48xlarge` or another type with eight GPUs. These cost much
more an hour ([cost-model.md](cost-model.md#per-run)) and use the P-family quota
([gpu-quota-blocked.md](runbooks/gpu-quota-blocked.md)). To stay on G7e, give only `g7e` types in `--types`.

## 24. World models in the loop, `transfer` before training

Sections 21 and 23 render with a world model during the simulation. You can also convert clips before you train on them:
see [an augmented scene](#13-an-augmented-scene-of-your-own-in-alpasim) and
[Cosmos 3 transfer](components.md#cosmos-3-transfer).

### Recordings of an outside simulator

Before you train on a simulator recording, its converted frames or its recipe data, check with your legal team that
the terms of the simulator and of its assets allow it.

Cosmos 3 (`nvidia/Cosmos3-Nano`) makes a recording of your simulator look like a real street. You then train Alpamayo 2
Edge on it.

Before you start:

- Set `enabled = true` under `[stages.recordings]` and `[stages.cosmos3]`, and deploy.
- Set the recording times in your simulator. The training needs at least 24 h between a validation and a train
  recording.
- The export of step 1 holds unblurred frames and the places of the drive. Keep it in the artifacts bucket.

1. Bring in the recording, a ROS 2 or MCAP file with the front camera, the odometry poses and a
   [`rig.yaml`](design/multi-sensor-ingest.md#rig-file). Between these parts, wait until `pai data status`
   shows PASS:

   1. Record the simulator as a source, with the licence of its assets.
   2. Upload the recording with `--source <source>`.
   3. Convert one window to NCore, and export it with `--allow-unredacted`
      ([Recordings](deploy-and-run.md#recordings)).

2. Convert the camera with Cosmos 3:

   ```bash
   pai launch cosmos3-transfer --input ncore --ncore-s3 s3://<artifacts-bucket>/ncore/source=<source>/drive_id=<drive>/run_id=<ncore-run>/sequence/ \
     --ncore-camera <camera> --ncore-seconds 20 --preset sim2real --ncore-out
   ```

   Check: the frames keep the road users, lanes and signs.

3. Copy the sequences that passed. Then write the training data of each printed sequence, with one `--name` for all
   recordings. For a camera other than `camera_front_wide_120fov`, add `--front-camera <camera>`.

   ```bash
   pai data sync-ncore cosmos3/<run-id>
   pai data samples --sequence-s3 <sequence-uri> --format recipe --name <name> --allow-unredacted
   ```

   Check: each recording has its `recipe.json`.

4. Train ([design](design/alpamayo2-edge.md)). `--recipe-val-day` names the UTC day of the validation recordings. The
   run bills an instance with eight GPUs, unless you add `--alpamayo-gpus 1` or `--alpamayo-gpus 4`.

   ```bash
   pai launch alpamayo-bench --alpamayo-version 2edgesft --alpamayo-args '<tag> <steps>' --recipe <name> \
     --recipe-val-day <YYYY-MM-DD>
   ```

Then measure the trained model with `pai launch alpamayo-bench --alpamayo-version 2edge --checkpoint-run <run-id>`, or
drive it with [`--a2e-checkpoint-run <run-id>`](#alpamayo-2-edge).

## Checks after deployment

Treat the first run of each option as a test, and check its `Check:` lines. On PhysicalAI-AV data, read keys, counts and
states only, never a value. `alpasim.log` has a line `harmonizer: enabled` with `--harmonizer`, and a line
`planner delay:` with `--planner-delay-ms`.

## Licences

For the licence of each component, see the [licence notes](../THIRD_PARTY_LICENSES.md#licence-notes-for-operators).
Also:

- Never tag or push the NuRec images that `pai cache fill --fill nurec` builds to another registry, account or region.
- The OmniDreams weights (NVIDIA Open Model License) are "not intended for deployment in a vehicle". For the guardrail
  terms of the OmniDreams licence, ask your legal team.
- A custom driver's code and weights keep the licences of their author. `run.json` records the wheel's licence as
  `driver_plugin_license`.
