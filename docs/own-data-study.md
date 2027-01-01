# A study on your own drives

This guide takes recordings of your own vehicle through a whole study: you rebuild your drives as 3D scenes, test a
driving model in them, train the model, and test it again. The training itself uses NVIDIA's scenes: in this
sample, NVIDIA AlpaGym takes only those.

The whole study has not run on AWS from end to end ([Tested on AWS](overview.md#tested-on-aws)). For the costs, see
[step 15](#15-time-and-cost). You review the failures and approve the versions yourself, not an agent.

## What you need

If this is your first run, go through [Deploy and run](deploy-and-run.md) with an NVIDIA drive first. Then:

1. In `pai.toml`, set `enabled = true` under `[stages.recordings]` and `[stages.orchestration]`. The example file has
   both. For a drive with a lidar, also set it under `[stages.autolabel]`. Deploy what you changed:

   ```bash
   pai infra deploy --all
   ```

2. Do the [Quick start](flywheel-ops.md#quick-start) of Flywheel Ops, and steps 1 and 2 of
   [Before the first cycle](flywheel-ops.md#before-the-first-cycle). They make `<dir>`, the folder for your study files.
   For the terms, see [Words used on this page](flywheel-ops.md#words-used-on-this-page).

## What a study can claim

A study gives development evidence for a driving stack, in simulation and in open loop. It does not certify an
automation level of SAE J3016, and it is not a safety case. Your organisation owns its safety case
([organisation rollout](organisation-rollout.md#licences-and-legal), [standards](design/safety-evidence.md#standards)).

Third-party licences apply, [NVIDIA's dataset terms](../THIRD_PARTY_LICENSES.md#nvidia-dataset-terms) in particular.

<a id="logs-that-the-sample-does-not-read"></a>
## Other log formats

The sample reads ROS 1 bags, ROS 2 bags and MCAP files of the `ros2` profile. If your logs have one of these formats,
skip this section.

For another format, write a converter to NVIDIA NCore. The `nurec-onboard` skill of
[NVIDIA Omniverse NuRec](https://github.com/NVIDIA/NuRec) and NCore's
[`ncore-data-conversion`](https://github.com/NVIDIA/ncore/blob/main/skills/ncore-data-conversion/SKILL.md) help you.

1. Blur faces and licence plates in your converter, because the anonymisation of this sample does not run on its output.
2. Copy the sequence into `datasets/` of the artifacts bucket
   ([your converter](nurec-alpasim-extras.md#22-an-ncore-sequence-from-a-converter-of-your-own)). `pai data erase` does
   not delete this copy: delete it by hand.
3. Continue at [step 3](#3-the-split), and give the sequence any drive ID in the split. In steps 4 and 5, build the
   scene from your folder: `--dataset-s3 s3://<artifacts-bucket>/datasets/<folder>/`.

## Before the drive: the rig

The rig file ([`rig.yaml`](design/multi-sensor-ingest.md#rig-file)) says which topic is which sensor. The study uses:

- **Cameras.** Use NVIDIA's Hyperion IDs. Every bundled driver renders `camera_front_wide_120fov`
  (`alpamayo2_edge_1cam` takes `--front-camera`). The four-camera driver `alpamayo1_5` also needs
  `camera_front_tele_30fov`, `camera_cross_left_120fov` and `camera_cross_right_120fov`.
- **The size of your vehicle.** Give `vehicle_bbox`. Without it, NVIDIA AlpaSim refuses the scene, unless you add the
  size to each launch ([the ego box](nurec-alpasim-extras.md#the-ego-box)).
- **Lidar.** Record raw point clouds with `point_time` and `deskewed: false`. Without such a lidar, the study
  measures no contacts.
- **Poses.** Give an odometry topic at 10 Hz or more, with no gap longer than 0.5 s. Without poses, a drive gives no
  scene for closed loop.
- **GNSS**, for a map from a supplier. Record a `NavSatFix` topic with its covariance. It places the map in your scene
  when the georeference fit of the NCore conversion passes.
- **One clock** for all sensors. A rolling-shutter camera states `readout_us` and `stamp`.

Check the rig:

```bash
python3 -I containers/recording/recording.py probe --local-file <dir>
python3 -I containers/recording/recording_rig.py check rig.yaml <dir>
```

## 1. Ingest

If you want to blur faces and licence plates, turn on and deploy
[anonymisation](components.md#face-and-licence-plate-anonymisation) before the first upload. A drive that you uploaded
earlier keeps its unblurred clips.

1. Record where the data comes from and its licence ([format](design/multi-sensor-ingest.md#catalogue-records)):

   ```bash
   pai data catalog import /abs/records.yaml
   ```

2. Upload the recording, and follow it with the drive ID that the upload prints:

   ```bash
   pai data upload /abs/<dir> --source <source> --rig /abs/rig.yaml
   pai data status --drive <drive-id>
   ```

   Check: the verdict is `PASS`.

## 2. Readiness, before GPU spend

See which steps of the study the drive supports, and what is missing for the others:

```bash
pai data readiness <drive-id>
```

After step 3, add `--split /abs/split.csv`.

## 3. The split

Decide which of your drives are for testing only. In `<dir>/split.csv`, replace the placeholder rows with your drives
and their scenes, in the format of [`own-split.example.csv`](../scripts/flywheel/own-split.example.csv). A drive has its
catalogue drive ID, and all of it goes in one set ([how many in each set](flywheel-ops.md#the-split)). The NVIDIA scenes
of step 12 go in the same file.

You know the scenes of a drive when you have built them, after step 4 or 5. Complete the `gold` rows before step 8,
because a later change of them needs another baseline.

## 4. NCore and the reconstruction

The NCore run holds the camera frames, poses and places of your drive, and without anonymisation the frames are
unblurred. So you confirm its export and the sample set of step 9 with `--allow-unredacted`. Both stay in the private
artifacts bucket.

1. Convert a window in which the vehicle moves, and follow it:

   ```bash
   pai data ncore --drive <drive-id> --start-s <s>
   pai data status --run <ncore-run-id>
   ```

2. When it succeeds, copy the result to the GPU side:

   ```bash
   pai data ncore-export --drive <drive-id> --run <ncore-run-id> --allow-unredacted
   pai runs watch --lake ncore-export/<export-run-id>
   ```

3. For a drive with a lidar, go to step 5. For a drive with cameras only, rebuild the scene:

   ```bash
   pai launch nurec --dataset-s3 s3://<artifacts-bucket>/ncore/source=<source>/drive_id=<drive-id>/run_id=<ncore-run-id>/sequence/ \
     --cameras <ids> --lidar none
   ```

## 5. Auto-label tracks

For a drive with a lidar, find the other road users first, and then build the scene with them. Without these tracks,
the study cannot measure collisions (`NO_ACTORS`).

1. Upload your auto-label checkpoint once ([deploy and run](autolabel.md#deploy-and-run)), then label the drive:

   ```bash
   pai launch autolabel --dataset-s3 s3://<artifacts-bucket>/ncore/source=<source>/drive_id=<drive-id>/run_id=<ncore-run-id>/sequence/ --lidar-id <lidar-id>
   ```

2. When it succeeds, build the scene:

   ```bash
   pai launch nurec --dataset-s3 s3://<artifacts-bucket>/ncore/source=<source>/drive_id=<drive-id>/run_id=<ncore-run-id>/sequence/ \
     --cameras <ids> --lidar <lidar-id> --autolabel-run autolabel/<autolabel-run-id>
   ```

## 6. Maps

A map is optional. Without one, the study cannot measure leaving the road or its lane (`NO_MAP`). To use a supplier's
OpenDRIVE map, fit it to the scene (`last.usdz` of the NuRec run) and check it:

```bash
pai map georef --scene-usdz last.usdz --supplier-map supplier.xodr --scene-map map.xodr
pai map check --scene-usdz last.usdz --scene-map map.xodr
```

Then copy it to `datasets/maps/<drive-id>/map.xodr` of the artifacts bucket
([map input](nurec-alpasim-extras.md#8-map-input-for-scenes-of-your-own)).

## 7. Libraries

1. Copy two [starter libraries](flywheel-ops.md#starter-libraries-for-scenes-from-your-drives): `<dir>/own-path.yaml`
   to test the simulator, and `<dir>/own-actors.yaml` to test the driving model, on scenes with tracks.
2. In each, set `split: split.csv`, and replace the placeholder scenes and limits. The [tiers](flywheel-ops.md#tiers)
   say how many scenarios you need.
3. In your Spec, set `library: own-path.yaml` on `simulator` and `library: own-actors.yaml` on `policy`.

To take scenes from the results of a search, print a draft, and copy its `runs:` into your library:

```bash
pai flywheel library new --search-run <search-run-id> --split <dir>/split.csv > <dir>/hits.yaml
```

## 8. The baseline

Run the library of the simulator:

```bash
pai pipeline library <dir>/own-path.yaml
```

If its gates pass, record the batch as evidence for the deployed simulator. The first command marks its version,
`<live-key>`, with `*`:

```bash
pai flywheel registry show simulator
pai flywheel registry approve simulator <live-key> --evidence alpasim-batch/<baseline-run-id>
```

## 9. Open loop

Optional: compare what NVIDIA Alpamayo 2 Edge plans with what your driver did, without a simulation.

1. Make a set of samples from the NCore run. `--t0` gives the moments to test, in seconds after the first pose of the
   window. Each is at least 2 s after the first pose and 6.4 s before the last:

   ```bash
   pai data samples --drive <drive-id> --run <ncore-run-id> --t0 <s>,<s> --name <name> --allow-unredacted
   pai runs watch --lake ncore-export/<run-id>
   ```

2. When it succeeds, copy the set. The start prints the value of `--samples`:

   ```bash
   pai data sync-samples --drive <drive-id> --run <ncore-run-id> --name <name>
   ```

3. Run the bench:

   ```bash
   pai launch alpamayo-bench --alpamayo-version 2edge --alpamayo-args <label> \
     --samples s3://<artifacts-bucket>/datasets/alpamayo2edge/samples/<name>/<sha256>/
   ```

## 10. Failures and review

1. Make `<dir>/train.yaml` from `own-path.yaml`, as in step 3 of the
   [first cycle](flywheel-ops.md#a-first-flywheel-cycle-on-nvidia-scenes), and run it:

   ```bash
   pai launch alpasim-batch <dir>/train.yaml
   ```

2. Collect its failures:

   ```bash
   pai flywheel mine alpasim-batch/<train-run-id>
   ```

3. Watch each failure in `pai ui`, and keep or drop its scene. The start prints the ID of your review,
   `<own-review-run-id>`:

   ```bash
   pai flywheel review flywheel-mine/<mine-run-id> --keep <scene> --drop <scene>:benign-trigger
   ```

## 11. Variants

Make variants of the failures that you kept, for example in other weather, with NVIDIA Cosmos
(`nvidia/Cosmos-Transfer2.5-2B`).

1. Start one job for each window with a kept failure. `pai launch presets transfer` lists the presets:

   ```bash
   pai flywheel generate --review flywheel-review/<own-review-run-id> --preset <preset>
   ```

   A kept scene without an event time needs a `video_s` label
   ([labels](flywheel-ops.md#a-first-flywheel-cycle-on-nvidia-scenes), step 4).

2. Copy the results of a job that succeeded, and rebuild one as a scene:

   ```bash
   pai data sync-ncore transfer/<transfer-run-id> --preset <preset>
   pai launch nurec --dataset-s3 s3://<artifacts-bucket>/datasets/ncore/<seq>-<preset>/<transfer-run-id>/
   ```

## 12. Train and judge

1. Train on NVIDIA's scenes: run steps 1 and 3 to 7 of the
   [first cycle](flywheel-ops.md#a-first-flywheel-cycle-on-nvidia-scenes). Give its train library a name of its own,
   because `train.yaml` holds your scenes. Keep these IDs for step 13: its review,
   `flywheel-review/<nvidia-review-run-id>`, the `<execution>` of the improve loop, and its training run,
   `alpagym/<alpagym-run-id>`.
2. Test the trained model on your scenes, next to its base model. In `<dir>/own-actors.yaml`, set `defaults.drivers` to
   `[alpamayo1_5, {driver: alpamayo1_5, alpagym_run: <alpagym-run-id>}]`, raise `version`, and run it. Your scenes
   need the four Alpamayo cameras.

   ```bash
   pai pipeline library <dir>/own-actors.yaml
   ```

3. Compare it with its base driver:

   ```bash
   pai flywheel bench compare alpasim-batch/<policy-run-id> --subject alpamayo1_5 --subject alpamayo1_5@alpagym:<alpagym-run-id>
   ```

## 13. Close the cycle

Record the runs of the study and their result. Close each execution once:

```bash
pai flywheel cycle close <execution> alpasim-batch/<policy-run-id> flywheel-review/<nvidia-review-run-id> flywheel-generate/<generate-run-id>
```

If the gates of `own-actors.yaml` pass, you can approve the trained model:

```bash
pai flywheel registry approve policy alpagym/<alpagym-run-id> --evidence alpasim-batch/<policy-run-id>
```

## 14. More drives

A drive that you add to `train` or `validation` keeps the baseline of step 8 valid. If you add one to `gold`, run step 8
again.

After any edit of the split file, `pai flywheel bench compare` calls an earlier batch `not comparable`. Then compare the
models within one batch, with two `--subject` values as in step 12.

## 15. Time and cost

One scene costs a NuRec run for each window, the AlpaSim launches, and the jobs that read the recording, convert it and
copy it. To see its hours:

```bash
pai runs lineage nurec/<run-id> --time
```

Multiply them by your region's prices ([the time of a run](cost-model.md#the-time-of-a-run-a-board-and-a-scene)).
