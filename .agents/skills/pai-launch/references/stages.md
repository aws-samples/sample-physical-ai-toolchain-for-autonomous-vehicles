# Per-stage notes for `pai launch`

What each stage needs beyond its `--help`. Flags, formats and rules: `pai launch <stage> --help` (the CLI is the
reference). Every command below is a plan; the operator runs the `start it:` line it prints. A `<run-id>` below can
also be `<stage>/<run-id>` or the run's `RUN_URI=` (a ULID run): the CLI sends the run ID and refuses an ID that is
not a ULID.

## World models in the loop, `transfer` before training

- **Frames inside a closed loop:** AlpaSim's world-model renderers, `pai launch alpasim --renderer sim-auto`
  (Cosmos 3, `Cosmos3-Nano-Sim-Auto`) or `--renderer omnidreams` (OmniDreams), on NVIDIA scenes, scenes
  from your drives or the front-wide view of a route b scenario (`--transfer-auto-run`). An outside simulator gets
  frames of your scenes at each step from `pai launch nurec-serve` (NuRec).
- **Recordings before training** (your drives, or the recordings of an outside simulator): `pai launch transfer`
  (Cosmos, `nvidia/Cosmos-Transfer2.5-2B`) or `pai launch cosmos3-transfer` (Cosmos 3, `nvidia/Cosmos3-Nano`). Cosmos 3
  in `cosmos3-auto` (`Cosmos3-Nano-Transfer-Auto`) takes the World Scenario Map (WSM) controls of an NVIDIA
  PhysicalAI-AV clip or of a route b scenario only. The `transfer` run converts whole clips offline: never plan it
  per step of a loop.
- **A simulator recording as SFT data:** `pai data upload` with its `rig.yaml` (a camera ID of a lower-case letter,
  then lower-case letters, digits and `_`: `NCORE_CAMERA` of `stages.py`), `pai data ncore`, `pai data ncore-export`,
  `pai launch cosmos3-transfer --input ncore --ncore-s3 … --preset sim2real --ncore-out`,
  `pai data sync-ncore cosmos3/<run-id>`, `pai data samples --format recipe`, then
  `pai launch alpamayo-bench --alpamayo-version 2edgesft --alpamayo-args '<tag> <steps>' --recipe <name>` (a first
  run is a short trial; without `<steps>` it is the recipe's full training). Tell the owner what the sample does not
  check (the converted frames' road users and realism, the simulator's poses, a better model):
  `docs/nurec-alpasim-extras.md#24-world-models-in-the-loop-transfer-before-training` (§24), design D46 of
  `docs/design/generative-simulation.md`.

## transfer (Cosmos, single view)

- **Input:** exactly one of `--clips <key>` (repeat), `--clip-id <clip-uuid>`,
  `--ncore-s3 s3://<artifacts-bucket>/datasets/…/` or `--scenario-run <preview-run>`; the NCore inputs need
  `--input ncore`. `--ncore-camera` names a camera of the sequence (`NCORE_CAMERA` of `stages.py`); the default is a
  PhysicalAI-AV camera, so an Argoverse 2 sequence needs `--ncore-camera ring_front_center` (or another `ring_…` or
  `stereo_…` ID). A LiDAR depth control (`--ncore-control lidar|both`) renders the sequence's only LiDAR; an
  `--ncore-s3` sequence with several (Argoverse 2: `up_lidar`, `down_lidar`) needs `--ncore-lidar <id>`, and the plan
  refuses it without one, or a sequence with no LiDAR. Clips are read from the artifacts bucket: copy a drive first
  with `pai data sync-clips --drive <drive>` (plan; operator `--yes`; `pai-ingest`), unless
  `[storage] data_lake_read = true` is deployed (not for `--model cosmos3`: the cosmos3-transfer note below).
- **Scene of a clip:** a 4 s clip of the data lake (`clips/source=…/clip=<NNNNNN>/<camera>.mp4`) runs as the scene of
  `--clips-seconds` around it (4 to 20, 10 by default): the clip and the clips of the same camera next to it, inside
  the drive, at 16 fps. A clip whose window is `--clips-seconds` or longer (`--clips-seconds 4` on a 4 s clip, a
  20 s clip of `pai data import --window 20`) runs as it is, and so do other keys. The plan prints a `scene` line for
  each `--clips` key (its part of the drive, its clips, or why it runs as it is); `run.json` has `clips_seconds` and
  `clips_window`. A clip without its sidecar (`<camera>.json`), or a sidecar next to it that is there and does not
  read, stops the run before the GPU setup. The guard adds
  10 min per sample for each chunk past 10 s (20 s: 20 min). Not with `--input ncore` (`--ncore-seconds`),
  `--scenario-run` or `--model cosmos3`.
- **`--scenario-run`:** a preview run of the scenario builder. Read its verdict first with `pai scenario show
  <run>` (the `pai-scenario` skill). Its front video is the one clip; `--scenario-control both` (default) adds its
  depth and class-colour renders to the preset's controls, `preview` uses them alone, `preset` not at all. The prompt
  is the scenario's description and look unless `--prompt-text`; say that the look was requested, not measured. EC2
  only (`docs/scenario-builder.md#transfer-of-a-preview`).
- **Presets:** `--preset real2real_rain,real2real_night` (comma-separated names from `pai launch presets transfer`;
  the plan refuses any other name); `--prompt-text` replaces the preset prompt and turns the attribute check off. `real2real_low_edge` (low edge weight,
  seg computed from the source) runs on Cosmos (`--model transfer2.5`) only, not with `--model cosmos3`.
- **A preset of your own:** `--preset-file /<path>/<name>.json` (repeat it; with `--preset` or alone). The file name
  is the preset name (`a-z`, `0-9`, `_`), never one of `--preset`, of `scripts/transfer_presets/` or of a deployed
  preset; no blank in the path. The plan refuses a file that is no valid preset and prints, after the launcher's dry
  run, `preset-file <name>  sha256 <hex>  <path>` and the spec that the runner builds from it (with `--guidance`,
  `--seed`, `--num-steps`, `--prompt-text` and the input's control videos). Show the owner that spec and sha256 before
  the hand-over. The start puts each file into `presets/<name>.json` of the run's folder; the runner takes it only with
  that sha256. Not with `--model cosmos3`, `--clips-prefix`, `pai launch transfer-mv` or `pai pipeline run`, and from
  the operator's computer only: the start puts the files with the operator's credentials (the desktop's role writes
  no run folder; its `pai-run` offers no `--preset-file`). `pai ui` offers no relaunch of such a run: plan the same
  command again (`docs/components.md`, Your preset files).
- **Quality gate** (on by default): each sample gets a `verdict` (`accept`, `reject`, `degraded`) in
  `summary.json`; rejects move to `rejected/<preset>/`. A broken view (noise, black, frozen) is always rejected;
  the rest warns until thresholds are set. An enforced check without a result fails the run (gate `failed`). Use
  samples with `verdict: "accept"`, never `ok` alone. `--no-quality-gate` skips it
  (`docs/components.md#stage-5-quality-gate`).
- **Variant checks** (advisory): each sample's `odd` (the preset's intended ODD against the observed one, `match`)
  and, with `--keep-classes car,pedestrian` (up to 4 words: the tag schema's critical objects and `car`; not with
  `--no-quality-gate`, `--backend batch` or `--model cosmos3`), `objects` and `lost_object`
  (`docs/design/video-quality-gate.md` D14). How a Flywheel cycle counts variants from them:
  [pai-flywheel](../../pai-flywheel/SKILL.md#cycle-records-and-exports).
- **`--ncore-out`:** writes each passing output back into an NCore sequence, only from an NCORE_S3 sequence of your
  own data (`--input ncore --ncore-s3 …`); outputs derived from a PhysicalAI-AV `--clip-id` stay in `runs/`. Then
  `pai data sync-ncore transfer/<run> [--preset P]` (plan; operator `--yes`; `pai-ingest`) copies the PASS
  sequences into `datasets/ncore/`, and `pai launch nurec --dataset-s3 … --cameras <camera> --lidar none` reconstructs
  one
  (`docs/nurec-alpasim-extras.md#13-an-augmented-scene-of-your-own-in-alpasim`). The frame rate is forced to
  `transfer`'s 16 fps: a slower camera or one with dropped frames keeps one generated frame for each recorded frame,
  at its exposure times, and drops the repeats. Tell the owner, with the plan's `frame rate:` line and the run log's
  `ncore out: … frame rate:` line (the counts).
- **Fan-out:** `--clips-prefix clips/source=<s>/drive_id=<drive>/window=4s/` runs every `.mp4` there on direct EC2,
  one instance per group (`bin/transfer-fanout.sh`; knobs `--max-parallel`, `--clips-per-instance`, `--max-clips`,
  `--stagger-sec`, `--out-dir`). The plan shows the groups and the first group's dry run. Refused with `--clips`,
  `--input ncore`, `--backend batch`, `--orch sfn` or `--no-wait`. On Batch instead: `pai pipeline run --clips …`
  (`pai-pipeline`).
- **Resume:** a Spot reclaim continues from the finished samples; `transfer` takes no `--resume-from`.

## transfer-mv (multiview, 8 GPUs, ec2)

One NCore clip (`--clip-id` or `--ncore-s3`), the seven cameras together, 3 chunks (8.5 s from `--ncore-start-s`)
by default: `--mv-chunks 1-4` (29 frames at 10 fps, 28 for each further chunk; each chunk adds about 30 min per preset
to the guard). Its LiDAR depth control (`--mv-control lidar`, the default) takes `--ncore-lidar <id>` as single view
does. The quality gate checks each view: one broken view rejects the whole sample. The run fails before the upload
unless it loaded the pinned multiview checkpoint (`COSMOS_TRANSFER25_MV_*`). WSM controls from a `cosmos3-wsm` run go
in with `--mv-control s3 --mv-control-s3 s3://<artifacts-bucket>/<that run's folder>/controls/wsm3/` (its
`RUN_URI=`).

## nurec, nurec-render (Omniverse NuRec)

- **nurec:**
  - **Input.** `--clip-id <clip-uuid>` (PhysicalAI-AV) or `--dataset-s3 s3://<artifacts-bucket>/datasets/<scene>/`
    (an NCore sequence of your drive; the `pai data ncore-export` copy of your recording is
    `s3://<artifacts-bucket>/ncore/…/run_id=<run>/sequence/`). A clip newer than the pinned NCore dataset commit needs
    `--hf-dataset-rev <commit>` with `--clip-id` (the plan refuses a clip that the revision does not have).
    `--instant-nurec` (a lidar recipe only: refused with `--lidar none`): `docs/nurec-alpasim-extras.md` §1.
  - **Training.** Writes `output/…/last.usdz` in its run folder for AlpaSim. Without `--epochs` it trains the
    recipe's 1 epoch of 30,000 steps; a training that ends below the step count of its settings is
    `INCOMPLETE: training reached step <r> of <e>` (`train_steps_state` in `pai runs show nurec/<run-id>`). A NuRec
    run records its quality state (`recon_quality`: NVIDIA's validation, advisory, the fit on the logged views); its
    values are in `quality.json` of its run folder and, on your own data, on the board of its reconstruction suite
    (`pai flywheel bench show|compare`); on a PhysicalAI-AV clip no CLI read prints them (the owner reads them in
    `pai ui` or on the desktop). Give the owner the state, never read `quality.json` into the conversation
    (`docs/nurec-alpasim-extras.md` §16).
  - **Harvest.** `--harvest` (`docs/nurec-alpasim-extras.md` §2) takes objects of a finished scene:
    `pai runs tracks <run> --camera <cam> [--at S]` names the tracks in view, then
    `pai launch nurec --harvest --nurec-run <run-id> --harvest-tracks <id,…>` harvests them with no training (it takes
    no input, training or resume option; EC2 only). Run `pai runs tracks` only on scenes of the owner's drives. A
    scene from PhysicalAI-AV (`--clip-id`) is confidential: the owner checks it on the desktop (`pai-desktop-tools`).
  - **Resume.** The phases of a nurec run resume after a Spot reclaim; after the attempts are used up,
    `--resume-from <run-id>` with the same values.
  - **Cameras and lidar.** Without `--cameras`, a sequence of your drive trains on the cameras of its meta JSON (6 at
    most: the six cameras of `alpamayo2_edge` first when it has them); a camera it lacks stops the run early. A
    sequence with more than 6 cameras and none of the Alpamayo ones (Argoverse 2) takes the first 6 of its
    meta order, which can hold a stereo camera: give `--cameras`. Without `--lidar`, it uses the sequence's first
    lidar ID in sort order (`down_lidar` of Argoverse 2, `lidar_left` of MAN TruckScenes), or the camera-only recipe
    when it has none; a lidar it lacks stops the run early. NuRec trains on exactly one lidar or `--lidar none`: the
    plan refuses a list. The import writes each camera of a MAN TruckScenes sequence at an even size (1980x942), so
    NuRec's default recipe takes it with no `--nre-overrides`.
    One camera works for NuRec; check what the AlpaSim driver renders (`alpamayo1`, `alpamayo1_5` and `alpamayo2`
    need four, `alpamayo2_edge` six). On a scene from this pipeline's NuRec, alpasim stops in its first minute when
    the scene lacks a camera of the driver: a scene with the front camera only runs with `alpamayo1_5_1cam`,
    `alpamayo2_edge_1cam`, `a2e_robotics_1cam` (it needs `camera_front_wide_120fov` and takes no `--front-camera`) or
    `vavam`. A front camera of another name (`camera_front` of a Boreas import) runs with
    `--driver alpamayo2_edge_1cam --front-camera camera_front`; the front camera of each import is in
    `docs/datasets.md` §6.
  - **Tracks.** `pai launch nurec --dataset-s3 <sequence> --autolabel-run <run-id>` puts the tracks of an auto-label
    run of the same sequence of your drive into the scene (EC2 only): other road users for the collision gates. The
    plan refuses a run of another sequence and prints the track counts by NuRec class; `tracks_unmatched` above 0 is a
    class without a NuRec layer (`docs/nurec-alpasim-extras.md` §17).
- **nurec-render:** exactly one of `--nurec-run <run-id>` and `--scene-usdz s3://<artifacts-bucket>/runs/….usdz`;
  `--rig-json` for a target rig, `--harmonize temporal|nontemporal|0`. The Harmonizer runs as NVIDIA provides it,
  with the Cosmos video guardrail that the runner adds on every frame (AGENTS.md Licences): change neither.
- **The NuRec images** (nurec, nurec-render, nurec-serve, alpasim, alpasim-env, the desktop's `alpasim-drive`): the
  run image of `pai cache fill --fill nurec`, built from NuRec's source into private ECR; nurec also pulls the tools
  image. A plan that stops on a missing image names that fill: give the owner its plan, then its `start it:` line.
  Never push the images elsewhere (private ECR only). A NuRec upgrade is a deploy: no run overrides the NuRec images
  (`pai-flywheel`).

## nurec-serve (the NuRec render service, ec2)

- Exactly one of `--nurec-run <run-id>` and `--nurec-runs <run-id>,<run-id>` (scenes from your drives, up to
  `NUREC_SERVE_MAX_SCENES`); `--idle-minutes N` (the stop after N minutes without a connection) and `--hours H` (the
  stop after H hours, inside the billing guard). The plan checks that each scene is operator data and prints the port
  forward with `<instance-id>`: `pai launch nurec-serve --nurec-run nurec/<run-id>`. It refuses a scene of
  PhysicalAI-AV data: never look for another way to serve one.
- The operator runs the `start it:` line. Follow it with `pai runs watch nurec-serve/<run-id>`; `serving …` in
  `pai runs logs nurec-serve/<run-id>` says that it is ready. Then the operator opens the port forward in their own
  terminal with `pai runs forward nurec-serve/<run-id> [--local-port N]` (Session Manager, their IAM credentials,
  until Ctrl-C). It finds the run's instance (the relaunch's after a Spot relaunch) and refuses a run that does not
  serve, with the reason. The agent gives the operator that line and does not run it: it is a read, but it holds the
  shell until Ctrl-C.
- The client example: `scripts/nurec_serve/client_example.py --scene <scene_id>` (`docs/nurec-alpasim-extras.md` §19:
  the scene headers, the poses, the units, the idle stop). A client names each scene in the `x-nre-scene-url` and
  `x-nre-scene-id` headers of every request (`scene_url`, `scene_id` of `serve.json`). The service bills until it
  stops: tell the owner the idle minutes and the guard.

## alpasim, alpasim-batch, alpagym

- **Drivers:** `--driver <name>`; the built-in names and their instance types are `DRIVER_TYPES` in
  `stacks/sfn_runner/stages.py` (default `vavam`, research-only weights). AlpaGym weights:
  `--alpagym-run <run-id>`; a fine-tuned built-in driver: `--driver-ckpt-s3 s3://<artifacts-bucket>/datasets/…/`;
  another project's driver: `--driver-plugin` with its sha256 pins
  (`docs/nurec-alpasim-extras.md#6-custom-drivers-plugins`). `alpamayo1_5` and `alpamayo1_5_1cam` run on their tested
  type, `g6e.12xlarge`; name another with `--types` only for a test that the owner asks for. Alpamayo 2 Edge:
  `--driver alpamayo2_edge` (six cameras) or `alpamayo2_edge_1cam` (a front-camera scene; `--front-camera <camera>`
  takes a scene camera of another name as front wide; `--a2e-reasoning-tokens N`, default 512, is the reasoning budget
  before the trajectory; `--a2e-checkpoint-run <run-id>` drives the last fine-tuned checkpoint of a `2edgesft` run,
  read from its own run folder, with no copy to `datasets/`); it runs in its own venv,
  `g6e.12xlarge` by default, and the run writes `driver/alpamayo2_edge/steps.jsonl`
  (`docs/design/alpamayo2-edge.md` D13). Its log warns on every instance type that NVIDIA validates the model on H100
  only. This warning is expected, not a failure.
  Alpamayo 2 Edge for Robotics, an opt-in driver (NVIDIA OneWay Noncommercial License, research or evaluation only:
  `THIRD_PARTY_LICENSES.md`): `--driver a2e_robotics_1cam` on the front wide camera of a NuRec scene
  (`--renderer nurec` only).
  `--a2er-mode indoor|offroad` (default `indoor`); `--a2er-instruction <text>` is the indoor language goal (a generic
  default without it; refused with `offroad`, whose goal is a point on AlpaSim's route). The driver divides the
  scene's lengths by the scale that the scene states. The run writes `driver/a2e_robotics/steps.jsonl`
  (`docs/design/alpamayo2-edge.md` D16). It runs on Step Functions and on direct EC2 (`--orch ec2`). Its log, and the
  plan of `--orch ec2`, warn about the research-only licence and the GPU; these warnings are expected.
- **Scenes:** NVIDIA scenes `--scene-ids` / `--suite`; scenes from this pipeline's NuRec `--nurec-run <run-id>` or
  `--scene-usdz …`. A scene ID takes the newest artifact of that ID, and the plan warns "not reproducible";
  `--scene-uuid <uuid>` with one `--scene-ids` scene pins one artifact (the uuid of its row in the pinned AlpaSim's
  `data/scenes/clip_catalog.csv`). `--scene-start-us <µs>` (needs `--scene-uuid`; 0 or at least 30000) starts that
  NVIDIA scene µs after its first rig pose: a row of its suite file, not a `--wiz-extra` start.
  `run.json` records each scene with its sha256; `--scene-sha256 <hex>` pins the bytes of the one scene (a scene from
  this pipeline's NuRec or one `--scene-ids` scene; other bytes stop the run; not on `--backend batch`).
  On `--nurec-run` of a recording's NCore copy, the plan's `driving` line gives the time that the driver drives: the
  window less the start (`--start-offset-us`) and the driver's warm-up on the recorded path (2.4 s for Alpamayo 2
  Edge, 4 s for `a2e_robotics_1cam`). Under 5 s it warns: convert a longer window
  (`pai data ncore --drive <drive> --duration-s 20`, `pai-ingest`).
  A scene from this pipeline's NuRec needs an ego box. The import of `boreas` has none, so add
  `--wiz-extra '++runtime.simulation_config.vehicle={aabb_x_m:…,aabb_y_m:…,aabb_z_m:…,aabb_x_offset_m:…}'` with the
  values of the source's vehicle that the owner gives; never make them up. The imports of `nuscenes` and `argoverse2`
  write the box. Without a box or the override, the runner stops the run before the AlpaSim set-up
  (`docs/nurec-alpasim-extras.md` §13).
- **Traffic:** `--traffic replay` (the default: the logged paths), `catk` (AlpaSim's CATK model: weights from Git LFS
  on GPU 0, for evaluation only, a scene of your own needs `--scene-map`) or `track_idm` (AlpaSim's track-based IDM:
  the agents keep their logged paths; vehicles and riders brake for the ego and each other; one CPU container, no
  weights or map). A batch item's `traffic:` takes the same words. `--backend batch` takes no `--traffic`;
  `--ego logged` and `--openscenario` need `replay`. `run.json` `params.traffic` keeps the modes apart in a batch
  summary (`docs/nurec-alpasim-extras.md#9-reactive-traffic-pai-launch-alpasim---traffic`, §9).
- **Renderer:** `--renderer nurec` (the default), `recorded` (with `--ego logged`: the logged camera frames) or
  `omnidreams`: the OmniDreams world model makes the front-wide camera. Detail:
  `docs/nurec-alpasim-extras.md#21-a-world-model-renderer-pai-launch-alpasim-renderer-omnidreams` (§21).
  `--ego logged` with Alpamayo (`alpamayo1`, `alpamayo1_5` or `alpamayo2`) starts `LOGGED_HISTORY_US` after the first
  pose when no start is given (an NVIDIA scene needs `--scene-uuid`); the plan's `start:` line says it.
  - **Defaults.** A bare `--renderer omnidreams` needs no other flag: the driver `OMNIDREAMS_DRIVER`, the scene
    `OMNIDREAMS_SCENE` (the scene of AlpaSim's `managed_flashdreams` preset), the instance types `OMNIDREAMS_TYPES`
    (all in `stacks/sfn_runner/stages.py`) and the `ec2` backend.
  - **Other drivers and flags.** `--driver alpamayo1_5_1cam` gets its own GPU (`OMNIDREAMS_ALPAMAYO_TYPES`; AlpaSim's
    `docs/renderers/omnidreams.md` gives 96 GB for the renderer and Alpamayo, before the guardrail models), with a
    warning in the plan and the runner: its tested type (`DRIVER_TYPES`, with NuRec) is not a g7e type, so this is a
    test; plan it only when the owner asks for that test. It also takes `--scene-ids` or `--suite` of
    `public_2601_video_model` or `public_2604` (a whole suite does not fit one launch:
    `--wiz-extra scenes.limit_to_first_n=<n>`), `--traffic catk` or `track_idm`, `--driver-ckpt-s3` and any alpasim
    `--types`. `--driver alpamayo2_edge_1cam` shares the renderer's GPU on `OMNIDREAMS_TYPES` (`--types g7e.12xlarge`
    gives it GPU 1); the runner gives it every third frame and a longer warm-up, and its guard adds
    `A2E_GUARD_EXTRA_MIN` and `OMNIDREAMS_GUARD_EXTRA_MIN` (design D35 of `docs/design/generative-simulation.md`). The
    six-camera `--driver alpamayo2_edge` is refused.
  - **GPUs.** The check `renderer_gpu_check` of `scripts/alpasim_renderer.sh` needs 2 GPUs of `RENDERER_MIN_MIB` or
    more, or for `vavam`, `alpamayo2_edge_1cam` or a driver plugin one of `RENDERER_SHARED_MIB` or more; on one GPU
    it stops Alpamayo (`alpamayo1_5_1cam`) and says what to do, and warns for a plugin. The plan warns when `--types`
    names a one-GPU g7e type for `alpamayo1_5_1cam`.
  - **Licences.** Besides the OmniDreams and Cosmos Guardrail (`nvidia/Cosmos-Guardrail1`) licences, its NVIDIA scenes
    read `nvidia/PhysicalAI-Autonomous-Vehicles-NuRec`, and `--driver alpamayo1_5_1cam` also reads
    `nvidia/Cosmos-Reason2-8B`: the launch stops before the start without them.
  - **Scenes from your drives.** `--nurec-run <run-id>` (or `--scene-usdz`), with `--scene-map`, `--start-offset-us`
    and `--front-camera <camera>` (the scene camera that fills the model's one view, default `OMNIDREAMS_CAMERA`). On
    the instance, the runner converts this run's copy (`scripts/omnidreams_renderer/scene.py`; §21, design D27–D31,
    D33): the camera scaled or fitted to the model's FTheta camera, the scene cut at the start, the map for the
    model. Only the model sees that FTheta camera: after the face blur, the guardrail proxy re-projects each frame to
    the scene camera's own model and size for AlpaSim, the driver and the videos. So the runner stops
    `alpamayo1_5_1cam` before the clone on a scene camera smaller than its `MIN_FRAME_HW`; `alpamayo2_edge_1cam`
    takes `--front-camera` with no smallest frame size. A fit error above
    `OMNIDREAMS_FIT_LIMIT_PX` and a scene without a map are warnings, not refusals.
  - **A driver plugin** (`--driver-plugin … --driver <name>`, or a batch item's `driver_plugin`) runs beside the
    renderer when its driver config asks for exactly `camera_front_wide_120fov`; else the runner stops it before the
    renderer's downloads (its own config) or before the wizard (the dry run's configs). Its runs are no evidence for
    `pai flywheel registry approve policy` (§21 "Your own driver plugin", design D32–D34).
  - **Refusals.** `--renderer omnidreams` refuses a rollout start on an NVIDIA scene or in `--wiz-extra`, edits,
    OpenSCENARIO, the Harmonizer, `--ego logged`, AlpaGym weights, `--driver alpamayo2_edge` (six cameras;
    `alpamayo2_edge_1cam` runs), a planner delay and `--backend batch`, each with what to do instead. A batch item
    takes `renderer: omnidreams` (`start_us` only with scenes from your drives).
  - **Prompt.** The positive prompt of each session is the one line of `scripts/alpasim_prompts/<renderer>.txt`
    (`omnidreams.txt`, `sim-auto.txt`); the guardrail checks it. For every run: edit the file (one line of printable
    ASCII without `"`, `\` or `${`; the plan refuses another), then the owner deploys `PhysicalAiAutoBase` (give the
    plan `pai infra deploy PhysicalAiAutoBase`). For one run:
    `--wiz-extra 'runtime.renderer.video_model_config.text_prompt_positive="<text>"'`, the text in double quotes,
    without `"`, `;` or `${`. The plans refuse an unquoted value with Hydra syntax (a comma), `+`, `~`, `null` and
    `text_prompt_negative` (options §21 "The prompt of a world-model renderer", design D48).
  - **Plan lines.** The plan prints the `renderer`, `prompt`, `driver`, `scenes`, `instance`, `backend`, `guardrail`,
    `pins` and `note` lines (and `camera`, `start` and `map` with a scene from your drives; `warning` with Alpamayo
    (`alpamayo1_5_1cam`); `steps` with `--keep-steps`, whose generated frames the Policy export never takes). Tell the
    owner the guard's extra minutes and that NuRec stays the renderer of validation scores.
  - **`--renderer sim-auto`.** Cosmos 3 (`Cosmos3-Nano-Sim-Auto`) as a second world-model renderer: the same
    drivers, NVIDIA scenes, scenes from your drives (the same flags as OmniDreams, at its 832x480 frame), GPU rule and
    guardrail; no driver plugin. Its types are the g7e types of OmniDreams, then the 8-GPU `SIM_AUTO_FLASH4_TYPES`
    (`p5.48xlarge` first): tell the owner that a fallback to them is in the cost class of `p5.48xlarge`. Detail:
    options §23.
  - **`--transfer-auto-run <run-id>`** (`TRANSFER_AUTO_RUN`): a succeeded `cosmos3-auto` run of a route b scenario (its
    ID, `cosmos3/<run-id>`, its folder or URI). The runner builds the scene on the instance before the clone, from the
    front-wide video of the run's first preset, its WSM run's camera and frame times and the preview's Ego, actors and
    map, then takes it as a scene from your drives. Without `--renderer` it plans `sim-auto`; `--renderer omnidreams`
    takes the same scene; `nurec` and `recorded` are refused, and so are the other scene keys (`--scene-ids`, `--suite`,
    `--nurec-run`, `--scene-usdz`, `--scene-map`, `--front-camera`, `--scene-sha256`). The default start is the first
    frame of the video: the scene starts the default `--start-offset-us` (`OWN_SCENE_START_OFFSET_US` of
    `scripts/map_check.py`) before that frame opens (or at the scenario's start), and `--start-offset-us` counts from
    there. `--start-offset-us`, `--ground auto` and `--traffic` stay free; `--ground none` is refused (the scene has no
    ground mesh, and the runner adds a flat one). On Step Functions, Validate checks the Cosmos 3 (`cosmos3-auto`) run
    at the start; the direct EC2 plan checks it itself. Tell the owner that the build adds a few minutes at the
    instance's rate, and that the scores are world-model scores, not validation scores, and that the Ego of the
    preview's videos is the recorded path (`docs/scenario-builder.md` "Route B in AlpaSim", design D49 of
    `docs/design/generative-simulation.md`).
  - **`--attention auto|flash4|flex`** (`ATTENTION`, `--renderer sim-auto` only; batch `attention:`): `auto` (the
    default) runs the runner's FlexAttention copy of the config on g7e and the released FlashAttention-4 config on
    H100, H200 and B200; `flash4` takes only the p types (the plan refuses it on g7e types alone, the runner on a
    12.0 GPU); `flex` runs the copy on every type. The plan's `instance` line names the attention of each type, and
    `run.json` has `attention` and `renderer_config_sha256`.
  - **Legal check.** Before a start, the owner's legal team checks the guardrail against the OmniDreams licence terms
    (the plan's `guardrail` line; `THIRD_PARTY_LICENSES.md`).
- **Harness candidate:** `--harness <run-id>` (EC2 only): a harness candidate's AlpaSim pins instead of the deployed
  ones, only the allowlisted pins of its component (`pai-flywheel`; a rejected candidate does not start).
- **Latency:** `--planner-delay-ms <ms>` makes the controller follow each plan that many ms after its frames, as
  onboard latency does (`docs/nurec-alpasim-extras.md#14-planner-latency-pai-launch-alpasim-planner-delay-ms`).
- **Steps** (for a trainer of your own): `--keep-steps` (`KEEP_STEPS=1`; `pai launch alpasim-batch --keep-steps` for
  every launch) extracts each rollout's steps from AlpaSim's own `rollout.asl` on the GPU host, also on a plugin run:
  the frames that the driver got, its ego poses, the route, the plans, the recorded path and the cameras, to `steps/`
  of the run, which `run.json` records as `rollout_steps` (not on `--backend batch`). Off by default: the frames of a
  run can be gigabytes. A rollout that breaks a limit is refused, never the run. `pai flywheel export policy` reads
  them (`pai-flywheel`); a run without them has none to export, and a second launch makes other rollouts
  (`docs/nurec-alpasim-extras.md#18-the-steps-of-a-rollout-pai-launch-alpasim---keep-steps`).
- **Image decode:** `--cpu-decode` (`CPU_DECODE=1`; on `pai launch alpasim-batch` for every launch) makes the built-in
  Alpamayo drivers decode on the CPU. The default is NVIDIA's GPU decode. When the plan prints
  `recommended: --cpu-decode` (the driver serves several rollouts at once: several scenes, a suite or `n_rollouts`
  above 1), give the owner that line. Compare library batches of one decode only.
- **Ground** (scenes from this pipeline's NuRec only): AlpaSim physics needs `mesh_ground.ply`. A camera-only scene
  has none, so `--ground auto` (default) adds a flat plane from the rig poses; `--ground none` leaves the scene. A real
  mesh: add it to the USDZ and pass `--scene-usdz`
  (`docs/nurec-alpasim-extras.md#15-a-ground-mesh-for-camera-only-scenes-from-your-drives-pai-launch-alpasim-ground`).
- **Maps** (scenes from this pipeline's NuRec only): check the map against the scene first, offline:
  `pai map check --scene-usdz last.usdz --scene-map map.xodr [--start-offset-us N]` (exit 0 PASS, 1 FAIL, 2 bad input);
  a supplier's map: `pai map georef --scene-usdz … --supplier-map … --scene-map …`;
  a drive with no map (off-road): `pai map from-path --scene-usdz … --scene-map … --start-offset-us N [--width M]`.
  A scene reconstructed from PhysicalAI-AV is confidential: run the check on the desktop against the runs mount, not on
  this machine. The operator copies the map to `s3://<artifacts-bucket>/datasets/maps/<drive>/map.xodr`; then
  `pai launch alpasim --nurec-run <run-id> --scene-map s3://…/map.xodr`
  (`docs/nurec-alpasim-extras.md#8-map-input-for-scenes-of-your-own`). A drive of `pai data import` has its
  checked map already: `--scene-map s3://<artifacts-bucket>/maps/source=<src>/drive_id=<drive>/run_id=<run>/map.xodr`
  (the verdict is in `map_check.json` beside it; no copy).
- **Batches:** `pai launch alpasim-batch batch.yaml` plans the expanded runs (no AWS); `--dry-run` runs each launch's
  own dry run; `--report DIR` recomputes a batch folder's gates offline (a `--baseline` run ID is its one AWS read);
  the operator starts it with `--yes`
  (`docs/nurec-alpasim-extras.md#4-batch-runs-pai-launch-alpasim-batch`). The start gets the batch's own run ID
  (its folder `runs/stage=alpasim-batch/dt=<dt>/run_id=<run-id>/`), and each launch the label `alpasim-batch:<run-id>`.
  A library scenario on an NVIDIA scene names its artifact with `uuid:`; without it the plan warns, and the launch takes
  the newest artifact of the scene ID. A library evaluates AlpaGym weights with a driver entry
  `{driver: alpamayo1_5, alpagym_run: <run-id>}`; its results, deltas and gates name it `alpamayo1_5@alpagym:<run-id>`
  (`--alpagym-run` is for ordinary batches only). The batches of one library over time, and two batches rollout by
  rollout: `pai flywheel bench show <suite>` and `pai flywheel bench compare` (reads, `pai-flywheel`). The same
  library without the operator's computer: `pai pipeline library <library.yaml>` on Step Functions (`pai-pipeline`).
- **Relative gates:** a library's `gate_policy:` block compares the batch with a baseline batch of the same library
  file, split seal and metric contract: `pai launch alpasim-batch lib.yaml --baseline <batch-run-id>` (or a local batch
  folder; with `--report DIR` too). `--baseline approved` takes the newest PASS or GO batch of this library file that
  an approval of the Flywheel registry names as evidence and that ran on the deployed harness (`pai-flywheel`). The
  plan prints the pairs per metric (10 or more, else `INSUFFICIENT_EVIDENCE`: add repeats or rollouts); `--dry-run`
  also reads and checks the baseline.
  Another library file, split seal or contract is refused before any launch (exit 2). Exit 3 is `NO-GO` (or a library
  that is not `PASS`), 6 `INCONCLUSIVE`. The relative gate's lines print states and counts only. `summary.md`,
  `gate.json`, `gate.md` and the other files of the batch's folder hold metric values: on NVIDIA or PhysicalAI-AV
  scenes the batch prints only the path of `summary.md` (`--report` prints it for every batch), and those files stay
  out of the chat. Two batches are separate draws: give the owner the flip counts with the pairs, not a verdict per
  flip (`docs/nurec-alpasim-extras.md#scenario-libraries-splits-and-gates`).
- **Canary:** with `--parallel` above 1 the first launch runs alone and the others start after it succeeded with
  readable metrics;
  `--no-canary` starts them all at once.
- **Reuse** (`pai launch alpasim-batch` and `pai pipeline library`): `--reuse alpasim-batch/<run-id>` reruns only
  the launches that did not end OK: a new batch takes that batch's OK launches as they are. The plan reads it (read
  only), prints `k of n launches reused, m to run`, and refuses another library file, split seal, metric contract or
  deployed harness, and a `--baseline` that ran a reused launch. It skips the `scene_invalid` and `map_or_route`
  launches (the scene's data: a rerun fails again) unless `--include-deterministic`; `runs.json` keeps them as
  `FAIL`, so a later `--reuse` skips them too.
- **alpagym:** `--scene-ids`; `--scene-split split.csv` refuses scenes of its validation and gold sets (with
  `--init-alpagym-run`, also the scenes that those weights trained on); `--resume-ckpt` is off by default (it loads
  pickled checkpoints). It has no `--start-offset-us`: the AlpaSim of AlpaGym starts the rollout at the
  scene's first camera frame, and the launcher refuses `START_OFFSET_US` before any instance starts (a chosen start:
  `pai launch alpasim --start-offset-us`). The sample runs AlpaGym on its default NVIDIA scenes (`SCENE_IDS`). The
  plan and the runner refuse a scene of this pipeline's NuRec (`NUREC_RUN`, `NUREC_RUNS`), on Step Functions and
  `--orch ec2` alike: train on NVIDIA scenes (`--scene-ids`). The plan's `AlpaGym trains:` line names the experiment
  and the steps; without `--steps`, the default experiment is AlpaGym's smoke experiment and the plan warns: a smoke
  test of the flow (give the owner the line; `--steps <N>` trains). The weights land in `driver/` of its run folder,
  with `LICENSE.OpenMDW-1.1` and `NOTICE`, for `pai launch alpasim --alpagym-run <run>`. EC2 only:
  `--reward <group>` or `--reward-file <s3 yaml> --reward-file-sha256 <sha256>` (terms checked against the metric
  contract), `--alpagym-overrides <key>=<value>,…` (the KL coefficient, the learning rate, the rollouts per prompt
  only) and `--init-alpagym-run <run>` (start from its `driver/`); `run.json` records the resolved terms, and
  `resolved_config.yaml` is AlpaGym's composed config.

## alpasim-env (the environment API for an outside trainer)

- **What:** AlpaSim on NuRec scenes from the owner's drives without a driver of its own; the owner's RL trainer resets
  episodes and steps them with its plans through an HTTP JSON API on the instance's loopback
  (`docs/nurec-alpasim-extras.md#20-the-environment-api-for-your-own-trainer-pai-launch-alpasim-env`).
- **Plan:** `pai launch alpasim-env --nurec-runs <nurec-run-id>[,<nurec-run-id>]` (1 to 16 scenes from the owner's
  drives; `--cameras`, `--scene-map` for one scene, `--reward-file` with `--reward-file-sha256`, `--idle-minutes`,
  `--max-episodes`). The plan refuses a scene of PhysicalAI-AV data (the run walk of `scripts/lineage/sources.py`) and a
  reward file with a `distance_to_gt` term; the runner checks both again. EC2 only.
- **After the start:** the log says `READY`. The port forward is the operator's, in their own terminal:
  `pai runs forward alpasim-env/<run-id> [--local-port N]` (it finds the run's instance, the relaunch's after a Spot
  relaunch, and refuses a run that is not ready, with the reason). The trainer uses `scripts/alpasim_env/client.py`
  (`Env(18765).reset/step`: the forward's local port is 18765, as `pai ui` listens on 8765; with `--local-port N`,
  `Env(N)`).
- **Ends:** no request for `--idle-minutes` (default 30), `--max-episodes` (default 1000), or the stage's billing guard;
  the instance then shuts down. `episodes.jsonl` and `env.json` are in its run folder.

## curate (Cosmos Curator, `[stages.curate] enabled = true`)

`--clips-prefix` is required, or `--drive <drive>` for its `clips/source=<source>/drive_id=<drive>/window=4s/` of the
artifacts bucket (the launch stops without one of them); `--lake` reads the data lake's `clips/`
(`[storage] data_lake_read = true`). Writes `output/clips/` and `manifest.json` (`docs/curate.md`).

## autolabel, annotation, autolabel-train (lidar CenterPoint)

The owner's checkpoint and its `.sha256` sit under `datasets/` (no weights are shipped). `autolabel` labels one
NCore clip; `annotation --autolabel-run <run>` renders review videos; the review happens on the desktop; and
`autolabel-train --labels-s3 …` fine-tunes on a reviewed set (`docs/autolabel.md`).

A checkpoint trained in another frame or intensity range (for example nuScenes weights on an imported NCore
sequence, whose rig origin is on the ground): `pai launch autolabel … --input-z-offset -1.84 --intensity-scale 255`.
Both change only the model's input; the boxes stay in the rig frame (`docs/autolabel.md`).

On NCore input, an `autolabel` run also writes `topdown.png` (the tracks in world) and `topdown.gif` (the frames with
their boxes); its run page in `pai ui` shows both, a first check before `annotation` or `nurec --autolabel-run`.

An `annotation` run writes one `<camera>.mp4` per camera and `bev.mp4`, the lidar points from above with the same
boxes: the same frames and rate, so frame N of each video is the same moment (`render.json` `bev`; `null` without
point clouds, a warning `bev:<error>` if it fails). For a PhysicalAI-AV clip it also downloads the lidar store.

A reviewed set can also come from an external labelling tool (`docs/design/external-labelling.md`). Hand each start
to the operator; PhysicalAI-AV data is refused.

1. `pai labels export --sequence-s3 <seq> --name <name>` (a run): the samples job writes a vendor-neutral package,
   with camera frames only when the sequence's cameras are anonymised (else `--no-cameras`).
2. `pai labels download --sequence-s3 <seq> --name <name>` (a read): the package in `build/labelling/<name>/`.
3. The upload of the tool's adapter in `scripts/partner/` (the operator's: with `--yes` it sends data to the tool; its
   key is a secret). `--labels <cuboids.json>` of an `autolabel` run on the same sequence adds its boxes as
   pre-labels. The tool's categories are the package's classes, which the upload plan lists.
4. `pai labels import <exchange.json> --package build/labelling/<name> --set <set> --split train|eval` (a run): it
   writes `datasets/labels/<set>/`.
5. For a NuRec scene with these boxes as cuboid tracks, `scripts/nurec_tracks.py labels` writes them into a local copy
   of the scene's sequence (offline, with the NCore SDK, on the desktop `~/venvs/ncore` of `pai-install ncore`). A
   sequence that states a scale needs `--scale`, which D8 of the design explains. The desktop puts the copy under
   `desktop/logs/<instance-id>/`; the operator copies it to `datasets/` (a write), then plan
   `pai launch nurec --dataset-s3` on it.

## cosmos3, cosmos3-wsm, cosmos3-auto (`[stages.cosmos3] enabled = true`)

- **cosmos3** (Cosmos 3, `nvidia/Cosmos3-Nano`): exactly one of `--clips`, `--clip-id`, `--ncore-s3`; presets from
  `pai launch presets cosmos3`, such as `hard_brake`. Without `--preset` it runs `cut_in`. The guardrails are used as
  provided; `run.json` records `guardrail_coverage` (`docs/components.md#cosmos-3-future-prediction`).
- **cosmos3-transfer** (also `transfer --model cosmos3`): the `transfer` presets. Its `--clips` must be under `clips/`
  or `datasets/` of the artifacts bucket (`COSMOS3_CLIP_PREFIXES` of `stages.py`), also with
  `[storage] data_lake_read = true`: copy the drive with `pai data sync-clips --drive <drive>` first. A data-lake key
  fails in Validate with `InvalidInput`, before any GPU. `--input ncore --ncore-s3 <sequence> --ncore-camera
  <camera>` takes an imported sequence, also Argoverse 2 (`--ncore-camera ring_front_center`). Its runs are
  `cosmos3/<run-id>` (`pai runs show cosmos3/<run-id>`), not `cosmos3-transfer/…`.
- **cosmos3-wsm:** exactly one of `--clip-id`, `--scenario-run <preview-run>` (route b: a kept preview on a road
  of its own, no Hugging Face dataset) and `--ncore-s3 <sequence>/ --scene-map s3://…/datasets/…/map.xodr` (a
  sequence of your own on its map, in its world frame; `--ncore-start-s` picks the 9.9 s window, and the run stops if
  the rig leaves the map's driving lanes or their height); writes the WSM and lidar controls to `controls/` of its run
  folder (`docs/scenario-builder.md#route-b-a-road-of-its-own-to-cosmos-3-camera-views`).
- **cosmos3-auto** (Cosmos 3, `Cosmos3-Nano-Transfer-Auto`): `--wsm-run <run>` (a succeeded cosmos3-wsm run) is
  required, and `--captions-s3` (one caption per view under `datasets/`) for a clip's or a sequence's run; a
  scenario's run takes its captions from the scenario. 8 GPUs; `auto` presets. A scenario's succeeded run then
  drives AlpaSim: `pai launch alpasim --transfer-auto-run <run-id>` (the AlpaSim notes above).

## alpamayo-bench

`pai launch alpamayo-bench` runs from the Alpamayo launch template on Spot, without Step Functions: the 2 Edge
open-loop bench is Stage 8 Validation, the SFT benchmarks are Stage 7. Each start is a new run with its `RUN_ID=` and
its folder `RUN_URI=`; the first word of `--alpamayo-args` is its label.

- **2 Edge inference:** `pai launch alpamayo-bench --alpamayo-version 2edge --alpamayo-args edge01` runs the bench on
  a type with one GPU and writes one video per event under `videos/`. `--alpamayo-args 'edge01 no-video'` skips the
  videos. `'edge01 judge'` adds the AlpaJudge scores of the reasoning texts (`judge.jsonl`): a step after the bench,
  inside its billing guard (`docs/design/alpamayo2-edge.md`).
- **Licence:** the `judge` word is off by default. Its scores are for evaluation only; use them beyond that only when
  your legal team confirms that the terms allow it (`THIRD_PARTY_LICENSES.md`). Tell the owner before a `judge`
  start.
- **An operator sample set:** `--samples s3://<artifacts-bucket>/datasets/alpamayo2edge/samples/<name>/<sha256>/`
  (`pai data upload-samples` or `pai data sync-samples` prints the value) runs the 2 Edge bench on it. A set can come
  from a hand-made folder, an NCore window of your drive (`--drive --run`) or an NCore sequence folder of the artifacts
  bucket, such as an import's `sequence/` (`--sequence-s3`; the `pai-ingest` skill). The outputs go to the run's own
  folder too. The start checks the HF token only, not the PhysicalAI-AV licence.
- **2 Edge SFT:** `pai launch alpamayo-bench --alpamayo-version 2edgesft --alpamayo-args 'sft01 20'` runs the
  single-node config of the 2 Edge SFT recipe for 20 steps on 8 GPUs. `--alpamayo-gpus 4` or `--alpamayo-gpus 1` is a
  try, not supported.
- **2 Edge SFT, the full recipe:** `--full-recipe` with `--alpamayo-version 2edgesft` trains the recipe's `sft_joint`
  on its own PhysicalAI-AV clips for 3 epochs (or the steps of `--alpamayo-args`), on 8 GPUs of `p5.48xlarge`, then
  evaluates the base model and each checkpoint. It downloads about 195 GB and bills for hours: tell the owner before
  the start. The results and the model are confidential.
- **2 Edge SFT on your drives:** `--recipe <name> --recipe-val-day <YYYY-MM-DD>[,…]` with `--alpamayo-version
  2edgesft` trains the recipe's `sft_joint_tartan` on the recipe data of `pai data samples --format recipe --name
  <name>` (the `pai-ingest` skill), then evaluates the base model and each checkpoint. The plan refuses a split that
  the recipe would refuse; without steps in `--alpamayo-args` it is the recipe's full training, which can bill
  8 GPUs for hours and hundreds of dollars: tell the owner before the plan's start. The model files of
  the last checkpoint go to `model/checkpoint-<N>/` with `LICENSE.OpenMDW-1.1` and `NOTICE`.
- **A fine-tuned checkpoint:** `--checkpoint-run <run-id>` with `--alpamayo-version 2edge` runs the bench on the last
  `model/checkpoint-<N>/` of that 2edgesft run (a run with `--recipe` or `--full-recipe`) in place of the weights of
  `nvidia/Alpamayo2-Edge`, on the same events or sample set.
- **Types:** without `--types`, `2edge` tries `EDGE_TYPES`. `2edgesft` on 8 GPUs tries `p5.48xlarge`, then
  `p4d.24xlarge` (with `--full-recipe`, `p5.48xlarge` only), and on 4 or 1 GPUs the types of `EDGE_SFT_TYPES` with that
  count. `--types` may also name an untested type with the bench's count of NVIDIA GPUs (the plan reads it from EC2 and
  warns): a test run that can bill and fail, so name one only when the owner asks, and say so.
- **Resume:** `--alpamayo-save-steps <N>` (the SFT benches) saves a checkpoint every N steps. After a Spot
  interruption, the same command with `--resume-from <run-id>` (the interrupted run's `RUN_ID=`) continues from it in
  a new run; the same tag alone starts from step 0.

## alpamayo-export (`[stages.alpamayo-export] enabled = true`)

Alpamayo (`nvidia/Alpamayo-R1-10B`, or `--alpamayo-checkpoint` under `datasets/alpamayo/`) to TensorRT
Edge-LLM; `--eval-clips` compares it with the PyTorch reference; `--write-plugin` (needs `--eval-clips`) also builds
the AlpaSim driver plugin. Validate refuses it while the pin step's blockers are set
(`docs/design/alpamayo-export.md`). `onnx/` and `engines/sm120/` hold `LICENSE.OpenMDW-1.1` and `NOTICE`, listed in
their `SHA256SUMS`, so the promotion copies them.

After a SUCCEEDED `--write-plugin` run, run the plan `pai data promote-export <run>`: the same checks as the copy
(measured accuracy, nothing under `models/alpasim/alpamayo-edge/<run>/` yet), the source and destination, the wheel's
sha256, the `accuracy/summary.json` to review (confidential: no metric values in the conversation) and each copy. Then
give the operator the plan's `start it:` line, `pai data promote-export <run> --yes` (it writes `models/alpasim/` with
their credentials). It checks the copy and prints the `pai launch alpasim --driver alpamayo_edge …` line; plan that
with `--scene-ids` added (the scenes of the `--driver alpamayo1` run to compare with).

## rollout-judge (`[stages.rollout-judge] enabled = true`)

`--source-run alpasim/<id>`, `alpasim-batch/<id>`, `flywheel-mine/<id>` (its failures only) or
`flywheel-label-sample/<id>` (the rollouts of an agreement check's sample: `pai-flywheel`). Cosmos Reason
(`nvidia/Cosmos-Reason2-8B`) sees the camera and map panels of each rollout's DEFAULT video, never the metrics table
and never the reasoning-overlay video. The plan prints counts only: the rollouts to judge, reused (same key) and
excluded by reason, the model and whether the shared cache holds it (no HF token on the instance: `pai cache fill`
first), the family warning (`same-family-as-policy` for Alpamayo (`alpamayo1`, `alpamayo1_5`)) and an estimate (not
measured). `--votes 1|3|5`, `--milestones auto|always|off`, `--order-check`, `--no-reuse` (a repeat, for the flip
rate), `--max-rollouts N` (a lower limit; a run judges at most `JUDGE_MAX_ROLLOUTS`, and the rest is excluded
`over-limit`).
Each milestone note passes the text check of Cosmos Guardrail (`nvidia/Cosmos-Guardrail1`) before the upload; one
that does not pass is empty (`note_guardrail`). The plan's `text check` line says whether the shared cache holds the
Cosmos guardrail (MISSING: every note is empty; the fix is the plan
`pai cache fill --models cosmos_guardrail1 --fill models`, which the operator starts).
`pai launch rollout-judge` writes advisory outcomes; it never changes a verdict. Its outcomes on PhysicalAI-AV or
NVIDIA scenes are confidential: do not read `outcomes.jsonl` into the conversation; the owner reads it on the desktop.

## caption (Stage 3b, data-lake region, GPU Batch)

- **Start:** `--drive <drive>` (its `clips.json` in the data lake). Captions run on upload by default: a drive's
  `clips.json` starts the `pai-auto-caption` machine of `PhysicalAiAutoIngest` (its job derives its run ID from the
  event). This command starts the same machine for one drive with a run ID of its own and returns with
  `next: pai runs watch caption/<RUN_ID>` (watch it as SKILL.md step 7, "Follow it", says; `--wait` follows it in
  that terminal).
- **Retries:** the machine tries on-demand, then Spot, then waits and tries again.
- **Tags:** the plan's `tags:` line names the deployed writer of the clips' search tags: Cosmos Reason
  (`nvidia/Cosmos-Reason1-7B`) in this job (`[stages.captions] tags`), the Bedrock tags Lambda (`[stages.search] tags`,
  `pai search tags`) or none. The synth refuses both settings at once (`docs/search-tools.md` "The two writers of the
  tags").
  - With `[stages.captions] tags`, the same model writes `<camera>.tags.json` from each caption, after the caption.
    The job skips a clip whose fingerprint did not change, so a re-run tags only what changed. Each clip adds the GPU
    time of one text-only reply.
  - `--tags-only` (with `[stages.captions] tags` only) keeps the stored captions and writes only the tags again, from
    the captions that count, for a changed `tags_extension` after the deploy of `PhysicalAiAutoIngest`
    (`docs/search-tools.md` "Tag the stored captions again"). Its plan stops with another writer of the tags.
- **Index:** new captions reach the search index after `pai search embed` or one `pai search query … --sync`
  (`pai-search`).
- **Windows:** the job captions the first `[stages.captions] windows` windows of the drive (8 by default), every
  camera of each; `--max-clips N` takes the first N windows for one run, and `--max-clips 0` (or `windows = 0`) every
  window.
- **Chunks:** the job stores the captions chunk by chunk (`CHUNK_WINDOWS` of `run_caption.sh`) and skips a clip whose
  stored caption counts and is of the pinned model, revision and prompt, or that the same check blocked (an `error`
  verdict runs again). So a job that reaches its limit (`[stages.captions] timeout_hours`, 1-24 hours) keeps what it
  stored, and the same command again continues. `--force` captions every clip again (not with `--tags-only`).
- **Plan lines:** the plan's `clips:` line names the planned windows, where their number comes from, and the clips,
  and its `estimate:` line the hours against the job limit; above the limit, a next line names the command that
  continues. Report both lines. A higher limit or another `windows` is a `pai.toml` change and a deploy of
  `PhysicalAiAutoIngest` (`pai-setup-deploy`).
- **Text check:** the job stores a caption or a tag only after the text check of Cosmos Guardrail
  (`nvidia/Cosmos-Guardrail1`) passes it (`docs/design/cache-fill.md` D9, D10). A caption that does not pass becomes a
  withheld record (its verdict, no text) over the stored file of that clip; a check that cannot run stores nothing
  (exit 3). The plan's `text check:` line names the framework commit, the revisions of the Cosmos guardrail and
  Qwen3Guard, the key of the word lists and the caption image tag. The plan stops with exit 2, before any record:
  - `no text check for the captions in <region>: no …`: the data-lake fill has not put the word lists or the caption
    image there. The line names `pai cache fill --models cosmos_guardrail1_lists --src-region <region>` (with
    `--fill image` when only the image is missing): run that plan and hand its `start it:` line to the operator
    (`pai-ops`), then plan the caption again.
  - `PhysicalAiAutoIngest in <region> has no text check of the captions`,
    `the text check of PhysicalAiAutoIngest differs from the checkout's` or `no ECR repository … in <region>`: the
    deployed `PhysicalAiAutoIngest` is not the checkout's. Plan
    `pai infra deploy PhysicalAiAutoIngest --region <region>` (`pai-setup-deploy`), then the fill.
- **Results:** `pai runs show caption/<RUN_ID>` shows `captions_checked`, `captions_withheld`, `captions_unchanged`
  (the done clips), `tags_withheld`, `tags_filled` and `nvidia_driver`, summed over the chunks; the run folder holds
  `text-guardrail.json` (keys and verdicts only).
- **Exit codes:** the run exits 1 when it stores no caption and a clip failed; when the check withheld every caption,
  or every clip was done, and no clip failed, it exits 0 (a withheld one with the warning in its log and in
  `run.json` `params.warning`). A caption run of a drive gives each of its captions a verdict; a caption counts only
  with its `pass` (`docs/design/cache-fill.md` D11).
