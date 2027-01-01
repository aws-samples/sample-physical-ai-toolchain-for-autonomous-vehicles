# Design: generative closed-loop simulation

NVIDIA AlpaSim can test a driver on frames that a world model makes, in place of an NVIDIA Omniverse NuRec
reconstruction, so the driver can leave the recorded path. This record covers the world-model renderers NVIDIA
OmniDreams (`RENDERER=omnidreams`) and NVIDIA Cosmos 3 (`RENDERER=sim-auto`), and the desktop drive of Cosmos 3. The
operator steps are in
[NuRec and AlpaSim options](../nurec-alpasim-extras.md#21-a-world-model-renderer-pai-launch-alpasim-renderer-omnidreams).

## Which model for which loop

### D46. World models in the loop, `transfer` before it

In a closed loop, a world model makes each chunk of frames from the planned path. The `transfer`, `cosmos3-transfer`
and `cosmos3-auto` runs take whole clips, so they run offline ([cosmos3.md](cosmos3.md)). Each launch that generates
frames runs Cosmos Guardrail (`nvidia/Cosmos-Guardrail1`).

## The OmniDreams renderer

Outputs made from NVIDIA PhysicalAI-AV data, NVIDIA scenes included, are NVIDIA Confidential Information. Keep them in
the artifacts bucket and on the desktop ([licence notes](../../THIRD_PARTY_LICENSES.md#licence-notes-for-operators)).

### D2. AlpaSim's managed slot

OmniDreams runs in AlpaSim's own slot (`deploy=managed_flashdreams`), so the sample adds no renderer adapter. The
weights (`nvidia/omni-dreams-models`) are gated, under the NVIDIA Open Model License, and their card says "not intended
for deployment in a vehicle".

### D3. No host port

The renderer container publishes no host port, and the dry-run check (D14) refuses one, so AlpaSim's runtime reaches
FlashDreams' server only through the guardrail proxy (D20).

### D4. Two FlashDreams commits

The renderer builds FlashDreams at `FLASHDREAMS_GRPC_REF`, the last commit with the OmniDreams gRPC server, so its pin
holds against upgrades. The desktop drive uses `FLASHDREAMS_REF`.

### D5. Images stay on the instance

The instance builds each renderer image and never pushes it, because the image keeps the whole `nvidia/cuda`
container, under the NVIDIA Deep Learning Container License ([THIRD_PARTY_LICENSES.md](../../THIRD_PARTY_LICENSES.md)).

### D6. A fixed seed

The proxy starts FlashDreams' server with `--seed_for_every_rollout` at `OMNIDREAMS_SEED`, because without it each
rollout gets a random seed. The server reads `OMNIDREAMS_PIPELINE_CONFIG`, as the pinned commit lacks the preset's
config.

### D7. Pinned weights, offline

`fetch.py` downloads each model file into the renderer's own caches and deletes a file that does not match its pin.
The container reads them offline, so only the fetch has the Hugging Face token.

### D8. One set of input rules

`renderer_validate` of `alpasim_renderer.sh` and `renderer_errors` of `stages.py` hold the same rules, so the plan and
the instance refuse the same launch. They refuse only what would fail or take the guardrail out of the path. A whole
suite does not fit one launch: use `--wiz-extra 'scenes.limit_to_first_n=<n>'`. A batch item writes `world_model.csv`,
never a row of `summary.csv`.

### D9. Time budget

The image build and the downloads come before the wizard, so the billing guard and the launch's wait add
`OMNIDREAMS_GUARD_EXTRA_MIN`. The runner stops early when too little time is left.

### D10. The IMDS drop first

The IMDS drop of D21 comes before any third-party code runs in a container or an image build.

### D14. A dry-run check before the wizard

`WIZ_EXTRA` and the presets compose the final config, so `check.py dryrun` reads the wizard's dry-run configs. They
must hold the exact renderer command, 8-frame chunks, one rollout at a time and the front-wide camera.

### D20. Guardrails behind a proxy

`guard_proxy.py` is the renderer that AlpaSim calls. With the worker of D18, it checks the prompts and blurs the faces
of every frame. Any verdict but pass, or an error, fails the run, so no unchecked prompt or unblurred frame goes on
([what to do](../pipeline-ui.md#an-alpasim-run-of-the-world-model-renderer)).

### D21. World-model renderers and custom drivers run on EC2 only

On EC2, the runner blocks the containers' access to the instance metadata, which serves the instance role's
credentials (`run.json` `container_imds`). A Batch job cannot change its host's firewall, so Batch takes no world-model
renderer and no custom driver.

### D24. Each scene's suite artifact

`check.py scenes` pins each NVIDIA scene to its row of the first suite that has it (`public_2601_video_model`, then
`public_2604`), so the wizard runs that suite's artifact, not the newest one.

### Scenes from your drives

### D27. One converter

`scripts/omnidreams_renderer/scene.py` converts the run's copy of the scene before the clone, into the form that
AlpaSim's video-model renderer reads. The scene in S3 does not change.

### D28. The start cut into the copy

The video model starts from the scene's first frame, so the converter cuts the copy at `START_OFFSET_US` by AlpaSim's
rule, and a NuRec run with the same start starts at the same time. A `--scene-usdz` without the camera's frame at the
start needs `--nurec-run`, whose NVIDIA NCore sequence has it.

### D29. A fitted FTheta camera

AlpaSim's video-model path takes FTheta cameras only, so the converter fits another model of the scene camera
(`--front-camera`) to FTheta. A fit error above `OMNIDREAMS_FIT_LIMIT_PX` warns.

### D30. One map in two forms

The model reads road lines in the ClipGT form, and AlpaSim reads `map.xodr` for routes and metrics. So the converter
writes the map's lines into the copy.

### D31. Both cameras in the record

`renderer-scene.json` in the run folder holds the converter's inputs with their sha256, both cameras and the fit. With
`--keep-steps`, `calibration.json` gets both cameras, so the kept steps show which camera the driver saw.

### A driver plugin beside the renderer

### D32. A plugin of the one camera

The renderer makes only `OMNIDREAMS_CAMERA`, so `check.py` stops a plugin that asks for another camera, before the
downloads and the wizard. The runner cannot know a plugin's memory, so on one GPU a plugin shares GPU 0 with a
warning.

### D33. Two cameras

The runtime, the driver and the videos get frames in the scene camera's own model and size, and the proxy converts the
model's frames to it. The driver's calibration is the fitted camera, so a driver that rectifies with it (VaVAM) is off
by the fit's error.

### D34. No Policy evidence

NuRec stays the renderer of validation scores, so `pai flywheel registry approve policy` refuses an `alpasim` run that
is not NuRec, and a batch launch whose renderer differs from its library scenario's ([byo-models.md](byo-models.md)
D7).

### NVIDIA Alpamayo 2 Edge beside the renderer

### D35. Alpamayo 2 Edge at 10 Hz

The runner sets the subsample, so the driver reads the 30 Hz frames at 10 Hz as its rig does, and a warm-up of whole
chunks that holds its first plan. It shares GPU 0: after a CUDA out-of-memory error in its log,
`--types g7e.12xlarge` gives it its own GPU. The guard adds `A2E_GUARD_EXTRA_MIN`.

<a id="the-cosmos3-nano-sim-auto-renderer"></a>

## The Cosmos 3 renderer

D8, D9, D14 (with D40's chunks), D20 and D21 also hold for Cosmos 3 (`nvidia/Cosmos3-Nano-Sim-Auto`).

### D36. AlpaSim's adapter, the sample's image

The renderer is AlpaSim's own adapter (`renderer=cosmos3_sim_auto`). `sim_auto.sh` defines the `renderer_*` functions
of OmniDreams, so the runner calls them the same way. The image is a port of AlpaSim's, at the two commits that AlpaSim
tested.

### D37. Input rules in one helper

`sim_auto_errors` of `stages.py` holds the rules of `sim_auto.sh` (D8). It refuses a driver plugin, as D32 checks
OmniDreams only. `--attention auto` takes `flex` on g7e, and `flash4` on Hopper and datacenter
Blackwell, the only GPUs of the released FlashAttention-4 config.

### D38. A code check before the downloads

Before any download, `fetch.py` checks that AlpaSim's adapter names the pinned commits and checkpoint revision, with
the server bind and the seed rule that the image and the proxy rely on (D39). Each weight file is checked against its
pin (D7).

### D39. The D20 proxy, a fixed seed

`sim_auto_proxy.py` runs `guard_proxy.py` (D20) unchanged in front of AlpaSim's launcher, whose generator listens on
the container's loopback, so only the proxy reaches it. The proxy gives each session seed 0, which the adapter takes as
1, so every rollout has the same seed.

### D40. 12 frames per control tick

The runner uses the chunking of AlpaSim's `cosmos3_sim_auto` preset: 12 frames of 30 Hz in each control tick of
399,996 µs, after a first chunk of 1 frame. The dry-run check stops other numbers.

### D41. Alpamayo 2 Edge's warm-up

The first plan of Alpamayo 2 Edge needs 70 frames, and the chunking's warm-up gives 61. So the runner sets the
subsample to 3 and the warm-up to 73 frames (2,433,309 µs).

### D42. Time budget

The guard and the wait add `SIM_AUTO_GUARD_EXTRA_MIN` (D9), more than for OmniDreams, because the image builds three
CUDA environments and the downloads are about 36 GB.

### D43. The record

`run.json` records the attention, the generator config's sha256 with the `flex` changes, each weight file's sha256 and
"Built on NVIDIA Cosmos". The weights are under OpenMDW-1.1.

### D44. The model's frame as an input

The runner reuses the converter of D27–D31 with the 832x480 frame and the control step of Cosmos 3. The adapter
resizes the first frame to 832x480, where Ludus draws the map controls, so a letterbox would move the map under the
scene's pixels.

### D45. A stand-in map

Without a map, a scene from your drives gets one lane along its recorded path, so that the model gets road edges and
lane lines to draw. One lane is not a road network, so `TRAFFIC=catk` is refused, and the off-road and wrong-lane
scores measure that lane.

## Both renderers

### D1. One selector, `RENDERER`

`RENDERER` is `nurec` (default), `recorded`, `omnidreams` or `sim-auto`. The runner, Validate, the batch summary and
`run.json` (`params.renderer`) use this name, because AlpaSim's `runtime.renderer.kind` is `video_model` for both world
models.

### D47. The driver's path on the videos of both world-model renderers

A world-model run adds the video-model cameras patch ([alpasim-patches.md](../alpasim-patches.md)), so the eval draws
the driver's path on the generated video. The patch is outside `ALPASIM_PATCHES`, and its image has its own tag, so
NuRec runs keep their image.

### D48. The default prompt of each world-model renderer is a file

The proxy refuses a session without a positive prompt (D20). `scripts/alpasim_prompts/<renderer>.txt` holds the
default: one line of printable ASCII without `"`, `\` or `${`, because the runner gives it to the wizard in Hydra's
double quotes.

### D49. The scene of a route B scenario, built on the AlpaSim instance

With `--transfer-auto-run`, `scripts/route_b_scene.py` builds a scene from the `cosmos3-auto` run, its WSM run and its
preview run ([guide](../scenario-builder.md#route-b-in-alpasim)). The run takes it as a scene from your
drives, so the option adds no job, role or command. The scene has no reconstruction, so `nurec` and `recorded` are
refused.

### D15. The NVIDIA AlpaGym runner refuses world-model presets

`run_alpagym.sh` records `params.renderer` `nurec`, so it refuses an experiment preset that selects a world-model
renderer. The check reads the preset file only, so the pin step reads AlpaGym's defaults again when `ALPAGYM_REF`
moves.

### D16. The Cosmos 3 adapter at the pin step

At each AlpaSim pin step, read the adapter's files again ([sources](#sources)). The fetch stops when AlpaSim's checkout
pins other commits than `SIM_AUTO_COSMOS_FRAMEWORK_REF` and `SIM_AUTO_FLASHDREAMS_REF`, the two that AlpaSim tested
(D38).

## Desktop drive

`pai desktop open sim-auto-drive` drives on Cosmos 3 ([desktop.md](../desktop.md#open-gui-apps-from-your-computer)).

### D17. Install and pins

`pai-install sim-auto` checks out FlashDreams and cosmos-framework, and downloads the weights, NVIDIA's scenes, the
TAEHV decoder and the guardrail models into `~/.cache/pai-sim-auto`, all at their pins, and the app runs offline. The
scenes' licence asks you to track every copy, so `pai desktop image` removes them before it makes an AMI.

### D18. Guardrails of the pinned cosmos-framework

The drive runs `sim_auto_guard.py` offline, with the guardrails of `pai launch cosmos3`. It checks the prompt and each
scene caption before the start, and blurs the faces of every frame before the browser gets it. Any verdict but pass
stops the drive.

### D19. Loopback only

The server binds `127.0.0.1:8092` (`SIM_AUTO_PORT`), and Firefox on the desktop opens it. The SSM port forward does not
carry WebRTC's UDP, so the drive is a GUI app. Without Vulkan and CUDA interop,
`pai desktop open sim-auto-drive no-ui` streams the frames.

## Checks after deployment

GPU checks bill per hour ([cost-model.md](../cost-model.md)). Without g7e capacity, Cosmos 3 falls back to 8-GPU P
types, which cost much more and need the P-family vCPU quota ([limits.md](../limits.md)), unless `--types` lists only
g7e types. `--attention flash4` takes only P types.

Deploy `PhysicalAiAutoBase` and `PhysicalAiAutoOrchestration`. With the Hugging Face
token's account, accept `nvidia/Cosmos-Guardrail1`, for NVIDIA scenes `nvidia/PhysicalAI-Autonomous-Vehicles-NuRec`,
for OmniDreams `nvidia/omni-dreams-models`, and for `alpamayo1_5_1cam` `nvidia/Cosmos-Reason2-8B`.

### Checks after deployment (OmniDreams renderer)

1. Start `pai launch alpasim --renderer omnidreams` with `--yes`. It ends with metrics, and the video blurs faces.
2. Every EC2 AlpaSim run has `container_imds blocked` in `run.json`.

<a id="checks-after-deployment-cosmos3-nano-sim-auto-renderer"></a>

### Checks after deployment (Cosmos 3 renderer)

`--renderer sim-auto` passes the OmniDreams checks, with `attention flex` on g7e.

### Checks after deployment (scenes from your drives)

With `--nurec-run`, the run folder has `renderer-scene.json`.

### Checks after deployment (route B scenes)

With `--transfer-auto-run`, `pai runs lineage alpasim/<run-id>` names the `cosmos3-auto` run.

### Checks after deployment (desktop drive)

`pai desktop open sim-auto-drive` starts in Firefox and blurs faces.

## Questions for your deployment

The guardrails of D18, D20 and D39 blur faces in every frame. Confirm with your legal team that this meets the
guardrail terms of the NVIDIA Open Model License for OmniDreams
([licences and legal](../organisation-rollout.md#licences-and-legal)).

## Appendix: upstream facts and sources for the pin step

<a id="sources"></a>

Read again the renderer configs, Dockerfiles and guardrail code of https://github.com/NVlabs/alpasim,
https://github.com/NVlabs/alpagym, https://github.com/NVIDIA/flashdreams and https://github.com/NVIDIA/cosmos-framework
when one of their pins moves ([pins/pins.toml](../../pins/pins.toml)). The guardrail code must not use
`trust_remote_code`.
