# Roadmap

This page lists the planned features, and the options that have no test on AWS yet. It is not a commitment and can
change.

## Planned features

- **Ingest**: radar in the NVIDIA NCore sequence, MF4 and its CAN data, the full nuScenes and MAN TruckScenes data.
- **Curation and labels**: more NVIDIA Cosmos Curator filters, deduplication, lane and signal labels, camera-only
  auto-labels.
- **Search**: a query of the clip index from the desktop, and NVIDIA Cosmos 3 as the generator after a search.
- **Quality gate for generated video**: thresholds from labelled videos, checks of multiview and Cosmos 3 outputs.
- **Cosmos**: a multi-GPU path for g6e and p4d. For the Cosmos 3 camera views: captions from Cosmos 3
  Reasoner, and post-training for your camera rigs.
- **Reconstruction**: maps for your own drives, and an NVIDIA Omniverse NuRec run that reads an external label set.
- **Training**: multi-node NVIDIA AlpaGym on SageMaker HyperPod, several training rounds in one execution.
- **NVIDIA Alpamayo**: an NVIDIA TensorRT Edge-LLM export of `nvidia/Alpamayo-1.5-10B`, quantisation, a student driver.
- **Simulation**: world-model rollouts for AlpaGym, asset insertion in `--scene-edit`.
- **Operations**: alarms for Spot interruptions and long runs, KPI dashboards, the Hugging Face token as a file.
- **Pipeline UI**: Cosmos 3 outcomes, a `pai runs compare` page, metric deltas on a gate's page.
- <a id="flywheel-ops"></a>**Flywheel Ops**: same-seed relative gates, gates for runner-script upgrades, a held-out
  batch in the improve loop.
- **Flywheel studies on any dataset**: the rollout judge in the library batch and in `pai ui`, measured motion tags.

Use in a vehicle is out of scope ([DISCLAIMER](../DISCLAIMER.md)).

## Additional component tests

The main path of each [toolchain component](../README.md#toolchain-components) ran on AWS
([Tested on AWS](overview.md#tested-on-aws)). The options below pass only the offline tests. Before you rely on one,
test it in your own account.

| Component | Options without a test on AWS |
|---|---|
| Foundation | `[network]`, `[storage]`, `[global] secrets_key = false`, `pai infra teardown --keep-data`, and a deploy on the kept data |
| Ingest and QC | ZOD import, `pai data erase`, `pai data restore`, `[storage] data_lake_read`, `[storage.replica]`, ROS 1 and ROS 2 SQLite |
| Auto-labels | Training on an external label set |
| NuRec | A one-camera scene with COLMAP |
| Search | Cosmos Dataset Search on the desktop |
| Cosmos | [Recordings of an outside simulator](nurec-alpasim-extras.md#recordings-of-an-outside-simulator), quality gate thresholds |
| NVIDIA AlpaSim | `pai map georef` |
| Rollout judge | `pai flywheel judge` |
| Scenario builder | A scenario in a 3D scene of your own, with its actors [bound to tracks](scenario-builder.md#bind-tracks-for-route-a) (`bind:`) |
| Orchestration | HyperPod for captions and AlpaGym, `--reservation`, Spot resume outside NuRec, each failure class |
| Flywheel Ops | `[tools.flywheel] schedule`, `pai flywheel gate`, `pai flywheel export policy` |
| GPU desktop | Runs started from the desktop, `--persist`, the web apps, the NuRec viewer, the Cosmos 3 renderer |
| Operator CLI and UI | Codex in the guard mode `auto` |
