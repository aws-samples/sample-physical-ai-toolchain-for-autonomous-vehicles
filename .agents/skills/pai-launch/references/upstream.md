# Upstream NVIDIA skills

Read this file when the owner asks how a tool works inside a run (NuRec, Cosmos, Curator, auto-labelling). The
`pai-launch` skill covers how this repository runs them.

- [physical-ai-neural-reconstruction](https://github.com/NVIDIA/skills/tree/main/skills/physical-ai-neural-reconstruction):
  NuRec / NRE training and rendering, NCore conversion, Harmonizer, Asset Harvester.
- [cdf-augmentation](https://github.com/NVIDIA/skills/tree/main/skills/cdf-augmentation): Cosmos, the
  World Scenario Map (WSM) controls and the Cosmos 3 prediction models.
- [physical-ai-video-data-augmentation](https://github.com/NVIDIA/skills/tree/main/skills/physical-ai-video-data-augmentation):
  NVIDIA's augmentation and labelling workflow on OSMO.
- [cdf-curation-and-retrieval](https://github.com/NVIDIA/skills/tree/main/skills/cdf-curation-and-retrieval): Cosmos
  Curator.
- [cdf-auto-labeling](https://github.com/NVIDIA/skills/tree/main/skills/cdf-auto-labeling): VLM captioning and video
  labelling stages. This repository's `autolabel` is lidar CenterPoint.
- AlpaSim, AlpaGym and Alpamayo in this repository: `docs/nurec-alpasim-extras.md`, `docs/orchestration.md`.
