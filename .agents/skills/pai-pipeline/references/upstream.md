# Upstream NVIDIA skills

Read this file when the owner asks how a tool works inside a pipeline's job (Cosmos, NuRec, NCore, the
search-then-generate workflow). The `pai-pipeline` skill covers how this repository chains them.

- [cdf-augmentation](https://github.com/NVIDIA/skills/tree/main/skills/cdf-augmentation): Cosmos and
  Cosmos 3 controls inside a Transfer job.
- [physical-ai-neural-reconstruction](https://github.com/NVIDIA/skills/tree/main/skills/physical-ai-neural-reconstruction):
  NuRec / NRE and NCore inside the loop's NuRec step.
- [cdf-autonomous-vehicle-dataset-generation](https://github.com/NVIDIA/skills/tree/main/skills/cdf-autonomous-vehicle-dataset-generation):
  NVIDIA's search-then-generate workflow for driving clips (Curator, Cosmos Dataset Search, Cosmos 3).
- [physical-ai-video-data-augmentation](https://github.com/NVIDIA/skills/tree/main/skills/physical-ai-video-data-augmentation):
  NVIDIA's augmentation and labelling workflow on OSMO.
- Orchestration in this repository: `docs/orchestration.md`; search then generate: `docs/search-tools.md`.
