# Cache fill

Read this when you plan or debug `pai cache fill`: what each option selects, what the plan prints, the read-only
cache, the caption image and the failures of a build.

## The two sides

`pai cache fill` has two sides, each with its CodeBuild project in its own region (`docs/design/cache-fill.md` D8):

- The GPU side (`PhysicalAiAutoCacheFill`, `--region`) fills the models of `cache/` in the artifacts bucket and the
  AlpaSim images. A whole fill (`--fill all` with `--models default` or `all`) also starts a Cosmos Curator build, a
  NuRec build and, with `[stages.scenario]` on, a scenario preview build, each a build of its own and only when ECR
  lacks its images. The cache holds pinned weights in the account's own bucket.
- The data-lake side (`PhysicalAiAutoLakeCacheFill`, `--src-region`) puts the word lists of the captions' text
  guardrail (`cosmos_guardrail1_lists`, one tar in the data lake). With `[stages.captions] enabled`, it also builds the
  caption image. Until it ends, a caption job stores no caption.
- The GPU image caches are `pai-auto/cache/<image>` (KMS). After the deploy that makes them, they are empty until a
  fill builds them.

## The options

- `--models`: `default`, `all` or model keys `KEY,KEY`. The keys are in `pins/cache.json`; its `lake` section is the
  data-lake list. The revisions are in `pins/pins.toml`. `default` and `all` select both sides; a key selects the side
  of its list. With keys, `--fill all` fills only those models and the image of their side (no Curator, NuRec or
  scenario build).
- `--fill`: `all`, `models`, `image`, `curator`, `nurec` or `scenario`. `image` builds the images of the selected
  sides. A whole fill checks ECR for the Curator, NuRec and scenario images and prints one line for each build that it
  skips (the tags are immutable, also with `--force`; the scenario build also needs `PhysicalAiAutoScenario`, which
  holds its repository). `curator`, `nurec` and `scenario` are the targeted fills of one build, GPU only.
- The NuRec build makes the run and tools images from NuRec's source at `NUREC_SRC_REF` on a larger CodeBuild type
  (no GPU). Until ECR has them, the plans of `nurec`, `nurec-render`, `nurec-serve`, `alpasim` and `alpasim-env`, and
  the desktop's `alpasim-drive`, stop and name `--fill nurec`.
- `--force`: fill again what is already there.

## The plan and the start

- The plan prints, for each deployed side, its region, project, targets and HF secret state, and each build it would
  start. The data-lake side also names each tar key, and the caption image at the deployed tag with its state in ECR.
- Every check runs before the first start. With the data-lake models selected, a placeholder `LakeHfToken` stops
  every build. The fix is the plan `pai secrets set hf --overwrite --src-region <data-lake region>`
  (`pai-setup-deploy`); the operator runs it in their own terminal.
- The start prints `started: <id>` and a `follow:` line for each build that it starts: the data-lake build first (its
  line has `--src-region`), then the GPU side's NuRec, Curator and scenario builds, and the GPU build of the models
  and the AlpaSim image last. Then read `pai cache status --build <id>`; `pai-inspect` lists what it prints.
- With `[tools.cache] read_only = true`, only the GPU build writes the cache
  (`docs/runbooks/cache-read-only-switch.md`).

## The caption image

- It is a container image in the account's private ECR: `pai-auto/cache/caption` of `PhysicalAiAutoIngest`, in the
  data-lake region. Only the data-lake fill builds it.
- It holds the environment of the Cosmos text guardrail on `python:3.12-slim` (by digest), with no weights, word
  lists, data or token (`docs/design/cache-fill.md` D5).
- Its tag comes from its pins and build files. After a deploy of `PhysicalAiAutoIngest` that moves the tag, plan
  `pai cache fill --models cosmos_guardrail1_lists --fill image --src-region <data-lake region>` (D16). `pai setup`
  names that fill while the image is missing (D12).

## Failures

| Symptom | Diagnose with |
|---|---|
| `<side>: <stack> is not deployed in <region>` | the deploy line that it prints, as a plan (`pai-setup-deploy`); a data lake in another region: `--src-region` |
| `LakeHfToken … still holds the generated placeholder` | the plan `pai secrets set hf --overwrite --src-region <data-lake region>`; the operator runs it in their own terminal |
| Cache build `FAILED` | `pai cache status --build ID` (log link; a data-lake build with `--src-region`); a licence error: `pai preflight` with `HF_TOKEN` (the data-lake build reads `nvidia/Cosmos-Guardrail1`) |

## Upstream NVIDIA skills

- [physical-ai-neural-reconstruction](https://github.com/NVIDIA/skills/tree/main/skills/physical-ai-neural-reconstruction):
  the NuRec, Instant NuRec, Asset Harvester and Harmonizer models that the cache holds.
- [cdf-curation-and-retrieval](https://github.com/NVIDIA/skills/tree/main/skills/cdf-curation-and-retrieval): Cosmos
  Curator (the `--fill curator` image) and Cosmos Embed search.
