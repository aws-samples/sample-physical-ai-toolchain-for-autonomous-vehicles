# Checks after deployment

This page lists what to check after your first deploy, your first upload and the first run of each part. Do the checks
before you rely on the outputs. After a later deploy, do them again for the parts that changed.

## The first deploy, upload and runs

| When | Run | Check |
|---|---|---|
| After the first deploy | `pai smoke --region <gpu-region>` | No FAIL. `the run register is write-once (DenyRegisterOverwrite)` is PASS ([fix for your own bucket](deployment-options.md#use-your-own-network-or-buckets)). With anonymisation on, the EgoBlur files show FAIL until you [upload them](components.md#set-up-the-models) |
| After the first deploy | `pai status --region <gpu-region>` | The stacks that you expect. A WARN only for one NAT gateway in each region (none with an existing VPC) and for a standing cost that you chose |
| After the first deploy | `pai infra dashboard` | It prints a link. The widgets of the dashboard show data |
| After `pai secrets set all` | `pai preflight` | `NGC API key set after deploy` and `HF token set after deploy` |
| After the setup | `pai setup --region <gpu-region>` | No step is missing, other than the first upload |
| After the first upload | `pai data status --drive <drive-id>` | The quality check passed, and the split wrote `clips.json` ([if not](runbooks/batch-job-failed.md)) |
| After the first run of a stage | `pai runs watch <stage>/<run-id>` | The `end` line has `exit=0` |
| After the first run of a stage | `pai runs files <stage>/<run-id>` | The files hold `run.json` (a search run: `result.json` or `search_result.json`) |

For a run of `extract`, `anonymise`, `ncore` or `ncore-export`, add `--lake` to the two `pai runs` commands.

## Checks of each feature

Do the checks of the features that you turn on or use. Some of them start GPU runs.

| Part | Checks |
|---|---|
| Foundation | [Existing VPC](design/network-attach.md#checks-after-deployment), [cache fills and NVIDIA Omniverse NuRec images](design/cache-fill.md#checks-after-deployment), [pinned versions](design/pins.md#checks-after-deployment) |
| Ingest | [Anonymisation](design/anonymisation.md#checks-after-deployment) |
| Search and labels | [Search](search-tools.md#checks-after-deployment), [caption tags](search-tools.md#checks-of-the-caption-jobs-tags), [desktop search and labels](design/desktop-search-and-labels.md#checks-after-deployment), [external labelling](design/external-labelling.md#checks-after-deployment) |
| Augmentation and video generation | [NVIDIA Cosmos 3](design/cosmos3.md#checks-after-deployment), [video quality gate](design/video-quality-gate.md#checks-after-deployment) |
| 3D scenes and simulation | [NuRec and NVIDIA AlpaSim options](nurec-alpasim-extras.md#checks-after-deployment), [AlpaSim scene edit](alpasim-scene-edit.md#checks-after-deployment), [OpenSCENARIO](design/openscenario.md#checks-after-deployment) |
| World models in simulation | [NVIDIA OmniDreams renderer](design/generative-simulation.md#checks-after-deployment-omnidreams-renderer), [Cosmos 3 renderer](design/generative-simulation.md#checks-after-deployment-cosmos3-nano-sim-auto-renderer), [scenes from a scenario (route B)](design/generative-simulation.md#checks-after-deployment-route-b-scenes), [desktop drive](design/generative-simulation.md#checks-after-deployment-desktop-drive) |
| Driving models | [NVIDIA Alpamayo export](design/alpamayo-export.md#checks-after-deployment), [Alpamayo 2 Edge](design/alpamayo2-edge.md#checks-after-deployment), [your own driver and vehicle](design/byo-models.md#checks-after-deployment) |
| Operation | [Orchestration](orchestration.md#checks-after-deployment), [pipeline UI](pipeline-ui.md#checks-after-deployment) |
