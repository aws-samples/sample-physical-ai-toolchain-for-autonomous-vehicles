# From a changed part to the phases of the test

Read this when you choose the scope of a test, or when a file changed after the test. The phases are in
[phases.md](phases.md).

## What to run again

| Changed part | Phases |
|---|---|
| `app.py`, `stacks/`, `bin/deploy.sh`, `pai.toml` settings | 1, 2, then the phase of each changed stack |
| `bin/setup.sh`, `bin/preflight.sh`, `tools/bootstrap.py` | 2 |
| `bin/teardown.sh`, `pai infra teardown` | none of 1 to 11: a teardown in an account that holds no data you need |
| `containers/` for uploads, split, anonymisation or captions | 4 |
| `containers/dataset_import/`, the NCore conversion | 5, then the 3D scene of 6 |
| `scripts/run_nurec.sh` and its helpers | 6 (3D scene), 8 |
| `scripts/` for `transfer`, `scripts/transfer_presets/` | 6 (variant) |
| `scripts/` for `autolabel` or `annotation` | 6 (labels) |
| Search: its stack, runtime or index | 7 |
| `scripts/run_alpasim.sh`, its drivers and patches | 3, 8 |
| The rollout judge | 8 |
| `stacks/sfn_runner/` (the start of every GPU stage) | 3, and one Batch run |
| `pins/` | The phase of each part that reads the pin (`pai pins show <name>`) |
| Lineage, the run register, `pai flywheel` | 10 |
| `pipeline_cli/` | The phase whose command changed |
| `pipeline_cli/ui/`, `bin/pipeline-ui/` | 11, on the changed pages |
| Only `docs/`, skills or tests | none |

A scene, a clip or an index that an earlier commit made does not test the code that writes it.

## Parts that no phase covers

Each has its own checks in [checks after
deployment](../../../../docs/checks-after-deployment.md#checks-of-each-feature). Add them to the scope when they
changed, else list them as not run:

- recordings (ROS bag, MCAP), and the other public datasets
- NVIDIA Cosmos 3, the `transfer-mv` run, Cosmos Curator
- NVIDIA OmniDreams and the Cosmos 3 renderer, scene edit, OpenSCENARIO and the scenario builder
- NVIDIA AlpaGym, the NVIDIA Alpamayo export and benches, auto-label training, your own driver
- Step Functions pipelines, scenario libraries, the improve loop, flywheel cycles
- the desktop and its tools, MLflow, HyperPod
- a second region, an existing VPC, your own buckets, `pai data erase` and `pai data restore`
