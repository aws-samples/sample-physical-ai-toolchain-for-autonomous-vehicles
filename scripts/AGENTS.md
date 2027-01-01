# AGENTS.md: scripts/

The runners that run on the GPU instances, Batch jobs, HyperPod nodes and the desktop. This file adds to the root
[AGENTS.md](../AGENTS.md).

## What is here

- `run_<stage>.sh` and `*_bench.sh`: the runner of each stage or bench. `bin/run-gpu.sh` (direct EC2) and Step
  Functions start them from the launch templates of `stacks/`.
- Shared helpers: `fetch_verified.sh` (downloads with a pinned sha256), `hf_token.sh` (the Hugging Face token),
  `cache.sh` (the shared cache), `resume.sh` and `resume.py` (Spot resume), `lineage/` (`run.json`;
  `sources.py`: the one rule of what PhysicalAI-AV data is (confidential), and the split by drive ID), `batch_shim.sh`
  (the GPU Batch job) and `run_paths.sh` (a run's folder and a drive's clip folder, for bash).
- `run_catalog.py`: run IDs, the run register, status and pipeline records (standard library, loaded by path, deployed
  with `layout.py` and `catalog.env`; [where](../docs/design/s3-layout.md#where-the-record-tools-run)).
- The folders of one stage or tool: `alpamayo_export/`, `cosmos3/`, `nurec_render/`, `autolabel/`, `annotation/`,
  `patches/` (the AlpaSim patches), `hyperpod/` (the Slurm jobs), `desktop/` (the desktop tools),
  `flywheel/` (Flywheel Ops, standard library, loaded by path; the runner Lambda bundles the improve loop's verdict
  with the metric contract; its [design](../docs/design/flywheel-ops.md)), `labelling/`,
  `partner/` (labelling) and others.
- `NOTICE`: the code adapted here, and the other `NOTICE` files below `scripts/`.

## Change it safely

- The instances run the copy in `s3://<artifacts-bucket>/code/scripts/` that `PhysicalAiAutoBase` deployed, not the
  checkout: a change reaches them after the operator deploys that stack. Until then, `bin/run-gpu.sh` stops when a file
  that a launch names differs (`require_deployed`); `--allow-stale-scripts` (direct EC2) only warns.
- A running desktop keeps its tools until `pai desktop refresh` ([desktop.md](../docs/desktop.md)).
- NVIDIA's tools keep their shipped defaults. A change to one is an opt-in flag that the plan recommends, with a doc
  note (`pai-develop`).
- A runner takes `RUN_ID` only from its starter, claims its status record in `run_manifest_begin` and writes
  `run.json` once through `run_manifest_finish`; without the ID or the claim it stops after its billing guard
  (`shutdown -h +2`). It writes only its own run folder (`pai_run_dir`; `tests/test_run_manifest.py`).
- A runner that uses a pin loads `pins.env` with the steps of [pins D3](../docs/design/pins.md)
  (`PINS_ENV=$(mktemp)`, the `PIN__END=1` check), after its own billing guard and its EXIT trap
  (`tests/test_pins.py::test_runners_load_pins_env_after_their_billing_guard`).
- A pin that a run can override keeps the caller's value (`ALPASIM_REF="${ALPASIM_REF:-$PIN_ALPASIM_REF}"`).
  `stacks/sfn_runner/stages.py` sets which keys a run can pass (a candidate's pins: `HARNESS_PINS`).
- A Python helper that runs with the host's `python3` reads `PIN_*` from the environment: that Python cannot import
  `tomllib` ([pins D3](../docs/design/pins.md)).
- Download through `fetch_verified.sh` with a pinned sha256
  (`tests/test_cache_supplychain.py::test_downloaded_executables_are_verified`). A `pip install` names exact versions
  (`test_script_pip_installs_are_pinned`). A Hugging Face load or download names its revision
  (`tests/test_model_pins.py`; a local path carries `# pin: local-path`).
- The Hugging Face token comes only from `hf_token.sh`. Only the hand-offs of `HF_TOKEN_HANDOFFS` in
  `tests/test_repo_hygiene.py` pass it on.
- Change a hash lock here (`pai pins list --kind lock`) only with the steps of
  [pinned-dependencies.md](../docs/pinned-dependencies.md) "Hash locks".

## Tests

`tests/test_scripts.py` (`bash -n` on every tracked `.sh`, `py_compile` on every `.py`), the ShellCheck hook of
`.pre-commit-config.yaml` (error severity), `test_pins.py`, `test_model_pins.py`, `test_cache_supplychain.py`,
`test_repo_hygiene.py` (the infrastructure-write scan, the Hugging Face token, the Cosmos guardrails, the NGC images),
`test_launch_disks.py`, and the module of each stage (`test_alpasim_*.py`, `test_cosmos3*.py`,
`test_nurec_render.py`, `test_autolabel_*.py`, `test_alpamayo*.py`, `test_desktop_*.py` and others).

A new `.sh` gets its row in `tests/runners.py`: a runner with its facts or a helper with its reason
(`test_run_manifest.py::test_every_script_is_a_runner_or_a_helper`).

## Traps

- `bash -n` and ShellCheck at error severity find few run-time faults: the runner tests run bash against the fake `aws`
  CLI of `tests/helpers.py` (`fake_aws_cli`).
- On a shared HyperPod worker (`PAI_NO_SHUTDOWN=1`), a runner skips its `shutdown`, and the Slurm `--time` limits
  the job (`tests/test_scripts.py::test_sbatch_curator_never_shuts_the_node_down`).
- On the desktop, a change to `desktop-session.service` or `session-ensure.sh` applies at the next start, because
  `pai desktop refresh` does not restart that unit ([desktop.md](../docs/desktop.md)).
