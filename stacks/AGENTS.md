# AGENTS.md: stacks/

The CDK stacks that `app.py` makes, and their shared helpers. This file adds to the root [AGENTS.md](../AGENTS.md).

## What is here

- `<name>_stack.py`: one stack each, which `app.py` makes behind its gate.
- `sfn_runner/stages.py`: the stage table of `sfn_runner/handler.py` (the EC2 backend's Lambda) and
  `orchestration_stack.py` (the state machines).
- `sfn_runner/instance_store.sh`: the NVMe step each runner's user data runs after its billing guard.
- `config.py`: the `pai.toml` schema and `effective()`, the one settings reader outside the synth.
- `context.py`: the rules of `app.py`'s context values, standard library only (`tests/test_context.py`).
- `ssm_contract.py`: the SSM keys (`CONTRACT`, `publish()`, `read()`). `constants.py`: the values that the CLI
  shares (`PREFIX`, `BUCKET_NAME`, the cost-tag keys, the GPU types of the Batch queues).
- `pins.py`: the reader of `pins/` (the root's pin rules).
- `layout.py`: the one source of the S3 layout: key templates and their parser, run, drive and clip IDs, run status
  transitions, the PII classes and the lifecycle values ([design](../docs/design/s3-layout.md)).
- `network.py`: the attach option for an existing VPC (`vpcId`, its preflight checks).
- Shared helpers: `launch_template.py` (the DLAMI launch template, `ROOT_IOPS` / `ROOT_THROUGHPUT`),
  `batch_compute.py`, `cost_tags.py`, `nag.py`, `build_info.py` (`_build.json`) and `log_groups.py`.

## Change it safely

- A new context key goes into `config.py`; then run `python3 stacks/config.py write` (`tests/test_config.py`).
- A GPU Batch queue takes its types from `constants.py` and has its row in `gpu_types()` of `bin/lib/checklist.py`: the
  deploy stops in a region that does not offer them (`tests/test_deploy.py`).
- `log_groups.py` sets retention (`[global] log_retention_days`, `audit_log_retention_days`) and `DESTROY` on every log
  group, gives `DeployLogs` to each Lambda without one, makes the Batch job groups (`JOB_LOG_GROUPS`) and owns
  service-made groups (`ServiceLogGroup`). New logs go to a group of their stack, never a default one without expiry
  (`tests/test_log_retention.py`); a security log is a `SecurityLogGroup`.
- The network and the buckets are their own stacks (`PhysicalAiAutoNetwork`, `PhysicalAiAutoDataLake`,
  `PhysicalAiAutoArtifacts`); a stack finds them through `stacks/storage.py` `Store` and the SSM contract, never an
  export. The lifecycle values are `layout.py` `LIFECYCLE_DEFAULTS`, each a `[storage.lifecycle]` setting.
- Give every asset folder (`Source.asset`, `Code.from_asset`) `exclude=["**/__pycache__", "*.pyc"]`
  (`tests/test_repo_hygiene.py::test_every_asset_excludes_bytecode`).
- Add a key to `CONTRACT` before a stack publishes it with `ssm_contract.publish()`. A stack that `read()`s a key
  calls `add_dependency` on its publisher (`tests/test_ssm_contract.py`).
- `stages.py`, `constants.py`, `pins.py`, `layout.py`, `config.py`, `modalities.py` and the module level of
  `network.py` and `build_info.py` use the standard library only. The CLI loads them by path without `aws_cdk`; the
  runner Lambda bundles `stages.py` and its `RUNNER_EXTRA` files (`stages.runner_files()`), standard library only too
  ([pai-cli D10](../docs/design/pai-cli.md), [pins D2](../docs/design/pins.md)).
- `orchestration/runner-code-sha256` is the digest of `stages.runner_files()`, and the stage plan compares it with
  the checkout's: a new file of the runner Lambda goes into `stacks/sfn_runner/` or `RUNNER_EXTRA`, not into
  `runner_code()` alone.
- Keep `stages.py` equal to the `TYPES` and user-data env of `bin/run-gpu.sh` (`tests/test_orchestration_backends.py`).
  An env key of a stage becomes a flag of `pai launch <stage>` (the `pai-develop` skill).
- A billing guard's one default is `ud_guard_min` in `stages.py`, which `[stages.<stage>] guard_min` of `pai.toml`
  overrides (`guards()`); runners get it as `UD_GUARD_MIN`. No guard number elsewhere
  (`tests/test_orchestration_backends.py`, [limits](../docs/limits.md)).
- Fix a cdk-nag finding (`make nag`, `tests/test_synth.py::test_cdk_nag_aws_solutions_clean`); only one that you
  cannot fix gets a suppression in `nag.py`, with its reason.
- If `tests/test_iam_least_privilege.py` fails, scope the grant. An action goes into
  `LEGITIMATE_WILDCARD_ALLOWLIST` only if it has no resource-level permissions, with its reason.
- A runner that writes a new prefix needs it in `RUNS_WRITE_PREFIXES` (`base_stack.py`) and in
  `test_runner_write_destinations_are_granted`.
- A new stack gets its `Component` in `cost_tags.COMPONENTS` (`tests/test_cost_tags.py`).

## Tests

The files named above, plus `test_deploy.py` (each gate adds its stack), `test_synth.py`, `test_snapshot.py`,
`test_hardening.py`, `test_launch_disks.py`, `test_network_attach.py` and `make nag`. The synth helper:
[tests/AGENTS.md](../tests/AGENTS.md).

## Traps

- A gate must not change an always-on stack's exports: CloudFormation refuses to drop an export that another stack
  imports (`tests/test_ssm_contract.py::test_flags_never_change_exports_of_always_on_stacks`).
- A new tag key on a `cost_tags.CREATE_ONLY_TAG_TYPES` type (Batch compute environments, the cost anomaly monitor)
  replaces the resource, so these carry only the `Project` tag (`tests/test_cost_tags.py`).
- Changing the managed-policy description in `desktop_stack.py` replaces the policy
  ([pai-cli P9](../docs/design/pai-cli.md)).
- A changed `maxvCpus` of a Fargate compute environment fails in place: each value has its own ID (`fargate_ce`).
