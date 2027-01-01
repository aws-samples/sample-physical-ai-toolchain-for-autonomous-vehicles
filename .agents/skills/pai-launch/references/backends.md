# Backends, common flags and stacks of `pai launch`

Read this file when you choose `--orch`, `--backend`, `--types` or `--reservation`, when a plan names `--wait`,
`--force` or `--run-tag`, or when you check which stack and gate a stage needs.

## Backends and `--orch`

- `--orch auto` (the launcher's default): Step Functions when `PhysicalAiAutoOrchestration` is deployed, else direct EC2.
  `--orch sfn` requires the stack; `--orch ec2` is `bin/run-gpu.sh`, which follows the instance log to the end.
- `--backend` exists only where `pai launch list` shows more than one: transfer, nurec, alpasim `ec2|batch`; alpagym
  `ec2|hyperpod`. With `batch` or `hyperpod` the plan also applies `stages.validate_for` (AlpaSim on Batch runs VaVAM
  only and takes no driver plugin; HyperPod takes no `--scene-map`).
- `--types` (repeat, in order): without it a run tries its stage's tested types; with it, the named ones, which on
  Step Functions may be any GPU type by name (`stages.EXPLICIT_TYPE_PATTERNS`, not the `g4ad`, `g5g` and `p6e-gb`
  families of `EXPLICIT_TYPE_EXCLUDED`), also an untested one. Name a type only when the owner asks for it, and say so:
  an untested type can bill and fail. The guard mode `auto` asks the operator before a type outside the stage's
  tested types, because its budget counts job-hours, not a type's price.
- `--reservation <cr-id>` (or `gpu_reservation` under `[global]` in `pai.toml`, the default of a launch on `--backend
  ec2` without `--types`; another backend, `--types` and the `transfer` fan-out `--clips-prefix` print a NOTE and run
  without it): the run starts in that capacity reservation, an On-Demand Capacity Reservation (made with
  `--instance-match-criteria targeted`, so that other On-Demand launches do not use it up) or a Capacity Block for ML
  that the owner made and tagged `Project=pai-auto`. It takes the reservation's type and AZ only, with no Spot and no
  wait, on `--backend ec2` and without `--types`. The plan prints the reservation's line; a reservation that cannot take
  the run is refused, and the plan then prints the same launch with `--reservation none`. Hand that plan over only on
  the owner's word: an unused reservation still bills, and the run without it bills at Spot or On-Demand prices. `pai
  pipeline run` refuses `--reservation` (its jobs run on GPU Batch).

## `--wait`, `--force` and `--run-tag`

- `--wait` follows a Step Functions run to its end; without it the start returns, and `--no-wait` is refused with
  `--orch ec2`.
- `--force` launches while an instance of the same launch template runs (direct EC2).
- `--run-tag` is the run's label in its register record and its `RunLabel` cost tag, on direct EC2 and on Step
  Functions; the `RunId` tag is the run ID.
- The exceptions: `alpasim-batch` takes none of the three, `alpamayo-bench` only `--run-tag`; the `--force` of
  `caption` captions every clip again (`stages.md`).

## Stacks and gates

- `PhysicalAiAutoBase` and the stage's stack must be deployed. Default set: `PhysicalAiAutoTransfer`,
  `PhysicalAiAutoNuRec` (nurec, nurec-render), `PhysicalAiAutoAlpaSim` (alpasim, alpagym, nurec-serve, alpasim-env),
  `PhysicalAiAutoAlpamayo` (alpamayo-bench), `PhysicalAiAutoGpuBatch`, `PhysicalAiAutoIngest` (caption).
- Gated, each by its `pai.toml` line: `enabled = true` under `[stages.transfer-mv]`, `[stages.curate]`,
  `[stages.autolabel]`, `[stages.annotation]`, `[stages.autolabel-train]`, `[stages.cosmos3]` (cosmos3*),
  `[stages.alpamayo-export]` or `[stages.rollout-judge]`.
- Step Functions: `[stages.orchestration] enabled = true`; alpagym on HyperPod: also
  `[stages.orchestration] hyperpod = true` and `[stages.hyperpod] enabled = true`, which bills while the cluster exists.
- `pai config show` prints each setting and where it comes from; `pai status` shows what is deployed. A stack or gate
  to turn on is the `pai-setup-deploy` skill.
