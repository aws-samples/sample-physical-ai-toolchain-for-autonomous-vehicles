# The improve loop: many scenes, AlpaGym settings and the verdict

Read this file when the owner asks for an improve loop on many scenes (a mined failure set or a search), for an
AlpaGym reward, settings or a second round, or for a verdict: criteria, held-out scenes, PASS or FAIL. The basic call
is in SKILL.md "Improve loop". The full rules: `docs/orchestration.md` "The improve loop".

## Many scenes

- `--mine-run flywheel-mine/<RUN_ID>`: the kept scenes of its newest review, which must be complete (the
  `pai-flywheel` skill).
- `--search-run <RUN_ID>`: the train-set scenes that the split lists under each hit's drive. It needs `--scene-split`
  or `--eval-library`.
- The plan prints the scenes, already reconstructed, so there is no NuRec child. The plan takes
  NVIDIA scenes only; it refuses a NuRec run of this pipeline.

## AlpaGym settings (EC2 only)

- `--reward <group>`, or `--reward-file s3://<artifacts-bucket>/datasets/<name>.yaml --reward-file-sha256 <sha256>`
  (terms checked against the metric contract).
- `--alpagym-overrides cosmos.train.train_policy.kl_beta=<x>,…`: three allowed keys, such as `cosmos.train.optm_lr` for
  the learning rate (`docs/orchestration.md` "The reward and the settings of AlpaGym").
- `--init-alpagym-run <alpagym-run>` for a second round: the baseline drives those weights, and a split check also
  checks the scenes that they trained on.

## The verdict

A verdict needs criteria declared before training: the owner's `--criteria <file>`
(`scripts/flywheel/criteria.example.yaml`: name, a metric of the metric contract, scope `train` or `heldout`, a target
`{max: N}`, `{min: N}` or `{vs: baseline}`). The plan refuses a metric outside the contract.

- The loop gets one more run, `verdict` (`runs/stage=improve/`): `criteria.json` before any child, `verdict.json`
  after the trained AlpaSim run.
- Each criterion is PASS, FAIL, MISSING, NO_ACTORS or PENDING, with its N. NO_ACTORS is a collision or obstacle
  criterion on rollouts with no other road user: no evidence, never a pass.
- The criteria measure the scenes that both AlpaSim runs ended. A failed rollout does not stop the loop.
- A scene with only failed rollouts on a side is named and in no measure.
- A scene that the baseline ended and the trained run did not makes the verdict FAIL.
- With no paired scene, or a rollout row without a scene ID, each train criterion is MISSING.
- A FAIL does not fail the execution.
- `pai pipeline show <execution>` prints the states and N; the values are in `pai ui`. Give the owner the states and N;
  do not fetch `verdict.json` or `heldout.json` into the chat.
- The verdict semantics in full: `docs/orchestration.md` "The verdict against declared criteria".

## Held-out scenes

- Scope `heldout` needs `--eval-library <library>` (a split, set validation or gold). The plan checks the training
  scene against it, also with another `--scene-split`.
- The loop does not run its held-out library. After the loop, plan
  `pai flywheel verdict <execution> --eval-library <library>` (the `pai-flywheel` skill): the operator starts its
  batch from their computer, which writes `heldout.json`.
