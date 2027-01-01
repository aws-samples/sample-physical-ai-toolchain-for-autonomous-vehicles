# A scenario library batch on Step Functions

Read this file when you plan `pai pipeline library`, when a library execution failed, or when its launches did not
all end OK. The full design: `docs/orchestration.md` "The scenario library batch".

## What it runs

- `pai pipeline library <library.yaml>` runs the batch of `pai launch alpasim-batch` on `pai-auto-alpasim-library`.
  Each launch is a child execution of `pai-auto-stage-alpasim` on ec2. Launch 1 runs alone first (the canary), then
  the others, then the Report job on AWS Batch with the gates and the baseline's `gate_policy`.
- Options: `--baseline <batch-run-id>|approved`, `--max-parallel N`, `--no-canary`, `--reuse`,
  `--include-deterministic` (with `--reuse`), `--run-tag`, `--wait`.
- The plan prints the batch's own plan and read-only checks, the deployed pins and the machine. The operator starts it
  (`alpasim-library-<pipeline-id>`). The Report job prints no value.

## A training batch (a train library)

- A batch that finds failures to train on is a library with `split:` and `set: train`, on the train scenes of the split
  only, with no `gates:` and no `gate_policy:`. The plan prints `set train` and refuses a scene of another set (also a
  NuRec scene whose source is there) and a gate. Use it instead of a long `pai launch alpasim-batch` on the operator's
  computer. A library keeps no steps: the batch for a trainer of your own (`--keep-steps`) stays a
  `pai launch alpasim-batch` (`pai-flywheel` policy-export.md).
- Its batch prints the launch and rollout counts and the next line, `pai flywheel mine alpasim-batch/<run-id>`, never
  a value. It has no verdict: it is never a `--baseline`, and `pai flywheel registry approve` refuses it as evidence.
- Mine, review and train on it with the `pai-flywheel` skill (mine and review) and the improve loop
  ([improve-loop.md](improve-loop.md)).

## Results and failures

- A failed launch fails the execution. A NO-GO or INCONCLUSIVE verdict is evidence in `gates.json` of the batch run,
  not a failure: `pai runs show alpasim-batch/<run-id>` reads the run. Do not fetch `gates.json` into the chat;
  `pai ui` shows the values.
- Its stderr counts the launches that did not end OK by cause (`launch causes: …`). `scene_invalid` and
  `map_or_route` are the scene's data (a rerun fails again); the others are the pipeline or the capacity.
  `pai runs show alpasim-batch/<run-id> --causes` lists each such launch (its run ID, scene, cause and line).
- A failed execution: `docs/runbooks/step-functions-execution-failed.md` (`LibraryBatchFailed`).

## Rerun only the launches that did not end OK

Plan it again with `--reuse alpasim-batch/<run-id>`: it reruns only those launches. It skips the `scene_invalid` and
`map_or_route` launches unless `--include-deterministic`. The rules of reuse (the same library file, split seal,
metric contract and deployed harness):
[pai-launch references/stages.md](../../pai-launch/references/stages.md#alpasim-alpasim-batch-alpagym), Reuse.
