# Mine failures, review them, and make libraries and variants

Read this before you plan `pai flywheel mine`, `pai flywheel review` or `pai flywheel generate`, or run
`pai flywheel library new`. This is the Inner loop's human gate. What each command prints:
[outputs.md](outputs.md).

## Mine a batch

- Plan `pai flywheel mine alpasim-batch/<RUN_ID>` (or an `alpasim/<RUN_ID>` of one scene). `--rules <file>` changes
  the rules (`scripts/flywheel/mine.example.yaml`); the limits are the owner's.
- The batch to mine for training is a train library (`set: train`) on Step Functions: plan
  `pai pipeline library <train.yaml>` (`pai-pipeline`). It has no verdict, so it is never the evidence of an approval.
  A library keeps no steps: for an export to a trainer of your own, mine the `--keep-steps` batch of
  [policy-export.md](policy-export.md).
- It prints each scene with a failure, its failure count, the metric names that triggered and whether it may train,
  and how many failures have an event time. The default rules, the rule files and the event times:
  [outputs.md](outputs.md#mine).
- A scene of the validation or gold set of the batch's split is held out: it is never a training scene.
- A rule listed as `not evaluable`: [Evidence profiles](outputs.md#evidence-profiles).
- The operator starts it. It saves `failures.json` of a `flywheel-mine` run (the values stay there and in `pai ui`).

## The owner's review

- The owner looks at each failure (the rollout videos in `pai ui`, the run's Files) and decides.
- Plan `pai flywheel review flywheel-mine/<RUN_ID> --keep <scene> --drop <scene>:<reason>` with the owner's
  decisions. The reasons are `benign-trigger`, `simulator-artefact`, `map-problem`, `label-problem`, and `other` with
  `--note`. On the owner's word, give the operator its `start it:` line.
- An undecided training candidate blocks training. A later review names every decision again.
- The owner's labels of single rollouts: add `--labels <file.jsonl>`, one JSON object per failure's rollout
  (`launch`, `rollout`, `outcome`, `mode`, `fault`, `video_s`, `note`, `trigger`; the fields:
  [Flywheel Ops, step 4](../../../../docs/flywheel-ops.md#a-first-flywheel-cycle-on-nvidia-scenes)). The owner writes
  the file. The plan refuses a line with its number and prints counts only ([outputs.md](outputs.md#review)).
- A label's `video_s` gives `generate` the failure's time, also for a progress rule such as `fell_behind`. A rollout
  labelled `pass` is no failure for `generate` and the policy export. A label changes no scene's decision.
- Train on the kept scenes (`pai-pipeline`): plan
  `pai pipeline improve --mine-run flywheel-mine/<RUN_ID> --criteria <file> --eval-library <library>`.

## A library from the failures or from a search's hits

`pai flywheel library new` is a read: it prints YAML on stdout.

- Run `pai flywheel library new --mine-run flywheel-mine/<RUN_ID> --split <split.csv>`, or `--search-run <RUN_ID>`
  in place of `--mine-run`. It keeps the scenes of one held-out set of the split; the gates are placeholders
  ([outputs.md](outputs.md#library-new)).
- Split this pipeline's NuRec scenes by catalogue drive. Variants go in their source drive's set. A split refusal is
  the owner's to fix.
- The owner saves the YAML next to the split. Then plan `pai pipeline library <file>`.

## Variants of the kept failures

- Plan `pai flywheel generate --review flywheel-review/<RUN_ID> --preset <preset>` (`--seconds`, default 10). It
  makes one Transfer job per window of a kept failure with an event time, on the scene's NCore source, and each job's
  own dry run (Step Functions only).
- It prints each job's window on any data (the Transfer job's input), never an event time or a metric value. It
  prints each kept scene that it leaves out, with the reason. The windows, sources and kept classes:
  [outputs.md](outputs.md#generate).
- Give the operator its `start it:` line: each job bills a GPU. The start saves a `flywheel-generate` run with each
  job's Transfer run.
- On an NVIDIA scene, tell the operator to check the window in the Transfer run's `inputs/`.
- Plan `pai data sync-ncore` only for a job with `--ncore-out`. The start's `next:` line names it then.
