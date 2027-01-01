# Cycle records, exports, the held-out verdict and the scheduled Outer loop

Read this before you plan `pai flywheel cycle close`, `pai flywheel export selector|generator|verifier` or
`pai flywheel verdict`, or when the owner asks about the scheduled Outer loop. The policy export:
[policy-export.md](policy-export.md).

## Close a cycle

After a loop iteration, close its cycle:

- Plan `pai flywheel cycle close <execution> alpasim-batch/<RUN_ID> flywheel-review/<RUN_ID>` with the improve
  execution (or its runs as `<stage>/<RUN_ID>`), the evaluation batch with its baseline, and the review. It adds the
  review's mine run, the mine run's batch and the gate's baseline. An improve execution started with `--search-run`
  adds that search.
- It prints each run with its role, the verdict word, the metric count of the gain and what changed
  ([outputs.md](outputs.md#cycle-close)).
- A `PENDING` verdict run gives no verdict yet: plan `pai flywheel verdict` first.
- A `flywheel-generate/<RUN_ID>` adds the Transfer runs that it started as the generation. The plan counts the
  variants by the rule of SKILL.md "Cycle records and exports", and names the others with the reason. This count is
  advisory: the verdicts do not change.
- The operator starts it.

## Read the cycles

`pai flywheel cycle list` prints each cycle's verdict word and steps (`+` passed, `x` failed, `-` not run) and the
funnel (mined, selected, generated, trained, improved).

## Export the training sets

- Plan `pai flywheel export selector|generator|verifier --since <YYYY-MM-DD>`. It prints the rows, the next version
  and the PII classes. A `verifier-labels` row carries the review's labels of its scene's rollouts.
- The policy export takes a review in place of `--since` ([policy-export.md](policy-export.md)).
- The operator starts it. The version is `COMPLETE` last. The erase of a drive deletes a version that names it.

## The held-out verdict of an improve loop

An improve loop with criteria of scope `heldout` (`pai-pipeline`): after it ends, plan
`pai flywheel verdict <execution> --eval-library <library>`.

- It refuses another library file or split than the criteria declared.
- It prints the batch's plan (the loop's baseline driver and its AlpaGym weights).
- The operator starts it. It writes `heldout.json` next to `verdict.json` once, and prints the states and N.

## The scheduled Outer loop

1. With `[tools.flywheel] schedule = true` (a standing cost: `pai-setup-deploy`), `pai-auto-flywheel-outer` starts at
   each time of `schedule_cron`.
   - It runs the library batch of the newest approved Policy's evidence (its copy and split) against that evidence.
   - It mines the batch and closes a cycle with the loop `outer` (`docs/orchestration.md` "The scheduled Outer
     loop").
   - Its notice in the alert email names the mine run.
2. Read it with `pai flywheel cycle list` (verdict words and counts) and `pai pipeline list --machine flywheel-outer`.
3. Its failure set waits for the owner's review, as in [mine-review.md](mine-review.md#the-owners-review). Training
   stays the operator's.

Its failures in `Plan` and `Conclude`: [troubleshooting.md](troubleshooting.md).
