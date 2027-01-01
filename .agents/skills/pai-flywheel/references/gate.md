# Gate a version: a pin upgrade, the reconstructor and a trained Policy

Read this before you plan `pai flywheel candidate create`, `pai flywheel gate`, or a `pai flywheel registry approve`
or `reject` of a harness component or an AlpaGym Policy. A driver plugin of the owner's own trainer:
[policy-export.md](policy-export.md).

## Gate a pin upgrade before the deploy (a version canary)

This is for a component whose pins a run can override (`HARNESS_PINS` of `stacks/sfn_runner/stages.py`: AlpaSim's
commit, patch base and patch list). The runner scripts stay the deployed ones: a script change
needs a deploy.

1. A baseline batch of the approved version, once per library file:
   - Plan `pai pipeline library <library>` (its Report job prints no value). The operator starts it.
   - Then the owner records it as evidence of the live approved version with the plan of
     `pai flywheel registry approve <component> <live-key> --evidence alpasim-batch/<RUN_ID>`. An approved version
     approved again adds evidence.
   - Without it, the gate runs a new baseline batch.
2. On a branch, make the pin change in `pins/` (the `pai-pins` skill) and commit it. Plan
   `pai flywheel candidate create <component>`: it prints each pin's deployed and new value, and the record it writes.
   - Show the plan to the owner. The operator starts it (`RUN_ID=` of a `flywheel-candidate` run).
   - It refuses uncommitted `pins/` and a second changed component. The owner's `--allow-multiple` records it
     `confounded`, never approved.
3. Go back to the deployed commit: every launch compares `pins/` with the deployed `pins.env`. Plan
   `pai flywheel gate <component> --candidate flywheel-candidate/<RUN_ID>`.
   - The plan prints the baseline (reused or new), the candidate batch with `HARNESS` and the pairs per metric.
   - `--cpu-decode` (several rollouts at once) applies to both batches; a baseline of the other decode is not reused.
   - It warns while an improve loop or a Transfer pipeline runs.
   - The operator starts it. Exit 0 is GO, 3 NO-GO, 6 INCONCLUSIVE.
   - A new AlpaSim commit builds its image on the first launch, which adds GPU time (the build stops after 60 min).
4. Tell the owner the verdict word, each metric's state, the pair, scenario and flip counts, and the run IDs. The
   values are in `pai ui` and on the desktop, not in the chat.
   - Say `indicative` when the gate prints it.
   - After a `WARNING: Warm-up on the logged path` line, say that a delta can come from the warm-up
     ([outputs.md](outputs.md#gate)).
   - The gate prints the plan of the owner's decision: approve on GO, else reject. Its evidence is the gate's run
     (`--evidence flywheel-gate/<RUN_ID>`).
   - A reject needs the owner's reason as `--note`. The note holds no result value.
5. The owner decides. On the owner's word, give the operator the plan's `start it:` line. After an approval: merge the
   branch, plan `pai infra deploy PhysicalAiAutoBase` for the operator, then run `pai flywheel registry check`.
6. `pai flywheel gate <component> --report build/flywheel-gate/<RUN_ID>/` gates the same two batches again under a
   changed `gate_policy`, from local files only. It takes no `--yes`.

## The reconstructor, or a pin that no run can override

- No run can override the reconstructor's NuRec images, so it has no candidate: treat it as below.
- A pin that no run can override: deploy it first. Then gate it with a batch of its library against a batch of the
  approved version: plan `pai pipeline library <library> --baseline alpasim-batch/<RUN_ID>`. Name a PASS or GO batch
  of this library file that an approval names as evidence (`pai flywheel registry show <component> <key>` lists the
  evidence runs).
  - `--baseline approved` takes only a batch on the deployed harness, so after this deploy it finds none.
  - `pai flywheel registry check` exits 4 until the owner decides. Roll back on a rejection.

## One checkout for the deploy and the gate's launches

The CLI reads `bin/`, `scripts/` and `stacks/` of the checkout that `pip install -e .` installed it from, not of the
folder where it runs (`pipeline_cli/AGENTS.md` "Traps"). `pai flywheel gate` compares that checkout's `pins/` with
the deployed `pins.env`, a direct EC2 launch also compares the runner scripts that it needs, and the Flywheel's run
records name the checkout's commit.

- Deploy the stacks of a gate and plan its launches (`pai flywheel gate`, `pai pipeline library`) from the same
  checkout, at the commit of the deploy: the deployed commit for a pin that a run can override (step 3 above), the
  branch's commit after the deploy of a pin that no run can override.
- A launch from another checkout, or from the same one at another commit, refuses (`check out the deployed commit`,
  `… differs from the repo`) or plans with that other checkout's code.
- Before each plan, run the reads from that checkout: `git status` (clean, at the commit of the deploy) and
  `pai pins deployed`. Each line of it names a stack, its `pins.env` copy and its state. Exit 0: no copy differs from
  the checkout in a pin that its readers use. Exit 1: one does, or is missing, and its line names the deploy.

## A trained Policy (AlpaGym)

A library driver entry `{driver: alpamayo1_5, alpagym_run: <run-id>}` evaluates AlpaGym weights next to the base
driver ([`pai-launch` stages](../../pai-launch/references/stages.md#alpasim-alpasim-batch-alpagym), Batches). The
Policy's version is the AlpaGym run and the digest of its `driver/` that the batch listed. The owner's decision is the plan
`pai flywheel registry approve policy alpagym/<run-id> --evidence alpasim-batch/<RUN_ID>`.
