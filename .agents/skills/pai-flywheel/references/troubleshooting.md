# Troubleshooting the Flywheel commands

Read this when a Flywheel command, a library batch or the scheduled Outer loop refuses or fails with a line that the
Troubleshooting rows of SKILL.md do not list. The left column is the text that the command prints.

| Symptom | Read |
|---|---|
| `no Spec: set [tools.flywheel] spec` | the operator sets it in `pai.toml`; `pai config show` |
| a Spec line: `no pin …`, `one component per pin`, `needs split`, `no gate_policy` | the operator fixes the Spec or its library; `pai pins list` for the names |
| `registry check` exits 4 | a deploy changed a component: gate it ([gate.md](gate.md)), or `pai flywheel registry show <component>` |
| `no run can override …` | that pin needs a deploy first: gate it after the deploy against a batch of the approved version, `--baseline alpasim-batch/<RUN_ID>` ([gate.md](gate.md#the-reconstructor-or-a-pin-that-no-run-can-override)) |
| `the checkout's pins/ are not the deployed …` | the gate runs from the deployed commit: the candidate's values are in its record |
| `HARNESS=…: … is rejected in the registry` | that version failed its gate: a new candidate needs the owner's `--retry` |
| `alpasim_patches.sh differs from this checkout`, or `alpasim_patches.sh differs from the repo` | the deployed scripts are not the checkout's: plan `pai infra deploy PhysicalAiAutoBase` for the operator |
| `a batch of another component version` | the batch ran another version: name the gate, or the batch that ran this version |
| `a gate against another live version`, or `a gate whose runs are not comparable` | the live version moved since the gate, or its pair differs in more than the candidate: gate the candidate again |
| `the evidence is not PASS or GO` | the batch did not pass: show the owner; the override is the owner's own word |
| `a batch of a train library is never the evidence of an approval` | a training batch has no verdict: name a batch of the component's validation or gold library |
| `a library of set train has no gates: and no gate_policy:` | a train library finds failures to mine: the owner drops its gates, or makes a validation or gold library to gate |
| `was rejected: --retry TEXT says why` | the same version failed before: `pai flywheel registry show <component> <key>` |
| `no approved version has a PASS or GO batch of this library file` | step 1 of the gate: a baseline batch recorded as evidence ([gate.md](gate.md)) |
| `changed since it was read` | another decision came first: plan again |
| `held out (…): never a training scene` | the scene is in the validation or gold set: drop it with its reason, or leave it |
| `no scene of … is in the validation or gold set` | `library new` keeps held-out scenes only: the owner lists the drives in the split |
| `batches with a baseline: a cycle is evaluated on one sealed set` | name one evaluation batch per cycle |
| `has the run ended?` | a run of the cycle has no `run.json` (or summary): `pai runs show <stage>/<RUN_ID>` |
| `nothing to export` | no cycle since that date has rows of that role: `pai flywheel cycle list --since <date>`; policy: no kept failure has steps and operator data (the plan's `refused` lines) |
| `no steps: its launch ran without --keep-steps` | plan the batch again with `--keep-steps` (`pai-launch`), then mine and review its failures |
| `its launch ran with --keep-steps but uploaded no steps/` | read the WARNING line of its log (`pai runs logs alpasim/<RUN_ID>`, `pai-inspect`): no time before the billing guard, a script that the runner could not load (`pai infra deploy PhysicalAiAutoBase`, the plan) or a failed upload; fix that cause before another launch |
| `the version is of class unredacted` (a `WARNING:` line, or a start that refuses) | the frames of the owner's drives go to the trainer: the start needs `--allow-unredacted`, which the plan's `start it:` line carries; the owner accepts it |
| `is not the newest review of` (export policy) | a later review of the mine run decided its scenes again: plan the export of the review that the line names |
| `is not the one that its run.json records`, `another one than its steps/index.json` | the launch's `steps/` changed after its run: the operator checks the run folder; launch again with `--keep-steps` |
| `names N suites: give its id` | one name, several library files (edited without a new `version`): `pai flywheel bench list` |
| `not comparable: harness` on a board | another deploy or commit: `pai flywheel bench compare` of one subject across both runs |
| `INSUFFICIENT_EVIDENCE` | fewer than 10 pairs: more repeats or rollouts in the library |
| a library batch with launches that did not end OK | plan `pai pipeline library <library> --reuse alpasim-batch/<RUN_ID>`: it reruns only those launches ([Reuse](../../pai-launch/references/stages.md#alpasim-alpasim-batch-alpagym)) |
| `NO_ACTORS` or `NO_MAP` | that measure has no evidence on the scene, and it blocks GO: [Evidence profiles](outputs.md#evidence-profiles) |
| `pai-auto-flywheel-outer` failed in `Plan` | its job log names the refusal. It runs the copy in the evidence batch's folder: a changed library needs a batch of it that the owner adds as evidence (`registry approve`); a higher `schedule_max_launches` needs a deploy of `PhysicalAiAutoOrchestration` (the plan) |
| `pai-auto-flywheel-outer` failed in `Conclude` | the batch has a `run.json`: plan `pai flywheel mine alpasim-batch/<RUN_ID>`, then `pai flywheel cycle close --outer alpasim-batch/<RUN_ID> flywheel-mine/<RUN_ID>` (the loop `outer`) for the operator |
