---
name: pai-flywheel
description: Decisions on results with pai flywheel and pai runs diff - approved versions, the GO or NO-GO gate of a pin upgrade, attribution to one change, failure mining and review, variants of kept failures, cycles, training-set exports, the rollout judge's agreement with people, benchmarks. Use when the owner asks what is approved or live, to gate an AlpaSim or NuRec upgrade, to approve or reject a version, to mine or review failures, to close a cycle, to export training data, to label rollouts or to rank drivers on a suite. Not for one stage run (pai-launch), the improve loop (pai-pipeline), editing a pin (pai-pins) or a run's logs (pai-inspect).
---

# pai-flywheel: identity, registry and the human gate

## Purpose

The Flywheel records the version of each component that the owner approved, gates an upgrade against it before the
deploy, turns AlpaSim failures into reviewed training sets, and ranks runs of one fixed suite. The agent runs the
reads and the plans; the owner makes each decision. The CLI is the reference (`pai flywheel --help`); the guide is
[docs/flywheel-ops.md](../../../docs/flywheel-ops.md).

## When to use

- "Is the simulator we run the approved one?", "is the difference between these two runs one change?".
- A pin upgrade (AlpaSim, NuRec, a model revision) that must pass the library first; a trained Policy against its
  base driver; "approve or reject this version", "what was rejected and why?".
- "Which scenes of this batch failed?", "train on the failures", "make a library from these failures or hits", "make
  rain variants of the failures that we kept", "how many scenes does a library of our own scenes need?".
- "Record this cycle", "how many cycles got to a GO?", "export the human judgments", "give our own trainer the kept
  failures".
- "Label these rollouts for the judge", "does the judge agree with us?", "rank our drivers on this library", "is the
  trained driver better on the same scenes?", "which scenarios flipped?", the same for presets, models and checkpoints.

## Not for

- One stage run, and the flags of `pai launch rollout-judge`: `pai-launch`.
- The improve loop and chained stages: `pai-pipeline`.
- Find, add or move a pin: `pai-pins`. The deploy after an approval, and `[tools.flywheel] schedule` (a standing
  cost): `pai-setup-deploy`.
- A run's logs, files, jobs or a failed execution: `pai-inspect`. Clip search: `pai-search`. Public dataset scenes:
  `pai-ingest`. FiftyOne on the desktop: `pai-desktop-tools`.

## Prerequisites

- `PhysicalAiAutoBase` deployed: its `code/scripts/pins.env` gives each component's live version.
- A Spec, set in `pai.toml` `[tools.flywheel] spec`, and a registry init. Without them: "Set up the Flywheel" below.

## Tasks

### Explain the Flywheel

Answer with the four points of [references/concepts.md](references/concepts.md#explain-it-simply), in plain words.
Define each term (Spec, component, candidate, gate, harness, artefact) when you first use it.

### Set up the Flywheel

Write the Spec outside the checkout (`~/pai-flywheel/flywheel.yaml`) and set `[tools.flywheel] spec` in `pai.toml`.
Run `pai flywheel registry check` (exit 4 before the init). Then plan `pai flywheel registry init --region <region>`
and give the operator its `start it:` line. Read [references/setup.md](references/setup.md) before you write a Spec or a
library.

### Is the live version approved? (the registry)

Reads: run them yourself.

- `pai flywheel registry check`: exit 0 yes, 4 no (a deploy that skipped the gate, or no record). `pai setup` and
  `pai smoke` show it as one line.
- `pai flywheel registry list`: each component, its live version key (short) and state, its versions per state.
- `pai flywheel registry show <component>`: its versions, newest first. With a version key, every event: when, the
  state, the evidence runs and their verdict, the note, override or retry text.

### Is a difference one change? (identity and diff)

`pai runs show <dir>/<RUN_ID>` prints the run's identity (`identity.sha256`, complete or what is unresolved).
`pai runs diff <dir>/<RUN_ID> <dir>/<RUN_ID>` prints one row per changed field, then
`attributable: yes (1 change: …)`, `confounded: N changes`, `not comparable: …` or `no change`. It reads `run.json`
only, so it works on runs over PhysicalAI-AV too (`pai-inspect`). A scene pinned by its bytes:
[references/setup.md](references/setup.md#pin-a-scene-by-its-bytes).

### Gate a pin upgrade before its deploy

On a branch with the committed pin change, plan `pai flywheel candidate create <component>`. On the deployed commit,
plan `pai flywheel gate <component> --candidate flywheel-candidate/<RUN_ID>` (exit 0 GO, 3 NO-GO, 6 INCONCLUSIVE).
Tell the owner the verdict word and the counts. The gate prints the plan of the decision (approve on GO, else
reject). Run the plan that the owner chooses and give the operator its `start it:` line. After an approval, plan
`pai infra deploy PhysicalAiAutoBase`. Read [references/gate.md](references/gate.md) before a candidate, a gate or a
registry decision: the baseline batch, the reconstructor, a pin that no run can override, an AlpaGym Policy.

### A trainer of your own (the policy export)

Plan `pai flywheel export policy --review flywheel-review/<RUN_ID> --criteria <file> --eval-library <library>`, then
`pai flywheel candidate create policy --driver-plugin …` for the trained wheel. Tell the owner that
`--allow-unredacted` gives frames of their drives (faces, number plates) to the trainer, and that the record keeps
`graded_by: plugin`. Read [references/policy-export.md](references/policy-export.md) before the export, the plugin
candidate or its approve.

### A trainer in another repository (an external Training stage)

Runs of `ext7-<name>`, for a Spec component with `artefact: external_run`, `stage:`, `continue:` and `options:`.
Reads: run them yourself.

- `pai flywheel compare <stage>/<RUN_ID> <stage>/<RUN_ID>`: `runs diff` and the `result.json` blocks marked
  `"compare": true`, A then B. `pai ui` shows them side by side on `#/flywheel/compare/<stage>/<a>/<b>`.
- `pai flywheel continue <stage>/<RUN_ID> [--option <word>]`: the plan of the next round, the trainer's own CLI
  without `--yes` (what it writes, the instances, the drives, the cost). Give the owner its `start it:` line as
  printed: its `--planned` words are the trainer's planned step; never write or change them.
- Approve a run as a version only on the owner's word, with the plan
  `pai flywheel registry approve <component> <stage>/<RUN_ID> --evidence <stage>/<RUN_ID> --override "<the owner's reason>"`.
  The run has no verdict of this repository, so the override is the owner's text, never yours.

Read [docs/flywheel-ops.md](../../../docs/flywheel-ops.md#a-trainer-in-another-repository-an-external-training-stage)
before you write the component.

### Mine failures and review them

Plan `pai flywheel mine alpasim-batch/<RUN_ID>`, on the training side of a train library batch (`set: train`, on
`pai pipeline library`). Put the owner's decisions into the plan
`pai flywheel review flywheel-mine/<RUN_ID> --keep <scene> --drop <scene>:<reason>` (`--labels <file>` adds the
owner's labels of single rollouts). Then
`pai flywheel library new --mine-run … --split <split.csv>` (a read, YAML on stdout) and the variants plan
`pai flywheel generate --review flywheel-review/<RUN_ID> --preset <preset>`. Read
[references/mine-review.md](references/mine-review.md) before a mine, a review, a library skeleton or variants.

### Cycle records and exports

Plan `pai flywheel cycle close <execution> alpasim-batch/<RUN_ID> flywheel-review/<RUN_ID>`; read
`pai flywheel cycle list`; plan `pai flywheel export selector|generator|verifier --since <YYYY-MM-DD>`; after an
improve loop with `heldout` criteria, plan `pai flywheel verdict <execution> --eval-library <library>` (with
`--cpu-decode` when the loop ran with it). A Transfer sample counts as a variant only when its observed ODD is the
intended one and it lost no kept object (the
[variant checks](../pai-launch/references/stages.md#transfer-cosmos-single-view)). Read
[references/cycles.md](references/cycles.md) before a cycle, an export, a verdict or a scheduled Outer loop question.

### Benchmarks

Reads: run them yourself. `pai flywheel bench list`, `pai flywheel bench show <suite>` (`--scenes`) and
`pai flywheel bench compare <stage>/<RUN_ID> <stage>/<RUN_ID>` (`--subject`). Read the `not comparable` line first:
those runs are never ranked. An `indicative` row is a first look, not a result. Read
[references/bench.md](references/bench.md) before you read a board or say which run is better.

### The judges

The AlpaJudge scores of a bench and the rollout judge (`pai launch rollout-judge --source-run …`) are advisory. Its
agreement check with people is `pai flywheel judge sample|labels|agreement`. Read
[references/judges.md](references/judges.md) before a judge plan, a labels save or an agreement check.

### Evidence profiles

A map measure on a scenario without a map gives `NO_MAP`. A collision or obstacle measure on a scene with no other
road user in the scored window gives `NO_ACTORS`. Such a check has no evidence, so it is never a pass. Tell the owner
to put such scenes in a library of their own. What each command prints for them:
[references/outputs.md](references/outputs.md#evidence-profiles).

### Troubleshooting

| Symptom | Read |
|---|---|
| `no Spec: set [tools.flywheel] spec` | set it in `pai.toml` ([references/setup.md](references/setup.md)); `pai config show` |
| `registry check` exits 4 | a deploy changed a component: gate it, or `pai flywheel registry show <component>` |
| `NO_ACTORS` or `NO_MAP` | that measure has no evidence on the scene, and it blocks GO: "Evidence profiles" above |
| `no steps: its launch ran without --keep-steps` | plan the batch again with `--keep-steps` (`pai-launch`), then mine and review its failures |
| `continue`: `group or others can write it` | tell the owner to run `chmod go-w` on the Spec and its folder; never change it yourself |
| a library batch with launches that did not end OK | plan `pai pipeline library <library> --reuse alpasim-batch/<RUN_ID>`: it reruns only those launches |

Every other message: [references/troubleshooting.md](references/troubleshooting.md).

## Skill rules

- **The owner's decisions.** `registry approve|reject`, `review` and `judge labels` are the owner's (AGENTS.md "Never").
  Show the verdict and the evidence, then give the operator the plan's `start it:` line after the owner decides. Never
  suggest or add `--override` or `--retry`. One exception: the approval of an external run needs `--override`, and its
  text is what the owner said. Never choose a keep, a drop or its reason. Never write a judge label, an outcome, a mode,
  a fault or an event time (not in a `--label`, not in a labels file of `judge labels` or `review --labels`). In
  `pai ui --operate`, only the owner presses Approve, Reject and Save review; never call the page's `/api/`.
- **Values stay out of the chat.** On a suite on PhysicalAI-AV or NVIDIA scenes, the commands print states, verdict
  words, keys, N, counts, flips, scene IDs, metric names, run IDs and each row's time (text and `--json`). Give the
  owner those words; the values are in `pai ui` and on the desktop. Write no such value in the chat, a tracked file, a
  local folder or a text that you plan (a `--note`: the registry reads print such texts as written). Do not fetch the
  files of such a suite into the chat (`aws s3 cp … -` or another read). Never fetch the files marked "always", of
  any suite:
  - a batch's folder: `summary.md`, `summary.csv`, `stats.csv`, `deltas.csv`, `runs.csv`, `runs.json`,
    `report.html`, `gates.json`, `gate.json`, `gate.md`, `consistency.csv`, `run-*.log`;
  - the Flywheel runs: `failures.json`, `generate.json`, `cycle.json`, an improve loop's `verdict.json` and
    `heldout.json` (`pai pipeline show` prints their states), `sample.json` (its strata hold the scorers' status), a
    labels `manifest.jsonl`, `agreement.json`, `samples.jsonl`, `outcomes.jsonl`, or another result file;
  - always: an export's `manifest.jsonl`, a run's `steps/`, a frame and the rollout videos (give the owner the
    paths).
- **Advisory is never a result.** Judge scores, rollout judge outcomes and comfort (`own` measures) decide no
  verdict. Never call one driver better from them alone, and never present them as a gate result or as evidence of
  safe driving. Never write a result as an automation level or a safety claim.
- **One change per gate.** A batch whose `pai runs diff` against its baseline is confounded is not evidence of one
  component: say so to the owner.

## References

- Read [references/concepts.md](references/concepts.md) when the owner asks what the Flywheel or a loop is, or which
  `pai ui` page shows a decision.
- Read [references/setup.md](references/setup.md) before a Spec, the registry init or a scenario library.
- Read [references/gate.md](references/gate.md) before a candidate, a gate or a registry approve or reject.
- Read [references/policy-export.md](references/policy-export.md) before a policy export or a plugin candidate.
- Read [references/mine-review.md](references/mine-review.md) before a mine, a review, `library new` or variants.
- Read [references/cycles.md](references/cycles.md) before a cycle close, an export, a verdict or an Outer loop read.
- Read [references/bench.md](references/bench.md) before a board or a comparison.
- Read [references/judges.md](references/judges.md) before a judge bench, a rollout judge or an agreement check.
- Read [references/outputs.md](references/outputs.md) when a word or line of a command's output is unclear.
- Read [references/troubleshooting.md](references/troubleshooting.md) when a command refuses or a run fails.
- Read [references/limitations.md](references/limitations.md) when the owner asks what the Flywheel cannot do.

## Shared rules

Every skill of this repository ends with these rules, the same text in each. AGENTS.md has the full rules and binds
every agent.

- **Billing.** Never type `--yes`. Run the plan and give the operator its `start it:` line to run: as `! <line>` in
  Claude Code, else in their own terminal. Run the plan's line alone, as printed, in Claude Code guard mode `ask` or
  `auto`, or in Codex guard mode `auto`. Hand a denied start to the operator. Never reach the same result another
  way (`bin/*.sh`, `cdk deploy`, AWS CLI writes), and never retry a denied call another way. Never remove a billing
  guard (`shutdown -h +N`, timeouts).
- **Hand-offs.** Hand over the exact command with the real IDs: resolve them with the read commands and check the
  command with its plan. Never hand over a placeholder (`<run-id>`, `…`, "your run"). Ask for a value that only the
  operator knows (a vehicle's box, their profile); never guess it. Report a failed check with the command that fixes
  it.
- **Secrets.** Never run a secret command or read a secret value. Secrets travel on stdin or in the environment,
  never in argv, a log or the chat.
- **Network.** No public IP and no inbound rule from outside the VPC; people get in through SSM.
- **Confidentiality.** Outputs derived from PhysicalAI-AV stay in the account's private buckets and on the desktop.
  Never copy them to a local folder, another bucket or account, the chat or a tracked file.
- **Licences.** Follow AGENTS.md "Licences": the Cosmos guardrails stay on, no weights in this repository or an image of
  its own, and no NVIDIA image leaves the account (never shared, pushed to another registry or made public).
