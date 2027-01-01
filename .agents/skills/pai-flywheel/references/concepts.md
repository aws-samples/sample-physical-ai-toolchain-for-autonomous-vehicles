# What the Flywheel is, and where the owner sees it

Read this when the owner asks what the Flywheel is or does, which loop a task belongs to, or which page of `pai ui`
shows a state or a decision.

## Explain it simply

When the owner asks what the Flywheel is or does, answer with these four things, in plain words:

1. It records what the owner approved: for each moving part (the AlpaSim version, the NuRec version, the embedding
   model, the Cosmos model, a trained driver) the version that the owner signed off on.
   `pai flywheel registry check` tells when a deploy runs another version.
2. It tests an upgrade before its deploy: the same fixed test scenes run with the approved version and with the
   upgrade, the scores are compared (GO, NO-GO or INCONCLUSIVE), the owner approves or rejects, then deploys.
3. It trains the driver on its failures: run the driver in AlpaSim, collect the scenes where it crashed or left
   the road, a person keeps the failures to train on and drops the others with a reason, AlpaGym trains on them, the
   trained driver is tested again on scenes that it never saw, and the owner approves it only if it is better.
4. It explains a change in a score: each run records what made it (versions, commit, GPU), and `pai runs diff` says
   whether one change explains a difference. Benchmarks compare drivers or models on the same fixed test set.

## The loops and the words

The loops are names for this work:

- The Inner loop is point 3: it trains the driver on its reviewed failures.
- The Outer loop tests the approved driver again on a schedule and mines its new failures.
- The Meta loop is point 2: it gates an upgrade of the harness (the simulator, the reconstructor, a model): before
  its deploy when a run can override its pins (the simulator), else after it.

Use the words of the glossary in [docs/flywheel-ops.md](../../../../docs/flywheel-ops.md#words-used-on-this-page).
Define a term (Spec, component, candidate, gate, harness, artefact, attributable, confounded) when you first use it.

## What the sample has of Flywheel Ops

Flywheel Ops treats models and the harness alike: register a version, gate it against the approved version, update,
and attribute a result to one change. The sample has:

- the run identity and `pai runs diff`;
- the registry of the components that the operator's Spec names;
- harness candidates (a version canary: the new pinned version runs next to the approved one before the deploy);
- batches of a scenario library against the approved version;
- failure mining, which turns an AlpaSim batch into a failure set, and the owner's review, which keeps or drops each
  scene for training;
- a library skeleton, which turns failures or search hits into a scenario library;
- cycle records, which link the runs of one loop iteration from the failure set to the verdict, and the exports,
  which turn the cycle records into training sets of each role;
- benchmarks, which put the runs of one fixed suite side by side (a scenario library, the Alpamayo 2 Edge events or a
  sample set, a `transfer` clip set, an eval set) and compare two runs item by item, only where `pai runs diff` finds
  them comparable.

The registry holds one record per component version in `registry/` of the artifacts bucket of the home GPU region
(the first of `[global] gpu_regions`). A record holds its state, the Spec that judged it and the evidence runs with
their verdict words, never a pin value or a metric value.

The CLI is the reference: `pai flywheel --help`. The operator guide, with a first cycle step by step and what each
part reuses of NVIDIA's tools: [docs/flywheel-ops.md](../../../../docs/flywheel-ops.md). The decisions:
[design](../../../../docs/design/flywheel-ops.md).

## The owner's views in pai ui

`pai ui` shows the same states as the CLI. The owner reads the values there; an agent never reads them from the
page's `/api/` (the guard denies it).

- ☰ Flywheel: the registry, the loops and the decisions.
- A gate's run page, with its Decision panel.
- A review: `#/flywheel/review/<mine-run>`.
- A plugin Policy: the `flywheel-candidate` run page and the Decision panel of the library batch that ran it.
- A policy export: ☰ Flywheel, Datasets (`#/flywheel/export/<name>@v<NNN>`). Each rollout's steps and frames: the
  Steps of the launch's run page.
- Benchmarks (`#/bench`): the board with its History, and a head-to-head per measure and ODD tag with the flips'
  rollouts.
- With `--operate`, its Approve, Reject and Save review start the commands after their plan. Only the owner presses
  them.
