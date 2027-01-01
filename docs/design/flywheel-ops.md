# Design: Flywheel Ops

This record gives the decisions of Flywheel Ops on NVIDIA AlpaSim: its registry, gates, loops and cycle records. For
the steps, see [flywheel-ops.md](../flywheel-ops.md).

### D1. A version is a digest

A Spec component names pins or a Policy artefact, and its version key is the SHA-256 of its resolved values. Pins
hold the values and the registry holds the state ([ADR-006](../adr/ADR-006-one-source-for-pins.md)), so a Spec never
repeats a pin value. A gating library needs a `validation` or `gold` split and a `gate_policy`, so a gate never runs
on training scenes.

### D2. The registry is S3 records

One `record.json` for each version, in the artifacts bucket of the first of `[global] gpu_regions`, serves every GPU
region ([ADR-011](../adr/ADR-011-flywheel-registry.md)). Only the operator's credentials write it, with If-None-Match
or If-Match, so no write replaces a change that it did not read. A record holds no pin or metric value.

### D3. Attribution by `pai runs diff`

`pai runs diff`, the benchmarks and the gate compare `run.json` with one implementation,
`scripts/lineage/run_diff.py`, so they agree on what a version is. A candidate of two components (`--allow-multiple`)
is `confounded`, never approved, because its deploy would move both.

### D4. The metric contract follows AlpaSim

`scripts/flywheel/metric_contract.json` states each gated metric as AlpaSim's evaluation computes it at
`ALPASIM_REF`. A launch with another recorded aggregation makes its group `ERROR`, so no gate reads a metric in
another sense. An AlpaSim upgrade checks the contract again, and a changed metric raises `contract_version`.

### D5. A gate compares against the approved version

`pai flywheel gate` runs the candidate against a batch of the approved live version, by the relative gate of
[safety-evidence D7](safety-evidence.md#d7-relative-gates-a-gate_policy-against-a-baseline-batch). Without an approved
batch on the deployed harness, it first runs one, which bills GPU time. It measures before it applies the policy, so
`--report` gates again with no GPU.

### D6. A harness candidate is a version canary of one component's pins

A candidate records one component's pin values from the committed `pins/`. A run with `HARNESS=<run-id>` takes them
only for `HARNESS_PINS` in `stacks/sfn_runner/stages.py`. So a version is gated before its deploy, and each runner
keeps one code path. A runner script change is deployed first, then gated against the last approved batch by its run
ID.

### D7. A verdict is a record

A NO-GO or FAIL verdict does not fail its run: it is a record that an approval names. An approval takes only PASS or
GO evidence, unless `--override` gives a reason. A `train` batch is never evidence: it is not held out.

### D8. People start the human gates

Approve, reject and review are run commands that a person starts. No role of a run writes `registry/` or a review, so
a run cannot change the state that it is judged by. `pai flywheel registry init` approves the deployed versions, so
the first gate has a baseline.

<a id="d9-r-conf-reads-print-states-n-counts-and-ids-on-physicalai-av-suites"></a>

### D9 (R-CONF). Reads print states, N, counts and IDs on NVIDIA PhysicalAI-AV suites

Outputs made from NVIDIA PhysicalAI-AV data, NVIDIA scenes included, are NVIDIA Confidential Information. Keep them in
the artifacts bucket and on the desktop ([licence notes](../../THIRD_PARTY_LICENSES.md#licence-notes-for-operators)).
So the CLI prints only states, verdict words, N, counts, run IDs and times of such a run, never a metric value or
AlpaSim's result lines. `pai ui` shows the values. `scripts/lineage/sources.py` decides, by key, by name or by the runs
that the data came from, and an unreadable record makes a run confidential.

### D10. The loops run on the stage machines

The three loops run as stage runs, CPU jobs and runner Lambda steps
([the loops](../flywheel-ops.md#the-loops-and-their-commands)). The Outer loop's job writes each artifacts file once
(If-None-Match) and never `registry/` or a review, so it cannot replace evidence or a person's decision.

### D11. Cycle records and exports reuse the run and dataset protocols

A cycle is `cycle.json` of a `flywheel-cycle` run. An export is a dataset version whose rows name their drives, clips,
sources, PII class and split, so `pai data erase` and the split rules reach it ([byo-models](byo-models.md)).

### D12. Benchmarks read the run records

`pai flywheel bench` reads the run folders, with no store of its own. A result on fewer than 10 scenarios is
indicative and changes no state, because the rollouts of one scene are not independent.

### D13. Trainers stay outside the sample

`pai flywheel export` gives a trainer of your own the training set of a
[role](../flywheel-ops.md#the-roles-in-the-sample), and a trained Policy comes back as a driver plugin or an external
Training stage. AlpaJudge's reference-based scores are for evaluation only
([THIRD_PARTY_LICENSES.md](../../THIRD_PARTY_LICENSES.md)).

### D14. The rollout judge is advisory

The judge, NVIDIA Cosmos Reason, is a GPU stage of its own, so another contract judges the same videos without
another simulation. It sees only the camera and map panels, because a judge that reads the scorers' metrics table
only agrees with them. A contract change is another version, with its own agreement check.

### D15. Agreement with people is the judge's evidence

People label a sealed sample blind. The verdict gates on the fail and pass recall of each scorer-status stratum,
because the sample holds more fails than a batch, so precision and kappa read too well. A PASS is evidence only:
`scripts/flywheel/pairs.py` refuses a judge metric above `advisory`.
