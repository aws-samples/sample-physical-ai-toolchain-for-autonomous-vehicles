# Flywheel Ops on this sample

This page shows how to find a driving model's failures in simulation, train it on them, and decide whether the trained
version is better. You can check an upgrade of the simulator, NVIDIA AlpaSim, in the same way.

You review the failures and approve each version yourself. An agent never does.

| To | Go to |
|---|---|
| Set up the records of versions and approvals | [Quick start](#quick-start) |
| Go once through the whole loop, with every command | [A first flywheel cycle](#a-first-flywheel-cycle-on-nvidia-scenes) |
| Test a driving model on scenes from your own drives | [Starter libraries](#starter-libraries-for-scenes-from-your-drives) |
| Check an upgrade of AlpaSim before you deploy it | [Gate a harness upgrade](#gate-a-harness-upgrade-meta-loop) |
| Train with your own trainer | [A trainer of your own](#a-trainer-of-your-own) |
| Test and approve a driving model that you trained | [Gate a trained driver plugin](#gate-a-trained-driver-plugin-policy) |
| Let a model give an advisory verdict on each video | [The rollout judge](#the-rollout-judge) |

![The data flywheel in six steps: explore, curate and label; generate scenes; simulate; find failures; train; validate. People review the failures and approve the model.](images/flywheel.png)

A GO is a simulation result for development, not evidence that a vehicle is safe
([claims](own-data-study.md#what-a-study-can-claim)). Trained drivers have their own terms
([licence notes](../THIRD_PARTY_LICENSES.md#licence-notes-for-operators)).

For the design, see [design/flywheel-ops.md](design/flywheel-ops.md). Agents use
[`pai-flywheel`](../.agents/skills/pai-flywheel/SKILL.md).

## Quick start

Deploy the toolchain first: do steps 1 to 4 of [Deploy and run](deploy-and-run.md#1-choose-the-parts-you-need).

1. Copy the example of the Spec, the file that lists the components to track, to a folder outside the checkout:

   ```bash
   mkdir -p ~/pai-flywheel
   cp scripts/flywheel/flywheel.example.yaml ~/pai-flywheel/flywheel.yaml
   ```

   In the copy, remove the `library:` lines, because their paths work only inside the checkout. You add your own
   [before the first cycle](#before-the-first-cycle). Keep the components that you want to track.

2. In `pai.toml`, set the path of your Spec:

   ```toml
   [tools.flywheel]
   spec = "~/pai-flywheel/flywheel.yaml"
   ```

3. Record the deployed versions as approved. Later versions are compared with them:

   ```bash
   pai flywheel registry init
   ```

   Check: `pai flywheel registry check` shows each component with pins as approved. The driving model (`policy`) has
   no version until you approve a trained one.

## Words used on this page

- **Owner:** the person who reviews failures and approves versions.
- **Policy:** the driving model.
- **Library:** a file of scenarios to simulate, with the limits that the results must meet.
- **Batch:** one run of a library.
- **Spec:** your file of the components to track and their pins (the versions that this repository fixes).
- **Registry:** each version and its state (`candidate`, `approved`, `rejected`, `retired` or `confounded`).
- **Gate:** a check with a verdict. A library's gates compare a result with your limits. `pai flywheel gate` compares
  a candidate with the approved version on the same library.
- **Held-out:** scenes that no training uses, in the `validation` or `gold` set of your split file.
- **Indicative:** a rate of fewer than 30 items, or a metric of fewer than 10 scenarios. It changes no verdict.

## The loops and their commands

- **Inner loop:** you review the failures of the driving model, and train on them with
  [the improve loop](orchestration.md#the-improve-loop).
- **Outer loop:** a schedule tests the approved Policy again and collects its failures. It is off by default, and each
  start bills one library batch ([turn it on](orchestration.md#the-scheduled-outer-loop),
  [what bills](cost-model.md#the-scheduled-outer-loop)).
- **Meta loop:** you [check an upgrade of the simulator](#gate-a-harness-upgrade-meta-loop) before you deploy it.

```mermaid
flowchart LR
    sched(["EventBridge Scheduler<br/>[tools.flywheel] schedule = true"])
    subgraph orch["PhysicalAiAutoOrchestration (Step Functions)"]
        outer["pai-auto-flywheel-outer"]
        lib["pai-auto-alpasim-library"]
        loop["pai-auto-improve-loop"]
    end
    plib["pai pipeline library"]
    mine["pai flywheel mine"]
    review{{"Owner: pai flywheel review"}}
    improve["pai pipeline improve"]
    gen["pai flywheel generate<br/>Cosmos variants"]
    close["pai flywheel cycle close"]
    cand["pai flywheel candidate create"]
    gate["pai flywheel gate<br/>GO, NO-GO or INCONCLUSIVE"]
    decide{{"Owner: pai flywheel registry<br/>approve or reject"}}
    reg[("registry/<br/>artifacts bucket")]

    sched --> outer
    outer -->|"the approved Policy's library"| lib
    plib --> lib
    lib --> mine
    outer -.->|"mines and records the cycle"| close
    mine --> review --> improve --> loop --> close
    review -.-> gen -.-> close
    cand --> gate --> decide --> reg
    reg -->|"with --baseline approved"| plib
```

## The roles in the sample

Each component of the [Spec](../scripts/flywheel/flywheel.example.yaml) has a role. The Policy drives, the Selector
finds data, the Generator (NVIDIA Cosmos) makes data, and the Verifier judges results as advice only. The simulator,
reconstructor, converters and evaluation code are the **harness**.

## Before the first cycle

Do the [Quick start](#quick-start) first. The folder of your Spec is `<dir>` below.

1. In `pai.toml`, check that `[stages.orchestration]` has `enabled = true`, as in the example. If you change it, deploy
   again with `pai infra deploy --all`.

2. Copy the examples next to your Spec:

   ```bash
   cp scripts/flywheel/regression.example.yaml ~/pai-flywheel/regression.yaml
   cp scripts/alpasim_split.example.csv ~/pai-flywheel/split.csv
   cp scripts/flywheel/criteria.example.yaml ~/pai-flywheel/criteria.yaml
   cp scripts/flywheel/mine.example.yaml ~/pai-flywheel/mine.yaml
   ```

   All scenes and limits in them are placeholders. Set your own:

   | File | What you set |
   |---|---|
   | `regression.yaml` | The scenarios to test on, and the limits that the results must meet |
   | `split.csv` | Which drives are for training (`train`) and which for testing (`validation`, `gold`) |
   | `criteria.yaml` | What the trained model must reach |
   | `mine.yaml` | What counts as a failure |

3. In `regression.yaml`, set `split: split.csv`. In the Spec, set `library: regression.yaml` on `simulator` and
   `library: policy.yaml` on `policy`. You make `policy.yaml` in the next section.

## A first flywheel cycle on NVIDIA scenes

This cycle tests NVIDIA Alpamayo on NVIDIA's scenes, trains it on its failures with NVIDIA AlpaGym, and compares the
two. Do [Before the first cycle](#before-the-first-cycle) first. For what bills, see [Per run](cost-model.md#per-run).

Third-party licences apply, [NVIDIA's dataset terms](../THIRD_PARTY_LICENSES.md#nvidia-dataset-terms) in particular.

1. **Choose the scenes.** In `split.csv`, put the scenes to train on under `train` drives and the scenes to test on
   under `gold` drives. In `regression.yaml`, list the `gold` scenes, each with the `uuid` of its row in AlpaSim's
   `data/scenes/clip_catalog.csv`. Then copy the library for the Policy:

   ```bash
   cp <dir>/regression.yaml <dir>/policy.yaml
   ```

2. **Test the model before the training.** Run the library, and read its verdict in `pai ui` when it ends:

   ```bash
   pai pipeline library <dir>/regression.yaml
   ```

   If the gates pass, record the batch as evidence for the deployed simulator. The first command marks its version,
   `<live-key>`, with `*`:

   ```bash
   pai flywheel registry show simulator
   pai flywheel registry approve simulator <live-key> --evidence alpasim-batch/<baseline-run-id>
   ```

3. **Find failures.** Copy `regression.yaml` to `<dir>/train.yaml`. In the copy, list the `train` scenes, set
   `set: train`, and remove `gates:` and `gate_policy:`
   ([libraries](nurec-alpasim-extras.md#scenario-libraries-splits-and-gates)). Run it:

   ```bash
   pai pipeline library <dir>/train.yaml
   ```

   When it ends, collect its failures:

   ```bash
   pai flywheel mine alpasim-batch/<train-run-id> --rules <dir>/mine.yaml
   ```

4. **Review the failures.** Watch each failure in `pai ui`. Keep the scenes to train on, and drop the others with a
   reason (`--help` lists them). Do not put a result value of NVIDIA scenes in a `note`.

   ```bash
   pai flywheel review flywheel-mine/<mine-run-id> --keep <scene> --drop <scene>:benign-trigger
   ```

   Decide every scene, because an undecided one blocks the training. A later review replaces the first, so give every
   decision and label again.

   Optional: to label single rollouts (one simulated drive each), write one line for each into `<dir>/labels.jsonl`,
   and add `--labels <dir>/labels.jsonl`. `video_s` is the second of the event in the video:

   ```json
   {"launch": "alpasim/<run-id>", "rollout": 0, "outcome": "fail", "mode": "stall", "fault": "ego", "video_s": 6.5}
   ```

   [`contract.json`](../scripts/rollout_judge/contract.json) lists the values of `outcome` and `mode`. Only a `fail`
   takes a `mode` and a `fault`, which is `ego` or `unclear`.

5. **Train.** In `criteria.yaml`, uncomment the held-out criterion. Give the number of training steps with `--steps`.
   Without `--steps` or `--experiment`, AlpaGym runs a smoke test that says nothing about the driver.

   ```bash
   pai pipeline improve --mine-run flywheel-mine/<mine-run-id> --criteria <dir>/criteria.yaml --eval-library <dir>/regression.yaml --steps <N>
   ```

6. **Read the verdict** on the training scenes. `<execution>` is the name of the improve loop's execution:

   ```bash
   pai pipeline show <execution>
   ```

   Then test the trained model on the held-out scenes
   ([verdict](orchestration.md#the-verdict-against-declared-criteria)):

   ```bash
   pai flywheel verdict <execution> --eval-library <dir>/regression.yaml
   ```

7. **Compare** the base driver with the trained Policy:

   ```bash
   pai flywheel bench compare alpasim-batch/<heldout-run-id> --subject alpamayo1_5 --subject alpamayo1_5@alpagym:<alpagym-run-id>
   ```

8. **Close the cycle.** This records its runs and its result: `PASS` is GO, `FAIL` is NO-GO, and `PENDING` means that
   the held-out test of step 6 is missing.

   ```bash
   pai flywheel cycle close <execution> alpasim-batch/<heldout-run-id> flywheel-review/<review-run-id>
   pai flywheel cycle list
   ```

9. **Approve the trained Policy.** Add `{driver: alpamayo1_5, alpagym_run: <alpagym-run-id>}` to `drivers:` of
   `policy.yaml`, raise its `version`, and run it. If its gates pass, you can approve the Policy.

   ```bash
   pai pipeline library <dir>/policy.yaml
   ```

   ```bash
   pai flywheel registry approve policy alpagym/<alpagym-run-id> --evidence alpasim-batch/<policy-run-id>
   ```

A trained Policy runs only as the four-camera driver `alpamayo1_5`. For your own scenes, see
[own-data-study.md](own-data-study.md).

## Starter libraries for scenes from your drives

What you can measure depends on what your scenes hold. Copy the library that fits and the example split
[`own-split.example.csv`](../scripts/flywheel/own-split.example.csv), and replace the placeholders:

| Your scenes have | Copy | It measures |
|---|---|---|
| No map and no tracks of other road users | [`own-path.example.yaml`](../scripts/flywheel/own-path.example.yaml) | Progress, and how well the driver follows the path |
| A map | [`own-map.example.yaml`](../scripts/flywheel/own-map.example.yaml) | The same, and leaving the road or its lane |
| Tracks of other road users ([how to add them](nurec-alpasim-extras.md#17-auto-label-tracks-in-a-scene-from-your-drives-pai-launch-nurec---autolabel-run)) | [`own-actors.example.yaml`](../scripts/flywheel/own-actors.example.yaml) | Progress, the path, and collisions |

What a scene holds is its evidence profile. Keep one profile in each library, because a metric that a scene cannot give
(`NO_MAP`, `NO_ACTORS`) blocks the comparison with a baseline.

### Tiers

How many scenarios you need depends on what the result must show. A comparison with a baseline needs 10 pairs of
rollouts or more for each metric, and a small library can give NO-GO for an unchanged driver. Use 3 or fewer windows of
each drive.

| Tier | Held-out scenarios | Rollouts × repeats | Gates |
|---|---|---|---|
| Smoke, never decides | 3–5 | 1 × 1 | `mark: advisory` |
| Starter, the first cycle | 30+ in `gold` from 10+ drives, 10–20 in `validation` | 3 × 1 | `mean` limits `required` |
| Release, a rate below 5 % with no event | 59+ for each evidence profile and ODD value, from 20+ drives | 3 × 1 | `upper95` `required` |

For each ODD (operational design domain) value, give its scenarios `requirements: [<id>]` and add an `upper95` gate
with `requirement: <id>`. A library of more than about 35 scenarios × drivers needs `--max-parallel 4` or more.

### The split

Split by whole drives: about 60–70 % in `train`, 10–15 % in `validation` and 20–25 % in `gold`. The windows and
Cosmos variants of a drive go in its set. Keep one sealed gold set for the study.

### The benchmark of a study

`pai flywheel bench` compares the runs of one suite: a library version, an open-loop sample set for Alpamayo 2 Edge, or
the NVIDIA Omniverse NuRec runs of one input. On NVIDIA PhysicalAI-AV data, it prints only states and counts, and
`pai ui` shows the values.

```bash
pai flywheel bench show own-path@<version>
pai flywheel bench list --kind reconstruction
```

## Gate a harness upgrade (Meta loop)

Test another version of AlpaSim against the approved one before you deploy it. For the change of the version itself, see
[the pins guide](pinned-dependencies.md#gate-a-component-of-the-flywheel-spec-before-the-deploy).

1. On a branch, change and commit the pin (`pai pins show <NAME>` lists the steps). Then make the candidate:

   ```bash
   pai flywheel candidate create simulator
   ```

2. Switch back to the deployed commit, and compare the candidate with the approved version. The gate prints GO, NO-GO or
   INCONCLUSIVE:

   ```bash
   pai flywheel gate simulator --candidate flywheel-candidate/<candidate-run-id>
   ```

3. Approve the candidate, or reject it with `pai flywheel registry reject` and a `--note`. You can also decide in
   `pai ui --operate`.

   ```bash
   pai flywheel registry approve simulator <version-key> --evidence flywheel-gate/<gate-run-id>
   ```

4. After an approval, merge the branch and deploy:

   ```bash
   pai infra deploy PhysicalAiAutoBase
   ```

You cannot gate a changed runner script or the NuRec images before the deploy. Deploy the change, run the component's
library with `--baseline alpasim-batch/<approved-batch-run-id>`, and then approve or reject the deployed version. The
simulator gate runs only on AlpaSim's EC2 backend.

## A trainer of your own

Export the failures that you kept in a review, and train on them with your own code. The export takes only NuRec scenes
of your drives or of a dataset from `pai data import`, never NVIDIA scenes or PhysicalAI-AV data. Read the licence of an
imported dataset before its scenes go to your trainer ([licences](../THIRD_PARTY_LICENSES.md)).

1. **Keep what the driver saw and did.** Run a train library over your scenes with `--keep-steps`, from your computer
   ([what it keeps](nurec-alpasim-extras.md#18-the-steps-of-a-rollout-pai-launch-alpasim---keep-steps)):

   ```bash
   pai launch alpasim-batch <dir>/own-train.yaml --keep-steps
   ```

2. **Collect and review the failures,** as in steps 3 and 4 of
   [the first cycle](#a-first-flywheel-cycle-on-nvidia-scenes).

3. **Export.** A row from your drives has the PII class `unredacted`: its frames can show faces and number plates.
   Confirm the export with `--allow-unredacted`.

   ```bash
   pai flywheel export policy --review flywheel-review/<review-run-id> --name <name> --criteria <dir>/criteria.yaml --eval-library <dir>/regression.yaml
   ```

4. **Train.** The export prints `DATASET=` and `DATASET_REF=`. With your credentials, your trainer opens the version
   with `open_version(get, <key of DATASET=>, expect_sha256=<hex of DATASET_REF>)` of
   [`policy_failures.py`](../scripts/flywheel/policy_failures.py). `check_steps(get, row)` checks each row, and refuses
   one of an expired run folder.

5. **Test the trained driver** ([next section](#gate-a-trained-driver-plugin-policy)).

`pai data erase` of a drive deletes each export version that holds it. It keeps and lists each Policy candidate that
trained on the drive.

## Gate a trained driver plugin (Policy)

A driving model that you trained yourself runs as a driver plugin: a Python wheel, its weights and the name of its
driver config ([how to make one](nurec-alpasim-extras.md#6-custom-drivers-plugins)). In the Spec, set
`artefact: driver_plugin` on the `policy` component, and raise the `version` of the Spec. The improve loop does not run
on a plugin.

If your trainer starts from Alpamayo weights, keep the licence file and the notices of the base model with your
weights, as the sample keeps `LICENSE.OpenMDW-1.1` and `NOTICE`
([licence notes](../THIRD_PARTY_LICENSES.md#licence-notes-for-operators)).

1. Upload the wheel, the weights and any plugin data as one file each, with its SHA256 checksum
   ([upload](nurec-alpasim-extras.md#operator-upload-and-run)).
2. Make the candidate. `--trained-on` is required: it takes the `DATASET_REF` of the
   [export](#a-trainer-of-your-own) that you trained on. The export must be older than the wheel and the weights. For
   plugin data, a requirements file or GPU types, see `--help`.

   ```bash
   pai flywheel candidate create policy --driver-plugin <wheel-s3-uri> --driver-plugin-sha256 <hex> --driver <name> --driver-weights <weights-s3-uri> --driver-weights-sha256 <hex> --trained-on <DATASET_REF>
   ```

3. Add `{driver: <name>, policy_candidate: <candidate-run-id>}` to the Policy's library, and run it. Then
   approve or reject it.

   ```bash
   pai pipeline library <dir>/policy.yaml
   ```

   ```bash
   pai flywheel registry approve policy flywheel-candidate/<candidate-run-id> --evidence alpasim-batch/<batch-run-id>
   ```

## A trainer in another repository (an external Training stage)

Use this section when the trainer is a repository of its own that writes its runs next to the runs of this one, under
the stage name `ext7-<name>` ([how it writes them](design/external-stages.md)).

1. In the Spec, uncomment the `own-policy` component, and set its `stage:`, `continue:` (the command that plans the next
   training round) and `options:` (the words that you can add to it). `pai flywheel continue` runs that command, so keep
   the Spec and its folder writable by you only.

2. Compare two runs, then plan the next round with a word of `options:`.

   ```bash
   pai flywheel compare ext7-<name>/<run-a> ext7-<name>/<run-b>
   pai flywheel continue ext7-<name>/<run-id> --option <word>
   ```

3. Approve a version. This repository did not test it, so give your reason with `--override`:

   ```bash
   pai flywheel registry approve own-policy ext7-<name>/<run-id> --evidence ext7-<name>/<run-id> --override "<why>"
   ```

## The rollout judge

The rollout judge, NVIDIA Cosmos Reason (`nvidia/Cosmos-Reason2-8B`), watches the video of each simulated drive and
writes an outcome, as advice only: pass, fail or cannot tell.

1. Set `[stages.rollout-judge] enabled = true` in `pai.toml`. Deploy, and put the model and NVIDIA Cosmos Guardrail
   (`nvidia/Cosmos-Guardrail1`) in the shared cache. Without the guardrail, the judge's notes are empty.

   ```bash
   pai infra deploy PhysicalAiAutoRolloutJudge
   pai cache fill --models cosmos_reason2_8b,cosmos_guardrail1 --fill models
   ```

2. Judge a batch or the failures of a mine run:

   ```bash
   pai launch rollout-judge --source-run alpasim-batch/<batch-run-id>
   ```

   Read the outcomes in `outcomes.jsonl` of the run folder.

3. Check that a frame that the judge saw shows the camera and map panels but not the metrics table. If not, correct
   `layout` in [`contract.json`](../scripts/rollout_judge/contract.json) and deploy `PhysicalAiAutoBase`.

### The judge's agreement check with people

This check shows how often the judge agrees with your own labels. The judge stays advisory, also after a PASS. Labels
of NVIDIA scenes and of PhysicalAI-AV data are [confidential](#what-stays-with-people).

1. Draw a sample before anyone reads an outcome of the judge. About 80 % of `--n` counts for the `min_items` of
   step 3.

   ```bash
   pai flywheel judge sample alpasim-batch/<batch-run-id> --n 150 --seed <s> --name <name>
   ```

   Then let the judge watch the sample:

   ```bash
   pai launch rollout-judge --source-run flywheel-label-sample/<sample-run-id>
   ```

2. Copy the sample's `labels.template.jsonl` (`pai runs files`). Watch each video with the metrics table covered, and
   fill in `pass`, `cannot-tell`, or `fail` with a mode and a fault. Save the labels:

   ```bash
   pai flywheel judge labels flywheel-label-sample/<sample-run-id> --labels /abs/labels.jsonl
   ```

3. Judge the sample again, to see how often the judge changes its own answer:

   ```bash
   pai launch rollout-judge --source-run flywheel-label-sample/<sample-run-id> --no-reuse
   ```

   Then set your limits in a copy of
   [`judge-criteria.example.yaml`](../scripts/flywheel/judge-criteria.example.yaml), and compare. The first argument is
   the `DATASET_REF=` that step 2 printed:

   ```bash
   pai flywheel judge agreement verifier-labels/<name>@v<NNN>#sha256:<hex> --judge-run rollout-judge/<judge-run-id> --repeat-run rollout-judge/<repeat-run-id> --criteria /abs/judge-criteria.yaml
   ```

## What stays with people

- **Confidential results.** Results on NVIDIA scenes and PhysicalAI-AV data, imported copies included, are confidential.
  So are judge samples, labels and agreement runs that are not on your own NuRec scenes. Do not copy a result value into
  a document, a ticket or a chat. `pai launch alpasim-batch`, `pai flywheel gate` and `pai flywheel verdict` also write
  their results into `build/` of the checkout. If you export results, your own licence agreement with NVIDIA applies
  ([dataset terms](../THIRD_PARTY_LICENSES.md#nvidia-dataset-terms)).
- **Licences.** A model trained on Cosmos (`nvidia/Cosmos-Transfer2.5-2B`) outputs carries the attribution "Built on
  NVIDIA Cosmos". A checkpoint trained on PhysicalAI-AV stays in the artifacts bucket
  ([licences](../THIRD_PARTY_LICENSES.md)).
- **The organisation** decides who approves and who reads your frames. Its legal team checks the terms for training
  on generated data ([rollout](organisation-rollout.md)).
