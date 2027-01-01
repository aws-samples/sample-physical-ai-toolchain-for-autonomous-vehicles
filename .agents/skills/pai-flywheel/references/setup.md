# Set up the Flywheel and write its libraries

Read this before you write a Flywheel Spec, set up the registry, or write a scenario library (also one for scenes
from the owner's drives).

## The Spec and the registry init

When the owner asks to set up the Flywheel, the agent does steps 1 to 4. Steps 1 and 2 edit files that git does not
track, step 3 is a read and step 4 is a plan. Only the start of step 4 is the operator's.

1. Write the Spec from `scripts/flywheel/flywheel.example.yaml` to a file outside the checkout
   (`~/pai-flywheel/flywheel.yaml`, as in the Quick start of
   [docs/flywheel-ops.md](../../../../docs/flywheel-ops.md#quick-start)) or to a git-ignored file.
   - List the components to track, each with its role and its pin names (`pai pins list`) or
     `artefact: alpagym_run`. A trainer in another repository is `artefact: external_run` with its `stage:`
     (`ext7-<name>`), and `continue:` and `options:` from that trainer's own CLI (its next-round command, which plans
     without `--yes`).
   - Write pin names only, never their values.
   - Leave out each `library:` until the owner has a scenario library with a split and a `gate_policy`: the example's
     libraries are placeholders.
2. Set `[tools.flywheel] spec = "<file>"` in `pai.toml` (`pai config show` shows it).
3. Run `pai flywheel registry check` (a read). Before the init it exits 4: nothing is approved.
4. Run the plan `pai flywheel registry init --region <region>` and give the operator its `start it:` line. The
   operator's run records each deployed version as `approved` with the note "baseline at init". The Policy is
   skipped: it has no deployed version.

## The templates

Every value in these templates is a placeholder. The owner sets the scenes and limits.

- `scripts/flywheel/regression.example.yaml`: a small library on held-out NVIDIA scenes.
- `scripts/flywheel/mine.example.yaml`: mining rules.
- `scripts/flywheel/criteria.example.yaml`: the improve loop's criteria.

## Starter libraries for scenes from your drives

The starter libraries use `scripts/flywheel/own-split.example.csv`, and each has one
[evidence profile](outputs.md#evidence-profiles):

- `own-path.example.yaml`: no map, no tracks. It gates progress and path; its collision gates are
  `mark: not_evaluated`.
- `own-map.example.yaml`: adds the map gates.
- `own-actors.example.yaml`: adds the contact gates and `upper95`.

Their event metrics take `rate_delta` with a margin. Their absolute event gates (`max: 0`) are `advisory`: a
`required` one fails the batch on one chance event.

- Size a library by the [tiers](../../../../docs/flywheel-ops.md#tiers) (smoke, starter, release).
- Give each claimed ODD value its own `upper95` gate (`requirement:` on the gate, `requirements:` on its scenarios):
  an `odd:` tag scopes no gate.
- Spread the scenarios over many drives: the `upper95` bound treats each scenario as an independent trial.

## Pin a scene by its bytes

Pin a scene by `sha256:` in its library scenario. Take the value from the NuRec run's `usdz` output, or from an
AlpaSim run's `scene:<id>` input. The runner stops on other bytes.

- Batches on another scene set are `not comparable: different scene set`.
- A library batch whose scene bytes are not all known only warns
  (`docs/nurec-alpasim-extras.md#scenario-libraries-splits-and-gates`).

## A study on your drives

`docs/own-data-study.md` goes from the rig to a closed cycle. It also tells what a study can claim: development
evidence in simulation and open loop, no SAE J3016 level and no safety case. Give the owner that page. Never write a
result as an automation level or a safety claim.
