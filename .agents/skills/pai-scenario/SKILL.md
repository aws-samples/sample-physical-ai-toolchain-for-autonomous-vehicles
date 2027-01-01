---
name: pai-scenario
description: Write driving scenarios from words with pai scenario - one spec (YAML) or a set of variants, compiled to OpenSCENARIO and OpenDRIVE, checked, previewed in esmini on CPU Batch with a verdict, and bound to the tracks of a NuRec scene of your own for AlpaSim. Use when the owner describes a scenario (a cut-in, a lead car that brakes, a stopped car, a curve), asks for variants of one, which template or field fits, why a spec is refused, to preview a spec or what its preview showed, or which tracks of a scene can play its actors. Not for starting AlpaSim or NuRec (pai-launch), a scenario library batch (pai-pipeline) or code changes (pai-develop).
---

# pai-scenario: scenarios from words

## Purpose

The agent turns the owner's words into a spec (`scenario.yaml`); the CLI does the rest the same way each time.
`pai scenario compile` makes `scenario.xosc`, `map.xodr` and `scenario.json` from a spec, `pai scenario check` checks
a spec or a compiled folder, and `pai scenario bind` proposes a track of a NuRec scene for each actor: these three
commands are offline. `pai scenario preview` (a run command: a billed CPU job on AWS Batch) runs the scenario in
esmini and renders its preview, and `pai scenario show` (a read) gives its verdict. The field table is the reference:
`pai scenario templates --json` gives each field's type, unit, range, tested range, routes and effect.

## When to use

- The owner describes a traffic situation: "a car cuts in from the left", "the lead brakes hard", "a car stands in
  my lane", "the same on a curve".
- Variants of a scenario: N specs that differ in one or two fields.
- A spec fails (`FAIL <field>: …`), or a value is outside the tested range (`WARN <field>: …`).
- Which tracks of a NuRec scene can play the actors of a spec (route a).
- A preview of a checked spec, and what it showed (the verdict, the events, the smallest gap).

## Not for

- Starting AlpaSim, NuRec or `transfer`, and their flags: `pai-launch`.
- A scenario library of AlpaSim runs on Step Functions: `pai-pipeline`.
- A map of a drive for AlpaSim (`pai map check`, `pai map from-path`): `pai-launch`.
- New fields, templates or commands: `pai-develop`.

## Prerequisites

- The CLI from the checkout (`pip install -e .`). No AWS for templates, compile, check and bind: they read and write
  local files only. The preview needs AWS credentials, `[stages.scenario] enabled = true` (`PhysicalAiAutoScenario`)
  and its image: `pai cache fill --fill scenario` (the `pai-ops` skill) after the deploy and after a change of its pins.
- The guide [docs/scenario-builder.md](../../../docs/scenario-builder.md) (the flow, routes a and b, the spec
  fields, what is built) and the AlpaSim side [docs/openscenario.md](../../../docs/openscenario.md).

## Write a spec

1. Run `pai scenario templates --json` once per task. Use only its fields, enums and limits. Start from the nearest
   example of `scripts/scenario/examples/` (`cut_in`, `lead_brake`, `stopped_ahead`).
2. Write the spec to `build/scenarios/<name>.yaml` (git-ignored). `scenario.name` is lower case, a letter or digit
   first. Block mappings, flow mappings (`{k: v}`) and flow list items (`- {name: …}`) parse with both YAML parsers;
   nothing deeper. Write text with a colon or a quote in single quotes (`''` is a quote) and numbers plainly: a spec
   that the two parsers read differently fails.
3. Put the provenance in `scenario.source`: `author: agent`, `model` (your model ID) and `prompt_sha256` (the
   sha256 of the owner's request). It goes into `scenario.json`.
4. Map: `template` (one of the templates), `road` (`lanes`, `length_m`, `lane_width_m`, `curve_radius_m`: a straight
   road or one left curve), `scene` (a NuRec run ID: the scene's own map) or `xodr` (a map under
   `s3://<artifacts-bucket>/datasets/`, for the preview and route a only).
5. Ego: `lane` (1 is the rightmost lane), `start_m`, `speed_mps`. The ego never gets an action (rule below).
6. Actors: `name`, `type` (`car`, `truck`, `bus`), `lane` (`same`, `left`, `right` of the ego lane), `ahead_m`
   (negative is behind), and one of `speed_rel_mps` or `speed_mps`.
7. Events: `actor`, `when` (one of `gap_lt_m`, `time_s`, `after`), `do` (`lane_change` with `to` and `duration_s`,
   `speed` with a target and `duration_s`, `stop` with `decel_mps2`). A car that changes lane must drive there: give
   the lane change a few seconds and the car a speed near the ego's (a little slower when a `gap_lt_m` trigger starts
   the lane change from ahead). A car much slower than the ego moves backwards in the ego's view and slides sideways
   against its nose in the videos. The `cut_in` example overtakes; its 4 s trigger puts the car about 7 m ahead only
   when the ego keeps its speed (the preview's ego does; a recorded drive that speeds up meets it closer).
8. `expect.kind` (`cut_in`, `lead_brake`, `stopped_ahead`, `none`) names what the preview will measure. `look`
   (`weather`, `time_of_day`) and `tags` take the values of the search tag schema.

## Variant sets

- When the owner asks for variants, write N specs, each a whole file with its own name (`cut_in_rel3`,
  `cut_in_t5`). Change one or two fields per variant and keep each in its tested range unless the owner asks
  for more.
- Give each variant one line of rationale (what it tests) in the report and in `scenario.description`. Use the same
  `scenario.source` in each.
- Compile and check each one. Report the variants as a table: name, what differs, PASS or FAIL, warnings.

## Compile and check

- `pai scenario compile build/scenarios/<name>.yaml` writes `build/scenarios/<name>/` (`--out DIR` for another
  folder). `--json` gives the summary as data. Exit 0 on PASS, 2 on FAIL; a FAIL writes nothing.
- `pai scenario check build/scenarios/<name>/` passes only when each file equals the compile of its
  `scenario.yaml`. Change the spec and compile again; never edit `scenario.xosc` or `map.xodr` by hand.
- A `FAIL <field>: …` line names the field to fix. Fix it only in the owner's direction: if the request itself
  fails (a lane that does not exist, an actor beyond the end of the road), say so and offer the nearest value that
  passes. Never change a requested value without saying so.
- A `WARN <field>: …` line passes. Report it: the value is outside the tested range, or a rule (the box overlap at
  the start, the end of the road) needs a look.

## Route a: a scene of your own

- `scenario.route: a` and `map.scene: <nurec-run-id>`. AlpaSim runs the scenario on that scene; the driver under
  test drives the ego along the recorded drive.
- `pai scenario bind build/scenarios/<name>/ --tracks <scene.usdz or sequence_tracks.json>` proposes one track per
  actor that the launch accepts ([the binding rules](../../../docs/openscenario.md#binding-tracks)). A `bind:` entry
  of the spec stays with its actor when it passes. The plan's NuRec run is `map.scene` (`--nurec-run` must be the
  same run). Exit 1 when an actor has no passing track: report the actor and the refused counts, give no launch
  line, and offer another scene or fewer actors.
- Put the binding into the spec (`bind: {Cutter: 4}`), compile and check again, then plan the printed
  `pai launch alpasim` line (pai-launch) after the preview. The compiled folder goes to S3 with the preview.
- Before bind, check where the scene comes from. A scene derived from PhysicalAI-AV is confidential: run bind on
  the desktop from `/mnt/runs`, never on a copy on the operator's computer.

## Route b

- `scenario.route: b` (a road of its own, the camera views path of Cosmos 3, `Cosmos3-Nano-Transfer-Auto`): the
  offline check makes sure that the length holds the Cosmos 3 window. After the preview, `pai scenario show` prints
  its route b line as a plan: a kept preview goes on with `pai launch cosmos3-wsm --scenario-run <preview-run>`, then
  `pai launch cosmos3-auto --wsm-run <wsm-run>`; a preview whose videos show no crash also with
  `pai launch transfer --scenario-run <preview-run>` (the `pai-launch` skill). Say that `look` reaches the prompt and
  captions as a request only.
- To drive a route b scenario in a closed loop, plan this on its succeeded Cosmos 3 (`cosmos3-auto`) run:
  `pai launch alpasim --transfer-auto-run <transfer-auto-run> --driver alpamayo2_edge_1cam`. The AlpaSim runner
  builds the scene from that run's front-wide video, its World Scenario Map (WSM) run and the preview, for Cosmos 3
  (`Cosmos3-Nano-Sim-Auto`, `--renderer sim-auto`, the default) or OmniDreams (`--renderer omnidreams`)
  ([Route B in AlpaSim](../../../docs/scenario-builder.md#route-b-in-alpasim)). Say that the scores are world-model
  scores, not validation scores (NuRec stays the renderer of those), and that the Ego of the preview's videos is the
  recorded path.

## Preview

The guide: [Preview](../../../docs/scenario-builder.md#preview). One preview is one Fargate CPU task, no GPU.

1. Plan it after a PASS check: `pai scenario preview build/scenarios/<name>.yaml` (or the compiled folder). The plan
   runs the same checks as the start, prints what it would upload and submit, writes nothing and ends with its
   `start it:` line: give that line to the operator. A FAIL line exits 2: fix the spec as in "Compile and check".
   A spec with `map.scene` previews on that NuRec scene; `--nurec-run` must be the same run. A spec with `map.xodr`
   needs that map under `datasets/` of the artifacts bucket. A plan that says the job's code is not the checkout's
   needs a deploy first: give the owner the plan `pai infra deploy PhysicalAiAutoScenario` (pai-setup-deploy).
2. After the start, follow its RUN_ID: `pai runs watch scenario/<run-id>`.
3. Read the result only with `pai scenario show <run-id>`: the verdict (its label, kept or not), the smallest gap,
   the time to collision, the event starts, the `videos:` line and a line for each file of the run folder. Report them
   as show prints them. The verdict measures an Ego that does nothing (the threat): a `collision` label is the usual
   result of the examples, not a failure. The `videos:` line says what the videos' Ego, which brakes, met: `transfer`
   and route b take the preview only when it says no crash. Exit 1 is a run that failed or a file that is missing or
   does not parse: report its `failure:` and `FAIL` lines and no verdict.
4. The `next (<route>):` lines are plans (`transfer`, AlpaSim on the scene of route a, Cosmos 3 camera views for route
   b): run the one that the owner picks as a plan (pai-launch). Show prints no `next (Transfer)` and no `next (Route b)`
   line when the videos' Ego still meets an actor: change the spec (more time or room for the Ego) and preview it again.
   A `WARN <route>: the verdict is <label>, not kept` line means that the scenario did not do what the spec expects: say
   so, and offer to change the spec and preview it again. If the owner still wants the next step, run the `next` line
   that show printed as a plan and hand over its `start it:` line.
5. A preview of PhysicalAI-AV data: show prints the label, the number of events and whether the videos show a
   crash, no measured value. Report only that; the values stay in the run folder (`pai ui`, the desktop).

## Skill rules

- **Route a limits.** The spec never scripts the ego: no ego action, no actor named Ego, no event of Ego
  (docs/design/openscenario.md D3). Actors are vehicles only (car, truck, bus): refuse pedestrians, cyclists and
  animals, and say that the subset has no such type. On route a each actor is bound to exactly one passing track.
- **Nearest template.** For a road that no template or `road` field makes (a junction, a roundabout, a ramp, a
  right curve), use the nearest template, and say what differs from the request. Never invent a field.
- **No result before show.** Never report a preview result (an event time, a gap, a time to collision, a verdict)
  before `pai scenario show` has read it. The compile and the check cover the files, not the behaviour; a started
  preview is not a result until its run SUCCEEDED and show exits 0.
- **The preview is schematic.** It draws boxes on lanes. `look` reaches only the Cosmos prompt: it changes neither
  esmini nor the preview, so a request for rain or night changes no compiled file but `scenario.json`.

## References

- [docs/scenario-builder.md](../../../docs/scenario-builder.md): the flow from words to AlpaSim and Cosmos, the
  routes, the spec and its field effects ([Write a spec](../../../docs/scenario-builder.md#write-a-spec)), refuse
  and warn ([Compile and check](../../../docs/scenario-builder.md#compile-and-check)), the binding, the preview
  and its run folder, and its limits.
- [docs/openscenario.md](../../../docs/openscenario.md): how AlpaSim runs a scenario on a scene.
- `pai ui` shows each preview run in ☰ Scenarios (`#/scenarios/<run-id>`): its videos, its verdict and the next plan
  lines, read-only ([pipeline-ui.md](../../../docs/pipeline-ui.md#scenarios-pai-scenario-preview)).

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
