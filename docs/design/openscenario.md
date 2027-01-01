# Design: OpenSCENARIO scenarios in NVIDIA AlpaSim

This record covers how NVIDIA AlpaSim plays an OpenSCENARIO XML file. Before the AlpaSim wizard, esmini runs the file,
and `scripts/openscenario.py` writes the agent trajectories into the scene's bound tracks. For the steps, see
[openscenario.md](../openscenario.md).

## Design

### D1. OpenSCENARIO XML 1.0–1.3, not DSL

A concrete XML scenario has fixed positions, speeds and triggers, which matches AlpaSim's replay of one trajectory per
agent.

### D2. esmini runs before the rollout

esmini computes the agent trajectories before the rollout, so the agents follow the script, open loop, and the
converter only maps esmini's rows to tracks.

### D3. The ego is the recorded drive, each agent a track

The driver under test controls the ego, so the checker refuses ego actions. NVIDIA Omniverse NuRec draws only what it
reconstructed, so each agent binds to a moving vehicle track of the scene
([binding rules](../openscenario.md#binding-tracks)).

### D4. One start source

The scene preparation and the converter read the same `START_OFFSET_US`, and agents are placed relative to `Ego`, so a
file does not depend on where the drive starts.

### D5. One esmini pass

`resolved.xosc` gives esmini the scene's `map.xodr`, the logged ego path and each track's cuboid as its box, so
esmini's distances match AlpaSim's collision boxes.

### D6. One frame, with checks

esmini runs with `--ignore_odr_offset`, and `scripts/map_check.py` refuses a `+lat_0`/`+lon_0` geoReference, so agents
are in AlpaSim's frame. It also refuses geometry other than `line` and `arc`, and the checker refuses `<border>` lanes,
so agents go only on lanes that AlpaSim reads.

### D7. Replay traffic and NuRec only

CATK and `track_idm` would change the scripted agents, and NuRec draws the rewritten tracks, so the launch takes only
`TRAFFIC=replay`, `EGO=closed` and `RENDERER=nurec`. It refuses a `WIZ_EXTRA` key of the start, timing, traffic,
physics or tracks, which would put the agents out of step without an error.

### D8. On the instance, esmini without network

Outputs made from NVIDIA PhysicalAI-AV data, NVIDIA scenes included, are NVIDIA Confidential Information. Keep them in
the artifacts bucket and on the desktop ([licence notes](../../THIRD_PARTY_LICENSES.md#licence-notes-for-operators)).
The instance builds esmini and never pushes it. esmini runs without network, and its output goes to files, never the
runner log, which `bin/run-gpu.sh` streams to the operator.

### D9. A library scenario: a scene, a file, a binding

A batch or library item ([safety-evidence.md](safety-evidence.md) D1) has one scene, `traffic: replay`,
`renderer: nurec` and no `length_s`, because the file's `StopTrigger` sets the length.

### D10. One checker, twice

The file check needs no scene, so `bin/run-gpu.sh` runs it before a GPU starts. The scene checks run on the instance
before the clone. On Step Functions only the instance checks the file's content, so a bad file costs the launch time.

### Subset

The checker accepts only these, in at most 1 MiB, and names the path of the rest:

- `revMajor="1"`, `revMinor` 0–3, no catalogs.
- One `Ego` without actions, and bound `Vehicle` agents.
- Init: one `TeleportAction` (`RelativeLanePosition` to `Ego`) and an optional `step` `SpeedAction`.
- Story: `SpeedAction` (`step`, `linear` or `sinusoidal`) and `LaneChangeAction` (`RelativeTargetLane`).
- Conditions: `SimulationTimeCondition`, `RelativeDistanceCondition` and `StoryboardElementStateCondition`.
- `StopTrigger`: one `SimulationTimeCondition`, `greaterThan` or `greaterOrEqual`. Write one file per variant, not a
  `ParameterValueDistribution`.

## Limits

esmini compiles in `ControllerALKS_R157SM` (EUPL-1.2). The AlpaSim instance builds it (D8), and with
`[stages.scenario] enabled = true`, `pai cache fill --fill scenario` builds it into your private ECR. Confirm both uses
with your legal team ([organisation rollout](../organisation-rollout.md#licences-and-legal)).

## Checks after deployment

Each check bills a GPU instance. On a NuRec scene with a map, the agents show at their scripted poses, and a driver
that does not brake behind `Lead` collides.

## Appendix: upstream facts at the pins

### What AlpaSim gives at `ALPASIM_REF`

A track is static unless its flags hold `CONTROLLABLE`. AlpaSim drops tracks shorter than 3 s. Sources:
https://github.com/NVlabs/alpasim and https://github.com/esmini/esmini.
