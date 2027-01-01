# The scenario builder

Describe a traffic situation in words ("a faster car overtakes and cuts in close ahead"), and get a scenario that a
simulator can run.

1. [Write a spec](#write-a-spec), a short file that describes the situation. A coding agent can write it from your words
   with the `pai-scenario` skill.
2. [Compile and check](#compile-and-check) it. This makes OpenSCENARIO and OpenDRIVE files on your computer.
3. [Preview](#preview) it: a schematic video, and a verdict on what happened.
4. Use it on one of the routes below.

## Routes

Choose what you want to do after the preview, and set `scenario.route` in the spec:

| To | `route` | Go to |
|---|---|---|
| See the preview only | `preview` (the default) | [Preview](#preview) |
| Test a driving model with this traffic in a 3D scene that was rebuilt from a drive (NVIDIA Omniverse NuRec) | `a` | [Bind tracks for route A](#bind-tracks-for-route-a) |
| Make camera videos of the scenario on a generated road, with NVIDIA Cosmos 3, and then drive in them | `b` | [Route B](#route-b-a-road-of-its-own-to-cosmos-3-camera-views) |
| Turn the front video of the preview into a street video, with NVIDIA Cosmos | Any | [`transfer` of a preview](#transfer-of-a-preview) |

On routes A and B, the simulator is NVIDIA AlpaSim.

## Write a spec

Start from one of the three examples in `scripts/scenario/examples/`. `pai scenario templates --json` lists each field
that you can use, with its type, unit, range, routes and effect. This is a short form of
[cut_in.yaml](../scripts/scenario/examples/cut_in.yaml):

```yaml
scenario: {name: cut_in, description: A faster car overtakes and cuts in close ahead, length_s: 14}
map: {template: straight_2lane}
ego: {lane: 1, start_m: 50, speed_mps: 15}
actors:
  - {name: Cutter, type: car, lane: left, ahead_m: -1.5, speed_rel_mps: 2}
events:
  - {name: CutterCutsIn, actor: Cutter, when: {time_s: 4}, do: lane_change, to: ego_lane, duration_s: 5}
```

- `map` is a `template` (`straight_2lane`, `straight_3lane`, `curve_2lane`), a `road`, a NuRec `scene` or an `xodr`
  under `s3://<artifacts-bucket>/datasets/`.
- `ego` is the vehicle under test. Lane 1 is the rightmost lane.
- `actors` are cars, trucks or buses, placed relative to the ego.
- `expect` is what the preview measures ([The verdict](#the-verdict)). `look` changes the Cosmos prompt only.
- Put text with a colon or a quote in single quotes, and write numbers plainly (`10`, not `010`).

## Compile and check

Compile the example spec to `build/scenarios/cut_in/`, then check the folder:

```bash
pai scenario compile scripts/scenario/examples/cut_in.yaml
pai scenario check build/scenarios/cut_in/
```

Check: both commands print a `PASS` line. A failed field prints `FAIL <field>: …` and writes nothing.

The folder holds `scenario.yaml`, `scenario.xosc`, `scenario.json` and, for a `template` or `road` map, `map.xodr`. To
change a scenario, change the spec and compile again. Do not edit the XML, because the check fails when a file differs
from the compile of its spec.

## Bind tracks for route A

In a NuRec scene, the other vehicles follow their recorded paths, or *tracks*. On route A, each actor of your scenario
takes over one of these tracks.

1. In the spec, set `scenario.route: a` and `map.scene: <nurec-run-id>`, and compile it.
2. Let the tool propose a track for each actor. Do this on the desktop, and read the scene from `/mnt/runs`, never from
   a copy:

   ```bash
   pai scenario bind build/scenarios/<name>/ --tracks <scene.usdz>
   ```

   Check: it prints the `--openscenario-tracks` value, such as `Cutter:4`. On `FAIL no passing track`, pick another
   scene. An actor can get a track of another vehicle type, so check the proposal.

3. Put the tracks into the spec, for example `bind: {Cutter: 4}`. Compile it again, and [preview](#preview) it.
4. Run the `pai launch alpasim` line that `pai scenario show` prints.

A scene without a map (`map.xodr`) has no preview. In place of steps 3 and 4, put the tracks into the spec and compile
it, upload `build/scenarios/<name>/scenario.xosc` under `s3://<artifacts-bucket>/datasets/`, and launch it with
`--scene-map` ([Running it](openscenario.md#running-it)).

## Preview

Third-party licences apply, [NVIDIA's dataset terms](../THIRD_PARTY_LICENSES.md#nvidia-dataset-terms) in particular.

The preview runs the compiled scenario in esmini on CPU and makes schematic videos: boxes on the road of the map.

### Run a preview

Each preview is one AWS Batch job on On-Demand Fargate ([limits.md](limits.md#scenario-preview-physicalaiautoscenario),
[cost-model.md](cost-model.md)). The stack has no standing cost except the storage of its image.

1. Once: in `pai.toml`, check that `[stages.scenario]` and `[tools.cache-fill]` have `enabled = true`, as in the
   example. If you change one, deploy again:

   ```bash
   pai infra deploy --all
   ```

2. Once: build the image of the preview job:

   ```bash
   pai cache fill --fill scenario
   ```

   Check: `pai cache status` shows `SUCCEEDED`.

3. Start the preview:

   ```bash
   pai scenario preview scripts/scenario/examples/cut_in.yaml
   ```

   Check: the start prints `RUN_ID=<run-id>`.

4. Follow the run, then read it:

   ```bash
   pai runs watch scenario/<run-id>
   pai scenario show <run-id>
   ```

   Check: `pai scenario show` prints the verdict, a `videos:` line and the plans of the next steps.

If you change `scripts/scenario/` or a file that it loads, the plan of a preview refuses until you deploy
`PhysicalAiAutoScenario` again.

For a preview of NVIDIA PhysicalAI-AV data, or of a NuRec scene whose run names no dataset or clip source,
`pai scenario show` hides the measured values. Read them on the desktop.

### The verdict

The verdict says what a driver that does nothing would meet: the ego keeps its path and speed. In the videos, the ego
brakes for an actor ahead. The verdict is the first label that applies:

1. `missed`: an event never started.
2. `collision`: the ego box and an actor box overlap. It is the usual result of a long `lead_brake` scenario.
3. `missed`: the situation of `expect.kind` did not happen.
4. `close_call`: the time to collision or the gap fell below the thresholds of `expect`.
5. `met`: the situation happened, without a close call.

A preview with any label except `missed` is *kept*. After `missed`, change the spec and preview it again. Route B takes
only a kept preview. Route B and Cosmos take a preview only when its videos show no crash, which the `videos:` line of
`pai scenario show` says. `pai scenario templates --json` lists the thresholds, which `expect` can change.

## `transfer` of a preview

`pai launch transfer --scenario-run <preview-run-id>` runs Cosmos (`nvidia/Cosmos-Transfer2.5-2B`) on the preview's
front video, on an EC2 GPU instance ([cost-model.md](cost-model.md)). With an `xodr` map, the outputs follow the terms
of that map's source:

```bash
pai launch transfer --scenario-run <preview-run-id> --preset sim2real
```

Check: the plan names the preview run, the controls and the source of the prompt.

## Route B: a road of its own to Cosmos 3 camera views

Route B makes the seven Cosmos 3 camera views of a scenario with no recording. It needs
`[stages.cosmos3] enabled = true`. `cosmos3-wsm` runs on one GPU, and `cosmos3-auto` on an 8-GPU instance
([limits.md](limits.md), [cost-model.md](cost-model.md)).

1. Set `scenario.route: b` and a `template` or `road` map. Compile and preview the scenario.
2. Make the World Scenario Map (WSM) controls of a kept preview:

   ```bash
   pai launch cosmos3-wsm --scenario-run <preview-run-id>
   ```

   Check: the plan names the preview run. Start it, and wait until it succeeds.

3. Make the camera views (`nvidia/Cosmos3-Nano-Transfer-Auto`):

   ```bash
   pai launch cosmos3-auto --wsm-run <wsm-run-id>
   ```

   Check: the plan names the WSM run and the captions.

Each caption is the description and `look`, and Cosmos Guardrail (`nvidia/Cosmos-Guardrail1`) checks it. A property
that the preset sets, such as the weather, replaces its `look` value. To give your own captions, use `--captions-s3`.

### Route B in AlpaSim

The front-wide view of a route B run becomes the scene of a world-model renderer: Cosmos 3 (`--renderer sim-auto`, the
default) or NVIDIA OmniDreams (`--renderer omnidreams`). The AlpaSim instance builds the scene on each run
([design](design/generative-simulation.md#d49-the-scene-of-a-route-b-scenario-built-on-the-alpasim-instance)):

```bash
pai launch alpasim --transfer-auto-run <transfer-auto-run-id> --driver alpamayo2_edge_1cam
```

Check: the plan's `renderer` line names `sim-auto`, and its `scenes` line names the Cosmos 3 run.

Only the one-camera drivers take the scene: `vavam`, `alpamayo1_5_1cam`, `alpamayo2_edge_1cam` and, with
`--renderer omnidreams`, a one-camera driver plugin. The scores are world-model scores, not validation scores. For the
checks, see [checks after deployment](design/generative-simulation.md#checks-after-deployment-route-b-scenes).

## Limits

- Vehicles only, on one road with one direction of travel and no junction.
- The actors do not react to the driver under test.
- Route B in AlpaSim uses the first preset of the Cosmos 3 run. Its scores stop where the driver leaves the path of
  the videos.
- Batch items and `pai pipeline run` do not take `--transfer-auto-run`.
