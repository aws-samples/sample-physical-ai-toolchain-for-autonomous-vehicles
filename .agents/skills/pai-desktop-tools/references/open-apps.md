# Open the apps on the DCV screen

Read this when you plan `pai desktop open`, follow an app's log, or the plan refuses.

AlpaSim driving, the NuRec viewer, world-model driving, Lichtblick, rerun, FiftyOne and a desktop page in Firefox open
on the desktop's DCV screen, where the operator watches them. Keys reach a window after a click on it in the DCV tab.
Starting one is the operator's. The agent resolves the inputs ([find-inputs.md](find-inputs.md)) and runs the plan.

## The plan

`pai desktop open alpasim-drive --nurec-run ID [--experiment E] [--map NAME|SHA] [--start-offset-us US] [--ego-box L,W,H,X] [-- OVERRIDES]`
is the plan of AlpaSim driving on a scene of your own. `--scene clipgt-<uuid>` drives an NVIDIA scene instead of
`--nurec-run`. The other apps: `nurec-view --nurec-run ID`, `lichtblick`, `rerun`, `fiftyone [DATASET]`,
`browser http://localhost:PORT/` and `sim-auto-drive` (below). The words after `--` are alpasim-drive's wizard
overrides.

- Without `--yes` the command is the plan. It resolves the scene: the run's `last.usdz`, or with `--experiment`
  another of its scenes, which the plan lists.
- For alpasim-drive, it also resolves the map, the start offset and, for a scene without `rig_bbox`, the vehicle
  override, from the newest AlpaSim run on that scene. `--map`, `--start-offset-us` and `--ego-box` override them. For
  an NCORE_OUT sequence it takes the first rig pose and `SHIFT_US`.
- `--map` takes an `.xodr` under the artifacts bucket's `datasets/` (its folder or file name, its path under
  `datasets/` or its sha256) or an `s3://` URI, also the `map.xodr` of a dataset import under `maps/`.
- `--ego-box` is the vehicle's box in metres: length, width, height, and its centroid x minus half the length. Only
  the operator knows it.
- The plan prints what it resolved and runs `pai-gui check APP …` on the desktop (display, installed, stale tools, ego
  box).
- When the check passes, the plan prints `start it: pai desktop open … --yes` and
  `or in a terminal on the desktop: pai-gui …`, both with the resolved values. Hand over the first. The app starts
  detached, and the command follows its log (and driver.log) until the app exits, with its exit status. Ctrl-C stops
  following and the app runs on; `--no-follow` returns at once. The second line is for a terminal in the DCV session.
- With `pai ui --operate`, the same start is a button per NuRec run on the Reconstruction page.
- Of alpasim-drive's environment settings, `pai desktop open` passes only the map and the start offset (`--map`,
  `--start-offset-us`; for `--nurec-run`, not `--scene`). Scene editing (`SCENE_EDIT=1 …`) runs in a desktop
  terminal.

Plans, for example:

- `pai desktop open alpasim-drive --nurec-run <run-id> --start-offset-us 2000000`
- `pai desktop open nurec-view --nurec-run <run-id>`
- `pai desktop open fiftyone pai-autolabel-<run-id>`
- `pai desktop open browser http://localhost:8890/v1/docs` (the desktop's CDS API)

## World-model driving (sim-auto-drive)

`pai desktop open sim-auto-drive [residential|rain|snow] [1|4|7] [no-ui]` plans world-model driving:
Cosmos 3 (`Cosmos3-Nano-Sim-Auto`) in FlashDreams, on NVIDIA's prepared scenes, with the Cosmos guardrails on.
It takes no prompt: the guardrails check the scenes' own texts. It needs a GPU of 80 GB or more, a g7e desktop
(`pai desktop launch --types g7e.4xlarge`, the `pai-desktop` skill). Its first start runs `pai-install sim-auto`.

## Read the app's log

`pai desktop logs --app alpasim-drive` prints the newest launch's log and driver.log (masked, the last 200 lines).
`--follow` follows it until the app exits. Start-up errors (the driver, the wizard, the scene) show there without
opening the desktop. It reads only. It and `pai desktop open … --follow` print one `[result lines withheld: …]` line
for each block of AlpaSim's result lines: the log belongs to no run, so its results stay on the desktop.

## A human in their own SSH shell

In `ssh pai-desktop` or VS Code Remote-SSH, `eval "$(pai-gui env)"` runs once. A GUI program started in that shell
afterwards (`alpasim-drive --nurec-run …`, `lichtblick`) opens on the DCV screen. `pai-gui APP …` starts one of the
listed apps detached. Both are for the human: an agent runs `pai-gui env` and `pai-gui check` as reads only.

## When the plan refuses

- "its tools differ from this checkout" or "tools: N file(s) differ": run the `pai desktop refresh` plan, then give
  the operator its `start it:` line.
- "display: none": there is no DCV session yet. The operator connects (`pai desktop connect`, in their own terminal).
- A run with several scenes: plan again with one of the listed `--experiment` names.
- "the scene has no ego box" (no `rig_bbox`, and no AlpaSim run of it passed an override): ask the operator for the
  vehicle's box and plan again with `--ego-box`.
- An app that started but fails: `pai desktop logs --app APP` shows why.
