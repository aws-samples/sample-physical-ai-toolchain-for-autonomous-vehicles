---
name: pai-desktop-tools
description: Work with the GPU developer desktop's tools - FiftyOne datasets of auto-label, annotation, search and Transfer runs, MCAP files, NuRec USDZ checks, its Cosmos Dataset Search and CVAT - and plan AlpaSim manual driving, the NuRec viewer, Lichtblick, rerun or FiftyOne on its DCV screen. Use when a task names pai-fiftyone, pai-mcap, pai-usdz, pai-cds, pai-cvat, pai-gui, alpasim-drive or nurec-view, asks what is in a USDZ, to drive my scene, or to view run outputs or Transfer variants on the desktop. Not for launching, reaching, stopping or imaging the desktop itself (pai-desktop), why a run failed (pai-inspect) or starting a stage (pai-launch).
---

# pai-desktop-tools

## Purpose

The desktop carries its own tools in `/opt/desktop/bin` (source: `scripts/desktop/bin/`). This skill says which of
them an agent runs, which only the operator runs, how the GUI apps reach the desktop's screen, and how to find the IDs
they take. The flags are in each tool's `--help` or header comment and in `pai desktop open --help`.

## When to use

- "Load autolabel run X / annotation run Y / search Z into FiftyOne", "evaluate the auto-labels", "send them to CVAT".
- "Make an MCAP of clip X", "what is in this USDZ", "is the NuRec scene of run X usable".
- "Let me drive scene X in AlpaSim", "open run X in the NuRec viewer", "open FiftyOne on the desktop's screen".
- "Index drive D in the desktop's CDS and search it", "the app on the desktop closed at once".

## Not for

- Launching, connecting to, stopping, imaging or refreshing the desktop, its idle stop and the `pai desktop app`
  forwards to the operator's browser: `pai-desktop`.
- A run's status, or why a run, job or execution failed: `pai-inspect`.
- Starting a stage (NuRec, AlpaSim in the cloud, auto-labels): `pai-launch`. Transfer variants of kept failures:
  `pai-flywheel`. The clip index from the operator's computer: `pai-search`.

## Prerequisites

- A running desktop: `pai desktop status`. The operator launches it (`pai-desktop`).
- SSH over SSM: `pai desktop ssh -- TOOL ARGS`. The remote words come after `--`; the first may not start with `-`. An
  agent on the desktop itself runs the same tools directly, and the CLI there is the checkout's
  (`source ~/sample-physical-ai-autonomous-vehicle-toolchain/.venv/bin/activate`).
- Current tools: a desktop keeps the tools of its first launch. If a tool or a plan says its files differ from this
  checkout, run the `pai desktop refresh` plan and give the operator its `start it:` line. After a change of
  `scripts/`, `PhysicalAiAutoBase` needs a deploy first.
- First use of a tool installs it:
  `pai-install fiftyone-review|mcap|usd|isaacsim|lichtblick|rerun|ncore|alpasim-scene-edit` (`isaacsim` is about
  15 GB; say so before starting it). `pai-gui` installs an app at its first start on its own.
- Read access to runs: `/mnt/runs` (S3 Files, read-only) and the desktop role. A run's folder is
  `runs/stage=<stage>/dt=<dt>/run_id=<id>/`; the tools take the ULID run ID and find the folder (`layout.py` and
  `run_paths.sh` in `/usr/local/lib/pai/`, which `pai desktop refresh` updates).
- Gates in `pai.toml` (the `pai-desktop` skill lists the desktop's own): search results need
  `[stages.search] enabled = true` and `[storage] data_lake_read = true`; stage starts from the desktop need
  `[tools.desktop] trigger = true`.

## Who runs what

| Tool | Agent (over `pai desktop ssh -- …`) | Operator only |
|---|---|---|
| `pai-status`, `pai-sfn ls|show|history|url` | yes (reads) | — |
| `pai-gui env`, `pai-gui check [APP …]` | yes (reads: display, installed apps, stale tools, the app's inputs) | — |
| `pai desktop logs [--app APP] [--follow]` (`pai-gui logs` on the desktop) | yes (reads the newest launch log and driver.log) | — |
| `pai-usdz info|ls|tree|check nurec:<run>` | yes (reads) | `cat` (prints a layer's text: scene content) |
| `pai-fiftyone load|videos|search-load|search-runs|variants|cds-search|ls|evaluate|brain` | yes (local datasets on the desktop's EBS); `rm` only after the owner's yes (Skill rules) | — |
| `pai-fiftyone review|review-load` (CVAT round trip), `labels-export` (writes `runs/desktop/labels/<set>/`) | yes, when asked | — |
| `pai-fiftyone search "<q>"` | no: it starts a billed search with the operator's profile | yes |
| `pai-fiftyone generate`, `pai-fiftyone confirm`, `pai-run` | no: billed starts behind a desktop dialog | yes, on the DCV screen |
| `pai-mcap <run|clip>` | yes (writes `~/pai-mcap/*.mcap`) | opening it in Lichtblick or rerun |
| `pai-cds up|down|status|sync|search` | yes (127.0.0.1; `down` when done) | `purge CONFIRM=1` |
| `pai-cvat up|down|status` | yes (127.0.0.1:8080) | `password` (secret), `purge CONFIRM=1` |
| `pai-gui APP`, `alpasim-drive`, `nurec-view`, `sim-auto-drive`, `lichtblick`, rerun, `pai-fiftyone app` | plan only (`pai desktop open`) | yes, on the DCV screen |
| `pai-password`, `pai-extend`, `pai-keepalive` | no (a secret; more billed desktop time) | yes |

## Tasks

Every remote tool runs as `pai desktop ssh -- TOOL …`. Resolve each ID with the CLI reads first (`pai runs list`,
`pai runs show`, `pai data status`, `pai pipeline list`): [references/find-inputs.md](references/find-inputs.md) has
the table of IDs and the tool that each one feeds.

1. **Check the desktop and the input.** `pai desktop status`; `pai runs show <stage>/<run-id>` for the run;
   `pai desktop ssh -- pai-status` for what runs; `pai desktop ssh -- pai-gui check` (the screen, stale tools).
2. **FiftyOne datasets.** `pai desktop ssh -- pai-fiftyone load <autolabel run | clip UUID | sequence>` makes
   `pai-autolabel-<id>` (`pai-install fiftyone-review` the first time); a sequence is `s3://…/datasets/…/` or an
   imported or converted drive's `s3://…/ncore/source=<source>/…/`. Settings go as env before the tool:
   `CAMERAS=…`, `MAX_FRAMES=N`, `FRAME_STEP=N`, `MIN_SCORE=S`, `NO_LIDAR=1`, for example
   `pai desktop ssh -- env MAX_FRAMES=50 pai-fiftyone load <run>`. `pai-fiftyone videos <annotation run>`,
   `search-load <search run>` and `variants <transfer execution>` load the others; `ls` lists them. The operator views
   a dataset on the DCV screen (the `pai desktop open fiftyone <dataset>` plan) or in their own browser (the
   `pai desktop app fiftyone-review` plan of `pai-desktop`; it holds their terminal until Ctrl-C).
3. **MCAP.** `pai desktop ssh -- pai-mcap <run | clip>` writes `~/pai-mcap/<name>.mcap`. The operator opens
   Lichtblick or rerun on the DCV screen (the `pai desktop open lichtblick` plan) and the file from its menu:
   `pai desktop open` gives these apps no file argument.
4. **NuRec scene checks.** `pai desktop ssh -- pai-usdz info nurec:<run-id>` and `check`. The viewer (Isaac Sim) is
   the `pai desktop open nurec-view --nurec-run <run-id>` plan. Its first start installs Isaac Sim and shows the
   NVIDIA EULA dialog, which the operator accepts.
5. **AlpaSim manual driving.** The agent checks the scene, then plans:
   - the USDZ: `pai-usdz check nurec:<run>`;
   - the ego box: the `pai desktop open alpasim-drive --nurec-run <run-id>` plan says whether the scene has one.
     Without it, ask the operator for the vehicle's real box for `--ego-box`;
   - for map-dependent behaviour, a map (`--map`): `alpasim-drive` checks it against the scene's poses before it
     starts, and `pai map check` checks a local copy first;
   - the renderer: `alpasim-drive` renders with the NuRec run image of private ECR and stops without it.
     `pai cache fill` (or `pai cache fill --fill nurec`, with `[tools.cache-fill] enabled = true`) builds it.

   Then hand over the plan's `start it:` line. Driving is W/A/S/D in its window, on the operator's keyboard. An edited
   scene runs in a desktop terminal only: `SCENE_EDIT=1 ASSET_SWAP=… alpasim-drive --nurec-run <run>` (after
   `pai-install alpasim-scene-edit`), handed over with its values filled in.
6. **Open an app on the DCV screen.** `pai desktop open APP …` without `--yes` is the plan for `alpasim-drive`,
   `nurec-view`, `sim-auto-drive`, `lichtblick`, `rerun`, `fiftyone` and `browser http://localhost:PORT/`. It
   resolves the scene, the map, the start and the ego box, and runs `pai-gui check APP …` on the desktop. When that
   passes, it prints `start it: pai desktop open … --yes` and `or in a terminal on the desktop: pai-gui …`. Hand
   over the first; the second is for a terminal in the DCV session. The options, `sim-auto-drive` and the plan's refusals:
   [references/open-apps.md](references/open-apps.md).
7. **Read an app's log.** `pai desktop logs --app APP` prints the newest launch's log and driver.log (masked);
   `--follow` follows it until the app exits. Start-up errors (the driver, the wizard, the scene) show there.
8. **CDS.** `pai-cds up`, then `pai-cds sync PREFIX=clips/source=<s>/drive_id=<id>/`, then `pai-cds search "<text>"`
   (or `pai-fiftyone cds-search`), then `pai-cds down`. The operator opens CDS's Swagger page in their own browser
   with the `pai desktop app cds` plan (after `pai-install cds` in the DCV session).
9. **CVAT.** `pai-cvat up`, then `pai-fiftyone review <dataset>`. The operator labels in the desktop's Firefox at
   localhost:8080 (the `pai desktop open browser http://localhost:8080/` plan). When every job is completed:
   `pai-fiftyone review-load <dataset> <cvat_YYYYMMDD_HHMMSS>` (the review prints the key), then `pai-cvat down`.

## Skill rules

- GUI apps on the DCV screen are the operator's. An agent plans them and never starts one: no
  `pai desktop open … --yes`, no `pai-gui APP`, no `sim-auto-drive`, no GUI program after `pai-gui env` or with a
  `DISPLAY` of its own.
- Never `pai-run`, `pai-fiftyone search|generate|confirm`, `pai-extend` or `pai-keepalive` from an agent (the guard
  also denies `pai-run` on the desktop). Give the operator the command, for a terminal on the desktop.
- The operator reads `pai-password` and `pai-cvat password` in their own terminal. Never run them.
- `pai-fiftyone rm <dataset>`: ask first. Check the name with `pai-fiftyone ls`, name the dataset to the owner, and
  run it over `pai desktop ssh` only after the owner's yes in the chat.
- The other deletions are the operator's only: `pai-cds purge CONFIRM=1`, `pai-cvat purge CONFIRM=1`, and the
  `start it:` lines of `pai desktop terminate` and `pai desktop image` (`pai-desktop`). Hand over the exact command;
  never run it.
- Datasets, frames, point clouds, scenes, MCAP files and captions derived from PhysicalAI-AV stay on the desktop and
  in the account's private buckets. Over `pai desktop ssh` read names, counts, statuses and logs only, never file
  contents (`pai-usdz cat`), images or exports. Never copy them off (`scp`, `rsync`, `s3 cp` to the operator's
  computer). Kiro CLI on the desktop sends the files it reads outside the account, so it never runs on them.
- Everything the tools serve listens on 127.0.0.1 only; add no bind or port forward beyond `pai desktop app`.
- A `<run-id>` or `<dataset>` in this skill marks where a value from the reads goes. If the reads gave the NuRec run
  `01mcc5rm000000000000000k02` (a made-up ID), hand over
  `pai desktop open nurec-view --nurec-run 01mcc5rm000000000000000k02 --yes` as the plan printed it. A tool with no plan
  (`pai-fiftyone search`, `SCENE_EDIT=1 … alpasim-drive` in a desktop terminal) goes over the same way, with the values
  that the reads returned.

## References

- Read [references/find-inputs.md](references/find-inputs.md) before a hand-over: the CLI read that finds each ID a
  tool takes, and which tool each run feeds.
- Read [references/open-apps.md](references/open-apps.md) when you plan `pai desktop open`, follow an app's log, or
  the plan refuses.
- Read [references/troubleshooting.md](references/troubleshooting.md) when a tool, the SSH path or an app fails, and
  for the limits of the tools and the docs pages.
- Upstream NVIDIA skills: [physical-ai-neural-reconstruction](https://github.com/NVIDIA/skills/tree/main/skills/physical-ai-neural-reconstruction)
  (NuRec scenes, USDZ, NCore, Harmonizer), [cdf-curation-and-retrieval](https://github.com/NVIDIA/skills/tree/main/skills/cdf-curation-and-retrieval)
  (the desktop's CDS), [cdf-auto-labeling](https://github.com/NVIDIA/skills/tree/main/skills/cdf-auto-labeling)
  (the auto-labelling behind the FiftyOne review).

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
