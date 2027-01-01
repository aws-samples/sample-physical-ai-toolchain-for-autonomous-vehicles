---
name: pai
description: Router for pai, the operator CLI of this Physical AI Toolchain for Autonomous Vehicles on AWS. It picks the command group and the repo skill for a goal, and says who runs each command - the agent runs the reads, the offline commands and the plans; the operator starts a run with --yes. Use first for any task that sets up, deploys, uploads, launches, searches, tracks, gates, inspects or bills in this pipeline, when unsure which pai command or skill applies or whether a command bills, or when an error names a region, a profile, .env or an exit code.
---

# pai: the operator CLI (router)

## Purpose

`pai` is the one operator CLI of this repository (`pipeline_cli/`; its name is the `[project.scripts]` key in
`pyproject.toml`). This skill picks the command group and the repo skill for a goal, and states the rules that every
command shares. The CLI is the reference: `pai commands --json` lists every command with its kind and options, and
`pai <group> <command> --help` gives its flags, rules and exit codes.

## When to use

- Any operator task on this pipeline: account checks, deploy, secrets, data upload, a GPU stage, a Step Functions
  pipeline, search, the cache, tracking, lineage, the desktop, run records, the flywheel registry and its gates.
- You do not know if a command bills, or if the agent or the operator runs it.
- An error names a region, a profile, `.env` or an exit code.

## Not for

- The detail of a task: read the skill that "Pick a skill" names.
- Changes to this repository's code or to the CLI: `pai-develop`.
- How NVIDIA's tools work inside (NVIDIA Omniverse NuRec, NVIDIA NCore, NVIDIA Cosmos, Cosmos Curator,
  auto-labels): NVIDIA's skills
  ([references/upstream-nvidia.md](references/upstream-nvidia.md)).

## Prerequisites

- The CLI from the checkout: `pip install -e .` in the repo venv (then `pai`, or `.venv/bin/pai`;
  `python3 -m pipeline_cli` from the checkout works too).
- The operator's AWS credentials (a profile or the environment). `pai setup` names the stacks and gates of each
  feature; `pai status` shows what is deployed.
- The deployment's settings: the git-ignored `pai.toml` (`pai.example.toml` lists every key). `pai config show`
  prints each value and its source; `pai config init` writes the file with the reference setup on (the operator runs
  its `--yes`).

## Pick a skill

| Goal | Commands | Skill |
|---|---|---|
| First setup of an account or region; readiness before a deploy; secrets; the settings and gates of `pai.toml`; the network and storage stacks, attach mode, your own buckets; synth, diff, deploy; teardown (`--keep-data` keeps the storage stacks) | `pai setup`, `pai preflight`, `pai secrets set`, `pai config …`, `pai infra synth`, `pai infra diff`, `pai infra deploy`, `pai infra teardown` | `pai-setup-deploy` |
| Follow or diagnose (reads only): what is running or billing, whether a run finished and what it wrote, why a run, job or execution failed, what differs between two runs, AccessDenied on a clip, the checks before and after a launch | `pai status`, `pai smoke`, the reads of `pai runs …`, `pai pipeline list`, `pai pipeline show`, `pai data status`, `pai search show`, `pai cache status`, `pai desktop status` | `pai-inspect` |
| Change a deployed pipeline outside the stages: fill the shared model and image cache (also the data-lake side: the word lists, the caption image), MLflow tracking, rebuild lineage, cancel or repair a run, cost-allocation tags, the dashboard, the run time of a run | `pai cache fill`, `pai track …`, `pai lineage build`, `pai runs cancel`, `pai runs repair`, `pai runs lineage … --time`, `pai infra cost-tags`, `pai infra dashboard` | `pai-ops` |
| One GPU stage on one clip, scene or folder (Transfer, Cosmos 3, NuRec, its render and the render service for an outside simulator, NVIDIA AlpaSim and its environment API, NVIDIA AlpaGym, Curator, auto-labels, captions, NVIDIA Alpamayo export and benches, the rollout judge): flags, backend, preset, plan, hand-over; AlpaSim scene maps; labels from an external labelling tool for `autolabel-train` | `pai launch …`, `pai map …`, `pai labels …` | `pai-launch` |
| A scenario from words (a cut-in, a lead that brakes, a stopped car): a spec or a set of variants, its compile and check, its preview on CPU Batch and its verdict, the tracks of a scene of your own for its actors | `pai scenario …` | `pai-scenario` |
| Chained stages and many clips on Step Functions: Transfer over many clips or a search's hits, NuRec then AlpaSim, the improve loop, a scenario library's batch in the cloud; an execution's detail and summary | `pai pipeline run`, `pai pipeline improve`, `pai pipeline library`, `pai pipeline summary` | `pai-pipeline` |
| Decisions on results: the registry and its human approvals, the gate of a pin upgrade before its deploy, whether a difference comes from one change, failure mining and review, Transfer variants of kept failures, cycles, training-set exports, the rollout judge's labels and agreement, benchmarks on fixed suites | `pai flywheel …`, `pai runs diff` | `pai-flywheel` |
| A pinned version, digest, commit, revision or sha256: find, add or upgrade it, review a Dependabot pull request, the deployed copies, what upstream has, what to update, `pins.env` and `PIN_` failures | `pai pins …` | `pai-pins` |
| Data into the lake: upload a drive, the catalogue's records (source, licence, vehicle, rig, calibration, mount), the recording verdict, NCore conversion, clip and NCore copies to the GPU side, anonymisation models, public datasets (stage, import), bench sample sets and SFT data; find, erase or restore a drive's data | `pai data …` | `pai-ingest` |
| The Stage 4 clip index: find clips by text, tags, setup filters or an example clip; show or save a search; keep tags and embeddings current; extend the tag values and filter fields; eval sets and retrieval metrics; the runtime versus the instance | `pai search …` | `pai-search` |
| The GPU developer desktop: launch, connect, password, status, stop, terminate, image, refresh, web apps, SSH, workspace pull, idle stop, the cost of a stopped desktop | `pai desktop …` | `pai-desktop` |
| An end-to-end test on AWS before a release or after a large change: which phases, their order and PASS rules, the result table | the plans and reads of the other groups | `pai-e2e-test` |
| Work on the desktop: FiftyOne, MCAP, USDZ checks, Cosmos Dataset Search, CVAT; AlpaSim driving, the NuRec viewer, Lichtblick or rerun on its screen; which run ID each tool takes | `pai desktop ssh -- …`, `pai desktop open …` | `pai-desktop-tools` |
| Change this repository's code, offline: tests, `make nag`, snapshots, conventions, a new command, setting, stage env key or skill | `pai dev …`, `pai commands --json` | `pai-develop` |

- `pai runs` serves three skills. Reads that follow or diagnose are `pai-inspect`. `cancel`, `repair` and
  `lineage --time` are `pai-ops`. `diff`, to attribute a result or to gate a change, is `pai-flywheel`.
- This skill: `pai commands`, `pai agent …`, `pai ui`, the kinds, regions and exit codes.
- Any other goal: the command group from `pai --help`, then `pai commands` and the command's `--help`.

## Kinds: who runs what

The owner decides and approves spending; the operator runs the `--yes` commands (often the same person).

| Kind | What it does | Who runs it |
|---|---|---|
| `read` | AWS reads through a read-only session (Describe, List, Get, Head …; no secret reads) | the agent |
| `offline` | no AWS | the agent |
| `run` | bills, deploys, destroys, uploads or writes | the agent runs the plan (no `--yes`); the operator runs its `start it:` line |
| `secret` | prints or handles a secret: `pai track ui`, `pai desktop connect`, `pai desktop password` | the operator only, in their own terminal, never as `!` (`pai track ui` needs a TTY) | <!-- pragma: allowlist secret  command names, not a value -->

- A run command without `--yes` prints `+ KEY=value … <launcher>` (only the values the CLI sets), runs the
  launcher's own dry run (reads and `--dry-run` permission checks), and when that passes prints
  `start it: pai … --yes` and exits 0. `--yes` is a flag only: no environment variable, short form or config sets it.
- `--json` on a run command (all but `pai ui`): stdout holds one JSON object and every other line goes to stderr.
  The plan gives `plan` (`passed` or `failed`), `start` (the command of its `start it:` line, which then carries
  `--json` too; `null` after a failed plan), `exit` and `error` (the refusal or the launcher's last `ERROR` line).
  The start gives `started`, `ref` (`<stage>/<run-id>` or the execution), `run_id`, `next` (the `pai runs watch`
  command), `exit` and `error`. Read the object from the command's output; a pipe or `$(…)` on a start is denied.
- How the operator runs a line: in Claude Code they can type `! <line>` at the prompt; the line runs there and its
  output enters the conversation. In another agent they run the line in their own terminal. A secret command never
  runs as `!`, because its output would enter the conversation.
- Set `PAI_AGENT_GUARD` when the agent starts. Claude Code supports `ask` and `auto`. Codex supports `auto` and
  denies starts that need a prompt. In Kiro, hand the start line to the operator.
  Before you run a `start it:` line in a mode, read [references/guard-modes.md](references/guard-modes.md).

## Workflow

1. Find the command: `pai commands` (path, kind, one line) or `pai commands --json` (also each option's flags, the
   env key it sends and its choices); then `pai <group> <command> --help`.
2. Check the account: `pai setup` (first time: done, missing, next commands), `pai preflight` (before a deploy or a
   launch), `pai status` (what is deployed and billing), `pai smoke` (after a deploy). Lines are PASS, WARN, FAIL or
   SKIP. To set up or deploy a fresh account, follow the `pai-setup-deploy` skill, "First setup (guided)", one step
   at a time.
3. Plan the run command with the real values, for example
   `pai launch nurec --clip-id 100ae358-f548-49b8-af4d-c0afdbcfe9ed` (an NVIDIA PhysicalAI-AV clip of the pinned NCore
   revision, an example only) or `pai infra deploy PhysicalAiAutoSearch`. Read the plan: a refusal names the flag or
   the missing stack and exits non-zero; a passing plan shows what would start.
4. Hand over the plan's `start it:` line (Kinds above), for example
   `! pai launch nurec --clip-id 100ae358-f548-49b8-af4d-c0afdbcfe9ed --yes` in Claude Code, and say what it bills.
   If the plan creates a stack with a standing cost, or turns on a gate that adds one, it prints a `WARNING:` line,
   and its `start it:` line carries `--allow-standing-cost` ([docs/cost-model.md](../../../docs/cost-model.md)).
5. Follow with reads: the start prints `RUN_ID=` and, as its last line, `next: pai runs watch nurec/<RUN_ID>`
   (with `--json`: its `next`).
   Watch it as the `pai-launch` skill says for each agent. Then `pai runs list nurec` (its merged status),
   `pai runs show nurec/<RUN_ID>`, `pai pipeline show <execution>`, and at the end `pai status` (nothing left
   billing). A stop is the operator's: run the plan `pai runs cancel nurec/<RUN_ID>` and hand over its `start it:`
   line.
6. Browse runs, logs and outputs: the operator runs `pai ui` (read-only on 127.0.0.1; it holds the terminal until
   Ctrl-C). `pai ui --operate` also serves the start buttons, so it serves only with the operator's `--yes`. The
   port forward to a `nurec-serve` or `alpasim-env` run is the operator's too:
   `pai runs forward <stage>/<RUN_ID>` in their own terminal (a read that holds it until Ctrl-C).

## Troubleshooting

| Symptom | Read |
|---|---|
| `pai: command not found` | `. .venv/bin/activate` in this shell, or call `.venv/bin/pai`. No `.venv`: the operator runs `make bootstrap` |
| `no region: pass --region` | [references/regions-env.md](references/regions-env.md) |
| the guard denied a call | run the plan (no `--yes`), then hand the `start it:` line to the operator |

More symptoms, limits of a plan: [references/troubleshooting.md](references/troubleshooting.md).

## Skill rules

- Human gates (`pai flywheel registry approve|reject`, `pai flywheel review`, the labels of
  `pai flywheel judge labels`) record the owner's decision (AGENTS.md "Never"). Hand over the plan's `start it:` line
  only on the owner's word. Never add `--override` or `--retry`, and never write a label yourself.
- Read commands print text and metadata only. Flywheel reads print states, N, counts and IDs for suites on
  PhysicalAI-AV data; the values are in `pai ui` and on the desktop.
- No flag turns the Cosmos guardrails off: never set `DISABLE_GUARDRAIL`. `pai secrets set` reads the values from its
  hidden prompt or stdin (the operator's terminal); no option takes a secret.

## References

- Read [references/regions-env.md](references/regions-env.md) on a region, profile or `.env` problem, or before you
  set a variable for a launcher.
- Read [references/exit-codes.md](references/exit-codes.md) when a command or `pai runs watch` exits non-zero.
- Read [references/guard-modes.md](references/guard-modes.md) before you run a `start it:` line in guard mode `ask`
  or `auto`, or when the operator asks about `pai agent`.
- Read [references/troubleshooting.md](references/troubleshooting.md) when a command fails.
- Read [references/upstream-nvidia.md](references/upstream-nvidia.md) for how NVIDIA's tools work inside.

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
