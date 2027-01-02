---
name: pai-desktop
description: Run the GPU developer desktop itself (Amazon DCV through SSM, no public IP) - launch, reach, stop, keep, image and delete it. Use when an operator wants a desktop, a persistent one or one from the image, needs the DCV link, a password, SSH or VS Code, a desktop web app in their own browser or the workspace a stopped desktop saved, asks why it stopped (idle stop, hard limit) or what a stopped one costs, or a tool reports stale files (refresh). Not for the tools on it - FiftyOne, MCAP, USDZ checks, CDS, CVAT, AlpaSim driving or the NuRec viewer on its screen (pai-desktop-tools) - or for deploying its stack (pai-setup-deploy).
---

# pai-desktop

## Purpose

One GPU instance with Amazon DCV (`PhysicalAiAutoDesktop`), reached only through SSM port forwarding. The agent reads
its state, prints plans and runs reads on it over `pai desktop ssh`. The operator starts, stops and images it, and
alone handles its DCV token URL and passwords.

## When to use

- "Give me a desktop", "keep it between sessions", "start it from the image", "a desktop with a bigger GPU".
- "Connect me", "what is the sudo / CVAT password", "open FiftyOne / ncore_vis / CDS in my browser", "SSH or VS Code
  in", "the Session Manager plugin is missing".
- "Is it still running", "why did it stop", "keep it up while idle", "what does the stopped one cost", "delete it",
  "make an image".
- "A tool says it differs from this checkout", "get the work I left on the desktop".

## Not for

- The tools on the desktop (FiftyOne datasets, MCAP, USDZ checks, CDS, CVAT) and the GUI apps on its DCV screen
  (`pai desktop open`: AlpaSim driving, the NuRec viewer, Lichtblick, rerun): `pai-desktop-tools`.
- Deploying `PhysicalAiAutoDesktop`, its gates in `pai.toml`, or a teardown: `pai-setup-deploy`.
- A run's status, logs or failure: `pai-inspect` (it also reads `pai desktop status`).

## Prerequisites

- `PhysicalAiAutoDesktop` and `PhysicalAiAutoBase` (default set) in the primary GPU region (`--region`); one region
  holds the desktop. The HF secret is set (`pai-setup-deploy`): a launch stops while it holds its placeholder.
  `pai-install cds` on the desktop also reads the NGC secret.
- On the operator's computer: the AWS Session Manager plugin and credentials with `ssm:StartSession`.
- Optional gates on `PhysicalAiAutoDesktop`, in the deployment's `pai.toml`: `data_lake_read` under `[storage]`
  (data-lake clips for `pai-cds sync`), and under `[tools.desktop]` `trigger` (start stages from the desktop; `pai-run`
  then writes the run records of its starts) and `bedrock` with `bedrock_models` (Claude Code on Bedrock).
  `pai config show` prints them. Details: `docs/desktop.md`.

## Commands and who runs them

| Kind | Commands | Who |
|---|---|---|
| read | `desktop status`, `desktop pull`, `desktop ssh [--write-config] [-- CMD...]`, `desktop logs [--app APP] [--follow]` | agent |
| run | `desktop launch`, `stop`, `terminate`, `image`, `app`, `refresh`, `open` | agent: the plan; operator: its `start it:` line |
| secret | `desktop connect`, `desktop password` | operator only, in their own terminal |

Flags: `pai desktop COMMAND --help`. Defaults (idle minutes, hard limit, instance types, ports): the plan of
`pai desktop launch`, from the settings block of `bin/desktop.sh` (`TYPES=`, `IDLE_MINUTES=`, …); disk: `ROOT_VOLUME_*`
in `stacks/desktop_stack.py`.

## Tasks

1. **State.** `pai desktop status`: running and stopped persistent desktops, the last setup phase lines
   (`DESKTOP READY`, or `FAIL: …`), the `limits:` line and the size of each kept disk, which bills.
2. **Launch.** `pai desktop launch [--persist] [--idle-minutes N] [--no-idle-stop] [--hours N] [--types T]...` prints
   the launcher's dry run: types, AZs, AMI or plain DLAMI, the limits. Give the operator its `start it:` line. The
   launch tries Spot, then On-Demand, and waits for the setup.
   - `--persist` launches On-Demand and stops instead of terminating. The next `--persist` launch starts the stopped
     desktop and applies only `--idle-minutes`, `--idle-stop` / `--no-idle-stop` and `--hours`; the `--dcv-*`
     settings stay as the first setup set them. A persistent desktop whose first setup failed is not started again.
   - On a running desktop, the same limit flags change its limits ([references/idle-stop.md](references/idle-stop.md)).
   - `--types g7e.4xlarge` gives world-model driving its GPU of 80 GB or more; `--no-use-ami` starts from the plain
     DLAMI; `--keep-on-fail` keeps a desktop whose setup failed, for debugging.
3. **Connect.** `pai desktop connect [--local-port 9443] [--no-open]` keeps an SSM forward up and opens
   `https://localhost:<port>/?authToken=…` (default port 8443), a login URL. Run it again to reconnect.
   `pai desktop password [--cvat]` copies the `ubuntu` (or CVAT `pai-admin`) password to the clipboard. Both are secret
   commands: tell the operator which one to run in their own terminal.
4. **SSH.** `pai desktop ssh --write-config` writes `~/.ssh/pai-desktop.conf` (`ssh pai-desktop`, VS Code
   Remote-SSH). `pai desktop ssh -- nvidia-smi` runs one command there; the remote words come after `--`. The agent
   uses it for reads; the agent guard judges the remote command with the desktop's rules.
5. **Web apps in the operator's browser.**
   `pai desktop app fiftyone|fiftyone-review|ncore|cds [--file /mnt/runs/…/pai_<clip>.json]` plans an SSM forward
   and a guarded proxy on 127.0.0.1 (`--file` for `ncore`). The operator runs its `start it:` line in their own
   terminal. It holds that terminal and serves until Ctrl-C, so the operator stops it when the work is done. An open
   tab keeps the desktop busy, so its idle stop waits (not for `cds`: only a request counts).
   - `cds` opens the desktop CDS's Swagger page (`/v1/docs`) and starts it with `pai-cds up`. It never installs CDS:
     the operator runs `pai-install cds` once in the DCV session (its licence terms) first.
   - CVAT, the CDS install and the native apps (AlpaSim driving, NuRec viewer, Isaac Sim) stay in the DCV session.
6. **GUI apps on the DCV screen.** `pai desktop open APP` plans them (AlpaSim driving, the NuRec viewer, world-model
   driving, Lichtblick, rerun, FiftyOne, a desktop page): the `pai-desktop-tools` skill.
7. **Stop.** `pai desktop stop [--no-wait]` is the plan; give the operator its `start it:` line. A persistent desktop
   stops and keeps its disk; any other terminates. A stopped desktop bills its EBS volume and keeps every copy on it.
   Every stop saves the workspace (git bundle of all refs, uncommitted diff, untracked files).
   `pai desktop pull [--iid ID] [--dest DIR]` fetches it (`--iid` when several desktops saved one).
8. **Image.** `pai desktop image [--keep N]`: the plan lists what goes from the live disk before the snapshot (NGC
   images, the NuRec images, weights, scenes, CDS and CVAT data, tokens, personal state). First the operator closes
   Firefox, VS Code, FiftyOne, Claude Code and Kiro CLI, runs `pai-cds down` and `pai-cvat down`, and pushes their
   work. Then they run the plan's `start it:` line. Later launches start from the AMI (`--no-use-ami` for the plain
   DLAMI). The AMI stays private, never shared (AGENTS.md "Licences").
9. **Delete.** `pai desktop terminate [--iid ID]` lists the persistent desktops and the disk of each, which bills
   while kept. Give the operator its `start it:` line.
10. **Stale tools.** A desktop keeps the tools of its first launch, also after a stop and start (symptom: a tool reports
    that `/opt/own_scene.sh` differs from this checkout). `pai desktop refresh` lists the files that differ from the
    deployed `code/scripts/`; give the operator its `start it:` line. It copies the deployed scripts: if they are older
    than the checkout, `PhysicalAiAutoBase` needs a deploy first. The refresh installs the systemd units and restarts
    the session watcher and the guard timer. A change to the session unit applies at the next start. The menus, the
    AlpaSim patches and DCV change only with a new launch. Running apps keep their old copy until they start again.
11. **Idle stop and hard limit.** The desktop shuts down after `--idle-minutes` without a DCV connection while not
    busy, and at `--hours` at most (1–168, never off). Busy rules, `pai-extend` and the limit changes:
    [references/idle-stop.md](references/idle-stop.md).

## Skill rules

- Never open port 8443 (ADR-001); DCV and the apps listen on 127.0.0.1. Keep `--dcv-auth token` (the default).
  `none` leaves the SSM forward as the only gate and is the operator's explicit choice on a single-user machine.
- Never read `/pai-auto/desktop/<instance-id>/*`, and never ask for a token or password in the chat. No role reads
  them; only the operator's credentials do.
- Add `--no-idle-stop` to a plan only when the operator asks for it: the desktop then bills every hour up to its hard
  limit.
- `desktop app` shows renders, point clouds and labels on the operator's screen only; never copy them out over
  `desktop ssh`.

## References

- Read [references/idle-stop.md](references/idle-stop.md) when the operator asks why the desktop stopped or stays up,
  or wants other limits.
- Read [references/troubleshooting.md](references/troubleshooting.md) when a launch, connect, setup or image fails,
  or the desktop is gone.
- Upstream NVIDIA skills: [physical-ai-neural-reconstruction](https://github.com/NVIDIA/skills/tree/main/skills/physical-ai-neural-reconstruction)
  (the NuRec scenes and USDZ that the viewer opens, the NCore files that ncore_vis shows: `ncore-data-conversion`);
  [cdf-curation-and-retrieval](https://github.com/NVIDIA/skills/tree/main/skills/cdf-curation-and-retrieval) (Cosmos
  Dataset Search, which the desktop runs as `pai-cds`).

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
