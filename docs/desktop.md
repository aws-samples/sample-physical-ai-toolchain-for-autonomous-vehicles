# GPU desktop

This page shows how to start, reach, use and stop the GPU desktop: a remote desktop in your AWS account, on an EC2
instance with Amazon DCV. Use it to drive scenes by hand in NVIDIA AlpaSim, view NVIDIA Omniverse NuRec scenes, review
labels and develop.

## Connect

The desktop bills while it runs ([cost-model.md](cost-model.md#gpu-desktop)). You need the AWS Session Manager plugin
on your computer. Connect only from a computer that one person uses.

1. Launch the desktop. To keep its disk after a stop, add `--persist` ([persistent mode](#persistent-mode---persist)).

   ```bash
   pai desktop launch
   ```

   Check: the setup reports `DESKTOP READY`, without `console session not ready`.

2. Connect in your own terminal, and keep the command open. The address that it opens holds a secret token, which your
   browser history keeps.

   ```bash
   pai desktop connect
   ```

   Check: the browser shows the desktop at `https://localhost:8443`.

3. When you finish, press Ctrl-C to close the connection. Then stop the desktop. Without `--persist`, this deletes the
   desktop and its disk:

   ```bash
   pai desktop stop
   ```

| To | Run |
|---|---|
| See the state and the time limits | `pai desktop status` |
| Copy the password of the user `ubuntu` | `pai desktop password` |
| Use the native DCV client | `pai desktop connect --no-open`. Set the client's protocol to WebSocket, and open the printed `dcv://` URL |

If it does not connect, see [the runbook](runbooks/desktop-not-reachable.md).

## Persistent mode (`--persist`)

A persistent desktop is an On-Demand instance. When it stops, it keeps its disk, which still bills. Any other desktop
terminates at a stop or a time limit, and its disk goes with it.

> `pai desktop stop` ends every running desktop of this deployment in the region. `pai desktop terminate` deletes the
> persistent desktops and their disks, with all their data. Read the plan first.

| To | Run |
|---|---|
| Launch a persistent desktop, or start the stopped one | `pai desktop launch --persist` |
| Make `--persist` your default | `export DESKTOP_PERSIST=1` |
| Delete the persistent desktops and their disks | `pai desktop terminate` |
| Delete one desktop, persistent or not | `pai desktop terminate --iid <id>` |

## Idle and hard limits

The desktop stops by itself in two cases ([defaults](limits.md#desktop-pai-desktop-launch)):

- **Idle stop**: nobody is connected with DCV for some minutes, and the desktop is not busy.
- **Hard limit**: it has run for the set number of hours. This limit is never off.

| To | Run |
|---|---|
| Change the idle time | `pai desktop launch --idle-minutes <n>` |
| Change the hard limit | `pai desktop launch --hours <n>` |
| Turn the idle stop off. The desktop then bills up to the hard limit | `pai desktop launch --no-idle-stop` |
| Hold off the idle stop for some time | `pai-keepalive <minutes>` on the desktop |
| Extend the hard limit | `pai-extend <minutes>` on the desktop |

The `pai desktop launch` lines also change a desktop that runs. `--hours` then counts from that command.

The desktop is busy in each of these cases:

- `pai-keepalive` is on.
- The GPU use is over 20%, or the 15-minute load is over a quarter of the vCPUs.
- An SSH session of `ubuntu` is open. Close a VS Code Remote-SSH window when you finish.
- A `pai desktop app` page is open. For NVIDIA Cosmos Dataset Search, only a request in progress counts.

## Refresh the desktop's tools

After a `PhysicalAiAutoBase` deploy, refresh each desktop that you launched before it:

```bash
pai desktop refresh
```

## Workspace save and pull

Third-party licences apply, [NVIDIA's dataset terms](../THIRD_PARTY_LICENSES.md#nvidia-dataset-terms) in particular.

At each stop, the desktop saves the repository checkout to `s3://<artifacts-bucket>/desktop/workspace/`. The backup
holds the commits, the uncommitted changes and the untracked files that git does not ignore. If the untracked files are
over the size limit, it skips all of them.

Keep confidential data outside the checkout, because this command copies the backup to your computer:

```bash
pai desktop pull
```

Check: the command prints `workspace of <instance-id> → <dir>`. Its `status.txt` names what the backup skipped.

## SSH

- To use `ssh pai-desktop` and VS Code Remote-SSH, run `pai desktop ssh --write-config`. Then add the `Include` line
  that it prints to `~/.ssh/config`.
- To run one command on the desktop, run `pai desktop ssh -- <command>`.

## Desktop web apps on your computer

Before you install FiftyOne, Cosmos Dataset Search (CDS) or CVAT, read [Licences](#licences).

`pai desktop app` opens a web app of the desktop in the browser of your computer. The page shows confidential data.
When you finish, close it and press Ctrl-C in the command's terminal.

| App | Command |
|---|---|
| FiftyOne | `pai desktop app fiftyone` |
| FiftyOne with the review plugin | `pai desktop app fiftyone-review` |
| ncore_vis, the viewer of NVIDIA NCore | `pai desktop app ncore --file /mnt/runs/stage=<dir>/dt=<dt>/run_id=<run>/…/pai_<clip>.json` |
| CDS (its Swagger page) | `pai desktop app cds` |

### FiftyOne review: actions that start a run

Some actions of the FiftyOne review plugin start a run
([autolabel.md](autolabel.md#the-pai-autoreview-plugin-pai-fiftyone-app)) and ask for a confirmation in DCV. To use
them, start FiftyOne with the "FiftyOne review" icon in DCV, not with `pai desktop app`.

## Open GUI apps from your computer

`pai desktop open <app>` starts an app on the desktop's screen. Then click its window in the DCV tab. `pai desktop logs`
shows the app's log. The apps:

- `alpasim-drive` (a scene in AlpaSim) and `sim-auto-drive` (a world model), to drive by hand
- `nurec-view`, to view a NuRec scene
- `lichtblick`, `rerun` and `fiftyone [DATASET]`, to view data
- `browser http://localhost:PORT/…`, to open a page of the desktop

Before the first `alpasim-drive`, build the NuRec images once ([NuRec workflow](components.md#nurec-workflow)). To
drive on the scene of a NuRec run (or `--scene clipgt-<uuid>` for an NVIDIA scene):

```bash
pai desktop open alpasim-drive --nurec-run <run>
```

`sim-auto-drive residential` drives in an NVIDIA Cosmos 3 world model (`Cosmos3-Nano-Sim-Auto`,
[design](design/generative-simulation.md#desktop-drive)). It needs 80 GB of GPU memory
(`pai desktop launch --types g7e.4xlarge`), and its first start installs about 60 GB. NVIDIA's prepared scenes are
under the NVIDIA Autonomous Vehicle Dataset License Agreement.

## Kiro CLI

Kiro CLI (`pai-install kiro-cli`) sends your prompts and the files that it reads outside your AWS account. Never run
it on data derived from NVIDIA PhysicalAI-AV: `~/pai-fiftyone`, `~/pai-mcap`, `/mnt/runs`, auto-label and annotation
outputs, and captions. Use an IAM Identity Center profile with content collection turned off.

## Usage analytics

In a Session Manager shell, run `. /etc/profile.d/pai.sh` before FiftyOne, so that it sends no usage analytics. For a
rerun that you install, run `rerun analytics disable`, and use `pai-ui rerun`, not the web viewer.

## Map tiles

Lichtblick's "Map" and "Satellite" layers, rerun's map view and FiftyOne's Map panel send the car's positions to a
public tile server. Do not use them over data derived from PhysicalAI-AV or your own drives. Instead, serve licensed
map tiles on the desktop at `127.0.0.1`, and point Lichtblick's "Custom" layer at them.

## Cosmos Dataset Search (CDS)

`pai-install cds` builds [CDS](https://github.com/NVIDIA-Omniverse-blueprints/cosmos-dataset-search) after you
accept its licence notice (`PAI_CDS_ACCEPT=1` where there is no dialog). To use it, see
[search-tools.md](search-tools.md#cosmos-dataset-search-on-the-desktop).

- CDS runs on a g6e, g6 or g5 desktop. Its API is on `127.0.0.1:8890`. Run `pai-cds down` before AlpaSim or
  Isaac Sim.
- While CDS runs, do not browse untrusted sites in the DCV session.
- `pai-cds purge CONFIRM=1` and `pai desktop image` delete its data.

## Labelling with CVAT

`pai-install cvat` installs [CVAT](https://github.com/cvat-ai/cvat). To use it, see
[autolabel.md](autolabel.md#review-in-cvat-and-evaluation). `pai desktop password --cvat` copies its password.

- Export your labels before you end the desktop. The CVAT data is lost when a desktop without `--persist` ends, and
  with `pai desktop terminate`, `pai-cvat purge CONFIRM=1` and `pai desktop image`.
- Do not forward the CVAT port to your computer while CVAT holds PhysicalAI-AV data.

## Quality gate labels

The [quality gate](components.md#stage-5-quality-gate) checks the videos that `pai launch transfer` makes. To set its
thresholds, label some of these videos on the desktop. Labels and thresholds from PhysicalAI-AV videos stay on the
desktop. Do not put them in a tracked file.

1. Link each `transfer` run that you label:

   ```bash
   mkdir -p ~/qg-runs
   ln -s /mnt/runs/stage=transfer/dt=<dt>/run_id=<run-id> ~/qg-runs/<run-id>
   ```

2. Outside the checkout, write `~/labels.csv` with the header `video,label`. A `video` is
   `<run-id>/outputs/<preset>/<stem>.mp4` (or `rejected/`). A `label` is `accept` or `reject`.
3. Run the calibration:

   ```bash
   python3 -I ~/sample-physical-ai-autonomous-vehicle-toolchain/scripts/quality_gate.py calibrate --labels ~/labels.csv --scores-root ~/qg-runs
   ```

   Check: `THRESHOLDS = {…}` has a number for each check that you want to enforce, from 10 usable scores of each
   label. With attribute results, it also prints `ENFORCE_ATTRIBUTE = …`.
4. For videos of your own data only, commit these lines to `scripts/quality_gate.py`.

## Starting stages from the desktop

By default, the desktop cannot start GPU runs. To allow it, set this in `pai.toml`:

```toml
[tools.desktop]
trigger = true
```

`trigger_types` in the same section limits the instance types.

| To start from the desktop | Also set in `pai.toml` |
|---|---|
| `pai launch transfer`, `nurec`, `alpasim`, `alpagym` | Nothing |
| `pai launch curate`, `autolabel`, `annotation`, `autolabel-train` | `enabled = true` in its `[stages.<stage>]` |
| `pai pipeline run` | `enabled = true` in `[stages.orchestration]` |
| Another optional GPU stage, such as `pai launch cosmos3` | Both: `enabled = true` for the stage and for `[stages.orchestration]` |

Then deploy the desktop, with each stack that you turned on, such as `PhysicalAiAutoCurate`:

```bash
pai infra deploy PhysicalAiAutoDesktop
```

## Claude Code on Bedrock

The model ARNs hold your account ID, so keep them in `pai.toml`, which git ignores:

```toml
[tools.desktop]
bedrock = true
bedrock_models = ["<model or inference-profile ARN>"]
```

For a cross-Region inference profile, also list the foundation-model ARN of each Region that it routes to. Then deploy
`PhysicalAiAutoDesktop`, and run `pai-install claude-code` on the desktop.

## Desktop image (`pai desktop image`)

`pai desktop image` makes a private AMI of the running desktop, and later launches start from it. It keeps the newest 2
desktop AMIs (`--keep N`) and deletes the older ones. The snapshots bill until you delete them
([teardown.md](teardown.md)).

> Before the image, a cleanup deletes data from the desktop's disk, also on a persistent desktop: the NGC images, local
> weights and scenes, the FiftyOne, MCAP, CDS and CVAT data, `~/Transfers`, the `.env*` and `cdk.context.json` files,
> logins, SSH keys, tokens, browser profiles, shell history and the trash.

1. Copy the files that you need to another place.
2. On the desktop, run `pai-cds down` and `pai-cvat down`. Close the browser, the editors, FiftyOne and the coding
   agents, and keep them closed until the command reports `3/4`.
3. Make the image:

   ```bash
   pai desktop image
   ```

   Check: the command prints `desktop AMI:` and the ID.

## Licences

- **Isaac Sim.** The NuRec viewer asks you to accept the Isaac Sim EULA at its first run.
- **Desktop AMIs.** Keep them private, for authorised users. An AMI holds Isaac Sim (Isaac Sim Additional Software and
  Materials License) and, after the FiftyOne install, MongoDB Community Server. Of the NGC (`nvcr.io`) images, it
  holds only `nvidia/cuda` and the images built on it.
- **CDS.** CDS is for evaluation only, unless your legal team confirms that its terms allow more. It uses NVIDIA
  Cosmos Embed (`nvidia/Cosmos-Embed1-224p`).
- **CVAT** is MIT. For its images, see [THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md).
- **FiftyOne.** Its database is MongoDB Community Server under SSPL-1.0
  ([THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md)). Ask your legal team whether SSPL software is acceptable.
