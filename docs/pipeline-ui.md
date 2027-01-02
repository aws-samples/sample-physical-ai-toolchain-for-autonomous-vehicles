# Pipeline UI (`pai ui`)

`pai ui` opens a local web page that shows each stage of the pipeline with its runs, logs and outputs. This guide shows
how to start the page, how to read it, and how to start runs from it.

The page runs on your computer, on `127.0.0.1` only, and uses your AWS credentials. By default it is read-only. With
`--operate`, its forms can start work after a dry run and a confirmation. It deploys nothing. For what ran on AWS, see
[Tested on AWS](overview.md#tested-on-aws).

## Quick start

1. Set up the checkout as in the [README quick start](../README.md#quick-start), and load `.env` and `.venv`. `pai ui`
   uses the AWS profile and the regions of `.env`.
2. Read [Confidential outputs](#confidential-outputs). Then start the page read-only:

   ```bash
   pai ui
   ```

   Check: the terminal prints `Pipeline UI: http://127.0.0.1:8765/`. Open that address, then click a station.

3. Stop the page with Ctrl-C. To get the forms that start work, add `--operate`, and run the `start it:` line that it
   prints:

   ```bash
   pai ui --operate
   ```

   Check: the header of the page says **Operate**.

4. Open ☰ **Launch a run**, select a stage and fill the required keys. Click **Dry run** and read the plan. Click
   **Start** within 30 minutes, then confirm the dialog.

   Check: the launch row links the run that started.

## Options

| To | Run |
|---|---|
| Set the GPU region, the data-lake region or the AWS profile | `pai ui --region <region> --src-region <region> --profile <profile>` |
| Use another local port (default `8765`) | `pai ui --port <n>` |
| Turn off the disk cache | `PAI_UI_DISK_CACHE=0 pai ui` |
| Turn off the video cache in memory, for example on a metered connection | `PAI_UI_VIDEO_CACHE_MB=0 pai ui` (default `1024`, in MiB) |

The disk cache keeps only what cannot change, such as the records of final runs. It keeps no `run.json` that names
NVIDIA PhysicalAI-AV data. See also [Themes](#themes) and [Open in tracker](#open-in-tracker).

## Confidential outputs

Third-party licences apply, [NVIDIA's dataset terms](../THIRD_PARTY_LICENSES.md#nvidia-dataset-terms) in particular.
The page shows outputs (videos, renders, scores) on the computer that runs `pai ui`:

- Show them to authorised users only.
- Run the page on a computer that only one person uses.
- Stop the page when you finish.

The page tags each page, result, search, benchmark suite and gate on PhysicalAI-AV data with **PhysicalAI-AV ·
confidential**. It also tags a run whose sources it cannot read, and a scenario preview without a readable `run.json`.
Other runs get the tag only once their `run.json` reads, so treat a running run on PhysicalAI-AV inputs as
confidential.

## What it shows

The line of stations at the top of each page runs from Ingest to Export. The last station, **Lineage**, spans every
stage. Each station has a mark, and a station is lit only when it needs you.

| `cloudscape` (default) | `instrument` | Meaning |
|---|---|---|
| Check in a ring | ○ | Succeeded or ready |
| Open arc | Open arc | Running |
| Cross in a ring | × | Failed: a job did not complete |
| Ring with a slash | ⊘ | Did not pass: the result is a no |
| Square in a ring | Square | Stopped on purpose |
| ⓘ | ⓘ | Needs a look, or waits for you |
| ! in a triangle | △ | Part of a run failed, or a run is past its time limit |
| Dash in a ring | – | Nothing runs or waits |
| Dashed ring | Dashed ring | Off or not deployed. Its page names the setting or the stack that turns it on |

A tool that another repository deploys can write its runs to `runs/stage=ext<N>-<name>/` of the artifacts bucket. The
first station of stage `N` then shows them as the step `<name> (external)`
([external stages](design/external-stages.md)).

- Each page ends with its `pai` commands to copy.
- Times are UTC.
- A decision that you make in a terminal can take up to 10 minutes to show. To see it at once, click **Refresh**.
- An erased run can show for up to a day. To remove it, click **Refresh everything** in ☰.
- After you update the checkout, restart `pai ui`.

### Overview

The **Overview** lists each thing that needs you, such as a failed drive or a running GPU desktop.

To fix a failed drive, click **How to fix**, and run the steps of the drive page in order. If the error is
`AccessDenied`, deploy `PhysicalAiAutoDataLake` and `PhysicalAiAutoIngest` in the data-lake region. Then upload the
drive again under another drive ID.

A failed drive shows as **Replaced** when a newer drive of the same source and kind has the same files and is ready.
You can then delete the old one: its **Commands** give the plan of `pai data erase`.

> The erase deletes every version of the drive's data, its runs and their records, and cannot be undone. If a run read
> this drive and other drives, the erase deletes the whole run. Read the plan first. Copies in another GPU region stay,
> and `pai data erase-verify <drive>` lists them.

### On a run page

| To | Click with `--operate` | Click without `--operate` |
|---|---|---|
| Start the run again with the same values | **Launch with these parameters** | **Build command** |
| Continue the run from its saved state | **Continue this run** | **Build command: continue** |

**Copy CLI command** copies the `pai launch` line of an ended run. The buttons of the table open the Launch page with
the values of the run. Check them before the dry run:

- Read each value. It comes from the run's `run.json`, which the run's containers can write.
- The page does not send a line that starts with `#`. Free text, such as `WIZ_EXTRA` of NVIDIA AlpaSim, and a
  checkpoint without a sha256 pin become such lines. To send one, check it, then delete the `# `.
- The path, the backend, the instance types, the reservation and the pins are the current defaults, not those of the
  old run. Check them in the plan.

#### A search embed

The run page of `pai search embed` shows **Embed progress**: a bar of the new clips done of all, the clips per
minute and the estimated end while it runs, and the skipped and refused clips. After a stop it gives the clips left:
the next `pai search embed` embeds them. The numbers come from `progress.json` in the run's folder, as in
`pai runs show search/<run-id>`.

#### An AlpaSim run of the world-model renderer

A run of `pai launch alpasim --renderer omnidreams`
([guide](nurec-alpasim-extras.md#21-a-world-model-renderer-pai-launch-alpasim-renderer-omnidreams)) shows its renderer
and container checks in **Results**. NVIDIA OmniDreams makes the front-wide camera, and NVIDIA Omniverse NuRec renders
for the validation scores. If a check failed, fix the cause before you launch again:

| Runner line | What to do |
|---|---|
| `guard_proxy: STOP` | NVIDIA Cosmos Guardrail (`nvidia/Cosmos-Guardrail1`) stopped the run. Read `wizard-output.log` |
| `guard_proxy: END` | Read the line after `END:` in the renderer's log in `txt-logs`. If it names the scene's camera files, convert the scene again |
| `FAIL: … IMDS …`, `FAIL: the Docker daemon does not answer …` | A security control stopped the run. Read **Open log** |
| `FAIL: the billing guard leaves N min …` | Run `pai cache fill`, or raise `guard_min` of `[stages.alpasim]`. A higher guard bills longer |
| `the renderer and the driver share GPU 0` | For a driver plugin that needs more GPU memory, use `--types g7e.12xlarge` |
| Another `FAIL: …` | Fix the input that it names |

#### NVIDIA Alpamayo runs

The results of `pai launch alpamayo-bench --alpamayo-version 2edgesft`, without `--recipe`, come from PhysicalAI-AV and
are confidential ([alpamayo2-edge.md](design/alpamayo2-edge.md)).

### The status of a run

| Status | What to do |
|---|---|
| **Allocated** | It bills nothing. If **Will not start** on its stage page lists it, run `pai runs cancel <dir>/<run-id>` |
| **Lost** | Nothing of it runs. Close its record with `pai runs cancel <dir>/<run-id>` |
| **Past its time limit** | It can be stuck, and it bills until it stops. Read **Open log**, then run `pai runs cancel <dir>/<run-id>` |
| **Did not pass**, **Needs a look**, **With errors** | Read **Results** |
| **Failed** | Read **What went wrong** |

### Results, Use in, Open report and Record

- **Results**: what the run's result file says, with the **Outcome** lamp and warnings first.
- **Use in** (**Build command for** without `--operate`): links that open the Launch page of the next stage with this
  run as its input, such as NuRec to AlpaSim.
- **Open report**: the run's `report.html`, in a sandboxed frame without scripts.
- **Record**: the measurements and the provenance of `run.json`.

Some runs show more:

- **The tag Graded by plugin**: a driver plugin's code ran next to its metrics and could change them.
- **Review the set** (a search): gives the `pai search save` command for the hits that you keep
  ([search-tools.md](search-tools.md#pai-search-save-a-named-set-of-hits)). With `--operate`, it saves the set after a
  dry run.
- **An AlpaSim environment API**: to reach it from your computer, run
  `pai runs forward alpasim-env/<run-id> --local-port 18765`. This port keeps `8765` free for `pai ui`.

### Open in tracker

`pai ui --tracker-url '<template>'` adds **Open in tracker** to each run page. The template is an `https://` URL (or
`http://127.0.0.1:<port>/…` or `http://localhost:<port>/…`) with `{run_id}`, `{dir}` or both. A click sends only these
two values. For MLflow, `pai track log` tags each run with `pai.run_id`, and this template opens it:

```text
https://<mlflow-host>/#/experiments/<id>?searchFilter=tags.%60pai.run_id%60%20%3D%20%27{run_id}%27
```

## Forms (dry run, then confirm)

The forms that start work show only with `--operate`.

1. Fill the form.
2. Click **Dry run** (**Check** on some forms). It starts nothing and shows the plan.
3. Read the plan. The line next to the start button says what it starts and how long it can bill.
4. Within 30 minutes, click the start button with the same input, and confirm the dialog.

**Stop following** ends the follow in the page. On direct EC2, it also ends a launch that waits for capacity, and a
started run is then not relaunched after a Spot reclaim. To stop a run, run `pai runs cancel <dir>/<run-id>`.

### Starting runs (`--operate`)

On the **Launch** page, select a stage and fill its required keys. The other fields are optional:

| Field | What it takes |
|---|---|
| **Path** | **Step Functions**, or **Direct EC2** (`pai launch <stage> --orch ec2`) |
| **Backend** | With **Step Functions**: an EC2 instance or an AWS Batch job |
| **Instance types** | The types to try |
| **Capacity reservation** | A `cr-…` ID, or `none`. Empty takes `[global] gpu_reservation` of `pai.toml`, on the EC2 backend and without **Instance types** |

A reservation bills: an On-Demand Capacity Reservation while it is active, a Capacity Block in advance.

`WIZ_EXTRA` of `pai launch alpasim` runs as code on the GPU instance. Set it only to values that you trust.

The defaults of NuRec, the lidar auto-labels, the auto-label training, AlpaSim and NVIDIA AlpaGym read PhysicalAI-AV,
so their outputs are confidential. AlpaSim with `RENDERER=omnidreams` also takes a scene from your drives
(`NUREC_RUN` or `SCENE_USDZ`) and a driver plugin (`DRIVER_PLUGIN`)
([scenes from your drives](nurec-alpasim-extras.md#scenes-from-your-drives)).

### Uploading from this computer (`--operate`)

- Upload only your own recordings. Do not upload PhysicalAI-AV data, or a copy of it under another name. For
  PhysicalAI-AV, use **Import a public dataset** on the Datasets page ([datasets.md](datasets.md)).
- Your recordings can show people and plates. Keep their clips, captions and variants in the private buckets. Ask your
  legal team how data-protection law applies.

**Upload a drive from this computer** (under **Drives**) takes the values of `pai data upload`. Type an absolute path
with no symbolic link in it.

The drive goes to the restricted bucket. Keep originals there only: `pai preflight` fails while the data lake's `raw/`,
`extracted/` or `runs/ncore/` holds an object or an older version.

### Searching from the Search station (`--operate`)

First run `pai search embed` to build the index. Until then, the controls of the Search station stay off.

- With the [search runtime](search-tools.md#the-search-runtime) deployed, a search starts without a dialog.
- Without it, each search starts a search instance, and the page asks you to confirm first.

**Match** is `--mode`, **Results** is `--k`, and the filters are `--filter`
([Filter by camera and setup](search-tools.md#filter-by-camera-and-setup)).

### Cache (`pai cache fill`)

The **Cache** page shows both sides of the shared cache, as `pai cache status` does ([design](design/cache-fill.md)).

- **GPU side**: to turn it on, set `[tools.cache-fill] enabled = true` in `pai.toml`, then deploy
  `PhysicalAiAutoCacheFill`. The example `pai.toml` turns it on.
- **Data-lake side** (in `--src-region`): fill it before your first upload. A caption job that starts before the fill
  ends stores no caption. If that happened, run `pai launch caption --drive <drive>` after the fill.

**Fill** takes the models, **Force** and `--fill all|models|image|curator|nurec|scenario`.

## Flywheel (`pai flywheel`)

The Flywheel views show the registry of the components of your Spec (`[tools.flywheel] spec` in `pai.toml`), the three
loops and what waits for you ([flywheel-ops.md](flywheel-ops.md)). The run pages show the metric values.

**Approve**, **Reject** and **Save review** write records with your credentials. **Start round** starts an external
trainer's round. They work only with `--operate`.

The Flywheel page (☰ **Flywheel**) leads with **Waiting for you**. If the approved live version changed since a gate
ran, run the gate again first. **PII not redacted** marks a training set that keeps faces or plates unblurred.

### Review mined failures

**Review these failures** has one card for each mined scene
([failure mining](nurec-alpasim-extras.md#failure-mining-and-library-skeletons)). Do not write a result value of a
PhysicalAI-AV suite in a note.

1. Click **Keep** to keep a training scene, or **Drop** with a reason.
2. Optional: label a rollout as **Fail**, **Pass** or **Cannot tell**.
3. Click **Check** for the plan of `pai flywheel review <mine-run> --keep … --drop …`. Then click **Save review** and
   confirm.

### Decide a version

**The Decision panel** leads a gate's run page (`flywheel-gate/`) with the verdict, such as **GO, 1 warning**.

1. Select **Approve** or **Reject**. A reject needs a note. An approval of a verdict that is not GO needs an override
   reason.
2. Click **Check** for the plan of `pai flywheel registry approve|reject`. Then start it and confirm.
3. After an approval, merge the branch and run the `pai infra deploy PhysicalAiAutoBase` plan in your terminal
   ([flywheel-ops.md](flywheel-ops.md#gate-a-harness-upgrade-meta-loop)).

A metric on a small sample reads **indicative** ([words](flywheel-ops.md#words-used-on-this-page)).

On a PASS, the run of the rollout judge's
[agreement check](flywheel-ops.md#the-judges-agreement-check-with-people) gives
`pai flywheel registry approve rollout-judge <version> --evidence flywheel-agreement/<run-id>`. The page approves
nothing.

## Benchmarks (`pai flywheel bench`)

☰ **Benchmarks** shows each suite (one fixed evaluation set) and the runs of its subjects, as
`pai flywheel bench list|show|compare` does ([flywheel-ops.md](flywheel-ops.md#the-benchmark-of-a-study)). It
starts nothing.

## Menu and the GPU desktop

The page calls the [GPU desktop](desktop.md) of `pai desktop` the **GPU workbench**. A desktop bills while it runs, and
a stopped desktop bills for its disk ([cost model](cost-model.md#gpu-desktop)). With `--operate`, ☰ **Workbenches** has
these buttons, each with a confirmation:

| To | Click | Same as |
|---|---|---|
| Start a desktop | **Check plan**, then **Start workbench** within 30 minutes | `pai desktop launch` |
| Open its screen in your browser | **Connect** | `pai desktop connect` |
| Open one of its [web apps](desktop.md#desktop-web-apps-on-your-computer) in your browser | **Open FiftyOne** and the others | `pai desktop app` |
| Stop it | **Stop workbench** or **Stop and terminate** | `pai desktop stop` |

> The stop button acts on every running desktop in the region. Check each instance that its confirmation lists. The
> button says **Stop and terminate** when one of them is not persistent. That desktop saves its workspace, and then the
> instance and its disk are deleted.

- Before **Open Cosmos Dataset Search** works, install it once in the DCV session with `pai-install cds`, which asks you
  to accept its licence terms.
- On the Reconstruction page, **Drive in AlpaSim** and **Open in NuRec viewer** open the app on the desktop's screen
  ([desktop.md](desktop.md#open-gui-apps-from-your-computer)).
- To add **Open Virtual Engineering Workbench**, set the https address of your portal as `vew_url` in the `[ui]`
  section of `pai.toml`.

## Checks (`pai setup`, `pai preflight`, `pai status`, `pai smoke`)

☰ **Checks** runs these four commands with the credentials and regions of `pai ui`, without `--operate`, because they
only read. A line that did not pass shows its fix. `pai preflight` checks the Hugging Face licences only if the shell
that started `pai ui` exported `HF_TOKEN`.

## Pins (`pai pins status`)

☰ **Pins** shows what to update, as `pai pins status` does
([pinned-dependencies.md](pinned-dependencies.md#checking-for-updates-pai-pins-status)). The launches refuse a deployed
`pins.env` that differs in the pins that it uses (×), and **Next** gives the deploy plan of each stack that is due.
It is the only page that loads anything from outside the computer, from the URLs of `pins/`.

## Datasets (`pai data sources`)

☰ **Datasets** shows each data source of the data lake with its licence, blur state, drives and checks
([datasets.md](datasets.md)). Before you use **Import a public dataset**, read and accept the licence terms for your
use. **How to import** gives the plan lines in order.

## ODD coverage (`pai data coverage`)

☰ **Datasets** › **ODD coverage** shows how many hours of your clips hold each tag value, as `pai data coverage` does
([datasets.md](datasets.md#9-odd-coverage-pai-data-coverage)). **Target ODD** gives each requirement and how much the
data is short by. Set the ODD file with `[ui] odd_file` in `pai.toml`.

## Scenarios (`pai scenario preview`)

☰ **Scenarios** shows the runs of `pai scenario preview`, each with its verdict
([scenario-builder.md](scenario-builder.md)). A preview's page plays the front camera and the bird's-eye view in step.
The render is schematic. Its **Commands** give the plans of the next steps ([routes](scenario-builder.md#routes)). The
page starts nothing.

## Agent guard (`pai agent`)

☰ **Agent guard** shows what `pai agent profile` and `pai agent audit` show, read-only
([agent autonomy](design/agent-autonomy.md)). Run the `pai agent allow|remove|set` plans in your own terminal.

## Permissions

`pai ui` uses your AWS credentials. A missing permission shows as an error on that part of the page only.

- **Read-only use**: `sts:GetCallerIdentity`, and `ssm:GetParameter` and `ssm:GetParameters` on `/pai-auto/*`. Also
  `s3:ListBucket` and `s3:GetObject` on the artifacts bucket and the data lake, with `kms:Decrypt` on their keys. Also
  `states:ListExecutions`, `states:DescribeExecution`, `states:GetExecutionHistory`, `states:DescribeStateMachine`,
  `batch:ListJobs`, `batch:DescribeJobs` and `ec2:DescribeInstances`, in both regions.
- **Logs**: `logs:GetLogEvents` on `/pai-auto/batch/ingest`, `/pai-auto/batch/gpu`, `/pai-auto/batch/search` and
  `/aws/batch/job`.
- **ODD coverage**: `s3vectors:ListVectors` and `s3vectors:GetVectors` on the live index, with `kms:Decrypt`.
- **Cache**: `codebuild:ListBuildsForProject`, `codebuild:BatchGetBuilds` and `ecr:DescribeImages`.
- **Checks**: what the four commands read, and `lambda:InvokeFunction` on the token and network check of `pai setup`.
- **Upload**: `s3:PutObject` on `catalog/drives/*` of the data lake and on `raw/*` and `private/drives/*` of the
  restricted bucket, with `kms:GenerateDataKey` on their keys.
- **The desktop**: the session permissions of [ADR-001](adr/ADR-001-no-public-ip-desktop.md). The apps also need
  `ssm:SendCommand` with `AWS-RunShellScript` and `ssm:GetCommandInvocation`. **Open on the workbench** also needs
  `ssm:DescribeInstanceInformation`.
- **Other starts**: what the matching command needs.
- **Approve, Reject and Save review**: `s3:PutObject` on `registry/*` of the artifacts bucket in the home GPU region,
  and for a review on `runs/stage=flywheel-review/*` and the run register.

## Themes

The page takes its look from a theme: `cloudscape` (the default, light and dark) or `instrument` (a dark instrument
panel). `pai ui --theme instrument` sets it for one session, and `--mode auto|light|dark` sets the mode. To update the
Cloudscape values or to add a theme, follow [Themes](design/pipeline-ui.md#themes) of the UI design.

## Checks after deployment

On a real deployment, open each page against the deployed stacks. Then do one dry run and one start from the Launch,
Upload and Cache forms, and one search.
