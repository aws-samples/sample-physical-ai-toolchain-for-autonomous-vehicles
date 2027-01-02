---
name: pai-ingest
description: Brings data into the lake with pai data (camera videos and ROS or MCAP recordings as drives, catalogue records, the recording verdict, NCore conversion, copies to the GPU side, face and plate blurring, public datasets such as ZOD, nuScenes and PhysicalAI-AV, bench sample sets and SFT data). Use when an operator wants to ingest or upload a drive, add a source, vehicle, rig or mount, check a drive before GPU spend, convert a recording for NuRec, import a public dataset, or find, erase or restore a drive's data. Not for GPU stage starts (pai-launch), run diagnosis (pai-inspect), clip search (pai-search) or deploys (pai-setup-deploy).
---

# pai-ingest

## Purpose

Data gets into the lake through `pai data`. An upload is one drive of a source in the catalogue. It goes to
`raw/source=<source>/drive_id=<id>/` of the restricted bucket with its drive record. It starts Stages 1 to 3a by
itself (QC, optional anonymisation, split into clips, auto-captions). A recording also gets a verdict and can become
an NCore sequence for NuRec and auto-labelling. A public dataset comes in as drives of the same clip layout. The
agent runs the reads and the plans; each upload, stage, import, job and copy starts only with the operator's `--yes`.

## When to use

- "Upload this video or recording as drive X", "what will this upload cost".
- "Add our source, vehicle, sensor rig and its calibration", "the kit moved to another vehicle", "what is in the
  catalogue".
- "Did the recording pass", "why did drive X fail", "is it NCore-ready", "what can drive X support before GPU spend".
- "Convert seconds A to B of drive X to NCore", "get it into the artifacts bucket for NuRec".
- "The GPU region has no clips of drive X".
- "Our logs are another format", "we wrote an NCore converter: how does its sequence get to NuRec".
- "Blur faces and plates before split".
- "Import two scenes of ZOD", "stage our ZOD download", "import PhysicalAI-AV scenes", "what does each source hold".
- "How many hours of rain or night do we have", "what is missing for our ODD".
- "Make a bench sample set from drive X", "make SFT data for the Alpamayo 2 Edge recipe".
- "What came from drive X", "erase drive X", "restore drive X from the archive", "which objects miss their PII tag".

## Not for

- Starting a GPU stage on the data (NuRec, auto-labels, captions, the Alpamayo 2 Edge bench or its SFT recipe): the
  `pai-launch` skill.
- Following a run, job or execution, why it failed, or an `AccessDenied` on a clip: `pai-inspect`.
- Tags, embeddings and queries of the clip index: `pai-search`.
- Turning a gate on and deploying its stacks: `pai-setup-deploy`. The data-lake cache fill: `pai-ops`.
- A pin of a public dataset (another TartanDrive recording; a later BOREAS_AS_OF, a Boreas or Argoverse 2 index):
  `pai-pins` and `docs/datasets.md` "An automatic download: nothing to do"
  (`references/public-datasets.md` has the pointers).
- PhysicalAI-AV clips through `pai data upload`: it refuses them. Use `pai data import physicalai-av` (below), or the
  clip ID in a GPU stage (`pai launch nurec --clip-id <uuid>`, `pai-launch`).

## Prerequisites

- `PhysicalAiAutoIngest` (default set) in the data-lake region. `upload`, `status`, `ncore` and `anonymise-upload`
  use `--src-region`. `sync-clips`, `sync-ncore` and `sync-samples` write the artifacts bucket in `--region` with
  operator credentials; `ncore-export` and `samples` do it through their own jobs.
- The gates in the deployment's `pai.toml` (`pai config show` prints them): `enabled = true` under
  `[stages.recordings]` for recordings and `pai data ncore`, `[stages.anonymise]` for the blur (and its models),
  `[stages.dataset-import]` for public datasets. `[stages.captions]` is on unless `enabled = false`.
- With the captions on, plan `pai cache fill` (`pai-ops`) before the first upload.
- The local rig check: `pip install -r requirements-dev.txt` (rosbags, PyYAML).
- What an upload, a recording job and an NCore job bill: `docs/cost-model.md` "Ingest options".

## Tasks

`pai <cmd> --help` gives each command's flags; `pai commands` gives the kinds. A plan's `next:` line is the command
of the next step, in plan form (`next: pai data status --run <run>`): follow it.

### Upload a camera video

`pai data upload /abs/path/camera_front.mp4 --camera front [--source S] [--drive D] [--start UTC]`. The plan prints
the checks, the drive ID and each write. It refuses PhysicalAI-AV paths, links, files that are not videos and missing
anonymisation models. After the start, QC, the anonymise job (with its gate) and split run by themselves.
`pai data status --drive D` shows each file's stages. Drive IDs, file names and the clips' `pai-pii` class:
`references/drives-and-uploads.md`.

### Record sources, licences, vehicles, rigs, calibrations and mounts

`pai data catalog import /abs/path/records.yaml`: one file with the lists `sources`, `licences`, `vehicles`,
`rig-revisions`, `calibrations` and `mounts` (`docs/design/multi-sensor-ingest.md#catalogue-records`). The plan
checks each record and lists each write. Each record is written once: to close a mount, import the same mount with
its `end`. `pai data catalog list [--type mounts]` shows the records.

### Upload a recording and read its verdict

1. Offline, from the repository root: `python3 -I containers/recording/recording.py probe --local-file <dir>`, then
   a `rig.yaml` and `python3 -I containers/recording/recording_rig.py check rig.yaml <dir>`. Or use the catalogue's
   records.
2. `pai data upload /abs/path/<dir> --rig /abs/path/rig.yaml`, or `--vehicle van01` for the catalogue's rig. The
   start prints `DRIVE_ID=<id>`.
3. `pai data status --drive <id>`: `PASS` or `FAIL`, the reasons and warnings, `ncore_ready` and `ncore_blockers`,
   and the `next:` command. An agent reads the verdicts, never the videos.

### Check a drive before GPU spend

`pai data readiness <drive> [--split /abs/split.csv]` (read): each study step (NCore, NuRec, closed loop, map,
training, …) is `yes`, `limited`, `no` or `unknown` with its reason, then the next plan. Read it again after each
step. It also shows the captioned windows: for a drive uploaded before the cache fill ended, plan
`pai launch caption --drive <drive>` (`pai-launch`).

### Convert a window to NCore and copy it to the GPU side

1. `pai data ncore --drive <drive> [--start-s 10] [--duration-s 20]`. The plan refuses a drive that is not
   NCore-ready. With the anonymise gate, it refuses until the anonymise job is done. The start prints `RUN_ID=<run>`.
   For a scene around a clip or search hit, take the `--start-s` of the `nurec:` line of `pai search show` or of the
   clip page's **NuRec scene** in `pai ui` (20 s with the clip in the middle, inside the drive).
2. `pai data status --run <run>`: the checks, PASS or FAIL, and the `poses:` warnings.
3. `pai data ncore-export --drive <drive> --run <run> --allow-unredacted`: a PASS run to the same keys of the
   artifacts bucket (`--region`).
4. The NuRec or auto-label plan with the values that the export prints: the `pai-launch` skill.

Each step's IDs and values, the warnings, the projection images, the lidar model and a Transfer run's NCore copy
(`pai data sync-ncore`): `references/ncore.md`.

### Copy a drive's clips to the GPU side

`pai data sync-clips --drive <drive>` plans an `aws s3 sync --dryrun` of the drive's window folder (the clips,
`clips.json`, `done/` and the sidecars) to the same keys of the artifacts bucket. The copy is not needed with
`[storage] data_lake_read = true` (same region) or `[storage.replica] enabled = true`, except for clips that existed
before the replica. The Cosmos 3 stages read the artifacts bucket only: with `data_lake_read`, they still need the
copy.

### Logs in another format

Write no converter in this repository. Point the owner at NuRec Onboard or NCore's `ncore-data-conversion` skill. The
operator copies the sequence to `s3://<artifacts-bucket>/datasets/<folder>/` with their own credentials. Then plan
`pai launch nurec --dataset-s3 s3://<artifacts-bucket>/datasets/<folder>/` (`pai-launch`). Detail:
`references/foreign-formats.md`.

### Import a public dataset

1. Copy `containers/dataset_import/<source>.records.example.yaml`, set `allowed_regions`, then plan
   `pai data catalog import /abs/path/records.yaml`.
2. A staged origin (`zod`): the operator downloads it, then plan `pai data stage <source> /abs/path/<dir>`.
   A fetched origin needs no stage.
3. `pai data import <source>` with `--scenes <id>,…`, `--manifest /abs/path/ids.txt` or `--limit <n>`, and
   `--cameras`, `--no-caption` or `--ncore` (`pai data import zod --limit 2`). Start with one or two scenes. The
   start prints one `RUN_ID=` per shard; `pai runs watch dataset-import/<run>` follows one.
4. `pai data sources [--json]` (read): each source's licence, origin, profile and drives.

Each operator reads and accepts each dataset's licence; an ended term gives a warning, not a refusal. Per source,
NCore, maps and refusals: `references/public-datasets.md`.

### Read the ODD coverage of the data

- `pai data coverage [--source <source>] [--json]` (read): the windows and hours of each tag value of the clip index,
  per source and in total, and each field's unknown share, as of the last `pai search embed`.
- Against a target ODD: copy `docs/examples/odd-urban-day.yaml`, then `pai data coverage --odd /abs/path/odd.yaml`.
  It prints each requirement with its gap and exits 1 when one is short. Detail: `docs/datasets.md` "ODD coverage".
- `pai ui` shows the same on Datasets › ODD coverage (`#/coverage`); `[ui] odd_file` in `pai.toml` keeps a target ODD
  on its Overview.

### Make a bench sample set or SFT data

- An operator set: `pai data upload-samples /abs/path/set --name set01`.
- From an NCore window, a billed Fargate job:
  `pai data samples --drive <drive> --run <ncore-run> --t0 4.0,9.5 --name own01 --allow-unredacted`. After the job
  ends: `pai data sync-samples --drive <drive> --run <ncore-run> --name own01`. `--sequence-s3 s3://…/` replaces
  `--drive` and `--run`.
- SFT data takes a whole sequence of the artifacts bucket, with no `--drive`, `--run` or `--t0`:
  `pai data samples --sequence-s3 s3://…/ --format recipe --name recipe01 --allow-unredacted`.

The bench and the recipe runs: `pai-launch`. Detail and refusals: `references/sample-sets.md`.

### Set up the anonymisation models (once per deployment)

The operator accepts the EgoBlur licence and downloads the Gen 2 models as `face.jit` and `lp.jit`. Then
`pai data anonymise-stage --dir /abs/folder` (offline) checks them and prints the `pai.toml` line, and
`pai data anonymise-upload --dir /abs/folder` plans the upload. The steps and the deploy:
`references/anonymise-models.md`.

### Find, erase or restore a drive's data

- `pai data find D` (read): everything that came from drive D. It deletes nothing.
- `pai data erase D` (run): the plan and its digest. The hand-over rule is in "Skill rules".
- `pai data erase-verify D` (read; exit 1 when a check fails).
- `pai data restore D [--days N]` (run), after a read fails with `InvalidObjectState`.
- `pai data pii-report` (read): a sample of objects whose `pai-pii` tag is missing, invalid or different.

What each covers and the manual steps: `references/erase-restore.md`.

## Skill rules

- No `aws s3 cp` and no UI start does what an upload, stage, import, job or copy does.
- `--allow-unredacted` says that the copy holds unredacted camera frames, poses and places. `ncore-export` and
  `samples` require it. `sync-clips` requires it only for a source with `private_places: true` (its clips stay
  unredacted); any other drive copies without it and prints a note.
- PhysicalAI-AV data and anything made from it go into the data lake only through `pai data import physicalai-av`;
  `pai data upload` refuses them. Your recordings and blurred video are personal data too: do not copy `cameras/` or
  `raw/` out.
- The erase is the owner's decision. Run its plan only. Hand the operator
  `pai data erase D --yes --plan-digest DIGEST` only after the owner says so and has read `pai data find D` and the
  plan's lines on runs that other drives went into.
- The operator downloads the EgoBlur weights and each public dataset; never commit or bundle them.
- No token in a path, a rig file or a command. A dataset's download link (ZOD's download link) is the operator's, in
  their own terminal.
- Give absolute local paths with no link in any part: the CLI refuses a path or `--rig` with a link.

## References

- Read `references/drives-and-uploads.md` for drive IDs, file names, the steps after an upload starts, the verdict,
  readiness, captions, the catalogue records and the limits.
- Read `references/ncore.md` for NuRec with the drive's lidar, the NCore conversion, its checks and warnings, the
  export and the next stage.
- Read `references/foreign-formats.md` when the logs are in another format, and for the upstream NVIDIA skills.
- Read `references/public-datasets.md` before you plan a stage or an import of a public dataset.
- Read `references/sample-sets.md` for bench sample sets and SFT recipe data.
- Read `references/anonymise-models.md` when you set up the EgoBlur models.
- Read `references/erase-restore.md` before a find, erase, erase-verify, restore or PII report.
- Read `references/troubleshooting.md` when an upload, verdict, NCore job, copy or import fails or refuses.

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
