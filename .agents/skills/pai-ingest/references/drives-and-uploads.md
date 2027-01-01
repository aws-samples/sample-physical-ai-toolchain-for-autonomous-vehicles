# Drives, uploads, verdicts and the catalogue

Read this file when you plan `pai data upload` or `pai data catalog import`, read a drive's verdict, readiness or
captions, or need the rules for drive IDs and file names.

## Drives and names

- `--source` names the source record (`pai data catalog list --type sources`). Without it, the source is `own`. A
  source without a record gets the built-in policy, with a warning: opaque IDs, the local file names, the date only,
  the data lake's Region.
- The drive ID comes from the source's `drive_id_format`:
  - `opaque`: `d` and 10 characters from the files' sha256. The same files give the same drive, so a second try
    resumes.
  - `readable`: `<vehicle>-<YYYYMMDD>-<HHMMSS>`.
- `--drive` sets another ID: lower-case letters, digits and `-`, 3 to 63 characters.
- If another drive holds the ID (the same files with another rig), the upload takes the next ID with a warning (`-r1`,
  or another opaque ID).
- A video is one `.mp4`, `.mov` or `.m4v` file in any letter case, and one camera. `--camera front` makes it
  `<camera>.mp4`. Its start is `--start` (UTC) or the mp4's creation time.
- A recording is one folder (`.mcap`, `.bag`, `.db3`, ROS 2 bag folders) or one `.mcap`, `.bag` or `.db3` file. Its
  `rig.yaml` is `--rig <rig.yaml>`. Without `--rig`, the upload takes the catalogue's rig: the mount on `--vehicle` at
  the recording's start (or `--mount`), with its rig revision, vehicle and calibration (`--calibration` names another).
  A source with `catalog_rig: true` takes only the catalogue's rig.
- OS files (`.DS_Store`, `._*`, `Thumbs.db`, `desktop.ini`) stay on this computer, each with a note in the plan. So do
  the files in a bag folder that its `metadata.yaml` does not name.
- The files keep their names, with each character other than a letter, a digit or `._-` as `_` (`Front Cam.MCAP` →
  `Front_Cam.mcap`; the plan prints each). The files of a bag folder keep the names that its `metadata.yaml` gives.
- A source with `neutral_names: true` gets neutral names (`part-0001.mcap`, `dir-01/`).
- A reserved name (`upload.json`, `rig.yaml`, …) goes up as `_<name>`.
- The local names and the start time go into the private record, which no person reads back.

## A camera video, after the start

QC runs on Fargate. A pass goes on to split (with the anonymise gate, the anonymise job runs first). A fail goes to
`quarantine/`.

Split cuts the drive's 4 s windows on every camera into `clips/source=…/drive_id=…/window=4s/`. It writes
`clips.json` once every camera is cut. Until then, `pai data status --drive D` shows `split incomplete: <camera>`. A
drive's clips are written once: a second split warns and keeps the clips.

Each clip has the tag `pai-pii`: `unredacted` without the anonymise gate, `redacted` after it (`unredacted` for a
source with `private_places`). The run's register record has the class of its outputs as `pii_out`.

## A recording

1. Offline, on this computer, from the repository root, list the topics and types:
   `python3 -I containers/recording/recording.py probe --local-file <dir>`.
2. Write a `rig.yaml` (`docs/design/multi-sensor-ingest.md#rig-file`), then check it:
   `python3 -I containers/recording/recording_rig.py check rig.yaml <dir>`. Or use the catalogue records (below).
3. `pai data upload /abs/path/<dir> --rig /abs/path/rig.yaml` (or `--vehicle van01` for the catalogue's rig; or the
   path of one `.mcap`, `.bag` or `.db3`). The plan shows the rig checked against the recording, the drive ID and
   each write (`rig.yaml` last).
4. The start prints `DRIVE_ID=<id>`. Each recording file gets a probe job (its verdict in `validated/` or
   `quarantine/`). `rig.yaml` starts the recording job, which writes its own run folder `extracted/…/run_id=<run>/`
   in the restricted bucket.
5. `pai data status --drive <id>` shows:
   - the newest extraction run's `PASS` or `FAIL`, its `reasons` and `warnings`;
   - `ncore_ready` and `ncore_blockers`;
   - the `current:` run (the newest PASS) when a later run failed;
   - the `next:` command.

   If there is no verdict yet, read again: the extraction takes minutes. The payload there opens only for the ingest
   jobs: an agent reads the verdicts, never the videos.

## Readiness before GPU spend

`pai data readiness <id> [--split /abs/split.csv]` (read) gives the study steps that the drive supports: NCore,
poses, NuRec, closed loop, actors, map, log-to-sim, open loop, Transfer, training, held out, ODD. Each step is `yes`,
`limited: <reason>`, `no: <reason>` or `unknown: <what is not recorded>`, and the output ends with the next plan.

The rows follow the records: read it again after each step (NCore, export, NuRec, auto-labels, a map). It prints
states, counts and IDs only.

## Captions

- Auto-captions run one GPU Batch job per drive (its `clips.json`), unless `[stages.captions] enabled = false`.
- The caption job stores a caption only after the Cosmos text guardrail passes it.
- The job needs the word lists and the caption image of the data-lake fill. With the captions on, plan
  `pai cache fill` (`pai-ops`) before the first upload.
- A drive uploaded before that fill ends has no captions. `pai data readiness <drive>` shows its captioned windows,
  and the plan `pai launch caption --drive <drive>` (`pai-launch`) captions it.

## The drives list and the UI

- `pai data status` lists the drives. `--vehicle V`, `--month YYYY-MM` and `--campaign C` keep the drives whose
  catalogue record matches.
- `pai ui` shows each drive's ingest steps, a lane per camera with the Batch job on its way, on its Overview (home,
  `#/`) and the Ingest page.
- The UI's Ingest station runs the same uploads (`pai ui --operate`, the operator's).

## Catalogue records

1. Write one `records.yaml` with the lists `sources`, `licences`, `vehicles`, `rig-revisions`, `calibrations` and
   `mounts` (`docs/design/multi-sensor-ingest.md#catalogue-records`). A vehicle ID is a pseudonym, never a VIN. Times
   are quoted ISO 8601 UTC.
2. The source of a public dataset has a licence record `<source>-l<NNN>`: the licence's name, URL, attribution,
   notice, citation and optional term. The import carries it with the data (`docs/design/datasets.md` D1). Examples:
   `containers/dataset_import/<source>.records.example.yaml`.
3. `pai data catalog import /abs/path/records.yaml`: the plan checks each record, renders each rig revision,
   calibration and mount that it writes through the rig reader, reads the catalogue and lists each write.
4. Each record is written once. To close a mount, import the same mount with its `end`. A changed record needs
   another ID (`<rig>-cal002`).
5. `pai data catalog list [--type mounts]` shows the records.

## Limits

- Paths are local to this computer. The CLI makes them absolute and does not follow links: it refuses a path or
  `--rig` with a link in any part, so give the path that the link points to.
- One upload per command.
- The recording job's job-hour cost is not measured. `docs/cost-model.md` "Ingest options" gives the sizes of the
  probe and the recording job.
