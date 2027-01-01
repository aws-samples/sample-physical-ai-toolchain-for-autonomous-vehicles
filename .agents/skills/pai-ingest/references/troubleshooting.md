# Troubleshooting ingest

Read this file when an upload, a catalogue import, a recording verdict, an NCore job, a clip copy or a dataset import
fails or refuses.

| Symptom | Diagnose with |
|---|---|
| Upload refused: anonymisation models missing or the gate not deployed | `pai preflight` (Anonymisation), `pai infra diff PhysicalAiAutoIngest`; the models: `references/anonymise-models.md` |
| Upload refused: recording queue missing | `pai setup` (recordings line); `[stages.recordings] enabled = true` and a deploy |
| Upload refused: no mount or rig revision record (no `--rig`) | `pai data catalog list`; then `pai data catalog import`, or give `--rig` |
| Upload refused: a path with a link | give the path that the link points to (`references/drives-and-uploads.md` "Limits") |
| `warning: the drive ID … holds another drive` | the upload took the next ID; the same files with the same rig resume the first |
| Upload refused: `name_collision:<key>` or `bad_path:<path>` inside a bag folder | two local names give one key, or a bag file's own name has other characters: rename the file (the bag's names come from its `metadata.yaml`) |
| `FAIL` verdict | `pai data status --drive D` reasons; `no_summary` means run `mcap recover` first. Timing (coverage, rate, gaps, latency, offsets below 1 s, clock) only warns; `required` is true by default only for cameras and the `poses` sensor |
| `ncore_ready: False` | `ncore_blockers` in `pai data status --drive D`: poses, `no_sensors` (no camera or lidar that NCore can take), or latency, sensor offsets or clock lag (one clock for NCore). The warning `low_turning:<seconds>` does not block: the drive turns too little to check the camera clocks, so look at the projection images of the NCore run. A camera without intrinsics, `T_sensor_rig` or an optical frame is only a `*_skipped` warning: NCore leaves it out |
| `data ncore` refused: anonymise has not written `anonymised/…/` | `pai runs jobs --queue anonymise`; plan again when it SUCCEEDED |
| NCore checks FAIL | `pai data status --run R` (`no_sensors`: the `*_skipped:<id>` warnings say why); `pai runs show ncore/R --lake` |
| A lidar without a lidar model (`checks.json` `lidar_models`, `lidar_model_none:<id>`) | plan NuRec on a lidar only with its model: convert the window again (`references/ncore.md`). The imports write a lidar model of at most `NUREC_LIDAR_COLUMNS_MAX` columns and no `NUREC_REFUSED_CAMERA_MODEL` camera |
| GPU stage finds no clips | `pai data sync-clips --drive D` plan, or `pai status` for the gates |
| A drive has no captions (`pai data readiness D`: `0 of <n> windows captioned`) | `pai cache status` (the data-lake side), `pai runs list caption`; after the fill, the plan `pai launch caption --drive D` (`pai-launch`) |
| `split incomplete: <camera>` | `pai runs jobs` (the split job of that camera and its log). With `[stages.anonymise]` on, the split starts after the anonymise job of that camera: with no split job, look at that one. A job that reached its time limit: raise `[stages.ingest] split_timeout_hours`; a log with `No space left on device`: raise `disk_gib` there. Then deploy `PhysicalAiAutoIngest`. The status reason `Your Spot Task was interrupted`: AWS took the capacity back on each attempt, and no change is necessary. A failed split does not run again by itself. The operator then submits it once more (`aws batch submit-job`, a billed start): the queue `/pai-auto/ingest/job-queue-name`, the job definition `/pai-auto/ingest/split-job-definition` (without a revision: the failed job has the old limit), and the variables `SPLIT_QC_KEY` (of the failed job), `PAI_EVENT_TIME` (the time now in UTC, `YYYY-MM-DDThh:mm:ssZ`) and `PAI_EVENT_ID` (a new UUID). Where only the EventBridge rule roles may submit to that queue (`docs/organisation-rollout.md`), erase the drive (`references/erase-restore.md`) and ingest it again |
| An import run has no `run.json`, or only `error:<type>` | `pai runs jobs --queue dataset-import`, then `pai runs job <job-id>:<index>` (the shard's child: its status reason and log) |
| Catalogue import refused | its `refused:` lines; a record is written once, so a changed record needs another ID (`<rig>-cal002`) |
| `InvalidObjectState` on a read | the object is archived: `references/erase-restore.md` "Restore archived data" |
