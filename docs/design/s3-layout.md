# Design: the S3 layout, identifiers and data governance

This record covers the buckets, keys and records of every stage, and the rules for erasure and expiry.
`PhysicalAiAutoDataLake`, `PhysicalAiAutoArtifacts` and `PhysicalAiAutoQuery` build them, and always deploy.
[ADR-008](../adr/ADR-008-s3-layout.md) records the decision. Every template, enum and number lives once, in
`stacks/layout.py`. Keys hold no personal data, because listings and logs show them.

## Buckets

The restricted bucket (`RestrictedKey`) holds everything before anonymisation. The data lake (`DataLakeKey`) holds
anonymised data, clips, models and the catalogue. The artifacts bucket (`ArtifactsKey`) holds run outputs, copies,
code and the cache ([names](../naming-conventions.md#buckets)).

To bring your own bucket, set `restricted_bucket`, `datalake_bucket` or `artifacts_bucket` in `[storage]`, with
`restricted_key_arn`, `datalake_key_arn` or `artifacts_key_arn`. Add the denies that `pai preflight` prints for a
restricted bucket, and `DenyRegisterOverwrite` for a data lake ([policies](../organisation-rollout.md#data-handling),
[deploy](../deployment-options.md#use-your-own-network-or-buckets)).

## The tree

```
HOME REGION
pai-auto-restricted-<account>-<region>-an     allowlist read deny
  raw/source=<src>/drive_id=<drive_id>/
  validated/ quarantine/ source=<src>/drive_id=<drive_id>/<file>.qc.json
  extracted/ ncore/ source=<src>/drive_id=<drive_id>/run_id=<run_id>/
  runs/stage=<stage>/dt=<YYYY-MM-DD>/run_id=<run_id>/
  private/drives/<drive_id>.json
pai-auto-datalake-<account>-<region>-an
  anonymised/source=<src>/drive_id=<drive_id>/<file> <file>.anon.json
  clips/source=<src>/drive_id=<drive_id>/window=<L>s/clip=<NNNNNN>/<camera>.mp4
  runs/stage=<stage>/dt=<YYYY-MM-DD>/run_id=<run_id>/
  catalog/{runs,status,pipelines,drives,sources,vehicles,rig-revisions,calibrations,mounts,licences,erasures}/
  models/family=<f>/model=<m>/rev=<rev>/
  datasets/ code/ lineage/ athena-results/
EACH GPU REGION
pai-auto-artifacts-<account>-<region>-an
  runs/ checkpoints/ stage=<stage>/dt=<YYYY-MM-DD>/run_id=<run_id>/
  clips/ ncore/ maps/                          copies (same keys), dataset imports, sample sets
  datasets/<kind>/dataset=<name>/version=v<NNN>/
  models/family=<f>/model=<m>/run_id=<run_id>/
  registry/ code/ state/ cache/ desktop/
```

Each variable segment is `name=value`, and the name is the column name in every table.

## Run folders

Only its run writes a run folder, and the folder does not change after the final status. A reference to a run
(`RESUME_FROM`) is `<run_id>`, `<stage>/<run_id>` or the folder's `s3://` URI.

## Identifiers

### Run ID

A run ID is a lower-case ULID. The starter of a run allocates it once, and every attempt reuses it. The job name is
`<stage>-<run_id>`.

### Drive ID, recording and variant

A drive ID matches `[a-z0-9][a-z0-9-]{2,62}`, in the form that the source's `drive_id_format` picks. `opaque`, the
default, comes from the sha256 of the files, so a retry resumes. Use `readable` (`<vehicle>-<YYYYMMDD>-<HHMMSS>`) only
when the vehicle and time identify no person, because the ID stays after an erasure. A variant, such as a trim, is its
own drive, and an erasure of its original does not reach it.

### Clip ID

Clip `k` is the window `[k·L, (k+1)·L)` of its drive, and its ID is `<drive_id>-<L>s-<NNNNNN>`. NVIDIA PhysicalAI-AV
clips streamed from the Hub keep NVIDIA's UUID and have no drive record.

## Records and the catalogue

### Run register

`catalog/runs/dt=<dt>/<run_id>.json` records each run's inputs (`drive_ids`, `parents`), PII classes and
`deadline_at`. Only allocators write it, with `If-None-Match: *`, so erasure trusts it. A bucket-policy deny refuses
an overwrite, and `pai infra deploy` probes that deny.

### Status records and attempt fencing

`catalog/status/stage=<stage>/dt=<dt>/<run_id>.json` holds each run's status. A claim writes `running` with `If-Match`,
so one attempt wins. A runner writes `run.json` before the final status. `pai runs cancel STAGE/RUN_ID` stops a run,
and `pai runs repair STAGE/RUN_ID` completes its status from `run.json`.

### Where the record tools run

The deploys put `layout.py` and `run_catalog.py` next to each runner. A host needs boto3 or AWS CLI v2 2.22.5 or newer.

### Drive records

`catalog/drives/<drive_id>.json`, with `status` `active`, `erasing` or `erased`, is a drive's entry point. The
private record in the restricted bucket holds the start time and file names, for the recording job only.

### Sources, vehicles, rigs, mounts and calibrations

`pai data catalog import <file.yaml>` writes these records, and `pai data catalog list` reads them
([format](multi-sensor-ingest.md#catalogue-records)).

### Datasets and versions

A writer claims `version=v<NNN>` with `If-None-Match` on `version.json`, and writes `COMPLETE` last. Readers open a
version only through `open_version` (`scripts/dataset_version.py`), which needs `COMPLETE` and no `REVOKED`. A
training manifest row has `drive_ids`, `clip_ids`, `sources`, `pii` and `split`.

### Flywheel registry

`registry/component=<c>/version=<sha256>/record.json`, in the artifacts bucket of the first `[global] gpu_regions`
entry, holds one version of a Flywheel Spec component and its state. Only `bin/flywheel.py`, with the operator's
credentials, writes it.

### Flywheel cycles

A cycle record, `runs/stage=flywheel-cycle/…/cycle.json`, links the runs of one loop iteration. Its register record
names every run and drive, so `pai data erase` of a drive also erases the cycle.

## PII classes

Every data object carries the `pai-pii` tag. `unredacted` means that a person or a private place can be identified
(uploads, NVIDIA NCore, clips without anonymisation). `redacted` means blurred, still personal data (anonymised clips,
PhysicalAI-AV). A `private_places` source stays `unredacted`. `none` identifies nobody (metrics, logs).

- Outputs get the highest class of the inputs, and only the stages in `PII_OUT` lower it. A missing tag counts as
  `unredacted`. `scripts/s3_put.py` tags at PUT.
- Roles that read the data lake's `clips/` have no tag condition by default. With `[stages.anonymise] enabled`, they
  cannot read a clip tagged `unredacted`, but an untagged clip stays readable. With `[storage] pii_strict_reads`, they
  read only `redacted` or `none`.
- Replication (`[storage.replica]`) copies only `redacted` and `none`.

## Erasure

An erasure deletes whole drives and cannot be undone. `pai data find <drive>` counts the versions and open uploads
under each key that holds `drive_id=<drive_id>`, in each run whose register record lists the drive, and in the runs
below them. It also lists manual stores, such as the desktop.

**Erase.** Read the plan of `pai data erase <drive>`. It lists each run, the other drives in a shared run, and a plan
digest. Start it with `--yes --plan-digest <digest>`. After a stop, read the plan again and start with its digest.
Each run goes with its checkpoints, promoted `models/` and `datasets/` copies. A Policy candidate under
`models/alpasim/` stays. The drive ID stays in the S3 Metadata journal and access logs (90 days by default), the
inventory (30) and the log groups.

**Other GPU regions.** The erase reaches only the artifacts bucket of its `--region`. Run
`pai data erase-verify <drive>`. Under each prefix that it lists, delete each version and delete marker
(`aws s3api list-object-versions`) and abort each upload (`aws s3api list-multipart-uploads`). Repeat until it exits 0.

**PhysicalAI-AV.** On a deletion notice from NVIDIA, or at the end of the agreement, run
`pai data erase physicalai-av-<uuid>` for each imported clip. Delete every version of the streamed clips by hand: in
`cache/hf/` of each GPU region, in the run folders and `checkpoints/` of the runs whose status records name the clip
and of the runs below them, and on the desktop.

## Lifecycle and archive

`[storage.lifecycle] raw_retention_days` has no default. It expires `raw/`, `extracted/` and `ncore/` of the restricted
bucket and the copies tagged `pai-pii=unredacted` under `PII_PREFIXES` (not `models/` or `cache/`), and the old
version stays for the noncurrent days. A hard deadline needs `pai data erase`. The restricted payloads use the archive
tiers (`[storage] archive = false` turns them off). If a read fails with `InvalidObjectState`, run
`pai data restore <drive>`. Retrieval takes 3 to 12 hours.

## How to query

`pai runs list <stage>`, `pai data find <drive>` and `pai runs lineage <stage>/<run-id>` answer most questions.
`PhysicalAiAutoQuery` makes the tables `status`, `runs` and `drives` over `catalog/`, with no standing cost, and the
Athena workgroup `pai-auto`, which stops a query at 10 GiB scanned. Set `[storage] catalog_start` to the oldest `dt`
that you need: an earlier date returns no rows.

The latest succeeded NVIDIA Omniverse NuRec of a clip, and failed runs:

```sql
SELECT run_id FROM pai_auto.status
WHERE stage = 'nurec' AND contains(clip_ids, '<clip_id>') AND status = 'succeeded'
ORDER BY run_id DESC LIMIT 1
```

```sql
SELECT stage, run_id, reason FROM pai_auto.status
WHERE dt >= '<yyyy-mm-dd>' AND status = 'failed'
ORDER BY run_id DESC
```

S3 Metadata keeps a journal for each data bucket. `[storage] metadata = false` turns it off.
