# Find, erase and restore a drive; the PII tags

Read this file when the owner asks what came from a drive, to erase a drive, to check an erase, to restore archived
data, or whether objects miss their `pai-pii` tag.

## Find

`pai data find D` (read) lists everything that came from drive D:

- its prefixes in the three buckets, with every version and delete marker;
- the runs that list it, and the runs below them;
- the `datasets/` copies of those runs: the NCore copies of `pai data sync-ncore`, the label sets and the Flywheel
  export versions that name one of them or the drive, what `data samples` and `labels export` staged from an NCore
  copy under `ncore/datasets/`, and the runs that read a copy;
- the stores that need a manual step: the desktop, this computer (`build/labelling/` and the CLI's other local
  copies), an external labelling tool that got a package of the drive, the search documents, MLflow, other
  `datasets/` folders copied by hand.

It prints a find digest. It starts nothing and deletes nothing.

## Erase

1. `pai data erase D` (run) prints the plan:
   - It counts every version, delete marker and open upload in the three buckets (the clips replica is in the
     artifacts bucket).
   - It lists the runs of the drive and below it, and the active work.
   - It names each such run that other drives went into too: the erase deletes that run whole.
   - It names as a manual step each Policy candidate that trained on a policy export that it deletes. The candidate
     and its objects under `models/alpasim/` stay: the owner decides.
   - It prints a plan digest.
   - It reads each file that decides what a label set, sample set or export version holds whole. A file that is too
     large stops the plan, with its reason.
2. The erase is the owner's decision. Run the plan only. Only after the owner says so, and has read `pai data find D`
   and the plan's lines on runs that other drives went into, hand the operator
   `pai data erase D --yes --plan-digest DIGEST`, with the digest that the plan printed.
3. The erase fences the drive and stops the active work on its real backend. It waits 16 minutes, deletes by version,
   scans until it is stable and keeps a tombstone.
4. To resume a stopped erase, run the plan again and hand over its line with the new digest (the fence and the
   deletes change it). A second erase is refused once the tombstone is `done`.
5. The erase reaches the artifacts bucket of its `--region` only. The desktop, this computer, an external labelling
   tool, the search documents, the MLflow runs and the artifacts buckets of other GPU regions (`[global] gpu_regions`)
   stay manual steps.

## Verify the erase

`pai data erase-verify D` (read; exit 1 when a check fails) checks that:

- the tombstone is `done`;
- the drive record is the erased stub;
- `find` counts no object, version, delete marker or open multipart upload (the clips replica included);
- no run is left.

It checks the artifacts bucket of every GPU region of the SSM contract (`base/gpu-regions`). It prints the regions
and buckets that it checked, the erase's counts and the stores that stay, and writes nothing. The operator deletes by
hand what it lists in another GPU region.

## Restore archived data

1. A read of an archived object fails with `InvalidObjectState`: that is the sign to restore its drive.
2. `pai data restore D [--days N]` (run) plans the restore of the archived payloads of drive D: `raw/`, `extracted/`
   and `ncore/` of the restricted bucket, objects of 128 KB or more.
3. The plan counts the objects. It shows from the log group `/aws/events/pai-auto/restore` how many are back.
4. Above 50,000 objects, the plan refuses (`docs/organisation-rollout.md`).
5. Give the operator the plan's `start it:` line.
6. Retrieval takes 3 to 5 hours from Archive Access and 12 hours from Deep Archive Access. Run the plan again to see
   how many objects are back.

## The PII tags

`pai data pii-report` (read) checks the `pai-pii` tag. For the newest 2000 objects of each prefix that can hold drive
data (`--limit`), it lists the objects with:

- no tag;
- an invalid class;
- in a run folder, a class that differs from the run's outputs in its register record.

It is a sample, and it says so. A run that ended without its end-of-run tag shows as untagged. What sets each class,
which gate refuses which class, and how to debug an `AccessDenied` on a clip: the `pai-inspect` skill
([the data classification](../../pai-inspect/references/pai-pii.md)).
