# Design: manual labelling in an external tool

This record covers `pai labels`: an NVIDIA NCore sequence goes to a labelling tool, and its labels come back for
`pai launch autolabel-train --labels-s3` or an NVIDIA Omniverse NuRec scene. For the steps, see
[autolabel.md](../autolabel.md#labels-from-an-external-tool-pai-labels).

## Design

### D1. Three formats, one owner each

The pipeline writes the package for the tool and `batch.json`, which ties it to the sequence and is never sent. It
reads the returned exchange file. Only an adapter knows its tool, so another tool needs no pipeline change.

### D2. What the package holds

Up to `--frames` frames (default 20, at most 200) of the first lidar go in, with their rig poses and each pinhole
camera's nearest frame within 100 ms, as a JPEG, else the export stops. Fisheye cameras stay out, because the format
has none.

### D3. Data rules

- The export, download and import refuse an NVIDIA PhysicalAI-AV sequence, so its data stays in the account.
- The package holds no drive or sequence ID, absolute time or position. Its frames can still show places, and its
  poses the drive's heading.
- Camera frames go only when `checks.json` marks the cameras as anonymised, because the tool's people see them.
- The upload shares the frames with the tool's provider, so you choose the tool for each sequence.
- `pai data erase` deletes the drive's package in S3. Its plan lists what you delete by hand, in the tool too.

### D4. The export is the samples job

The export is a samples job format and the import uses operator credentials, so the feature adds no stack, role or
network path. An export with a finished package's `--name` makes nothing.

### D5. The download

The download reads `batch.json` first, because the export writes it last. It checks each file against the sha256 of
`package.json`, and never writes into a non-empty folder.

### D6. The import

A tool keeps one status per sample, so each frame of an accepted sample counts as reviewed. The import stops on a
class outside the package's list. It drops a box with fewer than `--min-points` points, because a tool can carry a box
out of the lidar's view. It replaces the sequence's entry in the set.

### D7. Adapters

An adapter is one standard-library script, `scripts/partner/<tool>.py`. Its upload, where data leaves the account,
sends only `package/`, and only with `--yes`. It reads the API key from a variable such as `SEGMENTS_API_KEY` or a
prompt, and sends it only to the tool's host.

### D8. Labels into an NCore sequence for NuRec

NuRec reads the cuboid tracks of its sequence, not a label set. So `scripts/nurec_tracks.py labels` writes one
sequence's boxes into a copy of an NCore sequence, with NuRec's class strings. It refuses a sequence that has cuboids,
which NuRec would use, and needs `--scale` for a sequence that states a scale other than 1.

## Checks after deployment

1. `grep -r <sequence_id>` on the downloaded `package/` finds nothing.
2. `pai launch autolabel-train --labels-s3` plans on an imported `train` and `eval` sequence.
3. `pai launch alpasim` on the copy's NuRec scene, with the ego's path through a labelled object, counts a collision.
