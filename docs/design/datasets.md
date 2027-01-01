# Design: datasets from public sources

This record covers `pai data import` of public datasets. For the steps, see [datasets.md](../datasets.md).

## Decisions

### D1. A public dataset is a source with a licence record

The import refuses a source without a source record (its `pii` class) and a licence record, and copies the licence
into each sidecar and `run.json`. A changed licence gets another write-once record. No output or refusal depends on
the licence's terms, because each operator accepts the licence, not the code.

### D2. Import adapters write the clip layout

The import writes each adapter's scenes in the layout and records of split, so the captions and the search take them
unchanged. An adapter runs no code from the dataset. The job checks each file of a fetched origin, and of the NVIDIA
NCore converters that it fetches and runs, against its pin in `pins/`. Record each adapter's licence in
`THIRD_PARTY_LICENSES.md`.

### D3. The pii class decides where the clips go

A `redacted` or `none` source goes to `clips/`. An `unredacted` source, or one with `private_places: true`, goes to
`raw/`, so QC, EgoBlur (with `[stages.anonymise] enabled = true`, else the clips stay `unredacted`) and split run as
for an upload. `private_places` keeps the clips `unredacted`, because a blur does not remove a place that identifies a
person. Outputs made from NVIDIA PhysicalAI-AV data, NVIDIA scenes included, are NVIDIA Confidential Information. Keep
them in the data lake, the artifacts bucket and on the desktop
([licence notes](../../THIRD_PARTY_LICENSES.md#licence-notes-for-operators)).

### D4. A copy register and the licence term

Each import run has a register record of its bucket, Region and PII class, and `pai data sources` lists the copies of
each source. An ended licence term (`expires_days` from the first import) warns in the plan and `pai preflight` and
refuses nothing, because the operator checks the licence.

### D10. Each source has a profile of facts

Each adapter states what its source holds in the vocabulary of `stacks/modalities.py`, from the provider's documented
format only, and the import measures the rest. Anything else is `unknown`. `pai data readiness`, not the profile, tells
which stage a drive can feed.

### D11. A map is never discarded

The import keeps a source's map files byte for byte and, where the adapter can, adds a `map.xodr` in the frame of the
rig poses for NVIDIA AlpaSim. A map that fails its check stays, with its verdict, because the AlpaSim runner checks a
`SCENE_MAP` again on the billed GPU host. Each map object is `unredacted`, because a map locates the drive.

### D13. A pin that only the job can make

A store that the operator's network can block (TartanDrive 2.0 on TCP 8080) gets its pins from a `--pin` job, because
the operator's computer cannot read its files. The job writes the lines to `pins.txt`, never to `pins/`, so the
operator reviews each pin before it goes into `pins/pins.toml`.

### D14. Pin the release, not the scene

A fetched dataset with many scenes pins its release, so a scene needs no pin or deploy of its own. The release index,
`pins/datasets/<source>.json`, holds the sha256 of each log's or sequence's manifest, and the adapter's helper writes
it. A rewritten index is an upstream change: review its diff, then deploy `PhysicalAiAutoIngest`.

### D15. The Argoverse 2 vector map as `map.xodr`

Each lane segment of a log's vector map becomes one road with one lane. The map moves by the inverse of the log's first
ego pose, because NVIDIA's Argoverse 2 converter stores each pose relative to that pose and NVIDIA Omniverse NuRec keeps
that world. The other layers stay native.
