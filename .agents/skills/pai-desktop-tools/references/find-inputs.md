# Find the inputs in the pipeline

Read this before you hand over a desktop command: it says which CLI read finds each ID that a tool takes.

Every desktop tool takes an ID that the pipeline already wrote. Find it with the CLI's reads on the operator's computer
(or on the desktop), then pass it to the tool. All of these are reads; add `--json` to script them.

| Tool argument | What it is | Find it with |
|---|---|---|
| a drive (`<drive>`) | your recording or video drop: `raw/source=<source>/drive_id=<drive>/` of the restricted bucket | `pai data status` (every drive), then `pai data status --drive <drive>` (each file raw → QC → anonymised → clips, the recording verdict, its NCore conversions) |
| an NCore run / sequence | `pai data ncore` output, then `ncore/…/run_id=<run>/` in the artifacts bucket | `pai data status --run <ncore run>` (checks, next command); `pai runs list ncore --lake`; after `pai data ncore-export --drive … --run <run> --allow-unredacted` the copy's `s3://…/ncore/…/run_id=<run>/sequence/` |
| clips of a drive | `clips/source=<source>/drive_id=<drive>/window=4s/clip=<NNNNNN>/<camera>.mp4` | `pai data status --drive <drive>` (clips per file, `split incomplete`); `pai runs jobs --queue ingest` (QC / split jobs and what they read) |
| an auto-label run | its run folder (`…autolabel…/<id>/`) | `pai runs list autolabel` (status, newest first), `pai runs show autolabel/<id>` (its clip, params), `pai runs files autolabel/<id>` |
| an annotation run | its run folder (overlay videos) | `pai runs list annotation`; `pai runs lineage annotation/<id>` (the auto-label run it drew) |
| a NuRec run (scene) | `…/last.usdz` in its run folder | `pai runs list nurec` (succeeded runs have `last.usdz`: `pai runs files nurec/<id>`), `pai runs lineage nurec/<id>` (the clip or NCore sequence it reconstructed) |
| the map of a scene of your own (`--map`) | an OpenDRIVE `.xodr` under the artifacts bucket's `datasets/` | the plan takes the newest AlpaSim run's on that scene by default; else the operator names it (folder or file name, or its sha256); the `pai desktop open` plan prints the S3 URI it resolved, or refuses |
| an NVIDIA scene (`clipgt-<uuid>`) | a scene of the NuRec sample set | the `--scene-ids` / `--suite` flags of `pai launch alpasim --help`; the scenes of a past run: `pai runs show alpasim/<id>` |
| a PhysicalAI-AV clip UUID | an NCore clip of the dataset | the run that used it: `pai runs show autolabel/<id>` or `nurec/<id>` (its `params`), `pai runs lineage …` |
| a search run | `result.json` in its run folder (data lake) | `pai runs list search-query --lake`, `pai search show <id>`; on the desktop `pai-fiftyone search-runs` |
| a Transfer execution | a `pipeline run` batch: the runs of its input's `jobs[i].run_id` (`runs/stage=transfer/dt=<dt>/run_id=<run-id>/`) | `pai pipeline list --machine transfer`, `pai pipeline show <execution>`, `pai runs list transfer` |
| a FiftyOne dataset | `pai-autolabel-<id>`, `pai-annotation-<id>`, `pai-search-<id>`, `pai-variants-<execution>` | `pai desktop ssh -- pai-fiftyone ls` |
| a failed run's reason | its log and Batch job | `pai runs logs <stage>/<id> --tail`, `pai runs jobs`, `pai pipeline show <execution>` (the `pai-inspect` skill) |

## Wiring: which tool each input feeds

- auto-label run: `pai-fiftyone load <id>` (and `pai-mcap <id>`);
- annotation run: `pai-fiftyone videos <id>`;
- search run: `pai-fiftyone search-load <id>`;
- Transfer execution: `pai-fiftyone variants <execution>`;
- NuRec run: `pai-usdz info nurec:<id>`, `pai desktop open nurec-view --nurec-run <id>`,
  `pai desktop open alpasim-drive --nurec-run <id>`;
- NCore sequence or clip UUID: `pai-fiftyone load s3://…/datasets/…/` (or `s3://…/ncore/source=<source>/…/`) or
  `pai-fiftyone load <uuid>`;
- drive: `pai-cds sync PREFIX=clips/source=<s>/drive_id=<id>/`.

What a tool's dataset came from stays visible with `pai runs lineage <stage>/<id>`.
