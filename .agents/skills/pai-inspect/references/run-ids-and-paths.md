# Run IDs, folders and records

Read this when you resolve a run ID, a run folder, its register or status record, or a pipeline's record, or look
for a file of a run other than its runner log (`train.log`, `quality.json`, `config/parsed.yaml`, …).

## A run's ID

- A run is found by its `RUN_ID=` line. It is a ULID on both paths of `pai launch`. On Step Functions it is also the
  execution name, with `RUN_URI=<its folder>` after it. A manual Batch run's ID is its Batch job ID.
- A ULID run ID (26 characters, lower case) holds its start time. `pai runs` and `pai search show` take it in any
  letter case.
- `pai pipeline run|improve|library` print `started: <execution-arn>` instead. `pai pipeline show <execution>` lists
  the child runs: the run IDs of its input, or the ones that the runner Lambda derived for a console start.
- A pipeline's ID is the end of the execution name `<loop|transfer|improve-loop|alpasim-library>-<pipeline-id>`. Its
  pipeline record is `catalog/pipelines/dt=<YYYY-MM-DD of the pipeline ID>/<pipeline-id>.json` in the data lake.

## A run's folder

- The outputs: `s3://<artifacts-bucket>/runs/stage=<dir>/dt=<YYYY-MM-DD of the ID>/run_id=<RUN_ID>/`. `<dir>` is the
  stage; `transfer-mv` writes to `transfer`, and every `cosmos3-*` stage to `cosmos3`. The boot logs are
  `boot-<n>.log` there.
- The `pai runs` commands take `<dir>/<RUN_ID>`, the folder key or its `RUN_URI=`.
- `run.json` is the record behind a run's `run_id=… output=…` line. `pai runs show` prints it masked; `--lake` reads
  the data lake (`ncore/<run>` for instance). Its `run_uri` is the run's folder.

## Where a run's files are

- `pai runs logs <dir>/<RUN_ID>` prints the runner log, `<stage>.log` at the folder's root. `--file NAME` prints
  another text file of the folder instead (below).
- `pai runs files <dir>/<RUN_ID>` lists every object of the folder: its size, time and key below the folder (names
  only, no content).
- The other files sit at the folder's root or under `output/`. `txt-logs/` holds only the logs of AlpaSim's services.

| Stage | At the folder's root | Below it |
|---|---|---|
| nurec | `nurec.log` (the runner log), `train.log` (the training), `aux.log` (and `aux2.log` after a retry), `configs.txt` (the recipes of the NuRec image), `quality.json`, `quality.log`; with their options `instant_nurec.log`, `harvest.log`, `repackage.log` | `output/…/config/parsed.yaml` (the settings of the training), `output/…/last.usdz`, `aux/` |
| alpasim | `alpasim.log` (the runner log), `wizard-output.log`, `image-build.log` (the AlpaSim image), `renderer-image-build.log` (`--renderer omnidreams`), `rollout-facts.json` | `txt-logs/`, `aggregate/`, `eval/`, `videos/`, `steps/` (`--keep-steps`) |
| alpasim-env | `alpasim-env.log` (the runner log), `server.log`, `env.json`, `episodes.jsonl` | `txt-logs/` |
| nurec-serve | `nurec-serve.log` (the runner log), `renderer.log`, `serve.json` | |

To read another text file, give its key below the folder, as `pai runs files` prints it, to `--file` (a log's
last MiB; `--head` for the first):

```bash
pai runs logs nurec/<RUN_ID> --file train.log
```

It masks the text and withholds AlpaSim's result lines as it does in the runner log. On a run on PhysicalAI-AV data
or NVIDIA scenes, or without its `run.json` yet, it reads only the runner log and the logs without result values
(NuRec's training and aux logs, AlpaSim's image builds: `CONFIDENTIAL_LOGS` in `pipeline_cli/lib/follow.py`; the
refusal names them), and a failed launch's `boot-<n>.log` and `launch-trace-<n>.log`. It refuses every other file,
which can hold result values (`quality.json`, `quality.log`, `rollout-facts.json`, `aggregate/`, `eval/`, `episodes.jsonl`, and AlpaSim's service logs `wizard-output.log` and
`txt-logs/` in any folder of the run): send the owner to the run's `pai ui` page. Never read such a file another way
(`aws s3 cp … -`).

## Its records in the data lake

- The register record (who started it, the inputs, the label):
  `s3://<data-lake-bucket>/catalog/runs/dt=<YYYY-MM-DD of the ID>/<RUN_ID>.json`. The run page of `pai ui` shows it.
- The status record: `catalog/status/stage=<dir>/dt=<YYYY-MM-DD of the ID>/<RUN_ID>.json` in the same bucket. It holds
  `allocated`, `running`, `interrupted` or a final status, the attempt, its compute IDs and `attempts[]`. It is a read
  with `aws s3 cp … -`.

## Attempts and a missing run.json

- The last attempt writes `run.json` once. An attempt that a Spot interruption or a Batch or Slurm stop ended writes
  none: the run's status record says `interrupted` and lists its attempts.
- A run without `run.json` (a runner that died before it wrote one) has no `pai runs show`: read its log.
