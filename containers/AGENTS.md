# AGENTS.md: containers/

The code of the data-lake jobs (Stages 1–4), their runners and the Lambda handlers. This file adds to the root
[AGENTS.md](../AGENTS.md).

## What is here

| Folder | What | Stack that ships it |
|---|---|---|
| `quality_check/`, `curation/`, `anonymisation/`, `recording/` | Stage 2 quality check, Stage 3a clip split, Stage 3b captions (`caption.Dockerfile`: the caption image, built by `PhysicalAiAutoLakeCacheFill`, tagged by its files and pins), face and plate blur, the operator's recordings and their NCore conversion | `PhysicalAiAutoIngest`, to `pipeline/ingest/` of the data lake (`recording/` only with `[stages.recordings] enabled = true`) |
| `dataset_import/` | the import of public datasets ([datasets.md](../docs/design/datasets.md)): the job, the adapter interface and registry, the shared clip writer, the reads of the two origin kinds (staged, fetched), the NCore sequence of `--ncore` with the NCore job's checks (`dataset_ncore.py`), the adapters (`adapter_<source>.py`) | `PhysicalAiAutoIngest`, to `pipeline/ingest/` of the data lake (only with `[stages.dataset-import] enabled = true`; `--ncore` also reads the NCore modules of `recording/`) |
| `search/`, `search_tags/` | the Stage 4 embed and query runners, the index, the tag schema and the tags Lambda (`[stages.search] tags = true`) | `PhysicalAiAutoSearch`, to `pipeline/search/` |
| `search_runtime/` | the image of the AgentCore search runtime (`server.py`, its hash lock, `pin.py`) | `PhysicalAiAutoSearchRuntime` |
| `lineage/` | the lineage runner | `PhysicalAiAutoLineage`, to `pipeline/lineage/` |
| `preflight_check/` | the preflight check from the GPU subnets (a Lambda; `bin/lib/net_check.sh` also runs it) | `PhysicalAiAutoBase` |

## Change it safely

- A job runs the copy that its stack deployed: a change reaches it after the operator deploys the stack of the table.
- The search runtime image holds only the files of `IMAGE_FILES` in `stacks/search_runtime_stack.py`. A file that
  the `Dockerfile` copies needs its entry there
  (`tests/test_search_runtime.py::test_the_image_context_holds_the_runtime_files_only`).
- `search_runtime/requirements.txt` is a hash lock: compile it with `python3 containers/search_runtime/pin.py lock`.
  The `embed`, `s3vectors` and `torch` pip sets keep the versions of `requirements.in`
  ([pinned-dependencies.md](../docs/pinned-dependencies.md) "Hash locks").
- A runner that uses a pin reads the `pipeline/<component>/pins.env` of its own stack
  ([pins D3](../docs/design/pins.md)).
- The data-lake runners get no Hugging Face token (`HF_TOKEN_HANDOFFS` in `tests/test_repo_hygiene.py`). The one
  exception is the dataset import of a Hub origin: it gets the token as an ECS secret. `take_token` removes the token
  from its environment first, and `dataset_origin.Hub` sends it only to huggingface.co.
- A dataset adapter imports only the standard library at module level: the operator's plan loads it with
  `python3 -I`. It reads the origin only through `dataset_origin`: `Staged` for a staged origin (its run.json lists
  each file that it read), `Pinned.verify` or `verify_etag` for a fetched origin (each file checked against its pin).
  It runs no code that came with a download.
- The `profile` of an adapter states only facts of the provider's documented format, in the words of
  `stacks/modalities.py`. The rest stays `unknown`.
- An adapter never drops a map. `maps()` gives the source's own map files, byte for byte, and, where it can convert
  them, a `map.xodr` in the scene frame with its rig poses ([datasets.md](../docs/design/datasets.md) D11).
- The names of the adapter files start with `adapter_`, the names of the framework files with `dataset_`, so the
  names do not clash in the flat `pipeline/ingest/` prefix.

## Tests

`tests/test_recording.py`, `test_dataset_import.py`, `test_dataset_boreas.py`, `test_anonymise.py`,
`test_scripts.py`, `test_cosmos3_caption.py` (the Stage 3b captions), `test_caption_image.py` (the caption image),
`test_caption_tags.py` (the caption job's search tags, `[stages.captions] tags = true`), `test_search_tools.py`,
`test_search_runtime.py`, `test_preflight_check.py`, `test_run_manifest.py` (lineage), `test_model_pins.py` (every
Hugging Face load names its revision), `test_iam_least_privilege.py` and `test_repo_hygiene.py` (the scan for
infrastructure writes through the SDK).

A new `.sh` gets its row in `tests/runners.py`: a runner with its facts or a helper with its reason
(`test_run_manifest.py::test_every_script_is_a_runner_or_a_helper`).

## Traps

- `curation/run_caption.sh` runs on Batch (`pai-auto-caption`), on HyperPod, or by hand on EC2. Its `shutdown` guard
  runs only on EC2: on HyperPod it would power off a shared worker, and on Batch the job timeout limits it
  (`tests/test_scripts.py::test_run_caption_shuts_down_only_on_ec2`).
- `search/stage4_search.py` is a local comparison on the CPU, not a deployed runner
  ([search/README.md](search/README.md)).
