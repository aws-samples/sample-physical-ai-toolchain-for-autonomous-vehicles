# AGENTS.md: docs/

The documentation, in English. This file adds to the root [AGENTS.md](../AGENTS.md) and to
[writing-style.md](writing-style.md).

## What is here

- [README.md](README.md): the index of every page, by task. [design/README.md](design/README.md): the design index.
- `design/`: one design for each feature, with numbered decisions (D1 and on). `design/pai-cli.md` also has the
  Rules (R1 and on).
- `adr/` and `runbooks/`, each with its index (`adr/README.md`, `runbooks/README.md`).
- `naming-conventions.md`, `infra-ownership.md` (the writes that scripts can do) and `pinned-dependencies.md` (the
  guide to `pins/`).
- `overview.md`: what the pipeline does, the data flow (the L1 Mermaid), the stages and stacks, the commands,
  Tested on AWS and the known limits (the README links it).
- `deploy-and-run.md`: the guide, with one NVIDIA drive and then the user's own data. Options go into
  `deployment-options.md` and `optional-parts.md`, not into the guide.
- `pai-toml-settings-reference.md` is generated: edit the schema, then run `python3 stacks/config.py write`.
- `images/`: every figure. `diagrams/architecture.drawio`: the source of the architecture figures.

## Diagrams

- The levels: L0 is page 4 of the drawio (no stack names). L1 is [overview.md#data-flow](overview.md#data-flow). L2
  is pages 2 and 3 (each region). L3 is "Stages and stacks" in `overview.md` and page 1 (every stack and its gate).
  Pages 5–6: the development loop, the simplified architecture (the README's figure). `images/flywheel.png`
  has no drawio page.
  `components.md` has Mermaid for Stages 1–8 and the desktop.
- Edit `diagrams/architecture.drawio` as XML. Keep File > Properties > Compressed off, the page order and the page ids
  (page 1 is `arch`). Add a page at the end only.
- Export each page in `docs/` (`drawio` is the draw.io CLI; macOS: `/Applications/draw.io.app/Contents/MacOS/draw.io`):

  ```bash
  drawio --export --scale 1.35 --page-index 1 --output images/architecture.png diagrams/architecture.drawio
  drawio --export --scale 1.35 --page-index 1 --theme dark --output images/architecture-dark.png diagrams/architecture.drawio
  drawio --export --scale 2 --page-index 2 --output images/architecture-data-lake.png diagrams/architecture.drawio
  drawio --export --scale 2 --page-index 3 --output images/architecture-gpu.png diagrams/architecture.drawio
  drawio --export --scale 2 --page-index 4 --output images/architecture-overview.png diagrams/architecture.drawio
  drawio --export --scale 1.9 --page-index 5 --output images/architecture-loop.png diagrams/architecture.drawio
  drawio --export --scale 1.8 --border 24 --page-index 6 --output images/architecture-simple.png diagrams/architecture.drawio
  ```

- Name NVIDIA's parts as [writing-style.md](writing-style.md) says: the full name at the first mention on a page.
- Check each PNG by eye: no overlap, readable text, about 2400 px wide or less.
- A new PNG name also goes into `DOCS_FIGURES` (`tests/test_repo_hygiene.py`) and, above 500 kB, into the exclude
  of `check-added-large-files` (`.pre-commit-config.yaml`).

## Change it safely

- Write to [writing-style.md](writing-style.md) "Write for the reader's task": cut what the reader does not need; no
  claims, legal readings, vendor gaps or weaknesses.
- A new decision is `adr/ADR-NNN-<slug>.md` with the next number, the sections and the index row. If a decision
  changes, a new ADR supersedes the old one.
- A runbook has the sections Symptom, Cause, Steps and Prevention, and it shows each run command as its plan.
- The Flywheel Ops pages and the examples in `scripts/flywheel/` show each command as its plan and hold placeholders,
  never a value, threshold or verdict from a run.
- Keep the D numbers of the design records: code and tests cite them. A cut decision stays as a one-line stub.
- `pinned-dependencies.md` names every file of `pins/` and holds no pinned value (`tests/test_cache_supplychain.py`).
- Each entry of `INFRA_WRITE_ALLOWLIST` has its row in `infra-ownership.md` (`tests/test_repo_hygiene.py`).

## Tests

- `tests/test_diagram_stacks.py`: every stack that a Mermaid block or the drawio names is in `app.py`, page 1 names
  every stack, no diagram names `cdk.json`, run folders are `runs/stage=<stage>/`, and the drawio is uncompressed.
- `tests/test_repo_hygiene.py`: no sensitive values or dataset-derived metric values in `.md` and `.txt` files; no
  media or file over 500 KB but the figures of `DOCS_FIGURES`.
- `tests/test_agent_guard.py::test_the_docs_describe_the_guard` (the root AGENTS.md "Agent guard") and
  `tests/test_cache_supplychain.py` (the guide to `pins/`).

## Traps

- The launch post links to headings of the README and of some pages: keep an anchor when you rename or move one.
- Docs hold no output derived from PhysicalAI-AV (root AGENTS.md, Licences: no score, reasoning text or frame).
  `test_no_dataset_derived_metric_values_in_tracked_docs` catches the scores only.
- Some tests read the text or the path of a page: `test_pipeline_ui.py` (`pipeline-ui.md`, `desktop.md` and the
  runbooks that the UI links) and `test_alpasim_patches.py` (`alpasim-patches.md`). Run them after you change such
  a page.
