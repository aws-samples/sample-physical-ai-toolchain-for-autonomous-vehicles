# Design: the pipeline UI (`pai ui`)

This record holds the rules for a change to `pai ui`: the server in `pipeline_cli/ui/` and the page in
`bin/pipeline-ui/`. For its use, see the [guide](../pipeline-ui.md). The server serves only the JavaScript modules that
`UI_MODULES` in `server.py` lists. A new page adds its About entry to `bin/pipeline-ui/explain.json`.

## Decisions

### D1. Local, and read-only by default

The server binds `127.0.0.1` only and uses the operator's AWS credentials. Without `--operate`, it starts no billed
work and changes nothing in AWS. The page shows confidential data and can start billed work, so it stays on one
computer and in one person's role.

### D2. A dry run, then a confirmation

With `--operate`, the server refuses a billed start until a dry run of the same input passed in the last 30 minutes.
This is the plan rule of the CLI: the operator sees the plan of the exact input before it bills.

### D3. No source of truth of its own

The page reads the files and APIs that the CLI reads. It keeps no tables of its own: prefixes, ID formats, masks and
AWS clients come from `pipeline_cli/core` and `pipeline_cli/lib`.

### D4. Commands are plans

A `pai` command on the page is the plan form, never with `--yes`. A command that calls AWS carries the UI's `--region`
and `--profile` (`withFlags` in `api.js`). The operator reads the plan in a terminal before anything bills.

### D5. Only final values on disk

The disk cache keeps only values that no longer change. A read of the restricted bucket, a result file, text or media
never goes there, and a `run.json` or Bench suite record goes there only when it names no NVIDIA PhysicalAI-AV data.
Reads cost time and money. PhysicalAI-AV outputs are confidential, and the restricted bucket holds originals that show
people and plates.

### D6. No metric value in the Flywheel band or the Input and output block

They show states, words, counts and IDs. The run page and the Benchmarks pages show the values. The band and the block
keep the rule of the CLI's reads, which print no metric value of a PhysicalAI-AV run
([flywheel-ops D9](flywheel-ops.md#d9-r-conf-reads-print-states-n-counts-and-ids-on-physicalai-av-suites)).

### D7. Fail closed on confidentiality

When the page cannot tell whether a run used PhysicalAI-AV data or an NVIDIA scene, it treats the run as
confidential. A wrong "confidential" only hides data.

### D8. A mark and a word for each state

Each state has a mark and a word, never a colour alone. The page must read in forced colours and with a screen
reader.

### D9. Nothing in browser storage

The tab keeps answers in memory, the theme mode is in the address, and every response has `Cache-Control: no-store`.
So the browser keeps no copy of the data.

### D10. Plain JavaScript modules, no build step

The page builds the DOM with `h()` and `svg()` only, never from HTML strings. A contributor reviews the served code
as it is, and text from a run never becomes markup.

### D11. Theme values from pinned packages

`tools/cloudscape_theme.py` generates the Cloudscape theme values from pinned npm tarballs ([Themes](#themes)).
Nobody copies a Cloudscape colour by hand. The tool's `--check` fails when the token file is not from the pinned
version or lacks a token that the mapping reads.

## Stations and steps

The stations are `STEPS` in `pipeline_cli/ui/app_common.py`, in line order. A station has a name, never a number. Its
`stage` is data only: the page never shows it, and it is not an order. A GPU stage goes on the station of its
`stage_tag` in `STAGES` (`stacks/sfn_runner/stages.py`), unless the station names its stages.

## Themes

A theme is one file, `bin/pipeline-ui/themes/<name>.css`, that sets every variable that the header of `app.css` lists.
To add a theme, also add it to `THEMES` in `server.py`, `pai ui --theme`, `THEME_CSS` and `index.html`.

To move to a newer Cloudscape, change `CLOUDSCAPE_DESIGN_TOKENS_VERSION`, `CLOUDSCAPE_GLOBAL_STYLES_VERSION` and their
sha256 values in `pins/ci.toml`. Then, from the repository root:

```bash
python3 tools/cloudscape_theme.py
(cd bin/pipeline-ui && sha256sum vendor/*.js fonts/*.woff2 > SHA256SUMS)
git diff bin/pipeline-ui
```
