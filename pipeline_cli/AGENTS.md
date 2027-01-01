# AGENTS.md: pipeline_cli/

The operator CLI `pai` and its local UI ([design](../docs/design/pai-cli.md)). This file adds to the root
[AGENTS.md](../AGENTS.md).

## What is here

- `cli.py`: the root group. It adds the `COMMANDS` of every module in `commands/`, so a new group needs no edit here.
- `core/`: the plumbing. `kinds.py` the four kinds, the shared options and `--yes`; `runner.py` the one process
  starter and its clean environment; `env.py` the regions and `.env`; `aws.py` the read-only session; `repo.py` the
  CLI's name and `load()`; `contract.py` the SSM contract; `prefixes.py` the allowed S3 keys and the ID formats;
  `mask.py` the redaction; `errors.py` the refusals; `hints.py` the next-step hints.
- `lib/`: the domain functions shared with the UI. They take data and boto3 reads and return data: no Click, no
  printing. `reader.py` holds the `Reader` of the read commands and the UI, over `store.py`, `sfn.py`, `runs.py`,
  `jobs.py` and `cache.py`. `diskcache.py`: the disk cache of `pai ui` only, for final data.
- `commands/`: one thin Click module per group; `config.py` is `pai config show|init` (`pai.toml`).
- `ui/`: the UI that `pai ui` serves in its own process; `ui/__init__.py` says what each module holds (`server.py`
  `serve()`: the routes and the Host, Origin and CSP checks).

## Change it safely

- The steps and skeletons of a new command are in the `pai-develop` skill and
  `.agents/skills/pai-develop/references/new-command.md`.
- Read the deployment settings through `repo.config().effective()`, never `cdk.json`: `runner.child_env` passes
  them to every child (`PAI_CONTEXT_JSON`), so no script parses TOML.
- Read AWS through `core.aws.session(env)`. It refuses every call outside the read prefixes and the reads that return
  a secret (R11, the Rules of [docs/design/pai-cli.md](../docs/design/pai-cli.md#rules)).
- Check an S3 key with `core.prefixes.check_key` before a read. Pass text from S3, Batch or Logs through
  `core.mask.for_terminal`. Read commands print text. The exceptions ([pai-cli](../docs/design/pai-cli.md) "Read
  commands"): `runs compare` writes mp4s and `compare.md` to a local folder (`--out`, default
  `build/transfer-compare/`), `labels download` writes a local folder (default `build/labelling/<name>/`),
  `desktop pull` writes `desktop-workspace/<id>`, and `desktop ssh --write-config` writes `~/.ssh/pai-desktop.conf`.
- A read prints no result value (metric, score, delta, gain) of a suite on PhysicalAI-AV data: the `lib` function
  marks it `confidential`, the CLI prints its states, counts and IDs, and `pai ui` the values. Only
  `scripts/lineage/sources.py` decides what PhysicalAI-AV data is ([flywheel-ops
  D9](../docs/design/flywheel-ops.md#d9-r-conf-reads-print-states-n-counts-and-ids-on-physicalai-av-suites)).
- Refuse with a class of `core/errors.py` (`BadKey`, `Forbidden`, `KeyRefused`, `NotOurExecution`, `NotFound`). The
  CLI prints it as one masked line, and the UI answers 400, 403 or 404. A plain `ValueError` is a bug and keeps its
  traceback (`tests/test_cli_core.py`).
- Options live on the leaf command, and groups take none. A pass-through option has an UPPER_CASE name, no Click
  default and no `envvar`: `kinds.given()` sends it only when the command line gives it
  (`tests/test_cli_core.py::test_click_invariants`).
- A run command plans through `runner.launch(argv, kinds.given(), yes=yes, env=env)`. Add its row to `ROWS` in
  `tests/test_cli_safety.py`.
- The UI keeps no tables of its own (prefixes, ID formats, masks, AWS clients, launch tables): it uses `core` and
  `lib` ([pai-cli P2](../docs/design/pai-cli.md)).

## Tests

`tests/test_cli_core.py` (regions, Click invariants, the clean environment, the read-only session, refusals),
`test_cli_safety.py` (the plan of every run command), `test_cli_launch.py` (`launch <stage>` from `STAGES`),
`test_cli_skills.py`, `test_agent_guard.py` (`CLI_KINDS`), `test_pipeline_ui*.py` (the UI, with
`tests/aws_fakes.py` and `tests/ui_fixtures.py`) and the other `test_cli_*.py`. Fixtures: `cli_calls` (nothing
starts) and `no_aws`.

## Traps

- `core/repo.py` keeps Python 3.9 syntax and no `tomllib`: `bin/lib/checklist.py` runs it by path with any
  `python3`.
- `repo.load()` loads modules of `stacks/`, `scripts/` and `containers/` by path, and the CLI never imports
  `aws_cdk` ([stacks/AGENTS.md](../stacks/AGENTS.md)).
- `pipeline_cli/__init__.py` stops a Python older than 3.12 with one line, before any other module parses. It must
  stay valid on old versions (no f-string).
- The CLI reads `bin/`, `scripts/` and `stacks/` from the checkout, so it needs `pip install -e .`.
- `DESKTOP_PERSIST` is the one `envvar` of an option (`desktop launch --persist`;
  [pai-cli D8](../docs/design/pai-cli.md)).
- `test_aws_access_is_read_only` (`tests/test_pipeline_ui.py`) allows only the read calls of its list in
  `pipeline_cli/lib` and `pipeline_cli/ui`. A new boto3 read there needs its entry in that list.
