# AGENTS.md: tests/

The offline pytest suite: no AWS, no credentials, no network. This file adds to the root [AGENTS.md](../AGENTS.md).

## Run

- While you develop: `pai dev test --changed` (the test files of the changed paths, each with its reason; the rules
  are in `pipeline_cli/lib/changed_tests.py`). For a path that only the safety set covers, name its test files
  (`python3 -m pytest tests/test_cli_core.py`).
- Once, before a merge: `make test` or `pai dev test`, in parallel (pytest-xdist, `PARALLEL` in
  `pipeline_cli/commands/dev.py`), each test file on one worker. `-n 2` runs fewer workers, `-n 0` one process
  (`make test PYTEST_ARGS="-n 0"`).
- After an intended `PhysicalAiAutoBase` or `PhysicalAiAutoDesktop` change: `pai dev snapshots`, then review
  `git diff tests/snapshots` (asset hashes and `CDKMetadata` are left out).
- Some tests need a local input and skip without it: a local AlpaSim clone that has the pinned commit
  (`ALPASIM_CLONE=<path> make test`, or a clone at `~/alpasim` or `~/src/alpasim`), `ffmpeg`, `node`. A run lists each
  skip with its reason. A CDK synth needs the Node.js executable used by jsii.

## Shared modules

- `conftest.py`: tests read none of the checkout's settings (`DOTENV`, `PAI_CONFIG` and `PAI_CDK_JSON` are
  `/dev/null`; a test that needs one names its own file) and connect only to this machine (a child process is
  not covered); `PAI_UI_DISK_CACHE=0` keeps a `pai ui` that a test starts off the user's disk cache. Fixtures:
  `default_asm`, `full_asm`, `sfn_env`, `no_aws`, `cli_calls` (a fake runner), and `fake`, `server` and
  `desktop_aws` of `ui_fixtures.py`.
- `cfn.py`: the offline synth of `app.py`, in the placeholder account 123456789012, with only the `@` feature flags
  of `cdk.json`. A gate is context (`cfn.synth({"orchestration": "true"})`), a `pai.toml` is text (`config=`),
  and `ALL_FLAGS` and the other constants are the shared contexts. The workers of a run share one synth for each
  context, region and `pai.toml`: a test only reads an assembly. By hand:
  `python -c 'import sys; sys.path.insert(0, "tests"); import cfn; print(sorted(cfn.synth(cfn.ALL_FLAGS).templates))'`.
- `helpers.py`: the shared helpers (`tracked_files`, `run_python`, `run_bash`, `SETTINGS_ENV`, …). `runners.py`:
  each shell script of `scripts/` and `containers/`, a runner with its facts or a helper with its reason.
  `aws_fakes.py`: the fake AWS clients that the CLI, UI and Flywheel tests share; `sfn_fakes.py`: those of the runner
  Lambda. `ui_fixtures.py`: the pipeline UI's fake AWS and running server (`fake`, `server`), its request helpers
  and what more than one `test_pipeline_ui*.py` file uses (the launches' `FakePopen`, the search results,
  `desktop_aws`), but for the Edge-LLM export run, which `test_pipeline_ui_launch.py` imports from `_results.py`.
  `fixtures/`: made-up input files.

## Write a test

- The CLI syntax check uses the grammar of the minimum Python. Both CI systems compile it on that interpreter.
- A test proves a behaviour or guards a rule (billing guard, secret, pin, grant), never the lines of a script.
- A refused setting is a pure call of `stacks/context.py` (`test_context.py`), and one synth proves that `app.py`
  calls the rule: each new context or region is one more synth of the whole app.
- A scratch environment (a child's env, a launcher's environ) starts from `helpers.SETTINGS_ENV`. Python starts
  through `run_python` or `popen_python`. Shell code that a test takes from a repository script (a heredoc, a
  function) runs from a file (`run_bash`); a fixed `bash -c` wrapper is also correct. The code taken from the
  repository gets its inputs from the test's own lines in that file, from arguments (`"$1"` …) or from the
  environment.
- A monkeypatch targets the module that defines the name. Flywheel and bench run files are made up in the test.

## Traps

- `helpers.tracked_files` reads the git index: `git add` a new file before you trust a pass of the scans. In a source
  archive the helpers use its files and Git ignore rules with a temporary index outside the archive.
- `iterdir()` and `rglob()` of a checkout folder also find the files that git ignores (the `.DS_Store` of macOS, the
  backup of an editor): a test that reads each file takes them from `helpers.checkout_files`.
- `scripts/desktop/` reads JSON with jq, which a developer's computer can lack: a test that needs it has
  `@helpers.needs_jq`, and a PATH of stubs and `/usr/bin:/bin` gets this computer's jq from `helpers.link_jq`.
- `test_repo_hygiene.py` scans the tests too: use its placeholders (`ALLOWED_ACCOUNT_IDS`, `ALLOWED_INSTANCE_IDS`)
  and build a token-shaped value at run time (`"hf_" + "a" * 34`).
