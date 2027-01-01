# Design: the operator CLI (`pipeline_cli`)

`pipeline_cli/` is the Click CLI `pai`, and `pai ui` runs on its library. Code and tests cite the D, R, T and P
numbers below. For the commands, see [Commands](../overview.md#commands).

## Decisions

### D1. One small Click CLI

Each group is one module in `commands/`, and `cli.py` adds the `COMMANDS` of every module, so a new group needs no
edit there. New operator tooling is Python, not bash.

### D2. The name lives in `pyproject.toml`

The CLI's name is only its `[project.scripts]` key. Python takes it from `core/repo.cli_name()` (R7) and bash from
`bin/lib/cli.sh`. Many runner messages name `pai`, so a rename is a `pyproject.toml` edit plus those messages and the
docs.

### D3. Every command has one kind

Each command declares one kind: `read` (AWS reads only), `run` (bills, deploys, destroys, uploads or writes),
`secret` (prints or handles a secret) or `offline` (no AWS). The kind decides the command's options and what the
agent guard allows.

### D4. Plan by default, `--yes` to start

Without `--yes`, a run command runs its launcher's own dry mode (R8) and, if that passes, prints
`start it: <the same command> --yes`. `--yes` has no envvar, short form or config default, because the operator must
see each plan first ([ADR-007](../adr/ADR-007-cli-plans-by-default.md)).

### D5. One runner, the runner contract

`core/runner.py` starts every process: an argv list with no shell, in the repo root, with a clean environment (R2).
So an exported `CONFIRM` or `DRY_RUN` never reaches a launcher, and no shell start-up file (`BASH_ENV`, `ENV`) runs
before it.

### D6. Python reads, launcher runs

Read commands call boto3 through the read-only session (R11). Run commands write only through a launcher, so no
Python code repeats a launcher's decision.

### D7. A library shared with the UI

`pipeline_cli/lib/` holds the domain functions, with no Click and no printing. The commands and `pai ui` call the
same functions, so each refusal, plan and listing exists once.

### D8. Options on the leaf command

Groups take no options, and every AWS command gets `--region`, `--src-region` and `--profile` after its
subcommand. `DESKTOP_PERSIST` (`desktop launch --persist`) is the one option with an envvar. The region comes from
the flag, `REGION`, `AWS_REGION`, `AWS_DEFAULT_REGION`, `.env` (`DOTENV=<path>`), then the profile.

### D9. Make keeps `test` and `nag`

`make test` and `make nag` stay direct pytest calls, so a broken CLI cannot hide its own failing tests.
`make prerequisites` and `make bootstrap` set up a checkout before the CLI exists. Every other operator command is
`pai`.

### D10. Python 3.12, Click and boto3

The CLI needs Python 3.12 or newer and imports only the standard library, Click and boto3. It loads
`stacks/sfn_runner/stages.py`, `stacks/network.py` and `stacks/constants.py` by path, so the CDK app's `aws_cdk`
imports never run. `core/repo.py` keeps Python 3.9 syntax, because `bin/lib/checklist.py` runs it with any
`python3`.

### D11. The guard matches names and flags

`tools/agent_guard.py` finds a CLI call by its `[project.scripts]` name, command words and flags, and by default
denies its `--yes` and the secret commands. It keeps its own copy of the kinds (`CLI_KINDS`, T8) and never
imports the CLI, because an agent can edit the CLI.

### D12. Lean tests

Tests check function, security and product behaviour, not copy, layout or wording.

## Rules

- **R1** Only given options reach a launcher.
- **R2** The child loses the option keys, `BASH_ENV` and `ENV`.
- **R3** `pipeline run` takes `--search-run`.
- **R4** `--clip-id` and `--dataset-s3` each mean the same in every command.
- **R5** Local paths become absolute.
- **R6** `desktop ssh` takes remote words after `--`.
- **R7** `cli_name()` reads `[project.scripts]`.
- **R8** A plan is the launcher's dry mode.
- **R9** `launch alpasim-batch` plans with `--plan`.
- **R10** `ui --operate` needs `--yes`.
- **R11** The session refuses writes and secret reads.
- **R12** `runs list|logs|watch|files|lineage|jobs|job`, `pipeline list|show` and `data status` take `--json`.
- **R13** `stacks/constants.py` holds shared constants.
- **R14** Only the `start it:` line carries `--yes`.
- **R15** `search show` reads the data-lake region.
- **R16** Only `core/env.py` reads `.env`.
- **R17** `make test|nag` call pytest.
- **R18** The CLI reads the [SSM contract](../adr/ADR-005-ssm-contract.md) only.
- **R19** The guard denies `bin/launch-transfer-cb.sh` and `bin/transfer-hunter.sh`.
- **R20** `map georef` stops at the first failure.
- **R21** One commit moves one command to Python.
- **R22** An agent gives a guard change as a `tmp/` patch.
- **R23** One test table covers every run command.

## Tests

- **T1** The region order of D8.
- **T2** `launch <stage>` for each `STAGES` key.
- **T3** The table of R23.
- **T4** `data upload` routing and refusals.
- **T5** The `infra network-context` lines.
- **T6** Relative paths (R5).
- **T7** Every command's options follow D4 and D8.
- **T8** The guard's kinds equal the CLI's (D11).
- **T9** The guard denies each start form and the secret commands.
- **T10** The clean environment (R2).
- **T11** The read-only session (R11).
- **T12** Terminal text is redacted, without escapes.
- **T13** `secrets set` plans without a value.

## Watching a run

`pai runs watch STAGE/RUN_ID` exits 0 on success, 1 when the run ends any other way, 3 after 10 failed reads, 124 at
`--timeout` and 130 on Ctrl-C. After 3, 124 or 130, the run goes on. To stop it, run
`pai runs cancel STAGE/RUN_ID`, then its `start it:` line.

## JSON results

With `--json`, a run command (not `ui`) prints one object on stdout: `plan`, `start`, `exit` and `error` for
a plan, and `started`, `ref`, `run_id`, `next`, `exit` and `error` with `--yes`. `runs watch --json` prints one JSON
line for each event. Keys are only added.

## Read commands

`runs compare` and `labels download` refuse NVIDIA PhysicalAI-AV data. Outputs made from NVIDIA PhysicalAI-AV data,
NVIDIA scenes included, are NVIDIA Confidential Information. Keep them in the artifacts bucket and on the desktop
([licence notes](../../THIRD_PARTY_LICENSES.md#licence-notes-for-operators)).

## The UI

- **P1** `ui/__init__.py` maps the modules.
- **P2** The UI uses `core` and `lib`, with no tables of its own.
- **P3** A refusal is a `ValueError`: 400, or 403 for a `Forbidden`. A miss is a `NotFound` (404).
- **P4** `core.aws.Aws` locks client creation.
- **P5** A start needs a passing plan within 30 minutes. The UI follows at most 3 billed launches.
- **P6** The server binds `127.0.0.1` and checks Host and Origin.
- **P7** Tests drive every POST route with a fake `spawn`.
- **P8** The UI reads through `lib`.
- **P9** The UI's commands to copy go through `hints.cmd`. A change to the managed-policy description in
  `desktop_stack.py` replaces the policy.
- **P10** `pai-run` on the desktop plans, then starts after a confirm.
