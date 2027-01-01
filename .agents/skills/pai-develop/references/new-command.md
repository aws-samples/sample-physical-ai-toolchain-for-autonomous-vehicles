# A new pai command: skeletons

Read this when you add a `pai` command or group: the steps in detail, then a skeleton of each kind.

Copy the shape of an existing group (`pipeline_cli/commands/cache.py` is a short one with a read and a run command).

## The steps in detail

1. **Library**: `pipeline_cli/lib/<area>.py`. Pure functions and boto3 reads that return data: no Click, no printing
   (the UI shares them). Reads go through `aws.session(env)`, which refuses everything but Describe, List, Get, Head,
   BatchGet, Lookup and Filter, and secret reads. Resources come from the SSM contract (`core/contract.py`), S3 keys
   through `core/prefixes.check_key`, text from S3, Batch or Logs through `mask.for_terminal`.
2. **Command**: a function in `pipeline_cli/commands/<group>.py` with `@command(group, kind=READ|RUN|SECRET|OFFLINE)`.
   A new group is a new module with `group = click.Group(...)` and `COMMANDS = (group,)`; `cli.py` loads every module.
   The kind adds the shared options: AWS kinds get `--region`, `--src-region`, `--profile` and an `env` argument, run
   gets `--yes` and `--json` (the JSON result that `runner.launch` fills; `json_result=False` only for a command
   with no start result, such as `ui`). Options live on the leaf; groups take none.
3. **Options**: an UPPER_CASE parameter name is a pass-through (`@click.option("--drive", "DRIVE")`): `kinds.given()`
   sends it to the launcher only when it was given on the command line. No Click default on those (the scripts own
   the defaults), no `envvar`, no short `-y`, no option that takes a secret value; local paths use `kinds.AbsPath`.
   `tests/test_cli_core.py::test_click_invariants` checks these.
4. **Run commands**: `runner.launch(argv, kinds.given(), yes=yes, env=env)`. Without `--yes` it prints `+ KEY=value
   argv`, runs the launcher's own read-only dry mode (`DRY_RUN=1` unless `dry=` / `dry_args=` say otherwise) and then
   `start it: … --yes`. A launcher without a dry mode gets one first (a few lines of bash plus one assertion in its
   test). Add the command's row to `ROWS` in `tests/test_cli_safety.py`: `test_every_run_command_has_a_row` fails
   until it is there.
5. **Hints**: a next command the CLI prints goes through `core.hints.cmd(words, **opts)`, always in plan form (a hint
   never carries `--yes`). The name comes from `core.repo.cli_name()` (pyproject `[project.scripts]`); no code or test
   spells it.
6. **Guard row**: the path and kind go into `CLI_KINDS` in `tools/agent_guard.py`. The guard protects its own files:
   write the change as a patch under the git-ignored `tmp/` (e.g. `tmp/guard-<command>.patch`) and ask the operator to
   apply it. Until then `tests/test_agent_guard.py::test_the_guards_cli_kinds_are_the_kinds_the_cli_declares` fails.
   An unknown path is run for the guard, so a new read under a run group is only denied with `--yes`. A run command
   that deletes data or records a human decision also goes into `NEVER` in `tools/agent_autonomy.py`, in the same
   kind of patch: the guard modes `ask` and `auto` then never ask for it or allow it
   ([design](../../../../docs/design/agent-autonomy.md)).
7. **Skill line**: one line in the skill that covers the workflow (`.agents/skills/<skill>/SKILL.md`), in plan form;
   `tests/test_cli_skills.py` checks that every `pai …` in the skills and AGENTS.md is a real command.
8. **Test**: the fewest that prove the behaviour, plus the safety checks; no tests of help text or layout. Fixtures:
   `cli_calls` (fake runner, nothing starts), `no_aws` (no credentials), botocore `Stubber` for reads.

## A read command

```python
# pipeline_cli/lib/widgets.py: data only, no Click, no printing
from pipeline_cli.core import contract
from pipeline_cli.core.aws import Aws


def widget_status(aws: Aws, name: str) -> dict:
    table = contract.get(aws, "widgets", "table-name")  # the SSM contract (where="lake": the data-lake region)
    item = aws.client("dynamodb").get_item(TableName=table, Key={"name": {"S": name}}).get("Item")
    if item is None:
        raise LookupError(f"no widget {name}")
    return {"name": name, "state": item["state"]["S"]}
```

```python
# pipeline_cli/commands/widgets.py: a thin wrapper; a new module is a new group, cli.py loads it
import click

from pipeline_cli.core import aws, kinds, runner
from pipeline_cli.core.kinds import READ, RUN, command
from pipeline_cli.lib import widgets as lib

group = click.Group("widgets", help="Build widgets and read their state.")


@command(group, kind=READ)
@click.argument("name")
@kinds.json_option
def status(env, name, as_json):
    """Show one widget's state."""
    try:
        doc = lib.widget_status(aws.session(env), name)  # read-only session
    except (LookupError, ValueError) as e:
        raise click.ClickException(str(e)) from None  # exit 1, one line
    if as_json:
        kinds.print_json(doc)
    else:
        click.echo(f"{doc['name']}  {doc['state']}")
```

## A run command

```python
@command(group, kind=RUN)
@click.option("--size", "SIZE", type=click.Choice(["s", "m"]), help="Widget size (sends SIZE).")  # pass-through
def build(env, yes, **_):
    """Build one widget (one billed CodeBuild build).

    bin/widgets.sh build; the plan is its DRY_RUN=1."""
    return runner.launch(["bin/widgets.sh", "build"], kinds.given(), yes=yes, env=env)


COMMANDS = (group,)
```

Then, in the same commit: the `ROWS` entry in `tests/test_cli_safety.py`
(`Run(("widgets", "build"), ("bin/widgets.sh", "build"), DRY)`), the guard patch under `tmp/` with
`"widgets": RUN` and `"widgets status": READ` in `CLI_KINDS` for the operator, the skill line, and the CHANGELOG entry.

## A run command with a Python launcher

New operator tooling is Python (AGENTS.md Conventions), so a launcher can be `bin/widgets.py` instead of bash. The
CLI runs it with its own interpreter in isolated mode (`pai flywheel` and `bin/flywheel.py` have this shape):

```python
LAUNCHER = [sys.executable, "-I", "bin/widgets.py"]


@command(group, kind=RUN)
@click.argument("name")
def build(env, yes, name):
    """Build one widget.

    bin/widgets.py build; the plan is its DRY_RUN=1."""
    return runner.launch([*LAUNCHER, "build"], {"NAME": name}, yes=yes, env=env)
```

- `bin/widgets.py` reads its inputs from the environment, and with `DRY_RUN=1` does the same reads and checks, then
  prints each write that it would make and writes nothing.
- A run takes its run ID from `scripts/run_catalog.py allocate` (the clock check, then the register record), prints
  `RUN_ID=` once, and writes each file once with If-None-Match; a change of a record uses If-Match.
- Its `ROWS` entry: `Run(("widgets", "build", "w1"), (PY, "-I", "bin/widgets.py", "build"), DRY)`.
