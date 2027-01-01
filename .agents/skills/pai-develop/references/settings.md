# A new setting (a context key or a gate)

Read this when you add a deployment setting: a context key or a gate that a stack reads, or a runtime setting of a
stage in `pai.toml`.

A timeout, wait, limit, count, size, interval, retry or threshold that an operator may change is a setting, not a
literal (AGENTS.md "No hard-coded values"). Give it the sample's value as its default and a range that refuses a
value that breaks a run or turns off a billing guard. A value of one run stays a flag or a stage env key of
`pai launch <stage>`; when a deployment keeps it, it is a setting and the flag's default comes from it. Not settings:
a limit that an AWS service or an API fixes (a comment names it), file formats, pins (`pai-pins`) and the rules of
AGENTS.md. A setting that changes a deployed resource must update in place, or give each value its own logical ID:
a changed `maxvCpus` of a Fargate compute environment fails in place (`fargate_ce` of `stacks/batch_compute.py`).

1. **The stack**: read the key in `app.py` or the stack (`flag("x")`, `off("x")`, `ctx_*`, `try_get_context("x")`),
   with the comment that says what it adds and costs. Keep the context key's camel-case name. A whole number with a
   range reads through `stacks/context.py` `ctx_whole`; the stack gives the value to its job as an env var or a
   timeout. A fallback for the env var in the job's code equals the schema default.
2. **The schema**: add its `Setting` to `stacks/config.py` (`SETTINGS`): the section (`[stages.<name>]` for a stage
   or stack, `[tools.<name>]` for a tool, else `[global]`, `[network]`, `[storage]` or `[ops]`), the snake-case key
   (`enabled` for a stack's gate), the context key, the type, the default and one line on what it deploys or costs.
   The first sentence is its `## ` note in `pai.example.toml`; if that sentence is longer than about 100 characters,
   give the setting a short `note`. A `[stages.<name>]` key without a context key (`ctx=None`) is a runtime setting
   that no stack reads.
3. **The example and the reference page**: `python3 stacks/config.py write`.
4. **Test**: `python3 -m pytest tests/test_config.py` fails on a context key that the schema lacks, on a default
   that differs from the code's and on an example that is not the render. A new gate of a stack also goes into
   `tests/cfn.py` and `bin/lib/stacks.sh` (AGENTS.md "Test and synth").
5. **Read it elsewhere**: outside the synth, through `stacks/config.py` `effective()` (the CLI: `repo.config()`;
   `bin/lib/checklist.py` `context()`), never `cdk.json` alone; bash gets it from `bin/lib/checklist.py context` or
   `python3 -I stacks/config.py line <key> <value>`. Check with `pai config show`.
