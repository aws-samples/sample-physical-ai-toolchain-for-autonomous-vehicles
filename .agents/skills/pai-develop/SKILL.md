---
name: pai-develop
description: Change this repository's code offline - the targeted tests while developing, make test before a merge, make nag, template snapshots, pre-commit and scan findings, and the steps to add a pai command, a pai.toml setting, a stage env key, an opt-in flag of an NVIDIA tool or an agent skill. Use when editing pipeline_cli/, app.py, stacks/, bin/, scripts/, containers/, tests/, docs/ or .agents/skills/, when a test, lint or snapshot fails, or before a commit. Not for a pin or version (pai-pins), running the pipeline (pai), the flags of one stage run (pai-launch), a deploy (pai-setup-deploy) or edits of the guard files (a patch for the operator).
---

# pai-develop: change the repository, extend the CLI

## Purpose

Change this repository offline: run the offline tests, follow [AGENTS.md](../../../AGENTS.md) and the `AGENTS.md` of
each folder that you change (`stacks/`, `pipeline_cli/`, `scripts/`, `containers/`, `tests/`, `docs/`, `tools/`), and
add operator tooling as Python in `pipeline_cli/` behind `pai`. The CLI's design and its Rules (R1 and on):
[docs/design/pai-cli.md](../../../docs/design/pai-cli.md#rules).

## When to use

- Editing `pipeline_cli/`, `app.py`, `stacks/`, `bin/`, `scripts/`, `containers/`, `tests/` or the docs.
- Adding a `pai` command or group, a pass-through option, a stage env key, a stage, an opt-in flag of an NVIDIA tool
  or an agent skill.
- Adding a deployment setting (a gate or key) to the schema `stacks/config.py` and `pai.example.toml`.
- A test, hook, scan or snapshot fails; before a commit: tests, nag, snapshots, CHANGELOG.

## Not for

- A pinned version, digest, commit, revision or sha256: they live in `pins/` only, and adding or moving one is the
  `pai-pins` skill (`pai pins show <name>`, `pai pins check`).
- Running the pipeline: the `pai` router skill. The flags, backend or preset of one stage run: `pai-launch`.
- A deploy: `pai-setup-deploy`. An end-to-end test on AWS: `pai-e2e-test`.
- An edit of the guard files (`tools/agent_guard.py`, `tools/agent_autonomy.py`, `.claude/settings*.json`): write a
  patch under `tmp/` for the operator (AGENTS.md "Agent guard (Claude Code)").
- How NVIDIA's tools work inside: NVIDIA's skills (the `pai` skill lists them in
  [references/upstream-nvidia.md](../pai/references/upstream-nvidia.md)).

## Prerequisites

- Python 3.12 or newer and the repo venv: `pip install -r requirements-dev.txt`, then `pip install -e .` (the CLI
  from this checkout; it reads `bin/`, `scripts/` and `stacks/` from disk, so a non-editable install refuses to run).
  The operator's `make bootstrap` makes that venv with the pinned Python; the read-only
  `python3 tools/bootstrap.py check` names a missing tool.
- No AWS credentials and no network: everything in this skill is offline. `tests/conftest.py` gives every test
  empty settings (no `.env`, `pai.toml` or `cdk.json` of the checkout) and refuses a connection to another host;
  `tests/cfn.py` synthesizes with the placeholder account 123456789012 in us-east-2.

## Test

- While you develop: `pai dev test --changed` runs the test files for the uncommitted and untracked files, each
  printed with its reason; `--base main` adds the commits of the branch. A changed file that no test names gets only
  the safety set and its area's checks: then name its test files (`python3 -m pytest tests/test_cli_safety.py`).
- Once, when the change is ready to merge: `make test` or `pai dev test` (the same parallel pytest command; `-n 2`
  runs fewer workers, `-n 0` one process). It is the merge gate; CI runs it on each pull request (GitHub) and merge
  request (GitLab).
- In a git worktree, `pai dev …` tests that worktree (it prints `checkout: <path>`), not the checkout that
  `pip install -e .` points at.
- `make nag` or `pai dev nag`: cdk-nag AwsSolutions on every stack.
- After an intended PhysicalAiAutoBase / PhysicalAiAutoDesktop change: `pai dev snapshots` (`UPDATE_SNAPSHOTS=1`),
  then review `git diff tests/snapshots`.
- A synth by hand: the `cfn` helper in `tests/AGENTS.md` (offline). `pai infra synth|diff` read the deployed stacks
  with real credentials and change nothing: they are the operator's checks, not tests.

## Before a commit

- `pre-commit run --all-files`: the hygiene hooks, `ruff check --fix`, `ruff format`, ShellCheck at error severity,
  actionlint on the workflows, the security scans Bandit, Semgrep and Checkov, and the pins check (the lint workflow
  runs the same).
- A hook that fixes a file (`ruff check --fix`, `ruff format`) changes only the working tree, and a commit takes the
  staged copy. So `pre-commit run --files` can pass on the fixed file while the commit holds the unfixed one: after a
  hook changed a file, `git add` that file again.
- Before a push, run `pai dev test --changed --base main`. Run `git fetch origin`, then, on a clean tree (`git status`
  shows no change), `pre-commit run --from-ref origin/main --to-ref HEAD`: it checks the files of the branch's commits.
  It matters most when `git commit` runs no hook of this repository (`core.hooksPath` set,
  [CONTRIBUTING.md](../../../CONTRIBUTING.md#commit-identity)); then also run the commit identity check of its
  commit-msg and pre-push hooks: `python3 -I tools/commit_identity.py --strict range origin/main..HEAD`.
- Fix a finding in the code. A marker is the last resort, with its reason:
  [references/lint-markers.md](references/lint-markers.md).
- The commit rules (one logical change, its CHANGELOG entry, only when the user asks): AGENTS.md "Conventions".

## Add a CLI command

A command is a library function plus a thin Click wrapper. Each step in detail, and the skeletons:
[references/new-command.md](references/new-command.md).

1. Library: `pipeline_cli/lib/<area>.py`, data only (no Click, no printing; the UI shares it).
2. Command: `@command(group, kind=READ|RUN|SECRET|OFFLINE)` in `pipeline_cli/commands/<group>.py`; options on the
   leaf, UPPER_CASE names for pass-throughs.
3. Run command: `runner.launch(argv, kinds.given(), yes=yes, env=env)`, and its row in `ROWS` of
   `tests/test_cli_safety.py`.
4. Hints: `core.hints.cmd(…)`, in plan form only.
5. Guard row: the path and kind for `CLI_KINDS` in `tools/agent_guard.py`, as a patch under `tmp/` for the operator;
   a run command that deletes data or records a human decision also goes into `NEVER` of `tools/agent_autonomy.py`.
6. Skill line: one line, in plan form, in the skill that covers the workflow.
7. Test: the fewest tests that prove the behaviour, plus the safety checks. Check the kind with `pai commands --json`.

## Add a setting

A timeout, limit, count or size that an operator may change is a setting with the sample's value as default and a
range, never a literal (AGENTS.md "No hard-coded values"). Add its `Setting` to `stacks/config.py`, write the example
and `docs/pai-toml-settings-reference.md` with `python3 stacks/config.py write`, then
run `python3 -m pytest tests/test_config.py`. A new gate of a stack also goes into `tests/cfn.py` and
`bin/lib/stacks.sh`. Check the value with `pai config show`. The steps:
[references/settings.md](references/settings.md).

## Add a stage env key or a stage

A key in `STAGES[stage]["env"]` of `stacks/sfn_runner/stages.py` becomes a flag of `pai launch <stage>` with no CLI
edit; check it with `pai launch <stage> --help` or `pai commands --json`. A stage's billing guard is its
`ud_guard_min`. Types, the guard and a new stage: [references/stages.md](references/stages.md).

## Change how an NVIDIA tool runs

Keep NVIDIA's defaults: a change is an opt-in `[01]` stage env key (such as `CPU_DECODE`, `--cpu-decode`), with a
plan line that recommends it and a row in the tool's doc. An always-on change (a patch, a pin) goes through
`pai flywheel candidate create` and `pai flywheel gate`, and the owner approves it. The steps:
[references/stages.md](references/stages.md) "A change to an NVIDIA tool's behaviour".

## Add an agent skill

The folder `.agents/skills/<name>/` holds `SKILL.md`, `evals/evals.json` and `references/`. The front matter is `name`
and a one-line `description` (aim for 650 characters or fewer, with "Use when" and "Not for", no `<` or `>`). The body
ends with `## Skill rules`, then References, then the `## Shared rules` section copied from
`.agents/skills/pai/SKILL.md`. The evals use the skill-creator layout. Then the `.claude/skills/<name>` link,
`python3 tools/kiro_skills.py` and a row in the router's "Pick a skill" table. The layout, the evals and the checks:
[references/new-skill.md](references/new-skill.md).

## Troubleshooting

| Symptom | Check |
|---|---|
| `pai: command not found`, `No module named pipeline_cli` | `. .venv/bin/activate`; if the module is still missing, `pip install -e .` in that venv |
| `test_the_guards_cli_kinds_are_the_kinds_the_cli_declares` fails | the `CLI_KINDS` patch is not applied yet, or the kinds differ: `pai commands --json` |
| `test_every_run_command_has_a_row` fails | add the run command to `ROWS` in `tests/test_cli_safety.py` |
| `test_cli_skills` fails | a skill or AGENTS.md names a command that is gone or renamed (`pai commands`), or an eval is not in the skill-creator layout |

Other symptoms: [references/troubleshooting.md](references/troubleshooting.md).

## Skill rules

- S3 keys, run IDs and run records come from `stacks/layout.py` and `scripts/run_catalog.py` only: no copy, no key
  built by hand, no run ID of the code's own ([references/layout-and-run-ids.md](references/layout-and-run-ids.md)).
- Never run `scripts/run_catalog.py allocate`, `pipeline` or `pipeline-summary`: they write to the data lake.
- Read commands print text. The exceptions: `pai runs compare` writes mp4s and `compare.md` to a local folder (`--out`,
  default `build/transfer-compare/`), `pai desktop pull` writes `desktop-workspace/<id>`, `pai labels download` writes
  `build/labelling/<name>/`, and `pai desktop ssh --write-config` writes `~/.ssh/pai-desktop.conf`.
- A launcher change keeps its `pai` command working: the UI, the desktop tools and every printed hint use `pai`.
- A plan is not a full check: `DRY_RUN=1` skips the launch checks (HF, NGC, egress). `pai preflight` (a read with
  AWS credentials, the `pai-setup-deploy` skill) makes them.
- AGENTS.md "Conventions", "Test and synth", "Pins and versions" and "Never" hold the other rules of a change.

## References

- Read [references/new-command.md](references/new-command.md) when you add a `pai` command or group.
- Read [references/settings.md](references/settings.md) when you add a context key, a gate or a runtime setting.
- Read [references/stages.md](references/stages.md) when you add a stage env key, a stage or its billing guard, or
  change how an NVIDIA tool runs.
- Read [references/new-skill.md](references/new-skill.md) when you add a skill or change its description, sections
  or evals.
- Read [references/lint-markers.md](references/lint-markers.md) when a hook, gitleaks or a security scan reports a
  finding.
- Read [references/layout-and-run-ids.md](references/layout-and-run-ids.md) when code builds an S3 key, finds a run's
  folder or makes a run ID.
- Read [references/troubleshooting.md](references/troubleshooting.md) when a failure is not in "Troubleshooting".

## Shared rules

Every skill of this repository ends with these rules, the same text in each. AGENTS.md has the full rules and binds
every agent.

- **Billing.** Never type `--yes`. Run the plan and give the operator its `start it:` line to run: as `! <line>` in
  Claude Code, else in their own terminal. Run the plan's line alone, as printed, in Claude Code guard mode `ask` or
  `auto`, or in Codex guard mode `auto`. Hand a denied start to the operator. Never reach the same result another
  way (`bin/*.sh`, `cdk deploy`, AWS CLI writes), and never retry a denied call another way. Never remove a billing
  guard (`shutdown -h +N`, timeouts).
- **Hand-offs.** Hand over the exact command with the real IDs: resolve them with the read commands and check the
  command with its plan. Never hand over a placeholder (`<run-id>`, `…`, "your run"). Ask for a value that only the
  operator knows (a vehicle's box, their profile); never guess it. Report a failed check with the command that fixes
  it.
- **Secrets.** Never run a secret command or read a secret value. Secrets travel on stdin or in the environment,
  never in argv, a log or the chat.
- **Network.** No public IP and no inbound rule from outside the VPC; people get in through SSM.
- **Confidentiality.** Outputs derived from PhysicalAI-AV stay in the account's private buckets and on the desktop.
  Never copy them to a local folder, another bucket or account, the chat or a tracked file.
- **Licences.** Follow AGENTS.md "Licences": the Cosmos guardrails stay on, no weights in this repository or an image of
  its own, and no NVIDIA image leaves the account (never shared, pushed to another registry or made public).
