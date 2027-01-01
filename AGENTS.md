# AGENTS.md

Guide for coding agents in this repository. For people: [README.md](README.md). `CLAUDE.md` holds only `@AGENTS.md`,
here and in each folder that has an `AGENTS.md`, so Claude Code loads these files too: write agent guidance in an
`AGENTS.md`, not in a `CLAUDE.md`.

Before you change a file in a folder that has an `AGENTS.md` (`stacks/`, `pipeline_cli/`, `scripts/`, `containers/`,
`tests/`, `docs/`, `tools/`), read that file. A folder file adds rules for its folder. It never relaxes a rule of this
file.

Roles: the owner decides and approves spending; the operator runs the `--yes` commands. In this sample they are often
the same person. Agents run the reads, the plans and the offline commands, and in a guard mode the starts that the
operator allows ("Agent guard").

To guide a user through the setup of a fresh account or region, follow
[first-setup.md](.agents/skills/pai-setup-deploy/references/first-setup.md).

## Layout

- `app.py`: the only CDK app. It defines every stack and every context gate; each gate is commented where it is used.
- `pai.toml` (git-ignored): a deployment's settings ([ADR-009](docs/adr/ADR-009-settings-in-pai-toml.md)).
  `python3 stacks/config.py write` renders `pai.example.toml` and `docs/pai-toml-settings-reference.md` from its schema.
- `stacks/`: CDK stacks and their shared helpers; `stacks/sfn_runner/stages.py` is the one table of GPU stages
  (types, guards, env). Its rules: `stacks/AGENTS.md`.
- `pins/`: every pinned value once, in files Dependabot reads ([design](docs/design/pins.md)); `stacks/pins.py`
  renders `pins.env`, the cache manifest and the desktop's compose pins from them. It holds pin sources only, no
  `AGENTS.md`: the tests and `PIN_SOURCE_SHA256` read every file in it. Its rules: "Pins and versions" below.
- `scripts/`: runners executed on GPU instances and Batch jobs (`PhysicalAiAutoBase` uploads them to
  `s3://<artifacts-bucket>/code/scripts/`). Its rules: `scripts/AGENTS.md`.
- `containers/`: Stage 1–4 jobs, runners and Lambda code. Its rules: `containers/AGENTS.md`.
- `pipeline_cli/`: the operator CLI `pai` ([design](docs/design/pai-cli.md)): `core/` the plumbing, `lib/` the domain
  functions shared with the UI, `commands/` one thin Click module per group, `ui/` the local UI that `pai ui` serves
  on 127.0.0.1 only. Its rules: `pipeline_cli/AGENTS.md`.
- `bin/`: operator-side launchers behind `pai`; `bin/lib/contract.sh` reads the SSM contract.
- `.agents/skills/`: the canonical agent skills, one folder each (`SKILL.md`, `evals/evals.json`); `pai` is the
  router. `tests/test_cli_skills.py` checks their commands against the CLI.
- `.claude/skills/`: relative links to the canonical skill directories for Claude Code. `.codex/` holds the project
  permission profile and the `PreToolUse` adapter for `tools/agent_guard.py` (`tests/test_codex_skills.py`).
- `tools/`: `agent_guard.py` and `agent_autonomy.py`, its modes ("Agent guard" below); `kiro_guard.py` and
  `kiro_skills.py` (Kiro); `bootstrap.py`, the set-up behind `make prerequisites` and `make bootstrap`;
  the checks of CI and the hooks. Its rules, and how Codex and Kiro use this repository: `tools/AGENTS.md`.
- `.kiro/`: Kiro CLI's files. `python3 tools/kiro_skills.py` writes the stubs in `.kiro/skills/`; do not edit them.
- `tests/`: the offline pytest suite (no AWS, no network). Its rules: `tests/AGENTS.md`.
- `docs/`: the documentation ([index](docs/README.md)). Its rules: `docs/AGENTS.md`.

## Test and synth (offline, no AWS)

```bash
python3 tools/bootstrap.py check        # make prerequisites: the tools, read-only
pip install -r requirements-dev.txt
pip install -e .                        # the operator CLI from this checkout (Python 3.12 or newer)
pai dev test --changed                  # while you develop: the tests of the changed files
python3 -m pytest tests/test_cli_core.py   # while you develop: named test files
make test                               # the whole suite, once: the merge gate
make nag                                # cdk-nag AwsSolutions on every stack
pre-commit install && pre-commit run --all-files   # the hooks, before each commit
pai dev snapshots                       # after an intended PhysicalAiAutoBase / PhysicalAiAutoDesktop change
git diff tests/snapshots                # then review what moved
```

- The Makefile keeps `make test|nag` and two set-up targets for before `pai` exists: `make prerequisites`
  (`tools/bootstrap.py check`) and `make bootstrap` (`tools/bootstrap.py install`: uv, `.venv`, the CLI, the CDK
  CLI, the git hook). Every other operator command is `pai`.
- `make test` and `pai dev test` run in parallel (pytest-xdist, `PARALLEL` in `pipeline_cli/commands/dev.py`);
  `make test PYTEST_ARGS="-n 0"` runs one process. Tests are hermetic (`tests/AGENTS.md`).
- `pai dev test --changed` takes the uncommitted and untracked files (`--base main` adds the branch's commits) and
  prints each test file with its reason (`pipeline_cli/lib/changed_tests.py`). A changed file that no test names
  gets only the safety set and its area's checks: then name its test files.
- Gates are CDK context keys, set in `pai.toml` (`[stages.search]` `enabled = true` sets `search`); a key in
  `cdk.json` wins over `pai.toml`. A boolean gate takes `true` / `false` (any case) or a TOML or JSON boolean
  (`stacks/context.py`); any other value fails the synth. `flag()` gates are off by default; the `off()` features of
  `app.py` are on by default and off with `false` in `pai.toml`.
- A new gate or stack goes into `tests/cfn.py` (`ALL_FLAGS`, the stack sets) and `bin/lib/stacks.sh` (the stack →
  gate table behind `pai infra synth|diff|deploy`, checked by `tests/test_deploy.py`) with a test.
- The templates carry the git sha and dirty flag (`_build.json`, `stacks/build_info.py`), so that asset hash changes
  with every commit and edit: ignore it when diffing templates, and do not edit files while `make test` runs.
- `pai infra synth|diff` and `npx cdk synth|diff` are reads: with real credentials they look up the deployed stacks
  and change nothing in AWS. `pai infra deploy` without `--yes` is its plan (`PLAN=1`); `pai infra deploy --yes`,
  `cdk deploy` and `cdk import` are in Never.

## Conventions

- The repository is a quick-start sample for a single operator in one AWS account. An organisation-level need (legal
  sign-off, many operators, production hardening) goes into [docs/organisation-rollout.md](docs/organisation-rollout.md)
  as an item, not into the sample.
- Keep it simple: fix real problems that move the pipeline forward or make it safer; skip polish and corner cases.
  Tests prove behaviour, not text.
- Infrastructure is CDK only; scripts never create or change infrastructure (`tests/test_repo_hygiene.py`,
  [docs/infra-ownership.md](docs/infra-ownership.md)). Anything with a standing cost sits behind a gate
  ([ADR-003](docs/adr/ADR-003-single-cdk-app-with-context-gates.md)).
- Keep these names stable ([docs/naming-conventions.md](docs/naming-conventions.md)): the stack IDs and stack names
  `PhysicalAiAuto<Name>`, the logical IDs, the SSM names `/pai-auto/<component>/<key>`, the `pai-auto-` resource
  and bucket names, the tags `Project=pai-auto` and `Application=sample-physical-ai-autonomous-vehicle-toolchain`, the
  CLI command paths, the env var names and the launchers' `RUN_ID=` line. A new name follows the same page.
- A change updates every surface that it touches, in the same change: the code; the local UI (`pipeline_cli/ui/` and
  its pages in `bin/pipeline-ui/`); the docs; the `pai` CLI (commands, plan output, messages, the preflight and setup
  checks, `--help`); and the agent skills (`.agents/skills/`, then `python3 tools/kiro_skills.py` for the Kiro stubs).
- Operator commands go through the CLI: every command has one kind (read, run, secret, offline; `pai commands --json`),
  and a run command prints its plan, the launcher's own dry run, and starts only with `--yes`
  ([ADR-007](docs/adr/ADR-007-cli-plans-by-default.md)). The CLI's name lives only in `pyproject.toml`
  `[project.scripts]`: code, hints and tests take it from `core/repo.py` `cli_name()`, docs write `pai`, and a
  next-step hint goes through `core/hints.py` (plan form, never `--yes`).
- New operator tooling is Python in `pipeline_cli/`, not new bash: a `lib/` function, a thin command in
  `commands/<group>.py` with its kind, its `CLI_KINDS` row in the guard (a patch the operator applies), its line in a
  skill and one lean test (`.agents/skills/pai-develop/`).
- Scripts resolve resources through the SSM contract `/pai-auto/<component>/<key>`
  (`stacks/ssm_contract.py`, `bin/lib/contract.sh`, `pipeline_cli/core/contract.py`), not CloudFormation exports
  ([ADR-005](docs/adr/ADR-005-ssm-contract.md)).
- No hard-coded values: a timeout, limit, count or size that an operator may change is a `pai.toml` setting, with the
  sample's value as default and a range (`pai-develop` "Add a setting"). Docs link to values, never repeat them.
- Comments, docstrings and printed messages are in English; a comment explains why, briefly.
- Docs, comments and supporting files follow [docs/writing-style.md](docs/writing-style.md): English first, ASD-STE100
  about 80% of the time, short, stating what is. No dates, history, planning IDs, run IDs, instance or account IDs,
  commit hashes, changing counts or "new", "now", "currently". An example ID is a placeholder (`<run-id>`); an eval
  prompt's ID is made up with no date; an NVIDIA PhysicalAI-AV clip or scene ID can be an example.
- The test status is the date-free table in `docs/overview.md` "Tested on AWS"; a measurement names its instance and
  input. Docs hold no time, score or other result measured on PhysicalAI-AV data (confidential). Decision records
  have no date; docs link only to accepted ones. Dated facts belong only in CHANGELOG.md and the licence records
  (`NOTICE` files, `THIRD_PARTY_LICENSES.md`: the date a licence was checked).
- CHANGELOG.md: [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/) (`[Unreleased]`: Added / Changed /
  Fixed / Security …). No account IDs or regions in it.
- An IAM, network, data-access or secret change that adds an operator action adds its item to
  `docs/organisation-rollout.md`; a weakness goes privately (SECURITY.md).
- Never track `cdk.context.json` or `pai.toml`. No account IDs, account ARNs, internal hostnames or secrets in
  tracked files.
- The tracked `cdk.json` holds only the app, the recommended CDK feature flags and the CDK telemetry switches
  (`versionReporting`, `cli-telemetry`), with telemetry off
  ([docs/naming-conventions.md](docs/naming-conventions.md#cdk-telemetry)). A deployment's settings live in
  `pai.toml`, never in a commit (`tests/test_network_attach.py`); code outside the synth reads them through
  `stacks/config.py` `effective()`, never `cdk.json` alone.
- Secrets a script generates or reads (tokens, passwords) travel on stdin (`printf '%s' "$x" | …`,
  `--value file:///dev/stdin`) or in the environment, never on a command line or in a log. The desktop's per-launch
  secrets live under `/pai-auto/desktop/<instance-id>/`; no role reads them, only the operator's
  credentials do (`DenyDesktopSecrets`, `tests/test_desktop_auth.py`).
- Licences (detail and the exceptions: `THIRD_PARTY_LICENSES.md`):
  - `nvidia/cuda` (Docker Hub or `nvcr.io`) and images built FROM it that keep the whole container (`alpasim-base`,
    the NVIDIA Cosmos Curator, NVIDIA OmniDreams and Cosmos 3 (`Cosmos3-Nano-Sim-Auto`) images) are under the NVIDIA
    Deep Learning Container License. Only this repository's build jobs build them. They stay in the account's private
    ECR and private AMIs for authorised users, never shared with another account or made public.
  - Only the fills build the caption image (`pai-auto/cache/caption`, NVIDIA CUDA wheels) and the NVIDIA Omniverse
    NuRec images. NuRec's build runs as provided. They never leave the account: private ECR only, never tagged or
    pushed to another registry, account or region; no NuRec image in an AMI.
  - SLA-governed NGC images (`nre-ga`, `pytorch`, `dcgm-exporter`) are pulled by digest, never modified or built
    upon by this repository, and never in an AMI.
  - Never disable the Cosmos guardrails. The Harmonizer of `pai launch nurec-render` runs as NVIDIA provides it;
    this repository adds the Cosmos video guardrail on every harmonized frame, fail closed.
    `pai launch alpasim --harmonizer` uses the NuRec renderer's Harmonizer (`--enable-harmonizer`) as provided.
  - Never bundle weights in this repository or an image of its own.
  - Outputs derived from PhysicalAI-AV are confidential: the account's private buckets and the desktop only.
  - Ported code gets a per-directory `NOTICE` plus entries in the root `NOTICE` and `THIRD_PARTY_LICENSES.md`. Port
    only under a licence compatible with Apache-2.0 (no copyleft, none unlicensed), with its notices kept; copy no
    code, also from memory, without them; an unclear licence: ask the owner.
- When you commit: one logical change per commit, a conventional prefix (`feat:`, `fix:`, `docs:`,
  `refactor(<scope>):`, `security(<scope>):` with its entry under Security, `test:`, `chore:`), its CHANGELOG
  `[Unreleased]` entry. Commit only when the user asks. Never weaken or delete a test to make it pass.
- Commit as the GitHub noreply address; each `Co-authored-by:` and `Signed-off-by:` trailer names one too, so add no
  tool's trailer with another address ([CONTRIBUTING.md](CONTRIBUTING.md#commit-identity)).
- File an issue only through the templates ([CONTRIBUTING.md](CONTRIBUTING.md#for-coding-agents)).

## Pins and versions

- Every version, image digest, git commit, Hugging Face revision and sha256 lives in `pins/` only
  ([docs/pinned-dependencies.md](docs/pinned-dependencies.md), the `pai-pins` skill,
  [ADR-006](docs/adr/ADR-006-one-source-for-pins.md)). Code reads it: bash the `PIN_*` names of the generated
  `pins.env` (a runner loads it before the first one), Python `stacks/pins.py`. `pai pins check` and the tests fail
  on a value written anywhere else.
- Add a pin in the file of its kind (`pins/images/*/Dockerfile`, `pins/pip/<set>/`, `pins/npm/package.json`,
  `pins/pins.toml`, `pins/cache.json`, `pins/compose.json`, `pins/datasets/<source>.json` written by its helper,
  `pins/ci.toml` for a tool that only the CI workflows download) with its reason as a comment next to it; a new
  Dependabot-format directory goes into exactly one block of `.github/dependabot.yml` (not
  `pins/images/ngc/`: `pai pins outdated` reports the NGC images).
- Upgrade with the steps of `pai pins show <name>`: read the upstream change (release notes, the diff, the
  `trust_remote_code` code) and check its licence (`THIRD_PARTY_LICENSES.md`, the `NOTICE` files); the pull request's
  Deploy section names the stacks to redeploy.
- Never unpin: no `latest`, no branch name, no `ALLOW_UNPINNED=1` in committed code, no dropped `--require-hashes` or
  sha256 check.
- Python 3.12 is the floor of the repository's own environments (`requires-python`).
- Agents never deploy on their own: they give the operator the commands, checked as plans
  (`pai infra deploy PhysicalAiAutoBase`, `pai desktop refresh`, `pai cache fill`).

## Never

- Public access: no host in a public subnet, no public IP on an instance and no inbound rule from outside the VPC.
  The only public subnets hold the NAT gateways; people get in through SSM only
  ([ADR-001](docs/adr/ADR-001-no-public-ip-desktop.md)).
- Start a CLI run command (`pai … --yes`), or run a secret command, without the owner's go (`pai commands` lists the
  kinds):
  - A run command bills, deploys, destroys, uploads or writes: `pai infra deploy|teardown`, `pai secrets set`,
    `pai data upload|anonymise-upload|ncore|sync-clips|sync-ncore|stage|import`, `pai launch <stage>`,
    `pai pipeline run|improve|summary`, `pai search query|tags|embed`, `pai cache fill`, `pai lineage build`,
    `pai track log` (records in the MLflow App), `pai desktop launch|stop|terminate|image|app`, …
  - A `pai desktop app` open in a browser tab holds off the desktop's idle stop.
  - `pai ui --operate` starts the same work: its Start, Relaunch, Ingest upload, Search form, Cache fill, Lineage
    build, Approve, Reject, Review and desktop menu.
  - The secret commands `pai track ui`, `pai desktop connect` and `pai desktop password` print or handle a login URL,
    a token or a password.
  - The operator runs a run command as `! pai … --yes`, or gives the go through a guard mode ("Agent guard" below).
    The operator runs a secret command in their own terminal (`!` output enters the conversation).
  - The same run command without `--yes` is its plan (reads and `--dry-run` checks only). Plans and the read and
    offline commands start nothing: agents run them (`pai setup|preflight|status|smoke`,
    `pai infra synth|diff|dashboard|cost-tags`, …). `pai ui` without `--operate` only reads.
  - A stage start returns at once; agents follow it with `pai runs watch <ref>`.
- Decide a human gate: `pai flywheel registry approve|reject`, `review` and `judge labels` record the owner's
  decision. Show the evidence, hand over the line only on the owner's word, never with `--override` (but for an
  external run, in the owner's words).
- Type the confirmation of a teardown, or add `--confirm-region` to it: only the operator confirms a deletion.
- Deploy, destroy or start billed work through cdk or make without the owner's go: `cdk deploy|destroy` and the other
  mutating `cdk` verbs (also through `npx`). Agents run only `make test|nag`; `make prerequisites`,
  `make bootstrap` and every other `make` target are the operator's. Agents run the set-up check as
  `python3 tools/bootstrap.py check`, not as `make prerequisites`.
- Run `make bootstrap` or `tools/bootstrap.py install` in any form (`python3 tools/bootstrap.py install`, `uv run`, a
  shell, an absolute path): it installs software on the operator's computer. The guard denies both in every form that
  it can split.
- Remove billing guards (`shutdown -h +N`, terminate-on-shutdown, job and state-machine timeouts).
- Bypass a git hook (`commit -n`, `--no-verify`, `SKIP=`, `core.hooksPath`): fix the cause.
- Push to this repository on GitHub or merge its pull requests: publishing is the maintainers' job.

## Agent guard (Claude Code)

`tools/agent_guard.py` is a `PreToolUse` hook next to the Never list, not a replacement for it. The tracked
`.claude/settings.json` (Claude Code asks once to trust it) runs it before every Bash, Edit, Write, MultiEdit,
NotebookEdit, Read and Grep call, and its deny rules keep Read and Grep off the desktop's secret files; the file's
content is `SETTINGS` in the guard (`python3 -I tools/agent_guard.py --settings` prints it).

- It answers "deny", with what the call would do, for:
  - every make target except `make test|nag`. The reason names the CLI, or `python3 tools/bootstrap.py check` for
    `make prerequisites` and `make bootstrap` (which installs software). It reads no Makefile and denies them also
    through `make -C`;
  - `tools/bootstrap.py` with a word other than `check`;
  - `scripts/run_catalog.py` with a word other than `new`, `derive`, `clock`, `children` (`allocate` and `pipeline`
    write records), also as `"${PYTHON:-python3}" -I …`;
  - `scripts/alpasim_batch.py` without `--plan` or `--report` (it starts billed GPU launches), or with `--collect`
    (it writes run records);
  - mutating `cdk` verbs, and the `bin/` launchers other than their read-only commands (`bin/pipeline-run.sh
    summary` only with `DRY_RUN=1`);
  - each of these scripts also as a module (`python3 -m bin.data_erase`, any other module of `bin/`), through a
    runner (`python3 -m cProfile …`) and as the `{}` of `find -exec`;
  - AWS CLI calls that are not reads, and write calls (`curl -X POST`, a request body) to the pipeline UI's local
    `/api/`;
  - `git push` to GitHub and `gh pr merge` (Never above);
  - reads that print a secret into the conversation (`secretsmanager get-secret-value`,
    `ssm get-parameter* --with-decryption`, `sts` and `configure export-credentials` credentials,
    `bin/desktop.sh connect`, the CLI's secret commands, a Read or Grep of the desktop's or `~/.aws` secret files,
    …). It reads an AWS CLI option prefix as the option (`--with-d`, `--reg`) and denies an unknown option first;
  - edits of `.claude/settings.json`, `.claude/settings.local.json`, the guard itself, its modes
    (`tools/agent_autonomy.py`, the profile, budget and audit log under `pai/agent-guard/`), `.codex/` and the Kiro
    files of `tools/AGENTS.md` "Kiro".
- A denied call is not retried another way: stop and ask the operator to run it (`! <command>`; a secret read in
  their own terminal).
- The CLI rule: the guard finds the CLI by name, not by its code (the `[project.scripts]` name on any path, a console
  script that names `pipeline_cli`, `python -m pipeline_cli`).
  - On every CLI call it denies `--yes`, `--yes=…`, any word the shell expands (`$`, a backtick, a glob) and the
    secret commands in every form.
  - It judges the command of `uv run`, `uvx` and `pipx run`. It denies any CLI call that `xargs` or `parallel` runs:
    they add words that it cannot see, so write the command out.
  - It judges the words after `pai desktop ssh --` under the desktop rules, and the argv of `pai-fiftyone confirm`
    (the FiftyOne plugin's start) as a command.
  - It denies inline Python that names `pipeline_cli` (`python -c`, a heredoc) as a run command: it can call any
    command unseen.
  - A denied run command's reason points at its plan: run that, then hand the `start it:` line to the operator.
  - `CLI_KINDS` is the guard's own copy of the kinds; `tests/test_agent_guard.py` keeps it equal to
    `pai commands --json`. A new command's row is a patch under `tmp/` that the operator applies.
- Reads get no answer, so Claude Code's own permission rules decide: the CLI's plans and its read and offline
  commands, `make test|nag`, `python3 tools/bootstrap.py check`, `python3 scripts/run_catalog.py
  new|derive|clock|children`, `python3 scripts/alpasim_batch.py <file> --plan`, `bash -n`, `cdk synth|diff|ls|doctor`,
  AWS `describe-` / `list-` / `get-` / `head-` / `lookup-` / `filter-` / `batch-get-` calls, `s3 ls`, `s3 cp|sync`
  from `s3://` to a local path or `-`, `logs tail`, Logs Insights, Athena `SELECT` / `WITH` / `SHOW` / `DESCRIBE` /
  `EXPLAIN` queries, `ssm start-session` forwarding.
- On the developer desktop (`ssh pai-desktop '<cmd>'`, or a host where root owns `/etc/default/desktop` and
  `/opt/desktop/lib.sh`) it denies only billed work started elsewhere (`pai-run`, make targets but `test` and `nag`,
  `start-execution`, `run-instances`, `cdk deploy`, …), secret reads and guard edits. It does not check other AWS
  changes there: they still need the owner's go. It checks the words of each call and is not a security boundary.
- Every `pai … --yes` is denied, on the desktop and off it, and so is `pai-gui <app>`: a GUI app on the desktop's
  screen (its GPU use holds off the idle stop) is the operator's, as `pai desktop app` or the plan's
  `pai desktop open … --yes` line. `pai-gui env|check` are reads. Only the modes `ask` and `auto` (below) change this,
  for a lone `pai … --yes` off the desktop.
- Modes ([design](docs/design/agent-autonomy.md)): the operator sets `PAI_AGENT_GUARD` when Claude Code starts. The
  hook reads its own environment, so a variable set inside a command does nothing. A value that is not a mode gives
  mode on.
  - Unset or `on`: the answers above.
  - `off`, the override (`PAI_AGENT_GUARD=off claude`): the guard denies nothing and shows what a denied call would
    do.
  - `ask`: the guard asks the operator in Claude Code's prompt before a lone `pai … --yes`.
  - `auto`: the guard allows a lone `pai … --yes` of the profile, in its regions and session budget, from a clean
    checkout. No `--profile`, and no `AWS_PROFILE` in `.env` other than the one that Claude Code started with, may
    select the account. The operator writes it with `! pai agent allow|remove|set … --yes`;
    `pai agent profile|audit` show it and the modes' decisions.
  - In `ask` and `auto`, run the plan, then its `start it:` line alone, as printed. Secrets, the human gates,
    `pai ui`, the deletions (`pai infra teardown`, `pai data erase`, `pai desktop stop|terminate`), guard edits and
    every other denied call stay denied.
  - `bypassPermissions` is not a mode: it switches off every other prompt too, and the guard still denies.
- A new make target needs no guard change; `tests/test_agent_guard.py` fails until every CLI command's kind is in
  `CLI_KINDS`.
