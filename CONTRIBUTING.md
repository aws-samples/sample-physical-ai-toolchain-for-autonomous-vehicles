# Contributing Guidelines

How to report a problem, and how to set up, test and submit a change.

## Reporting Bugs/Feature Requests

Use a form of [New issue](https://github.com/aws-samples/sample-physical-ai-toolchain-for-autonomous-vehicles/issues/new/choose),
after you search the open and closed issues. For a security issue, follow [SECURITY.md](SECURITY.md).

Issues are public. Before you post:

- Replace secrets, tokens, passwords, account IDs and ARNs, internal hostnames, run IDs and instance IDs with
  placeholders such as `<run-id>`.
- Give the `pai.toml` settings that you turned on, not the `pai config show` output: it prints ARNs and the alert
  e-mail address.
- Do not paste outputs derived from NVIDIA PhysicalAI-AV (metric values, reasoning text, frames). They are NVIDIA
  Confidential Information.
- Do not write the names of your recordings.

## Set up

The tests need no AWS account. On Windows, use WSL2 and clone inside the WSL file system. `make bootstrap` installs
the git hooks and `.venv` with the pinned Python and the CLI.

```bash
make prerequisites
make bootstrap
source .venv/bin/activate
```

Also install [gitleaks](https://github.com/gitleaks/gitleaks/releases), or the hook skips the secrets scan. For the
layout, see [AGENTS.md](AGENTS.md#layout).

## Test

| When | Run |
|---|---|
| While you develop | `pai dev test --changed` (`--base main` for your branch), or `python3 -m pytest tests/<file>.py` |
| Before each commit | `pre-commit run --all-files` |
| Once before the merge | `make test` and `make nag` (cdk-nag) |
| After an intended change of `PhysicalAiAutoBase` or `PhysicalAiAutoDesktop` | `pai dev snapshots`, then read `git diff tests/snapshots` and commit it |

- Never bypass a git hook (`git commit -n`, `--no-verify`, `SKIP=`, another `core.hooksPath`). Fix the cause.
- Never weaken or delete a test to make it pass. Do not edit files while `make test` runs.

Each pull request runs `make test`, `make nag` and the pre-commit hooks on GitHub, with CodeQL, a secrets scan, the
[commit identity](#commit-identity) check and the
[`guard-files` check](#pull-requests-that-change-the-agent-guard).

### Security scans

The git hooks run Bandit, Semgrep, Checkov and gitleaks. Fix a finding in the code. Where the code cannot change,
add the scanner's marker with a reason ([lint-markers.md](.agents/skills/pai-develop/references/lint-markers.md)), or
for a JSON or pin file an entry in `.ashrc.yaml`. Add a value to `.gitleaks.toml` only when you know that it is not a
secret, in a pull request of its own.

## Commit rules

- Make one logical change in each commit, with a prefix: `feat:`, `fix:`, `docs:`, `refactor(<scope>):`, `test:`,
  `chore:` or `security(<scope>):`.
- Add a line to [CHANGELOG.md](CHANGELOG.md) under `[Unreleased]`, for a security fix under `Security`.
- Change infrastructure with CDK only ([infra-ownership.md](docs/infra-ownership.md)). Put a standing cost behind a
  `pai.toml` setting in `stacks/config.py`.
- Keep stack IDs and names, logical IDs, SSM names, `Project` tags, command paths and environment variables stable.
- Say in the pull request if a change touches IAM, the network, data access or a secret. Add an operator task to
  [organisation-rollout.md](docs/organisation-rollout.md).
- An added stack, setting or command needs tests ([AGENTS.md](AGENTS.md#conventions)). A command also needs its
  `CLI_KINDS` row in `tools/agent_guard.py`. An agent writes it as `tmp/guard-<command>.patch`. Apply it with
  `git apply tmp/guard-<command>.patch` in a commit of its own.

## Commit identity

Commits are public. Use your GitHub noreply address as author, committer and tagger, and in each `Co-authored-by:`
and `Signed-off-by:` trailer. On https://github.com/settings/emails, turn on "Keep my email addresses private" and
"Block command line pushes that expose my email". Set the noreply address of that page:

```bash
git config user.email "<id>+<login>@users.noreply.github.com"
```

The git hooks warn on another address and stop a push to this repository on GitHub. A push to a fork gets a warning
only. After you correct the commits, push with `git push --force-with-lease`. If `core.hooksPath` is set,
`pre-commit install` writes no hook, so check before each push:

```bash
git fetch <remote>
python3 -I tools/commit_identity.py --strict range <remote>/main..HEAD
```

## Pins

Never unpin. Before you add or upgrade a pin in `pins/`, read the upstream change and its licence
([pinned-dependencies.md](docs/pinned-dependencies.md)).

## Docs style

Follow [writing-style.md](docs/writing-style.md). List a feature, or a change to one, that no maintainer ran on AWS
in [Additional component tests](docs/roadmap.md#additional-component-tests). A maintainer adds its row to
[Tested on AWS](docs/overview.md#tested-on-aws) after the run.

## Contributing via Pull Requests

Work against `main`. For an added stack, stage or command, open an issue first.
[Fork the repository](https://docs.github.com/en/pull-requests/how-tos/work-with-forks/fork-a-repo), change only what
you need, run the [tests](#test), follow the [commit rules](#commit-rules) and fill in the template of the
[pull request](https://docs.github.com/en/pull-requests/how-tos/create-pull-requests/creating-a-pull-request). A pull
request never deploys anything. A maintainer merges it with a merge commit, so that its commits keep their authors.

### Pull requests that change the agent guard

The agent guard and the git hooks run code from the checkout with your permissions and AWS profile. The `guard-files`
check fails on a pull request that changes them, their settings, the gitleaks allowlists, the CI scan pins or
`.github/workflows/`, or adds a top-level file ([guard-files.yml](.github/workflows/guard-files.yml)). The pull
request can change the check itself, so a pass proves nothing.

1. List the changed files with `gh pr diff <number> --name-only`.
2. If one is a file that `guard-files.yml` on `main` names, or an added top-level file, review the pull request in a
   disposable clone. Keep it outside every folder that an agent trusts, with no agent session and no AWS credentials.
3. Delete the clone after the review.

## Finding contributions to work on

See the 'help wanted' issues and [roadmap.md](docs/roadmap.md).

## For coding agents

These rules add to [AGENTS.md](AGENTS.md).

- File an issue only through `.github/ISSUE_TEMPLATE/`, one for each problem. Check it against
  [Reporting Bugs/Feature Requests](#reporting-bugsfeature-requests) before you tick the redaction box.
- Never run a command with `--yes` to get output for an issue.

To check the agent guard, ask the agent to run `make -n guard-check`. The guard must block it.

## Code of Conduct

This project has adopted the [Amazon Open Source Code of Conduct](https://aws.github.io/code-of-conduct).
For more information see the [Code of Conduct FAQ](https://aws.github.io/code-of-conduct-faq) or contact
opensource-codeofconduct@amazon.com with any additional questions or comments.

## Licensing

See the [LICENSE](LICENSE) file for our project's licensing (Apache-2.0). We will ask you to confirm the licensing of
your contribution. Never bundle model weights, datasets or container images.

Port code only under a licence compatible with Apache-2.0, such as MIT, BSD or ISC. Do not port copyleft code or
code without a licence. Keep its notices, mark it with a comment that names its project, and add a `NOTICE` file in
its directory and entries in the root [NOTICE](NOTICE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). If a
licence is not clear, ask a maintainer.
