# Dependabot pull requests: locks, actions, hooks and the vulns scan

Read this when a Dependabot pull request touches a hash lock, the workflows' actions or the pre-commit hooks, or when
the vulns workflow fails. The steps of every review are in SKILL.md "Review a Dependabot pull request".

## Actions, hooks and locks

- A pull request of the workflows' actions or the pre-commit hooks changes no pin. Read the release notes and let the
  workflows test it.
- Dependabot ignores the packages of the search runtime's hash lock in the `embed`, `s3vectors` and `torch` sets.
  Move them by hand with `containers/search_runtime/requirements.in` and
  `python3 containers/search_runtime/pin.py lock`.
- The workflows install `requirements-dev-lock.txt` (hashes). If a pull request of `requirements-dev.txt`,
  `requirements.txt` or `pyproject.toml` fails to install it or fails `tests/test_dependabot.py`, compile it again
  with its command (`pai pins show DEV_REQUIREMENTS_LOCK`).

## A failing vulns workflow

The vulns workflow (or the vulns-pins job of a GitLab mirror; `tools/vuln_scan.py pins`) fails on a fixable finding.

1. Move the pin with the steps of `pai pins show NAME`, and name the stacks to deploy.
2. If the move needs more work, add the ID to `.trivyignore.yaml` with a statement of its planned fix (the upgrade
   that removes the finding) and an `expired_at` at most a year ahead. The owner reviews that entry
   ([guide "Known vulnerabilities"](../../../../docs/pinned-dependencies.md#known-vulnerabilities)).
