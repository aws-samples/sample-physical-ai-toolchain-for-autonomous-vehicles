# Hook and scan findings: fix the code, then a marker

Read this when a pre-commit hook, gitleaks or a security scan (Bandit, Semgrep, Checkov, ASH) reports a finding.

- After `pre-commit install`, `git commit` runs the hooks on its files, `tests/` included, and gitleaks on the staged
  changes (the gitleaks on the PATH; without it, a note).
- Remove a secret that gitleaks finds. `.gitleaks.toml` takes only a value that is no secret, with its reason. The
  secrets scan of a pull request reads the allowlists of its base branch: a new entry goes in a pull request of its
  own first.
- Fix a scan finding in the code (a literal program in a subprocess call, `defusedxml`, no `shell=True`, a fake secret
  built at run time): other scans ignore the markers.
- Only a site that cannot change keeps its marker, with its reason:
  - `# nosec B<id>  # <reason>`;
  - `# nosemgrep: <rule-id> - <reason>`;
  - a Checkov skip in the resource's metadata, or `# checkov:skip=<id>:<reason>` in a Dockerfile;
  - `# pragma: allowlist secret  <reason>`;
  - ASH's `# ash-ignore-next-line: <rule-id> <reason>` above a hook `rev`.
- A JSON file, a pin file under `pins/` or a file of `ASH_CONFIG_DEPLOYED` (`tests/test_repo_hygiene.py`) gets one
  `.ashrc.yaml` entry instead.
- A failing hook is fixed at its cause, never bypassed (AGENTS.md "Never").
