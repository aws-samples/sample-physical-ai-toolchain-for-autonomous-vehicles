## Summary

<!-- What the change does and why. -->

## Tests

<!-- Tick what you ran. None needs AWS credentials. -->

- [ ] `make test`
- [ ] `make nag` (for `app.py` or `stacks/`)
- [ ] `pre-commit run --all-files`
- [ ] `pai dev snapshots`, then read `git diff tests/snapshots` (`PhysicalAiAutoBase` or
      `PhysicalAiAutoDesktop` changes)

## Deploy

- Stacks to redeploy: <!-- `PhysicalAiAutoBase`, or "none" -->
- Added or changed `pai.toml` setting: <!-- `[section] key` and its default, or "none" -->

## Checklist

- [ ] Each commit holds one logical change, a conventional prefix and its `CHANGELOG.md` entry
      ([Commit rules](https://github.com/aws-samples/sample-physical-ai-toolchain-for-autonomous-vehicles/blob/main/CONTRIBUTING.md#commit-rules)).
- [ ] The code, docs, description and commit messages hold no secrets, tokens, passwords, account IDs or ARNs,
      internal hostnames, run IDs, instance IDs, NVIDIA PhysicalAI-AV outputs or names of your recordings.
- [ ] The docs follow `docs/writing-style.md`.
- [ ] An added pipeline version, digest, commit or sha256 is in `pins/` only. Actions and hooks pin by commit.
- [ ] An organisation task from an IAM, network, data or secret change is in `docs/organisation-rollout.md`.
- [ ] Ported code has its `NOTICE` and its entries in `NOTICE` and `THIRD_PARTY_LICENSES.md`.
- [ ] A guard or hook file change keeps to the lines that it needs. The summary names each file and why.

By submitting this pull request, I confirm that you can use, modify, copy, and redistribute this contribution, under
the terms of your choice.
