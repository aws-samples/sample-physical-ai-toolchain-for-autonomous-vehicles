# Development failures: the other symptoms

Read this when a test, an install or a commit check fails and its symptom is not in the Troubleshooting table of
SKILL.md.

| Symptom | Check |
|---|---|
| `… not found: run the CLI from the checkout` | a non-editable install: `pip install -e .` |
| `test_kiro` fails | a skill's name or description changed: `python3 tools/kiro_skills.py` |
| `test_every_script_is_a_runner_or_a_helper` fails | a new `.sh` under `scripts/` or `containers/`: give it its row in `tests/runners.py`, a runner with its facts or a helper with its reason |
| `test_click_invariants` fails | an `envvar`, a default map, `-y`, or an option named like a secret |
| `offline tests: no connection to <host>` | the test reaches the network: stub the call, or start the server on 127.0.0.1 |
| a test fails only in CI, on `pai.toml` | CI writes an invalid `pai.toml` into its checkout, so a test that reads the checkout's settings fails there: give the test its own file, or build its env from `helpers.SETTINGS_ENV` |
| a commit identity warning | give the owner its fix ([CONTRIBUTING.md](../../../../CONTRIBUTING.md#commit-identity)) |
