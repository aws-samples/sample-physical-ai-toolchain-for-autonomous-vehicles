# Troubleshooting and limits

Read this when a `pai` command fails with a symptom of the table, or to know what a plan and the reads do not check.

## Troubleshooting

| Symptom | Read |
|---|---|
| `pai: command not found` | `. .venv/bin/activate` in this shell, or call `.venv/bin/pai`. No `.venv`: the operator runs `make bootstrap` |
| `no region: pass --region` | `--region`, the shell, `.env` or the profile's region ([regions-env.md](regions-env.md)) |
| exit 1 `… is not set in <region> (is the stack deployed?)` | `pai status` (wrong region? `--region` / `--src-region`), `pai setup` |
| exit 1 with AccessDenied, ExpiredToken or no credentials | `pai preflight` (credentials row); the operator refreshes them |
| the plan passed, `--yes` stopped before billing | `pai preflight` with `HF_TOKEN` exported (licences, NGC, egress) |
| an execution failed | `pai pipeline list`, `pai pipeline show <execution>`, `pai runs show <stage>/<RUN_ID>` |
| something still bills | `pai status`, `pai desktop status` |
| the guard denied a call | run the plan (no `--yes`), then hand the `start it:` line to the operator |
| the guard asked, or a profile check failed | wait for the operator's answer; after a no or a failed check, hand the `start it:` line to the operator |

## Limitations

- A plan is not complete: the dry run skips the launch checks (HF, NGC, egress), so `--yes` can still stop
  before anything bills.
- Not in the CLI: `bin/launch-transfer-cb.sh` and `bin/transfer-hunter.sh`. Each allocates the run ID of the
  instance that starts and prints `RUN_ID=` and `RUN_URI=`. The guard denies them; the operator runs them.
- The CLI's reads print text and names: `pai runs logs` reads 1 MiB at most, and `pai runs files` lists what a run
  wrote without its content. Videos, renders and result charts are in `pai ui`.
