# Runbook — Prune Stale `.deploy-logs/`

One-sentence summary: safely reclaims disk and reduces context-window pressure by pruning the `.deploy-logs/<UTC-timestamp>/` tree that `deploy.sh` accumulates across runs; workstation hygiene, applies repo-wide.

## Symptom

One or more of:

- `du -sh .deploy-logs` reports hundreds of MB (or more) at repo root.
- `ls .deploy-logs` shows dozens of `<UTC-timestamp>/` subdirectories from historical runs.
- Unclear which `<UTC-timestamp>/` matches the most recent `./deploy.sh` invocation — timestamps interleave failed and successful runs.
- Grep tooling / editor indexers / agent context windows pick up stale log files and drown out signal.

Example:

```bash
$ du -sh .deploy-logs
3.8G    .deploy-logs
$ ls .deploy-logs | wc -l
147
```

## Scope

Covers: pruning the gitignored `.deploy-logs/` tree on the operator's workstation.

Out of scope:

- CloudWatch log groups (`/aws/lambda/*`, `/aws/ecs/*`, `/aws/stepfunctions/*`) — those are server-side and not touched by this runbook.
- Any `.deploy-logs/` equivalent inside CI runners (ephemeral; deleted per-job).
- Preserving logs for a post-incident investigation — if you need logs for RCA, **archive first** (step 1 below) before pruning.

## Pre-checks

1. You are at repo root (the only place `deploy.sh` writes `.deploy-logs/`):

    ```bash
    test -f deploy.sh && test -d .deploy-logs
    ```

    Expected outcome: exit 0.

2. `.deploy-logs/` is gitignored (nothing under it will be lost from git):

    ```bash
    grep -E '^\.deploy-logs/?$' .gitignore
    ```

    Expected outcome: one match line.

3. No `deploy.sh` is currently running (pruning an active run mid-flight would delete its tee destination):

    ```bash
    pgrep -f 'deploy\.sh' || echo 'no active deploy'
    ```

    Expected outcome: `no active deploy`.

4. Current tree size (for before/after comparison):

    ```bash
    du -sh .deploy-logs
    ```

    Expected outcome: a size you want to reclaim.

## Steps

1. **(Optional) Archive logs you may need later.** Intent: if there is any chance you need logs for RCA, preserve them outside the pruned tree before deletion.

    ```bash
    tar -czf "$HOME/idp-deploy-logs-$(date -u +%Y%m%dT%H%M%SZ).tar.gz" .deploy-logs/
    ```

    Expected outcome: tarball created in `$HOME`; skip this step if you are sure nothing is needed.

2. **Identify the most recent run (optional, for reference).** Intent: if you want to keep only the newest run and drop the rest.

    ```bash
    ls -1t .deploy-logs | head -1
    ```

    Expected outcome: a single `<UTC-timestamp>/` directory name.

3a. **Full prune — delete the entire `.deploy-logs/` tree.** Intent: cleanest state; `deploy.sh` recreates the root on next run.

    ```bash
    rm -rf .deploy-logs
    ```

    Expected outcome: directory gone; `ls .deploy-logs 2>&1` reports not-found.

3b. **Partial prune — keep only the most recent run.** Intent: retain last-deploy evidence while discarding older history.

    ```bash
    KEEP=$(ls -1t .deploy-logs | head -1)
    find .deploy-logs -mindepth 1 -maxdepth 1 -type d ! -name "${KEEP}" -exec rm -rf {} +
    ```

    Expected outcome: `.deploy-logs/${KEEP}/` remains; all other subdirs gone.

3c. **Time-based prune — keep only runs newer than N days.** Intent: rolling window hygiene.

    ```bash
    find .deploy-logs -mindepth 1 -maxdepth 1 -type d -mtime +7 -exec rm -rf {} +
    ```

    Expected outcome: directories older than 7 days gone; newer ones retained.

4. **Confirm the tree is pruned.**

    ```bash
    du -sh .deploy-logs 2>/dev/null || echo '.deploy-logs absent'
    ```

    Expected outcome: a much smaller size, or `.deploy-logs absent` after 3a.

## Rollback

Not applicable — the directory is gitignored transient log output, not source-controlled state. If you ran step 1 (archive), restore from the tarball:

```bash
tar -xzf "$HOME/idp-deploy-logs-<timestamp>.tar.gz" -C .
```

Otherwise, the pruned logs are gone. No module / CFN / SSM state is affected by this runbook — only local files.

## Verification

Next `./deploy.sh` invocation recreates `.deploy-logs/<UTC-timestamp>/` and tees module logs normally. No dedicated smoke test applies here (this is workstation hygiene, not a module). If you want end-to-end confirmation that deploy tooling still functions, run the smoke harness for any already-deployed module — smoke primitives are defined in `tests/smoke/`, dispatched via `tests/smoke/modules/<module>.sh`:

```bash
./deploy.sh smoke <module>
```

Exit 0 confirms smoke tooling is unaffected by the prune.

## Getting Help

If this runbook doesn't resolve the issue, open a GitHub issue with the failing
command, the relevant `.deploy-logs/<UTC>/<module>.log` excerpt, and the output
of the Pre-checks above.

## Related

- [`docs/DEPLOY.md` §6](../../DEPLOY.md#6-troubleshooting-index) — symptom row 5 names this failure mode.
- [`docs/DEPLOY.md` §4 Canonical Deploy Flow](../../DEPLOY.md#4-canonical-deploy-flow) — describes where `deploy.sh` writes logs.
- [curate-lambda-layer-rebuild.md](./curate-lambda-layer-rebuild.md) — repeated rebuild attempts are a common reason `.deploy-logs/` bloats.
- [missing-upstream-ssm.md](./missing-upstream-ssm.md) — repeated precondition-failure attempts also bloat `.deploy-logs/`.
