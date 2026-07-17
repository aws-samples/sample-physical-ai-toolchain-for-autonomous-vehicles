# Runbook — Rebuild curate Lambda Enrichment Layer

One-sentence summary: resolves `idp-curate-enrichment` synth or deploy failures caused by a stale or missing Lambda layer under `modules/curate/cdk/lambdas/enrichment_layer/`; applies to `curate` only.

## Symptom

`./deploy.sh deploy curate` or `cdk deploy idp-curate-enrichment` fails during asset bundling or synth with one of:

```
Cannot find asset at ...lambdas/enrichment_layer/python
```

```
Error: no such file or directory, lstat '.../lambdas/enrichment_layer/python'
```

Or the layer packages up but the Lambda fails at cold start with:

```
Runtime.ImportModuleError: Unable to import module ...: No module named '<pkg>'
```

where `<pkg>` is a dependency expected from the layer (e.g. `opensearchpy`, `requests_aws4auth`).

## Scope

Covers: rebuilding the `manylinux2014_aarch64` Python 3.12 Lambda layer that the curate enrichment stack packages into `/opt/python`.

Out of scope:

- Curate AOSS collection provisioning / index creation — see [`modules/curate/README.md`](../../../modules/curate/README.md) AOSS section.
- Bedrock model access / throttling — curate Known Limits.
- Any other module's Lambda layers — this runbook is curate-specific.

## Pre-checks

1. You are at repo root:

    ```bash
    test -f deploy.sh && test -d modules/curate/cdk/lambdas/enrichment_layer
    ```

    Expected outcome: exit 0.

2. The `python/` subdir is missing, empty, or older than `requirements.txt`:

    ```bash
    ls -la modules/curate/cdk/lambdas/enrichment_layer/python 2>&1 | head -5
    ```

    Expected outcome: `No such file or directory` OR a `python/` dir with timestamp older than `modules/curate/cdk/lambdas/enrichment_layer/requirements.txt`.

3. Python 3.12 is available locally (the layer targets CPython 3.12):

    ```bash
    python3.12 --version
    ```

    Expected outcome: `Python 3.12.x`.

4. Recent failed stack state (only if a deploy was attempted):

    ```bash
    aws cloudformation describe-stacks --stack-name idp-curate-enrichment --region us-east-2 \
      --query 'Stacks[0].StackStatus' --output text 2>/dev/null
    ```

    Expected outcome: `ROLLBACK_COMPLETE`, `CREATE_FAILED`, `UPDATE_ROLLBACK_COMPLETE`, or `does not exist`.

## Steps

1. **Change to the layer directory.** Intent: `pip install` must target `python/` relative to the layer root so the layer ZIP matches the Lambda layer convention `/opt/python`.

    ```bash
    cd modules/curate/cdk/lambdas/enrichment_layer
    ```

    Expected outcome: `pwd` ends with `lambdas/enrichment_layer`; `requirements.txt` present.

2. **Remove any stale `python/` tree.** Intent: force a clean build; mixed versions from an older install cause runtime import errors.

    ```bash
    rm -rf python/
    ```

    Expected outcome: directory gone; `ls python 2>&1` reports not-found.

3. **Reinstall dependencies targeting `manylinux2014_aarch64` / Python 3.12.** Intent: Lambda layer must be binary-compatible with the Graviton (arm64) Lambda runtime; downloading `x86_64` wheels causes `Runtime.ImportModuleError` at cold start.

    ```bash
    pip install -r requirements.txt -t python/ \
      --platform manylinux2014_aarch64 \
      --only-binary=:all: \
      --python-version 3.12
    ```

    Expected outcome: `Successfully installed ...` with no `Ignoring ... incompatible` lines for required packages.

4. **Verify the layer tree is non-empty and contains at least one expected package.** Intent: catch silent failures before CDK.

    ```bash
    test -d python && find python -maxdepth 2 -name '*.dist-info' | head -3
    ```

    Expected outcome: at least one `*.dist-info` directory printed.

5. **Return to repo root and redeploy curate.** Intent: resume the original deploy.

    ```bash
    cd -
    ./deploy.sh deploy curate
    ```

    Expected outcome: `idp-curate-enrichment` reaches `CREATE_COMPLETE` / `UPDATE_COMPLETE`; log tee'd to `.deploy-logs/<UTC>/curate.log`.

## Rollback

Not applicable — rebuilding the layer only adds or refreshes files under `modules/curate/cdk/lambdas/enrichment_layer/python/`, which is gitignored build output. If the rebuilt layer breaks a previously-working deploy (unlikely), revert the change by `git log -- modules/curate/cdk/lambdas/enrichment_layer/requirements.txt` to the prior pinned versions and repeat steps 2–5.

## Verification

Smoke primitives are defined in `tests/smoke/` (curate is the exemplar module; smoke dispatched via the existing curate wrapper in `tests/smoke/modules/curate.sh`):

```bash
./deploy.sh smoke curate
```

Exit 0 confirms the enrichment stack is healthy and its Lambdas can cold-start against the rebuilt layer. See [`modules/curate/README.md`](../../../modules/curate/README.md) for the authoritative smoke contract.

## Getting Help

If this runbook doesn't resolve the issue, open a GitHub issue with the failing
command, the relevant `.deploy-logs/<UTC>/<module>.log` excerpt, and the output
of the Pre-checks above.

## Related

- [`docs/DEPLOY.md` §6](../../DEPLOY.md#6-troubleshooting-index) — symptom row 3 names this failure.
- [`modules/curate/README.md`](../../../modules/curate/README.md) — canonical deploy command + layer-build prerequisite.
- [missing-upstream-ssm.md](./missing-upstream-ssm.md) — if the failure surfaces *before* bundling (downstream module missing `/idp/curate/aoss-*`).
- [deploy-logs-stale.md](./deploy-logs-stale.md) — if `.deploy-logs/` has grown unreadable from repeat rebuild attempts.
