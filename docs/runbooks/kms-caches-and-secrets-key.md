# Runbook: switch the secrets key on or off

This runbook changes the KMS key that encrypts your NGC API key and Hugging Face token in AWS Secrets Manager. It also
fixes a deploy or a run that stops because of this key.

The setting is `secrets_key` under `[global]` in `pai.toml`: <!-- pragma: allowlist secret  a setting name -->

| Value | Key | Cost |
|---|---|---|
| `true` (default) | A customer-managed key | About $1 a month in each GPU region, and one more key for the token of the data-lake cache fill |
| `false` | The AWS managed key `aws/secretsmanager` | No monthly fee |

## Symptom

- `pai infra deploy` stops with `ERROR: nothing was deployed (docs/runbooks/kms-caches-and-secrets-key.md)`.
- A runner stops with `AccessDeniedException` on `GetSecretValue`.

## Cause

The stacks that read the secrets get access to the key only when they are deployed themselves. So the deploy refuses to
switch the key on for `PhysicalAiAutoBase` alone.

## Steps

1. Choose the setting. To switch the key on, delete the `secrets_key = false` line under `[global]`. To switch it off,
   add that line. The deploy then schedules the key for deletion after 30 days. See what would change:

    ```bash
    pai infra diff PhysicalAiAutoBase --region <data-lake-region>
    ```

2. When `pai status` shows no active run, deploy all stacks together:

    ```bash
    pai infra deploy --region <data-lake-region> --all
    ```

3. Check each GPU region:

    ```bash
    pai smoke --region <gpu-region>
    pai preflight --region <gpu-region> --src-region <data-lake-region>
    ```

    Check: preflight shows `set after deploy` for each secret, and a short run logs no `AccessDeniedException`.

4. If a run still stops with `AccessDeniedException`, deploy its stack again. If a secret has the wrong value, replace
   it in your own terminal:

    ```bash
    pai secrets set all --region <gpu-region> --src-region <data-lake-region> --overwrite
    ```

## Prevention

Change the key only through `pai.toml`.
