# Secrets: targets, exit codes and KMS keys

Read this when you plan `pai secrets set`, when it exits with an error, or when the operator switches the KMS key of
the secrets.

## Targets

`pai secrets set [all|hf|ngc] [--regions R,R] [--src-region R]`:

- `all` is the HF token, then the NGC key; `hf`, `ngc`.
- The plan lists each target with its region and whether it already holds a value. It asks nothing and reads no
  value.
- The HF token goes to `HfToken` in each region of `--regions`, and to `LakeHfToken` of
  `PhysicalAiAutoLakeCacheFill` in the data-lake region (`--src-region`). In one region, that region holds both. A
  data-lake region without that stack is skipped with one line, and `HfToken` is still written.
- The HF token is the Read token of the organisation's designated account, with every gated repository of
  `HF_GATED` (`stacks/pins.py`) accepted.
- `--skip-hf-check` skips the Hugging Face token and licence check.

## The start

- The operator stores the values in their own terminal: the plan's `start it:` line, with a hidden prompt, or stdin
  with one value per line (an empty line skips that value). A value never comes from an option, the environment or a
  file name.
- Every target is checked before the first write.
- Exit codes: 3 a value is already set (`--overwrite` replaces it), 2 the HF token was refused, 4 an AWS error (also
  a failed read of the data-lake secret's contract key, before any write).
- Then check the licences with the same token: the operator runs
  `read -rs HF_TOKEN; export HF_TOKEN; pai preflight; unset HF_TOKEN` on one line in their own terminal.

## KMS keys

- The secrets use the KMS key `SecretsKey` of `PhysicalAiAutoBase`, and `LakeHfToken` the key `LakeSecretsKey` of its
  own stack (`[global] secrets_key = false`: the AWS managed key).
- The operator's credentials need `kms:GenerateDataKey` and `kms:Decrypt` on them; an administrator has them.
- A switch of `secrets_key` has an order that the deploy plan checks: on, `--all`; off, `PhysicalAiAutoGpuBatch`
  first ([kms-caches-and-secrets-key.md](../../../../docs/runbooks/kms-caches-and-secrets-key.md)).
