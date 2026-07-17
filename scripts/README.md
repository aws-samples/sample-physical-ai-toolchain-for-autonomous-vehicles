# IDP Scripts

Helper scripts for bootstrapping, deploying, and tearing down the IDP monorepo.

| Script | Purpose |
|--------|---------|
| `setup-credentials.sh` | Bootstraps the SSM parameters required before deploying any module (region, account-id, key-pair-name under `/idp/shared/`; HF token + NGC API key under `/idp/credentials/`). Detailed below. |
| `fetch-lambda-deps.sh` | Installs the curate module's Lambda layer dependencies. Auto-invoked by `deploy.sh` when the layer deps are missing; run standalone with `--force` to rebuild. |
| `teardown.sh` | Full teardown: `cdk destroy` all modules in reverse order, then remove retained S3 buckets, `/idp/*` SSM params, secrets, and orphaned AMIs/snapshots/log groups/key pairs. Flags: `--region`, `--yes`, `--dry-run`, `--keep-credentials`. |

> Module-local scripts (e.g. `modules/curate/scripts/trigger-download.sh`, `modules/alpasim/cdk/assets/scripts/vendor-frontend.sh`) live under their module and are documented in that module's README.

---

## `setup-credentials.sh`

`setup-credentials.sh` bootstraps the five SSM parameters required before deploying any IDP module. It creates three String parameters under `/idp/shared/` (region, account-id, key-pair-name) and two SecureString parameters under `/idp/credentials/` (hf-token, ngc-api-key) in AWS Systems Manager Parameter Store.

## Prerequisites

- **AWS CLI v2** — [install guide](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html)
- **Bash 4+** — macOS ships bash 3; use `brew install bash` if needed
- **AWS CLI credentials** — Configure AWS CLI credentials for the target account and region. See https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-files.html

## Creating an EC2 Key Pair

If you don't already have a key pair in the target region:

```bash
# Replace <region> with your target region (e.g., us-east-2)
aws ec2 create-key-pair --key-name <your-key-pair> --query 'KeyMaterial' --output text \
  --region <region> > ~/.ssh/<your-key-pair>.pem && chmod 600 ~/.ssh/<your-key-pair>.pem
```

## Obtaining Credentials

| Credential | Where to get it |
|------------|----------------|
| HuggingFace token | <https://huggingface.co/settings/tokens> — create a token with `read` scope |
| NGC API key | <https://ngc.nvidia.com/setup/api-key> — generate a new API key |

## Usage Examples

### Dry run (preview commands, no AWS calls)

```bash
./scripts/setup-credentials.sh \
  --dry-run \
  --hf-token "$HF_TOKEN" \
  --ngc-api-key "$NGC_API_KEY" \
  --key-name <your-key-pair> \
  --account-id 123456789012 \
  --region us-east-2
```

### First run (create all parameters)

```bash
./scripts/setup-credentials.sh \
  --hf-token "$HF_TOKEN" \
  --ngc-api-key "$NGC_API_KEY" \
  --key-name <your-key-pair> \
  --account-id 123456789012 \
  --region us-east-2
```

### Update existing parameters

```bash
./scripts/setup-credentials.sh \
  --overwrite \
  --hf-token "$NEW_HF_TOKEN" \
  --ngc-api-key "$NEW_NGC_API_KEY" \
  --key-name <your-key-pair> \
  --account-id 123456789012 \
  --region us-east-2
```

## Linting

Run shellcheck manually (not integrated into CI):

```bash
shellcheck scripts/setup-credentials.sh
```

## Troubleshooting — Exit Codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | Missing required flag or usage error |
| 2 | EC2 key-pair not found in the target region |
| 3 | SSM parameter already exists and `--overwrite` was not passed |
| 4 | AWS CLI error during put-parameter |
