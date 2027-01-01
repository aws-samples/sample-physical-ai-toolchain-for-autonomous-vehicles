# Runbook: set up a new account

This runbook takes an AWS account or region from nothing to a first simulation in NVIDIA AlpaSim. It has every check of
the setup. For the short version, see the [Quick start](../../README.md#quick-start).

## Before you start

- Read the [prerequisites](../../README.md#prerequisites). Request the GPU quotas early, because an approval can take
  days ([gpu-quota-blocked.md](gpu-quota-blocked.md)).
- The role that CDK deploys with (the CDK execution role) and the role of the first Spot launch need the permission
  `iam:CreateServiceLinkedRole`.
- For a data lake and GPUs in different regions, use the values and commands of
  [this example](../multi-region.md#example-data-lake-in-us-east-1-gpu-stages-in-us-east-2-and-us-west-2): its steps 1
  to 7 for steps 3 to 8 here, and its section on lineage and the search runtime for step 9. Add
  `--region <gpu-region>` to each check and launch.
- The deployment bills while it exists ([costs](../cost-model.md#summary)). To remove it, see
  [teardown.md](../teardown.md).

A `pai` command that changes something prints its plan first. To start it, run the `start it:` line of the plan. A
coding agent runs only the checks and the plans, and `python3 tools/bootstrap.py check` in place of
`make prerequisites`.

If you lose your place, run `pai setup` (from step 3 on). It names the next command.

## Steps

1. Check the tools, then install `pai`, the CDK CLI and the git hook. On Windows, use WSL2.

    ```bash
    make prerequisites
    make bootstrap
    ```

    Check: `make bootstrap` prints `Done:`.

2. Put `pai` on the `PATH`. Run this in each new shell, or run `direnv allow` once:

    ```bash
    . .venv/bin/activate
    ```

    Check: `pai --help` prints the commands.

3. Write your AWS profile and region to `.env`, which git ignores. Run `. ./.env` again in each new shell, because
   `aws` and `npx cdk` need it.

    ```bash
    cat > .env <<'EOF'
    export AWS_PROFILE=<profile>
    export AWS_REGION=<region>
    export AWS_DEFAULT_REGION=<region>
    EOF
    . ./.env
    aws sts get-caller-identity
    ```

    Check: the output shows the account of the profile.

4. Choose the settings. Copy the example, which works without a change:

    ```bash
    cp pai.example.toml pai.toml
    ```

    Then set in `pai.toml` what you need ([every setting](../pai-toml-settings-reference.md)):

    | To | Set |
    |---|---|
    | Use an existing VPC or your own buckets | `[network]` or `[storage]`, before the first deploy ([how](../deployment-options.md#use-your-own-network-or-buckets)) |
    | Get alerts by e-mail, and a budget | `alert_email` and a monthly `budget_usd` under `[ops]`, in one region only ([estimate](../cost-model.md#estimate-your-own-cost)) |
    | Deploy into an account that has a Cost Anomaly monitor | `cost_anomaly = false` under `[ops]` |
    | Use anonymisation, the search runtime or Lineage | Their `enabled` setting. They are off in the example |

    Check the account:

    ```bash
    pai preflight
    ```

    Check: no FAIL other than `CDKToolkit`. Step 13 needs a quota of 16 G/VT Spot vCPUs. NVIDIA AlpaGym and the NVIDIA
    Alpamayo drivers need 48.

5. If `pai setup` names the CDK bootstrap of a region, run it for that region. It has no plan:

    ```bash
    npx cdk bootstrap "aws://$(aws sts get-caller-identity --query Account --output text)/<region>"
    ```

6. Deploy everything that is turned on:

    ```bash
    pai infra deploy --all
    ```

    Check: `pai smoke` shows no FAIL, except the EgoBlur files until step 10. If you set `alert_email`, confirm the
    subscription in the e-mail that you get.

7. [Create your tokens](../deploy-and-run.md#2-create-your-tokens): a Hugging Face token with the licences accepted,
   and an NVIDIA NGC API key. Then store both in your own terminal:

    ```bash
    pai secrets set all
    ```

    Check: the output shows `HF licence accepted` for each gated repository. For a `WARN` line, accept that licence.
    Then check again with the same token. This line waits, with no prompt, until you paste the token and press Enter:

    ```bash
    read -rs HF_TOKEN; export HF_TOKEN; pai preflight; unset HF_TOKEN
    ```

8. Fill the cache with the models and images. Do this before your first upload: until it ends, captions are not stored.
   With more than one GPU region, run it once for each with `--region <gpu-region>`.

    ```bash
    pai cache fill
    ```

    Check: `pai cache status --build <id>` shows `SUCCEEDED` for each `started:` line.

9. Deploy again. This applies what you changed in `pai.toml` since step 6. If you turned on `[stages.search-runtime]`,
   it also adds the search runtime, which needs Docker with buildx for `linux/arm64`.

    ```bash
    pai infra deploy --all
    ```

    Check: `pai status` lists the stacks that you turned on.

10. If you turned on anonymisation, [get the EgoBlur Gen2 models](../components.md#set-up-the-models) and put `face.jit`
    and `lp.jit` in one folder. The first command checks them, the second uploads them:

    ```bash
    pai data anonymise-stage --dir <dir>
    pai data anonymise-upload --dir <dir>
    ```

11. Check the whole deployment:

    ```bash
    pai smoke
    pai setup
    ```

    Check: `pai smoke` shows no FAIL, and `pai setup` names no missing step other than the first upload. Then do the
    [checks after deployment](../checks-after-deployment.md).

12. [Activate the cost-allocation tags](../cost-model.md#activate-the-tags) in the payer account.

    Check: `pai infra cost-tags` shows each key as `Active`, except `RunLabel`. Some keys show up to 24 hours after the
    first run.

13. Start the first simulation: AlpaSim with VaVAM, a small driving model for research use only, on one GPU.
    Third-party licences apply, [NVIDIA's dataset terms](../../THIRD_PARTY_LICENSES.md#nvidia-dataset-terms) in
    particular.

    ```bash
    pai launch alpasim
    ```

    Check: the last line of `pai runs watch alpasim/<run-id>` has `exit=0`. If Step Functions is not deployed, the
    launch itself prints `OK:` at its end.

Next, take [an NVIDIA drive](../deploy-and-run.md#5-import-an-nvidia-drive) or
[your own data](../deploy-and-run.md#11-use-your-own-data) through the pipeline.

## If a step fails

| What you see | What to do |
|---|---|
| `pai: command not found` | Step 2 |
| `NoCredentials`, or a deploy to the wrong region | Step 3 |
| A GPU launch stops on a token | Step 7 |
| The clock check of `pai preflight` fails | Turn on network time (NTP) |
| `no text check for the captions` | Step 8 |
| A stack rollback | [stack-deploy-failed.md](stack-deploy-failed.md) |
