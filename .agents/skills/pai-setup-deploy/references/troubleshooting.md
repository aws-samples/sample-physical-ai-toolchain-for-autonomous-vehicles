# Troubleshooting setup, deploy and teardown

Read this when a setup check, a deploy plan, a deploy or a teardown fails. "Runbook step N" is a step of
[fresh-account-setup.md](../../../../docs/runbooks/fresh-account-setup.md). Each fix with a start is a plan first;
the operator runs its `start it:` line.

## Setup and shell

| Symptom | Cause and fix |
|---|---|
| `pai: command not found` | `.venv` is not on the PATH: `direnv allow`, `. .venv/bin/activate`, or call `.venv/bin/pai` |
| `the CDK CLI is …, not the pinned …` | `pai infra synth\|diff\|deploy\|teardown` run only the pinned CDK CLI of `node_modules/`: the operator runs `make bootstrap` |
| `NoCredentials` or `Unable to locate credentials` from `aws` or `npx cdk` | only `pai` reads `.env`: run `. ./.env`, or export `AWS_PROFILE` and both regions in that shell |
| A deploy lands in another region, or says "no changes" | set both `AWS_REGION` and `AWS_DEFAULT_REGION`; check with `pai status --regions R,R` |
| `<region> does not offer g6…, which PhysicalAiAuto… needs` | the region has no such GPU instances: choose another region before the deploy. For Transfer alone, set `batch_types` as the line says |
| `VcpuLimitExceeded`, or a G quota of 0 (P: only for larger stages) | `pai preflight` (quotas), then [gpu-quota-blocked.md](../../../../docs/runbooks/gpu-quota-blocked.md); an increase can take days |
| `pai preflight`: a clock FAIL (after `PhysicalAiAutoDataLake`) | the run ID allocator refuses a clock that differs from the time of S3: the operator turns on network time (NTP) |
| `pai preflight`: `s3://…/raw/` (or `extracted/`, `runs/ncore/`) `holds objects or older versions` | the data lake has no read deny there: the operator uploads that drive again with `pai data upload` (it goes into the restricted bucket; `pai-ingest`), then deletes every version under that prefix |

## Settings

| Symptom | Cause and fix |
|---|---|
| `pai setup`: `no pai.toml, and cdk.json holds deployment settings` | plan `pai config init`; the operator runs it with `--yes`, then moves the keys that the warning names from `cdk.json` into `pai.toml`. The example also turns stacks on: read `pai config show` and `pai infra diff` before the next deploy |
| `pai.toml: [x] y: unknown setting` or `expected …`, and the synth stops | the line names the key: fix it against `pai.example.toml`; `pai config show` reads the file again |
| A setting seems to have no effect | `pai config show`: a key in `cdk.json` (or a `-c` on the command line) wins over `pai.toml` |
| The deploy plan says `set [stages.<name>] enabled = true in pai.toml` | `pai preflight` (Deployment settings); the operator uncomments or adds that line in `pai.toml` (git-ignored) |
| The synth stops: `[tools.lake-cache-fill] enabled = false` with a caption path | a caption path needs the data-lake fill: keep `[tools.lake-cache-fill] enabled`, or turn off the caption paths that the line names |

## Deploy

| Symptom | Cause and fix |
|---|---|
| The plan warns that a stack (or a setting of it) has a standing cost | its `start it:` line carries `--allow-standing-cost`: hand it over after the operator reads `docs/cost-model.md`; a start without the flag refuses |
| `note: PhysicalAiAutoSearchRuntime waits for …` | the first full deploy left the runtime out: runbook steps 7, 8 (the default fill holds `cosmos_embed1_448p`) and 9 ([deploy.md](deploy.md)) |
| The plan names `docker buildx with linux/arm64` | the runtime builds an arm64 image: Docker with buildx and `linux/arm64` (`docker buildx inspect` lists the platforms) |
| `register probe:` and the deploy fails with exit 1 | S3 accepted an overwrite of the run register: [deploy.md](deploy.md) "The register probe" |
| `PhysicalAiAutoBase` fails on S3 Files mount targets | [s3files-mount-failure.md](../../../../docs/runbooks/s3files-mount-failure.md) |
| A stack rolls back | a plan checks permissions and inputs, and CloudFormation can still fail at deploy time: [stack-deploy-failed.md](../../../../docs/runbooks/stack-deploy-failed.md) |

## Secrets and fills

| Symptom | Cause and fix |
|---|---|
| `pai smoke` FAIL for the EgoBlur model files (`[stages.anonymise] enabled = true`) | a fresh data lake has no models: `pai data anonymise-upload` (runbook step 10, `pai-ingest`) |
| A launch stops on a placeholder token or a licence | runbook step 7, then `pai setup` (Tokens and network) and `pai preflight` with `HF_TOKEN` |
| `pai secrets set hf`: `no LakeHfToken, PhysicalAiAutoLakeCacheFill is not deployed in <region> — skipped` | `HfToken` is still written. Plan `pai infra deploy PhysicalAiAutoLakeCacheFill --region <data-lake-region>`, then plan `pai secrets set hf --overwrite --src-region <data-lake-region>` |
| `pai cache fill` stops: `LakeHfToken … still holds the generated placeholder` | nothing was started: runbook step 7 with `--src-region <data-lake-region>` |
| `pai cache fill --models default,<key>` is refused (`unknown model key(s) ['default']`) | `--models` takes `default`, `all` or keys, not a mix: list the keys (`--models alpamayo1_5,cosmos_reason2_8b,<key>`) |
| `pai launch caption` stops: `no text check for the captions` | the data-lake fill (runbook step 8) has not ended: the fill line that it prints, as a plan (`pai-ops`), then the caption plan again (`pai-launch`) |

## After the deploy and teardown

| Symptom | Cause and fix |
|---|---|
| A standing cost after a trial | the WARN lines of `pai status`, then the teardown, or that stack's destroy as an operator step ([teardown.md](../../../../docs/teardown.md)) |
| Teardown exit 3 | a step failed: run the dry run `pai infra teardown --region R` again, and that step in [teardown.md](../../../../docs/teardown.md) |
