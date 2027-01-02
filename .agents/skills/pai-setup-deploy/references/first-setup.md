# First setup: guide a user step by step

For coding agents. Guide the user from a fresh clone to a first simulation, then into the pipeline. Read
[AGENTS.md](../../../../AGENTS.md) first and follow its rules: the user, who is the operator here, runs each command
that installs software, costs money, changes the account or handles a token.

How to guide:

- First ask for the AWS profile, the region (`R` below, for the data lake and the GPUs: one with G6, G6e and G7e
  instances, for example `us-east-1`, `us-east-2`, `us-west-2` or `eu-central-1`), and whether the user has a Hugging
  Face token and an NVIDIA NGC API key ([how to get them](../../../../docs/deploy-and-run.md#2-create-your-tokens)).
- If the user wants the data lake and the GPUs in different regions, follow
  [multi-region.md](../../../../docs/multi-region.md) instead of the steps below: `pai infra deploy` then takes the
  data-lake region as `--region`, and `[global] gpu_regions` names the GPU regions. The first deploy needs `runs` in
  `[stages.lineage]` and `[stages.search-runtime]` off, or the synth refuses it.
- Do one step at a time. Run the reads and the plans yourself, with the real profile and region.
- Give the user one exact command. Say what it does and what it bills (no amount), then wait until they have run it.
- After each step, check the result before you go on. If a step fails, name the cause and give the fix
  ([troubleshooting.md](troubleshooting.md)).
- Never ask for a token in the chat. The user types it into a hidden prompt in their own terminal.

[fresh-account-setup.md](../../../../docs/runbooks/fresh-account-setup.md) has the same steps with every command and its
`Check:` line.

1. **Tools.** Run `python3 tools/bootstrap.py check` and read its FAIL lines. The operator runs
   `make prerequisites`, then `make bootstrap` (uv, `.venv` with the pinned Python, the CLI, the CDK CLI that
   `npx cdk` runs, the git hook). Then run the check again.
2. **PATH.** Until `pai` is on the PATH (`direnv allow` once, or `. .venv/bin/activate`), call `.venv/bin/pai`.
   Check with `pai --help`.
3. **Profile and regions.** The operator writes a git-ignored `.env` with `AWS_PROFILE`, `AWS_REGION` and
   `AWS_DEFAULT_REGION` (also `REGION` and `SRC_REGION` for two regions). No secret goes in it. `pai` reads `.env`.
   `npx cdk` and a raw `aws` call read only the shell: each new shell needs `. ./.env`, or
   `export AWS_PROFILE=<profile> AWS_REGION=R AWS_DEFAULT_REGION=R`. Check with `aws sts get-caller-identity`: the
   account and the role, not `NoCredentials`.
4. **Settings, then check.** Run `pai config init`. Its plan names the file and the settings of the reference setup.
   The operator runs it with `--yes`.
   - `pai.toml` then has the reference setup on (the `key = value` lines). Lineage (Neptune, a standing cost), the
     search runtime and anonymisation are off.
   - Network and buckets: recommend the default, where the sample creates its own VPC and buckets. It needs no setting,
     and the teardown removes them. Ask the user to confirm it, because the choice is fixed at the first deploy. Use
     existing ones only if the user must, for example under a company rule
     ([attach-buckets-regions.md](attach-buckets-regions.md)).
   - Ask which stages the deployment wants. The `## ` note above each setting says what it deploys and costs. Show the
     changed lines, and edit `pai.toml` when the operator agrees: comment out the stages that they do not want (add
     `# `), and uncomment the keys that they want (remove the leading `# `).
   - Run `pai config show` to confirm the values. Then run `pai setup --region R` and `pai preflight --region R`.
   - Report the FAIL and WARN lines and the `next:` commands. If a line says that the region does not offer an instance
     type, stop: help the user choose another region, or the deploy fails.
   - In one region per account, ask for `alert_email` and a monthly `budget_usd` under `[ops]`.
   - If the G quota is 0, start [gpu-quota-blocked.md](../../../../docs/runbooks/gpu-quota-blocked.md) at once: an
     increase can take days. The P quota matters only for larger stages, such as Alpamayo training.
5. **CDK bootstrap.** If `pai setup` names it, the operator runs the `npx cdk bootstrap` line that it prints, in a
   shell with the exports of step 3. Then run `pai setup --region R` again.
6. **First deploy.** Run `pai infra deploy --region R --all` (the plan). Report the stacks, the `note:` lines and any
   refusal.
   - The operator runs the plan's `start it:` line in their own terminal: the deploy takes long.
   - A `WARNING: <stack> has a standing cost` line (Neptune, HyperPod, MLflow App) puts `--allow-standing-cost` into
     that line. Show [cost-model.md](../../../../docs/cost-model.md) first.
   - `--all` deploys every stack in one run, without cdk's approval prompt for each stack's IAM and security group
     changes. If stacks are already deployed, run `pai infra diff --region R` first.
   - With `[stages.search-runtime] enabled = true`, the deploy leaves `PhysicalAiAutoSearchRuntime` out (a `note:`
     line); step 9 adds it.
   - Check with `pai status --region R` and `pai smoke --region R`.
7. **Secrets.** Before the start, the designated Hugging Face account of the organisation accepts every gated licence
   (`HF_GATED` in `stacks/pins.py`) and makes a Read token, and the operator gets an NGC key.
   - Run `pai secrets set all --region R` (the plan: each target with its region, no values). A data lake in another
     region adds `--src-region <data-lake-region>`.
   - The operator runs the plan's `start it:` line in their own terminal. A hidden prompt asks for the HF token, then
     the NGC key; an empty answer skips one.
   - The start checks every target first and prints the HF account and each gated licence that it checked. Then it
     writes the HF secret (`HfToken`, and `LakeHfToken` of `PhysicalAiAutoLakeCacheFill` in the data-lake region),
     and the NGC secret.
   - Check with `pai smoke --region R`, `pai preflight --region R` (the NGC key, the HF token and `LakeHfToken` set)
     and `pai setup --region R` (Tokens and network). Detail: [secrets.md](secrets.md).
   - Only some steps need the NGC key: `pai preflight` names them (the NuRec images come from private ECR).
8. **Cache fill.** Run `pai cache fill --region R` (the plan; add `--src-region` for a data lake in another region).
   It is one billed CodeBuild build for each deployed side, and on the GPU side a Curator, a NuRec and, with
   `[stages.scenario]` on, a scenario build of their own while ECR lacks those images. The operator runs its
   `start it:` line.
   - With the captions on (the default), this step comes before the first upload. The data-lake side
     (`PhysicalAiAutoLakeCacheFill`) puts the word lists of the captions' text guardrail in the data lake and builds
     the caption image. Until it ends, a caption job stores no caption.
   - The GPU side (`[tools.cache-fill] enabled = true`) fills the default set (`default_models` in
     `pins/cache.json`, about 59 GB). It holds `cosmos_embed1_448p`, the model of the search runtime.
   - The NuRec images, which every NuRec step needs, are a longer build. After a NuRec pin moves,
     `pai cache fill --fill nurec --region R` builds them alone.
   - Check with `pai cache status --region R` (the same `--src-region`): `SUCCEEDED` for each side when the builds
     end. For a later fill, use `pai-ops`.
9. **Second deploy.** Run `pai infra deploy --region R --all` again (the plan). With the search runtime on, it adds
   the runtime that step 6 left out (Docker with buildx and `linux/arm64`). It also applies every change since
   step 6. The operator runs its `start it:` line. Check with `pai status --region R`.
10. **Anonymisation models.** With `[stages.anonymise]` on, run `pai data anonymise-stage --dir <dir>`, then the plan
    `pai data anonymise-upload --dir <dir>`; the operator runs its `start it:` line. The models themselves:
    `pai-ingest`.
11. **Check.** Run `pai smoke --region R`, then `pai setup --region R` until no step is missing other than the first
    upload.
12. **Cost tags.** The operator activates the cost-allocation tags in the payer account
    ([Activate the tags](../../../../docs/cost-model.md#activate-the-tags)). Check with `pai infra cost-tags`.
13. **First run.** Offer it: the plan `pai launch alpasim --region R`, and its `start it:` line for the operator. The
    stage's flags and following the run: `pai-launch`.
14. **Next.** Offer [deploy-and-run.md](../../../../docs/deploy-and-run.md), and guide the user through it in the same
    way: first with an NVIDIA drive, or with their own data
    ([step 11](../../../../docs/deploy-and-run.md#11-use-your-own-data)).
