---
name: pai-setup-deploy
description: Set up, deploy and tear down the CDK app with pai - readiness checks, the Hugging Face and NGC tokens, the settings and gates of pai.toml, synth, diff and deploy plans, an existing VPC, own buckets, a second GPU region, teardown with or without the data. Use when the owner asks to set up a fresh account or region, what is missing before a deploy, to store a token, turn a stack or gate on or off, attach to a VPC, bring buckets, deploy or tear down. Not for what is running or billing or why a run failed (pai-inspect), a cache fill on its own (pai-ops), one GPU stage (pai-launch), pin upgrades (pai-pins) or code changes (pai-develop).
---

# pai-setup-deploy

## Purpose

Takes an AWS account or region from nothing to deployed stacks, and back, with `pai` (`pipeline_cli/`). The agent
runs the reads and the plans. The operator runs every start and every secret step in their own terminal.

## When to use

- "Set up this account or region", "what is missing before I can deploy or run X", "did the deploy work".
- Turn a stack or a gate on or off in `pai.toml`, read a template diff, plan a deploy.
- Store the Hugging Face token or the NGC key.
- Attach the stacks to an existing VPC, bring your own buckets, add a second GPU region.
- Tear a region down, with or without its data, and deploy again on the kept data.

## Not for

- What is running or billing, whether a run finished, why a run, job or execution failed: `pai-inspect`.
- A cache fill outside the first setup, MLflow tracking, a lineage rebuild, the dashboard, cost tags: `pai-ops`.
- One GPU stage: `pai-launch`. Chained stages and many clips: `pai-pipeline`.
- Uploads, catalogue records, the anonymisation models: `pai-ingest`. The desktop: `pai-desktop`.
- A pin upgrade: `pai-pins`. A change to this repository's code: `pai-develop`.
- An end-to-end test of a deployed version: `pai-e2e-test`. Unsure which command or skill: the router `pai`.

## Prerequisites

- The checkout with its venv. The operator runs `make prerequisites`, then `make bootstrap`; agents run
  `python3 tools/bootstrap.py check`. Without them: `python3 -m venv .venv && . .venv/bin/activate &&
  pip install -r requirements.txt && pip install -e .` (Python 3.12 or newer), Node.js for `npx cdk`, AWS CLI v2.
- Operator credentials in the shell (a profile or the environment) that can deploy CloudFormation.
- Regions: `--region` is the GPU side, `--src-region` the data lake. `pai infra synth|diff|deploy` differ: there,
  `--region` is the data-lake region, and `[global] gpu_regions` names the GPU regions. Both sides need G6 and G6e
  instances, the GPU side also G7e: `pai setup`, `pai preflight` and the deploy check it. Defaults: `REGION`,
  `AWS_REGION`, `AWS_DEFAULT_REGION`, a git-ignored `.env` (`AWS_PROFILE`, `AWS_REGION`, `AWS_DEFAULT_REGION`, `REGION`,
  `SRC_REGION`), the profile. Set both `AWS_REGION` and `AWS_DEFAULT_REGION`
  ([multi-region.md "Region settings"](../../../docs/multi-region.md#region-settings)).
- The CDK bootstrap, once per account and region: an operator step (First setup, step 5).

## First setup (guided)

Use it when the owner asks to set up, deploy or try the pipeline in a fresh account or region ("I just cloned this, set
it up in us-east-2"), also with no other context.
[docs/runbooks/fresh-account-setup.md](../../../docs/runbooks/fresh-account-setup.md) is the one full sequence, with
each command and its `Check:` line. The steps below use its numbers, and one region `R` for both sides. For a data lake
in another region, follow [multi-region.md](../../../docs/multi-region.md) instead. The agent's notes for each step:
[references/first-setup.md](references/first-setup.md).

How to guide:

- Do one step at a time. First ask for the region `R` and the AWS profile. Recommend one region for both sides.
- Run each read and each plan yourself, with the real region and profile.
- Give the operator one exact command. Say what it does and what it bills, then wait for the answer.
- The operator runs each start, and a long deploy, in their own terminal.
- A secret goes only to the operator's own terminal (a hidden prompt). Never ask for a token in the chat.
- After each step, check the result with a read (`pai setup`, `pai smoke`, `pai status`), then go on.
- If a step fails, name the cause and give the fix ([references/troubleshooting.md](references/troubleshooting.md)).

Steps:

1. Tools: run `python3 tools/bootstrap.py check`; the operator runs `make prerequisites`, then `make bootstrap`.
2. PATH: the operator runs `direnv allow` or `. .venv/bin/activate`; check `pai --help` (until then `.venv/bin/pai`).
3. Profile and regions: the operator writes `.env` and runs `. ./.env`; check `aws sts get-caller-identity`.
4. Settings: plan `pai config init`; the operator starts it. Recommend the default: the sample creates its own VPC and
   buckets. Use existing ones only if the operator must (task 8). Ask which optional parts they need, and for
   `alert_email` and `budget_usd` under `[ops]` (in one region per account). Show the lines, and edit `pai.toml` when
   the operator agrees. Run `pai config show`, `pai setup --region R` and `pai preflight --region R`.
5. CDK bootstrap: if `pai setup` names it, the operator runs the `npx cdk bootstrap` line that it prints.
6. First deploy: plan `pai infra deploy --region R --all`; give the operator its `start it:` line; run `pai smoke`.
7. Secrets: plan `pai secrets set all --region R`; the operator runs its start in their own terminal.
8. Cache fill: plan `pai cache fill --region R` before the first upload while the captions are on; it also builds
   the Curator and NuRec images and, with `[stages.scenario]` on, the scenario image while ECR lacks them.
9. Second deploy: plan `pai infra deploy --region R --all` again; it adds the search runtime if it is on.
10. Anonymisation models, with `[stages.anonymise]` on: run `pai data anonymise-stage --dir <dir>`, then plan
    `pai data anonymise-upload --dir <dir>`.
11. Check: `pai smoke` and `pai setup` until no step is missing other than the first upload.
12. Cost tags: `pai infra cost-tags`; the operator activates them in the payer account.
13. First run: plan `pai launch alpasim --region R`.
14. Next: offer [deploy-and-run.md](../../../docs/deploy-and-run.md), and guide the user through it in the same way.

## Tasks

`pai commands` lists every command with its kind; `pai <cmd> --help` gives its flags. The reads (the checks,
`pai infra synth|diff|network-context|gpu-bucket-context`), `pai config show` and every plan are the agent's.

1. **Where things stand: `pai setup`.** It prints each feature in setup order, done or not. A missing feature is
   followed by `next:` / `then:` commands, and a feature that waits says `needs <feature> first`. Run it again after
   each step. Exit codes of `pai setup`, `pai preflight` and `pai smoke`: 0 no FAIL, 4 a FAIL, 10 all skipped, 2 a
   precondition missing.
2. **Readiness: `pai preflight`.** It checks the tools, the credentials, the CDK bootstrap, the GPU quotas, the
   secrets (present or not, never the values), the attached VPC and the "Deployment settings (pai.toml)" section.
   After `PhysicalAiAutoBase`, it also checks egress and the tokens from the GPU subnets. The licence checks need the
   token in the environment: the operator runs `read -rs HF_TOKEN; export HF_TOKEN; pai preflight; unset HF_TOKEN`
   on one line in their own terminal. A G or P quota of 0, the clock and the lake versions:
   [references/troubleshooting.md](references/troubleshooting.md).
3. **Settings and gates: `pai config show`.** Every gate and key goes in the git-ignored `pai.toml`, in its section
   (`enabled = true` under `[stages.search]`). `pai config show` prints each value and where it comes from. A
   deploy with no STACK takes the default set and the gates of `pai.toml`
   ([Deploy](../../../docs/deploy-and-run.md#3-deploy)). The gates that change a deployed stack,
   the standing costs, `guard_min`, the log retention and the schedule:
   [references/settings-and-gates.md](references/settings-and-gates.md).
4. **Preview: `pai infra synth [STACK]...`, `pai infra diff [STACK]...`.** The synth writes `cdk.out/`; the diff reads
   the deployed stacks. Report the IAM, security group, network and replacement lines.
5. **Deploy plan: `pai infra deploy [STACK]... [--deps] [--allow-standing-cost]`.** It prints the checks of
   `bin/deploy.sh` and the exact `cdk deploy` line, and deploys nothing. Exit 1 is a refusal, with its reason.
   - A `WARNING: <stack> has a standing cost` line (Neptune, HyperPod, MLflow App, the scheduled Outer loop) puts
     `--allow-standing-cost` into the `start it:` line. Show [cost-model.md](../../../docs/cost-model.md) first.
   - `--all` deploys every stack without cdk's approval prompt for IAM and security group changes. If stacks are
     already deployed, run `pai infra diff` first.
   - Give the operator the plan's `start it:` line, then run `pai smoke`.
   - The refusals, the search-runtime order and the register probe: [references/deploy.md](references/deploy.md).
6. **Secrets plan: `pai secrets set [all|hf|ngc] [--regions R,R] [--src-region R]`**, before any GPU launch
   or cache fill. The plan lists each target with its region and whether it holds a value; it reads no value. The
   HF token goes to `HfToken` in each region of `--regions`, and to `LakeHfToken` of `PhysicalAiAutoLakeCacheFill` in
   the data-lake region. The operator runs the start in their own terminal: a hidden prompt, or stdin with one value
   per line. Then the licence check of task 2. Exit codes, `--overwrite`, the KMS keys and `secrets_key`:
   [references/secrets.md](references/secrets.md).
7. **Check: `pai smoke`, `pai status [--regions R,R]`.** `pai smoke` shows a stack that is not deployed as SKIP, but
   a missing `PhysicalAiAutoLakeCacheFill` while a caption path is deployed is a FAIL. `pai status` lists the stacks,
   running instances, Batch jobs, running cache-fill builds and NAT gateways; standing costs show as WARN. Diagnosis
   after the deploy: `pai-inspect`.
8. **An existing VPC, your own buckets, a second GPU region.** Decide them before the first deploy.
   `pai infra network-context --vpc-id <vpc-id> --subnets <subnet-a>,<subnet-b>` prints the `[network]` lines of
   `pai.toml`; your own buckets are `[storage]` keys that `pai preflight` checks; `pai infra gpu-bucket-context`
   prints the lines of the artifacts bucket and its KMS key for the data-lake side:
   [references/attach-buckets-regions.md](references/attach-buckets-regions.md).
9. **Teardown: `pai infra teardown --region R [--keep-data]`.**
    1. Run `pai status --regions R`. Say that the teardown, also with `--keep-data`, ends every desktop and
       deletes the MLflow App, the search index, the stored tokens, the image caches and the logs of the removed
       stacks. Copy what to keep of the operator's own data first (Confidentiality below):
       results stay in the artifacts bucket of the region that ran them, and the teardown copies nothing.
    2. Run the dry run (read-only calls). It lists every stop and delete, and the retained buckets, KMS keys, log
       groups and desktop AMIs. It stops the cache-fill builds of both sides and destroys
       `PhysicalAiAutoLakeCacheFill` (with `LakeHfToken`) before `PhysicalAiAutoIngest`.
    3. Give the operator the plan's `start it:` line, with the same flags, for their own terminal. Without
       `--keep-data`, it deletes every drive and result, and asks them to type a sentence with the account, the region
       and the date. With it, it asks for the region name. Never type the confirmation or add
       `--confirm-region`. Run it once per region; `CDKToolkit` stays. Order and manual steps:
       [teardown.md](../../../docs/teardown.md).
    4. To deploy again on the kept data: `--keep-data` keeps `PhysicalAiAutoDataLake` and `PhysicalAiAutoArtifacts`,
       so the plan `pai infra deploy --region R --all` makes the other stacks again on them. Then store the secrets
       again and run `pai cache fill`.

## Skill rules

- `pai infra teardown` and `pai secrets set` stay the operator's in every guard mode.
- `pai config init --yes` writes the local `pai.toml`: the operator runs it. It never writes over a `pai.toml` and
  never edits `cdk.json`.
- A prompt (the hidden secret prompt, the teardown's confirmation) goes to the operator's
  own terminal. No secret goes in `.env` or in a file name.
- No `pai` command covers `npx cdk bootstrap`, a single `cdk destroy` or the S3 Tables integration. They are operator
  steps in the runbook and in [optional-parts.md](../../../docs/optional-parts.md).

## References

- Read [references/first-setup.md](references/first-setup.md) when you guide a first setup.
- Read [references/settings-and-gates.md](references/settings-and-gates.md) when you change a gate or key.
- Read [references/deploy.md](references/deploy.md) when a deploy plan refuses or names the search runtime.
- Read [references/secrets.md](references/secrets.md) when you plan `pai secrets set` or it fails.
- Read [references/attach-buckets-regions.md](references/attach-buckets-regions.md) when you attach a VPC, bring
  buckets or add a GPU region.
- Read [references/troubleshooting.md](references/troubleshooting.md) when a check, deploy or teardown fails.
- Read [references/upstream-nvidia-skills.md](references/upstream-nvidia-skills.md) when the owner asks about
  NVIDIA's own tools.

## Shared rules

Every skill of this repository ends with these rules, the same text in each. AGENTS.md has the full rules and binds
every agent.

- **Billing.** Never type `--yes`. Run the plan and give the operator its `start it:` line to run: as `! <line>` in
  Claude Code, else in their own terminal. Run the plan's line alone, as printed, in Claude Code guard mode `ask` or
  `auto`, or in Codex guard mode `auto`. Hand a denied start to the operator. Never reach the same result another
  way (`bin/*.sh`, `cdk deploy`, AWS CLI writes), and never retry a denied call another way. Never remove a billing
  guard (`shutdown -h +N`, timeouts).
- **Hand-offs.** Hand over the exact command with the real IDs: resolve them with the read commands and check the
  command with its plan. Never hand over a placeholder (`<run-id>`, `…`, "your run"). Ask for a value that only the
  operator knows (a vehicle's box, their profile); never guess it. Report a failed check with the command that fixes
  it.
- **Secrets.** Never run a secret command or read a secret value. Secrets travel on stdin or in the environment,
  never in argv, a log or the chat.
- **Network.** No public IP and no inbound rule from outside the VPC; people get in through SSM.
- **Confidentiality.** Outputs derived from PhysicalAI-AV stay in the account's private buckets and on the desktop.
  Never copy them to a local folder, another bucket or account, the chat or a tracked file.
- **Licences.** Follow AGENTS.md "Licences": the Cosmos guardrails stay on, no weights in this repository or an image of
  its own, and no NVIDIA image leaves the account (never shared, pushed to another registry or made public).
