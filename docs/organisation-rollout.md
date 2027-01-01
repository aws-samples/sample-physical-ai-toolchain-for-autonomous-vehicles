# Organisation rollout checklist

This checklist is for an organisation that wants to use the sample with a team, in production, for a vehicle or
commercially. The sample itself serves one operator in one AWS account, so the organisation adds the items below. The
list is not complete, and it is not legal advice.

The word in brackets says what is needed: **Confirm** that your use is allowed or correct, **Decide** and record the
decision, or **Implement** a change.

Do these first:

1. [Independent review](#security-hardening)
2. [Licences and NVIDIA dataset agreements](#licences-and-legal)
3. [Register of NVIDIA copies](#data-handling)
4. [Users and roles](#identity-and-access)
5. [Account model, audit trail and deploy pipeline](#security-hardening)
6. [Spend limits](#cost-and-operations)

## Licences and legal

Have your legal team confirm each item before its first use ([licence notes][notes]). The last four items are changes
that you make.

- **Every third-party artefact against the intended use** (Confirm). Confirm each row of
  [THIRD_PARTY_LICENSES.md][tpl] and each `pai data import` dataset, commercial use included. Each operator accepts
  each dataset licence.
- **NVIDIA PhysicalAI-AV and NVIDIA Omniverse NuRec dataset agreements** (Confirm). Confirm your use against clauses 1,
  2 and 4.6 ([§2][tpl2]).
- **One Hugging Face account for every operator** (Confirm). Confirm that one acceptance of the gated terms covers each
  operator. If it does not, give each operator their own account and Read token.
- **Results derived from PhysicalAI-AV, and NVIDIA Cosmos outputs** (Confirm). Confirm that you can do each of these
  with them:
  - publish them, or a gate threshold from them
  - train on them, and keep checkpoints and Flywheel records
  - log them to MLflow (`[tools.tracking] results = true`, [tracking][tracking]).
- **NVIDIA Alpamayo** (Confirm). Confirm your use of each Alpamayo model, and whether an export trained on
  PhysicalAI-AV can go to a device ([export][export]).
- **NVIDIA files that the sample copies** (Confirm). Confirm the TensorRT, CUDA and CuTe DSL files in `runtime/`, the
  caption image and the `.deb` files in `cache/apt/` ([§1, §4][tpl]). To work without the `.deb` copy, set
  `[tools.cache] read_only = true` and delete `cache/apt/`.
- **NGC containers, CUDA images, Isaac Sim and DCGM** (Decide). Decide which NGC account accepts the terms. Confirm the
  DCGM terms before anyone sets `ALPASIM_DCGM_EXPORTER=1`.
- **Research and evaluation licences** (Confirm). The default NVIDIA AlpaSim driver, VaVAM-B, has a research-only
  licence. Confirm that it allows your runs, or pass another `--driver`. The driver `a2e_robotics_1cam` is
  non-commercial too. Confirm `--traffic catk` and AlpaJudge for use beyond evaluation.
- **Other models and tools** (Confirm). Confirm the ones that you use ([§2][tpl2]):
  - the Cosmos Curator and Asset Harvester weights
  - V-JEPA 2.1, SegFormer and CWIP, before the quality checks that use them
  - EgoBlur Gen2, with `anonymise`
  - Cosmos Dataset Search, with CDS on the desktop
  - your CenterPoint checkpoints. Load checkpoints only from a source that you trust.
- **Guardrails** (Confirm). Confirm that the `--renderer omnidreams` proxy with Cosmos Guardrail
  (`nvidia/Cosmos-Guardrail1`) meets OML 2.1, and that the text checks and face blur of Cosmos 3 meet your
  content-safety policy.
- **Copyleft components** (Confirm). Confirm MongoDB (SSPL-1.0), SharedArray (GPL-2.0), easydict (LGPL-3.0), Redis after
  7.2, the FFmpeg builds of the ingest jobs and the EUPL-1.2 controller of esmini ([§3, §4][tpl]).
- **GPL-3.0 and CUDA terms of the `--renderer sim-auto` and Alpamayo environments** (Confirm). Confirm them before you
  put such an environment into an image or ship it ([§3][tpl]).
- **Supplier HD maps** (Confirm). Confirm the use of the map that `pai map georef` crops, in `datasets/` and in
  simulation.
- **Cosmos attribution and notices** (Implement). When you distribute a model, add "Built on NVIDIA Cosmos" (OML 3.2),
  the agreement, a Notice file (OML 3.1) and the OpenMDW notices. Keep the guardrails on.
- **AlpaSim images with DCGM** (Implement). After a build with `--dcgm-exporter`, delete the `alpasim-base` tag of that
  commit without `-nodcgm`, and every image of `alpasim-buildcache`.
- **Git history before you publish a fork** (Implement). Scan it for account IDs, `cdk.context.json` and results derived
  from PhysicalAI-AV.
- **Safety case and standards work** (Implement). Before a result supports a vehicle or safety claim, do the safety case
  and the ISO 26262, ISO 21448 and ISO/PAS 8800 work.

## Data handling

Outputs made from NVIDIA PhysicalAI-AV data, NVIDIA scenes included, are NVIDIA Confidential Information. Keep them
in the artifacts bucket and on the desktop ([licence notes][notes]).

- **Register and destruction of NVIDIA dataset copies** (Implement). The sample keeps no register and does not expire
  `runs/`.
  - Register every copy of PhysicalAI-AV, NuRec and NVIDIA OmniDreams scene data and its outputs.
  - Destroy all copies, noncurrent versions included, twelve months after the first download or on notice from NVIDIA.
  - Keep the caption, scenario and NuRec images in their account and region.

  Copies can be in these places:
  - in the buckets: `cache/`, `runs/`, `ncore/`, `datasets/`, `checkpoints/`, `models/`, and
    `clips/source=physicalai-av/` with its search vectors
  - on desktops: their AMIs, volumes, CDS index and CVAT data
  - on AlpaSim instances, in `build/` on operator computers, and in the MLflow App.
- **Confidential copies on operator computers** (Decide). Decide whether copies may stay in the `build/` folder.
  `pai launch alpasim-batch`, the Flywheel gate and verdict, and `pai runs compare` write them there.
- **Lawful basis, DPIA and cross-border copies of your drives** (Confirm). Confirm both for fleet recording and for
  copies outside the recording region (`clips/` in a GPU region, `[storage.replica]`). Deploy `PhysicalAiAutoIngest` in
  the region of the fleet.
- **Retention** (Decide). By default, originals never expire. Decide with your legal team how long to keep them, and set
  it in `pai.toml`:

  | Data | Deleted after | Setting |
  |---|---|---|
  | `raw/`, `extracted/`, `ncore/` and the `pai-pii=unredacted` copies | never, until you set it | `[storage.lifecycle] raw_retention_days` |
  | `clips/` in the artifacts bucket (the copies on the GPU side) | 90 days | `[storage.lifecycle] artifacts_clips_days` |
  | Old (noncurrent) versions | 90 days. 30 in the restricted bucket, 1 for `checkpoints/` | the `…_noncurrent_days` settings of `[storage.lifecycle]` |
  | S3 access logs | 90 days | `[storage.lifecycle] access_log_days` |
  | VPC flow logs | 90 days | `[global] audit_log_retention_days` |
  | Other logs | 30 days | `[global] log_retention_days` |

  A stack destroy deletes its log groups. Failed runs, resume state and the NVIDIA AlpaGym and bench sets stay, and
  bill, until you delete them.
- **Who may erase a drive, and what an erase leaves** (Decide). `pai data erase` cannot be undone. Decide who holds its
  credentials and who reviews its plan digest. An erase leaves copies in another GPU region, the desktop, search
  documents and MLflow runs (`pai data erase-verify` lists them), your own stores and models that saw the drive.
- **Restoring a very large drive** (Implement). `pai data restore` refuses a drive of more than 50,000 payload
  objects, and `pai data find` reads up to 50,000 status records for each stage. Above that, use S3 Batch Operations
  and Athena. Test an archive-tier restore on one object first.
- **Policies of the buckets that you bring** (Confirm). The stacks put no policy on a `[storage]` bucket. The owner of
  the bucket turns on versioning and adds the read denies that `pai preflight` prints.
- **Uploads without a source record** (Confirm). Such a source gets opaque drive IDs, the local file names, the date
  only and the data-lake region. Confirm the policy of each source with the data protection officer, and import its
  record with `pai data catalog import`. To keep file names out of S3 keys, set `neutral_names: true` in the record.
- **VIN-like text in records** (Confirm). The sample refuses an ID with a text that looks like a vehicle identification
  number. In other text, `pai data catalog import` and `pai data upload` warn and write the record. To refuse it, treat
  these warnings as errors in your tooling.
- **`pai-pii` tags** (Implement). The expiry of `unredacted` copies and the replication rules skip objects without a
  tag, so check `pai data pii-report` for them. Limit `PutObjectTagging` and `PutObjectVersionTagging` to the writer
  roles. With `[storage] pii_strict_reads = true`, compute roles read only `redacted` and `none` clips.
- **Who may query the catalogue in Athena** (Decide). Any principal with Athena, Glue and `catalog/` reads can query
  the workgroup `pai-auto`.
- **Rules for desktop users** (Implement). Train the users:
  - use a single-user computer, and lock its screen
  - never use `--dcv-auth none`, and set `--dcv-token-ttl-min` from your session policy
  - close port forwards after use.
- **Kiro CLI and public map tiles on desktops** (Decide).
  - Kiro CLI sends files outside the account. If you allow it, require an IAM Identity Center profile with content
    collection opted out.
  - To block public map tiles, add `/etc/hosts` entries and a Firefox `WebsiteFilter` policy for the OpenStreetMap, Esri
    and Mapbox tile hosts ([desktop.md](desktop.md#map-tiles)).
- **Requirement IDs** (Confirm). Confirm that `--requirement` IDs are not confidential.
- **Bedrock and external labelling** (Confirm). Confirm what `pai labels export` may send out and, with
  `[stages.search] tags = true`, the regions of the inference profile.

### Data handling with `anonymise` or `recordings`

- **Rigs, sensors and calibration** (Confirm). Confirm these with the supplier: the rig file of each drive
  (`rig_sha256`, or `catalog_rig: true`), the time sync of each sensor, and the calibration of each camera and lidar.
- **Reads of unblurred video** (Implement). With `anonymise` on, check that `SplitJobRole` gets `AccessDenied` on
  `extracted/*/cameras/*.mp4`. With `recordings` also on, check the same for `NcoreJobRole`.
- **Blur scope and recall** (Decide). The blur destroys driver-monitoring video. Set the target recall, and from it the
  thresholds, dilation and tiling.
- **Drives ingested before anonymisation** (Implement). Their clips stay unblurred. For each one:
  1. Upload it again with `pai data upload <path> --drive <second-drive-id>`, and check its clips.
  2. Then erase the first with `pai data erase <first-drive-id>`, which cannot be undone.

## Identity and access

- **Authorised users and the secure network** (Implement). Define them, as clause 2 of the dataset licence and the
  Isaac Sim licence require. Grant the artifacts bucket, `cache/`, ECR and the private desktop AMIs only to them.
- **Least-privilege operator roles** (Implement). Make separate roles to deploy, to run and to read results:

  | Permission | Only for |
  |---|---|
  | `ssm:StartSession`, `ec2-instance-connect:SendSSHPublicKey` (with `ec2:osuser=ubuntu`), the desktop secrets | The people who connect to a desktop |
  | `states:StartExecution`, `batch:SubmitJob`, `codebuild:StartBuild`, `bedrock-agentcore:InvokeAgentRuntime` | The principals that start that work |
  | `lambda:InvokeFunction` | Named functions |
  | `ssm:PutParameter` on the contract paths | The deployer, except `/pai-auto/desktop/ami-id` and the desktop secrets |

  The input of a stage's state machine takes free-form keys. Check them before a second operator gets
  `states:StartExecution`.
- **Desktops for several people** (Implement). One desktop role serves all desktops. Give each operator a role, or use
  the [Virtual Engineering Workbench](../README.md#related-projects), and keep `[tools.desktop] trigger = true` off.
  Roles do not separate the `pai desktop` commands:
  - `pai desktop stop` ends every running desktop of the region, and a non-persistent one loses its disk.
  - `pai desktop terminate` without `--iid` deletes every persistent desktop.
- **Customer-managed keys for operator-only secrets** (Implement). Use them for the desktop secrets and the Neptune
  cluster. Limit the Hugging Face secret to its reader roles and named operators.
- **Split the shared GPU runner roles** (Implement). Give the `transfer`, NuRec, Curate and Autolabel runners, each
  HyperPod workload and each Slurm user their own role. Remove the tag-conditioned `ec2:TerminateInstances` from the
  Search and Lineage runner roles.
- **Who may create IAM roles** (Implement). The bucket policies exempt the ingest roles by name. Allow
  `iam:CreateRole` and `iam:UpdateAssumeRolePolicy` on `pai-auto-*` only to the deployer.
- **Who can read unblurred originals** (Decide). Name the principals in `raw_readers` of `[storage]`.
  `[storage] data_lake_read = true` lets every desktop user read your `clips/`.
- **No personal data in names** (Implement). Keep names of people and plate numbers out of S3 keys and tag values.
  Deny version listing to every data-lake role.
- **Flywheel approvers and separation of duties** (Decide). Decide who may run `pai flywheel registry approve|reject`
  and `pai flywheel review`, whether a maker may approve their own candidate, and who may train on an export.
- **MLflow access of the runtime roles** (Implement). Check with `aws iam simulate-principal-policy` that no runtime
  role can call `sagemaker:CallMlflowAppApi`. Never widen `TrackingAppRole`. If the App needs more, stop the rollout.

## Security hardening

- **Independent security, licence and legal review** (Confirm). Have these teams sign off before production use.
- **Shared or single-tenant accounts** (Decide). In a shared account, narrow `ssm:GetParameter` for each role, and give
  the NuRec and AlpaSim jobs separate compute environments.
- **Deploy from a controlled pipeline** (Implement). Use a reviewed pipeline, with the organisation's `pai.toml` and
  pinned Node.js and CDK CLI versions. Let the pipeline call `pai`, because its checks do not run in `npx cdk deploy`,
  `aws s3 cp` or a direct `StartExecution`.
- **Checks after deployment** (Implement). Do the [checks after deployment](checks-after-deployment.md) before you use
  real data.
- **Audit trail and alerting** (Implement). The sample has no trail and no detection rule. Record management and S3
  data events with log file validation, and alert on IAM, KMS key, trail and log group changes.
- **Read-only shared cache** (Implement). Set `[tools.cache-fill] enabled = true` and `[tools.cache] read_only = true`,
  and deploy every stack. Then run `pai cache fill` in each GPU region
  ([existing deployments](runbooks/cache-read-only-switch.md)).
- **Hosts and listeners** (Implement). Set IMDS hop limit 1 on the AlpaSim launch template. Put a proxy that checks Host
  and Origin in front of desktop web apps. Require `--driver-weights-sha256` and `--driver-data-sha256` for pickled
  driver files.
- **Hash-locked dependencies and pinned tools** (Implement). Add `--require-hashes` constraints where missing. Pin the
  AMI IDs, which resolve to the latest DLAMI at each deploy
  ([known vulnerabilities](pinned-dependencies.md#known-vulnerabilities)).
- **Code owners and the guard-files check** (Implement). Name your team in `.github/CODEOWNERS`, require code-owner
  review, and make `guard-files` a required status check.
- **Managed settings for the guard modes** (Implement). Do this before operators use a coding agent with
  `PAI_AGENT_GUARD=ask` or `auto` ([agent autonomy](design/agent-autonomy.md#d6-full-autonomy-auto-and-the-profile)).
  Keep the guard hook on:
  - for Claude Code, with managed settings
  - for Codex, under `[hooks]` with `[features].hooks = true` in its `requirements.toml`.

  With `auto`, also keep the interpreter and `.venv` of the CLI read-only for the agent, and cap starts and job-hours
  across sessions.
- **Endpoint policies and deploy handlers** (Implement). Give the VPC endpoints policies that allow your buckets and
  those that `pai preflight` names. In a shared account, give the `BucketDeployment` handlers `prune=False` and a role
  without `s3:DeleteObject*`.

### Hardening with an existing VPC (`[network]`)

- **Central egress inspection** (Decide). Build the allowlist from the hosts of
  [network-attach D8](design/network-attach.md#d8-network-needs). TLS inspection needs your CA in the DLAMI, the
  containers and every pinned download.
- **Egress through an explicit proxy only** (Decide). `pai preflight` fails without a default route. Give proxy
  settings to the runners, Docker, pip, apt, the SSM and ECS agents and every download.
- **Shared VPC across accounts** (Implement). `pai preflight` fails on a VPC of another owner. Use subnet ARNs and a
  preflight that a participant can run, and confirm that S3 Files, Batch and Neptune work in shared subnets.
- **The network's own DNS servers** (Implement). `pai preflight` fails on another DNS server than the Amazon resolver.
  To use yours, add UDP and TCP 53 egress on each security group, change the preflight check to accept them, and make
  them answer the private endpoint names.

### Hardening with `anonymise`, `recordings` or `tracking`

- **No internet egress for jobs that read unblurred video** (Implement). Build their images into a private ECR
  repository, and run them in subnets with VPC endpoints only.
- **MLflow App key and audit** (Confirm). The App uses the AWS-owned key, and its CloudTrail data events, which bill
  per event, are off. Confirm both against your policy.

## Cost and operations

- **Spend limits and approvals** (Decide). The billing guards limit each launch, not the number of launches. Decide who
  approves billed GPU starts, stacks with a standing cost and `--persist` desktops
  ([cost-model.md](cost-model.md#budget-and-alerts)). In `pai.toml`, set these limits:

  | Section | Set |
  |---|---|
  | `[ops]` | `budget_usd`, `budget_scope = "project"` and `alert_email` |
  | `[global]` | `environment` and `cost_center` |
  | `[stages.orchestration]` | `max_running` |

- **GPU capacity for planned work** (Decide). A launch tries Spot, then On-Demand, and can fail when neither has
  capacity. Plan quotas, EC2 Capacity Blocks for ML or a second GPU region ([multi-region.md](multi-region.md)). A run
  that Spot reclaims starts again, so it can bill for more than one billing guard
  ([how the guards work](limits.md#how-the-guards-work)). A job that you put into the `pai-auto-gpu` queue yourself does
  not move to On-Demand when Spot has no capacity.
- **Landing zone fit** (Decide). Test in a member account with your SCPs. Set `[ops] activate_cost_tags = true` only in
  the payer account (a member account gets AccessDenied). A stack delete leaves the tags on.
- **Acceptance criteria for evidence** (Decide). For each claim, set the gate limits, the scenarios, the baseline
  driver and the pass thresholds of an Alpamayo export.
- **A production registry for Flywheel Ops** (Implement). Replace the S3 records under `registry/` with a registry
  service with approvals and locking ([ADR-011](adr/ADR-011-flywheel-registry.md)).
- **The rollout judge as a gate** (Decide). The judge is advisory. Before it gates a Policy (a driving model), measure
  it with `pai flywheel judge sample|labels|agreement`. Then lift its cap in `scripts/flywheel/pairs.py`.
- **Evidence for the organisation's own driver** (Implement). A driver plugin grades its own evidence, so give its
  service read-only mounts.

[notes]: ../THIRD_PARTY_LICENSES.md#licence-notes-for-operators
[tpl]: ../THIRD_PARTY_LICENSES.md
[tpl2]: ../THIRD_PARTY_LICENSES.md#2-models-datasets--container-images-downloaded-at-deploy-or-run-time--not-redistributed
[export]: design/alpamayo-export.md#questions-for-your-deployment
[tracking]: optional-parts.md#results-in-mlflow
