# Symptoms, reads and runbooks

Read this when a symptom is not in the Troubleshooting table of SKILL.md. Each row gives the read to run first and the
runbook in `docs/runbooks/`; the index of every runbook is `docs/runbooks/README.md`.

| Symptom | Read | Runbook (`docs/runbooks/`) or next step |
|---|---|---|
| `VcpuLimitExceeded`, a Batch job `RUNNABLE` with no host | `aws service-quotas list-service-quotas --service-code ec2` | `gpu-quota-blocked.md` |
| old `ALLOCATED` runs (`Will not start`, `Not started`) | `pai runs list <dir> --status allocated`, then the plan `pai runs cancel <dir>/<run-id>` (`pai-ops`) | the operator runs its `start it:` line |
| NuRec `INCOMPLETE` / `FAIL` after the aux step | `pai runs logs nurec/<run-id> --tail` (`PHASE` lines) | `nurec-retry-aux-s3.md` |
| AlpaSim refused a scene from this pipeline's NuRec or its map | `pai runs show alpasim/<run-id>` | `alpasim-own-scene-failures.md` |
| launches of an `alpasim-batch` that did not end OK | `pai runs show alpasim-batch/<run-id>` (stderr: `launch causes: …`), then `pai runs show alpasim-batch/<run-id> --causes` (each launch: run ID, scene, cause and its line, no metric value; not the batch's `runs.json`, which holds the values) and `pai runs logs alpasim/<run-id>` | `step-functions-execution-failed.md` (`LibraryBatchFailed`) |
| AlpaSim driver plugin refused | the plan's message | `alpasim-plugin-failures.md` |
| `[cache] … continuing without cache` in a runner log | `pai cache status` | `s3files-mount-failure.md` |
| a caption run exits 3 with `FAIL: no word lists at …`, or its job cannot pull the caption image | `pai cache status` (the data-lake side), `pai setup` (Cache fill, Captions) | the plan `pai cache fill --models cosmos_guardrail1_lists --src-region <data-lake region>` (`pai-ops`); a line that names `lake_cache_manifest.json`: the plan `pai infra deploy PhysicalAiAutoIngest --region <data-lake region>` first |
| a caption run exits 3 with `text guardrail: FAIL NVIDIA driver '<version>': …` | `pai runs logs caption/<RUN_ID>` (the line names the driver and the version that the CUDA group needs; the job stops before it records `nvidia_driver`) | the host's driver is below the need of the caption image's CUDA group (`docs/design/cache-fill.md` D13): tell the owner |
| a caption run stores fewer captions than it made | `pai runs show caption/<RUN_ID>` (`captions_withheld`) | the result of the text check, not a failure: do not route around it |
| the desktop does not connect | `pai desktop status` | `desktop-not-reachable.md` |
| `pai smoke` WARNs about missing `/pai-auto/…` keys | `pai smoke` | redeploy the stack it names (`pai-setup-deploy`) |
| launches refused as stale scripts | `pai infra diff PhysicalAiAutoBase` | the operator redeploys `PhysicalAiAutoBase` (`pai-setup-deploy`) |
| a start refused with `instance(s) from lt-… already running` | the instances of that launch template | "A second instance of a launch template" below |
| an image build fails with `File has unexpected size … Mirror sync in progress?` | the build's log | "A package mirror that updates" below |
| the execution shows `RUNNING`, and `run.json` says `FAILED` | `pai runs show <dir>/<run-id>` | "An execution that ends after its run.json" below |

## Failure signatures

### A second instance of a launch template

- Symptom: a direct EC2 start stops with `instance(s) from lt-… already running: i-… (wait for them, or FORCE=1)`.
- Cause: `bin/run-gpu.sh` refuses a second instance of the same launch template. Stages share a template: alpasim,
  alpagym, alpasim-env and nurec-serve use the AlpaSim one, nurec and nurec-render the NuRec one, and the cosmos3
  stages the Cosmos 3 one. An instance that Step Functions started from that template also counts.
- Read which run holds it (its `RunId` tag; an `SfnExecution` tag says that Step Functions started it):

  ```bash
  aws ec2 describe-instances --region <gpu-region> --filters Name=tag:aws:ec2launchtemplate:id,Values=<lt-id> Name=instance-state-name,Values=pending,running --query "Reservations[].Instances[].[InstanceId,Tags[?Key=='RunId'].Value,Tags[?Key=='SfnExecution'].Value]" --output text
  ```

- Next: `pai runs watch <dir>/<run-id>` of that run, and plan the start again when it ends. Only when the owner wants
  both instances to bill, plan the start again with `--force`: the `pai launch` stages with a direct EC2 path take it.

### A package mirror that updates

- Symptom: an image build stops with `File has unexpected size (…). Mirror sync in progress?` in its log
  (`image-build.log` or `renderer-image-build.log` of an AlpaSim run, or the build of `pai cache status --build <id>`).
- Cause: an `apt-get` step of the build read the Ubuntu package lists while the mirror updated them. No file of this
  repository needs a change.
- Next: plan the same start again later, and give the operator its `start it:` line.

### An execution that ends after its run.json

- Symptom: `pai pipeline show <execution>` shows `RUNNING`, but `pai runs show <dir>/<run-id>` shows `FAILED` (or the
  log ends with a `FAIL` phase).
- Cause: the runner writes `run.json` in its EXIT trap, then shuts the instance down after a short delay
  (`shutdown -h +2`). The state machine decides from the instance state first: while the instance is pending or
  running, the run is not done. The execution ends at its next check after the instance stops.
- Next: read `run.json` first (`pai runs show`: `status`, `failure.phase`). `pai runs watch <dir>/<run-id>` ends when
  the execution ends. Stop nothing: the instance stops by itself.

## Upstream NVIDIA skills

For errors that come from the tools inside a runner log:

- [physical-ai-neural-reconstruction](https://github.com/NVIDIA/skills/tree/main/skills/physical-ai-neural-reconstruction):
  NuRec / NRE, NCore conversion, Harmonizer and Asset Harvester troubleshooting.
- [cdf-augmentation](https://github.com/NVIDIA/skills/tree/main/skills/cdf-augmentation): Cosmos and Cosmos 3
  troubleshooting.
- [cdf-curation-and-retrieval](https://github.com/NVIDIA/skills/tree/main/skills/cdf-curation-and-retrieval): Cosmos
  Curator and Cosmos Dataset Search.
