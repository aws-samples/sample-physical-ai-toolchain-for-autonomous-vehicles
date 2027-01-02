---
name: pai-e2e-test
description: Plan and follow an end-to-end test of a deployed pipeline on AWS before a release or after a large change - which phases a change needs, the order from deploy to simulation, the plan of each step, its PASS rule and the result table. Use when the owner asks for an end-to-end, smoke, happy-path, pre-release or regression test, whether a version is ready, what to test again after a fix, or what a test did not cover. Not for the offline tests (pai-develop), the setup of an account or a deploy on its own (pai-setup-deploy), one stage run (pai-launch), why a run failed (pai-inspect) or whether a model or pin got better (pai-flywheel).
---

# pai-e2e-test: an end-to-end test on AWS

## Purpose

This skill tests that the parts of the pipeline work together on AWS at one commit: data goes in, and a scored
simulation comes out. The agent picks the phases, runs the reads and the plans, and keeps the result table. A person
starts each billed step and looks at the videos. The test judges the path, not the driving quality.

## When to use

- "Test everything before the release", "run the happy path", "is this version ready".
- "We changed the NuRec runner: what must we test again".
- "What did the last test not cover".

## Not for

- The offline tests, `make nag` and pre-commit: `pai-develop`. They pass before this test starts.
- The first setup of an account, one deploy or a teardown on its own: `pai-setup-deploy`.
- One stage on one input: `pai-launch`. Why a run failed: `pai-inspect`.
- Whether a model, a pin or a training run got better: `pai-flywheel`.

## Prerequisites

- One commit for the whole test, in a clean checkout, with `make test` and `make nag` passed.
- Nobody else deploys, merges into that commit's branch or starts an import during the test. Nobody else has clips that
  wait for the index, because `pai search embed` takes every waiting clip.
- Docker runs: the deploy builds an image.
- The quota for the GPU instances of the phases (`pai preflight`, [limits](../../../docs/limits.md)).
- The inputs, before the first start: a video that you may use, scene IDs that are not in the lake
  ([datasets](../../../docs/datasets.md)), and for auto-labels a checkpoint with its sha256
  ([auto-labels](../../../docs/autolabel.md#deploy-and-run)).
- The owner's go for the list of phases and what it bills ([what bills](../../../docs/cost-model.md#per-run)).

## Tasks

Do tasks 1 to 5 in this order.

### 1. Choose the scope

1. List what changed since the last tested commit: `git diff --stat <tested-commit> HEAD`.
2. Map each changed part to its phases with [references/changed-parts.md](references/changed-parts.md).
3. Propose one of these paths, and say what it leaves out:

   | Path | When | Phases |
   |---|---|---|
   | Changed parts | A fix or a small change | 1, 2 and the phases of the changed parts |
   | Short | A release with few changed runners | 1, 2, 3, 5, 6 (the 3D scene only), 8, 10, 11 |
   | Full | A first release, or many changed runners | 1 to 11 |

4. Name the changed parts that no phase covers, with their checks. They are part of the scope or they are "not run".

### 2. Agree on the test

Show the owner the commit, the phases, the inputs, the instance types of each phase and the open points. Write them into
the result table (task 5) before the first start.

### 3. Run the phases

Each phase has its precondition, plans, PASS rule and clean-up in [references/phases.md](references/phases.md).

| # | Phase | Time | GPUs |
|---|---|---|---|
| 1 | Deploy the commit | an hour | none |
| 2 | Checks after the deploy | minutes | none |
| 3 | First simulation | an hour | one |
| 4 | Your own video | an hour | one |
| 5 | A public dataset with NCore | an hour | one |
| 6 | 3D scene, labels, variant | hours | one for each run |
| 7 | Index and search | an hour | one |
| 8 | Simulation in your scene, and the judge | an hour | one for each run |
| 9 | One PhysicalAI-AV drive | hours | one for each run |
| 10 | Records | an hour | none |
| 11 | A person looks, and the close | minutes | none |

- Phase 1 comes first, and phases 2 to 9 need it. Phase 3 needs no data of the lake, so it can run beside phase 4 or 5.
  Phase 6 needs phase 5, and phase 8 needs the 3D scene of phase 6. Phase 9 comes after the phases with open data.
- In phase 6, start the three runs together when the quota allows it.
- For each step: run the plan, read all of it (also its `WARNING:` and `recommended:` lines), hand over its `start it:`
  line, follow the run with `pai runs watch <stage>/<run-id>`, then check the PASS rule.

### 4. When a step does not pass

| What you see | Result | Do this |
|---|---|---|
| The plan refuses a wrong input | No result: the plan worked | Correct the input, and plan again |
| `no capacity` | Not run | Start it again later, or with another tested `--types` |
| `pai runs watch` exits with 3 or 124 | No result: the run goes on | Watch it again. Do not start a second run |
| No new log line for a long time on a large instance | Not known | Read `pai runs logs <stage>/<run-id>`, then plan `pai runs cancel <stage>/<run-id>` |
| A gate says NO-GO, or a scene fails its map check | PASS for the tool that checked it | Use another scene, or run without the map and say so |
| The run fails in the code of this repository | FAIL | Stop the phases that need it. Fix, commit, deploy, and do that phase again |

After a fix, each phase whose code changed is "not run" until it ran on the commit with the fix.

### 5. Report

Keep one table in a file outside the repository, and add a row at the end of each step:

| Commit | Phase | Instance type | Result | Run | Note |
|---|---|---|---|---|---|
| `<commit>` | 5 | – | pass, fail or not run | `dataset-import/<run-id>` | what was wrong, and what ran again |

Report in this order: the result for the commit, each fail, each part that was not run and why, what still bills, and
what the owner must decide. Then compare the commit of the test with the commit of the release: for a file that changed
after the test, run its phase again. After a pass, a maintainer adds what ran to
[Tested on AWS](../../../docs/overview.md#tested-on-aws), without dates or results.

## Skill rules

- "Not run" never counts as a pass. A test on an earlier commit says nothing about a part that changed after it.
- PASS is what a read command shows, not that a start returned. Say when you did not read an output.
- Start a deploy that changes IAM in a normal terminal: cdk asks for an approval there.
- No deploy while a run, a batch or an import of the test is running: it changes the scripts under the run.
- Use a new scene, not one that an earlier version made: old outputs hide a fault in the code that writes them.
- With more than one rollout in a simulation, follow the plan's `recommended:` line, for example `--cpu-decode`.
- Take names from a read, never from memory: `pai launch presets transfer`, `pai data readiness <drive-id>`,
  `pai runs show <stage>/<run-id>` for the options of an earlier run.
- Make no claim about quality from this test. Compare two versions of a model with `pai-flywheel`.
- PhysicalAI-AV only with your own accepted licence. Keep its results and outputs confidential: write states, counts and
  run IDs into the table, no values, captions or frames.
- Report a suspected weakness as SECURITY.md says, not in the result table.

## References

- Read [references/changed-parts.md](references/changed-parts.md) when you choose the scope, or when a file changed
  after the test.
- Read [references/phases.md](references/phases.md) before you plan the first step of a phase.
- For a failed job, stack or launch, read the [runbooks](../../../docs/runbooks/README.md).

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
