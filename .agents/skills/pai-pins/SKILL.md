---
name: pai-pins
description: Find, add, upgrade and debug the pinned versions in pins/ (image digests, pip and npm versions, git commits, Hugging Face revisions, tool sha256, apt versions, hash locks), review a Dependabot pull request, compare the deployed pins.env copies with the checkout and see what upstream has. Use when a task names a version, digest, commit, revision or sha256, a pins/ file, pins.env or a PIN_ variable, Dependabot, an outdated or held pin, a hash or digest failure, or an upstream upgrade. Not for the gate and approval of an upgrade (pai-flywheel), the deploy (pai-setup-deploy), a cache fill (pai-ops) or other code changes (pai-develop).
---

# pai-pins: find, change and debug the pins

## Purpose

Every pinned value of this repository is written once, in `pins/`. Bash reads it through the generated `pins.env`
(`PIN_<NAME>`), Python through `stacks/pins.py`. This skill finds a pin, changes it by its kind, reviews a Dependabot
pull request and debugs a pin failure. The CLI holds the values (`pai pins list`), not this file.

## When to use

- A version, digest, commit, revision or sha256 is asked about, added, moved or failing.
- A Dependabot pull request, `.github/dependabot.yml`, a `pins/` file, `pins.env` or a `PIN_` name.
- Is the account running the pins of the checkout? Is upstream newer? What should be updated, and how?

## Not for

- The gate of an upgrade, the registry and its approvals: `pai-flywheel`.
- The deploy itself, secrets and readiness checks (`pai preflight`): `pai-setup-deploy`.
- Filling the shared cache: `pai-ops`.
- Why a run failed when the cause is not a pin: `pai-inspect`.
- Running a stage: `pai-launch`.
- Other code changes, tests or a new `pai pins` command: `pai-develop`.

## Prerequisites

- The CLI from the checkout (`pip install -e .`).
- `pai pins list|show|env|check` are offline. `pai pins outdated` reads the internet (no AWS). `pai pins deployed` is
  a read with the operator's credentials. `pai pins status` does both.
- `pai ui` shows `pai pins status` on its Pins page (`#/pins`, in its menu). The page only reads, and keeps a result
  10 minutes.
- The guide is [docs/pinned-dependencies.md](../../../docs/pinned-dependencies.md), the design
  [docs/design/pins.md](../../../docs/design/pins.md).

## Find a pin

- `pai pins list --kind KIND` (KIND: image, pip, git, hf, tool, apt, file, lock or other; `--json` for scripts): each
  pin with its kind, its Dependabot ecosystem, its source line and its value.
- `pai pins show NAME`: the value and its source line, the `PIN_` name, the constants and files that read it, the
  stacks to deploy and the desktop refresh after a change, and the upgrade steps of its kind. NAME is a pin
  (`ALPASIM_REF`), a `PIN_` name, a pip set's directory (`ingest-qc`) or a `stacks/pins.py` constant.
- `pai pins env`: `pins.env` as the stacks upload it.
- `pai pins check`: the one-source rules (a value written outside `pins/`, an unknown `PIN_` name or one used before
  `pins.env` loads, a `pins/` directory outside exactly one Dependabot block). Each finding names the file, the line
  and the fix.

## What to update

- `pai pins status` (`--kind git|hf|tool|image` limits the upstream part; `--json`): one read of AWS and the internet
  that changes nothing. Its parts: Deployed, Upstream, Recommended, Dependabot and the accepted CVEs.
- Show the owner the Recommended entries. Each gives the pages to read, the licence row to check, `gate first` for a
  Flywheel Spec pin ("Upgrade a pin" below), `then` the deploy plans and `steps`. Make the change on a branch with
  those steps. On the owner's word, give the operator each plan's `start it:` line.
- `pai pins outdated --kind KIND` (git, hf, tool or image) gives the upstream part alone, with no AWS. Dependabot opens
  the pull requests of the public images, pip and npm; `pai pins outdated --kind image` reports the NGC images.
- A moved branch head, a `with` line and a held pin: "Skill rules" below. The states and the entries in detail:
  [references/upstream-states.md](references/upstream-states.md).
- `pai pins status` exits 1 when a copy differs in pins its readers use, is missing or could not be read.

## Add a pin

1. Put the value in the file of its kind, with the reason as a comment above it:
   - an image: a `FROM <image>:<tag>@sha256:<digest> AS <name>` line of `pins/images/public/Dockerfile` (NGC:
     `pins/images/ngc/Dockerfile`);
   - a pip install: its own `pins/pip/<set>/requirements.txt` (exact `==` versions) with a `.python-version`;
   - anything else: its `pins/pins.toml` section, `NAME = { value = "…", repo = "…" }` (a 40-hex commit or revision,
     never a branch, a tag name or `latest`);
   - a tool that only a CI workflow downloads: `pins/ci.toml`. It is not in `pins.env`, and a change needs no deploy
     (the workflow reads `python3 stacks/pins.py ci.env`);
   - the per-scene pins of a fetched dataset: its release index `pins/datasets/<source>.json` (the Argoverse 2 logs,
     the Boreas sequences as of `BOREAS_AS_OF`), written by the adapter's helper (the command in its `_comment`),
     never by hand. `stacks/pins.py` derives its pin `<SOURCE>_INDEX_SHA256`; a scene of the release needs no pin of
     its own. A later `BOREAS_AS_OF` needs the Boreas index written again.
2. Read it from code: `"${X:-$PIN_X}"` or `"$PIN_X"` in a runner that loads `pins.env` first (a sourced helper checks
   `: "${PIN_X:?pins.env not loaded …}"`), `os.environ["PIN_X"]` in Python on an instance, a `stacks/pins.py`
   constant in the stacks.
3. Put a new `pins/pip/<set>` or image directory into exactly one block of `.github/dependabot.yml`.
4. Run `pai pins check` and `pai dev test`. Name the stacks to redeploy in the pull request's Deploy section.

## Upgrade a pin

Run `pai pins show NAME` first: its steps are the procedure. Every upgrade reads the upstream change and checks the
licence (AGENTS.md "Pins and versions"). The newest value and the change, by kind:

| Kind | Newest | Change |
|---|---|---|
| image | `pai pins outdated --kind image` (a newer tag, a rebuilt tag), then Dependabot for the public images (digest, same line; the CDS and CVAT compose images only the digest), or `docker buildx imagetools inspect <image>:<tag>` (NGC: `docker login nvcr.io` first) | the `FROM` line's tag and index digest; NGC stays by digest |
| pip | Dependabot (one pull request per package per block) | `<package>==<version>`; the same package in other sets too, unless the set holds it (its comment, its `ignore`) |
| npm | Dependabot | `pins/npm/package.json` |
| git | `pai pins outdated --kind git` | read the upstream diff and the patches written for the commit; the 40-hex commit |
| hf | `pai pins outdated --kind hf` | read the commit's changes on the Hub (the `trust_remote_code` code, licence, card; a gated payload at the new revision; the base model of a pin with `family`); then `pai cache fill` (plan) for a cached model |
| tool | `pai pins outdated --kind tool` | version and sha256 together, the sha256 checked against the vendor's checksum and your own download |
| apt | the repository's `Packages.gz` | the exact version string; a family moves together |
| lock | - | edit the input, run the `[lock]` command (`pai pins show <LOCK>`); never edit a lock by hand |

AlpaSim, Cosmos Curator, esmini and the Cosmos framework have checklists of their own: `docs/pinned-dependencies.md`
"Upgrading".

The NuRec images built from source: move `NUREC_SRC_REF`, the `nurec_dev_deps` digest and `NUREC_RUN_BASE_DIGEST`
together (`pins/cache.json` `nurec_images`; the fill stops when `MODULE.bazel` names another run base), then give the
owner the plan `pai cache fill --fill nurec` (`docs/design/cache-fill.md` D17).

**The Flywheel gate.** A pin of a component of the owner's Flywheel Spec that a run can override (`HARNESS_PINS` in
`stacks/sfn_runner/stages.py`: AlpaSim's commit, patch base and patch list) goes candidate, gate, approve, then
deploy:

1. Commit the pin change on a branch.
2. Plan `pai flywheel candidate create <component>`.
3. From the deployed commit, plan `pai flywheel gate <component> --candidate <run-id>`.
4. After the owner's approval, merge and plan the deploy (below). After the deploy, `pai flywheel registry check`
   confirms that the live version is the approved one.

The gate, its evidence and the approval belong to the `pai-flywheel` skill.

## Review a Dependabot pull request

1. Read what moved: the release notes; for an image, whether the tag itself moved to another release.
2. Licences: a new dependency goes into `THIRD_PARTY_LICENSES.md`.
3. Run `make test`, `pre-commit run --all-files` (the workflows run them) and `pai pins check`. The pull requests of a
   package in several blocks (boto3, nvidia-ncore) merge together.
4. `pai pins show NAME` names the stacks: plan their deploy (below), then run the stage that uses the pin once.
5. Hash locks, the workflows' actions, the pre-commit hooks and a failing vulns workflow:
   [references/dependabot-review.md](references/dependabot-review.md).

## Deploy after a change

- `pai pins deployed` (`--json`): the three deployed `pins.env` copies (`PhysicalAiAutoBase`, `PhysicalAiAutoIngest`,
  `PhysicalAiAutoSearch`) against the checkout's. "differs in pins it uses" names the stack to deploy (exit 1);
  "differs only in pins it does not use" needs no deploy.
- Plan `pai infra deploy PhysicalAiAutoBase` (and each other stack that `pai pins show NAME` names) and give the
  operator its `start it:` line (`pai-setup-deploy`). After it, plan `pai desktop refresh` for a running desktop and
  `pai cache fill` when the pin is in the shared cache (`pai-ops`).
- A Flywheel Spec pin: the gate comes before the deploy ("Upgrade a pin").
- A change of `pins/ci.toml`, or of comments only in `pins/`, needs no deploy.
- Which launches stop on a stale copy, the caption image and `GUARDRAIL1_REV`:
  [references/deployed-copies.md](references/deployed-copies.md).

## Debug

| Symptom | Read |
|---|---|
| a launch: `the pins changed since PhysicalAiAutoBase was deployed` (`pai launch caption`: `since PhysicalAiAutoIngest`) | the line names the pins its readers use, or a generated file beside that `pins.env` that is not the checkout's render (`cache_manifest.json` of Base, `lake_cache_manifest.json` of Ingest, `hf_gated.json`); `pai pins deployed` names the stack (no names: `pins/` changed outside `pins.env`, such as `cache.json`) |
| `PIN_X: pins.env not loaded`, an empty `PIN_X` | `pai pins check` (undefined name, load order); `pai pins env` |
| `--require-hashes` mismatch | the lock edited by hand or for another target: its `[lock]` command (`pai pins show <LOCK>`) |
| `uv sync --locked` refuses | the `uv.lock` and `pyproject.toml` at the pinned commit do not agree: move the commit to one whose lock agrees |
| `fetch_verified`: `sha256 mismatch` | a new upstream file at the same URL: check it, then version and sha256 together |
| `pai pins check` findings | each line names the file, the line and the fix |
| `pai data import`: `the release index is not the one of its pin`, `no release index beside pins.env` or `other origin revisions than the plan named` | `PhysicalAiAutoIngest` is older than `pins/` (an index written again, a later `BOREAS_AS_OF`): plan `pai infra deploy PhysicalAiAutoIngest`, then plan the import again |

Other symptoms: [references/troubleshooting.md](references/troubleshooting.md).

## Skill rules

- AGENTS.md "Pins and versions" holds the pin rules: one source, never unpin, the upgrade steps, the Python floor, no
  deploy by an agent. AGENTS.md "Licences" holds the NGC rule.
- Never move a pin with `hold` in `pins/pins.toml` to the head or a newer release.
- Never move a pin that another pin decides (a `with` line) on its own: move it with that pin.
- Never recommend a moved branch head: read its compare page first.

## References

- Read [references/upstream-states.md](references/upstream-states.md) when a row of `pai pins outdated` or
  `pai pins status` is `head`, `not-checked` or held, for the detail of a Recommended entry, or for what Dependabot
  moves.
- Read [references/deployed-copies.md](references/deployed-copies.md) when a launch reports a stale copy, when a pin or
  a build file of the caption image changes, or when `GUARDRAIL1_REV` moves.
- Read [references/dependabot-review.md](references/dependabot-review.md) when a Dependabot pull request touches a hash
  lock, an action or a hook, or when the vulns workflow fails.
- Read [references/troubleshooting.md](references/troubleshooting.md) when a pin failure is not in "Debug".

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
