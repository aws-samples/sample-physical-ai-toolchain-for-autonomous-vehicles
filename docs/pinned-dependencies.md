# Pinned dependencies

How to find, check and update a pinned version, and which stacks to deploy after it. [`pins/`](../pins) holds every
pinned version, digest, commit and sha256. For the design, see [design/pins.md](design/pins.md).

## Where each kind lives

| Pin | Kind | File |
|---|---|---|
| Container images | `image` | `pins/images/public/Dockerfile`, and `pins/images/ngc/Dockerfile` for NVIDIA NGC |
| Python packages, a set for each place that runs pip | `pip` | `pins/pip/<set>/requirements.txt` and its `.python-version` |
| npm tools | `tool` | `pins/npm/package.json` |
| Git commits, Hugging Face revisions, downloaded tools, apt versions, file checksums, others | `git`, `hf`, `tool`, `apt`, `file`, `other` | a section each in `pins/pins.toml` |
| Hash locks | `lock` | next to their code, listed in `[lock]` of `pins/pins.toml` and `pins/ci.toml` |
| Tools of CI and `make bootstrap` | `tool`, `git`, `other` | `pins/ci.toml` |
| Dataset release indexes | `file` | `pins/datasets/argoverse2.json`, `pins/datasets/boreas.json` |
| The content of the shared cache | – | `pins/cache.json` |
| The desktop's Compose services | – | `pins/compose.json` |

`ALLOW_UNPINNED=1` lets a run use a branch or unpinned packages, with a warning. Never commit it.

## Finding a pin

These commands read the checkout only:

| To see | Run |
|---|---|
| Every pin with its kind, source and value | `pai pins list` (`--kind`, `--json`) |
| One pin, who uses it, what to deploy and how to upgrade it | `pai pins show ALPASIM_REF` |
| `pins.env` as the stacks upload it | `pai pins env` |
| Values that are written outside `pins/`, and other broken rules | `pai pins check`. The `pins-check` pre-commit hook runs it too |

## Checking for updates (`pai pins status`)

| To see | Run |
|---|---|
| Both of the next rows, with the steps for each newer release | `pai pins status` |
| Which deployed copies of the pins differ from the checkout | `pai pins deployed` (needs AWS credentials) |
| Which pins have a newer version upstream | `pai pins outdated` (needs no AWS account) |

These commands change nothing. `gate first` marks a pin of a component of your Flywheel Spec that a run can override:
[compare the versions](#gate-a-component-of-the-flywheel-spec-before-the-deploy) before you deploy it.
Before you move a pin to a branch head, read its compare page (`pai pins outdated --json`).

## Updating, by kind

`pai pins show NAME` prints these steps for its kind:

1. Change the value only in `pins/`, with the reason as a comment next to it.
2. Read the upstream change and its licence (`THIRD_PARTY_LICENSES.md`, the `NOTICE` files).
3. Make sure that `pai dev test` and `pai pins check` pass.
4. Name the stacks to deploy in the pull request.
5. Run the stage that uses the pin once.

A pin with `hold = "<why>"` stays at its value.

### Images

> Keep the NGC images in `nvcr.io`, the NVIDIA Omniverse NuRec and NVIDIA Cosmos Curator images in the account's
> private ECR, the world-model renderer images on the NVIDIA AlpaSim instance and the CDS images on the desktop. Never
> push them to another registry. Only `nvidia/cuda` and the images built on it can go into a private desktop AMI
> ([licence notes](../THIRD_PARTY_LICENSES.md#licence-notes-for-operators)).

Dependabot moves the digest of a public image, and its tag within its line. For another release or an NGC image, get
the tag's index digest without a pull. For NGC, run `docker login nvcr.io` first:

```bash
docker buildx imagetools inspect <image>:<tag> --format '{{json .Manifest}}' | jq -r .digest
```

Put `<image>:<tag>@sha256:<digest>` on the `FROM` line, and keep the `AS` name. After a move of the NuRec pins, run
`pai cache fill --fill nurec` ([the NuRec images](design/cache-fill.md#nurec-images)).

### pip sets

Edit `<package>==<version>` in `pins/pip/<set>/requirements.txt`. Keep the package equal in every set, unless a
set's comment says why it holds its version. For npm, edit `pins/npm/package.json`.

### Hash locks

`pai pins list --kind lock` lists the locks. To change one, edit its input, run the compile command that
`pai pins show <LOCK>` prints, and read the diff. Record the licence of each new package in `THIRD_PARTY_LICENSES.md`.
After a Dependabot move of the `nurec-serve-client` or `scenario` set, compile its lock in the same pull request. For
`scenario`, also do the deploy steps of [esmini](#esmini). `scripts/alpamayo_export/export-requirements.txt` and
`scripts/rollout_judge/requirements.txt` move with `EDGE_LLM_VERSION` and `EDGE_LLM_REF`
([upstream facts](design/alpamayo-export.md#appendix-upstream-facts-at-the-pins)).

#### The search runtime lock

> `pai search embed` runs a GPU AWS Batch job, which bills for its instance time.

1. Change the `embed`, `s3vectors` and `torch` sets with `containers/search_runtime/requirements.in`, then run
   `python3 containers/search_runtime/pin.py lock`.
2. After a new `EMBED_MODEL_REVISION`, replace `[file.EMBED_TEXT_FILES]` in `pins/pins.toml` with the output of
   `python3 containers/search_runtime/pin.py files`.
3. Deploy `PhysicalAiAutoBase`, run `pai cache fill --models cosmos_embed1_448p`, deploy `PhysicalAiAutoSearch` and
   `PhysicalAiAutoSearchRuntime`, then run `pai search embed`.

### Git commits

Put the full 40-hex commit in `[git]`, and a release tag in `tag =`. `CURATOR_REF` and `CVAT_VERSION` hold a tag:
move each with its commit pin.

### Hugging Face revisions

On the Hub, also read the model card and the code of a model that loads with `trust_remote_code`. If the base model
of a caption model changes, change its `family` too ([video-quality-gate.md](design/video-quality-gate.md)). Put the
40-hex commit in `[hf]`. For a model of the shared cache, run `pai cache fill --models <key>` after the deploy.

Move `SIGLIP_REV`, `VIDEO_DEPTH_ANYTHING_REV`, `SAM2_REV` and `GROUNDING_DINO_REV` when `pai pins outdated` shows that
their `main` differs: until then a `transfer` run stops on the GPU.

For an NVIDIA PhysicalAI-AV clip not in the `HF_DATASET_REV` commit, move the pin or pass a newer commit:
`pai launch nurec --clip-id <pai-clip-uuid> --hf-dataset-rev <commit>`, or `--hf-revision` for `autolabel`,
`annotation` and `autolabel-train`.

<a id="gated-hugging-face-repositories-stackspinspy-hf_gated"></a>

#### Gated Hugging Face repositories

The token's account must accept the licence of each `[[hf_gated]]` entry of `pins/pins.toml`. Each gated model of the
shared cache needs an entry at the same revision. To check repositories as the runners do, run
`bash bin/lib/net_check.sh --repos <org/name>`.

#### Shared cache

`pins/cache.json` lists what the fill copies
([Fill the cache](deploy-and-run.md#4-store-the-tokens-and-fill-the-cache)), the data-lake side in
`lake`.

> Until the build of a new caption image ends, a caption job stores no caption. Caption a drive that you uploaded in
> that time again with `pai launch caption --drive <drive>`.

If the caption image's base, build arguments or build files change, deploy `PhysicalAiAutoIngest`, then run
`pai cache fill --models cosmos_guardrail1_lists --fill image --src-region <data-lake-region>`.

A change of `GUARDRAIL1_REV` moves both sides. Deploy each stack that `pai pins show GUARDRAIL1_REV` names, then run
`pai cache fill --models cosmos_guardrail1,cosmos_guardrail1_lists --src-region <data-lake-region>`.

#### Checking a cache hit

The runner log has a `[cache] mounted` or `read-only at` line with the count of cached models. To check one
revision, repeat the runner's download offline on the desktop. Get `<revision>` from `pai pins show <NAME>`:

```bash
. /opt/pins.env
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/mnt/cache/hf uvx --with "click==$PIN_HF_CLI_CLICK_VERSION" "hf==$PIN_HF_HUB_VERSION" download <repo_id> --revision <revision>
```

Check: a hit prints the snapshot folder, and a miss fails with an offline error. With `[tools.cache] read_only = true`,
look for the snapshot in `/mnt/cache-shared/hf/hub/models--<org>--<name>/snapshots/<revision>`.

### Downloaded tools (`scripts/fetch_verified.sh`)

Runners and the desktop download tools with `fetch_verified`, which stops on a sha256 mismatch. To move a tool, check
the release against the vendor's checksum or signature, then set its version and sha256 in `[tool]` of
`pins/pins.toml` (`pins/ci.toml` for a workflow tool).

For Amazon DCV, `https://d1uj6qtbmh3dt5.cloudfront.net/NICE-GPG-KEY` must have the fingerprint
`5B9E EBC8 6444 9701 F6CE 566A 11B5 C70A 170C 6114`. If not, stop. For each `.deb`,
`ar p <file>.deb _gpgbuilder > list.asc && gpg --verify list.asc` must show `Good signature`. The sums in `list.asc`
must match the parts that `ar x <file>.deb` gives.

### apt versions

Read the exact version of NVIDIA's ubuntu2204 repository with `apt-cache madison <package>` on the same OS image, and
set it in `[apt]`. A package family (the runtime, `-dev` and the headers) moves together.

### File checksums

`[file]` holds the sha256 of files that a runner checks. Compute a new value from the file at its
pinned source. Never drop the check. To move a release index of `pins/datasets/`, write it again with the command of
its `_comment`, read its diff, then deploy `PhysicalAiAutoIngest`.

## Deploying after a change

A change of `pins/ci.toml` needs no deploy. After any other change, before the next run:

1. Run `pai infra deploy PhysicalAiAutoBase`, which uploads `pins.env`.
2. If `pai pins deployed` gives a deploy line for `PhysicalAiAutoIngest` or `PhysicalAiAutoSearch`, run
   `pai infra deploy <stack> --region <data-lake-region>`.
3. Deploy the other stacks that `pai pins show` names. Run `pai desktop refresh` on a running desktop, and
   `pai cache fill` for a model or image of the shared cache.

A Step Functions launch runs with the deployed pins. A direct launch stops with
`the pins changed since <stack> was deployed` when a pin that it uses differs. `--allow-stale-scripts` lets one direct
launch run anyway.

### Gate a component of the Flywheel Spec before the deploy

> The first launch of a new AlpaSim commit builds its image on the GPU instance, which adds GPU time. With
> `[tools.cache] read_only = true`, each launch of the candidate builds it again.

If a run can override the pin (AlpaSim's commit, patch base and patch list), gate the new version before the deploy
([Gate a harness upgrade](flywheel-ops.md#gate-a-harness-upgrade-meta-loop)). Deploy a new patch file first, while the
live patch list does not name it.

## Dependabot

[`.github/dependabot.yml`](../.github/dependabot.yml) opens weekly pull requests for the public images, pip sets,
root Python files, `pins/npm`, GitHub Actions and pre-commit hooks. The other pins move by hand
([D5](design/pins.md#d5-dependabot)).

In a pull request with a new digest of the same tag, check that the tag did not move to another release. Merge the
pull requests of a package in several blocks together.

### On GitLab

A GitLab mirror can use [dependabot-gitlab](https://dependabot-gitlab.gitlab.io/dependabot/) with
`SETTINGS__CONFIG_FILENAME=.github/dependabot.yml`. `.gitlab-ci.yml` runs `make test`, `vulns-pins` and `vulns-images`
on runners that take untagged jobs. If your runners need tags, add them in a CI file of your own that includes
`.gitlab-ci.yml`. The image scan needs disk for the largest public image. For each merge request, run
`pre-commit run --all-files` and `make nag` locally.

### Known vulnerabilities

CI scans the pins with Trivy on a pin change and once a week. On GitLab, create the weekly schedule once
(**Build > Pipeline schedules**, branch `main`). To scan by hand on Linux x86_64, run:

```bash
python3 -I tools/vuln_scan.py fetch-trivy /tmp/trivy-bin
python3 -I tools/vuln_scan.py pins --trivy /tmp/trivy-bin/trivy
```

Check: it fails only on a fixable HIGH or CRITICAL finding. If a newer version fixes the finding, move the pin. Else
add its ID to `.trivyignore.yaml`, with a `statement` that names the planned upgrade and an `expired_at` at most a year
ahead. An entry without `purls` accepts the ID for every package that the scan reads, the images included:
when the advisory names more packages than the pin, list the pinned versions in `purls` (`pkg:pypi/<name>@<version>`).

### Image smoke test

`.github/workflows/image-smoke.yml` runs the smoke test on a pull request. On GitLab, run
`python3 -I tools/image_smoke.py run`.

## Upgrading

### AlpaSim

> A moved key of AlpaSim or NVIDIA AlpaGym fails only on the GPU, after billing starts. Do these checks first.

1. Move `ALPASIM_REF`, `ALPASIM_PATCHES_BASE` and `SCENE_EDIT_BASE` together. Set the `tag` of `ALPASIM_REF` to the
   commit's release tag, or remove it. Move `ALPAGYM_ALPASIM_REF` with `ALPAGYM_REF`.
2. Rewrite or drop each [AlpaSim patch](alpasim-patches.md) for the commit, then move `ALPASIM_PATCHES`.
3. Check what these read from AlpaSim or AlpaGym: `scripts/run_alpasim.sh`, `scripts/alpasim_*`,
   `scripts/own_scene.sh`, `scripts/map_check.py`, `scripts/flywheel/`, `scripts/omnidreams_renderer/`,
   `scripts/sim_auto_renderer/`, `scripts/desktop/bin/alpasim-drive`, `scripts/rollout_judge/contract.json`, the
   driver plugins, `scripts/run_alpagym.sh`, `bin/lib/alpagym.sh` and `ALPAGYM_REWARDS` in
   `stacks/sfn_runner/stages.py`.
4. If a metric changed, raise `contract_version` in `scripts/flywheel/metric_contract.json`. `NO_ACTORS` needs the
   obstacle scorer to still give `+inf` without another actor and to aggregate with `MIN`. If a video box moved,
   raise `prompt_revision` in `scripts/rollout_judge/contract.json`.
5. Run `ALPASIM_CLONE=<clone> make test`. Without the commit in the clone, these tests skip.
6. If the simulator is in your Flywheel Spec, gate the commit
   ([Gate a component](#gate-a-component-of-the-flywheel-spec-before-the-deploy)).
7. Deploy `PhysicalAiAutoBase` and `PhysicalAiAutoCacheFill`, then run `pai cache fill --fill image`. Export NVIDIA
   Alpamayo again.

### Cosmos Curator

Move `CURATOR_REF`, `CURATOR_COMMIT` and `CURATOR_CUDA_BASE`, the `nvidia/cuda` base of the release's
`default.dockerfile.jinja2`, together. Deploy `PhysicalAiAutoBase`, then run `pai cache fill --fill curator`.

### esmini

Move `ESMINI_REF` and `ESMINI_FMT_REF` together. Check what `scripts/openscenario.py` reads at the commit, and update
the esmini row of `THIRD_PARTY_LICENSES.md`. Deploy `PhysicalAiAutoBase`, run `pai cache fill --fill scenario`, then
deploy `PhysicalAiAutoScenario`.

### Cosmos framework

Move `COSMOS_FRAMEWORK_REF` only with a new `scripts/cosmos3/wsm-requirements.txt` and
`scripts/cosmos3/framework-interface.json`, made with the pin step of
[Cosmos 3 D10](design/cosmos3.md#d10-pins-and-supply-chain). Read the
[upstream interface](design/cosmos3.md#upstream-interface-at-cosmos_framework_ref) again, update its readers in
`scripts/cosmos3/`, and update the cosmos-framework row of `THIRD_PARTY_LICENSES.md`. The caption image builds with it
([Shared cache](#shared-cache)).

## Debugging

| Message | Fix |
|---|---|
| `no complete code/scripts/pins.env` | Run `pai infra deploy PhysicalAiAutoBase` |
| `PIN_X: pins.env not loaded`, or an empty `PIN_X` | `pai pins check` names the file and line |
| `THESE PACKAGES DO NOT MATCH THE HASHES` | Check the package source and its release for the target platform, then run the `[lock]` command again. Never drop `--require-hashes` |
| `uv sync --locked` fails on the lock | Move to a commit whose `uv.lock` matches |
| `fetch_verified`: `sha256 mismatch` | The file at the URL changed. Check it, then set its sha256 |
| `manifest unknown`, or `does not load: …Dockerfile` | Get the index digest of the tag again |
| NGC `401 Unauthorized` | Run `pai secrets set ngc --overwrite` |
| Hugging Face 401 or 403 | Accept the gated licence on the Hub. `pai preflight` names the repository |
| Hugging Face `RevisionNotFoundError` or 404 | Run `pai pins outdated --kind hf`, then move the pin |
| `pai data import`: `the release index is not the one of its pin` | Deploy `PhysicalAiAutoIngest`, then plan again |
| `pai pins check`: `/pins/… is in 0 blocks` | Add the directory to one block of `.github/dependabot.yml` |
