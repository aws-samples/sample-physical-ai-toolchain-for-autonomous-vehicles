---
name: pai-search
description: Find clips in the Stage 4 clip index with pai search - text or semantic search, similar clips by example, tag, camera, rig, vehicle or source filters; show or save a search's hits; keep the index current (tags, embeddings, index versions); add tag values without code; eval sets and retrieval metrics (Recall, MRR, NDCG). Use when the owner wants to find or pick clips, see a search again, re-index, add a tag value or filter field or measure how well an index finds clips, or asks what a search costs. Not for Cosmos Dataset Search on the desktop (pai-desktop-tools), a `transfer` run of the hits (pai-pipeline) or captioning a drive (pai-launch).
---

# pai search: the Stage 4 clip index

## Purpose

Find clips in the Stage 4 clip index (Cosmos Embed (`nvidia/Cosmos-Embed1-448p`) vectors in S3 Vectors, with tags
and setup fields), keep the index current, and measure how well an index finds the owner's clips. `pai search query`
answers from the search runtime (seconds) when it is deployed, else from a billed search instance. Paths are relative
to the repository root.

## When to use

- "Find clips of …", "clips like this one", "show that search again", "which clips have rain and pedestrians",
  "only the front camera", "clips of rig <rig>", "windows with both cross cameras".
- "Keep these hits as a set", "pick clips for a `transfer` run".
- Captions or tags changed (a new drive, `pai launch caption`, a forced re-tag), or a deploy changed the embedding
  pins or the tag schema, and the index has to follow.
- "Add a tag value", "extend the tag schema", "add a filter field": [Add or extend the filters](#add-or-extend-the-filters).
- "Does search find our failure cases?", "is the new embedding pin better?": an eval set, then `pai search eval`.

## Not for

- Cosmos Dataset Search on the desktop (`pai-cds`, another model and index), and FiftyOne there: `pai-desktop-tools`.
- A `transfer` run of the hits (`pai pipeline run --search-run`) and its execution: `pai-pipeline`.
- Captioning a drive (`pai launch caption`): `pai-launch`.
- Following a started embed or eval (`pai runs watch`, `pai runs logs`): `pai-inspect`. Both skills use the read
  `pai search show`.
- Turning on the search stacks, the runtime or a tag writer, and their deploy: `pai-setup-deploy`. The shared cache
  fill: `pai-ops`. Ranking eval runs (`pai flywheel bench …`): `pai-flywheel`.
- A tag value for every deployment, a new tag field or a setup field (code changes): `pai-develop`.

## Prerequisites

- `PhysicalAiAutoSearch` (`[stages.search] enabled = true` in `pai.toml`) in the data-lake region, with one finished
  `pai search embed`: no index, no search. No standing cost: the index bills storage, writes and queries
  (`docs/cost-model.md`).
- The runtime path: `PhysicalAiAutoSearchRuntime` (`[stages.search-runtime] enabled = true`) and the
  `cosmos_embed1_448p` model in the shared cache (`pai cache status`; fill with
  `pai cache fill --models cosmos_embed1_448p`). Its role only reads the index.
- Tags: `[stages.search] tags = true` and Bedrock model access in that region; sending captions of customer drives to
  Bedrock is the owner's decision. Or `[stages.captions] tags = true` (`PhysicalAiAutoIngest`): the GPU of the caption
  job writes them, and no caption leaves the job.
- Every `pai search` command runs in the data-lake region: `--src-region` (default `--region`). Operator credentials;
  the runtime call needs `bedrock-agentcore:InvokeAgentRuntime`, which no role of the app has.

## Tasks

Each run command below is a plan until the operator starts it. Flags: `pai search <cmd> --help` (the CLI is the
reference).

### 1. Plan a search

- Text: `pai search query "rainy night pedestrian crossing" -k 10`. `--mode` takes `hybrid` (the default: one vector
  and one keyword search fused 0.6 / 0.4), `vector` or `keyword`.
- Text with tag filters: add `--filter 'tag_weather=rain|snow,tag_has_pedestrians=true'`.
- By example (vector only):
  `pai search query --query-clip clips/source=<s>/drive_id=<drive>/window=4s/clip=<NNNNNN>/<camera>.mp4`. Hits of the
  example's own drive are left out; `--same-drive` keeps them.
- Setup filters: `--camera camera_front_wide_120fov` (repeat for any of several), or in `--filter` next to the tags:
  `camera=…`, `camera_set=…`, `source=own`, `vehicle=<vehicle_id>`, `rig=<rig_id>` (any revision) or
  `rig=<rig_id>-r<NN>` (one revision).
- A filter alone (no text, no `--query-clip`):
  `pai search query --camera camera_front_wide_120fov --filter 'tag_weather=rain'`. Mode `filter`, no model, no
  ranking: the first K matches in clip key order and the count of all matches. It reads the metadata of the whole
  index.

The `--filter` grammar: `,` joins the parts with AND, and `|` inside one part is OR (`tag_weather=rain|snow`). So
`camera_set=a,camera_set=b` finds the windows that have both cameras. A camera is any name of the clip key's rule: an
NCore camera ID, a camera of an own rig or of an own video (`front`). The fields:
[references/index-model.md](references/index-model.md#filter-fields). A search with no text, no example and no filter
stops.

The plan's first line names the path:

- `search (runtime): query=… k=… mode=… filter=…`: seconds per call.
- `search (instance): …`: a billed instance for minutes (Spot, then On-Demand; a CPU type for keyword, example and
  filter-alone queries, a GPU type otherwise), checked with `run-instances --dry-run`. When the runtime is not
  deployed, a ruled `WARNING` block says so and how to deploy it.

`--runtime` requires the runtime; `--no-runtime` or `--sync` takes the instance; `--types` applies to the instance.

### 2. Hand over the start

Give the operator the plan's `start it:` line. The start prints `RUN_ID=<run-id>`, then `RUN_URI=`. The run ID is a
lower-case ULID with its register record in the data lake; `--run-tag` is its label. The plan writes no record.

### 3. Read the result

`pai search show <RUN_ID> [--json]` prints the rank, the score (vector and keyword parts in hybrid mode), the clip's
S3 URI, its main tags, its `setup:` line (the window's cameras, vehicle, rig) and its caption. For an example it
names the excluded drive; for a filter alone, score `-` and `<K> of <matched> matching clip(s)`. A hit of a recording
with a passed verdict has a `nurec:` line (step 4). A PhysicalAI-AV hit
(an imported copy) shows its rank, score and URI only, also with `--json`: `pai ui` shows its caption and tags.
Scores have no threshold and compare only within one index and model.

### 4. Use the hits

- A `transfer` run of the top K: `pai pipeline run --search-run <RUN_ID> --k 5 --preset <preset>` (`pai-pipeline`).
  Each 4 s hit runs as the scene of `--clips-seconds` (4-20, default 10) around it, inside its drive.
- A NuRec scene around a hit of a recording of your own: the `nurec:` line of `pai search show` is the plan of
  `pai data ncore --drive <drive> --start-s <S> --duration-s 20 --src-region <data-lake-region>` (20 s with the hit
  in the middle, inside the drive), then `pai-ingest` (Convert a window).
- Another search like a hit: `pai search query --query-clip <hit key>`.
- A named set of chosen hits from one or more searches:
  `pai search save <name> --from <RUN_ID>:1,4,7 --from <RUN_ID>:2`. It bills nothing and saves a search of its own,
  so its `RUN_ID=` works with `pai search show`, `--search-run` and `pai-fiftyone search-load` on the desktop.

### 5. Keep the index current

The runtime only reads: new captions and tags reach the index only through `pai search embed` or one
`pai search query … --sync` on the instance. Pick the case:

- New captions, Bedrock writer (`[stages.search] tags`): the tags Lambda tags each new captions file by itself;
  `pai search tags --drive <drive>` tags a drive by hand or fills a backlog. Then `pai search embed`.
- New captions, caption-job writer (`[stages.captions] tags`): `pai launch caption --drive <drive>` (`pai-launch`)
  writes the tags; then `pai search embed`.
- A changed `tags_extension`, caption-job writer: plan
  `pai infra deploy PhysicalAiAutoIngest PhysicalAiAutoSearch PhysicalAiAutoSearchRuntime` (the runtime only if it is
  deployed), then `pai launch caption --drive <drive> --tags-only --max-clips 0` for each drive (without
  `--max-clips 0`, only the first windows of the drive) (it keeps the captions), then `pai search embed`.
- The tags plan stops with no caption that counts: plan `pai launch caption --drive <drive>` instead.
- A withheld caption still shows in a hit: `pai search embed` (or one `--sync` search) removes its caption and tags.
- A deploy changed the embedding pins: the new index is empty until `pai search embed`.
- A deploy of `PhysicalAiAutoSearch` changed the tag schema or the rules version: tag again, then `pai search embed`,
  or, without a GPU, `pai search query "<text>" --mode keyword --sync` (a CPU instance).
- A labelled index of `[stages.search] index_versions`: `pai search embed --index-version LABEL`.

`pai search embed` is one billed GPU Batch job; it refuses while another embed runs (`--force` overrides). Follow
its start with the `next: pai runs watch search/<RUN_ID>` line that it prints. Flags and detail (`--force`,
`--force-before`, which caption files count): [references/index-upkeep.md](references/index-upkeep.md).

### 6. Measure retrieval

1. The owner reads the hits and names the relevant ones.
2. Plan `pai search eval-set <name> --relevant <RUN_ID>:1,4 [--relevant <RUN_ID>:2] [--not-relevant <RUN_ID>:3]`
   (text searches and searches by example clip). The plan lists the queries and the next `v<NNN>`. The save prints
   `DATASET_REF=retrieval-eval/<name>@v<NNN>#sha256:<hex>`.
3. Plan `pai search eval <name>[@v<NNN>] [--index <full index name>] [-k 10]` (or the `DATASET_REF=` value). It runs
   on the search runtime only and prints Recall@1, Recall@K, MRR and NDCG@K with `RUN_ID=`.
4. Compare the runs (reads; `pai-flywheel`): `pai flywheel bench show <name>@v<NNN>` and
   `pai flywheel bench compare search-eval/<RUN_ID> search-eval/<RUN_ID> --subject <index> --subject <index>`.

Refused references, PhysicalAI-AV counts and comparing two pins:
[references/index-model.md](references/index-model.md#retrieval-evaluation).

## Add or extend the filters

A deployment's own tag values and `x_` fields need no code change: name a YAML file in `[stages.search] tags_extension`
of `pai.toml`, plan `pai infra deploy PhysicalAiAutoSearch PhysicalAiAutoSearchRuntime` (with `[stages.captions] tags`,
also `PhysicalAiAutoIngest`), then tag again. Every other change is code (`pai-develop`): read
[references/extend-filters.md](references/extend-filters.md).

## Troubleshooting

| Symptom | Read first | Then |
|---|---|---|
| `no search embed has built the live index …` | `pai status` | no embed yet, or none of these pins: plan `pai search embed` |
| `rejected` (runtime); a keyword or hybrid query fails (instance) | the time of the last `pai search embed` | the full-text fields build for some minutes after the first embed of an index: search again later |
| `denied` (runtime) | the plan's path line | plan `pai infra deploy PhysicalAiAutoSearch PhysicalAiAutoSearchRuntime` (the runtime role's grant on the indexes) |

Every other symptom: [references/troubleshooting.md](references/troubleshooting.md).

## Skill rules

- The instance path, `pai search embed` and `pai search tags` (Bedrock calls) bill; a runtime query bills seconds.
- The query text takes no control characters or line breaks (the CLI refuses them).
- Clips of customer drives and their captions are personal data: hits stay in the data lake and the artifacts
  bucket. Do not copy hit videos to this machine, and keep captions and tags out of tracked files. Variants made from
  hits stay in the artifacts bucket and on the desktop.
- Put only the ranks that the owner named into `--relevant` and `--not-relevant`; never your own or a model's
  judgment.
- Name tag values in this repository's words; never take values or wording from another project's taxonomy.

## References

- Read [references/index-model.md](references/index-model.md) when you need how the index works: the query paths,
  the two tag writers, which captions count, index versions, filter fields, eval detail, limits, upstream skills.
- Read [references/index-upkeep.md](references/index-upkeep.md) when you plan tags, an embed, a `--sync` search, a
  labelled index or a re-index after a deploy.
- Read [references/extend-filters.md](references/extend-filters.md) when the owner asks to add a tag value, a field,
  a setup field or a camera.
- Read [references/troubleshooting.md](references/troubleshooting.md) when a query, tags run, embed or eval fails.
- The guide: [docs/search-tools.md](../../../docs/search-tools.md), with the search runtime in
  [its section](../../../docs/search-tools.md#the-search-runtime).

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
