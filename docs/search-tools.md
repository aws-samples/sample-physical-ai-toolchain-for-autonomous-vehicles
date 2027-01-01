<a id="stage-4-clip-search"></a>
# Clip search

Search your drives by text ("a cyclist at night in the rain") or by an example clip. This page shows how to build the
index, search it, tag the clips and measure the results. The search uses NVIDIA Cosmos Embed
(`nvidia/Cosmos-Embed1-448p`) and Amazon S3 Vectors.

| To | Run |
|---|---|
| Add new clips to the index | [`pai search embed`](#pai-search-embed-build-the-index) |
| Search by text, by example or by filter | [`pai search query`](#pai-search-query-text-query-over-the-clip-index) |
| See a result again | `pai search show <run-id>` |
| Keep a set of hits | [`pai search save`](#pai-search-save-a-named-set-of-hits) |
| Make variants of the best hits | [`pai pipeline run --search-run <run-id>`](#search-then-generate) |
| Search without a search instance for each query | [The search runtime](#the-search-runtime) |
| Tag the clips, so that you can filter by weather or traffic | [The two writers of the tags](#the-two-writers-of-the-tags) |
| Measure how well the search finds clips | [`pai search eval`](#retrieval-evaluation-pai-search-eval-set-and-pai-search-eval) |

## Turn it on

Set `[stages.search] enabled = true` in `pai.toml`, and deploy the stack:

```bash
pai infra deploy PhysicalAiAutoSearch
```

The search runs in the data-lake region. If your GPU region is another one, give `--src-region <data-lake region>` to
the search commands. For the costs and billing guards, see [cost-model.md](cost-model.md#summary) and
[limits.md](limits.md#stages-14).

Third-party licences apply, [NVIDIA's dataset terms](../THIRD_PARTY_LICENSES.md#nvidia-dataset-terms) in particular.

## `pai search embed`: build the index

**Deleted vectors.** Each embed deletes, from every index, the vectors of the clips that are not in the data lake.
With no clips in the data lake, it deletes nothing.

Run this after each import or upload. It embeds the clips without a vector, and the changed clips, in one GPU Batch
job. A job costs under $1 for a few drives:

```bash
pai search embed
```

Check: `pai runs watch search/<run-id>` ends with `exit=0`. While it runs, its `progress` lines and
`pai runs show search/<run-id>` give the new clips done of all, the clips per minute, the estimated end and the
skipped and refused clips; the run page of `pai ui` shows them as a bar. They come from `progress.json` in the run's
folder, which the job replaces after each group of clips. After a stop they give the clips left.

A run stops after `[stages.search] embed_stall_minutes` (default 60) without progress, or after `embed_timeout_hours`
(default 24). It keeps its vectors, and the next embed does the rest.

## `pai search query`: text query over the clip index

Search by text:

```bash
pai search query "rainy night pedestrian crossing"
```

Check: the output lists the rank, score, S3 URI, tags and caption of each hit. For an NVIDIA PhysicalAI-AV hit, it
lists only the rank, scores and clip key, and `pai ui` shows its caption and tags.

| To | Add |
|---|---|
| Get more or fewer hits (default 10) | `-k <n>` |
| Keep only the clips with some tags | `--filter "tag_weather=rain\|snow,tag_has_pedestrians=true"` |
| Keep only the clips of one camera | `--camera <camera>` |
| Search by an example clip, in place of the text | `--query-clip clips/<…>.mp4`. `--same-drive` also shows hits from the drive of the example |
| Search only by meaning, or only by the words of the caption | `--mode vector`, or `--mode keyword`. The default for a text, `hybrid`, does both |
| List matching clips without a ranking | `--filter` or `--camera`, and no text. It lists the first `-k` clips and counts all matches |

A keyword or hybrid search fails for some minutes after the first embed of an index. Search again later.

### Filter by camera and setup

In a filter, `|` is OR and `,` is AND. You can filter by tag, and by the setup of a clip: `camera`, `camera_set` (the
cameras of its time window), `source` (for example `nuscenes`), `vehicle` and `rig` (the sensor setup):

```bash
pai search query "lane change" --camera camera_front_wide_120fov --filter "rig=<rig>"
```

`rig=<rig>` finds every revision of the rig, and `rig=<rig>-r01` one revision. An imported dataset has no `rig` or
`vehicle`, so filter it by `source`.

## `pai search save`: a named set of hits

Choose the hits to keep by their ranks. `--from` names a search and the ranks:

```bash
pai search save rainy-nights --from <run-a>:1,4,7 --from <run-b>:2
```

A set holds at most 200 clips from 20 searches, and bills nothing. It gets its own run ID, so `pai search show`,
`pai pipeline run --search-run` and `pai-fiftyone search-load` read it.

## Search, then generate

This runs NVIDIA Cosmos on the top hits of a search. It needs `[stages.orchestration] enabled = true` in the GPU
region. If your data lake is in another region, give `--src-region <data-lake region>` to both `pai pipeline` commands.

**Private data.** Keep the clips of your recordings and their variants in the private buckets. Ask your legal team how
data-protection law applies.

1. Search. The start prints `RUN_ID=<id>`.

   ```bash
   pai search query "rainy night pedestrian"
   ```

2. Without `[storage] data_lake_read = true`, copy the clips of each drive in the hits to the GPU side:

   ```bash
   pai data sync-clips --drive <drive-id>
   ```

3. Start the Cosmos run of the top hits. The plan prints the job-hour cap ([cost-model.md](cost-model.md#per-run)).
   `--k` sets the hits (default 5, at most 20), and `--clips-seconds` the seconds around each hit (default 10).

   ```bash
   pai pipeline run --search-run <id>
   ```

4. After the execution ends, write its summary:

   ```bash
   pai pipeline summary <execution>
   ```

**Use only accepted samples.** Use the samples with `verdict: "accept"`, not `ok` alone. With
`quality_gate_enforced: false`, `accept` means only that no enforced check failed. A training set made from variants
must check the drive of each sample against its split.

## The search runtime

Without the runtime, each query starts a search instance. With it, `pai search query` calls an Amazon Bedrock AgentCore
Runtime in the data-lake region's VPC, and the answer comes in seconds.

**Billing.** The runtime bills only while a query's session is open, until 5 minutes idle. Its snapshot can bill once
for each runtime version. Each image version stays in the CDK asset repository until `cdk gc` deletes it.

1. Make sure that Cosmos Embed is in the shared cache. A default `pai cache fill` includes it. To fill only this model:

   ```bash
   pai cache fill --models cosmos_embed1_448p --fill models
   ```

   Check: `pai cache status --build <id>` shows `SUCCEEDED`.

2. Find a subnet that the runtime can use. If the output lists none, the runtime cannot run in that account and region:

   ```bash
   pai preflight
   ```

   Check: a `search runtime: ingest private subnet <n>` line shows `PASS`.

3. Make sure that your Docker can build `linux/arm64` images.
4. Set the runtime in `pai.toml`, with the number of that subnet:

   ```toml
   [stages.search-runtime]
   enabled = true
   subnet = 0
   ```

5. Deploy it. If your GPU region is not the data-lake region, follow
   [multi-region.md](multi-region.md#lineage-runs-and-the-search-runtime) for this step.

   ```bash
   pai infra deploy PhysicalAiAutoSearchRuntime
   ```

The caller needs `bedrock-agentcore:InvokeAgentRuntime`. To use a search instance for one query, add `--no-runtime`.

| If | Do |
|---|---|
| The deploy rolls back | Check the subnet's path to S3. Then run the fill of step 1 again with `--force` |
| The runtime answers `denied` or `index_missing` after a deploy made the index again | Deploy both search stacks, then run `pai search embed` |
| [Check 4](#checks-after-deployment) does not show `requireMMDSV2` as `true` | Destroy the runtime (`npx cdk destroy PhysicalAiAutoSearchRuntime --exclusively`, [teardown.md](teardown.md#3-destroy-stacks-with-out-of-band-resources-first)), then set `enabled = false` |

## Captions and tags in the index

The search reads captions and tags from the index, not from the files next to the clips. When they change, sync them.
The embed and each query on a search instance do this. The runtime does not. To sync at low cost, run:

```bash
pai search query "<text>" --mode keyword --sync
```

## The two writers of the tags

A clip's search tags come from one of two writers. Turn on only one: the synth stops when both are on.

| | The caption job | The Bedrock tags Lambda |
|---|---|---|
| Setting | `[stages.captions] tags = true` | `[stages.search] tags = true` |
| Deploy | `PhysicalAiAutoIngest` | `PhysicalAiAutoSearch` |
| Model | NVIDIA Cosmos Reason (`nvidia/Cosmos-Reason1-7B`), text only | `tags_model` |
| Cost | GPU seconds in the caption job | Bedrock tokens per clip and camera |
| Tag a drive again | `pai launch caption --drive <drive> --tags-only` | `pai search tags --drive <drive>` |

To change the writer, set the old one's setting to `false` and deploy its stack first. Then turn on the other.

### Checks of the caption job's tags

After you deploy `PhysicalAiAutoIngest` with `[stages.captions] tags = true` (you pay for the run and the embed):

1. The `tags:` line of the `pai launch caption --drive <drive>` plan names the caption job. Start it, then run
   `pai search embed`.
2. `tags_failed` in the job's summary and the `errors` of the tags files show the failures.
3. The `ungrounded` entries show the tags that the job removed.
4. `pai search query "<text>" --filter …` finds the tagged clips.

## `pai search tags`: tags from Amazon Bedrock

**Data sent to Bedrock.** The Lambda sends the captions of your recordings to Amazon Bedrock in the region, or in the
geography of a cross-region profile. Before you set `tags = true`, make sure that you can send them, and get model
access.

1. Set the writer. `tags_model` is optional ([pai.example.toml](../pai.example.toml)):

   ```toml
   [stages.search]
   tags = true
   tags_model = "<inference profile ID>"
   ```

2. Deploy it. From then on, the Lambda tags each captions file when it arrives:

   ```bash
   pai infra deploy PhysicalAiAutoSearch
   ```

3. Tag the drives that you already have. `--force` tags every clip again:

   ```bash
   pai search tags --drive <drive-id>
   ```

To turn the writer off later, set `tags = false`, because a deploy without the line stops. A failed clip gets an
`errors` entry in its tags file, and events that still fail go to the `TagsFailed` SQS queue.

### A tag extension

Add your own tag values and fields with a tag extension. It extends the schema
`containers/search_tags/tag_schema_v2.json`.

**Sensitive attributes.** A value or field must not label the race, ethnicity, gender, age, health or another
sensitive attribute of a person. The synth does not check the meaning. For PhysicalAI-AV, see also its licence in
[THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md).

1. Write a YAML file. A field has the kind `enum`, `multi`, `bool` or `text`, and its name starts with `x_`. Each
   value and field has a one-line description:

   ```yaml
   values:
     tag_road_type: {farm_track: an unpaved track between fields}
   fields:
     x_forklift: {kind: bool, description: a forklift is visible}
   ```

   It can hold 8 fields, 16 values for each field and 64 added values in total.

2. Name the file in `pai.toml`, relative to the checkout:

   ```toml
   [stages.search]
   tags_extension = "tags.extension.yaml"
   ```

3. Deploy both search stacks, and `PhysicalAiAutoIngest` when the caption job writes the tags.
4. [Tag the stored captions again](#tag-the-stored-captions-again). Then filter with `--filter "x_forklift=true"`.

### Tag the stored captions again

After a change of the schema or the extension, the tagger treats each clip as changed:

1. Test the change on one drive first. A Flywheel Ops labeller approval names the digest of the schema and extension.
2. Tag each drive again with the command of [its writer](#the-two-writers-of-the-tags). With `--tags-only`, add
   `--max-clips 0` to tag every window.
3. [Sync the index](#captions-and-tags-in-the-index).

## Retrieval evaluation: `pai search eval-set` and `pai search eval`

Measure how well the search finds the clips that you want. The eval needs the [search runtime](#the-search-runtime).

1. Search, and judge the hits. An eval set holds your judgments. Each write makes a version under
   `datasets/retrieval-eval/` of the data lake:

   ```bash
   pai search eval-set own-failures --relevant <run-id>:1,4 --not-relevant <run-id>:2
   ```

   To compare two indexes, judge hits of both, because a set from one index favours it.

2. Run the eval. `--index <name>` takes a [labelled index](#index-versions):

   ```bash
   pai search eval own-failures
   ```

3. Read the Recall, Precision, F1, MRR and NDCG of each index. A hit that you did not judge counts as not relevant:

   ```bash
   pai flywheel bench show own-failures@v<NNN>
   ```

## Index versions

**Deleted index.** After a pin upgrade of Cosmos Embed, the next deploy of `PhysicalAiAutoSearch` deletes the old index,
its labelled indexes and their vectors. Run the evals that you need on it first, then deploy and run `pai search embed`.

A labelled index is a second index of the same model, for example to compare a caption change:

1. Name up to 4 labels in `pai.toml`, then deploy both search stacks:

   ```toml
   [stages.search]
   index_versions = ["captions-v2"]
   ```

2. Fill it with `pai search embed --index-version captions-v2`.
3. Search it with `--index clips-cosmos-embed1-<version>-captions-v2`. To keep its old tags after a tag change, add
   `--no-sync`.

## Checks after deployment

After `pai infra deploy PhysicalAiAutoSearch PhysicalAiAutoSearchRuntime` (you pay for checks 2, 3, 5 and 6):

1. `pai smoke` shows the index `clips-cosmos-embed1-<version>` and its `vector-*` keys.
2. `embed.log` of `pai search embed` shows `vectors written`.
3. `pai search query "<text>" --runtime` prints a `search (runtime)` line, and `--sync` answers on an instance.
4. `aws bedrock-agentcore-control get-agent-runtime --agent-runtime-id <id>` shows `READY`, one subnet and
   `requireMMDSV2` as `true`. The runtime's log shows no request to the Hugging Face Hub.
5. With `--runtime`, each mode, `--query-clip` and a filter return hits.
6. `pai search query "a vehicle driving through an urban street" --runtime --mode vector -k 3` returns the top 3
   clips of the embed's `search_result.json`.

## Cosmos Dataset Search on the desktop

NVIDIA Cosmos Dataset Search (CDS) is a second search tool. It runs on the GPU desktop, and costs only the desktop's
hours and its EBS volume. It uses `nvidia/Cosmos-Embed1-224p`, so its scores differ from those of the index. For
its GPU types, API port, licences and the data that `pai-cds purge CONFIRM=1` deletes, see
[desktop.md](desktop.md#cosmos-dataset-search-cds).

Run these commands on the desktop:

1. Install CDS once for each desktop, then start it. `pai-install cds` builds the images only after you accept its
   licence notice. For [question 1](design/desktop-search-and-labels.md#licence-and-deployment-questions), give your
   legal team the text of `http://localhost:8000/v1/license` in the `cosmos-embed` container.

   ```bash
   pai-install cds
   pai-cds up
   ```

2. Create a collection on `http://localhost:8890/v1/docs` (`POST /v1/collections`). Point the `cds` CLI
   (`~/src/cosmos-dataset-search/.venv/bin/cds`) at `http://localhost:8890`.
3. Sync the clips of a prefix. Give `COLLECTION` on the first sync only. Without `[storage] data_lake_read = true`,
   first run `pai data sync-clips --drive <drive>`. The sync needs free space on `/` for two copies of the clips, plus
   `CDS_MIN_FREE_GB` (default 20).

   ```bash
   pai-cds sync PREFIX=clips/source=<s>/drive_id=<drive>/ COLLECTION=<collection-id>
   ```

4. Search the clips. `K=<n>` sets the hits (default 10):

   ```bash
   pai-cds search "rainy night pedestrian crossing"
   ```
