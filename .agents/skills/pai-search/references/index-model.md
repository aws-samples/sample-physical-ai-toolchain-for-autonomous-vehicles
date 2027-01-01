# How the clip index works

Read this file when you need the background of a search: the two query paths, the two writers of the tags, which
captions count, the index versions, the filter fields, the detail of a retrieval eval, the limits, or the upstream
NVIDIA skills. Paths are relative to the repository root.

## The two query paths

- `pai search query` calls `bin/search.sh query`. It answers from the search runtime (an AgentCore Runtime, seconds)
  when the runtime is deployed, else from a billed search instance.
- The result is `result.json` in the folder `s3://<data-lake>/runs/stage=search-query/dt=<dt>/run_id=<RUN_ID>/`.
  `pai search show` prints it.
- `pai search tags` (Bedrock tags per clip `<camera>.captions.json`) and `pai search embed` (Cosmos Embed,
  `nvidia/Cosmos-Embed1-448p`, into the S3 Vectors index) keep the index current.
- The runtime's log group holds no query text.

## The two writers of the tags

The tags have two writers, one at a time (the synth refuses both):

- The Bedrock tags Lambda: `[stages.search] tags`, `pai search tags`.
- Cosmos Reason (`nvidia/Cosmos-Reason1-7B`) in the Stage 3b caption job: `[stages.captions] tags`. The
  caption job writes `<camera>.tags.json` after each caption, with no Bedrock call.
  `pai launch caption --drive <drive> --tags-only` tags a drive again from its stored captions, and its plan's `tags:`
  line names the deployed writer.

The files of both writers have the same shape and schema (`docs/search-tools.md` "The two writers of the tags").

## Only captions that count

- The caption job stores a caption only after the Cosmos text guardrail passes it, else a withheld record (its
  verdict, no text).
- The index, the tag function and `pai search tags` take a caption and its tags only through `caption_text` and
  `tags_count` of `stacks/layout.py` (`docs/design/cache-fill.md` D11). So a withheld record counts as no caption.

## Index versions

- The index is versioned: `clips-cosmos-embed1-<version>`. The version is the contract digest of the pinned model,
  its revision and the preprocessing.
- A pin upgrade gets a new index: the next deploy of `PhysicalAiAutoSearch` makes it, and vectors never mix. The
  embedding and caption models are pinned in `pins/` (`pai pins show <name>`).
- A label of `[stages.search] index_versions` adds a second index of the same contract:
  `pai search embed --index-version LABEL` fills it, and `pai search query --index` searches it
  (`docs/search-tools.md` "Index versions"). `--index` of `pai search query` and `pai search eval` takes the full name,
  `clips-cosmos-embed1-<version>-<label>`; the eval plan refuses an index that no finished `pai search embed` built.

## Filter fields

- `--filter` field names and values come from `containers/search_tags/tag_schema_v2.json` with the deployment's
  extension (`[stages.search] tags_extension`: `x_` fields), plus the setup fields of `clip_index.SETUP_FIELDS`.
- Text and `tag_timeline` are not filter fields.
- A video drive and a drive with a rig file of its own have no `rig` (and a `vehicle` only with the upload's
  `--vehicle`). An imported dataset has neither: filter it by `source`.
- The setup fields and their sources: `docs/search-tools.md` "Filter by camera and setup".

## Retrieval evaluation

- `pai search eval-set` saves the owner's judgments of hits (text or example searches) as a dataset version. The save
  prints `DATASET_REF=retrieval-eval/<name>@v<NNN>#sha256:<hex>`, the version by its content.
- `pai search eval` takes `<name>`, `<name>@v<NNN>` or that reference. It refuses other manifest bytes, and a
  `REVOKED` version never opens.
- It scores an index on the set through the search runtime, one call per query, seconds each. The metrics are adapted
  from the harness of Cosmos Dataset Search (NDCG@K over every relevant hit; `docs/search-tools.md` "Retrieval
  evaluation").
- On PhysicalAI-AV clips (also an imported copy) it prints only the counts: the values are in `pai ui`.
- It runs on the search runtime only, so it scores the indexes of the runtime's model, with the same search as
  `pai search query` (the weighted hybrid, vector, keyword, example).
- To compare two embedding pins, run the eval before and after the pin change. The deploy of the new pin deletes the
  old index, so the eval of the old one comes first.
- A set made from the hits of one index favours that index.

## Limitations

- The runtime never syncs captions or tags into the index. After `pai launch caption` or `pai search tags`, run
  `pai search embed` or one `--sync` search before you rely on the new tags. Until that sync, the index keeps the
  caption of the last sync, also for a clip whose caption file became a withheld record.
- Query by example needs a clip that the last embed indexed. The own-drive rule works on drive names only.
- No minimum score: cosines compare only within one index and model. The desktop's Cosmos Dataset Search uses another
  embedding size, so its scores and neighbours differ.

## Upstream NVIDIA skills

- [cdf-curation-and-retrieval](https://github.com/NVIDIA/skills/tree/main/skills/cdf-curation-and-retrieval): Cosmos
  Dataset Search ingest and search, Cosmos Curator and embedding handoffs.
- [cdf-autonomous-vehicle-dataset-generation](https://github.com/NVIDIA/skills/tree/main/skills/cdf-autonomous-vehicle-dataset-generation):
  NVIDIA's find-similar-clips-then-generate workflow for driving data.
- [cdf-auto-labeling](https://github.com/NVIDIA/skills/tree/main/skills/cdf-auto-labeling): VLM captioning stages.
