# Design: the cache fills and the text check of the captions

This record covers both sides of `pai cache fill`, the caption image and the caption job's text check. To run a fill,
see [Fill the cache](../deploy-and-run.md#4-store-the-tokens-and-fill-the-cache).

## Layouts

`PhysicalAiAutoCacheFill` (`[tools.cache-fill] enabled`) is the GPU side, in each GPU region.
`PhysicalAiAutoLakeCacheFill` is the data-lake side, in the data-lake region in every layout.

## Decisions

### D1. One script for both sides

`scripts/cache_fill.sh` fills either side (`SIDE=gpu|lake`) from its own list in `pins/cache.json`, so one script and
one source of pins serve both sides.

### D2. The data-lake stack

The data-lake side is a stack of its own, because a second `PhysicalAiAutoCacheFill` cannot share a region and a
project name with the first. While a caption path is on, the synth refuses `[tools.lake-cache-fill] enabled = false`,
because every caption job would stop without the word lists.

### D3. The word lists in one tar

The data-lake build writes only `blocklist/` of `nvidia/Cosmos-Guardrail1`, the part that the text check reads, as
one tar in one PUT. So no reader sees half a list, and the grants name one key. The token's account must accept the
licence first.

### D4. Fill markers

Each build writes `cache-fill/markers/<key>@<rev>` after the content, so on both sides a marker means a complete copy.

### D5. The caption image

The data-lake build makes `pai-auto/cache/caption` with the environment of the text check, and no weights, word
lists, data or token. So a Batch caption job gets that environment from one pull, not from a setup at run time. A
destroy of `PhysicalAiAutoIngest` deletes the image, and the next fill bills a new build.

### D6. Exact grants

`LakeCacheFillRole` names exact object keys and its own log group, key and secret. A pin change moves the keys, and
the next deploy moves the grants. `pai pins show NAME` names each stack whose grants a change moves.

### D7. A secret in each region

`LakeHfToken` is the data-lake twin of `HfToken`, so each build reads a secret of its own region. `pai secrets set hf`
writes both, which keeps them equal. A destroy of `PhysicalAiAutoLakeCacheFill` deletes the secret.

### D8. Plan and status

`pai cache fill` plans and starts every deployed side in one command. A whole fill starts one build each for the
NVIDIA Cosmos Curator, NVIDIA Omniverse NuRec and scenario images that ECR lacks, so each has its own timeout and result
and does not stop the models.

### D9. The caption job checks every text before it stores it

The job sets up the text check before the caption model loads, so the two never share the GPU, and a failed setup
stops the job with exit 3. The setup downloads `Qwen/Qwen3Guard-Gen-0.6B` with no token, so the caption hosts need
egress to huggingface.co.

### D10. What the job stores

A caption that does not pass becomes a withheld record at the same key, so the roles need no delete grant. A tags
entry that does not pass gets no tags. The logs hold no text. The old caption stays in the data lake for
`[storage.lifecycle] datalake_noncurrent_days`, in search until `pai search embed`, and in a
`pai data sync-clips` copy until the next copy. The tags Lambda (`[stages.search] tags`) does not check its tag values.

### D11. A caption counts only with its pass

`caption_text` of `stacks/layout.py` gives a caption only with the verdict `pass` and no `withheld`, and `tags_count`
counts tags only beside such a caption. Every reader (the search index, the tags, the counts) uses them, so a text
that did not pass reaches none.

### D12. The readers

The caption plan stops when the deployed `lake_cache_manifest.json` or caption image tag is not the checkout's render
(it names `pai infra deploy PhysicalAiAutoIngest`), or when the tar or image is missing (it names the `pai cache fill`
line), because the job stores no caption without them.

### D13. The caption hosts' driver

The caption compute environments take the newest ECS GPU AMI at each infrastructure update, because they would else
keep the AMI of their creation day, with a driver too old for the image's CUDA group. The job stops with exit 3 on a
driver that is too old.

### D14. cdk-nag

`stacks/nag.py` gives the reason of each suppression of the data-lake fill, and `tests/test_synth.py` runs cdk-nag
with and without the caption image.

### D15. What bills

`PhysicalAiAutoLakeCacheFill` bills its secret and, with `[global] secrets_key`, its key while it exists. Each fill
bills CodeBuild minutes, and the caption image bills ECR storage ([what bills](../cost-model.md)).

### D16. The deploy order

Deploy `PhysicalAiAutoBase`, `PhysicalAiAutoIngest` and `PhysicalAiAutoLakeCacheFill`, run `pai secrets set hf`, and
let the data-lake build of `pai cache fill` end before the first upload, because a caption job before the fill stores
nothing. A deploy of `PhysicalAiAutoIngest` that moves the caption image tag opens this window again, until the next
fill ends. Caption the drives of that window with `pai launch caption --drive <drive>`.

<a id="nurec-images"></a>

### D17. The NuRec images

`pai cache fill` builds the NuRec images from a pinned commit of [NVIDIA/NuRec](https://github.com/NVIDIA/NuRec), its
Apache-2.0 source, and needs no NGC key. They build on NVIDIA's Ubuntu base image and hold NuRec's model files, so
they stay in the private ECR of their region, and `pai desktop image` removes them before an AMI
([licence notes](../../THIRD_PARTY_LICENSES.md)). Move `NUREC_SRC_REF`, `NUREC_DEV_DEPS` and `NUREC_RUN_BASE_DIGEST`
together. The pinned NuRec needs NVIDIA driver R580 or later.

## Checks after deployment

1. `pai cache status` shows a build of each deployed side, and `pai setup` shows the data-lake marker, tar and image.
2. The first caption log has `text guardrail: ready` and no `text guardrail: FAIL` or `FAIL: text guardrail` line.
3. In a region without the NuRec images, the build log of `pai cache fill --fill nurec` has a `[nurec] pushed` line
   for each image. It bills a CodeBuild build on `BUILD_GENERAL1_XLARGE`.
