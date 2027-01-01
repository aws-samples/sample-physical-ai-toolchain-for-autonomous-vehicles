# Stage 4 search (containers/search)

The code of the clip search on the Amazon S3 Vectors index of `PhysicalAiAutoSearch`
([ADR-010](../../docs/adr/ADR-010-search-on-s3-vectors.md)). For the operator guide, see
[docs/search-tools.md](../../docs/search-tools.md).

| File | What it does |
|---|---|
| `run_embed.sh` | The runner of `pai search embed`. It embeds the clips without a vector and the changed clips, syncs the captions and tags, and deletes the vectors of clips that the data lake does not hold |
| `run_query.sh` | The runner of `pai search query` on a search instance |
| `query.py` | The caption and tag sync and the searches, for the instance and the search runtime |
| `clip_index.py` | The clip key, the metadata, the filter and the hybrid fusion |
| `index_version.py` | The names of the live and labelled indexes |
| `vector_index.py` | The S3 Vectors operations |
| `embed_progress.py` | The `progress.json` of an embed run: the job writes it after each group of clips, `pai runs show` and `pai runs watch` and `pai ui` read it |
| `metrics_calculator.py` | The metrics of `pai search eval`, from the NVIDIA Cosmos Dataset Search accuracy harness with the changes that [NOTICE](NOTICE) lists |
| `cosmos_embed.py` | Loads NVIDIA Cosmos Embed (`nvidia/Cosmos-Embed1-448p`), so clips and queries get the same model and preprocessing |
| `stage4_search.py` | A local CPU caption search, for comparison |
