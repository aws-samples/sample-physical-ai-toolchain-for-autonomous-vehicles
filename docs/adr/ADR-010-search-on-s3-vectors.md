# ADR-010: Stage 4 searches an Amazon S3 Vectors index, with weighted hybrid scoring

**Status:** Accepted

## Context

Stage 4 follows the [AWS reference architecture](../../README.md#architecture). The search needs nearest-neighbour
queries with metadata filters, keyword queries on the captions and a hybrid of the two, with no standing cost. Amazon
S3 Vectors has no hourly charge ([S3 pricing](https://aws.amazon.com/s3/pricing/)).

## Decision

- `PhysicalAiAutoSearch` holds one vector bucket, with the index of NVIDIA Cosmos Embed (`nvidia/Cosmos-Embed1-448p`)
  and one index for each label in `[stages.search] index_versions`.
- A KMS key of the stack encrypts the bucket. IAM grants each role only its indexes, and the search runtime only
  reads.
- The full-text fields are `caption` and `tag_description_one_line`, and the tags are metadata filters.
- Hybrid search scales each side to its best score and ranks by 0.6 × vector + 0.4 × keyword.
- The stack needs no `--allow-standing-cost`. It bills for its KMS key and the index storage.

## Consequences

- Keyword and hybrid searches fail until the full-text fields build, after the first embed.
- A delete of the stack deletes the index. To make it again, deploy `PhysicalAiAutoSearch`, then run
  `pai search embed`, and `pai search embed --index-version <label>` for each labelled index.

## Alternatives considered

- **An Amazon OpenSearch Service domain.** It bills each hour.
- **The built-in hybrid search of S3 Vectors.** Its fusion has no weights.

For the search commands, see [search-tools.md](../search-tools.md).
