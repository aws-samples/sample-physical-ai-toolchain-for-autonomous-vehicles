# IDP Deploy Order

Extracted from the [Deploy Guide](../DEPLOY.md) for quick reference.

---

The deploy order is dictated by the cross-module SSM parameter graph: every module that
consumes `/idp/<upstream>/*` **at deploy time** must be deployed after its upstream publisher.
This reflects the **orchestrated (full-pipeline)** path; standalone deploys (raw `cdk deploy`
per module README) relax these edges — see each module's *Standalone Deployment* section.

**Order:** `curate` -> `ncore` -> { `nurec`, `autolabelling`, `transfer` } -> `alpasim` -> `fiftyone`

- **curate** is the pipeline root — publishes AOSS endpoints + buckets. No IDP upstream.
- **ncore** consumes `curate` AOSS params + `/idp/curate/source-bucket`; publishes
  `/idp/ncore/output-bucket`, `input-bucket`, SFN ARN.
- **autolabelling** consumes `/idp/ncore/output-bucket` at deploy time.
- **nurec** and **transfer** have **no deploy-time dependency on ncore** — they read from
  their own input buckets, into which FiftyOne's triggers stage NCore output at runtime.
  They are ordered after ncore only as a convention (data-flow), not a deploy requirement.
- **alpasim** consumes `/idp/nurec/output-bucket`, `/idp/curate/output-bucket`, and
  `/idp/curate/aoss-collection-arn` at deploy time (the AOSS read is skippable via
  `-c alpasim:skip_aoss=true`).
- **fiftyone** deploys last — it reads a broad set of `/idp/curate/*`, `/idp/ncore/*`,
  `/idp/nurec/*`, and `/idp/transfer/*` params at deploy time (it is the aggregation point).

## Dependency Graph

```mermaid
graph LR
    curate[curate<br/>AOSS + buckets]
    ncore[ncore<br/>output/input buckets]
    nurec[nurec<br/>own input bucket]
    autolabelling[autolabelling]
    transfer[transfer<br/>own input bucket]
    alpasim[alpasim<br/>quota-blocked]
    fiftyone[fiftyone]

    curate --> ncore
    ncore --> autolabelling
    curate --> alpasim
    nurec --> alpasim
    curate --> fiftyone
    ncore --> fiftyone
    nurec --> fiftyone
    transfer --> fiftyone
```

> nurec and transfer intentionally have **no** inbound deploy-time edge from ncore
> (decoupled — staging is handled at runtime by FiftyOne).

## ASCII Fallback

```
  curate --> ncore --> autolabelling
  curate --------------------------> alpasim   (also needs nurec output; quota-blocked)
  nurec ----------------------------> alpasim

  nurec, transfer:  deploy standalone (own input buckets; FiftyOne stages at runtime)

  curate + ncore + nurec + transfer --> fiftyone   (deployed last; reads all)
```

## Reverse Order (for destroy)

`fiftyone` -> `alpasim` -> `transfer` -> `autolabelling` -> `nurec` -> `ncore` -> `curate`
