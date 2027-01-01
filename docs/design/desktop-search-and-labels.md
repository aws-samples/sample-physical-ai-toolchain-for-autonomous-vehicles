# Design: desktop search and labels

This record covers NVIDIA Cosmos Dataset Search (CDS), CVAT, the FiftyOne review and `pai-mcap`, which run on the GPU
desktop and add no stack. For the steps, see
[search-tools.md](../search-tools.md#cosmos-dataset-search-on-the-desktop) and
[autolabel.md](../autolabel.md#review-in-cvat-and-evaluation).

## Design

### D1. One Compose guard

`compose_guard.py` applies each stack's [policy](#interfaces-and-contracts) to the resolved config of the pinned
upstream file, and publishes ports on `127.0.0.1` only. It checks the config that runs, so the upstream files stay
unpatched.

### D2. No AWS credentials

Before a container starts, the start blocks the stack's bridge from the instance metadata service and checks it. The
desktop's IMDS hop limit is 2, so without the block a container could use the desktop role.

### D3. The CDS build

`pai-install cds` builds CDS at `CDS_COMMIT` with the blueprint's `make build-docker`, and pushes no image.
It installs nothing before the operator accepts the notice (D15), because the Cosmos Embed terms need a decision
([question 1](#licence-and-deployment-questions)).

### D4. CDS persistence

The CDS index stays in Docker volumes after `pai-cds down`, so a restart does not embed every clip again.
Only `pai-cds purge CONFIRM=1`, `pai desktop image` and termination delete it. `pai-proxy` answers only
`Host: localhost` and `Host: localstack`.

### D5. Clips in

`pai-cds sync` copies the clips to the host as the desktop role, and stages them in LocalStack, so the containers need
no AWS credentials (D2). The ingest from the bucket root makes `metadata.filename` the clip key.

### D6. GPU sharing

`pai-cds` keeps the blueprint's GPU settings and adds no GPU memory cap. Its `~/pai-cds/logs/gpu-memory.log` gives
the memory of each container, the figures for a cap.

### D7. FiftyOne operators

The plugin checks each value against the `pai_commands.py` allowlists. A billed operator waits for Start in a dialog on
the desktop's screen, which a browser page cannot answer. "Generate variants" runs `pai pipeline run --clips`, so it
adds no permission and no second start path.

### D8. Brain on the CDS vectors

"Clip similarity (Brain)" uses only the Cosmos Embed vectors of CDS (`ce1_224p`), so FiftyOne Brain downloads no
model. Its map is t-SNE, because scikit-learn comes with FiftyOne.

### D9. CVAT

CVAT runs at its pin on `127.0.0.1:8080` only, without analytics and with sign-up blocked. Its
[policy](#interfaces-and-contracts) removes traefik's Docker socket, so `pai-cvat-rules.yml` holds the routes, and
whoever changes the pin copies them again from upstream.

### D10. CVAT login

CVAT keeps its own login, with a `pai-admin` password per boot. CVAT has no port forward, because its pages would
put point clouds and images derived from NVIDIA PhysicalAI-AV into your computer's browser cache (question 12).

### D11. Review and evaluation

`review` sends frames only to the desktop's CVAT, because FiftyOne's CVAT backend defaults to CVAT's hosted service.
`review-load` loads nothing until every job is `completed`. FiftyOne's oriented-IoU mAP does not compare with training's
axis-aligned mAP.

### D12. Reviewed labels

`labels-export` keeps only the frames tagged `reviewed`, so unreviewed frames do not teach "no object". Only operator
credentials write `datasets/`, so the operator's copy to `datasets/labels/` is the review step, and the training role
needs no IAM change. Training refuses a set reviewed at another `HF_REVISION`.

### D13. The MCAP export

`pai-mcap` uses the frame extraction of `pai-fiftyone load`, so its frames match FiftyOne's. It writes no world poses
or geo positions, because a map panel loads public tiles whose requests name the area (`tests/test_repo_hygiene.py`).

### D14. Desktop image

`pai desktop image` deletes the CVAT reviews, the CDS index, clip copies and build images, and the Cosmos Embed
weights. The image goes to the next person who launches it, and the licence notes keep NGC images and weights out.

### D15. Licence notice

`pai-install cds` prints the terms of `nvidia/Cosmos-Embed1-224p`, LocalStack and the NGC base image, and says that the
index and clip copies stay on the desktop. The desktop tools port no code of CDS, CVAT or these components, so
`NOTICE` does not change.

## Interfaces and contracts

`compose_guard.py` documents the Compose policy of `pins/compose.json`.
`scripts/autolabel/reviewed_labels.py` defines the reviewed label set.

### Image pins

Each pin is the tag's index digest, `sha256:<64 hex>`. A pin change records each image's `Config.Volumes`, and a
`VOLUME` gets a named volume.

## Licence and deployment questions

Review items 1, 2, 5, 14 and 16 with your legal team
([organisation rollout](../organisation-rollout.md#licences-and-legal)). The numbers stay fixed.

- **1.** Use `nvidia/Cosmos-Embed1-224p` beyond evaluation only when your legal team, or NVIDIA, confirms the terms.
- **2.** Check the licence of the LocalStack community image, or of its replacement.
- **5.** A browser other than Firefox for CVAT needs a licence check.
- **12.** Never tunnel CVAT (`ssh pai-desktop -L 127.0.0.1:8080:127.0.0.1:8080`) for PhysicalAI-AV data (D10).
- **14.** Review the Redis licence before CVAT moves to Redis 7.4 or later.
- **16.** Check that the NGC terms allow the operator's key for the CDS build.

## Checks after deployment

Outputs made from NVIDIA PhysicalAI-AV data, NVIDIA scenes included, are NVIDIA Confidential Information. Keep them in
the artifacts bucket and on the desktop ([licence notes](../../THIRD_PARTY_LICENSES.md#licence-notes-for-operators)).

- **4.** After `pai-cds sync`, LocalStack is empty, and the hits are under `retrievals`, `results` or `hits`.
- **12.** `pai-fiftyone evaluate` writes a mAP or `null`, and prints why.
- **14.** After `pai desktop image --yes`, `docker volume ls` shows no `pai-cds` or `pai-cvat` volume.
- **17.** Each pin follows [image pins](#image-pins).
