# alpasim — AlpaSim Simulation Environment

## Purpose

Provisions the AlpaSim simulation environment — a single-instance GPU workstation for running
AlpaSim Drive Suite scenarios against USDZ assets produced by `nurec`. The `SimulationStack`
(stack id `idp-alpasim`) deploys a default-VPC lookup, one Security Group, three S3 buckets
(input, output, and a dedicated server-access-log bucket), a scoped IAM instance role, a Launch
Template, and an Auto Scaling Group (`min=0 / max=1 / desired=1`) targeting a `g6e.12xlarge`
instance (48 vCPU, 4× L40S). The EC2 bootstrap consumes `nurec` runtime secrets (HF + NGC) via
SSM SecureString reads.

This module is the **terminal consumer** in the IDP pipeline — nothing downstream depends on
its SSM params today.

### CDK resources

| Resource | Description |
|---|---|
| `AWS::EC2::SecurityGroup` | 2 ingress ports (22 SSH, 8443 DCV/HTTPS) scoped to `alpasim:allowed_ip` + `alpasim:gateway_ip`. Application HTTP ports (UI 8080, manual drivers 8081-8084) bind `127.0.0.1` and are reached from the browser inside the DCV desktop — never exposed. |
| `AWS::S3::Bucket` ×3 | `idp-alpasim-input-{account}-{region}` and `idp-alpasim-output-{account}-{region}` (data buckets — SSE-S3, BLOCK_ALL, versioned) ship S3 server access logs to a dedicated `idp-alpasim-logs-{account}-{region}` bucket (SSE-S3, BLOCK_ALL, self-logging under `access-logs/`). Data-bucket logs land under the `input/` and `output/` prefixes. |
| `AWS::IAM::Role` | EC2 instance role — `AmazonSSMManagedInstanceCore` + scoped inline statements |
| `AWS::EC2::LaunchTemplate` | `g6e.12xlarge`, DLAMI PyTorch 2.6 via SSM, GP3 500 GB encrypted root volume, **IMDSv2 required** (`HttpTokens=required`) |
| `AWS::AutoScaling::AutoScalingGroup` | `min=0 / max=1 / desired=1` — single simulation instance |
| `AWS::IAM::Policy` (AOSS) | `aoss:APIAccessAll` on Curate collection — read `video_span` data |
| `AWS::OpenSearchServerless::AccessPolicy` | Read-only data access to `av-clips-metadata` index |
| `AWS::SSM::Parameter` ×5 | Published under `/idp/alpasim/*` (see SSM I/O Contract) |

## Architecture

```
┌─────────────────────────────────┐
│         Upstream modules        │
│                                 │
│  NuRec output bucket            │   Curate output bucket
│  (USDZs + assets + metadata)    │   (clip preview videos)
└───────────────┬─────────────────┘   └───────┬────────────┘
                │                              │
                └──────────┬───────────────────┘
                           ▼
              ┌─────────────────────────┐
              │   UI "Sync NuRec output" │  ← resolves buckets from SSM
              │   POST /api/scenes/sync  │
              └────────────┬────────────┘
                           ▼
              ┌─────────────────────────┐
              │  AlpaSim INPUT bucket   │  ← single source of truth for AlpaSim
              │  s3://idp-alpasim-input │
              │    <scene>/usdz/        │
              │    <scene>/assets/      │
              │    <scene>/gt-video/    │
              └────────────┬────────────┘
                           ▼
              ┌─────────────────────────────────────────────────┐
              │  g6e.12xlarge (48 vCPU, 4× L40S)                │
              │  Local USDZ dir: ~/alpasim/data/.../all-usdzs/  │
              │  DCV desktop on :8443 (HTTPS) — sole entry point │
              │  UI + manual drivers bound to 127.0.0.1          │
              │  AlpaSim Drive Suite runtime                     │
              └─────────────────────────────────────────────────┘
                           ▼
              Simulation results → S3 output-bucket
```

**Key principle:** AlpaSim reads exclusively from its own input bucket at runtime.
The sync endpoint is the **only** component that knows about upstream module buckets.
If NuRec/Curate aren't deployed, scenes can be loaded manually (e.g. from HuggingFace).

## Scene Sync (UI button)

The UI provides a **"⟳ Sync NuRec output"** button that:

1. Resolves the NuRec output bucket from SSM (`/idp/nurec/output-bucket`)
2. Resolves the Curate output bucket from SSM (`/idp/curate/output-bucket`)
3. Reads `duration_span_start/end` from AOSS (`/idp/curate/aoss-endpoint`) for temporal alignment
4. For each scene found in NuRec output:
   - Copies `<scene>/usdz/repackaged.usdz` → AlpaSim input bucket
   - Copies `<scene>/assets/*` (metadata.yaml, thumbnails, PLY files) → AlpaSim input bucket
   - Copies the clip video from Curate output → AlpaSim input bucket (`<scene>/gt-video/video.mp4`)
   - Writes `<scene>/video_span.json` (start/end timestamps from AOSS) for bbox alignment
5. Downloads USDZs to local disk for the runtime

**Error handling:**
- If the NuRec output bucket doesn't exist: returns an error with a link to the
  HuggingFace dataset for manual download
- If the Curate output bucket is missing: skips video copy (non-fatal)
- If a scene is already synced: skips (idempotent)
- If AOSS not accessible: `video_span.json` not written (bbox overlay falls back to 0–10s)

## Deploy

Prerequisites:

- AWS account bootstrapped for your target region.
- Runtime SecureString params `/idp/credentials/hf-token` and `/idp/credentials/ngc-api-key`
  present (read on the instance at runtime, not at deploy).
- **DCV desktop password** (`/idp/alpasim/dcv-password`, SecureString). This is
  **auto-generated on first boot** if absent — `install_dcv.sh` creates a strong 24-char
  password and stores it as a SecureString (the instance role has `ssm:PutParameter` on
  this path). You can then read it back to log in:

  ```bash
  aws ssm get-parameter --name /idp/alpasim/dcv-password \
    --with-decryption --query Parameter.Value --output text --region <your-region>
  ```

  To set your own instead, seed it **before** deploy:

  ```bash
  aws ssm put-parameter \
    --name /idp/alpasim/dcv-password \
    --type SecureString \
    --value "$(tr -dc 'A-Za-z0-9' </dev/urandom | head -c 24)" \
    --region <your-region>
  ```

## Standalone Deployment

alpasim can be deployed **fully independent** of the rest of the IDP pipeline. It resolves
its external inputs **SSM → CDK context → error**, and its one curate/AOSS coupling is
optional and skippable.

### External bucket names + key pair (required, via SSM or context)

`/idp/nurec/output-bucket`, `/idp/curate/output-bucket`, and `/idp/shared/key-pair-name`.
In a full pipeline these come from the upstream modules' SSM params; standalone, supply
them via context (otherwise the deploy fails fast with an actionable error):

```
-c alpasim:fallback_usdz_bucket=<usdz-bucket> \
-c alpasim:cosmos_curate_bucket=<curate-output-bucket> \
-c alpasim:key_pair_name=<ec2-keypair>
```

### AOSS coupling (optional — skip for standalone)

The simulation stack normally reads `/idp/curate/aoss-collection-arn` at **deploy time** to
grant the sync endpoint read access to curate's `av-clips-metadata` index (used to look up a
clip's video time-span). This is the only curate dependency, and it is optional:

- **Full pipeline (default):** resolves `/idp/curate/aoss-collection-arn` from SSM.
- **Override the ARN:** `-c alpasim:aoss_collection_arn=<collection-arn>`.
- **Skip entirely (standalone):** `-c alpasim:skip_aoss=true` — omits the AOSS IAM policy and
  access policy, so the stack deploys with **no curate/AOSS dependency at all**. The sync
  endpoint degrades gracefully: `_get_video_span_from_aoss` catches the failure and falls
  back to a default span, so scene sync still works.

### Full standalone example

```bash
cd modules/alpasim/cdk
pip install -r requirements.txt
cdk deploy idp-alpasim \
  -c alpasim:allowed_ip=<cidr>/32 -c alpasim:gateway_ip=<ip>/32 \
  -c alpasim:fallback_usdz_bucket=<usdz-bucket> \
  -c alpasim:cosmos_curate_bucket=<curate-output-bucket> \
  -c alpasim:key_pair_name=<ec2-keypair> \
  -c alpasim:skip_aoss=true \
  -c environment=production -c region=us-east-2 -c account=<ACCOUNT_ID>
```

(The DCV password auto-generates on first boot if not pre-seeded — see prerequisites.)

**Required context params:**

| Param | Description |
|---|---|
| `alpasim:allowed_ip` | CIDR block for Security Group ingress (SSH + DCV/8443 only). Example: `1.2.3.4/32` |
| `alpasim:gateway_ip` | Additional operator/admin CIDR allowed inbound (SSH + DCV/8443), alongside `allowed_ip`. Example: `1.2.3.4/32` |

From `modules/alpasim/cdk/`:

```bash
cdk deploy idp-alpasim \
  -c alpasim:allowed_ip=<your-cidr>/32 \
  -c alpasim:gateway_ip=<your-ip>/32 \
  -c environment=production -c region=us-east-2 -c account=<YOUR_ACCOUNT_ID>
```

**Via `deploy.sh`:**

```bash
export IDP_ALPASIM_EXTRA_CDK_ARGS='-c alpasim:allowed_ip=<your-cidr>/32 -c alpasim:gateway_ip=<your-ip>/32'
./deploy.sh deploy alpasim
```

## Destroy

```bash
cdk destroy idp-alpasim -c environment=production
```

> ⚠️ All three S3 buckets (input, output, and the dedicated access-log bucket) use
> `RemovalPolicy.DESTROY` with `auto_delete_objects=True` — they are automatically emptied and
> deleted on `cdk destroy`, so server access logs are torn down with the stack. The ASG
> terminates any running instance.

## SSM I/O Contract

### Published

| Parameter | Type | Description |
|---|---|---|
| `/idp/alpasim/asg-name` | String | Auto Scaling Group name |
| `/idp/alpasim/input-bucket` | String | S3 bucket holding simulation input scenes |
| `/idp/alpasim/key-pair-name` | String | EC2 key pair name (or empty) |
| `/idp/alpasim/output-bucket` | String | S3 bucket for simulation outputs |
| `/idp/alpasim/security-group-id` | String | Security Group ID |

### Consumed (runtime only — on the EC2 instance)

| Parameter | Publisher | Used by |
|---|---|---|
| `/idp/credentials/hf-token` | shared | bootstrap.sh (model pulls) |
| `/idp/credentials/ngc-api-key` | shared | bootstrap.sh (NGC container pulls) |
| `/idp/alpasim/dcv-password` | **auto-generated on first boot** (or operator pre-seed) | bootstrap.sh `install_dcv.sh` (DCV desktop password; SecureString; self-healed if missing) |
| `/idp/nurec/output-bucket` | nurec | Sync endpoint (discover scenes) |
| `/idp/curate/output-bucket` | curate | Sync endpoint (clip videos) |
| `/idp/curate/aoss-endpoint` | curate | Sync endpoint (read duration_span from AOSS) |
| `/idp/curate/aoss-collection-arn` | curate | CDK: AOSS access policy scope |

## Cost

- **Idle:** $0/day (ASG min=0, instance terminated)
- **Running:** ~$13–15/hour (g6e.12xlarge on-demand)
- **Storage:** Variable with scene volume (S3 Standard)

## Known Limits

- **Default VPC dependency:** `Vpc.from_lookup(is_default=True)` — account must have a default VPC.
- **Single instance:** ASG `max=1` — concurrent simulations require multiple deploys.
- **Upstream pin:** AlpaSim pinned at commit `a5767fd` (NVlabs/alpasim, Apache-2.0). The
  runtime is cloned + patched at deploy time — see `cdk/assets/patches/README.md`.
- **Vendored UI dependency:** the UI loads Chart.js (v4.5.0, MIT) **same-origin** — no runtime
  CDN. The pinned, SRI-verified file is fetched at deploy time by
  `cdk/assets/scripts/vendor-frontend.sh` (run from `bootstrap.sh` Step 9) and is git-ignored;
  see `cdk/assets/ui/frontend/README.md` and `THIRD_PARTY_LICENSES.md`.
- **Asset swap scale:** NRE renders external PLYs at ~1.3× smaller scale; `prepare-usdz.py` compensates.
- **PLY orientation:** Viewer rotates PLY 180° on X-axis for correct display (fixed in `b78646e`).
- **Bbox overlay:** Uses `video_span.json` for temporal alignment; falls back to (0, 10s) if missing.

## Approved External GPU Dependencies

The following container images are sourced from NVIDIA NGC or Docker Hub (GPU-specific) because
no equivalent exists on ECR Public. Each is **digest-pinned** for supply-chain integrity and the
exact pinned tag is retained in a comment for human readability:

| Image | Source | Used by |
|---|---|---|
| `nvcr.io/nvidia/cosmos/cosmos-predict2-container:1.2` | NGC | `cdk/assets/fixer/Dockerfile` |
| `nvcr.io/nvidia/nre/nre-ga:26.02.00` | NGC | `cdk/assets/bootstrap.sh` (docker pull) |

**Maintenance:** when upgrading an image version, update both the digest (`@sha256:…`) and the
human-readable tag comment. Obtain the new digest via `docker pull <image>:<tag>` then
`docker inspect --format='{{index .RepoDigests 0}}' <image>:<tag>`.

**NGC login requirement:** `bootstrap.sh` requires `docker login nvcr.io` (via
`/idp/credentials/ngc-api-key`) before pulling any `nvcr.io/` image.

## Access (DCV desktop)

AlpaSim exposes **only** SSH (22) and **NICE DCV over HTTPS (8443)** on its Security Group.
The AlpaSim UI (`:8080`) and the manual-driver web servers (`:8081`–`:8084`) bind to
`127.0.0.1` and are **never** reachable from the network — you open them from Chrome running
**inside the DCV desktop session**. This removes all plaintext-HTTP exposure: DCV/TLS on 8443
is the sole application entry point. (There is no Jupyter on AlpaSim.)

**Connect:**

1. Seed `/idp/alpasim/dcv-password` (see Deploy) and deploy with your `allowed_ip`/`gateway_ip`.
2. Open `https://<public-ip>:8443`, log in as `ubuntu` with the `/idp/alpasim/dcv-password` value.
3. Inside the desktop, open Chrome to `http://localhost:8080` (UI) or `http://localhost:8081`–`8084`
   (manual drivers). AlpaSim is a GPU instance (g6e), so DCV uses the accelerated console
   session for native WebGL in the 3D viewer.

**Optional — SSH tunnel** (when you prefer a local browser over the DCV desktop):

```bash
ssh -i <your-key-pair>.pem -L 8080:localhost:8080 -L 8081:localhost:8081 ubuntu@<public-ip>
```

## Bind Host Configuration (`IDP_BIND_HOST`)

All AlpaSim app servers (UI, manual-driver HTTP `:8081`–`:8084`, gRPC `:6789`) bind to
**`127.0.0.1`** by default and **must stay that way** — the DCV-only security posture depends
on it. The bootstrap sets `IDP_BIND_HOST=127.0.0.1` in `/etc/alpasim.env` and the UI systemd
unit.

> ⚠️ Do **not** set `IDP_BIND_HOST=0.0.0.0`. The SG no longer opens 8080/8081-8084, so binding
> to all interfaces would only re-expose plaintext HTTP with no route to reach it — and defeats
> the DCV-only design. The variable exists for a deliberate SSH-tunnel workflow only.

| Value | When to use |
|---|---|
| `127.0.0.1` (default, required) | DCV desktop or SSH tunnel — the only supported patterns |
