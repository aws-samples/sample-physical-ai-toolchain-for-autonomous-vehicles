#!/bin/bash
# =============================================================================
# run_curate.sh: Stage 3, scene-aware curation with NVIDIA Cosmos Curator (one GPU instance)
#
# Runs the cosmos-curate split pipeline (scene split, embeddings, captions) on videos of the artifacts bucket. The
# image comes from the ECR image cache, else this instance builds it. Start: bin/run-gpu.sh curate.
#
# env: BUCKET, SECRET_ARN (the NGC key), CLIPS_PREFIX (under clips/ or datasets/), SPLIT_ALGO, EMBED_ALGO,
#   CAPTION_ALGO (default cosmos_r2 = Cosmos-Reason2-8B with an AV prompt; CAPTION=0 = no captions), LIMIT (0 = all
#   videos), CURATE_MODELS (all_models.json keys; default: from the algorithms), CURATE_ARGS (extra split arguments),
#   CURATOR_REF (default PIN_CURATOR_REF).
#
# Output: runs/stage=curate/dt=<dt>/run_id=<RUN_ID>/: output/ (the Curator output as is), manifest.json, curate.log
#
# Secrets: the HF token reaches the container only in the Curator config file: 0600, on tmpfs (/run), mounted
# read-only, deleted at the end, never in the S3 Files cache (it syncs to S3). The NGC key goes only to docker login on
# stdin. Neither is in argv or in a container's environment (docker inspect shows an -e value).
# =============================================================================
set -uo pipefail
BUCKET="${BUCKET:?}"
SECRET_ARN="${SECRET_ARN:?NGC API key secret (PhysicalAiAutoBase NgcApiKey)}"
CLIPS_PREFIX="${CLIPS_PREFIX:-clips/drive001/}"
# Default: the artifacts bucket. The data lake's bucket needs -c dataLakeRead=true (bin/run-gpu.sh curate LAKE=1).
CLIPS_BUCKET="${CLIPS_BUCKET:-}"
IN_BUCKET="${CLIPS_BUCKET:-$BUCKET}"
SPLIT_ALGO="${SPLIT_ALGO:-transnetv2}"
EMBED_ALGO="${EMBED_ALGO:-cosmos-embed1-336p}"
CAPTION_ALGO="${CAPTION_ALGO:-cosmos_r2}"
CAPTION="${CAPTION:-1}"
LIMIT="${LIMIT:-0}"
CURATE_ARGS="${CURATE_ARGS:-}"
# Only the run's starter sets RUN_ID (checked after the billing guard).
RUN_ID="${RUN_ID:-}"
# PAI_SCRATCH: the NVMe instance store, else /opt
WORK="${PAI_SCRATCH:-/opt}/curate"
WS=$WORK/ws            # /config in the container (the Curator workspace)
SECRETS=""            # /cosmos_curate/config in the container (the HF token config, made below)
mkdir -p "$WS/input" "$WS/output"
LOG=$WORK/curate.log
exec > >(tee -a "$LOG") 2>&1
# The billing guard ends 10 minutes before the user data's shutdown. Its default is longer than the sum of the step
# timeouts below (a cache pull replaces pixi and the build).
[[ "${UD_GUARD_MIN:-}" =~ ^[1-9][0-9]*$ ]] || { echo "FAIL: no UD_GUARD_MIN: the starter of a run gives it (pai launch curate)"; sudo shutdown -h +2; exit 1; }
sudo shutdown -h +$(( UD_GUARD_MIN - 10 )) 2>/dev/null || true
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai launch curate)"; sudo shutdown -h +2; exit 1; }
# The run folder: the only one its role writes (scripts/run_paths.sh)
RP=$(mktemp -d) && aws s3 cp "s3://$BUCKET/code/scripts/run_paths.sh" "$RP/run_paths.sh" --quiet && . "$RP/run_paths.sh" \
  && pai_layout_fetch "s3://$BUCKET/code/scripts" && RUN_DIR=$(pai_run_dir artifacts curate "$RUN_ID") \
  || { echo "FAIL: no run folder (code/scripts/run_paths.sh and layout.py of code/scripts/: pai infra deploy PhysicalAiAutoBase)"; sudo shutdown -h +2; exit 1; }
S3="s3://$BUCKET/${RUN_DIR%/}"
T0=$(date +%s); STARTED=$(date -u +%FT%TZ)
STATUS=FAILED RC=-1
IMAGE_SOURCE=build CACHE_TAG=""   # ecr = from the image cache
# pins.env sets these after the EXIT trap. If it does not load, manifest.json records them empty.
CURATOR_REF="${CURATOR_REF:-}" IMAGE=""
# run.json: the record of all runners. manifest.json: the Curator details.
aws s3 cp "s3://$BUCKET/code/scripts/lineage/run_manifest.sh" /tmp/run_manifest.sh --quiet 2>/dev/null && . /tmp/run_manifest.sh \
  || { run_manifest_begin() { :; }; run_record() { :; }; run_manifest_finish() { :; }; }
RUN_MANIFEST_STARTED="$STARTED"
run_manifest_begin curate "$RUN_ID" "$S3" "s3://$BUCKET/code/scripts/lineage"
run_record param splitting_algorithm "$SPLIT_ALGO"; run_record param embedding_algorithm "$EMBED_ALGO"
run_record param captioning_algorithm "$([ "$CAPTION" = 1 ] && echo "$CAPTION_ALGO" || echo off)"
run_record param limit "$LIMIT"; [ -n "$CURATE_ARGS" ] && run_record param extra_args "$CURATE_ARGS"
run_record output "$S3/output/" output; run_record output "$S3/manifest.json" curator_manifest
phase() { echo "[PHASE +$(( $(date +%s) - T0 ))s] $1"; run_record mark "$1"; aws s3 cp "$LOG" "$S3/curate.log" --quiet || true; }
# The build and the weight download print no phase: upload the log at intervals for run-gpu.sh to follow.
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv -l 30 > $WORK/gpu.csv 2>/dev/null &
( while sleep 60; do aws s3 cp "$LOG" "$S3/curate.log" --quiet; done ) &
LOOP_PID=$!

# --- manifest.json, written at EXIT whatever the result ---
write_manifest() {
  STATUS="$STATUS" RC="$RC" RUN_ID="$RUN_ID" STARTED="$STARTED" BUCKET="$IN_BUCKET" CLIPS_PREFIX="$CLIPS_PREFIX" \
  SPLIT_ALGO="$SPLIT_ALGO" EMBED_ALGO="$EMBED_ALGO" CAPTION_ALGO="$CAPTION_ALGO" CAPTION="$CAPTION" \
  LIMIT="$LIMIT" CURATE_ARGS="$CURATE_ARGS" CURATOR_REF="$CURATOR_REF" IMAGE="$IMAGE" \
  MODELS="${CURATE_MODELS:-}" WS="$WS" REPO="$WORK/cosmos-curate" S3OUT="$S3" \
  IMAGE_SOURCE="$IMAGE_SOURCE" CACHE_TAG="$CACHE_TAG" \
  python3 - > "$WORK/manifest.json" <<'PY'
import json, os, pathlib, subprocess, datetime
e = os.environ
out = pathlib.Path(e["WS"]) / "output"
def cnt(pattern):
    return sum(1 for _ in out.glob(pattern))
def imds(path):
    try:
        t = subprocess.run(["curl", "-sf", "--connect-timeout", "2", "-X", "PUT",
                            "http://169.254.169.254/latest/api/token",
                            "-H", "X-aws-ec2-metadata-token-ttl-seconds: 60"],
                           capture_output=True, text=True, timeout=5).stdout
        return subprocess.run(["curl", "-sf", "-H", f"X-aws-ec2-metadata-token: {t}",
                               f"http://169.254.169.254/latest/meta-data/{path}"],
                              capture_output=True, text=True, timeout=5).stdout or None
    except Exception:
        return None
def git_sha():
    try:
        return subprocess.run(["git", "-C", e["REPO"], "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None
def image_id():
    try:
        return subprocess.run(["docker", "image", "inspect", "-f", "{{.Id}}", e["IMAGE"]],
                              capture_output=True, text=True, timeout=30).stdout.strip() or None
    except Exception:
        return None
models = []
try:
    allm = json.loads((pathlib.Path(e["REPO"]) / "cosmos_curate/configs/all_models.json").read_text())
    for k in [m for m in e["MODELS"].split(",") if m]:
        v = allm.get(k, {})
        models.append({"key": k, "model_id": v.get("model_id"), "revision": v.get("version")})
except Exception:
    pass
inputs = []
try:
    inputs = json.loads((pathlib.Path(e["WS"]).parent / "inputs.json").read_text())
except Exception:
    pass
embd = [d.name for d in out.glob("ce1_embd*") if d.is_dir()] + [d.name for d in out.glob("iv2_embd*") if d.is_dir()]
print(json.dumps({
    "stage": "curate",
    "run_id": e["RUN_ID"],
    "status": e["STATUS"],
    "exit_code": int(e["RC"]),
    "started": e["STARTED"],
    "finished": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "instance_type": imds("instance-type"),
    "market": imds("instance-life-cycle"),
    # videos = the input videos (with LIMIT, the first LIMIT videos of the listing)
    "input": {"bucket": e["BUCKET"], "prefix": e["CLIPS_PREFIX"], "videos": inputs},
    "curator": {"repo": "https://github.com/NVIDIA/cosmos-curator", "ref": e["CURATOR_REF"],
                "git_sha": git_sha(), "image": e["IMAGE"], "image_id": image_id(),
                "image_source": e["IMAGE_SOURCE"], "cache_tag": e["CACHE_TAG"] or None},
    "models": models,
    "params": {"splitting_algorithm": e["SPLIT_ALGO"], "embedding_algorithm": e["EMBED_ALGO"],
               "captioning_algorithm": e["CAPTION_ALGO"] if e["CAPTION"] == "1" else None,
               "limit": e["LIMIT"], "extra_args": e["CURATE_ARGS"]},
    "outputs": {"prefix": e["S3OUT"] + "/output/",
                "clips": cnt("clips/*.mp4"), "metas": cnt("metas/v0/*.json"),
                "embedding_dirs": sorted(embd),
                "captions": (out / "v0/all_window_captions.json").exists(),
                "summary": (out / "summary.json").exists()},
}, indent=1))
PY
  aws s3 cp "$WORK/manifest.json" "$S3/manifest.json" --content-type application/json --quiet || true
}
cleanup() {
  local rc=$?
  kill $LOOP_PID 2>/dev/null
  [ -z "$SECRETS" ] || rm -rf -- "$SECRETS"
  write_manifest
  python3 -c 'import json,sys
for m in json.load(open(sys.argv[1])).get("models") or []:
    print(m.get("model_id") or m.get("key") or "", m.get("revision") or "", sep="\t")' "$WORK/manifest.json" 2>/dev/null \
    | while IFS=$'\t' read -r n r; do [ -n "$n" ] && run_record model "$n" "$r" cosmos-curate; done
  # Cosmos Curator + Cosmos-Embed1 / Reason2 (NVIDIA Open Model License 3.2, NOTICE)
  run_record attribution "Built on NVIDIA Cosmos"
  run_record code cosmos-curate https://github.com/NVIDIA/cosmos-curator \
    "$(git -C "$WORK/cosmos-curate" rev-parse HEAD 2>/dev/null)"
  run_record image "$IMAGE"
  phase "EXIT trap: status=$STATUS, syncing logs"
  RUN_STATUS="$STATUS" run_manifest_finish "$rc"
  aws s3 cp $WORK/gpu.csv "$S3/gpu.csv" --quiet
  # Cancel the billing guard and shut down in 2 minutes (do not rely on a replacement).
  sudo shutdown -c 2>/dev/null; sudo shutdown -h +2
}
trap cleanup EXIT
# After the trap: a stop here still records the status and shuts down (docs/pinned-dependencies.md).
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/code/scripts/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || { echo "FAIL: no complete code/scripts/pins.env in s3://$BUCKET (run: pai infra deploy PhysicalAiAutoBase)" >&2; exit 1; }
rm -f "$PINS_ENV"
CURATOR_REF="${CURATOR_REF:-$PIN_CURATOR_REF}"
# The host pixi for a build here. To override the pinned archive, set both.
PIXI_VERSION="${PIXI_VERSION:-$PIN_PIXI_VERSION}"
PIXI_SHA256="${PIXI_SHA256:-$PIN_PIXI_SHA256}"
IMAGE="cosmos-curate:${CURATOR_REF#v}"
echo "run_id=$RUN_ID output=$S3/ input=s3://$IN_BUCKET/$CLIPS_PREFIX split=$SPLIT_ALGO embed=$EMBED_ALGO caption=$([ "$CAPTION" = 1 ] && echo "$CAPTION_ALGO" || echo off) curator=$CURATOR_REF"

# --- Check the inputs (the GPU role can read only clips/ and datasets/) ------------------------------------
case "$CLIPS_PREFIX" in
  clips/*|datasets/*) ;;
  *) phase "FAIL: CLIPS_PREFIX must be under clips/ or datasets/ (got '$CLIPS_PREFIX')"; exit 1 ;;
esac
[[ "$CLIPS_PREFIX" == *..* ]] && { phase "FAIL: '..' not allowed in CLIPS_PREFIX"; exit 1; }
# In the data lake, only clips/ is readable (grant_data_lake_clips_read in BaseStack)
[ "$IN_BUCKET" = "$BUCKET" ] || [[ "$CLIPS_PREFIX" == clips/* ]] \
  || { phase "FAIL: CLIPS_BUCKET (data lake) only allows CLIPS_PREFIX under clips/"; exit 1; }
case "$SPLIT_ALGO" in transnetv2|fixed-stride) ;; *) phase "FAIL: SPLIT_ALGO=$SPLIT_ALGO (transnetv2|fixed-stride)"; exit 1 ;; esac
case "$EMBED_ALGO" in cosmos-embed1-224p|cosmos-embed1-336p|cosmos-embed1-448p) ;;
  *) phase "FAIL: EMBED_ALGO=$EMBED_ALGO (cosmos-embed1-224p|336p|448p)"; exit 1 ;; esac
[[ "$LIMIT" =~ ^[0-9]+$ ]] || { phase "FAIL: LIMIT must be an integer"; exit 1; }
case "$CAPTION" in 0|1) ;; *) phase "FAIL: CAPTION must be 0 or 1 (got '$CAPTION')"; exit 1 ;; esac
# Keys of cosmos-curate's all_models.json, which pins their versions.
if [ -z "${CURATE_MODELS:-}" ]; then
  CURATE_MODELS="${EMBED_ALGO//-/_}"
  [ "$SPLIT_ALGO" = transnetv2 ] && CURATE_MODELS="transnetv2,$CURATE_MODELS"
  if [ "$CAPTION" = 1 ]; then
    case "$CAPTION_ALGO" in
      cosmos_r2) CURATE_MODELS="$CURATE_MODELS,cosmos_reason2" ;;
      *) phase "FAIL: CAPTION_ALGO=$CAPTION_ALGO needs CURATE_MODELS set explicitly"; exit 1 ;;
    esac
  fi
  # Aesthetic score / motion detection (CURATE_ARGS turns the filters on)
  CURATE_MODELS="$CURATE_MODELS,aesthetic_scorer,clip_vit,bert"
fi
echo "models: $CURATE_MODELS"

export HOME="${HOME:-/root}"   # cloud-init (UserData) starts the script without HOME
cd "$WORK"

phase "fetch input videos from s3://$IN_BUCKET/$CLIPS_PREFIX"
P="${CLIPS_PREFIX%/}/"
# The listing is the lineage record of the inputs.
timeout 10m aws s3api list-objects-v2 --bucket "$IN_BUCKET" --prefix "$P" \
  --query "Contents[?ends_with(Key,'.mp4') || ends_with(Key,'.mov') || ends_with(Key,'.MP4') || ends_with(Key,'.MOV')].{key:Key,etag:ETag,size:Size,last_modified:LastModified}" \
  --output json > "$WORK/listing.json" || { phase "FAIL: cannot list s3://$IN_BUCKET/$P"; exit 1; }
# Skip a key with '..' segments: it must not be written outside the input folder, counted or recorded.
LIMIT="$LIMIT" P="$P" python3 -c '
import json, os, sys
v = json.load(open(sys.argv[1])) or []
v.sort(key=lambda o: o["key"])
rel = lambda k: k[len(os.environ["P"]):]
bad = [o["key"] for o in v if rel(o["key"]).startswith("/") or ".." in rel(o["key"]).split("/")]
for k in bad:
    print(f"skip {k!r} (not a relative path)")
v = [o for o in v if o["key"] not in bad]
n = int(os.environ["LIMIT"])
json.dump(v[:n] if n > 0 else v, open(sys.argv[2], "w"), indent=1)
' "$WORK/listing.json" "$WORK/inputs.json" || { phase "FAIL: input listing"; exit 1; }
if [ "$LIMIT" -gt 0 ]; then
  python3 -c 'import json,sys; [print(o["key"]) for o in json.load(open(sys.argv[1]))]' "$WORK/inputs.json" \
    | while IFS= read -r k; do
        # The same check on the key that is written
        case "${k#"$P"}" in /*|..|../*|*/..|*/../*) echo "skip $k (not a relative path)"; continue ;; esac
        d="$WS/input/${k#"$P"}"; mkdir -p "$(dirname "$d")"
        timeout 10m aws s3 cp "s3://$IN_BUCKET/$k" "$d" --quiet || exit 1
      done || { phase "FAIL: cannot read inputs under s3://$IN_BUCKET/$P"; exit 1; }
else
  timeout 30m aws s3 sync "s3://$IN_BUCKET/$P" "$WS/input/" --exclude "*" \
    --include "*.mp4" --include "*.mov" --include "*.MP4" --include "*.MOV" --quiet \
    || { phase "FAIL: cannot read s3://$IN_BUCKET/$P"; exit 1; }
fi
NIN=$(find "$WS/input" -type f \( -iname '*.mp4' -o -iname '*.mov' \) | wc -l)
[ "$NIN" -gt 0 ] || { phase "FAIL: no .mp4/.mov under s3://$IN_BUCKET/$P (run \`data sync-clips --drive …\`, or deploy with [storage] data_lake_read = true)"; exit 1; }
# run.json inputs: the ETag and size of the listing (no head-object per video).
IN_BUCKET="$IN_BUCKET" python3 -c 'import json, os, sys
for o in json.load(open(sys.argv[1])) or []:
    r = {"resolved": True, "etag": (o.get("etag") or "").strip("\""), "version_id": None,
         "size": o.get("size"), "last_modified": o.get("last_modified")}
    print("s3://%s/%s\t%s" % (os.environ["IN_BUCKET"], o["key"], json.dumps(r, separators=(",", ":"))))' \
  "$WORK/inputs.json" 2>/dev/null | while IFS=$'\t' read -r u j; do run_record input "$u" video "" "" "$j"; done
echo "input videos: $NIN ($(du -sh "$WS/input" | cut -f1))"

# --- Secrets -----------------------------------------------------------------------------------------------
# Check the token and the terms before the build. Only Cosmos-Reason2-8B is gated.
HF_REPOS=(); [ "$CAPTION$CAPTION_ALGO" != 1cosmos_r2 ] || HF_REPOS=(nvidia/Cosmos-Reason2-8B)
aws s3 cp "s3://$BUCKET/code/scripts/hf_token.sh" /opt/hf_token.sh --quiet && . /opt/hf_token.sh && hf_token_export \
  && hf_token_check ${HF_REPOS[@]+"${HF_REPOS[@]}"} || { phase "FAIL: Hugging Face token or licence (the hf lines above)"; exit 1; }
run_record hf_account "$HF_ACCOUNT"   # the name only, never the token
# Optional shared cache: scripts/cache.sh sets HF_HOME and PIP_CACHE_DIR.
aws s3 cp "s3://$BUCKET/code/scripts/cache.sh" /opt/cache.sh --quiet && source /opt/cache.sh
# With the shared cache mounted writable, a later run does not download the weights again.
if mountpoint -q /mnt/cache 2>/dev/null; then MODELS_DIR=/mnt/cache/curator/models; else MODELS_DIR=$WS/models; fi
sudo mkdir -p "$MODELS_DIR"

# --- cosmos-curate source and image ------------------------------------------------------------------------
phase "setup: apt deps + clone cosmos-curate $CURATOR_REF"
timeout 5m sudo apt-get update -q > /dev/null 2>&1; timeout 5m sudo apt-get install -y -q git curl > /dev/null 2>&1
[ -d cosmos-curate ] || timeout 5m git clone --depth 1 --branch "$CURATOR_REF" https://github.com/NVIDIA/cosmos-curator.git \
  cosmos-curate || { phase "FAIL: clone cosmos-curate $CURATOR_REF"; exit 1; }
# A pinned release must be at its commit, not a moved tag or a repository of the same name. Another CURATOR_REF only
# warns (run.json records the commit).
CURATOR_HEAD=$(git -C cosmos-curate rev-parse HEAD)
aws s3 cp "s3://$BUCKET/code/scripts/curator_dockerfile.py" /opt/curator_dockerfile.py --quiet \
  || { phase "FAIL: cannot fetch scripts/curator_dockerfile.py"; exit 1; }
PINNED_COMMIT=$(python3 /opt/curator_dockerfile.py commit /opt/cache_manifest.json "$CURATOR_REF"); rc=$?
case $rc in
  0) [ "$CURATOR_HEAD" = "$PINNED_COMMIT" ] \
       || { phase "FAIL: cosmos-curate $CURATOR_REF is $CURATOR_HEAD upstream, not the pinned $PINNED_COMMIT"; exit 1; } ;;
  1) phase "WARN: CURATOR_REF=$CURATOR_REF is not a pinned release (curator_images of pins/cache.json, deployed as code/scripts/cache_manifest.json) — building $CURATOR_HEAD unchecked" ;;
  *) phase "FAIL: cannot read the Curator pins (curator_images of pins/cache.json, deployed as code/scripts/cache_manifest.json)"; exit 1 ;;
esac
timeout 5m git -C cosmos-curate submodule update --init --recursive --depth 1 2>&1 | tail -2 || true

# Only the PhysicalAiAutoCacheFill CodeBuild writes the image cache. The tag holds the release, its commit and the CUDA
# base digest, so another CURATOR_REF misses the cache and builds here. A failed pull fails the run: the billing guard
# allows a pull or a build, not both.
ECR_REPO=pai-auto/cache/cosmos-curate
CACHE_TAG=$(python3 /opt/curator_dockerfile.py tag /opt/cache_manifest.json "$CURATOR_REF" "$CURATOR_HEAD") \
  || CACHE_TAG=""
if [ -n "$CACHE_TAG" ] && ACCT=$(aws sts get-caller-identity --query Account --output text 2>/dev/null) \
    && aws ecr describe-images --repository-name "$ECR_REPO" --image-ids imageTag="$CACHE_TAG" >/dev/null 2>&1; then
  REG="$ACCT.dkr.ecr.$AWS_DEFAULT_REGION.amazonaws.com"
  phase "image cache: pulling $ECR_REPO:$CACHE_TAG"
  { aws ecr get-login-password | sudo docker login --username AWS --password-stdin "$REG" >/dev/null 2>&1 \
      && timeout 30m sudo docker pull -q "$REG/$ECR_REPO:$CACHE_TAG" >/dev/null \
      && sudo docker tag "$REG/$ECR_REPO:$CACHE_TAG" "$IMAGE"; } \
    || { phase "FAIL: cannot pull the cached image $ECR_REPO:$CACHE_TAG"; exit 1; }
  IMAGE_SOURCE=ecr
  phase "image cache: hit — using $ECR_REPO:$CACHE_TAG as $IMAGE"
else
  phase "image cache: miss${CACHE_TAG:+ ($ECR_REPO:$CACHE_TAG, \`cache fill --fill curator\`)} — building $IMAGE on this instance"
fi
run_record param image_cache "$IMAGE_SOURCE${CACHE_TAG:+ $CACHE_TAG}"

if [ "$IMAGE_SOURCE" = build ]; then
  # Only a build here reads the NGC key (for the nvcr.io base image).
  NGC=$(aws secretsmanager get-secret-value --secret-id "$SECRET_ARN" --query SecretString --output text) \
    || { phase "FAIL: NGC secret not readable"; exit 1; }
  printf '%s' "$NGC" | sudo docker login nvcr.io -u '$oauthtoken' --password-stdin >/dev/null; LOGIN_RC=$?
  unset NGC
  [ "$LOGIN_RC" = 0 ] || { phase "FAIL: NGC login (check the key in Secrets Manager)"; exit 1; }
  export PIXI_HOME=$WORK/pixi PATH="$WORK/pixi/bin:$PATH"
  command -v pixi >/dev/null || { aws s3 cp "s3://$BUCKET/code/scripts/fetch_verified.sh" /opt/fetch_verified.sh --quiet \
    && . /opt/fetch_verified.sh \
    && fetch_verified "https://github.com/prefix-dev/pixi/releases/download/v$PIXI_VERSION/pixi-x86_64-unknown-linux-musl.tar.gz" \
         "$PIXI_SHA256" "$WORK/pixi.tar.gz" \
    && mkdir -p "$WORK/pixi/bin" && tar -xzf "$WORK/pixi.tar.gz" -C "$WORK/pixi/bin" pixi; } \
    || { phase "FAIL: pixi install (scripts/fetch_verified.sh)"; exit 1; }
  phase "build image $IMAGE (~15 min)"
  # The DLAMI's default buildx builder can fail ("frontend grpc server closed unexpectedly"). The image build uses
  # --load, so the image reaches the local docker with the docker-container driver too. BuildKit is digest-pinned: the
  # buildx default is a moving tag.
  BK=$(buildkit_image) || { phase "FAIL: no pinned BuildKit image (buildkit_image of pins/cache.json, deployed as code/scripts/cache_manifest.json)"; exit 1; }
  sudo docker buildx inspect curate-builder >/dev/null 2>&1 \
    || sudo docker buildx create --use --name curate-builder --driver docker-container --driver-opt "image=$BK" >/dev/null
  sudo docker buildx use curate-builder
  # Upstream's build runs third-party code: run it without the HF token, and end the nvcr.io login after it.
  ( unset HF_TOKEN HUGGING_FACE_HUB_TOKEN; cd cosmos-curate && timeout 15m pixi install > $WORK/pixi.log 2>&1 && timeout 10m pixi run pip install -e . >> $WORK/pixi.log 2>&1 \
    && timeout 60m pixi run cosmos-curate image build --curator-path "$WORK/cosmos-curate" \
         --image-name "${IMAGE%%:*}" --image-tag "${IMAGE#*:}" ) 2>&1 | tail -40
  sudo docker logout nvcr.io >/dev/null 2>&1
  sudo docker image inspect "$IMAGE" >/dev/null 2>&1 \
    || { aws s3 cp $WORK/pixi.log "$S3/pixi.log" --quiet; phase "FAIL: image build (see pixi.log / curate.log)"; exit 1; }
fi
# Write the HF token config after the build, so that upstream's build steps do not find the token.
SECRETS=$(mktemp -d /run/pai-curate.XXXXXX) \
  && ( umask 077; python3 -I -c 'import json,os; print("huggingface:\n  api_key: " + json.dumps(os.environ["HF_TOKEN"]))' \
         > "$SECRETS/cosmos_curate.yaml" ) || { phase "FAIL: cannot write Curator config"; exit 1; }

# No secret in argv or in the container's environment (Secrets, in the header)
DOCKER=(sudo docker run --rm --gpus all --shm-size=16g
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e VLLM_GPU_MEMORY_UTILIZATION=0.80
  -v "$WS:/config" -v "$MODELS_DIR:/config/models" -v "$SECRETS:/cosmos_curate/config:ro" "$IMAGE")

phase "model weights -> $MODELS_DIR ($CURATE_MODELS)"
timeout 60m "${DOCKER[@]}" pixi run python -m cosmos_curate.core.managers.model_cli download --models "$CURATE_MODELS" \
  2>&1 | tail -20
[ "${PIPESTATUS[0]}" -eq 0 ] || { phase "FAIL: model download (HF licence accepted for each gated model?)"; exit 1; }

phase "curate: split ($SPLIT_ALGO) + embed ($EMBED_ALGO) + caption"
ARGS=(--input-video-path /config/input/ --output-clip-path /config/output/
  --splitting-algorithm "$SPLIT_ALGO" --embedding-algorithm "$EMBED_ALGO")
if [ "$CAPTION" = 1 ]; then
  ARGS+=(--captioning-algorithm "$CAPTION_ALGO" --captioning-prompt-variant av --captioning-window 256)
else
  ARGS+=(--no-generate-captions)
fi
[ "$LIMIT" -gt 0 ] && ARGS+=(--limit "$LIMIT")
read -r -a EXTRA <<< "$CURATE_ARGS"
timeout 150m "${DOCKER[@]}" pixi run python -m cosmos_curate.pipelines.video.run_pipeline split \
  "${ARGS[@]}" ${EXTRA[@]+"${EXTRA[@]}"} --verbose 2>&1 | tee $WORK/split.log | grep -Ev '^\s*$' | tail -80
RC=${PIPESTATUS[0]}
aws s3 cp $WORK/split.log "$S3/split.log" --quiet
phase "split done rc=$RC"

phase "upload results"
# The container can write to $WS as root: do not follow links (that would send a host file to S3).
timeout 30m aws s3 sync "$WS/output/" "$S3/output/" --quiet --no-follow-symlinks \
  || { phase "FAIL: upload to $S3/output/"; RC=1; }
NCLIP=$(find "$WS/output/clips" -name '*.mp4' 2>/dev/null | wc -l)
if [ "$RC" -eq 0 ] && [ "$NCLIP" -gt 0 ]; then
  STATUS=SUCCEEDED
  phase "SUCCESS: $NCLIP clip(s) from $NIN input video(s) -> $S3/output/"
else
  phase "INCOMPLETE: rc=$RC clips=$NCLIP (see split.log)"
  exit 1
fi
# the EXIT trap writes the manifest, syncs the log and shuts down
