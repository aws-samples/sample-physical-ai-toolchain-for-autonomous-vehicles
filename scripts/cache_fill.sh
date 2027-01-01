#!/bin/bash
# =============================================================================
# cache_fill.sh: fills the shared cache of one side (pai cache fill). SIDE=gpu (CodeBuild pai-auto-cache-fill) fills
#   the artifacts bucket and the GPU image caches; with -c cacheReadOnly=true only this role writes. SIDE=lake
#   (pai-auto-lake-cache-fill, in the data-lake region) fills the data lake bucket and the caption image of Stage 3b.
#   models: snapshots/ go as real files with no blobs/, because S3 Files does not sync hard links or symlinks.
#   image: AlpaSim at each pinned commit. No login to nvcr.io: no NGC image is pulled or pushed.
#   curator: FROM pinned to the nvidia/cuda digest (scripts/curator_dockerfile.py), pushed by this role only (the
#           runtimes do not push; NVIDIA Deep Learning Container License: THIRD_PARTY_LICENSES.md).
#   nurec: from NuRec's source (Apache-2.0), on its own run base. The images stay in the account's
#           private ECR (THIRD_PARTY_LICENSES.md). bin/cache_fill.py starts it on a larger compute type.
#   SIDE=lake reads its code and list from pipeline/ingest/ (PhysicalAiAutoIngest uploads them). Its
#   models: for each model, the licence check of hf_access.py on hf_gated.json before any download (the token on
#           stdin).
# Env: BUCKET, SIDE=gpu|lake, FILL=all|models|image|curator|nurec|scenario (bin/cache_fill.py starts curator, nurec
#   and scenario as builds of their own), MODELS=default|all|<key>,…, FORCE=1 (fill a model again; image tags are
#   immutable), IMAGE_REPO (SIDE=lake). HF_TOKEN comes from the side's secret: do not log it, and do not write it to
#   the cache (a location that syncs to S3).
# =============================================================================
set -euo pipefail
BUCKET="${BUCKET:?}"
SIDE="${SIDE:-gpu}"
FILL="${FILL:-all}"
MODELS="${MODELS:-default}"
FORCE="${FORCE:-0}"
REGION="${AWS_REGION:-${AWS_DEFAULT_REGION:?}}"
WORK="${CODEBUILD_SRC_DIR:-/tmp}/cache-fill"
MANIFEST="$WORK/cache_manifest.json"
# each side's code prefix and the stack that uploads it
CODE=code/scripts CODE_STACK=PhysicalAiAutoBase
[ "$SIDE" != lake ] || { CODE=pipeline/ingest CODE_STACK=PhysicalAiAutoIngest MANIFEST="$WORK/lake_cache_manifest.json"; }
# Outside cache/, which a runtime can write in writable mode: only the fill roles can write cache-fill/.
DONE_PREFIX="s3://$BUCKET/cache-fill/markers"
case "$SIDE" in gpu|lake) ;; *) echo "SIDE must be gpu|lake (got '$SIDE')"; exit 2 ;; esac
case "$FILL" in all|models|image|curator|nurec|scenario) ;; *) echo "FILL must be all|models|image|curator|nurec|scenario (got '$FILL')"; exit 2 ;; esac
case "$FORCE" in 0|1) ;; *) echo "FORCE must be 0 or 1"; exit 2 ;; esac
[ "$SIDE.$FILL" != lake.curator ] || { echo "FILL=curator is for SIDE=gpu only (the data lake holds no Curator image)"; exit 2; }
[ "$SIDE.$FILL" != lake.nurec ] || { echo "FILL=nurec is for SIDE=gpu only (the data lake holds no NuRec image)"; exit 2; }
[ "$SIDE.$FILL" != lake.scenario ] || { echo "FILL=scenario is for SIDE=gpu only (the scenario job runs on the GPU side)"; exit 2; }
[ "$SIDE.$FILL" != lake.image ] || [ -n "${IMAGE_REPO:-}" ] \
  || { echo "FILL=image with SIDE=lake needs IMAGE_REPO (the project sets it while captions run on Batch)"; exit 2; }
# the venvs need Python 3.12 or newer (runtime-versions in stacks/cache_fill_stack.py)
python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))' \
  || { echo "cache fill needs Python 3.12 or newer (python3 is $(python3 -V 2>&1))"; exit 2; }
mkdir -p "$WORK"
# CodeBuild gets only this file, so it loads the pins itself (docs/pinned-dependencies.md)
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/$CODE/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || { echo "FAIL: no complete $CODE/pins.env in s3://$BUCKET (run: pai infra deploy $CODE_STACK)" >&2; exit 1; }
rm -f "$PINS_ENV"
aws s3 cp "s3://$BUCKET/$CODE/${MANIFEST##*/}" "$MANIFEST" --quiet

# Check the manifest and print the targets: key repo_id repo_type revision, and for SIDE=lake include key marker
targets() {
  python3 - "$MANIFEST" "$MODELS" "$SIDE" <<'PY'
import json, re, sys
m = json.load(open(sys.argv[1]))
models, want, side = m["models"], sys.argv[2], sys.argv[3]
keys = list(models) if want == "all" else m["default_models"] if want == "default" else [k.strip() for k in want.split(",") if k.strip()]
bad = [k for k in keys if k not in models]
if bad:
    sys.exit(f"unknown model key(s) {bad}; known: {sorted(models)}")
for k in keys:
    e = models[k]
    if not re.fullmatch(r"[0-9a-f]{40}", e["revision"]):
        sys.exit(f"{k}: revision must be a 40-hex commit (a pinned commit, not a branch or tag), got {e['revision']!r}")
    if not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", e["repo_id"]) or e.get("repo_type", "model") not in ("model", "dataset"):
        sys.exit(f"{k}: bad repo_id / repo_type")
    line = [k, e["repo_id"], e.get("repo_type", "model"), e["revision"]]
    if side == "lake":
        inc = e.get("include")
        if not (isinstance(inc, list) and len(inc) == 1 and re.fullmatch(r"[A-Za-z0-9_-]+/\*", inc[0])):
            sys.exit(f"{k}: include must be one pattern <folder>/*, got {inc!r}")
        tar = f"/{inc[0][:-2]}.tar"
        key, marker = e.get("key", ""), e.get("marker", "")
        if not (re.fullmatch(r"models/[A-Za-z0-9=._/-]+", key) and key.endswith(tar) and ".." not in key):
            sys.exit(f"{k}: the tar key must be models/…{tar}, got {key!r}")
        line += [inc[0], key, marker]
    print(*line)
PY
}

# click: the hf CLI imports it, and typer 0.27 and later do not install it
hf_cli() {
  [[ "$PIN_HF_HUB_VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "bad PIN_HF_HUB_VERSION $PIN_HF_HUB_VERSION"; exit 2; }
  python3 -m venv "$WORK/venv" && "$WORK/venv/bin/pip" install -q "huggingface_hub[cli,hf_xet]==$PIN_HF_HUB_VERSION" "click==$PIN_HF_CLI_CLICK_VERSION"
}

fill_models() {
  local list key repo rtype rev dir marker local_hf n=0
  list=$(targets) || exit 2
  hf_cli
  local_hf="$WORK/hf"
  while read -r key repo rtype rev; do
    [ -n "$key" ] || continue
    dir="$([ "$rtype" = dataset ] && echo datasets || echo models)--${repo//\//--}"
    marker="$DONE_PREFIX/$key@$rev"
    if [ "$FORCE" = 0 ] && aws s3 ls "$marker" >/dev/null 2>&1; then
      echo "[fill] $key ($repo@${rev:0:12}): already in the cache — skip (FORCE=1 to redo)"; continue
    fi
    echo "[fill] $key: $repo@$rev → s3://$BUCKET/cache/hf/hub/$dir/"
    rm -rf "$local_hf"
    HF_HOME="$local_hf" "$WORK/venv/bin/hf" download "$repo" --repo-type "$rtype" --revision "$rev" --quiet >/dev/null \
      || { echo "[fill] FAIL: $repo download (the lines above; a 403 means the token's account has not accepted the licence on huggingface.co)"; exit 1; }
    # s3 sync follows the snapshot's symlinks into blobs/ and sends the real files
    aws s3 sync "$local_hf/hub/$dir/snapshots/$rev/" "s3://$BUCKET/cache/hf/hub/$dir/snapshots/$rev/" --only-show-errors
    printf '%s' "$rev" | aws s3 cp - "s3://$BUCKET/cache/hf/hub/$dir/refs/main" --quiet
    date -u +%FT%TZ | aws s3 cp - "$marker" --quiet
    rm -rf "$local_hf"   # one model at a time (to stay within the 128 GB disk)
    n=$((n + 1))
  done <<< "$list"
  echo "[fill] models done ($n filled)"
}

# The BuildKit daemon, a privileged container with this push login, runs from a digest-pinned image: the buildx
# default is a moving tag.
registry_and_builder() {
  local acct reg bk
  acct=$(aws sts get-caller-identity --query Account --output text)
  reg="$acct.dkr.ecr.$REGION.amazonaws.com"
  aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$reg" >/dev/null
  bk=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("buildkit_image", ""))' "$MANIFEST")
  [[ "$bk" =~ ^[a-z0-9./-]+:[A-Za-z0-9._-]+@sha256:[0-9a-f]{64}$ ]] || { echo "[image] no digest-pinned buildkit_image in the manifest" >&2; exit 2; }
  docker buildx inspect pai-builder >/dev/null 2>&1 \
    || docker buildx create --name pai-builder --driver docker-container --driver-opt "image=$bk" >/dev/null
  echo "$reg"
}

fill_images() {
  local reg repo=pai-auto/cache/alpasim-base bc=pai-auto/cache/alpasim-buildcache url name ref tag
  reg=$(registry_and_builder) || exit 2
  url=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["alpasim_repo"])' "$MANIFEST")
  [ "$url" = https://github.com/NVlabs/alpasim.git ] || { echo "unexpected alpasim_repo $url"; exit 2; }
  rm -rf "$WORK/alpasim"
  git clone -q "$url" "$WORK/alpasim"   # once; checkout switches between the commits
  # DCGM / dcgm-exporter is removed by default (the reason: scripts/alpasim_dockerfile.py); ALPASIM_DCGM_EXPORTER=1
  # keeps it
  local dcgm="${ALPASIM_DCGM_EXPORTER:-0}" strip suffix
  case "$dcgm" in 0|1) ;; *) echo "ALPASIM_DCGM_EXPORTER must be 0 or 1"; exit 2 ;; esac
  [ "$dcgm" = 1 ] || aws s3 cp "s3://$BUCKET/code/scripts/alpasim_dockerfile.py" "$WORK/alpasim_dockerfile.py" --quiet
  # the patches of the pinned commit: their key goes into the tag (docs/alpasim-patches.md)
  aws s3 cp "s3://$BUCKET/code/scripts/alpasim_patches.sh" "$WORK/alpasim_patches.sh" --quiet
  . "$WORK/alpasim_patches.sh"
  alpasim_patches_fetch "$WORK/alpasim-patches"
  python3 -c 'import json,sys
for k, v in json.load(open(sys.argv[1]))["alpasim_images"].items():
    if not k.startswith("_"): print(k, v)' "$MANIFEST" | while read -r name ref; do
    [[ "$ref" =~ ^[0-9a-f]{40}$ ]] || { echo "[image] $name: ref must be a 40-hex commit, got $ref"; exit 2; }
    git -C "$WORK/alpasim" checkout -q --force "$ref" && git -C "$WORK/alpasim" clean -qfdx
    git -C "$WORK/alpasim" lfs pull >/dev/null 2>&1 || true   # as run_alpasim.sh does (no LFS: continue)
    # -nodcgm, as in run_alpasim.sh and desktop_setup.sh: the tag with DCGM never serves as the image without it
    suffix=""
    if [ "$dcgm" != 1 ]; then
      strip=$(python3 "$WORK/alpasim_dockerfile.py" strip "$WORK/alpasim/Dockerfile") \
        || { echo "[image] $name: cannot remove DCGM from AlpaSim's Dockerfile at $ref (unexpected layout)"; exit 2; }
      [ "$strip" = stripped ] && suffix=-nodcgm && echo "[image] $name: NVIDIA DCGM / dcgm-exporter removed from the build"
    fi
    # only the pinned commit gets the patches; another one (AlpaGym's) gets a warning and no key
    alpasim_patches_apply "$WORK/alpasim" "$WORK/alpasim-patches"
    [ -z "$ALPASIM_PATCH_TAG" ] || echo "[image] $name: AlpaSim patches ${ALPASIM_PATCHES[*]} (${ALPASIM_PATCH_TAG#-})"
    tag="${ref:0:12}$suffix$ALPASIM_PATCH_TAG"
    # The tags are IMMUTABLE, so FORCE=1 cannot rebuild an image. To rebuild, change the tag (the commit).
    if aws ecr describe-images --repository-name "$repo" --image-ids imageTag="$tag" >/dev/null 2>&1; then
      echo "[image] $name: $repo:$tag already in ECR — skip (tags are immutable)"; continue
    fi
    echo "[image] $name: building AlpaSim $ref → $repo:$tag"
    # As run_alpasim.sh. mode=min: mode=max would also write the intermediate stages (with the NGC dcgm-exporter) to
    # the ECR build cache.
    docker buildx build --builder pai-builder \
      --cache-from "type=registry,ref=$reg/$bc:alpasim-base" \
      --cache-to "type=registry,ref=$reg/$bc:alpasim-base,mode=min,image-manifest=true,oci-mediatypes=true" \
      -t "$reg/$repo:$tag" --push "$WORK/alpasim"
    echo "[image] $name: pushed $repo:$tag"
  done
}

fill_curator() {
  local reg repo=pai-auto/cache/cosmos-curate url name ref commit tag src df pips
  # No HF token: do not give it to upstream's renderer or build.
  unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
  reg=$(registry_and_builder) || exit 2
  url=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["curator_repo"])' "$MANIFEST")
  [ "$url" = https://github.com/NVIDIA/cosmos-curator.git ] || { echo "unexpected curator_repo $url"; exit 2; }
  aws s3 cp "s3://$BUCKET/code/scripts/curator_dockerfile.py" "$WORK/curator_dockerfile.py" --quiet
  # the imports of upstream's renderer, pinned, in this venv only
  mapfile -t pips < <(python3 -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["curator_render_pip"]))' "$MANIFEST")
  for p in "${pips[@]}"; do [[ "$p" =~ ^[A-Za-z0-9._-]+==[0-9][0-9A-Za-z.]*$ ]] || { echo "[curator] unpinned render package $p"; exit 2; }; done
  python3 -m venv "$WORK/curator-venv" && "$WORK/curator-venv/bin/pip" install -q "${pips[@]}"
  python3 "$WORK/curator_dockerfile.py" entries "$MANIFEST" | while read -r name ref commit tag; do
    if aws ecr describe-images --repository-name "$repo" --image-ids imageTag="$tag" >/dev/null 2>&1; then
      echo "[curator] $name: $repo:$tag already in ECR — skip (tags are immutable)"; continue
    fi
    src="$WORK/cosmos-curate-$name"; df="$WORK/curator-$name.Dockerfile"
    rm -rf "$src"
    git clone -q --depth 1 --branch "$ref" "$url" "$src"
    [ "$(git -C "$src" rev-parse HEAD)" = "$commit" ] \
      || { echo "[curator] $name: $ref is $(git -C "$src" rev-parse HEAD) upstream, not the pinned $commit"; exit 2; }
    # The render of upstream's CLI, so the Dockerfile matches what run_curate.sh builds; it reads the working directory.
    # import rich.console first: image_app calls rich.console.Console() after a bare `import rich`, which works only
    # through upstream's CLI.
    ( cd "$src" && "$WORK/curator-venv/bin/python" -I -c 'import sys
import rich.console
sys.path.insert(0, sys.argv[1])
from cosmos_curate.client.image_cli.image_app import build
build(curator_path=sys.argv[1], dockerfile_output_path=sys.argv[2], dry_run=True)' "$src" "$df" )
    python3 "$WORK/curator_dockerfile.py" pin "$df" "$MANIFEST" "$name" >/dev/null \
      || { echo "[curator] $name: the rendered Dockerfile builds on an image other than the pinned base — not built"; exit 2; }
    echo "[curator] $name: building cosmos-curate $ref ($commit) → $repo:$tag"
    # the arguments of upstream's docker_utils.build, with --push for --load
    docker buildx build --builder pai-builder --ulimit nofile=65536 --progress=plain --network=host \
      -f "$df" -t "$reg/$repo:$tag" --push "$src"
    echo "[curator] $name: pushed $repo:$tag"
    rm -rf "$src"
  done
}

# As NuRec's install guide builds them. One missing image builds both and pushes only that one.
fill_nurec() {
  local acct reg url commit release deps digest base tag src ob dev=pai-nurec-dev:local repo tar loaded err missing=()
  # The build reads no gated data, so no token goes into a container, also when bin/cache_fill.py did not start it
  unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
  read -r url commit release deps digest base < <(python3 -I -c 'import json,sys
m = json.load(open(sys.argv[1])); e = m["nurec_images"]
print(m["nurec_repo"], e["commit"], e["release"], e["dev_deps"], e["dev_deps_digest"], e["run_base_digest"])' "$MANIFEST")
  [ "$url" = https://github.com/NVIDIA/NuRec.git ] || { echo "unexpected nurec_repo $url"; exit 2; }
  [[ "$commit" =~ ^[0-9a-f]{40}$ && "$release" =~ ^[0-9]{2}\.[0-9]{2}$ ]] \
    || { echo "[nurec] the commit must be 40 hex and the release YY.MM (got $commit $release)"; exit 2; }
  [[ "$deps" == ghcr.io/nvidia/nurec/nurec_dev_deps:"$release" && "$digest" =~ ^sha256:[0-9a-f]{64}$ && "$base" =~ ^sha256:[0-9a-f]{64}$ ]] \
    || { echo "[nurec] nurec_dev_deps must be the $release tag by digest, and the run base a digest (got $deps $digest $base)"; exit 2; }
  tag=${commit:0:12}
  # Only a missing image builds: any other answer (no repository, a denied or failed read) stops before hours of build
  for repo in pai-auto/cache/nurec-run pai-auto/cache/nurec-tools; do
    err=$(aws ecr describe-images --repository-name "$repo" --image-ids imageTag="$tag" 2>&1 >/dev/null) && continue
    case "$err" in
      *ImageNotFoundException*) missing+=("$repo") ;;
      *) echo "[nurec] cannot check $repo:$tag in ECR: ${err:0:300}"; exit 2 ;;
    esac
  done
  if [ "${#missing[@]}" = 0 ]; then
    echo "[nurec] pai-auto/cache/nurec-run:$tag and nurec-tools:$tag already in ECR — skip (tags are immutable)"; return 0
  fi
  src="$WORK/nurec" ob="$WORK/nurec-bazel"
  rm -rf "$src" "$ob" && mkdir -p "$ob/build-home" "$ob/ccache"
  # The whole history, as the guide clones: NuRec's version string counts the commits since its VERSION_FILE changed
  git clone -q --branch "$release" "$url" "$src"
  [ "$(git -C "$src" rev-parse HEAD)" = "$commit" ] \
    || { echo "[nurec] $release is $(git -C "$src" rev-parse HEAD) upstream, not the pinned $commit"; exit 2; }
  grep -qF "digest = \"$base\"" "$src/MODULE.bazel" \
    || { echo "[nurec] MODULE.bazel at $commit does not pull the pinned run base $base (NUREC_RUN_BASE_DIGEST)"; exit 2; }
  grep -q '^ARG BASE_IMAGE' "$src/deps/docker/Dockerfile-dev.build" \
    || { echo "[nurec] deps/docker/Dockerfile-dev.build at $commit has no BASE_IMAGE argument"; exit 2; }
  echo "[nurec] building NuRec $release ($commit): dev image on $deps@$digest"
  docker pull -q "$deps@$digest" >/dev/null
  # NuRec's build steps use Docker's default bridge, never the host network, so the Docker API on this container's
  # loopback is out of their reach. They get no AWS credentials.
  docker buildx build --builder default --progress=plain --build-arg BASE_IMAGE="$deps@$digest" \
    -t "$dev" -f "$src/deps/docker/Dockerfile-dev.build" --load "$src/deps/docker"
  # NuRec's nurec_dev settings. No --gpus: .bazelrc sets the CUDA architectures, and nothing here runs on a GPU.
  {
    printf 'build --action_env="HOME=%s"\n' "$ob/build-home"
    printf 'build --host_action_env="HOME=%s"\n' "$ob/build-home"
    printf 'build --host_action_env="CCACHE_DIR=%s"\n' "$ob/ccache"
    printf 'build --sandbox_writable_path="%s"\n' "$ob/build-home" "$ob/ccache"
  } > "$ob/nurec.bazelrc"
  chown -R 1000:1000 "$src" "$ob"
  docker run --rm --shm-size=64g --user 1000:1000 \
    --env HOME="$ob/build-home" --env USER=developer --env CCACHE_DIR="$ob/ccache" \
    --volume "$src:$src" --volume "$ob:$ob" --workdir "$src" "$dev" \
    bazelisk --output_base="$ob/out" --bazelrc="$ob/nurec.bazelrc" build --output_groups=+tarball \
      //:run //apps:nurec_tools //:load_run_image_oci //apps:load_nurec_tools_image_oci
  # The push login only after the build: no ECR login is on this host while the build steps run
  acct=$(aws sts get-caller-identity --query Account --output text)
  reg="$acct.dkr.ecr.$REGION.amazonaws.com"
  aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$reg" >/dev/null
  for repo in "${missing[@]}"; do
    case "$repo" in
      */nurec-run) tar="$src/bazel-bin/load_run_image_oci/tarball.tar" loaded=ghcr.io/nvidia/nurec/nurec_run:latest ;;
      *) tar="$src/bazel-bin/apps/load_nurec_tools_image_oci/tarball.tar" loaded=ghcr.io/nvidia/nurec/nurec_tools:latest ;;
    esac
    [ -f "$tar" ] || { echo "[nurec] the build wrote no $tar"; exit 2; }
    # oci_load tags upstream's :latest on this host only; only the ECR tag is pushed
    docker load -q -i "$tar" >/dev/null
    docker tag "$loaded" "$reg/$repo:$tag" && docker rmi "$loaded" >/dev/null
    docker push -q "$reg/$repo:$tag" >/dev/null
    echo "[nurec] pushed $repo:$tag"
  done
  rm -rf "$src" "$ob"
}

# --- SIDE=lake -----------------------------------------------------------------------------------------------------
# The role has no list grant, so a missing key answers 403: any failure counts as missing.
lake_has() { aws s3api head-object --bucket "$BUCKET" --key "$1" >/dev/null 2>&1; }

# <folder> <top> <tar>: refuse a <top>/ with no regular file (for blocklist/, each folder that
# scripts/cosmos3/text_guard.sh reads), then tar it with owner 0. A link becomes a link member, which lake_tar_check
# refuses.
lake_tar() {
  python3 -I - "$@" <<'PY'
import os, sys, tarfile
d, top, out = sys.argv[1:4]
root = os.path.join(d, top)
for n in ["", *(("custom", "exact_match", "whitelist", "nltk_data") if top == "blocklist" else ())]:
    p = os.path.join(root, n) if n else root
    files = (os.path.join(r, f) for r, _, fs in os.walk(p) for f in fs)
    if os.path.islink(p) or not os.path.isdir(p) or not any(os.path.isfile(f) and not os.path.islink(f) for f in files):
        sys.exit(f"[fill] FAIL: {top}/{n} of the download is missing or empty: nothing uploaded")


def owner(ti):
    ti.uid = ti.gid = 0
    ti.uname = ti.gname = ""
    return ti


with tarfile.open(out, "w", format=tarfile.PAX_FORMAT) as t:
    t.add(root, arcname=top, filter=owner)
PY
}

# <tar> <top>: every member is a regular file or a folder below <top>/, with no absolute path and no ..
lake_tar_check() {
  python3 -I - "$@" <<'PY'
import sys, tarfile
pack, top = sys.argv[1:3]
with tarfile.open(pack) as t:
    bad = [
        m.name
        for m in t.getmembers()
        if not (m.isreg() or m.isdir()) or m.name.startswith("/") or ".." in m.name.split("/") or m.name.split("/")[0] != top
    ]
if bad:
    sys.exit(f"[fill] FAIL: {len(bad)} member(s) of the tar are not a regular file or a folder below {top}/ (first: {bad[0]}): nothing uploaded")
PY
}

# The word lists of the caption job's text guardrail. For each missing one: the
# licence check before any download (the token on stdin, never in argv), the download of its include folder, the
# checks, the tar, then its marker.
fill_lake_models() {
  local list key repo rtype rev include tar marker top d pack out rc level msg n=0
  list=$(targets) || exit 2
  aws s3 cp "s3://$BUCKET/$CODE/hf_access.py" "$WORK/hf_access.py" --quiet
  aws s3 cp "s3://$BUCKET/$CODE/hf_gated.json" "$WORK/hf_gated.json" --quiet
  hf_cli
  while read -r key repo rtype rev include tar marker <&3; do
    [ -n "$key" ] || continue
    [ "s3://$BUCKET/$marker" = "$DONE_PREFIX/$key@$rev" ] \
      || { echo "[fill] $key: the list's marker '$marker' is not $DONE_PREFIX/$key@$rev"; exit 2; }
    if [ "$FORCE" = 0 ] && lake_has "$marker" && lake_has "$tar"; then
      echo "[fill] $key ($repo@${rev:0:12}): its tar and marker are in s3://$BUCKET — skip (FORCE=1 to redo)"; continue
    fi
    # LakeHfToken is in this, the data-lake, region: the hint names it as --src-region
    [[ "${HF_TOKEN:-}" == hf_* ]] \
      || { echo "[fill] FAIL: HF_TOKEN holds no Hugging Face token (still the generated value? run: pai secrets set hf --overwrite --src-region $REGION): nothing downloaded"; exit 1; }
    # Exit 3: the token's account has not accepted the licence; 2: the Hub refused the token
    rc=0
    out=$(printf '%s' "$HF_TOKEN" | timeout 120 python3 -I "$WORK/hf_access.py" runner --gated "$WORK/hf_gated.json" "$repo") || rc=$?
    while IFS=$'\t' read -r level msg; do [ -z "$level" ] || echo "[fill] hf: $level $msg"; done <<< "$out"
    [ "$rc" = 0 ] || { echo "[fill] FAIL: the licence check of $repo ended with exit $rc (the hf lines above): nothing downloaded"; exit 1; }
    top=${include%/\*} d="$WORK/lake-$key" pack="$WORK/$key.tar"
    echo "[fill] $key: $repo@$rev $include → s3://$BUCKET/$tar"
    rm -rf "$d" "$pack"
    HF_HOME="$WORK/hf-home" "$WORK/venv/bin/hf" download "$repo" --repo-type "$rtype" --revision "$rev" \
      --include "$include" --local-dir "$d" --quiet >/dev/null </dev/null \
      || { echo "[fill] FAIL: $repo download (the lines above)"; exit 1; }
    lake_tar "$d" "$top" "$pack" || exit 1
    lake_tar_check "$pack" "$top" || { rm -f "$pack"; exit 1; }
    aws s3api put-object --bucket "$BUCKET" --key "$tar" --body "$pack" --checksum-algorithm SHA256 >/dev/null
    date -u +%FT%TZ > "$pack.marker"
    aws s3api put-object --bucket "$BUCKET" --key "$marker" --body "$pack.marker" >/dev/null
    rm -rf "$d" "$pack" "$pack.marker"
    n=$((n + 1))
  done 3<<< "$list"
  rm -rf "$WORK/hf-home"
  echo "[fill] models done ($n filled)"
}

# the list's build files of image <name>
image_files() {   # <name>
  python3 -I - "$MANIFEST" "$1" <<'PY'
import json, re, sys
img = json.load(open(sys.argv[1])).get("images", {}).get(sys.argv[2])
if img is None:
    sys.exit(f"[image] the list has no {sys.argv[2]} image (an older deploy of the side's stack): not built")
files = img.get("files") or {}
bad = [n for n in files if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", n)]
if not files or bad:
    sys.exit(f"[image] the list names no {sys.argv[2]} image files, or bad names {bad}: not built")
print("\n".join(sorted(files)))
PY
}

# <name> <context> [<repository>]: refuse the build unless the files, the FROM images, the base and build args (by
# digest, as pins.env), the repository and the tag (stacks/pins.py caption_tag) are the list's. Prints the tag, the
# Dockerfile's name, the repository, then one build arg per line.
image_check() {
  python3 -I - "$MANIFEST" "$1" "$2" "$3" "${PIN_PYTHON_312_SLIM:-}" <<'PY'
import hashlib, json, os, re, sys
from pathlib import Path

manifest, name, ctx, repo, pinned = sys.argv[1:6]
img = json.load(open(manifest))["images"][name]
files, base, args = img["files"], img.get("base", ""), img.get("args") or {}
stages = img.get("stages") or {}
BY_DIGEST = r"[a-z0-9./-]+:[A-Za-z0-9._-]+@sha256:[0-9a-f]{64}"


def no(why):
    sys.exit(f"[image] FAIL: {why}: not built")


have = sorted(p.name for p in Path(ctx).iterdir())
if have != sorted(files):
    no(f"the context holds {have}, not the list's {sorted(files)}")
for n, want in files.items():
    got = hashlib.sha256((Path(ctx) / n).read_bytes()).hexdigest()
    if got != want:
        no(f"{n} has sha256 {got}, not the list's {want}")
dfs = [n for n in files if n == "Dockerfile" or n.endswith(".Dockerfile")]
if len(dfs) != 1:
    no(f"the list names {len(dfs)} Dockerfiles, not 1")
for s, a in stages.items():
    if not (re.fullmatch(r"[a-z][a-z0-9-]*", s) and a in args and re.fullmatch(BY_DIGEST, str(args[a]))):
        no(f"the build stage {s!r} does not build on an image of the list's build args by digest")
text = (Path(ctx) / dfs[0]).read_text()
froms = [line.split() for line in text.splitlines() if re.match(r"\s*FROM\s", line, re.I)]
first = "".join(f"FROM ${{{a}}} AS {s}, then " for s, a in stages.items())
if froms != [*(["FROM", f"${{{a}}}", "AS", s] for s, a in stages.items()), ["FROM", "${BASE_IMAGE}"]]:
    no(f"{dfs[0]} must have {first}one FROM ${{BASE_IMAGE}}")
# BuildKit also pulls an image for COPY --from, RUN --mount=…,from= and a syntax directive; --from=<stage> of a build
# stage above takes no other image
own = re.compile(r"--from=(?:%s)(?=\s)" % "|".join(map(re.escape, stages))) if stages else None
lines = [own.sub("", x) if own else x for x in text.splitlines()]
if any(re.search(r"--from|\bfrom=", x, re.I) for x in lines if not x.lstrip().startswith("#")) or any(
    re.match(r"\s*#\s*syntax\s*=", x, re.I) for x in lines
):
    no(f"{dfs[0]} takes an image other than ${{BASE_IMAGE}}{' and its build stages' if stages else ''} (--from, from= or a syntax directive)")
if not pinned or base != pinned or not re.fullmatch(BY_DIGEST, base):
    no(f"the base {base!r} is not the PYTHON_312_SLIM pin of pins.env by digest")
for k, v in args.items():
    if not (re.fullmatch(r"PIN_[A-Z0-9_]+", k) and isinstance(v, str) and re.fullmatch(r"[A-Za-z0-9._:@/+-]+", v)):
        no(f"bad build arg {k}")
    if os.environ.get(k) != v:
        no(f"the build arg {k} is not its value in pins.env")
repo = repo or img.get("repo") or ""
if img.get("repo") != repo or not re.fullmatch(r"[a-z0-9][a-z0-9/_.-]*", repo):
    no(f"the repository {repo} is not the list's repository {img.get('repo')}")
doc = json.dumps({"base": base, "args": args, "files": files}, sort_keys=True, separators=(",", ":"))
tag = hashlib.sha256(doc.encode()).hexdigest()[:12]
if img.get("tag") != tag:
    no(f"the list's tag {img.get('tag')!r} is not the key of its base, args and files ({tag})")
var = f"{name.upper()}_IMAGE_TAG"
out = [tag, dfs[0], repo, f"BASE_IMAGE={base}", f"{var}={tag}", *(f"{k}={v}" for k, v in sorted(args.items()))]
print(*out, sep="\n")
PY
}

# The caption image (SIDE=lake) or the scenario preview image (SIDE=gpu), from the checked list files only, pushed to
# this account and region only. No HF token: the images hold no weights, word lists or data.
fill_image() {   # <name> <folder of its files under $CODE/, or ""> [<repository>; default: the list's]
  local name="$1" dir="$2" repo="${3:-}" ctx names f out tag df reg a args=()
  unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
  ctx="$WORK/$name-image"
  rm -rf "$ctx" && mkdir -p "$ctx"
  names=$(image_files "$name") || exit 2
  while read -r f <&3; do
    aws s3 cp "s3://$BUCKET/$CODE/$dir$f" "$ctx/$f" --quiet
  done 3<<< "$names"
  out=$(image_check "$name" "$ctx" "$repo") || exit 2
  { read -r tag; read -r df; read -r repo; while read -r a; do args+=(--build-arg "$a"); done; } <<< "$out"
  if aws ecr describe-images --repository-name "$repo" --image-ids imageTag="$tag" >/dev/null 2>&1; then
    echo "[image] $name: $repo:$tag already in ECR — skip (tags are immutable)"; return 0
  fi
  reg=$(registry_and_builder) || exit 2
  echo "[image] $name: building $df → $repo:$tag"
  docker buildx build --builder pai-builder --progress=plain "${args[@]}" -f "$ctx/$df" -t "$reg/$repo:$tag" \
    --push "$ctx"
  echo "[image] $name: pushed $repo:$tag"
  rm -rf "$ctx"
}

if [ "$SIDE" = lake ]; then
  case "$FILL" in
    models) fill_lake_models ;;
    image) fill_image caption "" "$IMAGE_REPO" ;;
    all)
      fill_lake_models
      if [ -n "${IMAGE_REPO:-}" ]; then fill_image caption "" "$IMAGE_REPO"
      else echo "[image] no IMAGE_REPO (no caption job on Batch): no caption image"
      fi ;;
  esac
else
  case "$FILL" in
    models) fill_models ;;
    image) fill_images ;;
    curator) fill_curator ;;
    nurec) fill_nurec ;;
    scenario) fill_image scenario scenario/ ;;
    all) fill_models; fill_images ;;
  esac
fi
echo "[fill] done"
