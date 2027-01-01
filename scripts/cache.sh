#!/bin/bash
# =============================================================================
# cache.sh — mount the S3 Files shared cache and point the HF, torch, pip and apt caches at it (source this file).
#   No uv cache: uv commits its temporary files with hard links, which fail on S3 Files ("Too many links").
#   Read-only mode (SSM /pai-auto/base/cache-mode or PAI_CACHE_MODE): the shared cache at /mnt/cache-shared, local
#   caches, and a model from the shared cache only with a fill marker, as only cache fill writes it. No overlayfs: its
#   copy-up fails with EIO on S3 Files. Without a mount (CACHE=0, no file system, a failed install) the run goes on.
# Do not write tokens or other secrets here: this location is synced to S3.
# =============================================================================
CACHE_MANIFEST=/opt/cache_manifest.json

# HF_HOME alone is not enough: an HF_HUB_CACHE or TRANSFORMERS_CACHE in the env wins. The token stays out of the cache,
# which is synced to S3.
hf_cache_env() {
  export HF_HOME="$1" HF_HUB_CACHE="$1/hub" HUGGINGFACE_HUB_CACHE="$1/hub" TRANSFORMERS_CACHE="$1/hub" \
    HF_DATASETS_CACHE="$1/datasets" HF_XET_CACHE="$1/xet" HF_TOKEN_PATH="${HOME:-/root}/.cache/huggingface/token"
}

cache_rev() {   # the pinned revision; empty when the manifest has none
  [ -s "$CACHE_MANIFEST" ] || return 0
  python3 -c 'import json,sys
for m in json.load(open(sys.argv[1]))["models"].values():
    if m["repo_id"] == sys.argv[2]: print(m["revision"])' "$CACHE_MANIFEST" "$1" 2>/dev/null | head -1
}

# pinned_rev <repo_id> [override]: the override, else the manifest's revision. It fails unless that is a 40-hex commit
# (ALLOW_UNPINNED=1 allows a moving ref).
pinned_rev() {
  local r="${2:-}"
  if [ -n "$r" ]; then
    if [[ "$r" =~ ^[0-9a-f]{40}$ ]]; then echo "$r"; return 0; fi
    [ "${ALLOW_UNPINNED:-0}" = 1 ] && { echo "WARN: $1 revision '$r' is not a commit — ALLOW_UNPINNED=1, using it" >&2; echo "$r"; return 0; }
    echo "FAIL: $1 revision '$r' must be a 40-hex commit (ALLOW_UNPINNED=1 to override)" >&2; return 1
  fi
  r=$(cache_rev "$1")
  if [[ "$r" =~ ^[0-9a-f]{40}$ ]]; then echo "$r"; return 0; fi
  [ "${ALLOW_UNPINNED:-0}" = 1 ] && { echo "WARN: no pinned revision for $1 — ALLOW_UNPINNED=1, using main" >&2; echo main; return 0; }
  echo "FAIL: no pinned revision for $1 in pins/cache.json (deployed as code/scripts/cache_manifest.json; ALLOW_UNPINNED=1 to override)" >&2; return 1
}

# The image of docker buildx create. The buildx default is a moving tag, and that privileged container does the build
# and the cache push: so fail without a digest pin.
buildkit_image() {
  local img
  img=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("buildkit_image", ""))' "$CACHE_MANIFEST" 2>/dev/null)
  if [[ "$img" =~ ^[a-z0-9./-]+:[A-Za-z0-9._-]+@sha256:[0-9a-f]{64}$ ]]; then echo "$img"; return 0; fi
  echo "FAIL: no digest-pinned buildkit_image in pins/cache.json (deployed as code/scripts/cache_manifest.json)" >&2; return 1
}

# apt_cached <apt-get install args…>, after apt-get update (APT_TIMEOUT=<N>m sets a timeout). One directory per
# distribution and architecture: the NVIDIA CUDA repository reuses .deb names across Ubuntu releases. The shared cache
# is not apt's archive: apt trusts a file there by its size, and its lock blocks other instances. So only files whose
# SHA256 matches the verified index (--print-uris) are copied in: a replaced file cannot change what gets installed.
_apt_sha256_ok() {   # <file> <SHA256 hex>
  [ "$(sha256sum < "$1" | cut -d' ' -f1)" = "$2" ]
}
_apt_size() { local s; s=$(wc -c 2>/dev/null < "$1") && echo $((s)); }
apt_cached() {
  local arc="${PAI_SCRATCH:-/var/cache}/pai-apt" d shared="" uri name size hash e tmp n=0 hit=0 put=0 rc
  local -a want=() opt=(-o DPkg::Lock::Timeout=600 -o APT::Keep-Downloaded-Packages=true)
  opt+=(-o "Dir::Cache::archives=$arc/")
  sudo mkdir -p "$arc/partial" "$arc.in" || return 1
  d="$(. /etc/os-release 2>/dev/null && v="${VERSION_ID:-}" && echo "${ID:-}${v//./}")-$(dpkg --print-architecture 2>/dev/null)"
  if [[ "$d" =~ ^[a-z]+[0-9]+-[a-z0-9]+$ ]]; then
    if mountpoint -q /mnt/cache 2>/dev/null; then shared="/mnt/cache/apt/$d"
    elif mountpoint -q /mnt/cache-shared 2>/dev/null; then shared="/mnt/cache-shared/apt/$d"; fi   # no write-back
  fi
  if [ -n "$shared" ]; then
    # 'URI' <name> <size> SHA256:<hash> (without Acquire::ForceHash, --print-uris prints MD5). want: the cache misses
    while read -r uri name size hash; do
      [[ "$name" =~ ^[A-Za-z0-9][A-Za-z0-9.+~%_-]*\.deb$ && "$size" =~ ^[0-9]+$ ]] || continue
      [[ "$hash" =~ ^SHA256:[0-9a-f]{64}$ ]] || continue
      n=$((n + 1))
      if [ -f "$shared/$name" ] && [ "$(_apt_size "$shared/$name")" = "$size" ] \
         && sudo cp "$shared/$name" "$arc.in/$name" && _apt_sha256_ok "$arc.in/$name" "${hash#SHA256:}" \
         && sudo mv -f "$arc.in/$name" "$arc/$name"; then
        hit=$((hit + 1)); continue
      fi
      sudo rm -f "$arc.in/$name"
      want+=("$name $size")
    done < <(sudo apt-get "${opt[@]}" -o Acquire::ForceHash=SHA256 install --print-uris -qq -y "$@" 2>/dev/null | grep "^'")
  fi
  sudo DEBIAN_FRONTEND=noninteractive ${APT_TIMEOUT:+timeout "$APT_TIMEOUT"} apt-get "${opt[@]}" install -y -q "$@"; rc=$?
  if [ "$rc" = 0 ] && [ -n "$shared" ] && [ "${PAI_CACHE_MODE:-}" = writable ] && [ "${#want[@]}" -gt 0 ] \
     && sudo mkdir -p "$shared"; then
    for e in "${want[@]}"; do
      name="${e% *}" size="${e##* }"
      [ -f "$arc/$name" ] && [ "$(_apt_size "$arc/$name")" = "$size" ] || continue
      tmp=$(sudo mktemp "$shared/.put.XXXXXXXX") || continue
      if sudo cp "$arc/$name" "$tmp" && sudo chmod 0644 "$tmp" && sudo mv -f "$tmp" "$shared/$name"; then
        put=$((put + 1))
      else
        sudo rm -f "$tmp"
      fi
    done
  fi
  [ -z "$shared" ] \
    || echo "[apt-cache] $shared: $hit of $n file(s) from the cache, $put written back (${PAI_CACHE_MODE:-?})" >&2
  return "$rc"
}

cache_mode() {   # read-only / writable
  # writable only on ParameterNotFound (a stack without the key). Any other failure gives read-only, which works on both
  # deployments: writable on a read-only one fails at the first write.
  local m="${PAI_CACHE_MODE:-}" err
  if [ -z "$m" ]; then
    err=$(mktemp)
    m=$(aws ssm get-parameter --name /pai-auto/base/cache-mode --query Parameter.Value --output text 2>"$err") \
      || { grep -q ParameterNotFound "$err" && m=writable || m=read-only; }
    rm -f "$err"
  fi
  case "$m" in read-only|writable) echo "$m" ;; *) echo read-only ;; esac
}

# cache_link_filled <shared hub> <local hub>: bind-mount read-only each folder with its pinned snapshot and a fill
# marker (only the PhysicalAiAutoCacheFill CodeBuild writes markers); print the count. Not a link: a container that
# mounts only HF_HOME sees a submount, but a link dangles there (hf_hub_download: FileExistsError).
cache_link_filled() {
  local shared="$1" local_hub="$2" marks key repo rtype rev dir t warned="" n=0
  [ -s "$CACHE_MANIFEST" ] && [ -n "${BUCKET:-}" ] && [ -d "$shared" ] || { echo 0; return 0; }
  marks=$(aws s3 ls "s3://$BUCKET/cache-fill/markers/" 2>/dev/null | awk '{print $NF}')
  while read -r key repo rtype rev; do
    grep -qxF -- "$key@$rev" <<< "$marks" || continue
    dir="$([ "$rtype" = dataset ] && echo datasets || echo models)--${repo//\//--}"
    t="$local_hub/$dir"
    [ -d "$shared/$dir/snapshots/$rev" ] || continue
    if mountpoint -q "$t" 2>/dev/null || { [ -L "$t" ] && [ "$(readlink "$t")" = "$shared/$dir" ]; }; then
      n=$((n + 1)); continue   # from an earlier call
    fi
    if [ -e "$t" ] || [ -L "$t" ]; then   # a local download or another link stays. An empty folder is mounted again
      [ -d "$t" ] && [ ! -L "$t" ] && [ -z "$(ls -A "$t" 2>/dev/null)" ] || continue
    fi
    if sudo mkdir -p "$t" && sudo mount --bind "$shared/$dir" "$t" 2>/dev/null \
       && sudo mount -o remount,bind,ro "$t" 2>/dev/null; then
      n=$((n + 1)); continue
    fi
    sudo umount "$t" 2>/dev/null; sudo rmdir "$t" 2>/dev/null
    [ -n "$warned" ] || echo "[cache] WARNING: no read-only bind mount of $shared/$dir: linked instead" \
      "(a container that mounts only HF_HOME cannot follow the link)" >&2
    warned=1
    [ ! -e "$t" ] && ln -s "$shared/$dir" "$t" && n=$((n + 1))
  done < <(python3 -I - "$CACHE_MANIFEST" <<'PY' 2>/dev/null
import json, re, sys
for k, e in json.load(open(sys.argv[1]))["models"].items():
    t = e.get("repo_type", "model")
    if re.fullmatch(r"[a-z0-9_]+", k) and re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", e.get("repo_id", "")) \
            and t in ("model", "dataset") and re.fullmatch(r"[0-9a-f]{40}", e.get("revision", "")):
        print(k, e["repo_id"], t, e["revision"])
PY
)
  echo "$n"
}

# From code/scripts/ (only the BucketDeployment writes there), or on a desktop without BUCKET, from /opt
cache_load_fetch_verified() {
  local f rc
  if [ -z "${BUCKET:-}" ]; then [ -f /opt/fetch_verified.sh ] && . /opt/fetch_verified.sh; return; fi
  f=$(mktemp) || return 1
  aws s3 cp "s3://$BUCKET/code/scripts/fetch_verified.sh" "$f" --quiet && . "$f"
  rc=$?
  rm -f "$f"; return $rc
}

cache_mount() {
  [ -n "${BUCKET:-}" ] && aws s3 cp "s3://$BUCKET/code/scripts/cache_manifest.json" "$CACHE_MANIFEST" --quiet 2>/dev/null
  PAI_CACHE_MODE=$(cache_mode); export PAI_CACHE_MODE
  [ "${CACHE:-1}" = 1 ] || { echo "[cache] disabled (CACHE=0)"; return 0; }
  local fsid="${CACHE_FS_ID:-}" err
  if [ -z "$fsid" ]; then
    # Name any error but ParameterNotFound (such as AccessDenied), so it does not read as a region without a cache
    err=$(mktemp)
    fsid=$(aws ssm get-parameter --name /pai-auto/base/cache-fs-id --query Parameter.Value --output text 2>"$err") \
      || { grep -q ParameterNotFound "$err" \
             || echo "[cache] WARNING: cannot read /pai-auto/base/cache-fs-id: $(tr '\n' ' ' < "$err" | cut -c1-200)"
           fsid=""; }
    rm -f "$err"
  fi
  if [ -z "$fsid" ] || [ "$fsid" = None ]; then
    echo "[cache] no S3 Files cache configured in this region — continuing without cache"; return 0
  fi
  if ! command -v mount.s3files >/dev/null 2>&1; then
    # amazon-efs-utils >= 3.0 has the s3files mount helper; install_efs_utils checks the installer's pinned sha256
    { declare -F install_efs_utils >/dev/null || cache_load_fetch_verified; } \
      && install_efs_utils > /tmp/efs-utils-install.log 2>&1 \
      || { echo "[cache] amazon-efs-utils install failed (see /tmp/efs-utils-install.log) — no cache"; return 0; }
  fi
  sudo mkdir -p /mnt/cache
  if ! mountpoint -q /mnt/cache; then
    if [ "$PAI_CACHE_MODE" = read-only ]; then
      # the local caches go on the NVMe instance store when there is one (PAI_SCRATCH)
      local shared=/mnt/cache-shared root="${PAI_SCRATCH:-/var/lib}/pai-cache" n
      sudo mkdir -p "$shared"
      if ! mountpoint -q "$shared"; then
        timeout 180 sudo mount -t s3files -o ro "$fsid:/" "$shared" \
          || { echo "[cache] read-only mount of $fsid failed — continuing without cache"; return 0; }
      fi
      # root and the steps of other users (ubuntu on the desktop) must be able to write
      sudo mkdir -p "$root/hf/hub" "$root/pip" "$root/torch" && sudo chmod 1777 "$root/hf" "$root/hf/hub" "$root/pip" "$root/torch"
      n=$(cache_link_filled "$shared/hf/hub" "$root/hf/hub")
      hf_cache_env "$root/hf"
      export TORCH_HOME="$root/torch" PIP_CACHE_DIR="$root/pip"
      echo "[cache] $fsid read-only at $shared; HF_HOME, TORCH_HOME, PIP_CACHE_DIR on this instance ($root); $n filled model(s) linked from the shared cache"
      return 0
    else
      timeout 180 sudo mount -t s3files "$fsid:/" /mnt/cache \
        || { echo "[cache] mount of $fsid failed — continuing without cache"; return 0; }
    fi
  fi
  sudo mkdir -p /mnt/cache/hf /mnt/cache/pip /mnt/cache/torch
  hf_cache_env /mnt/cache/hf
  export TORCH_HOME=/mnt/cache/torch PIP_CACHE_DIR=/mnt/cache/pip
  echo "[cache] mounted $fsid at /mnt/cache ($PAI_CACHE_MODE; HF_HOME, TORCH_HOME, PIP_CACHE_DIR); hf models cached: $(ls /mnt/cache/hf/hub 2>/dev/null | grep -c '^models--')"
}
cache_mount
