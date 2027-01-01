#!/bin/bash
# =============================================================================
# fetch_verified.sh — check downloaded executables (tools, installers) against a pinned sha256 (source it)
#   Sourced from code/scripts/ of the artifacts bucket (search: pipeline/search/), which only the CDK BucketDeployment
#   writes. No flag skips the check, and there is no fallback to an official installer. The tests also run this file
#   with bash 3.2. The caller loads the PIN_* values of pins.env first (docs/pinned-dependencies.md).
# =============================================================================
FV_NO_PINS="pins.env not loaded (the runner loads it before sourcing fetch_verified.sh)"
: "${PIN_UV_VERSION:?$FV_NO_PINS}" "${PIN_UV_SHA256:?$FV_NO_PINS}" "${PIN_RUSTUP_INIT_VERSION:?$FV_NO_PINS}" \
  "${PIN_RUSTUP_INIT_SHA256:?$FV_NO_PINS}" "${PIN_RUST_TOOLCHAIN:?$FV_NO_PINS}" "${PIN_EFS_UTILS_INSTALLER_SHA256:?$FV_NO_PINS}"
# change both together
UV_VERSION="${UV_VERSION:-$PIN_UV_VERSION}"
UV_SHA256="${UV_SHA256:-$PIN_UV_SHA256}"
# rustup checks each component of RUST_TOOLCHAIN against that version's manifest
RUSTUP_INIT_VERSION="${RUSTUP_INIT_VERSION:-$PIN_RUSTUP_INIT_VERSION}"
RUSTUP_INIT_SHA256="${RUSTUP_INIT_SHA256:-$PIN_RUSTUP_INIT_SHA256}"
RUST_TOOLCHAIN="${RUST_TOOLCHAIN:-$PIN_RUST_TOOLCHAIN}"
# The installer has no versioned URL: when it changes, the install fails (the runner goes on without the cache, the
# desktop without /mnt/runs).
EFS_UTILS_INSTALLER_SHA256="${EFS_UTILS_INSTALLER_SHA256:-$PIN_EFS_UTILS_INSTALLER_SHA256}"

fetch_verified() {   # <url> <sha256> <output>
  local url="${1:-}" sha="${2:-}" out="${3:-}" got
  case "$url" in https://*) ;; *) echo "fetch_verified: refusing '$url' (https only)" >&2; return 1 ;; esac
  [[ "$sha" =~ ^[0-9a-f]{64}$ ]] \
    || { echo "fetch_verified: no pinned sha256 for $url — refusing an unverified download" >&2; return 1; }
  [ -n "$out" ] || { echo "fetch_verified: no output file for $url" >&2; return 1; }
  rm -f "$out.part"
  # GitHub releases can return 503 / 504 for minutes, and the default back-off gives up after 7 s
  if ! curl -fsSL --proto '=https' --proto-redir '=https' --tlsv1.2 --retry 5 --retry-delay 30 --max-time 900 \
       -o "$out.part" "$url"; then
    rm -f "$out.part"; echo "fetch_verified: cannot download $url" >&2; return 1
  fi
  got=$(sha256sum < "$out.part"); got=${got%% *}
  if [ "$got" != "$sha" ]; then
    rm -f "$out.part"; echo "fetch_verified: sha256 mismatch for $url (got $got, pinned $sha)" >&2; return 1
  fi
  mv -f "$out.part" "$out"
}

install_uv() {
  local bin="${HOME:-/root}/.local/bin" tmp v
  export PATH="$bin:$PATH"
  v=$("$bin/uv" --version 2>/dev/null) || v=""
  case "$v" in "uv $UV_VERSION"|"uv $UV_VERSION "*) return 0 ;; esac
  # the GPU instances and the desktop are x86_64
  [ "$(uname -m)" = x86_64 ] || { echo "install_uv: the pinned uv archive is for x86_64, not $(uname -m)" >&2; return 1; }
  tmp=$(mktemp -d) || return 1
  if fetch_verified "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz" \
       "$UV_SHA256" "$tmp/uv.tar.gz" \
     && mkdir "$tmp/x" && tar -xzf "$tmp/uv.tar.gz" -C "$tmp/x" --strip-components=1 \
     && mkdir -p "$bin" && install -m 0755 "$tmp/x/uv" "$tmp/x/uvx" "$bin/"; then
    rm -rf "$tmp"; echo "uv $UV_VERSION installed in $bin"
    return 0
  fi
  rm -rf "$tmp"; echo "install_uv: cannot install uv $UV_VERSION" >&2
  return 1
}

install_ffmpeg() {   # <dir>
  local dir="${1:?install_ffmpeg <dir>}" tmp
  IMAGEIO_FFMPEG_VERSION="${IMAGEIO_FFMPEG_VERSION:-$PIN_IMAGEIO_FFMPEG_VERSION}"
  IMAGEIO_FFMPEG_SHA256="${IMAGEIO_FFMPEG_SHA256:-$PIN_IMAGEIO_FFMPEG_SHA256}"
  [ "$(uname -m)" = x86_64 ] || { echo "install_ffmpeg: the pinned wheel is for x86_64, not $(uname -m)" >&2; return 1; }
  tmp=$(mktemp -d) || return 1
  # python3's zipfile: some images have no unzip
  if fetch_verified "https://files.pythonhosted.org/packages/py3/i/imageio-ffmpeg/imageio_ffmpeg-$IMAGEIO_FFMPEG_VERSION-py3-none-manylinux2014_x86_64.whl" \
       "$IMAGEIO_FFMPEG_SHA256" "$tmp/w.whl" \
     && mkdir -p "$dir" && python3 -I -c 'import shutil, sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
(m,) = [n for n in z.namelist() if n.startswith("imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-")]
with z.open(m) as src, open(sys.argv[2], "wb") as dst:
    shutil.copyfileobj(src, dst)' "$tmp/w.whl" "$tmp/ffmpeg" \
     && install -m 0755 "$tmp/ffmpeg" "$dir/ffmpeg"; then
    rm -rf "$tmp"; return 0
  fi
  rm -rf "$tmp"; echo "install_ffmpeg: cannot install the FFmpeg of imageio-ffmpeg $IMAGEIO_FFMPEG_VERSION" >&2
  return 1
}

install_map_tools() {   # <dir>
  local dir="${1:?install_map_tools <dir>}"
  : "${PIN_MAP_TOOLS_PIP:?$FV_NO_PINS}"
  install_uv >/dev/null || return 1
  # The venv stays for the next call (the desktop)
  # shellcheck disable=SC2086  # PIN_MAP_TOOLS_PIP: the space-separated name==version words of the set
  if { [ -x "$dir/bin/python" ] || uv venv -q --no-config --python "$(command -v python3)" "$dir"; } \
     && uv pip install -q --no-config --python "$dir/bin/python" $PIN_MAP_TOOLS_PIP; then
    MAP_TOOLS_PYTHON="$dir/bin/python"
    return 0
  fi
  echo "install_map_tools: cannot install $PIN_MAP_TOOLS_PIP in $dir" >&2
  return 1
}

install_rust() {
  local tmp
  export PATH="${HOME:-/root}/.cargo/bin:$PATH"
  command -v cargo >/dev/null 2>&1 && return 0
  [ "$(uname -m)" = x86_64 ] || { echo "install_rust: the pinned rustup-init is for x86_64, not $(uname -m)" >&2; return 1; }
  tmp=$(mktemp -d) || return 1
  # -y: rustup's defaults. Only the toolchain is pinned.
  if fetch_verified "https://static.rust-lang.org/rustup/archive/$RUSTUP_INIT_VERSION/x86_64-unknown-linux-gnu/rustup-init" \
       "$RUSTUP_INIT_SHA256" "$tmp/rustup-init" \
     && chmod 0755 "$tmp/rustup-init" && "$tmp/rustup-init" -y -q --default-toolchain "$RUST_TOOLCHAIN" >/dev/null; then
    rm -rf "$tmp"; echo "Rust $RUST_TOOLCHAIN installed (rustup-init $RUSTUP_INIT_VERSION)"
    return 0
  fi
  rm -rf "$tmp"; echo "install_rust: cannot install Rust $RUST_TOOLCHAIN" >&2
  return 1
}

install_efs_utils() {
  local tmp rc
  tmp=$(mktemp -d) || return 1
  fetch_verified https://amazon-efs-utils.aws.com/efs-utils-installer.sh "$EFS_UTILS_INSTALLER_SHA256" \
    "$tmp/efs-utils-installer.sh" && sudo sh "$tmp/efs-utils-installer.sh" --install
  rc=$?
  rm -rf "$tmp"; return $rc
}
