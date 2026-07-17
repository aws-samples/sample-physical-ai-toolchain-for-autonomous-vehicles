#!/bin/bash
# =============================================================================
# vendor-frontend.sh — Fetch the AlpaSim UI's same-origin third-party assets
# =============================================================================
# Security: the AlpaSim UI must NOT pull libraries from a public CDN at runtime
# (ARCC BSC14/BSC7 supply chain — content rephrased for compliance). Instead we
# fetch the EXACT pinned build at deploy time, verify its integrity against a
# pinned Subresource-Integrity (SRI) hash, and serve it same-origin from the
# frontend directory. index.html references it as <script src="chart.umd.min.js">.
#
# This matches the repo policy (see THIRD_PARTY_LICENSES.md): third-party
# components are fetched at build/deploy time from an authoritative source and
# pinned — never re-hosted floating, never vendored unpinned.
#
# Usage:
#   vendor-frontend.sh [TARGET_FRONTEND_DIR]
#     TARGET_FRONTEND_DIR  where to write the assets (default: ../ui/frontend
#                          relative to this script). Bootstrap passes the
#                          deployed dir, e.g. /home/ubuntu/alpasim/ui/frontend.
#
# Idempotent: if the target file already exists and matches the pinned SRI, the
# download is skipped. Fail-fast: a hash mismatch or download failure exits non-zero.
#
# To commit the asset instead of fetching it at deploy time, drop the upstream
# dist/chart.umd.min.js into the frontend dir as chart.umd.min.js (see
# frontend/README.md). This script will then verify it and skip the download.
# =============================================================================
set -euo pipefail

# ─── Pinned dependency (single source of truth) ──────────────────────────────
# Chart.js v4.5.0 UMD build, MIT license. 4.5.0 is the build that the previous
# floating `chart.js@4` CDN reference resolved to, so runtime behavior is
# preserved (req 3.3). SRI is the cdnjs-published hash for this exact file.
CHARTJS_VERSION="4.5.0"
CHARTJS_FILE="chart.umd.min.js"
CHARTJS_URL="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/${CHARTJS_VERSION}/${CHARTJS_FILE}"
CHARTJS_SRI="sha512-Y51n9mtKTVBh3Jbx5pZSJNDDMyY+yGe77DGtBPzRlgsf/YLCh13kSZ3JmfHGzYFCmOndraf0sQgfM654b7dJ3w=="

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_DIR="${1:-$SCRIPT_DIR/../ui/frontend}"

# ─── Compute the SRI (sha512, base64) of a file ──────────────────────────────
compute_sri() {
  # echoes "sha512-<base64>"
  printf 'sha512-%s' "$(openssl dgst -sha512 -binary "$1" | openssl base64 -A)"
}

vendor_asset() {
  local url="$1" expected_sri="$2" dest="$3"
  local name; name="$(basename "$dest")"

  # Skip if a valid copy is already present (committed or previously fetched).
  if [ -f "$dest" ]; then
    if [ "$(compute_sri "$dest")" = "$expected_sri" ]; then
      echo "vendor-frontend: $name already present and integrity-verified — skipping."
      return 0
    fi
    echo "vendor-frontend: $name present but failed integrity check — refetching." >&2
  fi

  mkdir -p "$(dirname "$dest")"
  local tmp; tmp="$(mktemp)"
  trap 'rm -f "$tmp"' RETURN

  echo "vendor-frontend: fetching $name from $url"
  if ! curl -fsSL "$url" -o "$tmp"; then
    echo "ERROR: failed to download $url" >&2
    return 1
  fi

  local actual; actual="$(compute_sri "$tmp")"
  if [ "$actual" != "$expected_sri" ]; then
    echo "ERROR: integrity check FAILED for $name" >&2
    echo "  expected: $expected_sri" >&2
    echo "  actual:   $actual" >&2
    echo "  Refusing to install a file that does not match the pinned hash." >&2
    return 1
  fi

  mv "$tmp" "$dest"
  echo "vendor-frontend: installed $name ($expected_sri) -> $dest"
}

echo "=== vendor-frontend: Chart.js v${CHARTJS_VERSION} -> ${TARGET_DIR} ==="
vendor_asset "$CHARTJS_URL" "$CHARTJS_SRI" "$TARGET_DIR/$CHARTJS_FILE"
echo "=== vendor-frontend: done ==="
