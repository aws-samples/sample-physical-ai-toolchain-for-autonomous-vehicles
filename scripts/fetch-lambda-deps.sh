#!/usr/bin/env bash
# fetch-lambda-deps.sh — Install Lambda layer dependencies for curate module.
# Standalone: ./scripts/fetch-lambda-deps.sh [--force]
# Auto-invoked by deploy.sh when layer deps are missing.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAYER_DIR="$REPO_ROOT/modules/curate/cdk/lambdas/enrichment_layer/python"
REQUIREMENTS="$REPO_ROOT/modules/curate/cdk/lambdas/layer-requirements.txt"

usage() { echo "Usage: $0 [--force] [--help]"; echo "  --force  Wipe and re-install layer deps"; exit 0; }

FORCE=""
for arg in "$@"; do
  case "$arg" in
    --help|-h) usage ;;
    --force)   FORCE=1 ;;
    *)         echo "Unknown arg: $arg" >&2; usage ;;
  esac
done

if [[ -d "$LAYER_DIR/opensearchpy" && -z "${FORCE:-}" ]]; then
  echo "✅ Layer deps already present at $LAYER_DIR — skipping (use --force to reinstall)"
  exit 0
fi

if [[ ! -f "$REQUIREMENTS" ]]; then
  echo "❌ Requirements file not found: $REQUIREMENTS" >&2
  exit 1
fi

if [[ -n "${FORCE:-}" ]]; then
  echo "🔄 --force: wiping $LAYER_DIR"
  rm -rf "$LAYER_DIR"
fi

mkdir -p "$LAYER_DIR"
echo "📦 Installing layer deps into $LAYER_DIR ..."

if ! pip install -r "$REQUIREMENTS" -t "$LAYER_DIR" --no-cache-dir --upgrade; then
  echo "❌ pip install failed. Check Python/pip availability and network." >&2
  exit 1
fi

echo "✅ Layer deps installed at $LAYER_DIR"
