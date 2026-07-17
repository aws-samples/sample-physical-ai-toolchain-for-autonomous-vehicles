#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Clean existing contents but keep the directory
rm -rf python/*
mkdir -p python

pip install -r requirements.txt -t python/ \
  --no-cache-dir \
  --platform manylinux2014_aarch64 \
  --only-binary=:all: \
  --python-version 3.12 \
  --upgrade

LAYER_SIZE=$(du -sh python/ | cut -f1)
echo "✅ enrichment_layer built successfully — size: ${LAYER_SIZE}"
