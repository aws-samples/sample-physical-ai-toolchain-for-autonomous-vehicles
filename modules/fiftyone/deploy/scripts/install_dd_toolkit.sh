#!/usr/bin/env bash
# install_dd_toolkit.sh — Drive Dreams toolkit (f-theta projection + rectification)
# Sourced by bootstrap.sh — inherits all env vars and set -euo pipefail.
#
# What this does:
#   1. Clones Cosmos-Drive-Dreams repo (f-theta utils, RDS-HQ visualizer)
#   2. Installs Python deps into the FiftyOne venv
#   3. Copies projection utilities to plugin directory for use by ncore_cvat_export
#
# Key tools:
#   rectify_ftheta_to_pinhole.py  — f-theta fisheye → pinhole rectification
#   assets/ftheta.pdf             — projection math documentation
#   assets/default_ftheta_intrinsic.tar — default intrinsics reference
#
# Used by: Phase 1 (NCore → CVAT 3D export) for camera image rectification
#          Phase D (3D → 2D projection) for cuboid projection onto cameras

echo "=== install_dd_toolkit.sh: Drive Dreams toolkit ==="

# ── Clone Drive Dreams ────────────────────────────────────────────────────────
echo "Cloning Cosmos-Drive-Dreams..."
DD_COMMIT=915f79f2e34b5420c654ca9851e466c823409459
git clone https://github.com/nv-tlabs/Cosmos-Drive-Dreams.git \
    /opt/fiftyone/drive-dreams 2>&1 | tail -2
git -C /opt/fiftyone/drive-dreams checkout "$DD_COMMIT"
chown -R ubuntu:ubuntu /opt/fiftyone/drive-dreams

# ── Install DD toolkit deps into FiftyOne venv ───────────────────────────────
# Only the deps needed for f-theta projection — skip heavy training deps (torch
# already in venv, skip ray/megatron/transformers/sam2 etc.)
sudo -u ubuntu /opt/fiftyone/venv/bin/pip install --quiet \
    webdataset \
    python-pycg \
    shapely \
    moderngl \
    termcolor

# ── Copy f-theta utility to plugin dir ────────────────────────────────────────
DD_TOOLKITS=/opt/fiftyone/drive-dreams/cosmos-drive-dreams-toolkits
PLUGIN_DIR=/home/ubuntu/fiftyone/__plugins__/av-search

if [ -f "${DD_TOOLKITS}/rectify_ftheta_to_pinhole.py" ]; then
    cp "${DD_TOOLKITS}/rectify_ftheta_to_pinhole.py" "${PLUGIN_DIR}/ftheta_utils.py"
    chown ubuntu:ubuntu "${PLUGIN_DIR}/ftheta_utils.py"
    echo "f-theta utility copied to ${PLUGIN_DIR}/ftheta_utils.py"
else
    echo "WARNING: rectify_ftheta_to_pinhole.py not found in DD toolkit"
fi

# ── Verify import ─────────────────────────────────────────────────────────────
sudo -u ubuntu /opt/fiftyone/venv/bin/python3 -c \
    "import webdataset; import pycg; print('DD toolkit deps: OK')"

echo "=== install_dd_toolkit.sh: done ==="
echo "  DD toolkit: /opt/fiftyone/drive-dreams/cosmos-drive-dreams-toolkits/"
echo "  f-theta:    ${PLUGIN_DIR}/ftheta_utils.py"
