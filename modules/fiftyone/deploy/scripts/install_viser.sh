#!/usr/bin/env bash
# install_viser.sh — NCore source + viser 3D viewer setup
# Sourced by bootstrap.sh — inherits all env vars and set -euo pipefail.
#
# What this does:
#   1. Installs nvidia-ncore (PyPI, data structs only) + viser + ncore_vis deps
#   2. Clones NVIDIA/ncore GitHub repo → /opt/fiftyone/ncore-src (tools not in PyPI package)
#   3. Applies known patch (feature_presence.parquet rename)
#   4. Installs viewer.py daemon wrapper at /opt/fiftyone/viewer.py
#
# Data path on this instance:
#   NCore output:  /opt/fiftyone/s3ncore/ncore-v4/pai_{clip_id}/
#   Meta file:     /opt/fiftyone/s3ncore/ncore-v4/pai_{clip_id}/pai_{clip_id}.json
#   Viewer launch: python3 /opt/fiftyone/viewer.py --clip-id <id> --daemon
#   Access:        ssh -L 8888:localhost:8888 ubuntu@<IP>  →  http://localhost:8888
#
# See: docs/future/TASK-VISER-3D-VIEWER.md

echo "=== install_viser.sh: NCore + viser viewer setup ==="

# ── PyPI packages ─────────────────────────────────────────────────────────────
# nvidia-ncore: data structures (zarr, itar, sensors) — tools NOT included
# viser:        browser-based 3D UI
# Extra deps required by ncore_vis/cli.py (discovered empirically):
sudo -u ubuntu /opt/fiftyone/venv/bin/pip install --quiet \
    nvidia-ncore \
    viser \
    click \
    debugpy \
    DracoPy \
    remotezip \
    "imageio[ffmpeg]" \
    matplotlib \
    opencv-python-headless \
    point-cloud-utils

# ── Clone ncore source (tools are not in the PyPI package) ────────────────────
# ncore.tools.ncore_vis lives in the Bazel repo under tools/ncore_vis/
echo "Cloning NVIDIA/ncore source..."
NCORE_COMMIT=7cad7641c0bcca5337f1f0f3003e3328c8b77432
git clone https://github.com/NVIDIA/ncore.git /opt/fiftyone/ncore-src 2>&1 | tail -2
git -C /opt/fiftyone/ncore-src checkout "$NCORE_COMMIT"
chown -R ubuntu:ubuntu /opt/fiftyone/ncore-src

# ── Known patch: dataset uses feature_presence.parquet ───────────────────────
# NCore source expects sensor_presence.parquet but dataset ships feature_presence.parquet
sed -i 's/sensor_presence\.parquet/feature_presence.parquet/g' \
    /opt/fiftyone/ncore-src/tools/data_converter/pai/pai_remote/index.py
echo "ncore patch applied (sensor_presence → feature_presence)"

# ── Patch: set initial camera behind+above ego vehicle ────────────────────────
# viser supports client.camera.position/look_at/up on connect.
# Without this, the orbit origin is far from the ego vehicle.
NCORE_SERVER=/opt/fiftyone/ncore-src/tools/ncore_vis/server.py
python3 -c "
content = open('$NCORE_SERVER').read()
old = '''        self._renderers[client.client_id] = NCoreVisRenderer(
            client=client,
            data_loader=self._data_loader,
        )'''
new = old + '''

        # Set initial camera: behind and above ego vehicle, orbit at world origin.
        # NOTE: on first connect the scene is still loading so this gets overridden;
        # a browser refresh applies it correctly (viser limitation).
        client.camera.position = (-8.0, 0.0, 5.0)
        client.camera.look_at = (0.0, 0.0, 0.0)
        client.camera.up = (0.0, 0.0, 1.0)
        client.flush()'''
assert old in content, 'Patch target not found in server.py'
open('$NCORE_SERVER', 'w').write(content.replace(old, new))
print('ncore patch applied (initial camera behind+above ego)')
"

# ── Verify ncore_vis is importable ────────────────────────────────────────────
sudo -u ubuntu PYTHONPATH=/opt/fiftyone/ncore-src \
    /opt/fiftyone/venv/bin/python3 -c \
    "import tools.ncore_vis; print('tools.ncore_vis: OK')"

# ── Install viewer.py daemon wrapper ─────────────────────────────────────────
if [ -f /opt/fiftyone/app/viewer.py ]; then
    cp /opt/fiftyone/app/viewer.py /opt/fiftyone/viewer.py
    chown ubuntu:ubuntu /opt/fiftyone/viewer.py
    echo "viewer.py installed at /opt/fiftyone/viewer.py"
else
    echo "WARNING: viewer.py not found in backend bundle — FiftyOne operator will not work"
    echo "         (Add backend/viewer.py to implement TASK-VISER-3D-VIEWER)"
fi

echo "=== install_viser.sh: done ==="
echo "  Viewer: python3 /opt/fiftyone/viewer.py --clip-id <id> --daemon"
echo "  Access: ssh -L 8888:localhost:8888 ubuntu@<IP>  →  http://localhost:8888"
