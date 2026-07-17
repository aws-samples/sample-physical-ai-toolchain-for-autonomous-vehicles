#!/usr/bin/env bash
# install_cvat.sh — CVAT annotation server via Docker Compose
# Sourced by bootstrap.sh — inherits all env vars and set -euo pipefail.
#
# CVAT listens on 127.0.0.1:8181 only (loopback). Access from the browser inside
# the DCV desktop at http://localhost:8181, or via SSH tunnel:
#   ssh -L 8181:localhost:8181 ubuntu@<IP>
#
# Admin password: reuses /fiftyone/dcv-password (one password for the dev instance).
# FiftyOne CVAT backend config written to ~/.fiftyone/annotation_config.json.

echo "=== install_cvat.sh: CVAT ${CVAT_VERSION:-v2.61.0} setup ==="

CVAT_VERSION="${CVAT_VERSION:-v2.61.0}"
CVAT_DIR="/opt/cvat"
CVAT_PORT=8181
CVAT_USER="admin"
CVAT_EMAIL="admin@local.dev"

# ── Docker Compose plugin (DL AMI has Docker, but may only have Compose v1) ───
if ! docker compose version &>/dev/null 2>&1; then
    echo "Installing Docker Compose v2 plugin..."
    COMPOSE_URL="https://github.com/docker/compose/releases/latest/download/docker-compose-linux-x86_64"
    mkdir -p /usr/local/lib/docker/cli-plugins
    curl -fsSL "${COMPOSE_URL}" -o /usr/local/lib/docker/cli-plugins/docker-compose
    chmod +x /usr/local/lib/docker/cli-plugins/docker-compose
fi
echo "Docker Compose: $(docker compose version)"

# ── Clone CVAT at pinned release ───────────────────────────────────────────────
echo "Cloning CVAT ${CVAT_VERSION}..."
git clone --depth 1 --branch "${CVAT_VERSION}" \
    https://github.com/cvat-ai/cvat.git "${CVAT_DIR}"
cd "${CVAT_DIR}"

# ── Admin password — reuse DCV password (one password for dev instance) ────────
CVAT_PASSWORD=$(aws ssm get-parameter \
    --name /idp/fiftyone/dcv-password \
    --with-decryption \
    --query Parameter.Value \
    --output text \
    --region "${AWS_DEFAULT_REGION}" 2>/dev/null) || true
if [ -z "$CVAT_PASSWORD" ]; then
    echo "WARNING: /idp/fiftyone/dcv-password not found — skipping CVAT setup"
    return 0 2>/dev/null || true
fi

# ── docker-compose.override.yml + port fix ────────────────────────────────────
# Docker Compose MERGES port lists — an override can only append, not replace.
# So we patch the base docker-compose.yml directly to bind Traefik to localhost
# only, and keep the override purely for volume mounts.
#
# Port map: host:container
#   8181:8080 — CVAT web UI  (viser occupies 8080 on this instance)
#   8191:8090 — Traefik dashboard
sed -i 's/      - 8080:8080/      - "127.0.0.1:8181:8080"/' "${CVAT_DIR}/docker-compose.yml"
sed -i 's/      - 8090:8090/      - "127.0.0.1:8191:8090"/' "${CVAT_DIR}/docker-compose.yml"

# ── Fail-fast guard: verify NO CVAT port binds to all interfaces ──────────────
# The sed above depends on upstream's exact port formatting at the pinned tag.
# If CVAT changes it, the sed silently misses and Docker binds the port to
# 0.0.0.0 (its default when no host IP is given) — re-exposing CVAT over plain
# HTTP to the VPC/allowlist. That must NEVER happen on this DCV-only instance.
# Assert every published port in the effective compose config is loopback-bound.
if grep -nE '^\s*-\s*"?[0-9]+:[0-9]+"?\s*$' "${CVAT_DIR}/docker-compose.yml" | grep -qvE '127\.0\.0\.1:'; then
    echo "FATAL: CVAT docker-compose.yml has a non-loopback published port after patch." >&2
    echo "       The localhost bind patch did not apply cleanly (upstream format may have" >&2
    echo "       changed). Refusing to start CVAT to avoid exposing it over plain HTTP." >&2
    grep -nE '^\s*-\s*"?[0-9]+:[0-9]+"?\s*$' "${CVAT_DIR}/docker-compose.yml" >&2
    exit 1
fi
echo "CVAT port bind guard: all published ports are 127.0.0.1-scoped ✓"

# s3ncore dir must exist even when stack not deployed (empty bind mount is fine)
mkdir -p /opt/fiftyone/s3ncore
# Writable export dir for NCore → CVAT 3D task export
mkdir -p /opt/fiftyone/cvat-export
chown ubuntu:ubuntu /opt/fiftyone/cvat-export

# Override: volume mounts for all workers that access share storage.
# YAML anchor avoids repeating the list for every service.
cat > "${CVAT_DIR}/docker-compose.override.yml" <<OVERRIDE
x-share-volumes: &share-volumes
  - /opt/fiftyone/s3curate:/home/django/share/s3curate:ro
  - /opt/fiftyone/s3ncore:/home/django/share/s3ncore:ro
  - /opt/fiftyone/cvat-export:/home/django/share/cvat-export:ro

services:
  cvat_server:
    volumes: *share-volumes
  cvat_worker_import:
    volumes: *share-volumes
  cvat_worker_chunks:
    volumes: *share-volumes
  cvat_worker_export:
    volumes: *share-volumes
  cvat_worker_annotation:
    volumes: *share-volumes
OVERRIDE

# ── Pull images + start ────────────────────────────────────────────────────────
# Write .env so CVAT_HOST is preserved on container restarts (not just at first up)
echo "CVAT_HOST=localhost" > "${CVAT_DIR}/.env"
echo "CVAT_VERSION=${CVAT_VERSION}" >> "${CVAT_DIR}/.env"

echo "Pulling CVAT images (this takes a few minutes)..."
docker compose pull

echo "Starting CVAT..."
docker compose up -d
# Explicitly ensure cvat_ui is running (belt-and-suspenders — it depends on server)
docker compose up -d cvat_ui

# ── Wait for CVAT to be healthy ────────────────────────────────────────────────
echo "Waiting for CVAT to be ready..."
for i in $(seq 1 36); do
    if curl -sf "http://localhost:${CVAT_PORT}/api/server/about?format=json" &>/dev/null; then
        echo "CVAT ready (attempt ${i})"
        break
    fi
    [ "${i}" -eq 36 ] && echo "WARNING: CVAT did not become healthy after 6 min — check docker compose logs" && break
    echo "Waiting... (${i}/36, ~$((i * 10))s elapsed)"
    sleep 10
done

# ── Create superuser (idempotent — safe to re-run) ─────────────────────────────
echo "Creating CVAT superuser '${CVAT_USER}'..."
docker compose exec -T \
    -e DJANGO_SUPERUSER_USERNAME="${CVAT_USER}" \
    -e DJANGO_SUPERUSER_PASSWORD="${CVAT_PASSWORD}" \
    -e DJANGO_SUPERUSER_EMAIL="${CVAT_EMAIL}" \
    cvat_server \
    python manage.py createsuperuser --noinput 2>&1 \
    | grep -v "already exists" || true

# ── FiftyOne CVAT backend config ───────────────────────────────────────────────
# Written to ubuntu's home dir — FiftyOne reads at annotation call time.
# No service restart needed.
mkdir -p /home/ubuntu/.fiftyone
cat > /home/ubuntu/.fiftyone/annotation_config.json <<ANNOCONF
{
    "backends": {
        "cvat": {
            "url": "http://localhost:${CVAT_PORT}",
            "username": "${CVAT_USER}",
            "password": "${CVAT_PASSWORD}"
        }
    },
    "default_backend": "cvat"
}
ANNOCONF
chown -R ubuntu:ubuntu /home/ubuntu/.fiftyone

echo "CVAT ready at http://localhost:${CVAT_PORT} (loopback only; SSH tunnel: -L ${CVAT_PORT}:localhost:${CVAT_PORT})"
echo "Login: ${CVAT_USER} / <same as DCV password>"
echo "=== install_cvat.sh: done ==="
