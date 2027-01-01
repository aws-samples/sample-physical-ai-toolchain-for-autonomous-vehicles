# The caption image of Stage 3b: the base image with the environment of the Cosmos text guardrail in
# /opt/pai-caption/text-guard (text_guard_env of scripts/cosmos3/text_guard.sh: cosmos-framework at
# PIN_COSMOS_FRAMEWORK_REF, uv sync --locked with the guardrail extra and the CUDA group PIN_CAPTION_IMAGE_GROUP, uv's
# CPython, the framework's hf CLI environment). The Batch caption job sets TG_PREBUILT to that folder
# (containers/curation/run_caption.sh). The data-lake fill (scripts/cache_fill.sh SIDE=lake) builds it with the base,
# the build args and the tag of lake_cache_manifest.json (stacks/pins.py caption_image) from a context that holds only
# the files of CAPTION_IMAGE_FILES, and pushes it only to the account's private ECR repository pai-auto/cache/caption.
# No weights, no word lists, no data and no Hugging Face token: the build makes no Hugging Face download, runs no CUDA
# code and removes no licence file. Licences: THIRD_PARTY_LICENSES.md.
# checkov:skip=CKV_DOCKER_7: FROM ${BASE_IMAGE}: the fill gives the PYTHON_312_SLIM pin of stacks/pins.py (tag and sha256 digest) and refuses any other base; the build stops without a digest
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG PIN_UV_VERSION
ARG PIN_UV_SHA256
ARG PIN_COSMOS_FRAMEWORK_REF
ARG PIN_GUARDRAIL1_REV
ARG PIN_CAPTION_IMAGE_GROUP
ARG CAPTION_IMAGE_TAG

# The ECS GPU guide sets this in an image that is not built on an NVIDIA CUDA base; nvidia-smi (the driver check of
# text_guard_setup) needs utility
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# git and curl for text_guard_env, ca-certificates for HTTPS, procps for the job (pgrep)
RUN apt-get update -q \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y -q --no-install-recommends git curl ca-certificates procps \
    && rm -rf /var/lib/apt/lists/*

COPY text_guard.sh text_guard.py /opt/pai-caption/

# 1. The pinned uv: its release archive, checked against PIN_UV_SHA256 (text_guard_env takes the uv on PATH only at
#    PIN_UV_VERSION and copies it into the environment). 2. text_guard_env. 3. The build's uv and the download cache of
#    the framework sync go; uv-cache-hf stays (the launcher reads it offline). 4. image.json, last: the tag, the base,
#    the group, the framework commit, the uv and CPython versions and the Debian packages above (the tag does not
#    cover their versions)
RUN set -eu; \
    [ "$(uname -m)" = x86_64 ] || { echo "the pinned uv archive is for x86_64, not $(uname -m)" >&2; exit 1; }; \
    [[ "$BASE_IMAGE" =~ @sha256:[0-9a-f]{64}$ && "$PIN_UV_VERSION" =~ ^[0-9]+(\.[0-9]+)+$ \
       && "$PIN_UV_SHA256" =~ ^[0-9a-f]{64}$ && "$CAPTION_IMAGE_TAG" =~ ^[0-9a-f]{12}$ ]] \
      || { echo "the build args of lake_cache_manifest.json are missing (BASE_IMAGE by digest, PIN_UV_VERSION, PIN_UV_SHA256, CAPTION_IMAGE_TAG)" >&2; exit 1; }; \
    tmp=$(mktemp -d); \
    curl -fsSL --proto '=https' --proto-redir '=https' --tlsv1.2 --retry 5 --retry-delay 30 --max-time 900 \
      -o "$tmp/uv.tar.gz" "https://github.com/astral-sh/uv/releases/download/$PIN_UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz"; \
    printf '%s  %s\n' "$PIN_UV_SHA256" "$tmp/uv.tar.gz" | sha256sum -c --quiet -; \
    mkdir "$tmp/bin"; \
    tar -xzf "$tmp/uv.tar.gz" -C "$tmp/bin" --strip-components=1; \
    export PATH="$tmp/bin:$PATH"; \
    . /opt/pai-caption/text_guard.sh; \
    text_guard_env /opt/pai-caption/text-guard "$PIN_CAPTION_IMAGE_GROUP"; \
    fwenv=/opt/pai-caption/text-guard; \
    rm -rf "$tmp" "$fwenv/uv-cache"; \
    py=$("$fwenv/cosmos-framework/.venv/bin/python" -I -c 'import platform; print(platform.python_version())'); \
    uv=$("$fwenv/bin/uv" --version | cut -d' ' -f2); \
    apt=$(dpkg-query -W -f='${Package}=${Version} ' git curl ca-certificates procps); \
    python3 -I -c 'import json, sys; a = sys.argv[1:]; f = open(a[7], "w"); json.dump({"tag": a[0], "base": a[1], "group": a[2], "framework_ref": a[3], "uv": a[4], "python": a[5], "apt": a[6].split()}, f, indent=1); f.close()' \
      "$CAPTION_IMAGE_TAG" "$BASE_IMAGE" "$(cat "$fwenv/group")" "$(cat "$fwenv/framework_ref")" "$uv" "$py" "$apt" \
      /opt/pai-caption/image.json

# The job runs as root: its bootstrap writes /opt/run_caption.sh and /home/ubuntu (stacks/ingest_stack.py)
# checkov:skip=CKV_DOCKER_3: the caption job's bootstrap writes /opt and /home as root; the image runs only as that Batch job
# A Batch job runs to its end: AWS Batch follows the process, not a health check
HEALTHCHECK NONE
