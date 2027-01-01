# The scenario preview image (pai-auto/cache/scenario; [stages.scenario] enabled = true): esmini and the Python packages
# of the preview job. The build stage builds esmini at PIN_ESMINI_REF as scripts/openscenario.sh does: the same
# instructions and CMake flags, configure and build without network (tests/test_scenario_image.py keeps the two equal).
# The run stage is the base with the esmini binary and the hash lock requirements.txt (the pip set pins/pip/scenario).
# It holds no code of this repository: the job downloads the code of its stack (stacks/scenario_stack.py). The GPU-side
# fill (scripts/cache_fill.sh FILL=scenario) builds it with the base, the build args and the tag of cache_manifest.json
# (stacks/pins.py scenario_image) from a context that holds only the files of SCENARIO_IMAGE_FILES, and pushes it only
# to the account's private ECR repository. Licences: THIRD_PARTY_LICENSES.md.
# checkov:skip=CKV_DOCKER_7: FROM ${PIN_UBUNTU_2204} and FROM ${BASE_IMAGE}: the fill gives the UBUNTU_2204 and PYTHON_312_SLIM pins of stacks/pins.py (tag and sha256 digest) and refuses any other base
ARG PIN_UBUNTU_2204
ARG BASE_IMAGE
FROM ${PIN_UBUNTU_2204} AS build
ARG PIN_ESMINI_REF
ARG PIN_ESMINI_FMT_REF
RUN apt-get update -q && DEBIAN_FRONTEND=noninteractive apt-get install -y -q --no-install-recommends \
    g++ cmake make git ca-certificates && rm -rf /var/lib/apt/lists/*
RUN git init -q /src && cd /src && git remote add origin https://github.com/esmini/esmini.git \
 && git fetch -q --depth 1 origin $PIN_ESMINI_REF && git checkout -q FETCH_HEAD \
 && test "$(git rev-parse HEAD)" = $PIN_ESMINI_REF \
 && test "$(git rev-parse HEAD:externals/fmt)" = $PIN_ESMINI_FMT_REF \
 && git submodule update -q --init --depth 1 externals/fmt
RUN --network=none ! getent hosts github.com
RUN --network=none cmake -S /src -B /build -DCMAKE_BUILD_TYPE=Release -DDOWNLOAD_EXTERNALS=OFF -DUSE_OSG=OFF \
    -DUSE_OSI=OFF -DUSE_SUMO=OFF -DUSE_IMPLOT=OFF -DUSE_PROJ=OFF -DUSE_GTEST=OFF -DBUILD_EXAMPLES=OFF \
    -DBUILD_ODRPLOT=OFF -DBUILD_REPLAYER=OFF
RUN --network=none cmake --build /build --target esmini -j "$(nproc)"
RUN --network=none f=$(find /build -type f -name esmini -perm -u+x) && test "$(echo "$f" | wc -l)" = 1 \
 && test -n "$f" && cp "$f" /esmini

FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG PIN_ESMINI_REF
ARG SCENARIO_IMAGE_TAG
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
COPY --from=build /esmini /usr/local/bin/esmini
COPY requirements.txt /tmp/requirements.txt
# 1. The hash lock, wheels only. 2. esmini finds every library it needs in the base (libstdc++6 comes with Debian's
#    apt). 3. image.json: the tag, the base, the esmini commit and the installed packages (the tag does not cover the
#    Debian package versions)
RUN set -eu; \
    pip install --no-cache-dir --disable-pip-version-check --require-hashes --only-binary=:all: -r /tmp/requirements.txt; \
    rm /tmp/requirements.txt; \
    if ldd /usr/local/bin/esmini | grep "not found"; then echo "esmini misses a library" >&2; exit 1; fi; \
    mkdir -p /opt/pai-scenario; \
    python3 -I -c 'import json, sys; a = sys.argv[1:]; f = open(a[4], "w"); json.dump({"tag": a[0], "base": a[1], "esmini_ref": a[2], "pip": a[3].split()}, f, indent=1); f.close()' \
      "$SCENARIO_IMAGE_TAG" "$BASE_IMAGE" "$PIN_ESMINI_REF" "$(pip freeze --disable-pip-version-check | tr '\n' ' ')" \
      /opt/pai-scenario/image.json
# A Batch job runs to its end: AWS Batch follows the process, not a health check
HEALTHCHECK NONE
USER 65534
