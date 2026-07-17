# SPDX-License-Identifier: Apache-2.0
# Fixer sidecar — neural enhancer for NRE-rendered frames.
# Based on cosmos-predict2-container with Fixer model weights.

# Approved external GPU dependency - no ECR Public equivalent; digest-pinned for integrity
# nosec non-ecr-docker-image — NGC-only image, documented approved external GPU dependency
# Digest corresponds to tag: 1.2 (inline comments after FROM are rejected by BuildKit)
FROM nvcr.io/nvidia/cosmos/cosmos-predict2-container@sha256:2ebbeacf84bdd05d7fb71d856308dad7433dbd576a73a2b87a4fba01cc919300

WORKDIR /work

# Install Fixer dependencies
COPY requirements.txt .
RUN pip install --no-deps "cosmos-predict2==1.0.9" && \
    pip install -r requirements.txt && \
    pip install grpcio grpcio-tools protobuf natsort

# Copy Fixer source code (cloned from github.com/nv-tlabs/Fixer)
COPY fixer-src/src/ /work/src/

# Copy our gRPC server + proto
COPY server.py /work/server.py
COPY proto/ /work/proto/

# Compile proto stubs
RUN python -m grpc_tools.protoc \
    -I/work/proto \
    --python_out=/work \
    --grpc_python_out=/work \
    /work/proto/fixer.proto

# Model weights are mounted at runtime: /models/
# Expected: /models/pretrained/pretrained_fixer.pkl
#           /models/base/model_fast_tokenizer.pt
#           /models/base/tokenizer_fast.pth
# The Cosmos model code expects weights at /work/models/ — create symlink
RUN ln -s /models /work/models

ENTRYPOINT ["python", "/work/server.py"]
CMD ["--model", "/models/pretrained/pretrained_fixer.pkl", "--port", "50060", "--gpu", "0"]
