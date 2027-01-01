# The search runtime image (Amazon Bedrock AgentCore Runtime is arm64 only).
# cdk deploy PhysicalAiAutoSearchRuntime builds it from containers/ as a DockerImageAsset (the stack's exclude limits the
# context to the 4 files of this directory and 6 files of containers/search and search_tags).
# TAG_EXTENSION = the deployment's tag extension as JSON ({} without one; stacks/search_stack.py tag_extension), for
# the filter and the hit fields of tag_schema.py
# No weights in the image: Cosmos-Embed1 loads from the S3 cache at start (server.py). No NGC image is used.
# BASE_IMAGE = stacks/pins.py PYTHON_312_SLIM (pinned by digest), BERT_REV = the commit of pins.BERT_BASE_UNCASED
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG BERT_REV
ARG TAG_EXTENSION={}

# Hugging Face is offline (only the files whose hashes server.py checked and put there, and the bundled
# bert-base-uncased config). The HF cache ($HF_HOME/hub) and the remote code modules are in /tmp (assume that only
# /tmp is writable).
ENV HF_HOME=/tmp/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 BERT_REV=${BERT_REV}

COPY search_runtime/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --disable-pip-version-check --require-hashes --only-binary=:all: -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

# bert-base-uncased-config.json: the BertConfig.from_pretrained("bert-base-uncased") that load_qformer() of
# Cosmos-Embed1 reads. server.py puts it at BERT_REV in the HF cache at start.
COPY search_runtime/server.py search_runtime/bert-base-uncased-config.json search/cosmos_embed.py search/clip_index.py \
     search/index_version.py search/vector_index.py search/query.py search_tags/tag_schema.py search_tags/tag_schema_v2.json \
     /app/
RUN printf '%s' "$TAG_EXTENSION" > /app/tag_extension.json
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
USER 10001
WORKDIR /app
EXPOSE 8080
# 0.0.0.0:8080 is the AgentCore HTTP contract (inside the microVM; the port is not published, and the only way in is
# the SigV4 InvokeAgentRuntime). The default of server.py is 127.0.0.1.
CMD ["python", "-I", "-u", "-B", "/app/server.py", "--host", "0.0.0.0", "--port", "8080"]
