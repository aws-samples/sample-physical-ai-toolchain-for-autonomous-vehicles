#!/bin/bash
# run_query.sh: Stage 4. Searches the S3 Vectors clip index by text, example clip or a filter alone (bin/search.sh
# starts it, query.py searches). It runs on the embed LT (EmbedLt: the embed role, in the ingest VPC) as the fallback
# of the search runtime and the path of the metadata sync, writes result.json and terminates itself.
# env: BUCKET, QUERY or QUERY_CLIP (exactly one; neither with MODE=filter), SAME_DRIVE (1 = keep the example's
#      drive), K, MODE (QUERY_CLIP: vector only), FILTER, SYNC, INDEX (a labelled index of the live index's contract)
set -uo pipefail
BUCKET="${BUCKET:?}"
QUERY="${QUERY:-}"
QUERY_CLIP="${QUERY_CLIP:-}"
SAME_DRIVE="${SAME_DRIVE:-0}"
K="${K:-10}"
MODE="${MODE:-hybrid}"
FILTER="${FILTER:-}"
INDEX="${INDEX:-}"
SYNC="${SYNC:-1}"   # 0 = skip the captions/tags sync (a read-only search)
# Only from the run's starter: without it the runner stops after its billing guard
RUN_ID="${RUN_ID:-}"
LOG=/home/ubuntu/query.log
exec > >(tee -a "$LOG") 2>&1
# Billing guard: longer than the worst case (torch 15 min + pip 15 min + search with model download 20 min + boot)
sudo shutdown -h +90 2>/dev/null || true
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai search query)"; sudo shutdown -h +2; exit 1; }
# The run's folder: the only one its role writes
RP=$(mktemp -d) && aws s3 cp "s3://$BUCKET/pipeline/search/run_paths.sh" "$RP/run_paths.sh" --quiet && . "$RP/run_paths.sh" \
  && pai_layout_fetch "s3://$BUCKET/pipeline/search" && RUN_DIR=$(pai_run_dir datalake search-query "$RUN_ID") \
  || { echo "FAIL: no run folder (run_paths.sh and layout.py of pipeline/search/: pai infra deploy PhysicalAiAutoSearch)"; sudo shutdown -h +2; exit 1; }
S3="s3://$BUCKET/${RUN_DIR%/}"
echo "run_id=$RUN_ID output=$S3/"
T0=$(date +%s)
phase() { echo "[PHASE +$(( $(date +%s) - T0 ))s] $1"; aws s3 cp "$LOG" "$S3/query.log" --quiet || true; }
# The search's status record: result.json, uploaded before the final status, is its evidence. Without the claim the
# search stops before the model loads.
CATALOG_DIR=$(mktemp -d) ATTEMPT=""
catalog() {
  python3 -I "$CATALOG_DIR/run_catalog.py" "$1" --stage search-query --run-id "$RUN_ID" --bucket "$BUCKET" "${@:2}"
}
catalog_end() {   # <exit code>: the final status, once
  [ -n "$ATTEMPT" ] || return 0
  catalog finish --attempt "$ATTEMPT" --exit-code "$1" --evidence "$S3/result.json" \
    || echo "WARNING: the status record of $RUN_ID is not final (above)"
  ATTEMPT=""
}
trap 'phase "EXIT trap"; catalog_end "${RC:-1}"; aws s3 cp "$LOG" "$S3/query.log" --quiet; sudo shutdown -h +1' EXIT
aws s3 cp "s3://$BUCKET/pipeline/search/run_catalog.py" "$CATALOG_DIR/" --quiet \
  && aws s3 cp "s3://$BUCKET/pipeline/search/layout.py" "$CATALOG_DIR/" --quiet && ATTEMPT=$(catalog claim) \
  || { ATTEMPT=""; echo "FAIL: this search holds no claim of its status record (above): it stops"; exit 1; }

export HOME=/home/ubuntu
cd "$HOME"
# query.py checks the example key's form, and check() the rules of a filter alone
if [ "$MODE" = filter ]; then
  [ -z "$QUERY" ] && [ -z "$QUERY_CLIP" ] && [ -n "$FILTER" ] \
    || { phase "FAIL: MODE=filter takes a FILTER alone (no QUERY, no QUERY_CLIP)"; exit 1; }
else
  { [ -n "$QUERY" ] && [ -z "$QUERY_CLIP" ]; } || { [ -z "$QUERY" ] && [ -n "$QUERY_CLIP" ]; } \
    || { phase "FAIL: set exactly one of QUERY and QUERY_CLIP"; exit 1; }
fi
[ -z "$QUERY_CLIP" ] || [ "$MODE" = vector ] || { phase "FAIL: QUERY_CLIP searches with MODE=vector only"; exit 1; }
# Only a text search with vector or hybrid needs the text tower (torch and the model)
NEED_MODEL=0; [ "$MODE" != keyword ] && [ "$MODE" != filter ] && [ -z "$QUERY_CLIP" ] && NEED_MODEL=1
VECTOR_BUCKET=$(aws ssm get-parameter --name /pai-auto/search/vector-bucket-name --query 'Parameter.Value' --output text) \
  || { phase "FAIL: /pai-auto/search/vector-bucket-name not readable"; exit 1; }

phase "fetch search code"
# layout.py holds the sync's caption rule (clip_index.load_metadata)
for f in cosmos_embed.py clip_index.py index_version.py vector_index.py query.py tag_schema.py tag_schema_v2.json tag_extension.json layout.py; do
  aws s3 cp "s3://$BUCKET/pipeline/search/$f" "$HOME/$f" --quiet || { phase "FAIL: download $f"; exit 1; }
done

phase "pins"
# The same pins as run_embed.sh. Only ALLOW_UNPINNED=1, for tests, goes on without them.
UNPINNED="${ALLOW_UNPINNED:-0}"
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/pipeline/search/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || [ "$UNPINNED" = 1 ] \
  || { phase "FAIL: no complete pipeline/search/pins.env in s3://$BUCKET (deploy PhysicalAiAutoSearch again; ALLOW_UNPINNED=1 to override)"; exit 1; }
rm -f "$PINS_ENV"
# The model ID and revision name the live index (index_version.py), so every search needs them, also without the model
NEED=(PIN_S3VECTORS_PIP PIN_EMBED_MODEL_ID PIN_EMBED_MODEL_REVISION)
[ "$NEED_MODEL" = 1 ] && NEED+=(PIN_TORCH_INDEX_URL PIN_TORCH_PIP PIN_EMBED_PIP)
for v in "${NEED[@]}"; do
  [ -n "${!v:-}" ] || [ "$UNPINNED" = 1 ] || { phase "FAIL: $v not set in pins.env (ALLOW_UNPINNED=1 to override)"; exit 1; }
done
# The query vector must use the index's model and commit (another model also needs EMBED_MODEL_REVISION)
export EMBED_MODEL_ID="${EMBED_MODEL_ID:-${PIN_EMBED_MODEL_ID:-}}"
[ -n "$EMBED_MODEL_ID" ] || { phase "FAIL: no PIN_EMBED_MODEL_ID: set EMBED_MODEL_ID (ALLOW_UNPINNED=1 without pins.env)"; exit 1; }
[ "$EMBED_MODEL_ID" = "${PIN_EMBED_MODEL_ID:-}" ] && export EMBED_MODEL_REVISION="${EMBED_MODEL_REVISION:-${PIN_EMBED_MODEL_REVISION:-}}"
export ALLOW_UNPINNED="$UNPINNED"
read -ra TORCH_PKGS <<< "${PIN_TORCH_PIP:-torch torchvision}"
read -ra EMBED_PKGS <<< "${PIN_EMBED_PIP:-transformers<5 einops av pillow}"
read -ra INDEX_PKGS <<< "${PIN_S3VECTORS_PIP:-boto3}"

phase "setup: uv + deps"
aws s3 cp "s3://$BUCKET/pipeline/search/fetch_verified.sh" "$HOME/fetch_verified.sh" --quiet && . "$HOME/fetch_verified.sh" && install_uv \
  || { phase "FAIL: uv install (pipeline/search/fetch_verified.sh; deploy PhysicalAiAutoSearch again)"; exit 1; }
# Python 3.12: the pinned torch has no cp314 wheel, and the DLAMI python3 is 3.10
uv venv --python 3.12 .venv && source .venv/bin/activate
if [ "$NEED_MODEL" = 1 ]; then
  # keyword (BM25 only), an example clip and a filter alone need no embedding model, so no torch
  echo "model: $EMBED_MODEL_ID@${EMBED_MODEL_REVISION:-UNPINNED}"
  # An unpinned run without PIN_TORCH_INDEX_URL installs from PyPI
  timeout 15m uv pip install "${TORCH_PKGS[@]}" ${PIN_TORCH_INDEX_URL:+--index-url "$PIN_TORCH_INDEX_URL"} > /dev/null \
    || { phase "FAIL: torch"; exit 1; }
  timeout 10m uv pip install "${EMBED_PKGS[@]}" > /dev/null \
    || { phase "FAIL: pip"; exit 1; }
fi
timeout 5m uv pip install "${INDEX_PKGS[@]}" > /dev/null || { phase "FAIL: pip"; exit 1; }

phase "query (mode=$MODE k=$K filter=$FILTER${QUERY_CLIP:+ example=$QUERY_CLIP same_drive=$SAME_DRIVE}${INDEX:+ index=$INDEX})"
# Pass the values as --opt=value (a query that starts with "-" must not look like an option)
SYNC_ARG=(); [ "$SYNC" = 0 ] && SYNC_ARG=(--no-sync)
if [ -n "$QUERY_CLIP" ]; then
  Q_ARG=(--example="$QUERY_CLIP"); [ "$SAME_DRIVE" = 1 ] && Q_ARG+=(--same-drive)
else
  Q_ARG=(--query="$QUERY")   # empty for a filter alone (mode filter)
fi
VECTOR_BUCKET="$VECTOR_BUCKET" BUCKET="$BUCKET" timeout 20m python query.py \
  "${Q_ARG[@]}" --k="$K" --mode="$MODE" --filter="$FILTER" --index="$INDEX" ${SYNC_ARG[@]+"${SYNC_ARG[@]}"} \
  --out=result.json
RC=$?
aws s3 cp result.json "$S3/result.json" --quiet 2>/dev/null || true
if [ "$RC" -eq 0 ]; then
  phase "SUCCESS: $S3/result.json"
else
  phase "INCOMPLETE: rc=$RC (read query.log)"
fi
