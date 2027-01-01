#!/bin/bash
# =============================================================================
# search.sh — the Stage 4 search tool: text, an example clip or a filter alone, against the S3 Vectors index
#
# Usage (usually through the CLI):
#   QUERY="rainy night pedestrian" [K=10] [MODE=hybrid|vector|keyword] \
#     [FILTER="tag_weather=rain|snow,tag_has_pedestrians=true"] [RUNTIME=0|1] bin/search.sh query
#   QUERY_CLIP=clips/source=<s>/drive_id=<drive>/window=4s/clip=<NNNNNN>/<camera>.mp4 [SAME_DRIVE=1] [K=10] [FILTER=…] \
#     bin/search.sh query
#                                                  # MODE=vector only, without the example's drive (SAME_DRIVE=1:
#                                                  # without the example only)
#   FILTER="camera=camera_front_wide_120fov,tag_weather=rain" [K=10] [MODE=filter] bin/search.sh query
#                                                  # the first K matches in clip key order, no ranking (it reads the
#                                                  # whole index)
#   RUN=<run-id> bin/search.sh show                # an earlier result again (it only reads S3)
#   DRIVE=<drive> [FORCE=1 | FORCE_BEFORE=<ISO>] bin/search.sh tags
#                                                  # Bedrock tags beside the drive's captions (-c searchTags=true)
#
# Only the roles of the search runtime and the embed read the index (IAM on the index and its KMS key), never the
# operator's machine. query uses the search runtime when it is deployed (seconds), else a billed search instance of the
# embed launch template (about 8-12 minutes); both paths put result.json in the search's run folder.
#
# env: REGION / RUNTIME=0|1 / TYPES / DRY_RUN=1 / QUERY / QUERY_CLIP / SAME_DRIVE / K / MODE / FILTER / SYNC=0|1 /
#      INDEX (a labelled index; default the live one) / RUN / DRIVE / FORCE / FORCE_BEFORE / RUN_TAG / PYTHON
# =============================================================================
set -uo pipefail

CMD="${1:-query}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
. "$REPO_DIR/bin/lib/contract.sh"
. "$REPO_DIR/bin/lib/cost-tags.sh"
. "$REPO_DIR/bin/lib/launch.sh"
. "$REPO_DIR/bin/lib/cli.sh"
CLI=$(pai_cli)
REGION=$(pai_region)
export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION"
WAIT_MIN=100  # longer than the billing guard of run_query.sh (shutdown -h +90)
RT_WAIT_MIN=5  # the call's read timeout is 120 s, then this script writes result.json

die() { echo "ERROR: $*" >&2; exit 1; }
# A lower-case ULID (layout.RUN_ID_RE); bin/pipeline-run.sh and bin/lib/search_generate.py use the same form.
SEARCH_RUN_RE='^[0-7][0-9a-hjkmnp-tv-z]{25}$'
# allocate checks the clock against S3 (CLOCK_SKEW_S) and writes the register record; a failure refuses the start.
catalog() { "${PYTHON:-python3}" -I "$REPO_DIR/scripts/run_catalog.py" "$@"; }
search_run_id() {   # <backend> <wait-min>  -> RUN_ID
  RUN_ID=$(catalog allocate --bucket "$BUCKET" --lake-region "$REGION" --region "$REGION" --job search-query \
    --wait-min "$2" --launcher bin/search.sh --command "search query" --backend "$1" --require-register \
    ${RUN_LABEL:+--label "$RUN_LABEL"} ${QUERY_CLIP:+--param "QUERY_CLIP=$QUERY_CLIP"}) \
    || die "no run ID (above): nothing was started"
  [[ "$RUN_ID" =~ $SEARCH_RUN_RE ]] || die "scripts/run_catalog.py gave no run ID: nothing was started"
  run_dir
}
# The query role and this script write only in the search's run folder
run_dir() {   # RUN_ID -> RUN_DIR
  RUN_DIR=$(. "$REPO_DIR/scripts/run_paths.sh" && pai_run_dir datalake search-query "$RUN_ID") \
    || die "no run folder for the search $RUN_ID (above): nothing was started"
}
# A runtime search is its own attempt: it claims the status record before the call, and its result.json, written
# first, is the evidence of the final status.
RT_ATTEMPT=""
runtime_catalog() {   # <claim|finish> [option]...
  catalog "$1" --stage search-query --run-id "$RUN_ID" --bucket "$BUCKET" --lake-region "$REGION" --region "$REGION" \
    "${@:2}"
}
runtime_end() {   # <exit code>: the final status, once
  [ -n "$RT_ATTEMPT" ] || return 0
  local a="$RT_ATTEMPT"
  RT_ATTEMPT=""
  runtime_catalog finish --attempt "$a" --exit-code "$1" \
    --evidence "s3://$BUCKET/${RUN_DIR}result.json" \
    || echo "WARNING: the status record of $RUN_ID is not final (above)" >&2
}

BUCKET=$(pai_get datalake bucket) \
  || die "$(pai_lake_missing "$REGION")"

# Others write this text (the search instance, captions.json), so no control character but \n and \t is printed.
# R-CONF: a PhysicalAI-AV hit prints its score and key only (its caption and tags derive from the dataset); a
# sources.py that does not load prints no hit.
show() {
  "${PYTHON:-python3}" -I - "$1" "$REPO_DIR/scripts/lineage/sources.py" "$CLI" <<'PY' | LC_ALL=C tr -d '\000-\010\013-\037\177'
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("pai_sources", sys.argv[2])
src = importlib.util.module_from_spec(spec)
spec.loader.exec_module(src)
r = json.load(open(sys.argv[1]))
if r.get("query"):
    what = f"query: {r['query']!r}"
elif r.get("mode") == "filter":
    what = "the filter alone (no ranking)"
else:
    what = f"example: {r.get('example')}  excluded drive: {r.get('excluded_drive') or '- (SAME_DRIVE=1)'}"
print(f"{what}  mode={r['mode']}  k={r['k']}  filter={r.get('filter') or '-'}  ({r.get('elapsed_s')}s)")
if r.get("sync"):
    print(f"index sync: {json.dumps(r['sync'])}")
hits = r.get("hits") or []
if "matched" in r:  # mode filter: the first K in clip key order, of all the clips that match
    print(f"{len(hits)} of {r['matched']} matching clip(s), in clip key order")
if not hits:
    print("no hits")
for i, h in enumerate(hits, 1):
    extra = ""
    if h.get("vector_score") is not None or h.get("keyword_score") is not None:
        v, k = h.get("vector_score"), h.get("keyword_score")
        extra = f"  (vector={'-' if v is None else f'{v:.3f}'} keyword={'-' if k is None else f'{k:.2f}'})"
    s = h.get("score")
    print(f"\n{i:2d}. score={'-' if s is None else f'{s:.4f}'}{extra}")
    print(f"    {h.get('clip_s3')}")
    if any(src.confidential_source(h.get(f)) for f in ("clip_s3", "id")):
        print(f"    caption and tags: confidential (PhysicalAI-AV): {sys.argv[3]} ui shows them")
        continue
    tags = [h.get(t) for t in ("tag_weather", "tag_time_of_day", "tag_road_type", "tag_ego_maneuver")]
    if any(tags):
        flags = [n for n in ("pedestrians", "cyclists") if h.get(f"tag_has_{n}")]
        objs = h.get("tag_critical_objects") or []
        print(f"    tags: {' / '.join(t or '?' for t in tags)}"
              f"{'  +' + ','.join(flags) if flags else ''}{'  objects=' + ','.join(objs) if objs else ''}")
    # The setup beyond the clip key (containers/search/clip_index.py SETUP_FIELDS), as `search show` prints it
    cams = h.get("camera_set") if isinstance(h.get("camera_set"), list) else []
    setup = [f"cameras={','.join(str(c) for c in cams)}"] if cams else []
    setup += [f"{f}={h[f]}" for f in ("vehicle", "rig") if isinstance(h.get(f), str) and h[f]]
    if setup:
        print(f"    setup: {'  '.join(setup)}")
    cap = (h.get("caption") or h.get("tag_description_one_line") or "").replace("\n", " ")
    if cap:
        print(f"    {cap[:240]}{'…' if len(cap) > 240 else ''}")
PY
}

# Exit 0 when the captions.json on stdin holds a caption that counts (layout.caption_text, every reader's rule).
# It prints nothing: no caption reaches the terminal.
caption_counts() {   # <the file name <camera>.captions.json>
  "${PYTHON:-python3}" -I -c '
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("pai_layout", sys.argv[1])
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)
try:
    doc = json.load(sys.stdin)
except ValueError:
    sys.exit(1)
sys.exit(0 if L.caption_text(doc, sys.argv[2][: -len(".captions.json")] + ".mp4") is not None else 1)
' "$REPO_DIR/stacks/layout.py" "$1"
}

case "$CMD" in
  show)
    RUN="${RUN:?set RUN=<run-id> (pai search show, or runs/stage=search-query/ in the data lake)}"
    [[ "$RUN" =~ $SEARCH_RUN_RE ]] || die "RUN must be the RUN_ID of a search (a lower-case ULID)"
    TMP=$(mktemp); trap 'rm -f "$TMP"' EXIT
    . "$REPO_DIR/scripts/run_paths.sh"
    pai_run_file datalake search-query "$RUN" "$BUCKET" result.json "$TMP" >/dev/null \
      || die "no result.json of search $RUN in s3://$BUCKET/"
    show "$TMP"; exit 0 ;;
  tags)
    DRIVE="${DRIVE:?set DRIVE=<drive> (pai search tags --drive <drive>)}"
    FN=$(pai_get search tags-function-name) \
      || die "the Bedrock tags Lambda is not deployed in $REGION: set [stages.search] tags = true in pai.toml, then $CLI infra deploy PhysicalAiAutoSearch. With [stages.captions] tags the caption job writes the tags with Cosmos Reason: $CLI launch caption --drive $DRIVE --tags-only"
    # One LIST page of captions keys is enough here; the function lists them all
    CLIPS_PREFIX=$(. "$REPO_DIR/scripts/run_paths.sh" && pai_drive_clips "$BUCKET" "$DRIVE") || die "DRIVE=$DRIVE: no clips of that drive in s3://$BUCKET/ (above)"
    [[ "$CLIPS_PREFIX" == */window=* ]] || die "no clips of drive $DRIVE in s3://$BUCKET/clips/source=*/drive_id=$DRIVE/"
    CAPS=$(aws s3api list-objects-v2 --bucket "$BUCKET" --prefix "$CLIPS_PREFIX" --max-items 1000 \
      --query "Contents[?ends_with(Key, '.captions.json')].Key" --output text 2>/dev/null)
    [ -n "$CAPS" ] && [ "$CAPS" != None ] \
      || die "no <camera>.captions.json in s3://$BUCKET/$CLIPS_PREFIX (run: $CLI launch caption --drive $DRIVE)"
    # The function tags only a caption that counts: stop unless one of the first TAGS_READS files counts.
    TAGS_READS=20 n=0 counted=0
    while read -r k; do
      [ -n "$k" ] || continue
      n=$((n + 1))
      aws s3 cp "s3://$BUCKET/$k" - --quiet < /dev/null 2>/dev/null | caption_counts "${k##*/}" && { counted=1; break; }
    done < <(printf '%s\n' "$CAPS" | tr '\t' '\n' | head -n "$TAGS_READS")
    [ "$counted" = 1 ] \
      || die "no caption that counts in the first $n <camera>.captions.json of s3://$BUCKET/$CLIPS_PREFIX: each is withheld by the text check or holds no caption (caption it again: $CLI launch caption --drive $DRIVE)"
    PAYLOAD=$("${PYTHON:-python3}" -I -c 'import json,sys; print(json.dumps({"clips_prefix": sys.argv[1], "force": sys.argv[2] == "1", "force_before": sys.argv[3] or None}))' \
      "$CLIPS_PREFIX" "${FORCE:-0}" "${FORCE_BEFORE:-}")
    echo "tagging the captions of s3://$BUCKET/$CLIPS_PREFIX with $(pai_get search tags-model-id) (function $FN)"
    # The plan stops before the call: no Bedrock cost, no tags written.
    if [ "${DRY_RUN:-0}" = 1 ]; then
      echo "[dry-run] aws lambda invoke --function-name $FN --payload '$PAYLOAD' (nothing was tagged)"
      exit 0
    fi
    TMP=$(mktemp); trap 'rm -f "$TMP"' EXIT
    # The read timeout outlasts the function's 15 minutes; no retries: a retry would tag the drive twice at once.
    FERR=$(AWS_MAX_ATTEMPTS=1 aws lambda invoke --function-name "$FN" --cli-binary-format raw-in-base64-out \
      --cli-read-timeout 960 --payload "$PAYLOAD" "$TMP" --query FunctionError --output text) \
      || die "lambda invoke failed"
    cat "$TMP"; echo
    # A timeout ("incomplete") kept the partial result: a second run continues from there.
    [ -z "$FERR" ] || [ "$FERR" = None ] \
      || die "tagging failed ($FERR). If it says 'incomplete', run it again to continue (after FORCE=1, rerun with FORCE_BEFORE=<the force_before shown above> instead of FORCE=1). Logs: the function's CloudWatch log group"
    echo "tags: <camera>.tags.json beside each captions file in s3://$BUCKET/$CLIPS_PREFIX (indexed on the next $CLI search query or $CLI search embed)"
    exit 0 ;;
  query) ;;
  *) die "usage: search.sh query|show|tags" ;;
esac

# --- query: input checks, before any launch ---
QUERY="${QUERY:-}"
QUERY_CLIP="${QUERY_CLIP:-}"
SAME_DRIVE="${SAME_DRIVE:-0}"
USER_TYPES="${TYPES:-}"
USER_SYNC="${SYNC:-}"
FILTER="${FILTER:-}"
# Never a search without a condition: it would list every clip of the index
[ -n "$QUERY" ] || [ -n "$QUERY_CLIP" ] || [ -n "$FILTER" ] \
  || die "set QUERY=\"…\", QUERY_CLIP=<a clip key clips/source=…/clip=<NNNNNN>/<camera>.mp4> or a FILTER alone (e.g. $CLI search query \"rainy night pedestrian\" or $CLI search query --filter tag_weather=rain)"
[ -z "$QUERY" ] || [ -z "$QUERY_CLIP" ] || die "set only one of QUERY and QUERY_CLIP"
[ "$SAME_DRIVE" = 0 ] || [ "$SAME_DRIVE" = 1 ] || die "SAME_DRIVE must be 0 or 1"
[ "$SAME_DRIVE" = 0 ] || [ -n "$QUERY_CLIP" ] || die "SAME_DRIVE applies to QUERY_CLIP only (a text query or a filter alone has no drive of its own)"
# The same limit as MAX_QUERY in containers/search/query.py
[ "${#QUERY}" -le 1000 ] || die "QUERY: at most 1000 characters"
if [ -n "$QUERY_CLIP" ]; then
  # A data lake key under clips/ only: artifacts bucket outputs reach neither the index nor the search instance
  # (clip_index.py EXAMPLE_KEY).
  QUERY_CLIP="${QUERY_CLIP#s3://"$BUCKET"/}"
  [[ "$QUERY_CLIP" =~ ^clips/source=[a-z0-9][a-z0-9-]{1,31}/drive_id=[a-z0-9][a-z0-9-]{2,62}/window=[1-9][0-9]{0,3}s/clip=[0-9]{6}/[a-z0-9][a-z0-9_-]{0,63}\.mp4$ ]] \
    || die "QUERY_CLIP must be a data lake clip: clips/source=<s>/drive_id=<drive>/window=4s/clip=<NNNNNN>/<camera>.mp4 or s3://$BUCKET/clips/… (no other bucket)"
  MODE="${MODE:-vector}"
  [ "$MODE" = vector ] || die "QUERY_CLIP searches with MODE=vector only (the example's stored vector)"
fi
if [ -z "$QUERY" ] && [ -z "$QUERY_CLIP" ]; then
  # A FILTER alone has nothing to rank by (query.py check())
  MODE="${MODE:-filter}"
  [ "$MODE" = filter ] || die "a FILTER alone searches with MODE=filter only (no QUERY or QUERY_CLIP to rank by)"
elif [ "${MODE:-}" = filter ]; then
  die "MODE=filter takes a FILTER alone: drop QUERY and QUERY_CLIP"
fi
K="${K:-10}"
[[ "$K" =~ ^[0-9]+$ ]] && [ "$K" -ge 1 ] && [ "$K" -le 100 ] || die "K must be 1-100"
MODE="${MODE:-hybrid}"
case "$MODE" in vector|keyword|hybrid|filter) ;; *) die "MODE must be hybrid, vector, keyword or filter" ;; esac
if [ "$MODE" = keyword ] || [ "$MODE" = filter ] || [ -n "$QUERY_CLIP" ]; then
  # No embedding model here, so a CPU type of the same launch template is enough
  TYPES="${TYPES:-m7i.large m6i.large m5.large}"; HOST=CPU
else
  # The Cosmos-Embed1 text tower needs 24 GB of GPU memory or more, as the embed job
  TYPES="${TYPES:-g6.2xlarge g5.2xlarge g6e.xlarge g6.4xlarge g6e.2xlarge}"; HOST=GPU
fi
SYNC="${SYNC:-1}"
[ "$SYNC" = 0 ] || [ "$SYNC" = 1 ] || die "SYNC must be 0 or 1"
# The form of index_version.py INDEX_RE; the runtime and query.py check its contract and that the stack declares it
INDEX="${INDEX:-}"
[ -z "$INDEX" ] || [[ "$INDEX" =~ ^clips-cosmos-embed1-[0-9a-f]{12}(-[a-z0-9][a-z0-9-]{0,15})?$ ]] \
  || die "INDEX must be clips-cosmos-embed1-<12 hex>[-<label>] (an index of PhysicalAiAutoSearch)"
if [ -n "$FILTER" ]; then
  # The check of the runners and the runtime (clip_index.parse_filter). The CLI's Python runs it: the python3 of the
  # PATH can be older.
  "${PYTHON:-python3}" -I - "$REPO_DIR/containers/search_tags" "$FILTER" "$REPO_DIR" "$REPO_DIR/containers/search" "$MODE" <<'PY' || exit 1
import json, os, sys
sys.path[:0] = [sys.argv[1], sys.argv[4]]
import clip_index
import tag_schema
try:
    ext = tag_schema.configured(json.loads(os.environ.get("PAI_CONTEXT_JSON") or "{}"), sys.argv[3])
    if clip_index.parse_filter(tag_schema.load(extension=ext or {}), sys.argv[2]) is None and sys.argv[5] == "filter":
        sys.exit("ERROR: FILTER: no condition (a FILTER alone needs one, e.g. tag_weather=rain)")
except ValueError as e:
    sys.exit(f"ERROR: FILTER: {e}")
PY
fi

if [ -n "$QUERY_CLIP" ]; then
  aws s3api head-object --bucket "$BUCKET" --key "$QUERY_CLIP" >/dev/null 2>&1 \
    || die "s3://$BUCKET/$QUERY_CLIP not found"
fi
pai_run_label

if [ -n "$QUERY_CLIP" ]; then
  WHAT="example=$QUERY_CLIP same_drive=$SAME_DRIVE"
elif [ -n "$QUERY" ]; then
  WHAT="query=\"$QUERY\""
else
  WHAT="the filter alone (no ranking: the first K matches in clip key order)"
fi

# --- Path: the search runtime or the search instance ---
RUNTIME="${RUNTIME:-}"
case "$RUNTIME" in ""|0|1) ;; *) die "RUNTIME must be 0 or 1" ;; esac
[ "$RUNTIME" != 1 ] || [ "$USER_SYNC" != 1 ] \
  || die "SYNC=1 syncs captions and tags on the search instance; the runtime does not write the index (drop RUNTIME=1)"
RT_ARN=""
if [ "$RUNTIME" != 0 ] && [ "$USER_SYNC" != 1 ]; then
  # Only ParameterNotFound falls back to the instance; any other read failure stops before anything bills.
  RT_ARN=$(pai_find search-runtime runtime-arn); rc=$?
  case $rc in
    0) ;;
    1) RT_ARN=""
       [ "$RUNTIME" != 1 ] \
         || die "the search runtime is not deployed in $REGION: $CLI infra deploy PhysicalAiAutoSearchRuntime (it updates PhysicalAiAutoSearch too; first $CLI cache fill --models cosmos_embed1_448p)" ;;
    *) die "cannot tell whether the search runtime is deployed in $REGION (the SSM read above failed): nothing was started. RUNTIME=0 uses the search instance" ;;
  esac
fi

# The runtime writes nothing: this script puts result.json with the operator's credentials.
runtime_query() {
  local req resp out err sid status
  [[ "$RT_ARN" =~ ^arn:aws[a-z-]*:bedrock-agentcore:[a-z0-9-]+:[0-9]{12}:runtime/[A-Za-z0-9_-]+$ ]] \
    || die "unexpected /pai-auto/search-runtime/runtime-arn: $RT_ARN"
  [ -z "$USER_TYPES" ] || echo "note: TYPES applies to the search instance only (RUNTIME=0)" >&2
  echo "search (runtime): $WHAT k=$K mode=$MODE filter=${FILTER:--} index=${INDEX:-live} region=$REGION bucket=$BUCKET"
  req=$(mktemp); resp=$(mktemp); out=$(mktemp); err=$(mktemp)
  # shellcheck disable=SC2064   # delete the files that the variables name at this point
  trap "rm -f '$req' '$resp' '$out' '$err'; runtime_end 1" EXIT
  "${PYTHON:-python3}" -I - "$QUERY" "$QUERY_CLIP" "$K" "$MODE" "$FILTER" "$SAME_DRIVE" "$INDEX" > "$req" <<'PY' || exit 1
import json, sys
q, ex, k, mode, filt, same, index = sys.argv[1:]
r = {"k": int(k), "mode": mode, "filter": filt, **({"index": index} if index else {})}
r.update({"example": ex, "same_drive": same == "1"} if ex else {"query": q} if q else {})  # a filter alone: neither
print(json.dumps(r, ensure_ascii=False))
PY
  # A fresh session per call (the ID needs 33 characters or more)
  sid="pai-search-$("${PYTHON:-python3}" -I -c 'import secrets; print(secrets.token_hex(16))')"
  local call=(aws bedrock-agentcore invoke-agent-runtime --agent-runtime-arn "$RT_ARN" --qualifier DEFAULT
              --runtime-session-id "$sid" --content-type application/json --accept application/json
              --payload "fileb://$req" --cli-read-timeout 120 --query statusCode --output text "$resp")
  if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "[dry-run] request: $(cat "$req")"
    echo "[dry-run] ${call[*]}"
    echo "[dry-run] then: the run ID from scripts/run_catalog.py allocate (the clock check, then the register record in s3://$BUCKET/catalog/runs/) before the call, s3://$BUCKET/runs/stage=search-query/dt=<dt>/run_id=<run-id>/result.json and RUN_ID=<run-id> (nothing was called)"
    exit 0
  fi
  search_run_id runtime "$RT_WAIT_MIN"
  RT_ATTEMPT=$(runtime_catalog claim --compute none) \
    || die "the search holds no claim of its status record $RUN_ID (above): nothing was called"
  status=$("${call[@]}" 2>"$err") \
    || die "invoke-agent-runtime failed: $(tr '\n' ' ' < "$err" | cut -c1-300) (the caller needs bedrock-agentcore:InvokeAgentRuntime on the runtime; RUNTIME=0 uses the search instance)"
  [ "$status" = 200 ] || die "invoke-agent-runtime answered with status $status"
  "${PYTHON:-python3}" -I - "$resp" "$out" "$RUN_ID" "$CLI" <<'PY' || exit 1
import json, sys
cli = sys.argv[4]
try:
    r = json.load(open(sys.argv[1], encoding="utf-8"))
except ValueError:
    sys.exit("ERROR: the search runtime's answer is not JSON")
if not isinstance(r, dict):
    sys.exit("ERROR: the search runtime's answer is not a JSON object")
if r.get("error"):
    hint = {"index_missing": f"{cli} search embed", "not_indexed": f"{cli} search embed",
            "denied": f"{cli} infra deploy PhysicalAiAutoSearch PhysicalAiAutoSearchRuntime",
            "rejected": f"after the first {cli} search embed, search again in a few minutes"}.get(
        r["error"], "see the runtime's log group /aws/bedrock-agentcore/runtimes/pai_auto_clip_search-*")
    sys.exit(f"ERROR: search runtime: {r['error']}: {r.get('message', '')}\n  -> {hint}")
if not isinstance(r.get("hits"), list):
    sys.exit("ERROR: the search runtime's answer has no hits")
r.update(run_id=sys.argv[3], backend="runtime")
json.dump(r, open(sys.argv[2], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
PY
  aws s3 cp "$out" "s3://$BUCKET/${RUN_DIR}result.json" --content-type application/json --quiet \
    || { show "$out"; die "the result was not saved to s3://$BUCKET/${RUN_DIR}result.json"; }
  runtime_end 0
  # A contract that callers read (bin/pipeline-run.sh, other repositories): print it after result.json is written.
  echo "RUN_ID=$RUN_ID"
  echo "RUN_URI=s3://$BUCKET/$RUN_DIR"
  show "$out"
  echo
  echo "later: $CLI search show $RUN_ID"
  echo "Transfer variants of the top hits: $CLI pipeline run --search-run $RUN_ID [--k …] [--preset …] (it prints the plan first)"
  exit 0
}
[ -z "$RT_ARN" ] || runtime_query
LT=$(pai_get search embed-launch-template-id) \
  || die "PhysicalAiAutoSearch not deployed in $REGION: $CLI infra deploy PhysicalAiAutoSearch"
aws s3api head-object --bucket "$BUCKET" --key pipeline/search/run_query.sh >/dev/null 2>&1 \
  || die "s3://$BUCKET/pipeline/search/run_query.sh missing — deploy PhysicalAiAutoSearch again: $CLI infra deploy PhysicalAiAutoSearch"
# A billed instance must not run old pins: the deployed pins.env must match the checkout's, with no override.
pai_require_pins "$BUCKET" pipeline/search/pins.env PhysicalAiAutoSearch || exit 1
# Without an embed's index for these pins, the query would fail after its install: launch nothing billed (also with
# SYNC=1). A failed read stops too.
LIVE=$("${PYTHON:-python3}" -I "$REPO_DIR/bin/lib/search_index.py" built "$BUCKET" "$REGION" ${INDEX:+"$INDEX"})
case $? in
  0) ;;
  3) die "no search embed has built the index ${LIVE:-of the pinned model} in this deployment: run $CLI search embed${INDEX:+ --index-version <label>} first (nothing was started)" ;;
  *) die "cannot tell whether a search embed has built the live index (a read of s3://$BUCKET/runs/stage=search/ failed, above): nothing was started" ;;
esac
VPC=$(pai_get ingest vpc-id) || die "PhysicalAiAutoIngest VPC not found in $REGION"
SUBNET_IDS=$(pai_get ingest private-subnet-ids) || SUBNET_IDS=""
SNAZ=$(pai_private_subnets "$VPC" "$SUBNET_IDS")
[ -n "$SNAZ" ] || die "no private subnets found in $VPC"

echo "search (instance): $WHAT k=$K mode=$MODE filter=${FILTER:--} index=${INDEX:-live} region=$REGION bucket=$BUCKET lt=$LT"
# A fallback to the billed instance that RUNTIME=0 or SYNC=1 did not choose gets a box that is hard to miss.
if [ "$RUNTIME" = 0 ] || [ "$USER_SYNC" = 1 ]; then
  echo "note: $([ "$RUNTIME" = 0 ] && echo RUNTIME=0 || echo SYNC=1) runs this search on a $HOST search instance (billed, minutes; Spot, then On-Demand)" >&2
else
  cat >&2 <<EOF
==============================================================================
 WARNING: the search runtime (PhysicalAiAutoSearchRuntime,
          [stages.search-runtime] enabled = true) is not deployed in $REGION.
 This search therefore launches a $HOST search instance: billed, minutes,
 Spot first, then On-Demand. For answers in seconds instead:
   1. $CLI cache fill --models cosmos_embed1_448p
   2. $CLI infra deploy PhysicalAiAutoSearchRuntime
      (later deploys keep it with [stages.search-runtime] enabled = true in pai.toml)
      docs/search-tools.md, "The search runtime"
==============================================================================
EOF
fi

# The plan writes no record: its user data holds a preview ID.
if [ "${DRY_RUN:-0}" = 1 ]; then
  RUN_ID=$(catalog new) || die "no run ID: scripts/run_catalog.py new failed"
  run_dir
  echo "run ID: $RUN_ID (a preview without a register record; the start gets its own)"
else
  search_run_id ec2 "$WAIT_MIN"
fi

# User data: replace the launch template default (it stops the instance at once) with run_query.sh.
UD=$(mktemp); TMP=$(mktemp)
trap 'rm -f "$UD" "$TMP"' EXIT
{
  echo '#!/bin/bash'
  printf 'B=%q\n' "$BUCKET"
  printf 'RID=%q\n' "$RUN_ID"
  printf 'RD=%q\n' "$RUN_DIR"
  printf 'Q=%q\n' "$QUERY"
  printf 'QC=%q\n' "$QUERY_CLIP"
  printf 'SD=%q\n' "$SAME_DRIVE"
  printf 'KK=%q\n' "$K"
  printf 'MD=%q\n' "$MODE"
  printf 'FL=%q\n' "$FILTER"
  printf 'SY=%q\n' "$SYNC"
  printf 'IX=%q\n' "$INDEX"
  cat <<'EOF'
set -uo pipefail
shutdown -h +90   # billing guard (the trap of run_query.sh handles a normal end)
TOKEN=$(curl -sX PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')
export AWS_DEFAULT_REGION=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/placement/region)
aws s3 cp "s3://$B/pipeline/search/run_query.sh" /opt/run_query.sh \
  || { echo "download run_query.sh FAILED" | aws s3 cp - "s3://$B/${RD}query.log"; shutdown -h +1; exit 1; }
setsid nohup env BUCKET="$B" QUERY="$Q" QUERY_CLIP="$QC" SAME_DRIVE="$SD" K="$KK" MODE="$MD" FILTER="$FL" SYNC="$SY" INDEX="$IX" RUN_ID="$RID" \
  AWS_DEFAULT_REGION="$AWS_DEFAULT_REGION" bash /opt/run_query.sh > /var/log/query.launch.log 2>&1 &
EOF
} > "$UD"
# The instance-store step goes right after the billing guard
pai_instance_store_ud "$UD" || die "user data: the instance-store step (above)"

# --- Cost allocation tags (docs/cost-model.md) ---
pai_cost_tags "$PAI_PROJECT" 4 search "$RUN_ID" "$LT" "${RUN_LABEL:-}" || die "invalid cost-allocation tag value"

# --- Try Spot, then On-Demand, everywhere ---
DRY=(); [ "${DRY_RUN:-0}" = 1 ] && DRY=(--dry-run)
pai_launch_first "spot on-demand" "$TYPES" "$SNAZ" "$(pai_offerings "$TYPES")" "$LT" -- \
  ${DRY[@]+"${DRY[@]}"} --user-data "file://$UD" \
  || die "no capacity for: $TYPES (last error: $LAST_ERR). Retry later."
echo "launched $IID ($t, $market) RunId=$RUN_ID"
# The declared lines (see runtime_query)
echo "RUN_ID=$RUN_ID"
echo "RUN_URI=s3://$BUCKET/$RUN_DIR"

# --- Follow → wait for the self-termination → show the result ---
LOG_KEY="${RUN_DIR}query.log"
OUT_KEY="${RUN_DIR}result.json"
echo "following s3://$BUCKET/$LOG_KEY (Ctrl-C stops following; the instance self-terminates)"
echo "later: $CLI search show $RUN_ID"
trap 'echo; echo "stopped following. instance $IID keeps running and self-terminates. later: $CLI search show $RUN_ID"; exit 130' INT
SEEN=0; DEADLINE=$(( $(date +%s) + WAIT_MIN * 60 ))
while :; do
  if aws s3 cp "s3://$BUCKET/$LOG_KEY" "$TMP" --quiet 2>/dev/null; then
    N=$(wc -c < "$TMP")
    # No control characters (as show): the search instance writes the log.
    [ "$N" -gt "$SEEN" ] && tail -c +"$((SEEN + 1))" "$TMP" | tr '\r' '\n' | LC_ALL=C tr -d '\000-\010\013-\037\177' \
      | grep -E '^\[(PHASE|sync|query|embed)' || true
    SEEN=$N
  fi
  STATE=$(aws ec2 describe-instances --instance-ids "$IID" \
    --query "Reservations[0].Instances[0].State.Name" --output text 2>/dev/null)
  case "$STATE" in shutting-down|terminated|stopped) break ;; esac
  [ "$(date +%s)" -lt "$DEADLINE" ] || die "timeout after ${WAIT_MIN}m; instance $IID is $STATE"
  sleep 20
done
echo "instance $IID: $STATE"
sleep 10
# The key holds this search's own run ID, so a file there is this search's result.
aws s3 cp "s3://$BUCKET/$OUT_KEY" "$TMP" --quiet 2>/dev/null \
  || die "no s3://$BUCKET/$OUT_KEY — see s3://$BUCKET/$LOG_KEY"
show "$TMP"
echo
echo "Transfer variants of the top hits: $CLI pipeline run --search-run $RUN_ID [--k …] [--preset …] (it prints the plan first)"
