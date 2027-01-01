#!/bin/bash
# run_embed.sh: Stage 4. Embeds the video clips with Cosmos-Embed1 into the S3 Vectors index of PhysicalAiAutoSearch
# (VECTOR_INDEX, or the labelled index of INDEX_VERSION), with their captions and tags.
# Only a clip with no vector or a changed ETag is embedded, and the vectors go in groups, so a rerun continues. A run
# with no progress for EMBED_STALL_S ends itself (exit 142). The job timeout is the hard limit.
# It runs as the GPU Batch job of the pai-auto-embed state machine. Started by hand on EC2, it shuts down at the end
# (billing guard).
set -uo pipefail
BUCKET="${BUCKET:?}"
# Only from the run's starter (pai search embed): one output folder per run, so no run overwrites another's
RUN_ID="${RUN_ID:-}"
mkdir -p /home/ubuntu
LOG=/home/ubuntu/embed.log
exec > >(tee -a "$LOG") 2>&1
ON_BATCH=0; [ -n "${AWS_BATCH_JOB_ID:-}" ] && ON_BATCH=1
# Billing guard (EC2 only). Batch uses the job timeout.
guard_shutdown() { [ "$ON_BATCH" = 1 ] || sudo shutdown -h "$1" 2>/dev/null || true; }
guard_shutdown +110
[ -n "$RUN_ID" ] || { echo "FAIL: no RUN_ID: the starter of a run gives it (pai search embed)"; guard_shutdown +2; exit 1; }
# The run's folder: the only one its role writes
RP=$(mktemp -d) && aws s3 cp "s3://$BUCKET/pipeline/search/run_paths.sh" "$RP/run_paths.sh" --quiet && . "$RP/run_paths.sh" \
  && pai_layout_fetch "s3://$BUCKET/pipeline/search" && RUN_DIR=$(pai_run_dir datalake search "$RUN_ID") \
  || { echo "FAIL: no run folder (run_paths.sh and layout.py of pipeline/search/: pai infra deploy PhysicalAiAutoSearch)"; guard_shutdown +2; exit 1; }
S3="s3://$BUCKET/${RUN_DIR%/}"
echo "run_id=$RUN_ID output=$S3/"
T0=$(date +%s)
phase() { echo "[PHASE +$(( $(date +%s) - T0 ))s] $1"; aws s3 cp "$LOG" "$S3/embed.log" --quiet || true; }
# The run's status record: search_result.json, uploaded before the final status, is its evidence. Without the claim
# the run stops before the model loads.
CATALOG_DIR=$(mktemp -d) ATTEMPT=""
catalog() {
  python3 -I "$CATALOG_DIR/run_catalog.py" "$1" --stage search --run-id "$RUN_ID" --bucket "$BUCKET" "${@:2}"
}
catalog_end() {   # <exit code>: the final status, once
  [ -n "$ATTEMPT" ] || return 0
  catalog finish --attempt "$ATTEMPT" --exit-code "$1" --evidence "$S3/search_result.json" \
    || echo "WARNING: the status record of $RUN_ID is not final (above)"
  ATTEMPT=""
}
# The log every 60 s too: the CLI follows it
( while sleep 60; do aws s3 cp "$LOG" "$S3/embed.log" --quiet; done ) >/dev/null 2>&1 &
LOG_SYNC=$!
trap 'kill "$LOG_SYNC" 2>/dev/null; phase "EXIT trap"; catalog_end "${RC:-1}"; aws s3 cp "$LOG" "$S3/embed.log" --quiet; guard_shutdown +2' EXIT
aws s3 cp "s3://$BUCKET/pipeline/search/run_catalog.py" "$CATALOG_DIR/" --quiet \
  && aws s3 cp "s3://$BUCKET/pipeline/search/layout.py" "$CATALOG_DIR/" --quiet && ATTEMPT=$(catalog claim) \
  || { ATTEMPT=""; echo "FAIL: this run holds no claim of its status record (above): it stops"; exit 1; }

export HOME=/home/ubuntu
cd "$HOME"
# No HF token: Cosmos-Embed1 is not gated. The job definition gives the vector bucket, as the job role reads no SSM.
VECTOR_BUCKET="${VECTOR_BUCKET:?the vector bucket of PhysicalAiAutoSearch (the job definition sets it)}"
VECTOR_INDEX="${VECTOR_INDEX:?the live index of PhysicalAiAutoSearch (the job definition sets it)}"
VECTOR_INDEXES="${VECTOR_INDEXES:-$VECTOR_INDEX}"
INDEX_VERSION="${INDEX_VERSION:-}"
export EMBED_STALL_S="${EMBED_STALL_S:-3600}"  # [stages.search] embed_stall_minutes (the job definition sets it)

phase "pins"
# PhysicalAiAutoSearch puts the pins in pipeline/search/pins.env. Only ALLOW_UNPINNED=1, for tests, goes on without
# them (docs/pinned-dependencies.md).
UNPINNED="${ALLOW_UNPINNED:-0}"
PINS_ENV=$(mktemp) && aws s3 cp "s3://$BUCKET/pipeline/search/pins.env" "$PINS_ENV" --quiet && [ "$(tail -n 1 "$PINS_ENV")" = PIN__END=1 ] \
  && { set -a; . "$PINS_ENV"; set +a; } || [ "$UNPINNED" = 1 ] \
  || { phase "FAIL: no complete pipeline/search/pins.env in s3://$BUCKET (deploy PhysicalAiAutoSearch again; ALLOW_UNPINNED=1 to override)"; exit 1; }
rm -f "$PINS_ENV"
for v in PIN_TORCH_INDEX_URL PIN_TORCH_PIP PIN_EMBED_PIP PIN_S3VECTORS_PIP PIN_EMBED_MODEL_ID PIN_EMBED_MODEL_REVISION; do
  [ -n "${!v:-}" ] || [ "$UNPINNED" = 1 ] || { phase "FAIL: $v not set in pins.env (ALLOW_UNPINNED=1 to override)"; exit 1; }
done
# Another EMBED_MODEL_ID needs its own EMBED_MODEL_REVISION: the pins are for the default model
export EMBED_MODEL_ID="${EMBED_MODEL_ID:-${PIN_EMBED_MODEL_ID:-}}"
[ -n "$EMBED_MODEL_ID" ] || { phase "FAIL: no PIN_EMBED_MODEL_ID: set EMBED_MODEL_ID (ALLOW_UNPINNED=1 without pins.env)"; exit 1; }
[ "$EMBED_MODEL_ID" = "${PIN_EMBED_MODEL_ID:-}" ] && export EMBED_MODEL_REVISION="${EMBED_MODEL_REVISION:-${PIN_EMBED_MODEL_REVISION:-}}"
export ALLOW_UNPINNED="$UNPINNED"
echo "model: $EMBED_MODEL_ID@${EMBED_MODEL_REVISION:-UNPINNED}"
read -ra TORCH_PKGS <<< "${PIN_TORCH_PIP:-torch torchvision}"
read -ra EMBED_PKGS <<< "${PIN_EMBED_PIP:-transformers<5 einops av pillow} ${PIN_S3VECTORS_PIP:-boto3}"

# Python 3.12: the pinned torch has no cp314 wheel. On an EC2 DLAMI (python3 3.10) the pinned uv makes a 3.12 venv.
if python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null; then
  phase "setup: pip deps"
  PIP=(pip install -q)
else
  phase "setup: uv + deps"
  aws s3 cp "s3://$BUCKET/pipeline/search/fetch_verified.sh" "$HOME/fetch_verified.sh" --quiet && . "$HOME/fetch_verified.sh" && install_uv \
    || { phase "FAIL: uv install (pipeline/search/fetch_verified.sh; deploy PhysicalAiAutoSearch again)"; exit 1; }
  uv venv --python 3.12 .venv && source .venv/bin/activate
  PIP=(uv pip install)
fi
# An unpinned run without PIN_TORCH_INDEX_URL installs from PyPI
timeout 15m "${PIP[@]}" "${TORCH_PKGS[@]}" ${PIN_TORCH_INDEX_URL:+--index-url "$PIN_TORCH_INDEX_URL"} > /dev/null \
  || { phase "FAIL: torch"; exit 1; }
timeout 10m "${PIP[@]}" "${EMBED_PKGS[@]}" > /dev/null \
  || { phase "FAIL: pip"; exit 1; }
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" \
  || { phase "FAIL: torch import"; exit 1; }

phase "fetch search code"
# Shared with run_query.sh. layout.py holds the caption rule of clip_index.load_metadata.
for f in cosmos_embed.py clip_index.py index_version.py vector_index.py tag_schema.py tag_schema_v2.json tag_extension.json layout.py embed_progress.py s3_put.py; do
  aws s3 cp "s3://$BUCKET/pipeline/search/$f" "$HOME/$f" --quiet || { phase "FAIL: download $f"; exit 1; }
done

phase "embed + index (Cosmos-Embed1-448p -> the S3 Vectors index of $VECTOR_BUCKET${INDEX_VERSION:+ (label $INDEX_VERSION)}, + captions/tags)"
cat > embed_index.py << 'PYEOF'
import json, os, shutil, signal, sys, tempfile, time, traceback
from concurrent.futures import ThreadPoolExecutor

import boto3

import clip_index
import cosmos_embed
import embed_progress
import index_version
import vector_index

region = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
bucket = os.environ["BUCKET"]
vb = os.environ["VECTOR_BUCKET"]
declared = os.environ["VECTOR_INDEXES"].split()
# The no-progress guard: no model load, clip, S3 call or index call ended for so long
STALL_S = int(os.environ["EMBED_STALL_S"])


def progress(**_):
    """Arm the guard again. SIGALRM has no Python handler: it ends the process, also inside a model call that hangs"""
    signal.alarm(STALL_S)


def watched(client):
    """The client, with each call that ends as progress: the reads of all captions and tags, the pages and the writes of
    the index grow with the data lake"""
    client.meta.events.register("after-call", progress)
    return client


progress()
REFUSED = object()  # fetch(): the role may not read the clip
WRITE_EVERY = 100  # clips of one group: downloaded, embedded, written to the index, deleted from the disk

# The index of this run's contract (the model, its revision, the preprocessing), with INDEX_VERSION's label. The
# stack declares the live index of its own pins: when they differ from these, the index holds another contract, so
# stop before the model loads (an index never takes the vectors of another contract)
CONTRACT = index_version.contract(cosmos_embed.MODEL_ID, os.environ.get("EMBED_MODEL_REVISION", ""))
live = index_version.index_name(cosmos_embed.MODEL_ID, os.environ.get("EMBED_MODEL_REVISION", ""))
if live != os.environ["VECTOR_INDEX"]:
    print(f"[index] FATAL: PhysicalAiAutoSearch declares the live index {os.environ['VECTOR_INDEX']}, these pins give "
          f"{live}: deploy PhysicalAiAutoSearch with the same pins, then run the embed again")
    sys.exit(2)
label = os.environ.get("INDEX_VERSION", "")
try:
    INDEX = index_version.index_name(cosmos_embed.MODEL_ID, os.environ.get("EMBED_MODEL_REVISION", ""), label)
except ValueError as e:
    print(f"[index] FATAL: INDEX_VERSION: {e}")
    sys.exit(2)
if INDEX not in declared:
    print(f"[index] FATAL: {INDEX} is not an index of PhysicalAiAutoSearch ({' '.join(declared)}): add the label "
          f"{label!r} to [stages.search] index_versions in pai.toml and deploy PhysicalAiAutoSearch")
    sys.exit(2)
print(f"[index] {INDEX} (contract {index_version.contract_digest(CONTRACT)[:12]}: {json.dumps(CONTRACT)})")

t0 = time.time()
cosmos_embed.load()  # on failure, prints a diagnosis and exits 2
load_s = round(time.time() - t0, 1)

# Put the captions and tags (captions.json of Stage 3b, tags.json from Bedrock) and the setup (the cameras of the
# window, the drive record's vehicle and rig) in the metadata of the same vector
s3 = watched(boto3.client("s3"))
meta = clip_index.load_metadata(s3, bucket)
print(f"[meta] captions, tags and setup for {len(meta)} clip(s)")
# A sidecar that the tag condition of -c anonymise / -c piiStrictReads refuses: its clip is indexed without it
if getattr(meta, "refused", 0):
    print(f"[meta] {meta.refused} sidecar(s) refused (their class is not readable here): their clips get no "
          "caption or tags")

# The clips of the layout (clip_index.CLIP_KEY: the key of a clip is the key of its vector) in the listing of
# load_metadata. It is complete: a listing error stops the run above, before a vector is deleted.
clips = meta.clips
print(f"[embed] {len(clips)} clip(s) of the layout")
if not clips:
    print("[embed] FATAL: no clips")
    sys.exit(3)
q = "a vehicle driving through an urban street"  # the sample query at the end; its vector gives the dimension
qvec = cosmos_embed.embed_text(q)
v = watched(vector_index.client(region))


def index_step(fn, *args):
    """One step on the index: on an error the run stops, and what it wrote before stays"""
    try:
        return fn(*args)
    except Exception:
        traceback.print_exc()
        print("[vectors] FATAL: the S3 Vectors index was not written")
        sys.exit(4)


fields = index_step(vector_index.ensure_index, v, vb, INDEX, len(qvec))
print(f"[vectors] full-text fields: {json.dumps(fields)}")
# Delete the vectors of every other key (an old key form, a clip no longer in the data lake) from every declared
# index, so that an erased drive leaves no hit in another index either
for name in declared:
    n = index_step(vector_index.prune_stale, v, vb, name, clips)
    print(f"[vectors] {n} stale vector(s) deleted from {name}")
# An index holds one contract, so a clip that has a vector keeps it, and only its captions, tags and setup are written
# again when they changed. A clip that is another object than the one embedded (its ETag) loses its vector first.
have, n = index_step(vector_index.drop_changed, v, vb, INDEX, meta)
print(f"[vectors] {n} vector(s) of changed clips deleted")
synced = index_step(vector_index.sync_metadata, v, bucket, vb, INDEX, meta)
print(f"[vectors] metadata of the clips with a vector: {json.dumps(synced)}")
new = [p for p in clips if p not in have]
print(f"[embed] {len(new)} new clip(s) to embed, {len(clips) - len(new)} have a vector")



def fetch(folder, i, key):
    """The clip as a local file. Its metadata get the ETag of these bytes. None (with the error) if the read fails,
    REFUSED if the tag condition of the role refuses it (as a sidecar of load_metadata: a clip that waits for its
    anonymisation)"""
    path = os.path.join(folder, f"{i}.mp4")
    try:
        r = s3.get_object(Bucket=bucket, Key=key)
        with open(path, "wb") as f:
            shutil.copyfileobj(r["Body"], f)
    except Exception as e:
        if (getattr(e, "response", None) or {}).get("Error", {}).get("Code") in clip_index.REFUSED:
            return REFUSED
        traceback.print_exc()
        return None
    meta[key]["clip_etag"] = (r.get("ETag") or "").strip('"') or None
    return path


# Only the new clips are downloaded. The vectors are written in groups, so a run that stops (the time limit, a Spot
# interruption) keeps what it wrote, and the next run embeds the rest (docs/design/spot-resume.md D7).
t1 = time.time()
written, failed, refused = 0, [], 0
# progress.json in the run's folder after each group: pai runs show|watch and pai ui read it
PROGRESS_KEY = os.environ.get("PROGRESS_KEY", "")


def report(done):
    if PROGRESS_KEY:
        embed_progress.write(s3, bucket, PROGRESS_KEY, embed_progress.doc(done, len(new), len(failed), refused, t1,
                                                                          time.time()), os.environ["RUN_ID"])


report(0)
for start in range(0, len(new), WRITE_EVERY):
    group, records = new[start : start + WRITE_EVERY], []
    with tempfile.TemporaryDirectory() as folder:
        with ThreadPoolExecutor(8) as pool:
            paths = list(pool.map(lambda x: fetch(folder, *x), enumerate(group)))
        for p, path in zip(group, paths):
            progress()  # the clip before is done
            with open("current_clip", "w") as f:  # what a run that hangs names
                f.write(p)
            if path is REFUSED:
                refused += 1
                continue
            try:
                if path is None:
                    raise RuntimeError("the clip was not downloaded (above)")
                vec = cosmos_embed.embed_video(path)
                records.append(vector_index.record(bucket, p, vec, meta[p]))
                print(f"[embed] ok: {p} (dim={len(vec)})")
            except Exception:
                traceback.print_exc()
                print(f"[embed] skip: {p}")
                failed.append(p)
    written += index_step(vector_index.put, v, vb, INDEX, records)
    print(f"[vectors] {written} vectors written into {vb}/{INDEX} ({start + len(group)} of {len(new)} new clips done)",
          flush=True)
    report(start + len(group))

if refused:
    print(f"[embed] {refused} clip(s) refused (their class is not readable here): not embedded")
# clips = the clips of the layout, embedded = those that have a vector in the index, new = those that this run embedded
embedded = len(clips) - len(new) + written
timing = {"model_load_s": load_s, "clips": len(clips), "embedded": embedded, "embed_s": round(time.time() - t1, 1),
          "new": written}
print(f"[timing] {json.dumps(timing)}")
if failed and not written:
    # A broken model call and a clip that cannot be decoded look the same here, so the run fails for both
    print(f"[embed] FATAL: no embeddings produced: none of the {len(failed)} new clip(s) could be embedded: "
          f"{' '.join(failed[:5])}{' …' if len(failed) > 5 else ''}. If the errors above are of the clip file and not of "
          "the model, erase its drive (pai data erase) or delete the clip object, then start the embed again")
    sys.exit(3)

# --- A sample query of the official use case: text -> video semantic search ---
hits = [{"clip": h.get("clip_s3") or h["id"], "score": h["score"], "caption": (h.get("caption") or "")[:200],
         "caption_model": h.get("caption_model")}
        for h in vector_index.vector_search(v, vb, INDEX, qvec, 3)]
signal.alarm(0)
# The index that this run wrote and its contract: bin/lib/search_index.py and the pipeline UI read them
out = {"query": q, "hits": hits, "timing": timing, "index": INDEX,
       "index_contract": index_version.contract_digest(CONTRACT)}
if clip_index.needs_cosmos_attribution(cosmos_embed.MODEL_ID, True, hits):   # the embedding or a caption is from Cosmos
    out["attribution"] = clip_index.COSMOS_ATTRIBUTION
json.dump(out, open("search_result.json", "w"), indent=2, ensure_ascii=False)
# The clip and score only: the job log is outside the drive's erase, and a caption tells what the clip shows
print(f"[search] query='{q}' -> {json.dumps([{k: h[k] for k in ('clip', 'score')} for h in hits])}")
PYEOF
BUCKET="$BUCKET" VECTOR_BUCKET="$VECTOR_BUCKET" VECTOR_INDEX="$VECTOR_INDEX" VECTOR_INDEXES="$VECTOR_INDEXES" \
  INDEX_VERSION="$INDEX_VERSION" PROGRESS_KEY="${RUN_DIR%/}/progress.json" RUN_ID="$RUN_ID" python -u embed_index.py
RC=$?
phase "embed_index done rc=$RC"

aws s3 cp search_result.json "$S3/search_result.json" --quiet 2>/dev/null || true
if [ "$RC" -eq 0 ]; then
  phase "SUCCESS: embeddings indexed + sample text->video search saved"
elif [ "$RC" -eq 142 ]; then
  phase "INCOMPLETE: no progress for $((EMBED_STALL_S / 60)) minutes, so the run stopped itself (at $(cat current_clip 2>/dev/null || echo 'a step before the first clip')). The vectors written so far stay in the index: start the embed again for the rest"
else
  phase "INCOMPLETE: rc=$RC (read the diagnosis in embed.log; first suspect a different shape of the model API)"
fi
exit "$RC"
