#!/usr/bin/env python3
"""server.py: the Stage 4 search runtime (the HTTP contract of Amazon Bedrock AgentCore Runtime;
docs/search-tools.md "The search runtime")

Start: read the text tower files of Cosmos-Embed1 from the S3 cache, check each one against its pinned sha256, and
put them at that commit in the offline HF cache ($HF_HOME/hub) (D3) -> load on the CPU in FP32
(cosmos_embed.load_text, HF_HUB_OFFLINE=1) -> embed one sentence -> then listen. /ping answers only after the load
(V2 takes the snapshot at the first healthy /ping). A hash mismatch or a missing file exits without listening (the
create or update fails).

  GET  /ping         {"status": "Healthy"}
  POST /invocations  {"query" | "example", "k", "mode", "filter", "same_drive", "index"} -> the same form as the
                     result.json of the search instance (a search of an S3 Vectors index of PhysicalAiAutoSearch).
                     index: the live index of its model (index_version.index_name of EMBED_MODEL_ID and
                     EMBED_MODEL_REVISION) when not given, else a labelled index of the same contract that
                     PhysicalAiAutoSearch declares (VECTOR_INDEXES; pai search query --index, pai search eval
                     --index). Another index is refused: its vectors do not compare with this model's query vectors.
                     A "filter" alone (mode filter) lists the index's metadata (ListVectors) and makes no model call:
                     the first k matches in key order, score None, and "matched", the count of all matches

The default bind is 127.0.0.1. Only the image's CMD uses 0.0.0.0:8080 (the AgentCore contract: inside the microVM,
the port is not published, and the only way in is the SigV4 InvokeAgentRuntime). It writes nothing (no index sync,
no S3). An error is HTTP 200 with {"error": <code>, "message": …} (AgentCore turns a container 4xx / 5xx into
RuntimeClientError, and the body does not reach the caller).
Logs: only the mode, K, the filter field names, the index name, counts, times and error codes (never the query
text, the example key or the hits).
A microVM restored from a V2 snapshot repeats the same state, so the server makes no IDs and no secrets. Times use
time.time() (time.monotonic() stops across a restore).
"""

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# It starts with -I, so add its own directory (/app in the image: cosmos_embed.py, clip_index.py, index_version.py,
# vector_index.py, query.py, tag_schema*)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cosmos_embed  # noqa: E402
import index_version  # noqa: E402
import query  # noqa: E402

MAX_BODY = 64 * 1024
FIELDS = {"query", "example", "k", "mode", "filter", "same_drive", "index"}
FILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
SHA256 = re.compile(r"[0-9a-f]{64}")
COMMIT = re.compile(r"[0-9a-f]{40}")
# The BertConfig.from_pretrained("bert-base-uncased") that load_qformer() of Cosmos-Embed1 reads (one file bundled in
# the image; stacks/pins.py BERT_BASE_UNCASED, the commit is BERT_REV)
BERT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bert-base-uncased-config.json")


class LoadError(Exception):
    pass


def log(**kw) -> None:
    print(json.dumps({"t": round(time.time(), 3), **kw}), flush=True)


def fetch(s3, bucket: str, prefix: str, files: dict, dest: str) -> dict:
    """files = {file name: sha256} (stacks/pins.py EMBED_TEXT_FILES). Hash each file while it is read; a mismatch
    raises LoadError. *.safetensors stay in memory and are returned ({name: bytes}); the others go to dest (the disk
    size of the microVM is not published)"""
    if not files:
        raise LoadError("MODEL_FILES is empty")
    os.makedirs(dest, exist_ok=True)
    shards = {}
    for name, want in sorted(files.items()):
        if not (FILE_NAME.fullmatch(name) and isinstance(want, str) and SHA256.fullmatch(want)):
            raise LoadError(f"MODEL_FILES: bad entry {name!r}")
        try:
            body = s3.get_object(Bucket=bucket, Key=prefix + name)["Body"]
        except Exception as e:
            raise LoadError(
                f"{name}: cannot read s3://{bucket}/{prefix}{name} ({type(e).__name__}); "
                "fill the cache: `cache fill --models cosmos_embed1_448p`"
            ) from e
        h, parts = hashlib.sha256(), []
        while chunk := body.read(8 << 20):
            h.update(chunk)
            parts.append(chunk)
        if h.hexdigest() != want:
            raise LoadError(f"{name}: sha256 {h.hexdigest()} is not the pinned {want}")
        data = b"".join(parts)
        if name.endswith(".safetensors"):
            shards[name] = data
        else:
            with open(os.path.join(dest, name), "wb") as f:
                f.write(data)
    return shards


def hub_dir(env) -> str:
    """The HF cache (decided as huggingface_hub does: HF_HUB_CACHE, else $HF_HOME/hub)"""
    return env.get("HF_HUB_CACHE") or os.path.join(
        env.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"), "hub"
    )


def place_in_cache(hub: str, repo: str, revision: str) -> str:
    """Make snapshots/<revision>/ (and refs/main) of repo at this commit, and return its path"""
    root = os.path.join(hub, "models--" + repo.replace("/", "--"))
    snap = os.path.join(root, "snapshots", revision)
    os.makedirs(snap, exist_ok=True)
    os.makedirs(os.path.join(root, "refs"), exist_ok=True)
    with open(os.path.join(root, "refs", "main"), "w") as f:
        f.write(revision)
    return snap


def _tensors(data: bytes) -> dict:
    import safetensors.torch

    return safetensors.torch.load(data)


def load_model(env, s3) -> None:
    """D3 / D4: read only the pinned files, and before the load check that all the shards where the index
    (model.safetensors.index.json) puts the text tower weights are there"""
    try:
        files = json.loads(env["MODEL_FILES"])
    except (KeyError, ValueError) as e:
        raise LoadError("MODEL_FILES is not a JSON object") from e
    if not isinstance(files, dict):
        raise LoadError("MODEL_FILES is not a JSON object")
    model_id, revision, bert_rev = (
        env.get("EMBED_MODEL_ID", ""),
        env.get("EMBED_MODEL_REVISION", ""),
        env.get("BERT_REV", ""),
    )
    if not (model_id and COMMIT.fullmatch(revision) and COMMIT.fullmatch(bert_rev)):
        raise LoadError("EMBED_MODEL_ID, EMBED_MODEL_REVISION and BERT_REV must name a model and two 40-hex commits")
    hub = hub_dir(env)
    snap = place_in_cache(hub, model_id, revision)
    shards = fetch(s3, env["MODEL_BUCKET"], env["MODEL_PREFIX"], files, snap)
    with (
        open(BERT_CONFIG, "rb") as src,
        open(os.path.join(place_in_cache(hub, "bert-base-uncased", bert_rev), "config.json"), "wb") as dst,
    ):
        dst.write(src.read())
    try:
        with open(os.path.join(snap, "model.safetensors.index.json")) as f:
            weight_map = json.load(f)["weight_map"]
    except (OSError, ValueError, KeyError) as e:
        raise LoadError("model.safetensors.index.json missing or malformed") from e
    need = {v for k, v in weight_map.items() if k.startswith(cosmos_embed.TEXT_PREFIXES)}
    if not need or need - set(shards):
        raise LoadError(f"the text tower is in {sorted(need)}, the pinned files hold {sorted(shards)}")
    weights = {}
    for name in sorted(need):
        weights.update(_tensors(shards.pop(name)))
    cosmos_embed.load_text(model_id, revision, weights)
    cosmos_embed.embed_text("a warm-up sentence")  # the snapshot also gets the setup of the first inference


class App:
    """One request = check -> an S3 Vectors client (credentials of a new boto3.Session() every time) -> query.run"""

    def __init__(self, env, vectors_factory, embed_text):
        self.bucket = env["DATA_LAKE_BUCKET"]
        self.vector_bucket = env["VECTOR_BUCKET"]
        self.model_id = env.get("EMBED_MODEL_ID", cosmos_embed.MODEL_ID)
        # The live index of this model, and the indexes that PhysicalAiAutoSearch declares (its role reads only them)
        self.index = index_version.index_name(self.model_id, env.get("EMBED_MODEL_REVISION", ""))
        self.indexes = (env.get("VECTOR_INDEXES") or self.index).split()
        self.vectors_factory = vectors_factory
        self._embed = embed_text
        self._lock = threading.Lock()  # one model: inference runs one at a time

    def embed(self, text: str):
        with self._lock:
            return self._embed(text)

    def invoke(self, body: bytes) -> dict:
        t0, info, code = time.time(), {}, None
        try:
            try:
                r = json.loads(body)
                if not isinstance(r, dict):
                    raise ValueError("the request must be a JSON object")
                if set(r) - FIELDS:
                    raise ValueError(f"unknown field(s): {', '.join(sorted(set(r) - FIELDS))}")
                req = query.check(
                    r.get("query"),
                    r.get("example"),
                    r.get("k", 10),
                    r.get("mode"),
                    r.get("filter"),
                    r.get("same_drive", False),
                    r.get("index") or "",
                    self.index,
                )
                if req["index"] not in self.indexes:
                    raise ValueError(
                        f"index {req['index'][:80]!r} is not an index of PhysicalAiAutoSearch "
                        f"({' '.join(self.indexes)}): name its label in [stages.search] index_versions "
                        "and deploy PhysicalAiAutoSearch and PhysicalAiAutoSearchRuntime"
                    )
            except ValueError as e:
                code = "bad_request"
                return {"error": code, "message": str(e)[:300]}
            info = {
                "mode": req["mode"],
                "k": req["k"],
                "example": bool(req["example"]),
                "index": req["index"],
                "filter_fields": sorted({f.split("=", 1)[0] for f in req["filter"].split(",") if f}),
            }
            try:
                out = query.run(self.vectors_factory(), self.vector_bucket, req, self.bucket, self.embed, self.model_id)
            except query.NotIndexed:
                code = "not_indexed"
                return {"error": code, "message": "the example is not in the index: run `search embed`"}
            except Exception as e:
                code = classify(e)
                return {"error": code, "message": MESSAGES.get(code, type(e).__name__)}
            out["sync"] = None  # the runtime does not sync the index (search embed / search query --sync do)
            info["hits"] = len(out["hits"])
            if "matched" in out:  # mode filter: the count of all matches
                info["matched"] = out["matched"]
            return out
        finally:
            log(event="invocation", error=code, elapsed_s=round(time.time() - t0, 3), **info)


MESSAGES = {
    "index_missing": "the index does not exist: run `search embed`",
    "denied": "S3 Vectors refused the runtime role: deploy PhysicalAiAutoSearchRuntime again (its role reads the "
    "index of PhysicalAiAutoSearch), after PhysicalAiAutoSearch",
    "rejected": "S3 Vectors refused the query (a full-text field that is still BUILDING after the first "
    "`search embed` is one cause: search again in a few minutes)",
}
# The error codes of S3 Vectors (botocore ClientError) -> a code of the contract
ERRORS = {"NotFoundException": "index_missing", "AccessDeniedException": "denied", "ValidationException": "rejected"}


def classify(e: Exception) -> str:
    """Map an S3 Vectors ClientError (its error code) to a code of the contract"""
    err = (getattr(e, "response", None) or {}).get("Error") if isinstance(getattr(e, "response", None), dict) else None
    return ERRORS.get((err or {}).get("Code"), "internal")


class Handler(BaseHTTPRequestHandler):
    server_version = "pai-search"
    sys_version = ""

    def _send(self, status: int, obj: dict) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/ping":
            self._send(200, {"status": "Healthy"})
        else:
            self._send(404, {"error": "not_found"})

    def _body(self):
        """The body (Content-Length or chunked). None if empty, above MAX_BODY or a broken chunk"""
        try:
            if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
                data = b""
                while True:
                    # A chunk size has hex digits only ("-1" would read(-1) until the connection closes, past the limit)
                    m = re.fullmatch(rb"[0-9A-Fa-f]{1,8}", self.rfile.readline(64).split(b";")[0].strip())
                    if not m:
                        return None
                    if not (size := int(m.group(), 16)):
                        break
                    if len(data) + size > MAX_BODY:
                        return None
                    data += self.rfile.read(size)
                    self.rfile.readline(8)
                while self.rfile.readline(1024) not in (b"\r\n", b"\n", b""):  # trailer
                    pass
                return data or None
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return None
        return self.rfile.read(n) if 0 < n <= MAX_BODY else None

    def do_POST(self):
        if self.path != "/invocations":
            self._send(404, {"error": "not_found"})
            return
        body = self._body()
        if body is None:
            self._send(200, {"error": "bad_request", "message": f"the body must be 1-{MAX_BODY} bytes"})
            return
        self._send(200, self.server.app.invoke(body))

    def log_message(self, *args):  # no default access log (path and source); App.invoke logs one line per call
        pass


def serve(app: App, host: str, port: int) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.app = app
    return srv


def main(argv=None, env=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args(argv)
    env = os.environ if env is None else env
    import boto3

    t0 = time.time()
    try:
        load_model(env, boto3.client("s3", region_name=env["MODEL_REGION"]))
    except (LoadError, KeyError) as e:
        log(event="load_failed", error=f"{type(e).__name__}: {e}")
        return 2
    log(event="loaded", load_s=round(time.time() - t0, 1))

    import vector_index

    def vectors():
        return vector_index.client(env["VECTOR_REGION"])

    srv = serve(App(env, vectors, cosmos_embed.embed_text), a.host, a.port)
    log(event="listening", port=a.port)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
