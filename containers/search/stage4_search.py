#!/usr/bin/env python3
"""Stage 4 local CPU comparison: caption kNN clip search with MiniLM, else a stdlib hashing bag-of-words.

The deployed search is Cosmos-Embed1 and an S3 Vectors index (run_embed.sh, query.py) (README.md).
"""

import argparse, json, math, re, sys
from collections import Counter


def load_clips(path):
    d = json.load(open(path))
    clips = d["clips"]
    return d, [{"name": c.get("name"), "caption": c.get("caption", "") or ""} for c in clips]


# The fallback embedder: a stdlib hashing vectorizer.
_DIM = 512


def _tokens(t):
    return re.findall(r"[a-z0-9]+", t.lower())


def _hash_vec(text):
    v = [0.0] * _DIM
    for tok, n in Counter(_tokens(text)).items():
        v[hash(tok) % _DIM] += n
    nrm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / nrm for x in v]


def _cos_list(a, b):
    return sum(x * y for x, y in zip(a, b))


def _minilm_revision() -> str:
    """The pinned MiniLM commit: PIN_MINILM_REVISION, else the checkout's stacks/pins.py"""
    import importlib.util, os, pathlib

    if os.environ.get("PIN_MINILM_REVISION"):
        return os.environ["PIN_MINILM_REVISION"]
    spec = importlib.util.spec_from_file_location(
        "pins", pathlib.Path(__file__).resolve().parents[2] / "stacks" / "pins.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.value("MINILM_REVISION")


def build_embedder():
    try:
        from sentence_transformers import SentenceTransformer

        m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu", revision=_minilm_revision())

        def enc(texts):
            return m.encode(texts, normalize_embeddings=True).tolist()

        return "minilm", enc
    except Exception as e:
        sys.stderr.write(f"[warn] MiniLM unavailable ({e}); using stdlib hashing fallback\n")

        def enc(texts):
            return [_hash_vec(t) for t in texts]

        return "hashing-fallback", enc


def search(query, clip_vecs, clips, enc, k):
    qv = enc([query])[0]
    scored = sorted(
        (
            {"name": c["name"], "score": round(_cos_list(qv, cv), 4), "caption": c["caption"][:140]}
            for c, cv in zip(clips, clip_vecs)
        ),
        key=lambda r: r["score"],
        reverse=True,
    )
    return scored[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captions", required=True)
    ap.add_argument("--query", action="append", default=[])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--json-out")
    a = ap.parse_args()

    meta, clips = load_clips(a.captions)
    backend, enc = build_embedder()
    clip_vecs = enc([c["caption"] for c in clips])

    queries = a.query or [
        "empty open road with no traffic",
        "vehicle moving across the frame",
        "abstract colorful shapes, not a real road",
    ]
    out = {"backend": backend, "source_model": meta.get("model"), "num_clips": len(clips), "results": {}}
    for q in queries:
        hits = search(q, clip_vecs, clips, enc, a.k)
        out["results"][q] = hits
        print(f"\n=== query: {q!r}  [backend={backend}] ===")
        for i, h in enumerate(hits, 1):
            print(f"  {i}. score={h['score']:.4f}  name={h['name']}")
            print(f"     {h['caption']}")
    if a.json_out:
        json.dump(out, open(a.json_out, "w"), indent=2, ensure_ascii=False)
        print(f"\n[wrote] {a.json_out}")


if __name__ == "__main__":
    main()
