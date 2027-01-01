"""The Amazon S3 Vectors indexes of Stage 4, which PhysicalAiAutoSearch makes: the embed job writes, the searches read.

A vector's key is its clip key (clip_index.CLIP_KEY) and its metadata are the clip's caption and tags. Needs botocore
1.44.4 or newer (queryTexts, UpdateMetadataConfiguration).
"""

import clip_index

TEXT_KEYS = list(clip_index.TEXT_FIELDS)
# The long texts are not filterable, so they do not count against a vector's filterable metadata. The index fixes them
# when it is made, so a change needs a new index (= stacks/search_stack.py NON_FILTERABLE_KEYS). All other keys are
# filterable, inside the S3 Vectors limits of an ENHANCED index.
NON_FILTERABLE = sorted(TEXT_KEYS)
PUT_CHUNK = 500  # the most vectors per PutVectors or DeleteVectors call
LIST_PAGE = 1000


def client(region: str):
    """A new session's client each time: the search runtime's V2 snapshot credentials expire"""
    import boto3

    return boto3.Session(region_name=region).client("s3vectors")


def ensure_index(v, bucket: str, index: str, dim: int) -> dict:
    """Add the full-text fields that the index lacks (CloudFormation cannot) and return {field: status}. Idempotent.
    A ValueError if the index is not ENHANCED or not of the model's dimension (docs/infra-ownership.md)"""
    idx = v.get_index(vectorBucketName=bucket, indexName=index)["index"]
    if idx.get("indexMode", "ENHANCED") != "ENHANCED":
        raise ValueError(f"{bucket}/{index} is {idx['indexMode']}: full-text search needs an ENHANCED index")
    if idx.get("dimension") != dim:
        raise ValueError(f"{bucket}/{index} has dimension {idx.get('dimension')}, the model gives {dim}")
    have = {
        c["metadataKey"]: c.get("status")
        for c in (idx.get("metadataConfiguration") or {}).get("textSearchConfigurations") or []
    }
    missing = [k for k in TEXT_KEYS if k not in have]
    if missing:
        try:  # one request: S3 Vectors refuses an update while a field is BUILDING
            v.update_metadata_configuration(
                vectorBucketName=bucket,
                indexName=index,
                add={"textSearchConfigurations": [{"metadataKey": k} for k in missing]},
            )
            have.update({k: "BUILDING" for k in missing})
        except v.exceptions.ConflictException:
            print(f"[vectors] the full-text fields {missing} wait for an earlier update: the next embed adds them")
    return have


def metadata(bucket: str, key: str, meta: dict) -> dict:
    """A clip vector's metadata: the non-empty load_metadata values (S3 Vectors has no null) and the key's KEY_FIELDS"""
    m = clip_index.CLIP_KEY.fullmatch(key)
    if not m:
        raise ValueError(f"not a clip key: {key!r}")
    md = {k: val for k, val in (meta or {}).items() if val not in (None, "", [])}
    md.update(clip_s3=f"s3://{bucket}/{key}", drive_prefix=m.group(1))
    md.update(clip_index.key_setup(key))
    return md


def record(bucket: str, key: str, vec, meta: dict) -> dict:
    """One PutVectors record of a clip"""
    return {"key": key, "data": {"float32": [float(x) for x in vec]}, "metadata": metadata(bucket, key, meta)}


def put(v, bucket: str, index: str, records: list) -> int:
    for i in range(0, len(records), PUT_CHUNK):
        v.put_vectors(vectorBucketName=bucket, indexName=index, vectors=records[i : i + PUT_CHUNK])
    return len(records)


def listed(v, bucket: str, index: str, data: bool = False, meta: bool = False):
    """Yield every vector of the index: its key, and its data or metadata when asked.
    Data or metadata also need s3vectors:GetVectors (the ListVectors API reference)"""
    token = None
    while True:
        page = v.list_vectors(
            vectorBucketName=bucket,
            indexName=index,
            maxResults=LIST_PAGE,
            **({"returnData": True} if data else {}),
            **({"returnMetadata": True} if meta else {}),
            **({"nextToken": token} if token else {}),
        )
        yield from page.get("vectors", [])
        token = page.get("nextToken")
        if not token:
            return


def delete(v, bucket: str, index: str, keys: list) -> int:
    for i in range(0, len(keys), PUT_CHUNK):
        v.delete_vectors(vectorBucketName=bucket, indexName=index, keys=keys[i : i + PUT_CHUNK])
    return len(keys)


def prune_stale(v, bucket: str, index: str, keep) -> int:
    """Delete the vectors whose key is not in keep (the listed clip keys) and return their number.
    An empty keep is refused: it would delete every vector"""
    if not keep:
        raise ValueError("no listed clips: prune_stale would delete every vector")
    keep = set(keep)
    return delete(v, bucket, index, [x["key"] for x in listed(v, bucket, index) if x["key"] not in keep])


def drop_changed(v, bucket: str, index: str, docs: dict) -> tuple[set, int]:
    """Delete the vectors of clips written again (another clip_etag than docs'; a missing ETag counts as current).
    Returns (the keys that keep their vector, the number deleted)"""
    have, changed = set(), []
    for x in listed(v, bucket, index, meta=True):
        old, new = (x.get("metadata") or {}).get("clip_etag"), (docs.get(x["key"]) or {}).get("clip_etag")
        if old and new and old != new:
            changed.append(x["key"])
        else:
            have.add(x["key"])
    return have, delete(v, bucket, index, changed)


def sync_metadata(v, bucket: str, vector_bucket: str, index: str, docs: dict) -> dict:
    """Write again each vector whose metadata differ from docs, with its stored data (S3 Vectors has no partial update).
    So a removed caption leaves the index too. It keeps the embedded object's clip_etag and writes per full chunk, so a
    sync that stops keeps what it wrote"""
    changed, updated, same, seen = [], 0, 0, set()
    for x in listed(v, vector_bucket, index, data=True, meta=True):
        key = x["key"]
        if not clip_index.CLIP_KEY.fullmatch(key):
            continue
        seen.add(key)
        etag = (x.get("metadata") or {}).get("clip_etag")
        want = metadata(bucket, key, {**docs.get(key, {}), **({"clip_etag": etag} if etag else {})})
        if (x.get("metadata") or {}) == want:
            same += 1
        else:
            changed.append({"key": key, "data": x["data"], "metadata": want})
        if len(changed) >= PUT_CHUNK:
            updated += put(v, vector_bucket, index, changed)
            changed = []
    updated += put(v, vector_bucket, index, changed)
    return {"updated": updated, "unchanged": same, "not_embedded": len(set(docs) - seen), "failed": 0}


def example_vector(v, bucket: str, index: str, key: str):
    """The example's vector in the index (the embed job's, of the pinned model), else None"""
    got = v.get_vectors(vectorBucketName=bucket, indexName=index, keys=[key], returnData=True).get("vectors") or []
    return ((got[0].get("data") or {}).get("float32") if got else None) or None


def example_filter(bucket: str, key: str, same_drive: bool = False) -> dict:
    """Leave out the example and, unless same_drive, its drive: neighbours there are the same scene seconds apart"""
    own = {"clip_s3": {"$ne": f"s3://{bucket}/{key}"}}
    if same_drive:
        return own
    clip_index.example_drive(key)
    return both(own, {"drive_prefix": {"$ne": clip_index.EXAMPLE_KEY.fullmatch(key).group(1)}})


def both(*filters):
    """The given filters joined with $and (None if none)"""
    fs = [f for f in filters if f]
    return None if not fs else fs[0] if len(fs) == 1 else {"$and": fs}


def _query(v, bucket: str, index: str, k: int, req: dict) -> list:
    """QueryVectors over its pages, up to k vectors"""
    out, token = [], None
    while len(out) < k:
        page = v.query_vectors(
            vectorBucketName=bucket,
            indexName=index,
            topK=k,
            returnMetadata=True,
            **req,
            **({"nextToken": token} if token else {}),
        )
        out += page.get("vectors", [])
        token = page.get("nextToken")
        if not token:
            break
    return out[:k]


def _hit(x: dict, score: float | None) -> dict:
    md = x.get("metadata") or {}
    hit = {**{f: md[f] for f in clip_index.HIT_FIELDS if f in md}, "id": x["key"], "score": score}
    hit["clip_prefix"] = x["key"].rsplit("/", 1)[0]  # from the key: no metadata key holds it
    if isinstance(hit.get("rig"), list):  # [revision, rig ID]: a hit shows the revision
        hit["rig"] = hit["rig"][0] if hit["rig"] else None
    return hit


def vector_search(v, bucket: str, index: str, vec, k: int, flt=None) -> list:
    """The k nearest vectors (cosine) after the filter, as hits; score = 1 - distance"""
    req = {
        "queryVector": {"float32": [float(x) for x in vec]},
        "returnDistance": True,
        **({"filter": flt} if flt else {}),
    }
    return [_hit(x, 1.0 - x.get("distance", 1.0)) for x in _query(v, bucket, index, k, req)]


def keyword_search(v, bucket: str, index: str, text: str, k: int, flt=None) -> list:
    """BM25 on the text fields after the filter; score = the sum of the field scores"""
    req = {
        "queryTexts": [{"metadataKey": f, "text": text} for f in TEXT_KEYS],
        "returnScores": True,
        **({"filter": flt} if flt else {}),
    }
    return [
        _hit(x, sum(s["score"] for s in (x.get("scores") or {}).get("bm25Scores") or []))
        for x in _query(v, bucket, index, k, req)
    ]


def filter_search(v, bucket: str, index: str, flt, k: int) -> tuple[list, int]:
    """(The first k clips in key order that match flt, as hits of score None; the number of all matches).
    It reads the whole index's metadata and filters in code: S3 Vectors has no filter-only query or filtered listing"""
    if not flt:
        raise ValueError("a filter-only search needs a filter")  # never every clip of the index
    best, matched = [], 0
    for x in listed(v, bucket, index, meta=True):
        if clip_index.matches(flt, x.get("metadata") or {}):
            matched += 1
            best.append(x)
            if len(best) > 2 * k:  # bounded memory: the metadata of all matches can be large
                best = sorted(best, key=lambda y: y["key"])[:k]
    return [_hit(x, None) for x in sorted(best, key=lambda y: y["key"])[:k]], matched
