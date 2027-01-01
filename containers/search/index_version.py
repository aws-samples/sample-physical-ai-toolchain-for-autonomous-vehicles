"""The names of the Stage 4 search indexes and their embedding contract (standard library only).

A query vector compares only with its own model's vectors, so a pin upgrade gives a new index name: the next stack
deploy makes it and deletes the old one. The stack, bin/lib/search_index.py and the runners load this file by path.
"""

import hashlib
import json
import re

MODEL = "cosmos-embed1"
INDEX_PREFIX = f"clips-{MODEL}-"
LABEL_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,15}")
INDEX_RE = re.compile(re.escape(INDEX_PREFIX) + r"([0-9a-f]{12})(?:-([a-z0-9][a-z0-9-]{0,15}))?")
# Part of the contract: change it with cosmos_embed.py read_frames and embed_video
PREPROCESSING = "8 frames evenly spaced (read_frames), the model's processor, FP32, L2 norm"
LABELS_MAX = 4  # labelled indexes next to the live one, each with its own storage and writes


def contract(model_id: str, revision: str) -> dict:
    """What makes two indexes' vectors comparable: the model, its revision and the preprocessing."""
    return {"model": model_id or "", "revision": revision or "", "preprocessing": PREPROCESSING}


def contract_digest(c: dict) -> str:
    """The SHA-256 of the canonical JSON of a contract (sorted keys, no spaces, UTF-8)."""
    return hashlib.sha256(
        json.dumps(c, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def index_name(model_id: str, revision: str, label: str = "") -> str:
    """clips-cosmos-embed1-<first 12 hex of the contract digest>[-<label>]. ValueError for a label of another form."""
    if label and not LABEL_RE.fullmatch(label):
        raise ValueError(
            f"index version {label[:40]!r}: lower-case letters, digits and -, at most 16 (a letter or digit first)"
        )
    return INDEX_PREFIX + contract_digest(contract(model_id, revision))[:12] + (f"-{label}" if label else "")


def same_contract(name: str, live: str) -> bool:
    """Whether name is of the live index's contract: the live index or a labelled one."""
    a, b = INDEX_RE.fullmatch(name or ""), INDEX_RE.fullmatch(live or "")
    return bool(a and b and a.group(1) == b.group(1))


def labels(values) -> list:
    """The checked labels of [stages.search] index_versions, else ValueError."""
    out = [str(v).strip() for v in values or [] if str(v).strip()]
    bad = [v for v in out if not LABEL_RE.fullmatch(v)]
    if bad:
        raise ValueError(
            f"index_versions: {bad[0][:40]!r} is not a label (lower-case letters, digits and -, at most "
            "16, a letter or digit first)"
        )
    if len(set(out)) != len(out):
        raise ValueError("index_versions: a label is named twice")
    if len(out) > LABELS_MAX:
        raise ValueError(f"index_versions: at most {LABELS_MAX} labels")
    return out


def names(live: str, label_list) -> list:
    """The indexes of a deployment: the live one first, then one per label."""
    return [live, *(f"{live}-{label}" for label in label_list)]
