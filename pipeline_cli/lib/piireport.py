"""`pai data pii-report`: an after-the-fact sample check of the `pai-pii` tag. A run's key must carry the run's pii_out;
a key with no run takes its manifest's class, so only a missing or invalid tag is reported for it. The full table is
the S3 Metadata inventory (docs/design/s3-layout.md)."""

from __future__ import annotations

from pipeline_cli.core import mask, repo
from pipeline_cli.core.errors import BadKey, NotFound
from pipeline_cli.lib.reader import Reader

LIMIT = 2_000  # objects sampled per prefix
LIMIT_MAX = 50_000
SCAN_MAX = 100_000  # keys listed per prefix: a listing has no time order
SHOWN = 50  # findings in the text; --json has all
WHERE = {"datalake": "lake", "artifacts": "gpu"}


def _tags(reader: Reader, where: str, bucket: str, key: str) -> dict | None:
    """{tag: value} of the current version, None (unread) when the call fails."""
    try:
        r = reader.aws.client("s3", where).get_object_tagging(Bucket=bucket, Key=key)
    except Exception:  # noqa: BLE001  one denied or vanished object does not stop the report
        return None
    return {t["Key"]: t["Value"] for t in r.get("TagSet", [])}


def _run_class(reader: Reader, run_id: str) -> str | None:
    """pii_out of the run's write-once register record, None without a readable one."""
    rec = reader.get_json("lake", repo.layout().register_key(run_id))
    if not isinstance(rec, dict) or rec.get("_unreadable"):
        return None
    return rec.get("pii_out")


def _sample(reader: Reader, bucket: str, prefix: str, limit: int) -> tuple[list[str], bool]:
    """The newest `limit` keys under prefix, and whether the listing stopped at SCAN_MAX."""
    ls = reader.list_prefix(WHERE[bucket], prefix, delimiter=False, limit=SCAN_MAX)
    newest = sorted(ls["objects"], key=lambda o: (o["modified"] or "", o["key"]), reverse=True)[:limit]
    return [o["key"] for o in newest], ls["truncated"]


def report(reader: Reader, limit: int = LIMIT) -> dict:
    """One row per bucket and prefix, and the objects that disagree (findings)."""
    if not 1 <= limit <= LIMIT_MAX:
        raise BadKey(f"--limit {limit}: expected 1 to {LIMIT_MAX}")
    layout = repo.layout()
    rows, findings, notes, runs = [], [], [], {}
    for bucket, prefix_list in layout.PII_PREFIXES.items():
        for prefix in prefix_list:
            where = WHERE[bucket]
            row = {
                "bucket": bucket,
                "prefix": prefix,
                "sampled": 0,
                "untagged": 0,
                "invalid": 0,
                "mismatch": 0,
                "unread": 0,
            }
            try:
                name = reader.bucket_or_404(where)
                keys, cut = _sample(reader, bucket, prefix, limit)
            except NotFound as e:  # not deployed in this Region
                rows.append({**row, "error": str(e)})
                notes.append(f"{bucket}: {e}")
                continue
            if cut:
                notes.append(
                    f"{bucket}/{prefix}: listed the first {SCAN_MAX} keys; newer objects past them are not "
                    "in the sample"
                )
            row["sampled"] = len(keys)
            for key, tags in zip(keys, reader.pool.map(lambda k: _tags(reader, where, name, k), keys)):
                parsed = layout.parse_key(bucket, key) or {}
                run_id = parsed.get("run_id")
                tag = None if tags is None else tags.get(layout.PII_TAG)
                if tags is None:
                    state = "unread"
                elif tag is None:
                    state = "untagged"
                elif tag not in layout.PII_CLASSES:
                    state = "invalid"
                else:
                    state = None
                expected = None
                if run_id:
                    if run_id not in runs:
                        runs[run_id] = _run_class(reader, run_id)
                    expected = runs[run_id]
                    if state is None and expected and tag != expected:
                        state = "mismatch"
                if state:
                    row[state] += 1
                    findings.append(
                        {"bucket": bucket, "key": key, "state": state, "tag": tag, "expected": expected, "run": run_id}
                    )
            rows.append(row)
    if any(r["unread"] for r in rows):
        notes.append(
            "unread: the call GetObjectTagging failed for an object (a denied read or an object that went away)"
        )
    notes.append(
        f"a sample: the newest {limit} objects (current versions) of each prefix; the S3 Metadata inventory "
        "has every version"
    )
    return {
        "limit": limit,
        "prefixes": rows,
        "findings": findings,
        "runs": {k: v for k, v in sorted(runs.items())},
        "notes": notes,
    }


def lines(got: dict) -> list[str]:
    """The text of `pai data pii-report`."""
    out = [f"pai-pii of the newest {got['limit']} objects per prefix, against the class of each run's outputs", ""]
    for r in got["prefixes"]:
        out.append(
            f"  {r['bucket']:<9} {r['prefix']:<14} "
            + (
                f"not listed: {r['error']}"
                if "error" in r
                else f"{r['sampled']} sampled, {r['untagged']} untagged, {r['invalid']} invalid, "
                f"{r['mismatch']} mismatched, {r['unread']} unread"
            )
        )
    f = got["findings"]
    if f:
        out += ["", f"objects to look at ({len(f)}" + (f", the first {SHOWN}" if len(f) > SHOWN else "") + "):"]
        for x in f[:SHOWN]:
            want = f", the run's outputs are {x['expected']}" if x["expected"] and x["state"] == "mismatch" else ""
            out.append(f"  {x['state']:<8} {x['bucket']}/{x['key']}  tag={x['tag'] or '-'}{want}")
    else:
        out += ["", "no untagged, invalid or mismatched object in the sample"]
    return [*out, "", *(f"note: {n}" for n in got["notes"])]


def terminal(got: dict) -> str:
    return mask.for_terminal("\n".join(lines(got)))
