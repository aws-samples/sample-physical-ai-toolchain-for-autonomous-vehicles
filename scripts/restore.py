"""`pai data restore DRIVE`: RestoreObject on each payload object of a drive from MIN_BYTES up (bin/data_restore.py).
Unread payload objects move to the Intelligent-Tiering archive tiers, where a read fails with InvalidObjectState.
boto3 only in Store, and the clients are injected, so that a test runs it offline."""

from __future__ import annotations

import importlib.util
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import unquote

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RC = _load("_pai_run_catalog", os.path.join(HERE, "run_catalog.py"))
L = RC.L

LOG_GROUP = "/aws/events/pai-auto/restore"
MIN_BYTES = L.READABLE_MAX_BYTES  # a smaller object never leaves Frequent Access
MAX_OBJECTS = 50_000  # direct calls above this are slow and billed per request: S3 Batch Operations
MAX_PAGES = 200  # pages of log events read (10,000 events each)
DAYS_MAX = 30
MAX_ERRORS = 5  # stop calling RestoreObject after this many refused calls
TIERS = tuple(p.rstrip("/") for p in L.ARCHIVE_PREFIXES)


class Failed(RC.CatalogError):
    """RestoreObject refused for a reason other than the two that are normal."""


class Store(RC.Boto3Store):
    """run_catalog.py's Boto3Store with what a restore lists and calls."""

    def objects(self, prefix: str):
        """(key, size) of every current object under prefix."""
        kw = {"Bucket": self.bucket, "Prefix": prefix}
        while True:
            r, _ = self._call("list_objects_v2", **kw)
            for o in r.get("Contents") or ():
                yield o["Key"], int(o.get("Size") or 0)
            if not r.get("IsTruncated"):
                return
            kw["ContinuationToken"] = r["NextContinuationToken"]

    def restore(self, key: str, days: int) -> str:
        """ "started", "in_progress" or "active" (the object is in an active tier: nothing to restore)."""
        client = self._client()
        # Unchecked on a real archived object: S3 restores an Intelligent-Tiering archive tier to Frequent Access with
        # no expiry, and the API page does not say if Days applies (docs/organisation-rollout.md)
        try:
            client.restore_object(
                Bucket=self.bucket, Key=key, RestoreRequest={"Days": days, "GlacierJobParameters": {"Tier": "Standard"}}
            )
            return "started"
        except Exception as e:  # noqa: BLE001  botocore's ClientError, read by its code
            resp = getattr(e, "response", None)
            code = str((resp or {}).get("Error", {}).get("Code") or "") if isinstance(resp, dict) else ""
            if code == "RestoreAlreadyInProgress":
                return "in_progress"
            if code == "InvalidObjectState":
                return "active"
            raise Failed(f"{key}: {code or type(e).__name__}: {str(e)[:200]}") from e


def events_client(region: str):
    import boto3

    return boto3.client("logs", **({"region_name": region} if region else {}))


class Restore:
    """The restore of one drive. restricted and lake are stores; logs is a CloudWatch Logs client."""

    def __init__(self, drive_id: str, restricted, lake, logs, *, say=print):
        self.drive_id, self.restricted, self.lake, self.logs, self.say = drive_id, restricted, lake, logs, say

    def source(self) -> str:
        got = self.lake.get(L.drive_key(self.drive_id))
        rec = None if got is None else RC._loads(got[0], L.drive_key(self.drive_id))
        if rec is None or rec.get("drive_id") != self.drive_id:
            raise RC.Refused(f"{self.drive_id}: no drive record {L.drive_key(self.drive_id)}")
        if rec.get("status") != "active":
            raise RC.Refused(f"{self.drive_id}: the drive is {rec.get('status')}; there is nothing to restore")
        src = rec.get("source")
        if not isinstance(src, str) or not L.SOURCE_RE.fullmatch(src):
            raise RC.Refused(f"{self.drive_id}: the drive record names no valid source")
        return src

    def listing(self, source: str) -> dict:
        """{"keys": [(key, size)], "small": the count under MIN_BYTES, "bytes"}. Refused above MAX_OBJECTS."""
        keys, small, size = [], 0, 0
        for tier in TIERS:
            for key, n in self.restricted.objects(L.drive_prefix(tier, source, self.drive_id)):
                if n < MIN_BYTES:
                    small += 1
                    continue
                keys.append((key, n))
                size += n
                if len(keys) > MAX_OBJECTS:
                    raise RC.Refused(
                        f"{self.drive_id}: more than {MAX_OBJECTS} payload objects. Restore them with S3 "
                        'Batch Operations (docs/organisation-rollout.md "Restoring a very large drive")'
                    )
        return {"keys": keys, "small": small, "bytes": size}

    def back(self, source: str) -> tuple:
        """(the keys that a restore event of LOG_GROUP names, a note)."""
        seen, note = set(), ""
        for tier in TIERS:
            prefix = L.drive_prefix(tier, source, self.drive_id)
            kw = {"logGroupName": LOG_GROUP, "filterPattern": '{ $.detail.object.key = "%s*" }' % prefix}
            for _ in range(MAX_PAGES):
                try:
                    r = self.logs.filter_log_events(**kw)
                except Exception as e:  # noqa: BLE001
                    code = (
                        getattr(e, "response", {}).get("Error", {}).get("Code", "")
                        if isinstance(getattr(e, "response", None), dict)
                        else ""
                    )
                    if code == "ResourceNotFoundException":
                        return (
                            seen,
                            f"no log group {LOG_GROUP}: deploy PhysicalAiAutoIngest to see which objects are back",
                        )
                    raise
                for ev in r.get("events") or ():
                    try:
                        key = unquote(json.loads(ev["message"])["detail"]["object"]["key"])
                    except (ValueError, KeyError, TypeError):
                        continue
                    if key.startswith(prefix):
                        seen.add(key)
                if not r.get("nextToken"):
                    break
                kw["nextToken"] = r["nextToken"]
        return seen, note

    def plan(self) -> dict:
        source = self.source()
        got = self.listing(source)
        seen, note = self.back(source)
        names = {k for k, _ in got["keys"]}
        return {
            "drive_id": self.drive_id,
            "source": source,
            "objects": len(names),
            "small": got["small"],
            "bytes": got["bytes"],
            "back": len(names & seen),
            "note": note,
            "keys": sorted(names),
        }

    @staticmethod
    def plan_lines(p: dict, days: int) -> list:
        out = [
            f"drive {p['drive_id']}  source={p['source']}",
            f"{p['objects']} payload objects of {MIN_BYTES // 1024} KB or more in raw/, extracted/ and ncore/ "
            f"({p['bytes'] / 2**30:.2f} GiB); {p['small']} smaller ones never archive",
            f"restore events of the log group {LOG_GROUP}: {p['back']} of {p['objects']} objects are back"
            + (f" ({p['note']})" if p["note"] else ""),
            f"would call RestoreObject (Tier Standard, {days} days) on each object; one that is in an active tier or "
            "on its way is counted, not an error",
            "retrieval takes 3 to 5 hours from Archive Access and 12 hours from Deep Archive Access, and is billed "
            "per GB and per request; run the plan again later to see which objects are back",
        ]
        return out

    def run(self, days: int) -> dict:
        """RestoreObject on every object of the plan: the counts of "started", "in_progress" and "active"."""
        p = self.plan()
        for line in self.plan_lines(p, days):
            self.say(line)
        counts = {"started": 0, "in_progress": 0, "active": 0}
        errors: list = []
        lock = threading.Lock()

        def one(key):
            if len(errors) >= MAX_ERRORS:
                return
            try:
                got = self.restricted.restore(key, days)
                with lock:
                    counts[got] += 1
            except Failed as e:
                with lock:
                    errors.append(e)

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(one, p["keys"]))
        if errors:
            raise Failed(
                f"{len(errors)} RestoreObject call(s) refused, the first: {errors[0]} (counts so far: "
                f"{counts}); the same command can run again"
            )
        return counts
