"""The artifacts bucket and the data lake as the UI and the read commands read them. Read-only. Every value is kept in
a Ttl in memory, and what no longer changes also on pai ui's disk (lib/diskcache.py)."""

from __future__ import annotations

import concurrent.futures
import contextlib
import contextvars
import datetime as dt
import io
import json
import math
import re
import threading
import time

from pipeline_cli.core import aws as core_aws, contract as core_contract, mask, prefixes
from pipeline_cli.core.errors import BadKey, Forbidden, NotDeployed, NotFound


# HeadObject of a missing key: 404, or 403 without s3:ListBucket
HEAD_MISSING = ("NoSuchKey", "404", "NotFound", "403", "AccessDenied")


def iso(v) -> str | None:
    """A time as YYYY-MM-DDTHH:MM:SSZ (UTC): a datetime (naive is UTC) or Batch's epoch milliseconds."""
    if v is None:
        return None
    if isinstance(v, dt.datetime):
        if v.tzinfo is None:
            v = v.replace(tzinfo=dt.timezone.utc)
        return v.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if isinstance(v, (int, float)):
        return dt.datetime.fromtimestamp(v / 1000, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return str(v)


def version(o: dict) -> str | None:
    """A listed object's version: LastModified and ETag (two writes in one second share a LastModified). A listing kept
    from before the ETag has LastModified alone."""
    return f"{o['modified']} {o['etag']}" if o.get("etag") and o.get("modified") else o.get("modified")


def console(region: str, path: str) -> str:
    return f"https://{region}.console.aws.amazon.com/{path}"


# Kept for the life of the process, within the Ttl's entry limit
KEEP = math.inf
# The TTL of what changes only when a command or a job writes it (the Flywheel band while nothing runs, pins.env).
# Refresh drops it
RARE_TTL = 600
# Seconds that a read waits for another thread's read of the same key
WAIT_S = 60
# Background reads at once (one UI refresh reads about 200 keys)
BG_READS = 16
# After a throttled read: no background read, and a kept value past its TTL answers. A key with nothing kept is still
# read
BACKOFF_S = 60
# fresh_reads(): no value past its TTL and no disk (a start, plan or check acts on what AWS says now)
_FRESH = contextvars.ContextVar("pai_fresh_reads", default=False)
# count_stale(): the keys that a value past its TTL answered
_SERVED = contextvars.ContextVar("pai_served_stale", default=None)
_SHARED = contextvars.ContextVar("pai_shared_reads", default=0.0)
_CURRENT = contextvars.ContextVar("pai_current_reads", default=None)
# A contract value changes only with a deploy. A missing one is read again sooner, so a new deploy shows soon
CONTRACT_TTL = 3600
CONTRACT_MISSING_TTL = 300
# Never the restricted bucket on disk: its run folders hold originals with people and plates in them
DISK_BUCKETS = ("gpu", "lake")
# How long a disk value that can still go away (an erasure, a lifecycle expiry) answers as current
DISK_RECHECK_S = 86400


def _contract_ttl(value) -> float:
    """The TTL of one contract value or a set of them."""
    found = all(value.values()) if isinstance(value, dict) else value is not None
    return CONTRACT_TTL if found else CONTRACT_MISSING_TTL


@contextlib.contextmanager
def shared_reads(age: float):
    """Reads in this block take a kept value up to age seconds old as current, so every tab's redraw shares one read of
    each key."""
    token = _SHARED.set(age)
    try:
        yield
    finally:
        _SHARED.reset(token)


@contextlib.contextmanager
def fresh_reads():
    """Reads in this block (and in the CtxPool tasks it submits) wait for AWS when a kept value is past its TTL."""
    token = _FRESH.set(True)
    try:
        yield
    finally:
        _FRESH.reset(token)


@contextlib.contextmanager
def current_reads():
    """As fresh_reads(), but the disk still answers: a value kept RARE_TTL is not built from values as old as itself.
    Yields {Ttl: the keys read} for Ttl.expire_changing(keys) after a write."""
    read: dict = {}
    token = _CURRENT.set(read)
    try:
        yield read
    finally:
        _CURRENT.reset(token)


def fresh() -> bool:
    """Whether the reads here are inside fresh_reads()."""
    return _FRESH.get()


class Served(set):
    """count_stale()'s keys. read_at: time.monotonic() of the oldest value's read."""

    read_at = math.inf

    def age(self) -> float:
        """Seconds since the oldest stale value's read, 0 when none answered."""
        return max(0.0, time.monotonic() - self.read_at) if self.read_at < math.inf else 0.0


@contextlib.contextmanager
def count_stale():
    """Collect the keys that a value past its TTL answered in this block (the UI's X-Pai-Refreshing). A nested block
    passes them to the outer one."""
    served = Served()
    outer = _SERVED.get()
    token = _SERVED.set(served)
    try:
        yield served
    finally:
        _SERVED.reset(token)
        if outer is not None:
            outer.update(served)
            outer.read_at = min(outer.read_at, served.read_at)


_IN_POOL: contextvars.ContextVar = contextvars.ContextVar("pai_in_pool", default=None)


class CtxPool(concurrent.futures.ThreadPoolExecutor):
    """A thread pool whose tasks run in a copy of the submitter's context, so fresh_reads() and count_stale() reach
    them. A map() from its own task runs inline: a task that waits on its own pool deadlocks once such tasks fill it."""

    def submit(self, fn, /, *args, **kwargs):
        return super().submit(contextvars.copy_context().run, self._task, fn, *args, **kwargs)

    def _task(self, fn, /, *args, **kwargs):
        _IN_POOL.set(self)  # in the task's own copy of the context only
        return fn(*args, **kwargs)

    def map(self, fn, *iterables, **kwargs):
        if _IN_POOL.get() is self:
            return map(fn, *iterables)
        return super().map(fn, *iterables, **kwargs)


class Ttl:
    """A TTL cache shared by threads. An exception is never kept. stale: past its TTL, a kept value answers for stale
    seconds more while a background read replaces it. A failed read drops that value, so the next read shows the
    failure. A throttled read keeps it and backs off. disk (pai ui only): a value from it keeps its age and TTL."""

    def __init__(self, limit: int = 20000, stale: float = 0, disk=None):
        self.disk = disk
        # key -> (time.monotonic() when read, value, TTL, whether it came from the disk)
        self._d: dict = {}
        self._lock = threading.Lock()
        self._limit = limit
        self._stale = stale
        self._reading: dict = {}  # key -> the Event of the read in flight
        self._gen = 0  # clear() starts a new one: a background read that began before it keeps nothing
        self._calm_at = -math.inf  # time.monotonic() when the back-off ends
        self._bg = (
            concurrent.futures.ThreadPoolExecutor(max_workers=BG_READS, thread_name_prefix="ttl") if stale else None
        )

    def get(self, key, ttl: float, fn, *, stale: bool = True, disk=None):
        """The kept value, else fn()'s, kept ttl seconds (or ttl(value)). A read waits for another thread's read of the
        key. stale=False: never a value past its TTL. disk(value): False (memory only), True (on disk with its TTL) or
        the seconds that the disk copy answers as current."""
        fresh, current = _FRESH.get(), _CURRENT.get()
        if current is not None:
            current.setdefault(self, set()).add(key)
        if disk is not None and self.disk is not None and not fresh:
            self._load(key)
        now = time.monotonic()
        late_ok = stale and self._stale and not fresh and current is None
        with self._lock:
            hit = self._d.get(key)
            if hit and fresh and hit[3]:  # a fresh read never takes a disk value
                hit = None
            if hit and (now - hit[0] < hit[2] or (late_ok and now - hit[0] < _SHARED.get())):
                return hit[1]
            gen = self._gen
            other = self._reading.get(key)
            if hit and late_ok and now - hit[0] < hit[2] + self._stale:
                if now < self._calm_at:  # AWS throttles: answer and read nothing
                    return hit[1]
                if other is None:
                    ev = self._reading[key] = threading.Event()
                    self._bg.submit(self._refresh, key, ttl, fn, gen, ev, disk)
                served = _SERVED.get()
                if served is not None:
                    served.add(key)
                    served.read_at = min(served.read_at, hit[0])
                return hit[1]
            if other is None:
                mine = self._reading[key] = threading.Event()
        if other is not None:
            other.wait(WAIT_S)
            found, val = self.peek(key)
            if found:
                return val
            # The other read was throttled: its error is the answer (no second read)
            if (err := getattr(other, "error", None)) is not None and core_aws.throttled(err):
                raise err
            # The other read failed (nothing kept) or took too long: read it here
            return self._fetch(key, ttl, fn, gen, disk)
        err = None
        try:
            return self._fetch(key, ttl, fn, gen, disk)
        except Exception as e:
            err = e
            raise
        finally:
            self._done(key, mine, err)

    def note_throttle(self) -> None:
        """AWS throttled a read: back off for BACKOFF_S from now."""
        with self._lock:
            self._calm_at = time.monotonic() + BACKOFF_S

    def backoff(self) -> float:
        return max(0.0, self._calm_at - time.monotonic())

    def _fetch(self, key, ttl, fn, gen: int, disk=None):
        now = time.monotonic()
        try:
            val = fn()
        except Exception as e:
            if core_aws.throttled(e):
                self.note_throttle()  # the kept value stays: it answers until a read gets through
            else:
                self._forget(key, gen)
            raise
        t = ttl(val) if callable(ttl) else ttl
        with self._lock:
            current = gen == self._gen
            if current:
                self._keep(key, (now, val, t, False))
        if current and disk is not None and self.disk is not None:
            keep = disk(val)
            if keep:
                try:
                    self.disk.put(key, val, t if keep is True else keep)
                except Exception:  # noqa: BLE001  the disk is an addition: memory keeps the value
                    pass
        return val

    def _load(self, key) -> None:
        """Load key's disk value into memory at its age, with its TTL."""
        with self._lock:
            if key in self._d:
                return
            gen = self._gen
        try:
            got = self.disk.get(key)
        except Exception:  # noqa: BLE001  an unreadable disk is a miss
            got = None
        if got is None:
            return
        val, age, t = got
        with self._lock:
            if gen == self._gen and key not in self._d:
                self._d[key] = (time.monotonic() - age, val, t, True)

    def recall(self, key) -> tuple[bool, object]:
        """peek(), with the disk when memory has nothing (not inside fresh_reads())."""
        if self.disk is not None and not _FRESH.get():
            self._load(key)
        return self.peek(key)

    def remember(self, key, ttl: float, val) -> None:
        """put(), and on the disk too."""
        self.put(key, ttl, val)
        if self.disk is not None:
            try:
                self.disk.put(key, val, ttl)
            except Exception:  # noqa: BLE001  the disk is an addition: memory keeps the value
                pass

    def forget(self, key) -> None:
        """drop(), and from the disk too."""
        self.drop(key)
        if self.disk is not None:
            self.disk.delete(key)

    def _forget(self, key, gen: int) -> None:
        """A read failed: drop the value past its TTL that it would have replaced, also from the disk."""
        with self._lock:
            hit = self._d.get(key)
            gone = gen == self._gen and hit and time.monotonic() - hit[0] >= hit[2]
            if gone:
                del self._d[key]
        if gone and self.disk is not None:
            self.disk.delete(key)

    def _refresh(self, key, ttl, fn, gen: int, ev: threading.Event, disk=None) -> None:
        err = None
        try:
            if not self.backoff():  # queued before AWS throttled: no read until the back-off ends
                self._fetch(key, ttl, fn, gen, disk)
        except Exception as e:  # noqa: BLE001  never kept (_fetch dropped or kept the old value); the waiters get it
            err = e
        finally:
            self._done(key, ev, err)

    def _done(self, key, ev: threading.Event, err: Exception | None = None) -> None:
        """The read of key ended (err: for the reads that waited for it)."""
        with self._lock:
            if self._reading.get(key) is ev:
                del self._reading[key]
        ev.error = err
        ev.set()

    def peek(self, key) -> tuple[bool, object]:
        """(True, value) while it is kept, else (False, None). It never reads, and inside fresh_reads() it skips a disk
        value."""
        now = time.monotonic()
        with self._lock:
            hit = self._d.get(key)
            if hit and hit[3] and _FRESH.get():
                return False, None
            return (True, hit[1]) if hit and now - hit[0] < hit[2] else (False, None)

    def last(self, key):
        """The kept value of key whatever its age, else None. It never reads AWS."""
        if self.disk is not None and not _FRESH.get():
            self._load(key)
        with self._lock:
            hit = self._d.get(key)
        return None if not hit or (hit[3] and _FRESH.get()) else hit[1]

    def put(self, key, ttl: float, val) -> None:
        with self._lock:
            self._keep(key, (time.monotonic(), val, ttl, False))

    def _keep(self, key, hit: tuple) -> None:
        """Keep hit under key (self._lock held). At the limit the oldest half goes."""
        if key not in self._d and len(self._d) >= self._limit:
            for k in sorted(self._d, key=lambda k: self._d[k][0])[: self._limit // 2]:
                del self._d[k]
        self._d[key] = hit

    def expire(self, key, age: float, *, wait: bool = False) -> None:
        """A kept value older than age seconds is past its TTL now. wait: drop it, so the next get waits for AWS (not
        while AWS throttles)."""
        now = time.monotonic()
        with self._lock:
            hit = self._d.get(key)
            if not hit or now - hit[0] < age:
                return
            if wait and now >= self._calm_at:
                del self._d[key]
            elif hit[2] > age:
                self._d[key] = (hit[0], hit[1], age, hit[3])

    def expire_changing(self, keys=None) -> int:
        """Refresh: drop every value that can change (not KEEP, not from the disk), also in a kept value's own Ttl.
        While AWS throttles, such a value only passes its TTL. keys: only these (current_reads). Returns the count."""
        now, n, inner = time.monotonic(), 0, []
        with self._lock:
            calm = now >= self._calm_at
            for k in list(self._d) if keys is None else [k for k in keys if k in self._d]:
                v = self._d[k]
                own = getattr(v[1], "cache", None)
                if keys is None and isinstance(own, Ttl) and own is not self:
                    inner.append(own)
                if v[2] == KEEP or v[3]:
                    continue
                n += 1
                if calm:
                    del self._d[k]
                else:
                    self._d[k] = (v[0], v[1], 0, v[3])
        return n + sum(t.expire_changing() for t in inner)

    def clear(self, disk: bool = False) -> None:
        """Drop every value in memory, and with disk (Refresh everything) the disk too."""
        with self._lock:
            self._d.clear()
            self._gen += 1
        if disk and self.disk is not None:
            self.disk.clear()

    def drop(self, key) -> None:
        with self._lock:
            self._d.pop(key, None)


class Store:
    """The bucket reads of the Reader (self.aws: core.aws.Aws, self.cache: Ttl)."""

    def contract(self, component: str, key: str, where: str = "gpu") -> str | None:
        """A contract value (None while not published), by name with GetParameter."""
        return self.cache.get(
            ("ssm", where, core_contract.name(component, key)),
            _contract_ttl,
            lambda: core_contract.find(self.aws, component, key, where),
        )

    def contracts(self, component: str, keys: tuple[str, ...], where: str = "gpu") -> dict[str, str | None]:
        """Several contract values of one component, with GetParameters. Each is kept for contract() too."""

        def fetch():
            got = core_contract.find_all(self.aws, component, list(keys), where)
            for k, value in got.items():
                self.cache.put(("ssm", where, core_contract.name(component, k)), _contract_ttl(value), value)
            return got

        got = self.cache.get(("ssm-set", where, component, tuple(keys)), _contract_ttl, fetch)
        return {k: got.get(k) for k in keys}

    def bucket(self, where: str) -> str | None:
        return self.contract(*prefixes.BUCKETS[where], where=where)

    def bucket_or_404(self, where: str) -> str:
        b = self.bucket(where)
        if not b:
            # The stack name comes first: the UI's setup row and stage strip show the word before " not deployed"
            if where == "gpu":
                raise NotDeployed("PhysicalAiAutoBase", self.aws.region)
            name = (
                "the restricted bucket (SSM /pai-auto/datalake/restricted-bucket)"
                if where == "restricted"
                else "the data lake bucket (SSM /pai-auto/datalake/bucket)"
            )
            raise NotDeployed(
                "PhysicalAiAutoDataLake", self.aws.src_region, f": {name} could not be read, or AWS was not reached"
            )
        return b

    @staticmethod
    def check_key(where: str, key: str) -> None:
        prefixes.check_key(where, key)

    def bucket_names(self) -> dict[str, str]:
        """Bucket name → its alias (gpu, lake), for the buckets that are deployed and readable."""
        out = {}
        for where in prefixes.BUCKETS:
            try:
                b = self.bucket(where)
            except Exception:  # noqa: BLE001
                b = None
            if b:
                out[b] = where
        return out

    def list_prefix(
        self,
        where: str,
        prefix: str,
        *,
        delimiter: bool = True,
        limit: int = prefixes.MAX_LIST,
        ttl: float = 15,
        keep: tuple | None = None,
        disk: float | None = None,
        recheck: float | None = None,
        wait: bool = False,
    ) -> dict:
        """ListObjectsV2 up to limit entries, without the hidden prefixes. keep: an ended run's fingerprint, under which
        the listing is kept for good (a relaunch is a new one). disk: seconds on disk as current. recheck: a kept
        listing older than that is read again."""
        bucket = self.bucket_or_404(where)

        def fetch():
            s3 = self.aws.client("s3", where)
            out = {"prefixes": [], "objects": [], "truncated": False}
            kw = {"Bucket": bucket, "Prefix": prefix, "MaxKeys": 1000}
            if delimiter:
                kw["Delimiter"] = "/"
            while True:
                r = s3.list_objects_v2(**kw)
                out["prefixes"] += [p["Prefix"] for p in r.get("CommonPrefixes", [])]
                out["objects"] += [
                    {
                        "key": o["Key"],
                        "size": o.get("Size", 0),
                        "modified": iso(o.get("LastModified")),
                        "kind": prefixes.kind_of(o["Key"]),
                        # for version(): LastModified has whole seconds only
                        **({"etag": str(o["ETag"]).strip('"')} if o.get("ETag") else {}),
                    }
                    for o in r.get("Contents", [])
                ]
                if len(out["prefixes"]) + len(out["objects"]) >= limit:
                    out["truncated"] = bool(r.get("IsTruncated"))
                    break
                if not r.get("IsTruncated"):
                    break
                kw["ContinuationToken"] = r["NextContinuationToken"]
            out["prefixes"] = [p for p in out["prefixes"] if not prefixes.hidden(where, p)]
            out["objects"] = [o for o in out["objects"] if not prefixes.hidden(where, o["key"])]
            return out

        rule = (lambda v: disk) if disk and where in DISK_BUCKETS else None
        key = ("list", where, prefix, delimiter, limit, keep)
        if recheck is not None:
            self.cache.expire(key, recheck, wait=wait)
        return self.cache.get(key, KEEP if keep else ttl, fetch, disk=rule)

    def has_folder(self, where: str, prefix: str) -> bool:
        """Whether anything is under prefix. A failed read counts as nothing."""
        try:
            ls = self.list_prefix(where, prefix, limit=1)
        except Exception:  # noqa: BLE001
            return False
        return bool(ls["prefixes"] or ls["objects"])

    def read_json(self, where: str, key: str, max_bytes: int | None = None):
        """A small JSON document, one Range read, not kept. None without an object, {"_unreadable": True} when it is too
        large, empty or not JSON."""
        max_bytes = prefixes.TEXT_MAX if max_bytes is None else max_bytes
        bucket = self.bucket_or_404(where)
        try:
            body = (
                self.aws.client("s3", where)
                .get_object(Bucket=bucket, Key=key, Range=f"bytes=0-{max_bytes}")["Body"]
                .read(max_bytes + 1)
            )
        except Exception as e:  # noqa: BLE001
            if core_aws.code(e) in ("NoSuchKey", "404", "NotFound"):
                return None
            if core_aws.code(e) != "InvalidRange":  # an empty object
                raise
            body = b""
        if len(body) > max_bytes:
            return {"_unreadable": True}
        try:
            return json.loads(body)
        except ValueError:
            return {"_unreadable": True}

    def get_json(
        self, where: str, key: str, ttl=600, missing_ttl: float = 20, *, disk=None, recheck: float | None = None
    ) -> dict | None:
        """read_json, kept ttl seconds, a missing object missing_ttl. A succeeded run.json is kept for good
        (runs.run_done). disk: the Ttl.get rule, never for the restricted bucket."""

        def keep(v):
            if v is None:
                return missing_ttl
            if key.endswith("/run.json") and isinstance(v, dict) and v.get("status") == "SUCCEEDED":
                return KEEP
            return ttl(v) if callable(ttl) else ttl

        rule = (
            (lambda v: isinstance(v, dict) and not v.get("_unreadable") and disk(v))
            if disk is not None and where in DISK_BUCKETS
            else None
        )
        if recheck is not None:
            self.cache.expire(("json", where, key), recheck)
        return self.cache.get(("json", where, key), keep, lambda: self.read_json(where, key), disk=rule)

    def json_at(self, where: str, key: str, version, max_bytes: int | None = None):
        """read_json at one version, kept in memory for good (a new write is a new version). Never on disk:
        PhysicalAI-AV records and captions stay in memory only (R-CONF)."""
        if not version:
            return self.read_json(where, key, max_bytes)
        return self.cache.get(
            ("json@", where, key, version, max_bytes), KEEP, lambda: self.read_json(where, key, max_bytes)
        )

    def json_object(self, where: str, key: str) -> dict:
        """One JSON object for a read command, after check_key."""
        self.check_key(where, key)
        doc = self.read_json(where, key)
        if doc is None:
            raise NotFound(f"no s3://{self.bucket_or_404(where)}/{key}")
        if not isinstance(doc, dict) or doc.get("_unreadable"):
            raise BadKey(f"{key}: not a JSON object, or larger than {prefixes.TEXT_MAX} bytes")
        return doc

    def head(self, where: str, key: str, ttl=20, recheck: float | None = None) -> dict | None:
        """head_now, kept ttl seconds."""
        self.bucket_or_404(where)
        if recheck is not None:
            self.cache.expire(("head", where, key), recheck)
        return self.cache.get(("head", where, key), ttl, lambda: self.head_now(where, key))

    def head_now(self, where: str, key: str) -> dict | None:
        """{size, modified} of an object, None when missing or not readable. One HeadObject, not kept."""
        try:
            r = self.aws.client("s3", where).head_object(Bucket=self.bucket_or_404(where), Key=key)
        except Exception as e:  # noqa: BLE001
            if core_aws.code(e) in HEAD_MISSING:
                return None
            raise
        return {"size": r.get("ContentLength"), "modified": iso(r.get("LastModified"))}

    def check_stream(self, where: str, key: str) -> None:
        """open_object's checks, also before an answer from memory: an allowed video or image key."""
        self.check_key(where, key)
        if prefixes.kind_of(key) not in ("video", "image"):
            raise Forbidden("only video and image objects stream; text and HTML use /api/text and /api/html")

    def open_object(self, where: str, key: str, byte_range: str | None, if_match: str | None = None):
        """GetObject of a video or image with the caller's Range (the UI streams its Body). if_match: an ETag."""
        self.check_stream(where, key)
        kw = {"Bucket": self.bucket_or_404(where), "Key": key}
        if byte_range:
            if not re.match(r"^bytes=\d*-\d*$", byte_range) or byte_range == "bytes=-":
                raise BadKey("bad Range")
            kw["Range"] = byte_range
        if if_match:
            kw["IfMatch"] = if_match
        return self.aws.client("s3", where).get_object(**kw)

    def text(self, where: str, key: str, tail: bool) -> dict:
        """The first (or last) TEXT_MAX bytes of a text object, secrets redacted."""
        self.check_key(where, key)
        if prefixes.kind_of(key) not in ("text", "html"):
            raise Forbidden("not a text object")
        bucket = self.bucket_or_404(where)
        n = prefixes.TEXT_MAX
        try:
            r = self.aws.client("s3", where).get_object(
                Bucket=bucket, Key=key, Range=f"bytes=-{n}" if tail else f"bytes=0-{n - 1}"
            )
        except Exception as e:  # noqa: BLE001
            if core_aws.code(e) == "InvalidRange":  # an empty object
                return {"key": key, "size": 0, "truncated": False, "tail": tail, "text": ""}
            raise
        size = int((r.get("ContentRange") or "/0").rsplit("/", 1)[-1] or 0) or r.get("ContentLength", 0)
        body = r["Body"].read(n)
        return {
            "key": key,
            "size": size,
            "truncated": size > len(body),
            "tail": tail,
            "modified": iso(r.get("LastModified")),
            "text": mask.redact(body.decode("utf-8", errors="replace")),
        }


class Ranged(io.RawIOBase):
    """A read-only, seekable S3 object through Range reads, so zipfile reads a USDZ's index and members, never the whole
    scene."""

    def __init__(self, s3, bucket: str, key: str, size: int):
        super().__init__()
        self.s3, self.bucket, self.key, self.size, self.pos = s3, bucket, key, size, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = max(0, (0, self.pos, self.size)[whence] + offset)
        return self.pos

    def readinto(self, b) -> int:
        if self.pos >= self.size or not len(b):
            return 0
        end = min(self.pos + len(b), self.size) - 1
        data = self.s3.get_object(Bucket=self.bucket, Key=self.key, Range=f"bytes={self.pos}-{end}")["Body"].read()
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)
