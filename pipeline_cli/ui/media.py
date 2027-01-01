"""The videos that /api/object streams: the Range answer (video_part), the kept parts of final runs (Parts), the
read-ahead (Ahead) and the warm of the newest final runs' lead videos (Warm)."""

from __future__ import annotations

import collections
import concurrent.futures
import functools
import os
import re
import threading
import time
from typing import TYPE_CHECKING

from pipeline_cli.core import aws as core_aws, prefixes

if TYPE_CHECKING:
    from pipeline_cli.ui.app import App

# The most bytes of one answer to a video's Range. The browser asks for the next part itself, so a playing video holds
# no connection between parts and the page's reads do not wait (6 connections per host). An answer ends at its part's
# end, so the next Range starts on a part, also after a seek
VIDEO_PART = 2 << 20
_RANGE = re.compile(r"bytes=(\d+)-(\d*)")
_SPAN = re.compile(r"bytes (\d+)-(\d+)/(\d+)")
# MiB for the video parts of final runs; less than one part turns it off. Never on the disk: the parts can be
# PhysicalAI-AV renders. Its half for the read-ahead holds a pair of high bit rate videos whole, so both play at once
VIDEO_CACHE_ENV = "PAI_UI_VIDEO_CACHE_MB"
VIDEO_CACHE_MB = 1024
# The video warm (App.warm_videos): the newest final runs per GPU stage, and the tries of a run that does not read
WARM_RUNS = 3
WARM_TRIES = 3
# The read-ahead (Ahead): up to VIDEO_AHEAD parts ahead of the browser, AHEAD_OPEN reads per video at once in part
# order (one read is slower than a high bit rate plays), AHEAD_READS in all. It goes on while a Range or a poll asked in
# the last AHEAD_IDLE_S; parts not asked for in AHEAD_KEEP_S go. A Range waits at most AHEAD_WAIT_S for its part, then
# reads it. AHEAD_FIRST_S: how long a changing video's first answer end stays after its last poll, so that a page back
# from a hidden tab reads ahead again
VIDEO_AHEAD = 64
AHEAD_OPEN = 4
AHEAD_READS = 12
AHEAD_IDLE_S = 5
AHEAD_KEEP_S = 30
AHEAD_WAIT_S = 10
AHEAD_FIRST_S = 600
# A poll's turn=: first plays on a click; more takes only free room and gives way to first; wait reads nothing
# (parts.js prefetchTurn)
TURNS = ("first", "more", "wait")


def video_cache_mb(environ=None) -> int:
    """PAI_UI_VIDEO_CACHE_MB in MiB; VIDEO_CACHE_MB when unset or not a whole number."""
    v = (os.environ if environ is None else environ).get(VIDEO_CACHE_ENV, "").strip()
    return int(v) if v.isdigit() else VIDEO_CACHE_MB


class Parts:
    """Byte strings by key in memory, at most budget bytes, least recently used out first. Shared by threads."""

    def __init__(self, budget: int):
        self.budget = budget
        self._d: collections.OrderedDict = collections.OrderedDict()
        self._size = 0
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            hit = self._d.get(key)
            if hit is not None:
                self._d.move_to_end(key)
            return hit

    def has(self, key) -> bool:
        """Whether key is kept (its place in the order stays)."""
        with self._lock:
            return key in self._d

    def put(self, key, data: bytes, extra=None) -> None:
        """Keep (data, extra) under key; a value larger than the budget is not kept."""
        if len(data) > self.budget:
            return
        with self._lock:
            old = self._d.pop(key, None)
            self._size -= len(old[0]) if old else 0
            self._d[key] = (data, extra)
            self._size += len(data)
            while self._size > self.budget:
                _, (gone, _) = self._d.popitem(last=False)
                self._size -= len(gone)

    def clear(self) -> None:
        with self._lock:
            self._d.clear()
            self._size = 0


def _failed(f: concurrent.futures.Future) -> bool:
    return f.done() and (f.cancelled() or f.exception() is not None)


class Ahead:
    """Parts read ahead of playing videos by (where, key, start), each taken by one Range. A changing video's last
    taken part stays until the next take, as a browser that stopped a read asks again inside it. At most budget bytes
    are read or held. Shared by threads."""

    def __init__(self, budget: int, pool: concurrent.futures.Executor | None = None):
        self.budget = budget
        self.pool = pool or concurrent.futures.ThreadPoolExecutor(AHEAD_READS, thread_name_prefix="video-ahead")
        self._d: dict = {}  # (where, key, start) -> (future, etag)
        self._v: dict = {}  # (where, key) -> its state (play)
        # (where, key) -> (at, size, etag, seen): where a changing video's first answer ended; seen: it or the last poll
        self._first: dict = {}
        self._last: dict = {}  # (where, key) -> (start, etag, take's answer) of a changing video
        self._lock = threading.Lock()
        self._closed = False

    def play(
        self, video: tuple, at: int, size: int | None, etag: str | None, read, kept=None, busy=None, turn=None
    ) -> None:
        """Read video ahead from at; parts under another etag go. read(start) -> (data, size, ETag); kept(start): a part
        kept elsewhere; busy(): S3 throttles; turn None (a Range) keeps the last poll's."""
        now = time.monotonic()
        with self._lock:
            old = self._v.get(video)
            if old and old["etag"] != etag:
                self._drop(video, lambda k, e: e != etag)
            self._last_of(video, etag)
            self._drop(video, lambda k, e: _failed(self._d[k][0]))  # a Range reads them again
            # Parts off the grid of at: no Range takes them
            self._drop(video, lambda k, e: (k[2] - at) % VIDEO_PART != 0)
            if old and old["etag"] == etag and size is None:
                size = old["size"]
            if turn is None:
                turn = old["turn"] if old else "first"
            self._v[video] = {
                "next": at,
                "size": size,
                "etag": etag,
                "read": read,
                "kept": kept or (lambda s: False),
                "busy": busy or (lambda: False),
                "seen": now,
                "turn": turn,
            }
        self._pump(video)

    def keep(self, where: str, key: str, etag: str | None) -> None:
        """Drop a video's parts under an ETag other than etag, the one S3 just answered, so that a new play gets no part
        of an old file. None: a final run, so parts read while it could change go."""
        with self._lock:
            self._drop((where, key), lambda k, e: e != etag)
            v = self._v.get((where, key))
            if v and v["etag"] != etag:
                del self._v[(where, key)]
            if (where, key) in self._first and self._first[(where, key)][2] != etag:
                del self._first[(where, key)]
            self._last_of((where, key), etag)

    def _last_of(self, video: tuple, etag: str | None) -> None:
        """Drop video's last taken part when its ETag is not etag."""
        if video in self._last and self._last[video][1] != etag:
            del self._last[video]

    def first(self, video: tuple, at: int, size: int, etag: str) -> None:
        """Note where a changing video's first answer ended (a multiple of VIDEO_PART), for start."""
        with self._lock:
            self._first[video] = (at, size, etag, time.monotonic())

    def start(self, video: tuple) -> tuple | None:
        """(at, size, etag) of the video's first answer, None without one seen in the last AHEAD_FIRST_S."""
        with self._lock:
            got = self._first.get(video)
            return got[:3] if got and time.monotonic() - got[3] <= AHEAD_FIRST_S else None

    def tracks(self, video: tuple) -> bool:
        """Whether video is read ahead (a play or a poll asked for it)."""
        with self._lock:
            return video in self._v

    def progress(self, video: tuple, turn: str = "first") -> dict:
        """A poll's answer, which keeps the reads going: size, held (the end of the parts held in a row from the
        browser's next place) and reading."""
        with self._lock:
            if video in self._first:  # the page still shows it (start)
                self._first[video] = (*self._first[video][:3], time.monotonic())
            v = self._v.get(video)
            if v is None:
                return {"size": None, "held": None, "reading": False}
            v["seen"], v["turn"] = time.monotonic(), turn
            held, size = v["next"], v["size"]
            while size is not None and held < size:
                got = self._d.get((*video, held))
                if not (got and got[0].done() and not _failed(got[0]) or v["kept"](held)):
                    break
                held = min(held + VIDEO_PART, size)
        self._pump(video)
        with self._lock:
            reading = any(k[:2] == video and not f.done() for k, (f, _) in self._d.items())
        return {"size": size, "held": held, "reading": reading}

    def take(self, key):
        """What the read of key gave, once, or None. A read not started is cancelled, so the Range never waits behind
        the pool's queue; the part stays held while the Range waits, so no read starts it again."""
        with self._lock:
            self._sweep(time.monotonic())
            got = self._d.get(key)
            if got is None:
                last = self._last.get(key[:2])
                return last[2] if last and last[0] == key[2] else None
        out = None
        if not got[0].cancel():
            try:
                out = got[0].result(AHEAD_WAIT_S)
            except Exception:  # noqa: BLE001  a part that did not read ahead: the Range reads it
                out = None
        with self._lock:
            if self._d.get(key) is got:
                del self._d[key]
            v = self._v.get(key[:2])
            if out is not None and v is not None and v["next"] <= key[2]:
                v["next"] = key[2] + len(out[0])
            if out is not None and got[1] is not None and v is not None and v["etag"] == got[1]:
                self._last[key[:2]] = (key[2], got[1], out)
        return out

    def _pump(self, video: tuple) -> None:
        """Start video's next reads from the browser's next place, up to AHEAD_OPEN reads, VIDEO_AHEAD parts or its
        budget share. Each read that ends starts the next."""
        started = []
        with self._lock:
            now = time.monotonic()
            self._sweep(now)
            v = self._v.get(video)
            if self._closed or v is None or now - v["seen"] > AHEAD_IDLE_S or v["busy"]() or v["turn"] == "wait":
                return
            size = v["size"]
            want = range(v["next"], size if size is not None else v["next"] + 1, VIDEO_PART)
            # The first videos with parts left share the budget; any other takes only what fits (_room)
            asked = sum(
                1
                for w in self._v.values()
                if now - w["seen"] <= AHEAD_IDLE_S
                and w["turn"] == "first"
                and (w["size"] is None or w["next"] < w["size"])
            )
            first = v["turn"] == "first"
            n = min(VIDEO_AHEAD, self.budget // VIDEO_PART // (max(1, asked) if first else 1))
            want = want[:n]
            mine = {k[2]: f for k, (f, _) in self._d.items() if k[:2] == video}
            running = sum(1 for f in mine.values() if not f.done())
            for s in want:
                if running >= AHEAD_OPEN:
                    break
                if s in mine or v["kept"](s):  # held, read or failed (a Range reads a failed one again)
                    continue
                if not self._room(video, n, now):
                    break
                try:
                    f = self.pool.submit(v["read"], s)
                except RuntimeError:  # the pool shut down
                    break
                self._d[(*video, s)] = (f, v["etag"])
                started.append(f)
                running += 1
        for f in started:
            f.add_done_callback(functools.partial(self._done, video))

    def _done(self, video: tuple, f: concurrent.futures.Future) -> None:
        """A read ended: the video's size from it when not known, then its next reads."""
        if _failed(f):
            return
        with self._lock:
            v = self._v.get(video)
            if v is not None and v["size"] is None:
                v["size"] = f.result()[1]
        self._pump(video)

    def _room(self, video: tuple, n: int, now: float) -> bool:
        """Whether one more part fits after drops: idle videos' parts, non-first videos' parts, parts outside each
        video's share n, last taken parts. A non-first video frees only idle room and its own parts outside n."""
        fits = lambda: (len(self._d) + len(self._last) + 1) * VIDEO_PART <= self.budget  # noqa: E731
        others = sorted((w for w in self._v if w != video), key=lambda w: self._v[w]["seen"])
        idle = [w for w in others if now - self._v[w]["seen"] > AHEAD_IDLE_S]
        for w in idle:
            if fits():
                break
            self._drop(w, lambda k, e: True)
            self._last.pop(w, None)
        if self._v[video]["turn"] != "first":  # its own parts outside its n (before a seek), then what is left
            if not fits():
                lo = self._v[video]["next"]
                self._drop(video, lambda k, e: not lo <= k[2] < lo + n * VIDEO_PART)
            return fits()
        for w in [w for w in others if w not in idle and self._v[w]["turn"] != "first"]:
            for k in sorted((k for k in self._d if k[:2] == w), key=lambda k: -k[2]):
                if fits():
                    break
                self._d.pop(k)[0].cancel()
        for w in [video] + [w for w in others if w not in idle]:
            if fits():
                break
            lo = self._v[w]["next"]
            self._drop(w, lambda k, e, lo=lo: not lo <= k[2] < lo + n * VIDEO_PART)
        for w in [w for w in others if w in self._last] + [video]:
            if fits():
                break
            self._last.pop(w, None)
        return fits()

    def _drop(self, video: tuple, which) -> None:
        """Drop video's parts where which(key, etag); a read not started never starts."""
        for k in [k for k, (_, e) in self._d.items() if k[:2] == video and which(k, e)]:
            self._d.pop(k)[0].cancel()

    def sweep(self, now: float) -> None:
        """Drop the videos that nothing asked for in AHEAD_KEEP_S, with their parts (also after the last page left)."""
        with self._lock:
            self._sweep(now)

    def _sweep(self, now: float) -> None:
        for w in [w for w, v in self._v.items() if now - v["seen"] > AHEAD_KEEP_S]:
            del self._v[w]
        for k in [k for k in self._d if k[:2] not in self._v]:
            self._d.pop(k)[0].cancel()
        for w in [w for w in self._last if w not in self._v]:
            del self._last[w]
        for w in [w for w, f in self._first.items() if now - f[3] > AHEAD_FIRST_S]:
            del self._first[w]

    def clear(self) -> None:
        with self._lock:
            for f, _ in self._d.values():
                f.cancel()
            self._d.clear()
            self._v.clear()
            self._first.clear()
            self._last.clear()

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
        self.clear()
        self.pool.shutdown(wait=False, cancel_futures=True)


def _span(content_range) -> tuple[int, int, int] | None:
    """(first, last, size) of a Content-Range, None when it does not read."""
    m = _SPAN.fullmatch(content_range or "")
    return (int(m[1]), int(m[2]), int(m[3])) if m else None


def _read_ahead(app: App, where: str, key: str, start: int, etag: str | None) -> tuple:
    """One part read ahead as (data, size, ETag). If-Match on etag keeps a changing run's parts from one file. The
    Range that takes the part runs the checks again."""
    try:
        r = app.open_object(where, key, f"bytes={start}-{start + VIDEO_PART - 1}", if_match=etag)
    except Exception as e:
        if core_aws.throttled(e):
            app.cache.note_throttle()
        raise
    try:
        data = r["Body"].read()
    finally:
        r["Body"].close()
    span = _span(r.get("ContentRange"))
    if not span or span[0] != start or span[1] - start + 1 != len(data):
        raise ValueError(f"not the part from {start}: {r.get('ContentRange')}")
    return data, span[2], r.get("ETag") or etag


def _play(
    app: App, where: str, key: str, at: int, total: int | None, etag: str | None, final: bool, turn: str | None = None
) -> None:
    """Read the video ahead from at (Ahead.play), but not a final run's kept parts. turn: None for a Range."""
    parts = app.video_parts
    app.video_ahead.play(
        (where, key),
        at,
        total,
        etag,
        lambda s: _read_ahead(app, where, key, s, etag),
        (lambda s: s % VIDEO_PART == 0 and parts.has((where, key, s // VIDEO_PART))) if final else None,
        lambda: app.cache.backoff() > 0,
        turn,
    )


def ahead_view(app: App, where: str, key: str, start: bool = False, turn: str = "first") -> dict:
    """What /api/object/ahead answers after open_object's checks: Ahead.progress. With start (a shown video), one not
    read ahead starts: a final run's from 0, another from its first answer's end (Ahead.first), else it waits."""
    app.check_stream(where, key)
    video = (where, key)
    turn = turn if turn in TURNS else "first"
    on = VIDEO_AHEAD > 0 and app.video_parts.budget >= VIDEO_PART and prefixes.kind_of(key) == "video"
    if on and start:
        if app.run_final(where, key):
            app.video_ahead.keep(where, key, None)
            if not app.video_ahead.tracks(video):
                hit = app.video_parts.get((where, key, 0))
                _play(app, where, key, 0, hit[1] if hit else None, None, True, turn)
        elif not app.video_ahead.tracks(video) and (seed := app.video_ahead.start(video)):
            _play(app, where, key, *seed, False, turn)
    return app.video_ahead.progress(video, turn)


def video_part(key: str, byte_range: str | None) -> str | None:
    """The Range that /api/object reads of a video: one from a start ends at the latest at its part's end (S3 answers
    206 with the size). Other Ranges and objects stay as they are."""
    m = _RANGE.fullmatch(byte_range or "")
    if not m or prefixes.kind_of(key) != "video":
        return byte_range
    a = int(m.group(1))
    end = (a // VIDEO_PART + 1) * VIDEO_PART - 1
    return f"bytes={a}-{min(int(m.group(2)), end) if m.group(2) else end}"


def video_answer(app: App, where: str, key: str, byte_range: str | None, ahead: bool = False) -> dict:
    """What /api/object answers after open_object's checks. A final run's video answers a Range from its part, read
    whole once and kept; the rest streams as video_part says. ahead (a page's Range, not the warm): answer from a part
    read ahead, and a Range past the first part reads ahead from its end."""
    m = _RANGE.fullmatch(byte_range or "")
    a, b = (int(m.group(1)), int(m.group(2)) if m.group(2) else None) if m else (0, None)
    parts = app.video_parts
    if not m or (b is not None and b < a) or parts.budget < VIDEO_PART or prefixes.kind_of(key) != "video":
        return app.open_object(where, key, video_part(key, byte_range))
    # A part read ahead costs no read, so it is taken also while AWS throttles; new reads wait for the back-off
    more = ahead and VIDEO_AHEAD > 0
    play = more and a > 0 and not app.cache.backoff()  # a Range from 0 only draws the video's start
    if not app.run_final(where, key):
        return _changing(app, where, key, (a, b), byte_range, (more, play))
    app.check_stream(where, key)
    i = a // VIDEO_PART
    start = i * VIDEO_PART
    hit = parts.get((where, key, i))
    if hit is None and more:
        # A part read while the run could change can be of another file (a relaunch under its ID): it goes
        app.video_ahead.keep(where, key, None)
        if got := app.video_ahead.take((where, key, start)):
            hit = got[:2]
            parts.put((where, key, i), *hit)
    if hit is None:
        try:
            r = app.open_object(where, key, f"bytes={start}-{start + VIDEO_PART - 1}")
        except Exception as e:  # noqa: BLE001
            if core_aws.code(e) == "InvalidRange":  # the start is past the end: answer the client's Range
                return app.open_object(where, key, video_part(key, byte_range))
            raise
        try:
            data, cr = r["Body"].read(), r.get("ContentRange") or ""
        finally:
            r["Body"].close()
        total = cr.rsplit("/", 1)[-1]
        if not total.isdigit():  # an unknown size: the client's Range from S3
            return app.open_object(where, key, video_part(key, byte_range))
        hit = (data, int(total))
        parts.put((where, key, i), *hit)
    data, total = hit
    if a - start >= len(data):  # past the end of the last, short part
        return app.open_object(where, key, video_part(key, byte_range))
    end = min(start + len(data) - 1, total - 1, b if b is not None else total - 1)
    if play and (b is None or b > end) and end + 1 < total:
        _play(app, where, key, end + 1, total, None, True)
    view = memoryview(data)[a - start : end - start + 1]
    return {"Body": _View(view), "ContentLength": len(view), "ContentRange": f"bytes {a}-{end}/{total}"}


def _changing(app: App, where: str, key: str, ab: tuple, byte_range: str, how: tuple) -> dict:
    """A changing run's video: with more, from the part read ahead that holds a, else from S3 (video_part). With
    play, it reads ahead from the answer's end under its ETag."""
    (a, b), (more, play) = ab, how
    s = a - a % VIDEO_PART
    got = app.video_ahead.take((where, key, s)) if more else None
    if got and a - s < len(got[0]):
        app.check_stream(where, key)
        data, total, etag = got
        end = min(s + len(data) - 1, b if b is not None else total - 1)
        view = memoryview(data)[a - s : end - s + 1]
        r = {"Body": _View(view), "ContentLength": len(view), "ContentRange": f"bytes {a}-{end}/{total}"}
    else:
        r = app.open_object(where, key, video_part(key, byte_range))
        span, etag = _span(r.get("ContentRange")), r.get("ETag")
        if etag:  # a new play starts with such a read: parts of another file go
            app.video_ahead.keep(where, key, etag)
        # A page that shows the video reads ahead from the part after this answer (ahead_view start)
        at = -(-(span[1] + 1) // VIDEO_PART) * VIDEO_PART if span else 0
        if more and a == 0 and span and etag and at < span[2]:
            app.video_ahead.first((where, key), at, span[2], etag)
        if not (play and span and etag):
            return r
        end, total = span[1], span[2]
    if play and etag and (b is None or b > end) and end + 1 < total:
        _play(app, where, key, end + 1, total, etag, False)
    return r


class _View:
    """A Body over a kept part: read(n) answers slices of it, no copy."""

    def __init__(self, view: memoryview):
        self._v, self._at = view, 0

    def read(self, n: int = -1) -> memoryview:
        end = len(self._v) if n < 0 else self._at + n
        out, self._at = self._v[self._at : end], min(end, len(self._v))
        return out

    def close(self) -> None:
        pass


# lead_video: the first video of a run page's Output player, as run.js picks it
_OUTPUT_URI = re.compile(r"^s3://[^/]+/(.+)$")
_INPUT_BUTTON = re.compile(r"input|context", re.I)
_NUREC_VIEW = re.compile(r"quality/val/pred_(rgb|distance|opacity)-[^/]+\.mp4$")
_NOT_OUTPUT = re.compile(r"(^|/)(inputs?|context)/")
_GYM_STEP = re.compile(r"(?:^|/)step_0*(\d+)/rollout_(\d+)\.mp4$")


def _dicts(v) -> list[dict]:
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def _rank(key: str) -> int:
    """Output player order: front camera and NuRec colour, others, NuRec depth or opacity, rejected/ last."""
    if re.search(r"(^|/)rejected/", key):
        return 3
    if re.search(r"pred_(distance|opacity)", key):
        return 2
    return 0 if re.search(r"camera_front_wide|pred_rgb", key) else 1


def lead_video(b: str, r: dict, d: str) -> dict | None:
    """The video {b, key} that a run page's Output player starts on, from App.run's answer r, or None. It picks as
    run.js does; a test keeps the two equal."""
    files = [o for o in _dicts(r.get("files")) if o.get("kind") == "video" and isinstance(o.get("key"), str)]
    keys = {o["key"] for o in files}
    out: dict = {}

    def add(bb, key) -> None:
        out.setdefault((bb, key), len(out))

    run_json = r.get("run_json") if isinstance(r.get("run_json"), dict) else {}
    for e in _dicts(run_json.get("outputs")):
        m = _OUTPUT_URI.match(str(e.get("uri") or ""))
        if m and m[1] in keys:
            add(b, m[1])
    res = r.get("results") if isinstance(r.get("results"), dict) else {}
    items = [*_dicts(res.get("items")), *(it for x in _dicts(res.get("blocks")) for it in _dicts(x.get("items")))]
    for it in items:
        for f in _dicts(it.get("files")):
            button = f.get("button") if isinstance(f.get("button"), str) else ""
            if (
                f.get("kind") == "video"
                and not f.get("b")
                and not _INPUT_BUTTON.search(button)
                and f.get("key") in keys
            ):
                add(b, f["key"])
    if b == "lake" and d == "search-query":
        for it in _dicts(res.get("items")):
            for f in _dicts(it.get("files")):
                if f.get("b") == "lake" and f.get("kind") == "video":
                    add(f["b"], f.get("key"))
    captions = r.get("captions") if isinstance(r.get("captions"), dict) else {}
    for x in _dicts(captions.get("clips")):
        if x.get("key"):
            add(b, x["key"])
    if isinstance(r.get("main_video"), dict):
        add(r["main_video"].get("b"), r["main_video"].get("key"))
    if d == "nurec":
        for o in files:
            if _NUREC_VIEW.search(o["key"]):
                add(b, o["key"])
    if not out:
        for o in [o for o in files if not _NOT_OUTPUT.search(o["key"])][:12]:
            add(b, o["key"])
    if not out:
        return None
    vids = sorted(out, key=lambda k: (_rank(str(k[1])), out[k]))
    # An AlpaSim run starts on its worst rollout, the review's first row (run.js driveResult)
    stats = res.get("stats")
    if isinstance(stats, dict):
        prefix = r.get("prefix") if isinstance(r.get("prefix"), str) else ""
        rel = lambda k: k[len(prefix) :] if k.startswith(prefix) else k  # noqa: E731
        first = stats.get("first")
        bb, key = next((v for v in vids if first and rel(str(v[1])) == first), vids[0])
        return {"b": bb, "key": key}
    # An AlpaGym run starts on its last training step (run.js outputSection)
    if d == "alpagym" and any(_GYM_STEP.search(str(k)) for _, k in vids):
        vids.sort(key=lambda v: -int(m[1]) if (m := _GYM_STEP.search(str(v[1]))) else 1)
    bb, key = vids[0]
    return {"b": bb, "key": key}


def moov_at(head, total: int) -> int | None:
    """Where moov starts when mdat comes first (the browser then reads the file's end before it plays), from head, the
    start of a file of total bytes; else None."""
    at = 0
    while at + 8 <= len(head):
        size, kind = int.from_bytes(head[at : at + 4], "big"), bytes(head[at + 4 : at + 8])
        if size == 1:  # a 64-bit size after the type
            if at + 16 > len(head):
                return None
            size = int.from_bytes(head[at + 8 : at + 16], "big")
        if size < 8 or kind == b"moov":
            return None
        if kind == b"mdat":
            return at + size if at + size < total else None
        if at + size > len(head):
            return None
        at += size
    return None


def warm_part(app: App, where: str, key: str, at: int) -> tuple[bytes, int | None, int]:
    """Read the part of a final run's video that holds byte at, as a page does: (bytes from at, object size, bytes newly
    kept). Nothing for a changing run."""
    if not app.run_final(where, key):
        return b"", None, 0
    i = at // VIDEO_PART
    had = app.video_parts.get((where, key, i)) is not None
    r = video_answer(app, where, key, f"bytes={at}-")
    try:
        data = bytes(r["Body"].read())
    finally:
        r["Body"].close()
    total = (r.get("ContentRange") or "").rsplit("/", 1)[-1]
    hit = None if had else app.video_parts.get((where, key, i))
    return data, int(total) if total.isdigit() else None, len(hit[0]) if hit else 0


class Warm:
    """The video warm's runs, tries and kept bytes, at most half the video cache so that it never pushes out what was
    played. Shared by threads."""

    def __init__(self):
        self.runs: set = set()
        self.tries: dict = {}
        self.bytes = 0
        self._lock = threading.Lock()

    @staticmethod
    def on(parts: Parts) -> bool:
        """The video cache holds a part (PAI_UI_VIDEO_CACHE_MB is not 0)."""
        return parts.budget >= VIDEO_PART

    def due(self, run) -> bool:
        with self._lock:
            return run not in self.runs and self.tries.get(run, 0) < WARM_TRIES

    def done(self, run, ok: bool) -> None:
        with self._lock:
            if ok:
                self.runs.add(run)
            else:
                self.tries[run] = self.tries.get(run, 0) + 1

    def video(self, app: App, where: str, key: str) -> None:
        """Warm part 0 of a final run's video, and its moov part when mdat comes first, while under half the cache."""
        at: int | None = 0
        while at is not None and self.bytes < app.video_parts.budget // 2:
            data, total, added = warm_part(app, where, key, at)
            with self._lock:
                self.bytes += added
            at = moov_at(data, total) if at == 0 and total else None

    def forget(self) -> None:
        with self._lock:
            self.runs.clear()
            self.tries.clear()
            self.bytes = 0
