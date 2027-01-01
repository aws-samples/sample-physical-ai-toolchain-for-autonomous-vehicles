#!/usr/bin/env python3
"""dataset_origin.py: the two kinds of origin of the dataset import, and the only ways that an adapter reads one
(docs/design/datasets.md D2).

staged: the operator's copy at raw/source=<source>/origin/ of the restricted bucket, with no pin. The operator's plan
gets only a Listing: the operator's credentials list the payload but never read it (DenyPayloadReads). fetched: the
upstream, each file checked against its pin in pins/. Each read goes into .read, which the job puts into run.json.
Standard library only (Python 3.9 syntax at module level): bin/data_stage.py and bin/data_import.py load it by path
with python3 -I.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import stat
import tarfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

HERE = os.path.dirname(os.path.abspath(__file__))
CHUNK = 8 << 20
# The multipart part size that verify_etag() assumes (the AWS CLI's default, also Boreas')
PART = 8 << 20
_SHA = re.compile(r"[0-9a-f]{64}")
_ETAG = re.compile(r"[0-9a-f]{32}(-[1-9][0-9]{0,4})?")
# A Hub pin is a commit: a branch or a tag moves
HUB = "https://huggingface.co"
HUB_SCHEME = "hf://datasets/"
_HUB_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
_HEX40 = re.compile(r"[0-9a-f]{40}")
_HIDDEN = re.compile(r"\*{64}")  # the sha256 that the tree API of a gated repository shows to a request without access
TREE_PAGE_MAX = 32 << 20  # bytes of one page of the tree API (1000 entries are about 400 KB)
TREE_PAGES_MAX = 64  # pages of one folder
HUB_TIMEOUT = 120  # seconds of one request
RANGE_BUFFER = 8 << 20  # bytes of one ranged read
# Bytes of one ranged read of a public S3 object: small, as the members that a zip index names can lie apart
S3_RANGE_BUFFER = 2 << 20
_ENV = re.compile(r"PIN_([A-Z][A-Z0-9_]*)='([^'\n]*)'")
# S3 answers a GetObject of a key that is not there with 403 when the role has no ListBucket (the import role has none)
_MISSING = ("NoSuchKey", "404", "NotFound", "AccessDenied", "403")
INDEX_MAX = 16 << 20  # bytes of a release index (pins/datasets/<source>.json)


def _layout():
    for p in (os.path.join(HERE, "layout.py"), os.path.join(HERE, "..", "..", "stacks", "layout.py")):
        if os.path.isfile(p):
            spec = importlib.util.spec_from_file_location("_pai_layout_origin", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError("layout.py")


L = _layout()


class Refused(Exception):
    """An origin that the import does not take: nothing of its shard is written."""


class Missing(ValueError):
    """A file that the staged origin does not hold (the scene that needs it fails, not the shard)."""


def sha256_file(path) -> tuple:
    """(sha256 hex, bytes) of a local file."""
    h, n = hashlib.sha256(), 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
            n += len(block)
    return h.hexdigest(), n


def _md5(data: bytes = b""):
    """An MD5 for the S3 ETag check of a transfer, not a security hash."""
    return hashlib.md5(data, usedforsecurity=False)


def error_code(e: BaseException) -> str:
    """The S3 error code of a botocore error ('' for another error)."""
    return str((getattr(e, "response", None) or {}).get("Error", {}).get("Code", ""))


def is_missing(e: BaseException) -> bool:
    """True for the error of a key that is not there (403 without ListBucket)."""
    return error_code(e) in _MISSING


# --- pins ----------------------------------------------------------------------------------------------------------
def read_pins(text: str) -> dict:
    """{name: value} of pins.env. Refused when its last line is not PIN__END=1 (a file read in part)."""
    lines = text.splitlines()
    if not lines or lines[-1] != "PIN__END=1":
        raise Refused("pins.env: no PIN__END=1 at its end (read in part)")
    return {m[1]: m[2] for m in (_ENV.fullmatch(line) for line in lines) if m}


def expected(adapter, pins: dict) -> dict:
    """{role: value} of a fetched adapter's origin_pins, from pins. Refused for a pin without a value."""
    missing = [name for name in adapter.origin_pins.values() if not pins.get(name)]
    if missing:
        raise Refused(
            f"no value of the pin {', '.join(missing)} (pins/pins.toml; the job's pins.env needs a deploy of "
            "PhysicalAiAutoIngest): the origin is not pinned"
        )
    return {role: pins[name] for role, name in adapter.origin_pins.items()}


def _no_notes(obj):
    """obj without its note keys (_comment, _<topic>_comment) at any depth, so that a note-only edit of a release
    index keeps its sha256 (stacks/pins.py)."""
    if isinstance(obj, dict):
        return {k: _no_notes(v) for k, v in obj.items() if not (k.startswith("_") and k.endswith("comment"))}
    if isinstance(obj, list):
        return [_no_notes(v) for v in obj]
    return obj


def index_sha256(doc) -> str:
    """The sha256 of a release index (the rule of stacks/pins.py): its canonical JSON without the note keys."""
    text = json.dumps(_no_notes(doc), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- the reads -----------------------------------------------------------------------------------------------------
class _Hashing:
    """A binary stream that counts and hashes what passes through it."""

    def __init__(self, body):
        self._body, self._h, self.bytes = body, hashlib.sha256(), 0

    def read(self, n: int = -1) -> bytes:
        data = self._body.read() if n is None or n < 0 else self._body.read(n)
        self._h.update(data)
        self.bytes += len(data)
        return data

    def readable(self) -> bool:
        return True

    def drain(self) -> str:
        while self.read(CHUNK):
            pass
        return self._h.hexdigest()


class _S3Hashing(_Hashing):
    """_Hashing that also takes the S3 ETag of what passes."""

    def __init__(self, body):
        super().__init__(body)
        self._md5, self._part, self._in, self._parts = _md5(), _md5(), 0, []

    def read(self, n: int = -1) -> bytes:
        data = super().read(n)
        self._md5.update(data)
        view = memoryview(data)
        while view:
            take = min(PART - self._in, len(view))
            self._part.update(view[:take])
            self._in, view = self._in + take, view[take:]
            if self._in == PART:
                self._parts.append(self._part.digest())
                self._part, self._in = _md5(), 0
        return data

    def etag(self, multipart: bool) -> str:
        if not multipart:
            return self._md5.hexdigest()
        parts = self._parts + ([self._part.digest()] if self._in else [])
        return f"{_md5(b''.join(parts)).hexdigest()}-{len(parts)}"


class _Reads:
    """The record of the files read (thread-safe: an adapter can read in parallel)."""

    def __init__(self):
        self.read: list = []
        self.want: dict = {}  # the plan's cameras and ncore, set before fetch() so that an adapter reads no more
        self._lock = threading.Lock()

    def _note(self, uri: str, n: int, sha: str, version_id=None) -> None:
        with self._lock:
            self.read.append({"uri": uri, "bytes": n, "sha256": sha, "version_id": version_id})

    @staticmethod
    def _copy(opened, path) -> Path:
        """The stream of an open() context manager to a new local file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with opened as src, open(path, "xb") as out:
            for block in iter(lambda: src.read(CHUNK), b""):
                out.write(block)
        return path


class Staged(_Reads):
    """The staged origin of one source as the job reads it."""

    kind = "staged"

    def __init__(self, s3, bucket: str, source: str):
        super().__init__()
        self._s3, self.bucket, self.source = s3, bucket, source
        self.uri = f"s3://{bucket}/{L.origin_key(source, '')}"
        self.revision: dict = {}  # no pin: run.json lists each file read

    @contextlib.contextmanager
    def open(self, path: str):
        """A binary stream of the staged file's latest version. Missing when the origin does not hold it. At the end
        of the block it reads the rest, so that the record has the file's sha256."""
        key = L.origin_key(self.source, path)  # ValueError for a path outside the origin's rule
        try:
            r = self._s3.get_object(Bucket=self.bucket, Key=key)
        except Exception as e:  # noqa: BLE001  the botocore error of a key that is not there
            if is_missing(e):
                raise Missing(f"the staged origin has no {path[:160]}") from None
            raise
        body = r["Body"]
        stream = _Hashing(body)
        try:
            yield stream
            sha = stream.drain()
        finally:
            close = getattr(body, "close", None)
            if close:
                close()
        self._note(f"s3://{self.bucket}/{key}", stream.bytes, sha, r.get("VersionId"))

    def download(self, path: str, dest) -> Path:
        """One staged file to a local path, read as open() reads it."""
        return self._copy(self.open(path), dest)


class Pinned(_Reads):
    """A fetched origin: the values of the adapter's origin_pins and the checked reads."""

    kind = "fetched"

    def __init__(self, pins: dict, uri: str, index: str = ""):
        super().__init__()
        self.pins, self.uri = dict(pins), uri
        self.revision = dict(pins)  # the release pins (an adapter's revision() adds the pins of its scenes)
        self._index_path, self._index = index, None  # the release index ("": none), read once

    def index(self) -> dict:
        """{scene ID: {manifest_sha256, ...}} of the release index, read once. Refused unless it is a regular file of
        at most INDEX_MAX bytes whose index_sha256 is the pin of the role index."""
        if self._index is not None:
            return self._index
        name = os.path.basename(self._index_path) or "the release index"
        try:
            st = os.stat(self._index_path)
            if not stat.S_ISREG(st.st_mode) or st.st_size > INDEX_MAX:
                raise ValueError
            with open(self._index_path, "rb") as f:
                doc = json.loads(f.read(INDEX_MAX + 1))
        except FileNotFoundError:
            raise Refused(f"{name}: no release index beside pins.env: deploy PhysicalAiAutoIngest") from None
        except (OSError, ValueError):
            doc = None
        doc = _no_notes(doc) if isinstance(doc, dict) else None
        got = index_sha256(doc) if doc is not None else ""
        if not got or got != self.pins.get("index") or not isinstance(doc.get("scenes"), dict):
            raise Refused(
                f"{name}: the release index is not the one of its pin (sha256 {got[:12] or 'none'}, pinned "
                f"{str(self.pins.get('index', ''))[:12]}): deploy PhysicalAiAutoIngest"
            )
        self._index = doc["scenes"]
        return self._index

    @contextlib.contextmanager
    def verify(self, uri: str, body, sha256: str, size=None):
        """A stream of an upstream body whose sha256 and size are checked against the pins at the end of the block.
        Refused on a difference, so the adapter's work from it is not used."""
        if not _SHA.fullmatch(str(sha256)):
            raise Refused(f"{uri[:160]}: no pinned sha256")
        stream = _Hashing(body)
        try:
            yield stream
            got = stream.drain()
        finally:
            close = getattr(body, "close", None)
            if close:
                close()
        if got != sha256 or (size is not None and stream.bytes != size):
            raise Refused(f"{uri[:160]}: the bytes read are not the pinned ones (sha256 or size)")
        self._note(uri, stream.bytes, got)

    def download(self, uri: str, body, sha256: str, size, dest) -> Path:
        """One upstream file to a local path, checked as verify() checks it."""
        return self._copy(self.verify(uri, body, sha256, size), dest)

    @contextlib.contextmanager
    def verify_etag(self, uri: str, body, etag: str, size: int, version_id=None):
        """verify() of one object version of a public S3 bucket, against its pinned size and S3 ETag (S3 gives no
        sha256). A "<md5>-<N>" ETag is the MD5 of the MD5s of its N parts of PART bytes."""
        want = str(etag).strip('"')
        if not _ETAG.fullmatch(want) or not isinstance(size, int):
            raise Refused(f"{uri[:160]}: no pinned ETag and size")
        stream = _S3Hashing(body)
        try:
            yield stream
            got = stream.drain()
        finally:
            close = getattr(body, "close", None)
            if close:
                close()
        if stream.bytes != size or stream.etag("-" in want) != want:
            raise Refused(f"{uri[:160]}: the bytes read are not the pinned ones (size or ETag)")
        self._note(uri, stream.bytes, got, version_id)

    def download_etag(self, uri: str, body, etag: str, size: int, dest, version_id=None) -> Path:
        """One object version to a local path, checked as verify_etag() checks it."""
        return self._copy(self.verify_etag(uri, body, etag, size, version_id), dest)

    def s3_ranged(self, s3, bucket: str, key: str, etag: str, size: int):
        """A seekable view of one large object of a public S3 bucket, for zipfile. Each range is a GetObject with
        IfMatch on the pinned ETag. Ranged reads cannot check the whole object: record each member with member()."""
        want = str(etag).strip('"')
        if not _ETAG.fullmatch(want) or not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise Refused(f"s3://{bucket}/{key[:160]}: no pinned ETag and size")
        return io.BufferedReader(_S3Ranged(s3, bucket, key, want, size), S3_RANGE_BUFFER)

    def member(self, uri: str, member: str, n: int, sha256: str) -> None:
        """Records one member read from a ranged view, as uri#member."""
        self._note(f"{uri}#{member}", n, sha256)

    def download_hashed(self, uri: str, body, size: int, dest) -> tuple:
        """One upstream file to a local path, checked against its size only: (path, sha256). For an ETag that is no
        hash (a Swift large object): the caller checks the sha256 manifest against its pin before it uses the bytes."""
        if not isinstance(size, int):
            raise Refused(f"{uri[:160]}: no size")
        path = Path(dest)
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = _Hashing(body)
        try:
            with open(path, "xb") as out:
                for block in iter(lambda: stream.read(CHUNK), b""):
                    if stream.bytes > size:  # an upstream that sends more than its size never fills the disk
                        raise Refused(f"{uri[:160]}: more bytes than the {size} of the store")
                    out.write(block)
        finally:
            close = getattr(body, "close", None)
            if close:
                close()
        if stream.bytes != size:
            raise Refused(f"{uri[:160]}: {stream.bytes} bytes read, not the {size} of the store")
        sha = stream._h.hexdigest()
        self._note(uri, stream.bytes, sha)
        return path, sha


# --- the Hugging Face Hub -----------------------------------------------------------------------------------------
def https_opener():
    """urllib's handlers for https only: with no http, file, ftp or data handler, UnknownHandler refuses a URL or a
    redirect of any other scheme."""
    opener = urllib.request.OpenerDirector()
    for h in (
        urllib.request.ProxyHandler(),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPSHandler(),
        urllib.request.HTTPRedirectHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
    ):
        opener.add_handler(h)
    return opener


def _next_page(link: str):
    """The rel="next" URL of a tree API page's Link header, or None."""
    for part in (link or "").split(","):
        m = re.fullmatch(r'\s*<([^>\s]+)>\s*;\s*rel="next"\s*', part)
        if m:
            return m.group(1)
    return None


def _status(r) -> int:
    return getattr(r, "status", None) or r.getcode()


class Hub(_Reads):
    """A fetched origin on the Hugging Face Hub: pins {role: commit} of repos {role: repository}. The token goes only in
    an Authorization header to huggingface.co over https, never into a URL, an error text or a log. The plan lists
    without a token, so a gated repository hides the sha256 of its LFS files."""

    kind = "fetched"

    def __init__(self, pins: dict, uri: str, repos: dict, token=None, opener=None):
        super().__init__()
        bad = [r for r in pins if not (_HUB_REPO.fullmatch(str(repos.get(r, ""))) and _HEX40.fullmatch(str(pins[r])))]
        if bad:
            raise Refused(
                f"the Hugging Face pins of {', '.join(bad)}: a repository and a commit of 40 hex each (a "
                "branch or a tag moves, so it is never a pin)"
            )
        self.pins, self.uri, self.repos = dict(pins), uri, {r: repos[r] for r in pins}
        self.revision = dict(pins)
        self._token, self._opener, self._trees = token or "", opener or https_opener(), {}

    def name(self, role: str, path: str, member: str = "") -> str:
        """The URI of a file (and a member of it) at its commit, as the records name it."""
        return f"{HUB_SCHEME}{self.repos[role]}@{self.pins[role]}/{path}" + (f"#{member}" if member else "")

    def _url(self, role: str, kind: str, path: str) -> str:
        repo, commit = self.repos[role], self.pins[role]
        base = (
            f"{HUB}/api/datasets/{repo}/tree/{commit}" if kind == "tree" else f"{HUB}/datasets/{repo}/resolve/{commit}"
        )
        return base + (f"/{urllib.parse.quote(path, safe='/')}" if path else "")

    def _open(self, url: str, token: bool = False, headers=None):
        """One request. The token goes as an unredirected header: a redirect to the CDN does not carry it."""
        req = urllib.request.Request(url, headers=dict(headers or {}))
        if token and self._token:
            req.add_unredirected_header("Authorization", f"Bearer {self._token}")
        try:
            return self._opener.open(req, timeout=HUB_TIMEOUT)
        except urllib.error.HTTPError as e:
            raise self._error(e.code, (e.headers or {}).get("X-Error-Code", ""), url) from None
        except (urllib.error.URLError, OSError) as e:
            raise RuntimeError(f"the Hub did not answer ({type(e).__name__})") from None

    @staticmethod
    def _error(code, why: str, url: str) -> Exception:
        """The error of an answer, named by its path on the Hub (a CDN URL with its signature is never in a text)."""
        where = urllib.parse.urlsplit(url).path[:160] if url.startswith(HUB) else "a file of the Hub's CDN"
        if code in (401, 403):
            return Refused(
                f"{where}: the Hub answered {code}{' ' + why[:40] if why else ''}: the account of the HF "
                "token has not accepted the dataset's licence on its page, or no token is set (secrets set "
                "hf)"
            )
        if code == 404:
            return Missing(f"{where}: not at the pinned commit")
        return RuntimeError(f"{where}: the Hub answered HTTP {code}")

    def tree(self, role: str, path: str = "") -> dict:
        """{"files": {path: {"size", "sha256" (LFS; None when the Hub hides it) or "sha1" (git blob)}}, "folders":
        [path]} of one folder at the pinned commit, every page of the tree API. Missing when there is no such folder."""
        key = (role, path)
        with self._lock:
            if key in self._trees:
                return self._trees[key]
        base, url, files, folders = self._url(role, "tree", ""), self._url(role, "tree", path), {}, []
        for _ in range(TREE_PAGES_MAX):
            with self._open(url, token=True) as r:
                body, link = r.read(TREE_PAGE_MAX + 1), r.headers.get("Link", "")
            if len(body) > TREE_PAGE_MAX:
                raise Refused(f"{self.name(role, path)}: a page of the tree is more than {TREE_PAGE_MAX} bytes")
            page = json.loads(body)
            if not isinstance(page, list):
                raise Refused(f"{self.name(role, path)}: the tree API gave no list")
            for e in page:
                p = e.get("path") if isinstance(e, dict) else None
                if not (
                    isinstance(p, str)
                    and _member_ok(p)
                    and PurePosixPath(p).parent.as_posix() == (path or ".")
                    and PurePosixPath(p).name not in (".", "..")
                ):
                    raise Refused(f"{self.name(role, path)}: the tree lists an entry outside the folder")
                if e.get("type") == "directory":
                    folders.append(p)
                    continue
                lfs, size = e.get("lfs"), e.get("size")
                entry = (
                    {"size": lfs.get("size"), "sha256": lfs.get("oid")}
                    if isinstance(lfs, dict)
                    else {"size": size, "sha1": e.get("oid")}
                )
                if isinstance(entry.get("sha256"), str) and _HIDDEN.fullmatch(entry["sha256"]):
                    entry["sha256"] = None  # a gated file without the token of an account that accepted the gate
                if not (
                    isinstance(entry["size"], int)
                    and entry["size"] >= 0
                    and entry["size"] == size
                    and (
                        entry.get("sha256", "") is None
                        or _SHA.fullmatch(str(entry.get("sha256")))
                        or _HEX40.fullmatch(str(entry.get("sha1")))
                    )
                ):
                    raise Refused(f"{self.name(role, p)}: the tree gives no size and hash of the file")
                files[p] = entry
            url = _next_page(link)
            if not url:
                break
            if not url.startswith(base) or url[len(base) : len(base) + 1] not in ("/", "?"):
                raise Refused(f"{self.name(role, path)}: a next page outside the tree at the pinned commit")
        else:
            raise Refused(f"{self.name(role, path)}: more than {TREE_PAGES_MAX} pages")
        got = {"files": files, "folders": sorted(folders)}
        with self._lock:
            self._trees[key] = got
        return got

    def entry(self, role: str, path: str) -> dict:
        """The tree's entry of one file. Missing when the commit has no such file."""
        folder = PurePosixPath(path).parent.as_posix()
        got = self.tree(role, "" if folder == "." else folder)["files"].get(path)
        if got is None:
            raise Missing(f"{self.name(role, path)[:200]}: not at the pinned commit")
        return got

    def download(self, role: str, path: str, dest, entry=None) -> Path:
        """One whole file to a new local file, checked at the end against its tree entry. Refused, and the file
        removed, on a difference."""
        e = entry or self.entry(role, path)
        name, dest = self.name(role, path), Path(dest)
        if "sha256" in e and e["sha256"] is None:
            raise Refused(
                f"{name[:200]}: the Hub hides the sha256 of the file: the account of the HF token has not "
                "accepted the dataset's gate"
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        # The git blob ID of a file that is not in LFS: the only hash that the tree gives for it
        h, git, n = hashlib.sha256(), hashlib.sha1(f"blob {e['size']}\0".encode(), usedforsecurity=False), 0
        with self._open(self._url(role, "resolve", path), token=True) as r:
            out = open(dest, "xb")
            try:
                with out:
                    for block in iter(lambda: r.read(CHUNK), b""):
                        n += len(block)
                        if n > e["size"]:
                            break
                        h.update(block)
                        git.update(block)
                        out.write(block)
            except BaseException:
                dest.unlink(missing_ok=True)
                raise
        sha = h.hexdigest()
        if n != e["size"] or (sha != e["sha256"] if "sha256" in e else git.hexdigest() != e["sha1"]):
            dest.unlink(missing_ok=True)
            raise Refused(
                f"{name[:200]}: the bytes read are not the file of the tree at the pinned commit (size, "
                "sha256 or git SHA-1)"
            )
        self._note(name, n, sha)
        return dest

    def ranged(self, role: str, path: str, entry=None):
        """A seekable view of a large file for zipfile, whose size must be the tree's. Ranged reads cannot check the
        whole file's sha256: record each member with member()."""
        e = entry or self.entry(role, path)
        return io.BufferedReader(
            _Ranged(self, self._url(role, "resolve", path), e["size"], self.name(role, path)), RANGE_BUFFER
        )

    def member(self, role: str, path: str, member: str, n: int, sha256: str) -> None:
        """Records one member read from a ranged view."""
        self._note(self.name(role, path, member), n, sha256)


class _Ranged(io.RawIOBase):
    """Range requests of one file. The first goes to the Hub with the token, and its redirect target (the CDN's signed
    URL) takes the later ones without it. A signed URL that ends (401 or 403) is asked for again once."""

    def __init__(self, hub: Hub, url: str, size: int, name: str):
        super().__init__()
        self._hub, self._hub_url, self.size, self.pos, self._name = hub, url, size, 0, name
        self._locate()

    def _locate(self) -> None:
        with self._hub._open(self._hub_url, token=True, headers={"Range": "bytes=0-0"}) as r:
            total = r.headers.get("Content-Range", "").rpartition("/")[2]
            final = r.geturl()
            if _status(r) != 206 or not total.isdigit():
                raise Refused(f"{self._name[:200]}: the Hub gave no ranged read")
        if int(total) != self.size:
            raise Refused(f"{self._name[:200]}: {total} bytes, not the {self.size} of the tree at the pinned commit")
        if not final.startswith("https://"):
            raise Refused(f"{self._name[:200]}: a redirect that is not https")
        self._url, self._token = final, urllib.parse.urlsplit(final).netloc == urllib.parse.urlsplit(HUB).netloc

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b) -> int:
        if self.pos >= self.size:
            return 0
        a, z = self.pos, min(self.pos + len(b), self.size) - 1
        for attempt in (0, 1):
            try:
                with self._hub._open(self._url, token=self._token, headers={"Range": f"bytes={a}-{z}"}) as r:
                    if _status(r) != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {a}-{z}/"):
                        raise Refused(f"{self._name[:200]}: the range {a}-{z} was not given")
                    data = r.read(z - a + 2)
                break
            except Refused:
                if attempt or self._token:
                    raise
                self._locate()
        if len(data) != z - a + 1:
            raise Refused(f"{self._name[:200]}: the range {a}-{z} gave {len(data)} bytes")
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


class _S3Ranged(io.RawIOBase):
    """Range requests of one object of a public S3 bucket (Pinned.s3_ranged)."""

    def __init__(self, s3, bucket: str, key: str, etag: str, size: int):
        super().__init__()
        self._s3, self._bucket, self._key, self._etag = s3, bucket, key, etag
        self.size, self.pos, self._name = size, 0, f"s3://{bucket}/{key}"

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b) -> int:
        if self.pos >= self.size:
            return 0
        a, z = self.pos, min(self.pos + len(b), self.size) - 1
        try:
            r = self._s3.get_object(
                Bucket=self._bucket, Key=self._key, IfMatch=f'"{self._etag}"', Range=f"bytes={a}-{z}"
            )
        except Exception as e:  # noqa: BLE001  botocore's error
            code = error_code(e)
            if code in ("PreconditionFailed", "412", "NoSuchKey", "404", "InvalidRange", "416"):
                raise Refused(f"{self._name[:200]}: not the pinned object ({code})") from None
            raise
        body = r["Body"]
        try:
            if r.get("ContentRange") != f"bytes {a}-{z}/{self.size}":
                raise Refused(f"{self._name[:200]}: the range {a}-{z} of the pinned {self.size} bytes was not given")
            data = body.read(z - a + 2)
        finally:
            close = getattr(body, "close", None)
            if close:
                close()
        if len(data) != z - a + 1:
            raise Refused(f"{self._name[:200]}: the range {a}-{z} gave {len(data)} bytes")
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def fetched(adapter, pins: dict, token=None, opener=None, index_dir=None):
    """The origin of a fetched adapter: Hub for an hf:// upstream, else Pinned with its release index in index_dir."""
    if adapter.upstream.startswith(HUB_SCHEME):
        return Hub(pins, adapter.upstream, getattr(adapter, "repos", {}), token, opener)
    name = getattr(adapter, "index", "")
    return Pinned(pins, adapter.upstream, os.path.join(index_dir or HERE, name) if name else "")


# --- the listing of a staged origin ---------------------------------------------------------------------------------
class Listing:
    """The names and sizes under a staged origin: list(prefix, delimiter) -> ({name: bytes}, [sub-folders ending in
    /]). Listing.local lists a folder for pai data stage: it follows no link and leaves out a file that is not
    regular."""

    def __init__(self, lister, where: str):
        self._lister, self.where = lister, where

    def list(self, prefix: str = "", delimiter: bool = False) -> tuple:
        return self._lister(prefix, delimiter)

    @classmethod
    def s3(cls, s3, bucket: str, source: str):
        root = L.origin_key(source, "")

        def lister(prefix: str, delimiter: bool) -> tuple:
            files, folders = {}, []
            kw = {"Bucket": bucket, "Prefix": root + prefix, **({"Delimiter": "/"} if delimiter else {})}
            while True:
                r = s3.list_objects_v2(**kw)
                files.update({o["Key"][len(root) :]: o["Size"] for o in r.get("Contents") or ()})
                folders += [c["Prefix"][len(root) :] for c in r.get("CommonPrefixes") or ()]
                if not r.get("IsTruncated"):
                    return files, folders
                kw["ContinuationToken"] = r["NextContinuationToken"]

        return cls(lister, f"s3://{bucket}/{root}")

    @classmethod
    def local(cls, root):
        root = Path(root)

        def lister(prefix: str, delimiter: bool) -> tuple:
            files, folders = {}, []
            base = root / prefix if prefix else root
            if base.is_symlink() or not base.is_dir():
                return files, folders
            for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
                rel = Path(dirpath).relative_to(root).as_posix()
                rel = "" if rel == "." else rel + "/"
                if delimiter:
                    folders += [rel + d + "/" for d in sorted(dirnames) if not os.path.islink(os.path.join(dirpath, d))]
                for f in sorted(filenames):
                    if stat.S_ISREG(os.lstat(os.path.join(dirpath, f)).st_mode):
                        files[rel + f] = os.lstat(os.path.join(dirpath, f)).st_size
                if delimiter:
                    break
            return files, folders

        return cls(lister, str(root))


def _member_ok(name: str) -> bool:
    p = PurePosixPath(name)
    return bool(name) and not p.is_absolute() and ".." not in p.parts and "\\" not in name and "\0" not in name


def extract(tar: tarfile.TarFile, dest, want=None) -> list:
    """Extracts under dest the regular files of tar (also a stream "r|gz") that want(name) takes, and returns their
    names. Refused for a member name that is absolute or has '..'; links and devices are skipped."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for m in tar:
        if not _member_ok(m.name):
            raise Refused(f"archive member {m.name[:120]!r}: an absolute name or '..'")
        if not m.isfile() or (want is not None and not want(m.name)):
            continue
        tar.extract(m, dest, filter="data")
        out.append(m.name)
    return out
