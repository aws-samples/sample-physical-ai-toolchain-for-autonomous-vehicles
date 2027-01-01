"""The local UI's disk cache of values that no longer change in AWS (lib/store.py's Ttl decides which). One JSON file a
key (no pickle), 0600 in the user's 0700 folders, under a sha256 of the account so the account ID is in no path. An
unsafe folder turns the cache off."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import pathlib
import secrets
import shutil
import stat
import threading
import time

ENV = "PAI_UI_DISK_CACHE"  # 0, false, off or no: memory only
VERSION = 1
ENTRY_MAX = 2 << 20  # bytes of one file; a larger value stays in memory only
SIZE_MAX = 256 << 20  # bytes of one folder; past it the oldest files go, down to PRUNE_TO of it
PRUNE_TO = 0.8
AGE_MAX_S = 30 * 86400  # a file is read from AWS again after this, also when nothing changed
PRUNE_EVERY_S = 3600
TMP_STALE_S = 3600  # a temporary file this old is a write that stopped
CACHEDIR_TAG = (
    b"Signature: 8a477f597d28d172789f06886806bc55\n# The disk cache of pai ui: delete the folder to empty it\n"
)


class Unsafe(OSError):
    """A cache folder that this user may not trust: a link, another owner, open to others."""


def enabled(environ=None) -> bool:
    value = (os.environ if environ is None else environ).get(ENV, "")
    return value.strip().lower() not in ("0", "false", "off", "no")


def base(environ=None) -> pathlib.Path:
    """${XDG_CACHE_HOME:-~/.cache}/pai/ui (XDG_CACHE_HOME counts only as an absolute path, as the spec says)."""
    env = os.environ if environ is None else environ
    xdg = env.get("XDG_CACHE_HOME") or ""
    root = pathlib.Path(xdg) if os.path.isabs(xdg) else pathlib.Path.home() / ".cache"
    return root / "pai" / "ui"


def folder_for(account: str, regions, environ=None) -> pathlib.Path:
    """The folder of one account and its regions (GPU first)."""
    names = list(dict.fromkeys(r for r in regions if r))
    if not account or not names:
        raise ValueError("an account and a region are needed")
    return base(environ) / hashlib.sha256(account.encode()).hexdigest()[:16] / "+".join(names)


def _key_text(key) -> str | None:
    try:
        return json.dumps(key, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError):
        return None


class DiskCache:
    """Entries by a JSON-able key. Thread-safe, and safe for two `pai ui` processes: either one's copy of a value that
    no longer changes is right."""

    def __init__(self, folder, *, root=None, size_max: int = SIZE_MAX, age_max: float = AGE_MAX_S, clock=time.time):
        """root: the level above folder from which each folder is the cache's own and checked."""
        if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "getuid"):
            raise Unsafe("this system has no O_NOFOLLOW or user IDs")
        self.folder = pathlib.Path(folder)
        root = pathlib.Path(root) if root is not None else self.folder
        parts = self.folder.relative_to(root).parts  # ValueError: a root that is not above the folder
        self._levels = [root, *(root.joinpath(*parts[: i + 1]) for i in range(len(parts)))]
        self.size_max, self.age_max, self._clock = size_max, age_max, clock
        self._lock = threading.Lock()
        self._subs: set[str] = set()  # the checked <2 hex> folders
        self._written = 0  # bytes written since the last prune
        self._pruned_at = -math.inf
        self._pruning = False
        self._make()

    # --- folders -------------------------------------------------------------------------------------------------
    def _check(self, path: pathlib.Path) -> None:
        """Make or check a cache folder: Unsafe for a link, a non-folder or another owner. A wider mode becomes 0700."""
        with contextlib.suppress(FileExistsError):
            os.mkdir(path, 0o700)
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
            raise Unsafe(f"{path}: not a folder of this user")
        if st.st_mode & 0o077:
            os.chmod(path, 0o700)  # checked above: a folder, not a link (Linux has no lchmod)
            if os.lstat(path).st_mode & 0o077:
                raise Unsafe(f"{path}: open to other users")

    def _make(self) -> None:
        self._levels[0].parent.mkdir(parents=True, exist_ok=True)
        for path in self._levels:
            self._check(path)
        with self._lock:
            self._subs.clear()
        tag = self.folder / "CACHEDIR.TAG"  # backup tools leave the folder out
        if not tag.exists():
            with contextlib.suppress(OSError):
                self._write(tag, CACHEDIR_TAG)

    def _sub(self, name: str) -> pathlib.Path:
        sub = self.folder / name[:2]
        with self._lock:
            known = name[:2] in self._subs
        if not known:
            if not self.folder.is_dir():  # another pai ui's Refresh moved it away
                self._make()
            self._check(sub)
            with self._lock:
                self._subs.add(name[:2])
        return sub

    def _path(self, ktext: str) -> pathlib.Path:
        name = hashlib.sha256(ktext.encode()).hexdigest()
        return self.folder / name[:2] / f"{name}.json"

    @staticmethod
    def _write(path: pathlib.Path, data: bytes) -> None:
        """data into path at once: a new 0600 file beside it (never through a link), then os.replace."""
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    # --- entries -------------------------------------------------------------------------------------------------
    def get(self, key):
        """(value, age in seconds, ttl) of the key's file, ttl math.inf for a value kept for good; None for a miss."""
        ktext = _key_text(key)
        if ktext is None:
            return None
        path = self._path(ktext)
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError:
            return None
        try:
            with os.fdopen(fd, "rb") as f:
                st = os.fstat(f.fileno())
                ok = stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid() and st.st_size <= ENTRY_MAX
                data = f.read(ENTRY_MAX + 1) if ok else b""
        except OSError:
            return None
        try:
            doc = json.loads(data) if ok else None
        except ValueError:
            doc = None
        written, ttl = (doc.get("written"), doc.get("ttl")) if isinstance(doc, dict) else (None, None)
        if (
            not isinstance(doc, dict)
            or doc.get("v") != VERSION
            or doc.get("key") != ktext
            or "value" not in doc
            or not isinstance(written, (int, float))
            or not (ttl is None or isinstance(ttl, (int, float)))
        ):
            self._unlink(path)
            return None
        age = max(0.0, self._clock() - written)
        if age > self.age_max:
            self._unlink(path)
            return None
        return doc["value"], age, math.inf if ttl is None else float(ttl)

    def put(self, key, value, ttl: float) -> bool:
        """Keep value for key, ttl math.inf for good. False when it is not JSON, too large or not written: it then stays
        in memory only."""
        ktext = _key_text(key)
        if ktext is None:
            return False
        try:
            doc = {"v": VERSION, "key": ktext, "written": self._clock(), "ttl": None if ttl == math.inf else ttl}
            data = json.dumps({**doc, "value": value}, separators=(",", ":"), allow_nan=False).encode()
        except (TypeError, ValueError):
            return False
        if len(data) > ENTRY_MAX:
            return False
        path = self._path(ktext)
        for attempt in (1, 2):
            try:
                self._sub(path.parent.name)
                self._write(path, data)
                break
            except FileNotFoundError:  # another pai ui's Refresh moved the folder: once more
                with self._lock:
                    self._subs.clear()
                if attempt == 2:
                    return False
            except OSError:
                return False
        with self._lock:
            self._written += len(data)
        self.prune_soon()
        return True

    def delete(self, key) -> None:
        ktext = _key_text(key)
        if ktext is not None:
            self._unlink(self._path(ktext))

    @staticmethod
    def _unlink(path: pathlib.Path) -> None:
        with contextlib.suppress(OSError):
            os.unlink(path)

    def clear(self) -> None:
        """Refresh everything: the folder moves aside at once, and a background thread deletes it."""
        trash = self.folder.with_name(f".trash-{self.folder.name}-{secrets.token_hex(4)}")
        try:
            os.rename(self.folder, trash)
        except FileNotFoundError:
            trash = None
        except OSError:
            trash = None
            shutil.rmtree(self.folder, ignore_errors=True)
        self._make()
        if trash is not None:
            threading.Thread(target=shutil.rmtree, args=(trash, True), name="disk-cache-clear", daemon=True).start()

    # --- size and age --------------------------------------------------------------------------------------------
    def prune_soon(self) -> None:
        """prune() in a background thread, at most once in PRUNE_EVERY_S or after SIZE_MAX / 8 written bytes."""
        with self._lock:
            due = self._clock() - self._pruned_at > PRUNE_EVERY_S or self._written > self.size_max // 8
            if self._pruning or not due:
                return
            self._pruning = True
        threading.Thread(target=self._prune_bg, name="disk-cache-prune", daemon=True).start()

    def _prune_bg(self) -> None:
        try:
            self.prune()
        finally:
            with self._lock:
                self._pruning = False

    def prune(self) -> None:
        """Delete old files, stale temporary files and clear()'s trash, then past size_max the oldest files."""
        now = self._clock()
        with self._lock:
            self._pruned_at, self._written = now, 0
        files, total = [], 0
        for sub in _entries(self.folder):
            if len(sub.name) != 2 or not sub.is_dir() or sub.is_symlink():
                continue
            for f in _entries(sub):
                try:
                    st = f.lstat()
                except OSError:
                    continue
                if f.name.endswith(".tmp"):
                    if now - st.st_mtime > TMP_STALE_S:
                        self._unlink(f)
                elif now - st.st_mtime > self.age_max:
                    self._unlink(f)
                else:
                    files.append((st.st_mtime, st.st_size, f))
                    total += st.st_size
        if total > self.size_max:
            for _, size, f in sorted(files, key=lambda x: x[0]):
                self._unlink(f)
                total -= size
                if total <= self.size_max * PRUNE_TO:
                    break
        for old in _entries(self.folder.parent):
            if old.name.startswith(".trash-") and old.is_dir() and not old.is_symlink():
                shutil.rmtree(old, ignore_errors=True)


def _entries(path: pathlib.Path) -> list[pathlib.Path]:
    try:
        return list(path.iterdir())
    except OSError:
        return []
