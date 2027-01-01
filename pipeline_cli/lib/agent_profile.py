"""The operator's profile of the agent guard's auto mode, its budget state and its audit log (agent-autonomy D6, D12).
The checks come from tools/agent_autonomy.py, so the CLI writes only a profile that the guard accepts. Only the
operator writes it: the guard denies agents a CLI call with --yes in every mode."""

from __future__ import annotations

import functools
import importlib.machinery
import importlib.util
import json
import os
import stat
import tempfile
from collections.abc import Mapping

from pipeline_cli.core import repo
from pipeline_cli.core.errors import BadKey, NotFound

MODULE = "tools/agent_autonomy.py"
EMPTY = {"version": 1, "max_job_hours": 0, "otherwise": "deny", "allow": []}


class _SourceOnly(importlib.machinery.SourceFileLoader):
    """Compile the source at each load: a .pyc in tools/__pycache__/ cannot stand in for the module."""

    def get_code(self, fullname):
        path = self.get_filename(fullname)
        return self.source_to_code(self.get_data(path), path)


@functools.cache
def autonomy():
    path = repo.ROOT / MODULE
    if not path.is_file():
        raise RuntimeError(f"{path} not found: run the CLI from the checkout (pip install -e .)")
    loader = _SourceOnly("pipeline_cli._agent_autonomy", str(path))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


def _checked(fn, *args):
    """fn(*args) with the module's ProfileError as BadKey."""
    try:
        return fn(*args)
    except autonomy().ProfileError as e:
        raise BadKey(str(e)) from None


def paths(env: Mapping[str, str] | None = None) -> dict[str, str]:
    m, env = autonomy(), os.environ if env is None else env
    state = m.state_dir(env)
    return {
        "profile": m.profile_path(env),
        "state": os.path.join(state, m.STATE_NAME),
        "audit": os.path.join(state, m.AUDIT_NAME),
    }


def read_raw(path: str) -> dict | None:
    """The profile as written, or None. BadKey when the guard's own read_profile refuses it."""
    if not os.path.lexists(path):
        return None
    _checked(autonomy().read_profile, path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def status(env: Mapping[str, str] | None = None) -> dict:
    p = paths(env)
    out = {**p, "valid": False, "error": None, "profile_data": None, "sessions": {}}
    try:
        out["profile_data"] = read_raw(p["profile"])
        out["valid"] = out["profile_data"] is not None
        if out["profile_data"] is None:
            out["error"] = f"there is no profile {p['profile']}"
    except BadKey as e:
        out["error"] = str(e)
    try:
        with open(p["state"], encoding="utf-8") as f:
            out["sessions"] = json.load(f).get("sessions") or {}
    except (OSError, ValueError, AttributeError):
        pass
    return out


def _copy(data: dict | None) -> dict:
    return json.loads(json.dumps(data or EMPTY))


def allow(data: dict | None, command: str, regions: list[str], max_starts: int, job_hours: float) -> dict:
    """The profile with `command` added or replaced. The guard's check refuses a command in or under NEVER."""
    out = _copy(data)
    out["allow"] = [e for e in out["allow"] if e.get("command") != command]
    out["allow"].append(
        {"command": command, "regions": sorted(set(regions)), "max_starts": max_starts, "job_hours": job_hours}
    )
    out["allow"].sort(key=lambda e: e["command"])
    _checked(autonomy().validate, out)
    return out


def remove(data: dict | None, command: str) -> dict:
    out = _copy(data)
    left = [e for e in out["allow"] if e.get("command") != command]
    if len(left) == len(out["allow"]):
        raise NotFound(f"`{command}` is not in the profile")
    out["allow"] = left
    _checked(autonomy().validate, out)
    return out


def set_limits(data: dict | None, max_job_hours: float | None, otherwise: str | None) -> dict:
    out = _copy(data)
    if max_job_hours is not None:
        out["max_job_hours"] = max_job_hours
    if otherwise is not None:
        out["otherwise"] = otherwise
    _checked(autonomy().validate, out)
    return out


def blocked(data: dict) -> list[str]:
    """The commands whose job_hours alone are above max_job_hours: auto can never start them."""
    return [e["command"] for e in data["allow"] if e["job_hours"] > data["max_job_hours"]]


def write(path: str, data: dict) -> dict:
    """Write the profile as the guard reads it (private folders, a 0600 file, one rename), and return it read back."""
    m = autonomy()
    _checked(m.validate, data)
    folder = os.path.dirname(path)
    m.no_link(folder)
    for f in (os.path.dirname(folder), folder):
        os.makedirs(f, mode=0o700, exist_ok=True)
        info = os.lstat(f)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
            raise BadKey(f"{f} is not a folder of the user's own")
        os.chmod(f, 0o700)
    fd, tmp = tempfile.mkstemp(prefix=".autonomy-", suffix=".json", dir=folder)  # mode 0600, O_EXCL
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.lexists(tmp):
            os.unlink(tmp)
        raise
    return read_raw(path)


def audit(path: str, last: int, session: str | None = None) -> list[dict]:
    """The last `last` audit rows (of one session), oldest first. A line that does not parse is left out."""
    rows = []
    try:
        # a byte that is not UTF-8 spoils only its line
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and (session is None or row.get("session_id") == session):
                    rows.append(row)
    except FileNotFoundError:
        return []
    return rows[-last:] if last > 0 else rows
