#!/usr/bin/env python3
"""prepare.py: the steps of scripts/run_alpasim_env.sh before the environment starts (standard library only; loaded
by path; `compose` also needs PyYAML, so the runner runs it with the python of AlpaSim's venv).

  python3 -I prepare.py scene-check <layout.py> <bucket> <nurec run ID>...
      Operator data only (docs/design/byo-models.md D1): the run walk of scripts/lineage/sources.py over the run.json
      files of each NuRec run and the runs that its data came from (aws s3 cp, the runner's or the operator's
      credentials). Exit 2 with the reason of the first scene that is PhysicalAI-AV data, names it, or does not read.
  python3 -I prepare.py cameras <scene.usdz> <camera>[,<camera>...]
      The wizard override that renders each camera at its size in the scene's rig (camera_calibrations of
      rig_trajectories.json). Exit 2 with the scene's cameras when it lacks one.
  python3 -I prepare.py reward <terms file> <sha256> <terms.json>
      The checked terms of a reward file (core.reward_terms: no distance_to_gt) to terms.json; prints the canonical
      terms and their sha256. Exit 2 with the reason.
  python3 -I prepare.py scenes <scenes.json>
      The scenes of the environment from stdin lines <scene_id> <nurec run> <start µs or AUTO> <min start µs>
      (tab-separated).
      AUTO (null in the JSON): the runtime picks the start (policy_start_us AUTO, the only start of a local USDZ).
  python -I prepare.py compose <docker-compose.yaml> <out.yaml> <runtime port> <scenes folder> <AlpaSim src folder>
      The wizard's compose with each ports: entry on 127.0.0.1 only and the scene data, the ego
      hoods and the code that the host runs (AlpaSim's src/, plugins/ and .venv, the environment's code) read-only:
      refused when a service shares a namespace of the host (network_mode, pid, ipc, uts, userns_mode, cgroup) or a
      network that is not a bridge, an entry names another address or a range, the runtime does not publish its port,
      the scene data is another folder than the scenes of the launch, or a service still mounts that code writable.

It runs on Python 3.9 and newer (the operator's python3 runs prepare.py and its reward check).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAMERA_RE = re.compile(r"[a-z0-9][a-z0-9_]{0,63}")
SCENE_RE = re.compile(r"[A-Za-z0-9._-]{1,128}")
RUN_RE = re.compile(r"[0-7][0-9a-hjkmnp-tv-z]{25}")
# AlpaSim's default camera timing (base_config.yaml runtime.simulation_config.cameras at ALPASIM_REF)
FRAME_INTERVAL_US, SHUTTER_US = 100_000, 30_000
MAX_CAMERAS = 8
# A ports: entry of the wizard's compose: <port>:<port> or <port>
PORT_ENTRY = re.compile(r"([0-9]{1,5})(?::([0-9]{1,5}))?")
# Shared namespaces are refused: every service stays on the bridge network (use_localhost stays false)
NAMESPACE_KEYS = ("network_mode", "pid", "ipc", "uts", "userns_mode", "cgroup")
# Read-only: the trainer's poses reach the renderer (services.*.volumes of base_config.yaml at ALPASIM_REF)
SCENE_DATA, EGO_HOODS = "/mnt/nre-data", "/mnt/ego-hoods"
# The aws CLI's error for a missing key (as scripts/nurec_serve/scenes.py reads it)
S3_MISSING = re.compile(r"An error occurred \((?:404|NoSuchKey|NotFound)\)")


class Refused(Exception):
    pass


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def scene_refusal(run_id: str, layout, read_json) -> str | None:
    """Why the scene of NuRec run run_id may not go to a trainer outside the account (sources.reason of the walk over
    run.json files), or None for operator data. read_json(key) -> the parsed run.json of the artifacts bucket, or
    None when it is not there."""
    src = _load("_pai_env_sources", HERE.parent / "lineage" / "sources.py")

    def read(stage: str, rid: str):
        if layout.stage_bucket(stage) in ("restricted", "datalake"):
            return None  # another bucket: the key that leads to it names its source
        # A stage without a run folder in the artifacts bucket gives no key: the walk refuses it (fail closed)
        return None, read_json(layout.run_prefix(stage, rid, "artifacts") + "run.json")

    return src.reason(src.ancestors("nurec", run_id, read))


def s3_json(bucket: str):
    """read_json over `aws s3 cp s3://<bucket>/<key> <a temporary file>`: None when there is no such key. Any other
    failure (credentials, access, network) raises OSError, so the walk names a read that failed (fail closed)."""

    def read(key: str):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run.json"
            r = subprocess.run(  # noqa: S603  (a fixed argv: the aws CLI reads one key)
                ["aws", "s3", "cp", f"s3://{bucket}/{key}", str(out), "--quiet"],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if r.returncode and not S3_MISSING.search(r.stderr or ""):
                raise OSError(f"aws s3 cp s3://{bucket}/{key}: {(r.stderr or '').strip()[-200:] or r.returncode}")
            if r.returncode or not out.is_file():
                return None
            try:
                return json.loads(out.read_bytes()[: 1 << 20])
            except ValueError:
                return {"_unreadable": True}

    return read


def camera_sizes(usdz: str) -> dict:
    """{logical camera name: (width, height)} of the scene's rig."""
    with zipfile.ZipFile(usdz) as z:
        rig = json.loads(z.read("rig_trajectories.json"))
    out = {}
    for c in (rig.get("camera_calibrations") or {}).values():
        try:
            w, h = (int(v) for v in c["camera_model"]["parameters"]["resolution"])
        except (KeyError, TypeError, ValueError):
            continue
        name = c.get("logical_sensor_name")
        if isinstance(name, str) and 0 < w <= 16384 and 0 < h <= 16384:
            out.setdefault(name, (w, h))
    return out


def cameras_override(names: list, sizes: dict) -> str:
    """runtime.simulation_config.cameras=[…]: each camera at its size, with AlpaSim's default timing."""
    bad = [n for n in names if not CAMERA_RE.fullmatch(n)]
    if bad or not 1 <= len(names) <= MAX_CAMERAS or len(set(names)) != len(names):
        raise Refused(f"CAMERAS: 1 to {MAX_CAMERAS} different camera names of [a-z0-9_] (got {','.join(names)[:200]})")
    missing = [n for n in names if n not in sizes]
    if missing:
        raise Refused(
            f"the scene has no camera {', '.join(missing)} (its cameras: {', '.join(sorted(sizes)) or 'none'})"
        )
    items = [
        f"{{logical_id:{n},height:{sizes[n][1]},width:{sizes[n][0]},"
        f"frame_interval_us:{FRAME_INTERVAL_US},shutter_duration_us:{SHUTTER_US}}}"
        for n in names
    ]
    return "runtime.simulation_config.cameras=[" + ",".join(items) + "]"


def _below(path: str, folder: str) -> bool:
    """path is folder or a path in it (both absolute and normalised)."""
    return path == folder or path.startswith(folder.rstrip("/") + "/")


def _mount(name: str, v) -> tuple | None:
    """(host folder, container path, read-only) of one volume entry of a service, in the forms of the compose file:
    <host>:<container>[:<options>] (options comma-separated) or a long entry of type bind. None for a volume of the
    container only (<container>). Refused for another form or type, and for a host folder that is not an absolute
    path (a named volume can bind any folder) or that compose interpolates ($)."""
    if isinstance(v, str):
        parts = v.split(":", 2)
        if len(parts) < 2:
            return None
        options = parts[2].split(",") if len(parts) == 3 else []
        host, target, ro = parts[0], parts[1], "ro" in options and "rw" not in options
    elif isinstance(v, dict) and v.get("type") == "bind" and isinstance(v.get("source"), str) and "target" in v:
        host, target, ro = v["source"], str(v["target"]), v.get("read_only") is True
    else:
        raise Refused(f"service {name}: volume {str(v)[:80]!r} (only <host>:<container>[:<options>] or type bind)")
    if not host.startswith("/") or "$" in host:
        raise Refused(f"service {name}: volume {str(v)[:80]!r} (a host folder by its absolute path only, without $)")
    return host, target, ro


def _read_only(v):
    """The volume entry v (a host mount of _mount) read-only: <host>:<container>:ro, or read_only: true."""
    if isinstance(v, dict):
        return {**v, "read_only": True}
    return ":".join(v.split(":", 2)[:2]) + ":ro"


def read_only_mounts(name: str, volumes, scenes: str, src: str) -> list:
    """The volumes of one service with the scene data, the ego hoods and the code that the host runs (code_folders,
    also a folder in them) read-only: every service mounts AlpaSim's src/ and plugins/ at /repo/src and /repo/plugins
    (services.*.volumes of base_config.yaml at ALPASIM_REF), and server.py on the host runs in their venv and imports
    alpasim_grpc from that checkout (docs/design/byo-models.md D11). Refused for a
    volume that _mount refuses, scene data from another folder than `scenes` (such as the shared scene cache), also a
    mount below the scene data (the renderer finds every USDZ under it), and `scenes` or a folder in it at another
    mount point. `src` is absolute and without links (os.path.realpath)."""
    if not isinstance(volumes, list):
        raise Refused(f"service {name}: volumes is not a list")
    out = []
    for v in volumes:
        m = _mount(name, v)
        if m is None:
            out.append(v)  # no host folder
            continue
        host, target = os.path.abspath(m[0]), m[1].rstrip("/")
        if (_below(target, SCENE_DATA) or _below(host, scenes)) and (target != SCENE_DATA or host != scenes):
            raise Refused(f"service {name}: volume {str(v)[:120]!r} (the scene data is {scenes}:{SCENE_DATA} only)")
        real = os.path.realpath(host)
        ro = target in (SCENE_DATA, EGO_HOODS) or any(_below(real, c) for c in code_folders(src))
        out.append(_read_only(v) if ro else v)
    return out


def code_folders(src: str) -> tuple:
    """The code that server.py on the host runs after the services start: AlpaSim's src/ and the plugins/ next to it
    (members of the uv workspace; every service mounts them at /repo/src and /repo/plugins at ALPASIM_REF), the .venv
    next to them that it runs in, and the runner's copy of scripts/ that holds server.py and core.py (the folder above
    this file)."""
    root = os.path.dirname(src)
    return src, os.path.join(root, "plugins"), os.path.join(root, ".venv"), str(HERE.parent)


def writable_mounts(services: dict, folder: str) -> list:
    """The volumes of the services that mount `folder`, a folder in it or a folder that holds it without read-only,
    as "<service>: <volume>"."""
    out, folder = [], os.path.realpath(folder)
    for name, svc in services.items():
        for v in svc.get("volumes") or []:
            m = _mount(name, v)
            if m is None or m[2]:
                continue
            host = os.path.realpath(m[0])
            if _below(host, folder) or _below(folder, host):
                out.append(f"{name}: {str(v)[:120]}")
    return out


def checked_compose(doc: dict, runtime_port: int, scenes: str, src: str) -> dict:
    """The compose document with each ports: entry as 127.0.0.1:<port>:<port>, and the scenes of the launch and
    AlpaSim's src/ read-only (read_only_mounts). Refused for a namespace of the host (NAMESPACE_KEYS), a network that is
    not a bridge network of the file, an entry with an address, a range or two different ports, a runtime that does
    not publish runtime_port, and a service that still mounts src (or a folder that holds it) writable."""
    services = doc.get("services") if isinstance(doc, dict) else None
    if not isinstance(services, dict) or not services:
        raise Refused("the compose file has no services")
    nets = doc.get("networks") or {}
    if not isinstance(nets, dict) or any(
        not isinstance(n, dict) or n.get("driver") != "bridge" or "external" in n or "name" in n for n in nets.values()
    ):
        raise Refused("networks: only bridge networks that the compose file makes")
    scenes, src = os.path.abspath(scenes), os.path.realpath(src)
    published = set()
    for name, svc in services.items():
        if not isinstance(svc, dict):
            raise Refused(f"service {name}: not a mapping")
        for key in NAMESPACE_KEYS:
            if key in svc:
                raise Refused(f"service {name}: {key} {str(svc[key])[:40]!r} (the bridge network only)")
        joined = svc.get("networks", [])
        if not isinstance(joined, (list, dict)) or any(n not in nets for n in joined):
            raise Refused(f"service {name}: networks {str(joined)[:80]!r} (the bridge networks of the file only)")
        if "volumes" in svc:
            svc["volumes"] = read_only_mounts(name, svc["volumes"], scenes, src)
        ports = svc.get("ports")
        if ports is None:
            continue
        if not isinstance(ports, list):
            raise Refused(f"service {name}: ports is not a list")
        out = []
        for p in ports:
            m = PORT_ENTRY.fullmatch(str(p))
            if not m or (m.group(2) and m.group(1) != m.group(2)):
                raise Refused(f"service {name}: port entry {str(p)[:40]!r} (only <port>:<port> or <port>)")
            out.append(f"127.0.0.1:{m.group(1)}:{m.group(1)}")
            published.add(int(m.group(1)))
        svc["ports"] = out
    held = [h for c in code_folders(src) for h in writable_mounts(services, c)]
    if held:
        raise Refused(
            f"a writable mount of AlpaSim's src/, plugins/ or .venv next to {src}, or of the environment's code "
            f"({'; '.join(held)[:240]}): server.py on the host runs that code, so every service mounts it read-only"
        )
    if runtime_port not in published:
        raise Refused(f"no service publishes the runtime's port {runtime_port} (wizard.run_mode=SERVER)")
    return doc


def scenes_json(lines) -> list:
    out = []
    for line in lines:
        if not line.strip():
            continue
        f = line.rstrip("\n").split("\t")
        if (
            len(f) != 4
            or not SCENE_RE.fullmatch(f[0])
            or not RUN_RE.fullmatch(f[1])
            or not (f[2] == "AUTO" or f[2].isdigit())
            or not f[3].isdigit()
        ):
            raise Refused(
                f"scenes: a line of <scene_id> <nurec run> <start µs or AUTO> <min start µs> (got {line[:120]!r})"
            )
        start = None if f[2] == "AUTO" else int(f[2])
        out.append({"scene": f[0], "nurec_run": f[1], "start_us": start, "min_start_us": int(f[3])})
    if not out or len({s["scene"] for s in out}) != len(out):
        raise Refused("scenes: one or more scenes with different scene IDs")
    return out


def main(argv: list | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmd, args = (argv[0], argv[1:]) if argv else ("", [])
    try:
        if cmd == "scene-check" and len(args) >= 3:
            layout = _load("_pai_env_layout", Path(args[0]))
            for rid in args[2:]:
                if not RUN_RE.fullmatch(rid):
                    raise Refused(f"{rid[:40]!r} is not a run ID")
                why = scene_refusal(rid, layout, s3_json(args[1]))
                if why:
                    raise Refused(
                        f"nurec/{rid} is no operator data ({why}): the environment sends frames outside the account, so "
                        "it takes scenes from your drives only (docs/design/byo-models.md D1)"
                    )
                print(f"operator data: nurec/{rid}")
        elif cmd == "cameras" and len(args) == 2:
            try:
                sizes = camera_sizes(args[0])
            except (OSError, KeyError, ValueError, zipfile.BadZipFile) as e:
                raise Refused(f"cannot read the cameras of the scene's rig ({type(e).__name__})") from None
            print(cameras_override([n for n in args[1].split(",") if n], sizes))
        elif cmd == "reward" and len(args) == 3:
            core = _load("_pai_env_core", HERE / "core.py")
            rw = core.reward_module()
            try:
                terms = core.reward_terms(Path(args[0]).read_bytes()[: rw.MAX_BYTES + 1], args[1])
            except rw.Refused as e:
                raise Refused(f"reward: {e}") from None
            text = rw.canonical(terms)
            Path(args[2]).write_text(text, encoding="utf-8")
            print(text)
            print(hashlib.sha256(text.encode("utf-8")).hexdigest())
        elif cmd == "scenes" and len(args) == 1:
            Path(args[0]).write_text(json.dumps(scenes_json(sys.stdin)), encoding="utf-8")
        elif cmd == "compose" and len(args) == 5 and args[2].isdigit():
            import yaml  # AlpaSim's venv has it: the wizard writes the file with it

            doc = yaml.safe_load(Path(args[0]).read_text(encoding="utf-8"))
            Path(args[1]).write_text(
                yaml.safe_dump(checked_compose(doc, int(args[2]), args[3], args[4]), sort_keys=False), encoding="utf-8"
            )
            print(
                "compose: every published port on 127.0.0.1, the scenes of the launch and AlpaSim's src/ read-only "
                f"({args[1]})"
            )
        else:
            print(__doc__.split("\n\n")[1], file=sys.stderr)
            return 2
    except Refused as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
