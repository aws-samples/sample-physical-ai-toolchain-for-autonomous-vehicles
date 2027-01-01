#!/usr/bin/env python3
"""driver_plugin.py — checks of an AlpaSim custom driver (launch alpasim --driver-plugin …) for driver_plugin.sh.

The top level uses the standard library only, so it runs on python3.10 of the GPU instance, in the alpasim-base venv
and in the wizard venv. Only the subcommands that need them import PyYAML (configs) and omegaconf / alpasim_driver
(driver-check).

  validate                     Check the values (environment variables). The rules are the same as
                               alpasim_plugin_errors / check_locations of stacks/sfn_runner/stages.py, and Batch is
                               refused. tests/test_alpasim_plugins.py compares both on the same inputs.
  wheel-name <file>            Check that the wheel file name (PEP 427) and its tags run on alpasim-base
                               (CPython 3.12, Linux x86_64, glibc 2.35).
  inspect <whl> --out <json>   Check the wheel content (paths, RECORD sha256, METADATA, entry_points.txt, the names and
                               modules of alpasim.post_eval). Write the result as JSON.
  requirements <file>          Check the format of <wheel stem>.requirements.txt (only name==version + --hash=sha256).
  configs <whl> --info <json> --dest <dir> --driver <name> --pinned-configs <dir> [--driver-pyproject <file>]
                               Extract and check only the YAML of alpasim.configs. It runs no code. Needs PyYAML.
  base-check --info <json> [--requirements <file>]
                               In the alpasim-base venv (docker run --network none): check that the plugin does not
                               overlap the installed distributions, packages and entry points, and that the
                               requirements do not change installed versions. Print the lines to install on stdout.
  compose-check <docker-compose.yaml> --image <derived image>
                               Check the compose file of the wizard dry run: the services that run the derived image
                               must be on a bridge network, without host namespaces, privileges or docker.sock. The
                               IMDS block works only under these conditions. Needs PyYAML.
  driver-check --config <driver-config.yaml> --info <json> --model <model_type>
                               In the derived image (docker run --network none): merge into DriverConfig and import the
                               entry point of the selected model only. No weights, no GPU.
  s3-checksum <ChecksumSHA256> <ChecksumType> <sha256>
                               Compare the full-object S3 SHA256 checksum (base64) with the pinned sha256. Skip (0)
                               when there is no checksum or it is composite.

Exit codes: 0 = pass, 1 = refused (reasons on stderr), 2 = usage error.
"""

from __future__ import annotations

import argparse
import base64
import configparser
import csv
import hashlib
import io
import json
import os
import re
import stat
import sys
import zipfile
from email.parser import HeaderParser
from pathlib import Path

# --- Value rules: the same as stacks/sfn_runner/stages.py (tests/test_alpasim_plugins.py) -----------------------------
PLUGIN_KEYS = (
    "DRIVER_PLUGIN",
    "DRIVER_PLUGIN_SHA256",
    "DRIVER_PLUGIN_REQUIREMENTS_SHA256",
    "DRIVER_WEIGHTS",
    "DRIVER_WEIGHTS_SHA256",
    "DRIVER_DATA",
    "DRIVER_DATA_SHA256",
)
MODELS_PREFIX = "models/alpasim/"
_BUCKET = r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]"
_PLUGIN_DIR = r"[a-z0-9][a-z0-9_-]{0,63}"
# Any depth under models/alpasim/<plugin>/, such as a content-addressed <sha256>/.
_PLUGIN_KEY = rf"s3://{_BUCKET}/models/alpasim/{_PLUGIN_DIR}/(?:[A-Za-z0-9._-]+/)*"
PLUGIN_URI_KEYS = ("DRIVER_PLUGIN", "DRIVER_WEIGHTS", "DRIVER_DATA")
FORMATS = {
    "DRIVER": r"[a-z][a-z0-9_]{1,63}",
    "DRIVER_PLUGIN": rf"{_PLUGIN_KEY}[A-Za-z0-9._-]{{1,200}}\.whl",
    "DRIVER_WEIGHTS": rf"{_PLUGIN_KEY}[A-Za-z0-9._-]+/?",
    "DRIVER_DATA": rf"{_PLUGIN_KEY}[A-Za-z0-9._-]+/?",
    "DRIVER_PLUGIN_SHA256": r"[0-9a-f]{64}",
    "DRIVER_PLUGIN_REQUIREMENTS_SHA256": r"[0-9a-f]{64}",
    "DRIVER_WEIGHTS_SHA256": r"[0-9a-f]{64}",
    "DRIVER_DATA_SHA256": r"[0-9a-f]{64}",
}
# Driver configs of the pinned AlpaSim and stages.DRIVER_TYPES: a plugin needs another name. alpamayo2_edge is also
# this repository's DRIVER name.
BUILTIN_DRIVERS = (
    "vavam",
    "alpamayo1",
    "alpamayo1_5",
    "alpamayo1_5_1cam",
    "alpamayo1_5_cfg_guidance",
    "alpamayo2",
    "alpamayo2_edge",
    "alpamayo2_edge_1cam",
    "a2e_robotics_1cam",
)
# This repository's plugin drivers (scripts/alpasim_a2e*_driver/). Only configs --builtin may use these names.
BUILTIN_PLUGINS = ("alpamayo2_edge", "alpamayo2_edge_1cam", "a2e_robotics_1cam")
# Wizard config names that differ from DRIVER: the pinned AlpaSim ships driver/alpamayo2_edge.yaml, and the wizard
# stops on a config that two providers ship. Same map: DRIVER_PLUGIN_WIZ_DRIVER of driver_plugin.sh.
BUILTIN_PLUGIN_CONFIGS = {"alpamayo2_edge": "pai_alpamayo2_edge"}
RESERVED_DRIVERS = BUILTIN_DRIVERS + ("manual", "vavam_video_model")
# alpasim.models of the pinned AlpaSim and of its example plugins/transfuser_driver. configs also compares them with
# the pinned pyproject.toml, and base-check with the installed entry points.
BUILTIN_MODELS = (
    "alpamayo1",
    "alpamayo1_5",
    "alpamayo1_5_recipes_sft",
    "alpamayo2",
    "alpamayo2_edge",
    "vam",
    "manual",
    "transfuser",
)
SCENE_EDIT_KEYS = ("ASSET_SWAP", "EXCLUDE_OBJECTS", "NAV_TEXT", "ASSET_SWAP_SCALE")

# --- wheel ------------------------------------------------------------------------------------------------------------
# The version has only plugin key characters (plugin_uri_errors): no local version (+) or epoch (!).
WHEEL_NAME = re.compile(
    r"(?P<dist>[A-Za-z0-9](?:[A-Za-z0-9._]*[A-Za-z0-9])?)-(?P<ver>[0-9][A-Za-z0-9_.]*)"
    r"(?:-(?P<build>[0-9][A-Za-z0-9_.]*))?-(?P<py>[a-z0-9_.]+)-(?P<abi>[a-z0-9_.]+)"
    r"-(?P<plat>[a-z0-9_.]+)\.whl"
)
MAX_UNPACKED = 2 * 1024**3  # bytes after unpacking (zip bombs, space in /opt)
MAX_FILES = 50_000
# alpasim.post_eval is this pipeline's hook: driver_plugin.sh runs python -m <module> after the eval.
ENTRY_GROUPS = (
    "alpasim.models",
    "alpasim.configs",
    "alpasim.scorers",
    "alpasim.mpc",
    "alpasim.tools",
    "alpasim.post_eval",
)
_EP_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")
_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
MAX_POST_EVAL = 8
MAX_REQUIREMENTS = 200
_HASH = r"--hash=sha256:[0-9a-f]{64}"
_REQ = re.compile(
    rf"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)==(?P<ver>[A-Za-z0-9.!+_-]+)"
    rf"(?:\s*;\s*(?P<marker>[A-Za-z0-9_ .'\"<>=!~(),-]+?))?(?P<hashes>(?:\s+{_HASH})+)"
)
_YAML_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}\.yaml")
# Only driver.*, runtime.*, eval.* (no host values in the pinned AlpaSim) and wizard.log_level (every AlpaSim driver
# config uses it). Resolvers and other references would copy host values into driver-config.yaml.
_INTERP = re.compile(r"\$\{")
_REF_OK = re.compile(r"\$\{(?:(?:driver|runtime|eval)(?:\.[A-Za-z0-9_]+)+|wizard\.log_level)\}")


def _bad_interpolation(s: str) -> str | None:
    """The first ${…} in s that is not allowed (up to 60 characters). None if there is none."""
    for m in _INTERP.finditer(s):
        if not _REF_OK.match(s, m.start()):
            return s[m.start() : m.start() + 60]
    return None


def norm(name: str) -> str:
    """PEP 503 normalisation, to compare distribution names."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _plat_ok(p: str) -> bool:
    if p in ("any", "manylinux1_x86_64", "manylinux2010_x86_64", "manylinux2014_x86_64"):
        return True
    m = re.fullmatch(r"manylinux_2_(\d+)_x86_64", p)
    return bool(m) and int(m.group(1)) <= 35


def _tag_ok(py: str, abi: str, plat: str) -> bool:
    if not _plat_ok(plat):
        return False
    if abi == "none":
        return py in ("py3", "py312", "cp312")
    if abi == "cp312":
        return py == "cp312"
    if abi == "abi3":
        m = re.fullmatch(r"cp3(\d+)", py)
        return bool(m) and 2 <= int(m.group(1)) <= 12
    return False


def wheel_name_errors(name: str) -> list[str]:
    """Check the file name (PEP 427) and the tags.

    alpasim-base is CPython 3.12, Linux x86_64, glibc 2.35 (Ubuntu 22.04).
    """
    m = WHEEL_NAME.fullmatch(name)
    if not m:
        return [f"{name}: not a wheel file name (PEP 427: <dist>-<version>-<python>-<abi>-<platform>.whl)"]
    tags = [(p, a, pl) for p in m["py"].split(".") for a in m["abi"].split(".") for pl in m["plat"].split(".")]
    if not any(_tag_ok(*t) for t in tags):
        return [
            f"{name}: tags {m['py']}-{m['abi']}-{m['plat']} do not install in alpasim-base (CPython 3.12, Linux "
            "x86_64, glibc 2.35): build py3-none-any, cp312-cp312-manylinux…_x86_64 or cp3x-abi3-manylinux…_x86_64"
        ]
    return []


def _plugin_dir(uri: str) -> str:
    parts = uri.split("/")
    return parts[5] if len(parts) > 5 else ""


def plugin_uri_errors(key: str, uri: str) -> list[str]:
    """The rules for a key under models/alpasim/<plugin>/, with specific reasons (the same as stages.plugin_uri_errors).

    If there is no error here, FORMATS decides.
    """
    if not uri.startswith("s3://"):
        return [f"{key} must be s3://<artifacts-bucket>/models/alpasim/<plugin>/<key>"]
    rest = uri[len("s3://") :]
    err: list[str] = []
    bad = sorted({c for c in rest if not re.fullmatch(r"[A-Za-z0-9._/-]", c)})
    if bad:
        err.append(f"{key}: characters outside [A-Za-z0-9._/-] are not allowed ({''.join(bad)!r})")
    if "//" in rest:
        err.append(f"{key}: empty path segments ('//') are not allowed")
    if ".." in rest or "." in rest.rstrip("/").split("/"):
        err.append(f"{key}: '..' and '.' segments are not allowed")
    if key == "DRIVER_PLUGIN" and uri.endswith("/"):
        err.append("DRIVER_PLUGIN: a trailing '/' is not allowed (the wheel is one object)")
    parts = rest.rstrip("/").split("/")  # <bucket> models alpasim <plugin> <key…>
    if parts[1:3] != ["models", "alpasim"] or len(parts) < 5:
        err.append(f"{key} must be a key under s3://<artifacts-bucket>/models/alpasim/<plugin>/")
    elif not re.fullmatch(_PLUGIN_DIR, parts[3]):
        err.append(f"{key}: the plugin directory {parts[3]!r} must match {_PLUGIN_DIR}")
    return err


def plugin_errors(env: dict[str, str], bucket: str = "", batch: bool = False) -> list[str]:
    """The same checks as stages.validate_params (plugin_uri_errors, formats, '..'), stages.alpasim_plugin_errors and
    check_locations. An empty value means not set."""
    v = {k: (env.get(k) or "") for k in (*PLUGIN_KEYS, "DRIVER", "ALPAGYM_RUN", "SCENE_EDIT", *SCENE_EDIT_KEYS)}
    err: list[str] = []
    bad_uri: set[str] = set()  # show their location reasons only, not the FORMATS regex too
    for k in PLUGIN_URI_KEYS:
        e = plugin_uri_errors(k, v[k]) if v[k] else []
        if e:
            bad_uri.add(k)
            err += e
    for k, fmt in FORMATS.items():
        if v[k] and k not in bad_uri and not re.fullmatch(fmt, v[k]):
            err.append(f"{k}={v[k]!r}: expected {fmt}")
    if err:
        return err
    plugin, drv = v["DRIVER_PLUGIN"], v["DRIVER"]
    if not plugin:
        given = [k for k in PLUGIN_KEYS if v[k]]
        if given:
            err.append(f"{given} need DRIVER_PLUGIN=s3://<artifacts-bucket>/{MODELS_PREFIX}<plugin>/<file>.whl")
        if drv and drv not in BUILTIN_DRIVERS:
            err.append(
                f"DRIVER={drv!r} is not a built-in driver {list(BUILTIN_DRIVERS)} (a plugin driver needs DRIVER_PLUGIN)"
            )
        return err
    if not v["DRIVER_PLUGIN_SHA256"]:
        err.append(
            "DRIVER_PLUGIN needs DRIVER_PLUGIN_SHA256=<64 hex> (sha256sum of the wheel; ALLOW_UNPINNED does "
            "not apply to plugins)"
        )
    if not drv:
        err.append("DRIVER_PLUGIN needs DRIVER=<the driver config name the plugin ships (driver/<name>.yaml)>")
    elif drv in RESERVED_DRIVERS:
        err.append(f"DRIVER={drv!r} is a built-in AlpaSim driver config; a plugin driver needs its own name")
    elif drv.endswith("_configs"):
        err.append(f"DRIVER={drv!r}: names ending in _configs are the camera / simulation part of a driver config")
    err += wheel_name_errors(plugin.rsplit("/", 1)[-1])
    for k in PLUGIN_URI_KEYS[1:]:
        w = v[k]
        if w and _plugin_dir(w) != _plugin_dir(plugin):
            err.append(
                f"{k} must be in the plugin's own directory {MODELS_PREFIX}{_plugin_dir(plugin)}/ (the same "
                "<plugin> as DRIVER_PLUGIN)"
            )
        if v[f"{k}_SHA256"] and (not w or w.endswith("/")):
            err.append(f"{k}_SHA256 pins a single {k} object (not a prefix ending in '/')")
    if v["ALPAGYM_RUN"]:
        err.append("set only one of DRIVER_PLUGIN, ALPAGYM_RUN (AlpaGym weights run in the alpamayo1_5 driver)")
    if v["SCENE_EDIT"] not in ("", "0") or any(v[k] for k in SCENE_EDIT_KEYS):
        err.append(
            "DRIVER_PLUGIN does not combine with SCENE_EDIT (the plugin image starts from the unpatched alpasim-base)"
        )
    if bucket:
        for k in PLUGIN_URI_KEYS:
            if v[k] and not v[k].startswith(f"s3://{bucket}/{MODELS_PREFIX}"):
                err.append(f"{k} must be under s3://{bucket}/{MODELS_PREFIX}")
    if batch:
        err.append("DRIVER_PLUGIN runs on EC2 only (the Batch hosts are shared and cannot block IMDS for the plugin)")
    return err


# --- Wheel content ----------------------------------------------------------------------------------------------------
def _record_hash(data_or_file) -> str:
    h = hashlib.sha256()
    for chunk in iter(lambda: data_or_file.read(1 << 20), b""):
        h.update(chunk)
    return base64.urlsafe_b64encode(h.digest()).rstrip(b"=").decode()


def _module_in(names: set[str], module: str) -> bool:
    p = module.replace(".", "/")
    return (
        f"{p}.py" in names
        or f"{p}/__init__.py" in names
        or any(n.startswith(p + ".") and n.endswith(".so") and "/" not in n[len(p) :] for n in names)
    )


def _runnable_in(names: set[str], module: str) -> bool:
    """True if python -m <module> can run it: <module>.py or <module>/__main__.py.

    An extension module cannot run with -m.
    """
    p = module.replace(".", "/")
    return f"{p}.py" in names or f"{p}/__main__.py" in names


def inspect_wheel(path: str, builtin_models=BUILTIN_MODELS) -> tuple[dict | None, list[str]]:
    """Check the wheel content. Return (info, errors). It only reads the zip content and runs nothing."""
    name = os.path.basename(path)
    err = wheel_name_errors(name)
    if err:
        return None, err
    m = WHEEL_NAME.fullmatch(name)
    fdist, fver = m["dist"], m["ver"]
    top = norm(fdist).replace("-", "_")
    if top in ("sitecustomize", "usercustomize"):
        # site imports these at every interpreter start-up, uv's queries of the venv included
        return None, [f"{name}: a package named {top} runs code at every interpreter start-up"]
    distinfo = f"{fdist}-{fver}.dist-info"
    try:
        zf = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as e:
        return None, [f"{name}: not a zip archive ({e})"]
    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_FILES:
            return None, [f"{name}: {len(infos)} entries (max {MAX_FILES})"]
        names: set[str] = set()
        total = 0
        for zi in infos:
            n = zi.filename
            parts = n.rstrip("/").split("/")
            if n.startswith("/") or "\\" in n or re.match(r"[A-Za-z]:", n) or any(p in ("", ".", "..") for p in parts):
                err.append(f"{n!r}: absolute or relative path in the wheel")
                continue
            if re.search(r"[\x00-\x1f\x7f]", n):
                err.append(f"{n!r}: control characters in a file name")
                continue
            if stat.S_ISLNK(zi.external_attr >> 16):
                err.append(f"{n}: symbolic link in the wheel")
                continue
            if n in names:
                err.append(f"{n}: listed twice in the zip")
            names.add(n)
            if n.endswith("/"):
                continue
            total += zi.file_size
            first = parts[0]
            if first.endswith(".data"):
                err.append(f"{n}: .data/ directories (scripts, headers, data files) are not allowed")
            elif not (first == distinfo or (first == top and len(parts) > 1)):
                err.append(f"{n}: outside {top}/ and {distinfo}/ (one top-level package named after the distribution)")
            if n.endswith(".pth"):
                err.append(f"{n}: .pth files run code at every interpreter start-up")
        if total > MAX_UNPACKED:
            err.append(f"{name}: {total} bytes unpacked (max {MAX_UNPACKED})")
        files = {n for n in names if not n.endswith("/")}
        for req in ("METADATA", "WHEEL", "RECORD"):
            if f"{distinfo}/{req}" not in files:
                err.append(f"{distinfo}/{req} missing")
        if not any(n.startswith(f"{top}/") for n in files):
            err.append(f"{name}: no package {top}/ (the import name must be the distribution name with '_')")
        if err:
            return None, err
        # Every file but RECORD and its signatures needs a matching sha256 in RECORD.
        record: dict[str, str] = {}
        for row in csv.reader(io.StringIO(zf.read(f"{distinfo}/RECORD").decode("utf-8", "replace"))):
            if row:
                record[row[0]] = row[1] if len(row) > 1 else ""
        unsigned = {f"{distinfo}/RECORD", f"{distinfo}/RECORD.jws", f"{distinfo}/RECORD.p7s"}
        for n in sorted(files - unsigned):
            h = record.get(n, "")
            algo, _, digest = h.partition("=")
            if algo != "sha256" or not digest:
                err.append(f"{n}: no sha256 in RECORD")
                continue
            with zf.open(n) as f:
                if _record_hash(f) != digest:
                    err.append(f"{n}: sha256 differs from RECORD")
        for n in sorted(set(record) - files):
            err.append(f"{n}: in RECORD but not in the wheel")
        meta = HeaderParser().parsestr(zf.read(f"{distinfo}/METADATA").decode("utf-8", "replace"))
        mname, mver = meta.get("Name") or "", meta.get("Version") or ""
        if norm(mname) != norm(fdist) or mver.replace("-", "_") != fver:
            err.append(f"METADATA Name / Version {mname} {mver} do not match the file name {fdist} {fver}")
        # The licence goes into run.json and the run log. Order: License-Expression of METADATA, then the first line
        # of License, then the License classifiers.
        lic = (meta.get("License-Expression") or "").strip()
        if not lic:
            first = (meta.get("License") or "").strip().splitlines()
            lic = first[0].strip() if first else ""
        if not lic:
            lic = "; ".join(
                c.split("::")[-1].strip() for c in meta.get_all("Classifier") or [] if c.startswith("License ::")
            )
        # Plugin author's text: no control characters into the log or run.json.
        lic = re.sub(r"[\x00-\x1f\x7f]", " ", lic)[:200].strip()
        eps: dict[str, dict[str, str]] = {g: {} for g in ENTRY_GROUPS}
        ep_file = f"{distinfo}/entry_points.txt"
        if ep_file in files:
            cp = configparser.ConfigParser(delimiters=("=",), interpolation=None, strict=True)
            cp.optionxform = str  # keep the case of the names
            try:
                cp.read_string(zf.read(ep_file).decode("utf-8"))
            except (configparser.Error, UnicodeDecodeError) as e:
                return None, err + [f"{ep_file}: {e}"]
            for sec in cp.sections():
                if sec in ("console_scripts", "gui_scripts"):
                    err.append(f"[{sec}]: command-line scripts are not allowed (nothing runs outside the driver)")
                elif sec not in ENTRY_GROUPS:
                    err.append(f"[{sec}]: entry-point group not allowed (only {', '.join(ENTRY_GROUPS)})")
                else:
                    eps[sec] = {k: v.strip() for k, v in cp.items(sec)}
    models, configs = eps["alpasim.models"], eps["alpasim.configs"]
    # Names go into the log and run.json. Also check the groups that are not loaded.
    for group in ("alpasim.scorers", "alpasim.mpc", "alpasim.tools", "alpasim.configs"):
        for k, val in eps[group].items():
            if not _EP_NAME.fullmatch(k):
                err.append(f"[{group}] {k!r}: names are [a-z][a-z0-9_]{{0,63}}")
            if group != "alpasim.configs" and not re.fullmatch(rf"{top}(\.{_IDENT})*(:{_IDENT}(\.{_IDENT})*)?", val):
                err.append(f"[{group}] {k} = {val}: must point into the package {top}")
    # post_eval: the name gives aggregate/<name>.json. The module runs as python -m <top>.<module>.
    post = eps["alpasim.post_eval"]
    if len(post) > MAX_POST_EVAL:
        err.append(f"[alpasim.post_eval]: {len(post)} entries (max {MAX_POST_EVAL})")
    for k, val in post.items():
        if not _EP_NAME.fullmatch(k):
            err.append(
                f"[alpasim.post_eval] {k!r}: names are [a-z][a-z0-9_]{{0,63}} (the output is aggregate/<name>.json)"
            )
        m = re.fullmatch(rf"({top}(?:\.{_IDENT})+):{_IDENT}", val)
        if not m:
            err.append(
                f"[alpasim.post_eval] {k} = {val}: must be {top}.<module>:<function> (a module inside the package)"
            )
        elif not _runnable_in(names, m.group(1)):
            err.append(
                f"[alpasim.post_eval] {k} = {val}: module not in the wheel (python -m needs "
                f"{m.group(1).replace('.', '/')}.py or …/__main__.py)"
            )
    if not models:
        err.append("no [alpasim.models] entry point (the plugin must register its model class)")
    for k, val in models.items():
        if not _EP_NAME.fullmatch(k):
            err.append(f"[alpasim.models] {k}: names are [a-z][a-z0-9_]{{0,63}}")
        if k in builtin_models:
            err.append(f"[alpasim.models] {k}: a built-in AlpaSim model has this name")
        if not re.fullmatch(rf"{top}(\.{_IDENT})*:{_IDENT}(\.{_IDENT})*", val):
            err.append(f"[alpasim.models] {k} = {val}: must be {top}.<module>:<Class> (inside the package)")
        elif not _module_in(names, val.split(":")[0]):
            err.append(f"[alpasim.models] {k} = {val}: module not in the wheel")
    if len(configs) != 1:
        err.append(
            f"[alpasim.configs]: exactly one entry (the package with driver/<DRIVER>.yaml), found {len(configs)}"
        )
    cfg_name, cfg_mod = next(iter(configs.items()), ("", ""))
    if cfg_mod and not re.fullmatch(rf"{top}(\.{_IDENT})*", cfg_mod):
        err.append(f"[alpasim.configs] {cfg_name} = {cfg_mod}: must be a package inside {top}")
    cfg_dir = cfg_mod.replace(".", "/") + "/"
    if cfg_mod and not any(n.startswith(cfg_dir) and n.endswith(".yaml") for n in names):
        err.append(f"[alpasim.configs] {cfg_mod}: no YAML under {cfg_dir}")
    if err:
        return None, err
    info = {
        "wheel": name,
        "dist": mname,
        "version": mver,
        "dist_file": fdist,
        "top": top,
        "license": lic or "UNKNOWN",
        "models": models,
        "configs_name": cfg_name,
        "configs": cfg_mod,
        "configs_dir": cfg_dir,
        "scorers": sorted(eps["alpasim.scorers"]),
        "mpc": sorted(eps["alpasim.mpc"]),
        "tools": sorted(eps["alpasim.tools"]),
        "post_eval": dict(sorted(post.items())),
        "requires_dist": meta.get_all("Requires-Dist") or [],
        "unpacked_bytes": total,
    }
    return info, []


# --- requirements ------------------------------------------------------------------------------------------------------
def parse_requirements(text: str) -> tuple[list[tuple[str, str, str, str]], list[str]]:
    """Accept only the form of `uv pip compile --generate-hashes` output: lines name==version[; marker] --hash=sha256:…

    \\ continuations and # comments are allowed. Options, URLs, @, -r / -c / -e are refused. A name can appear more than
    once only if every entry has a marker (--universal output; base-check decides which one applies).
    Return [(name, version, marker, the line joined into one)], errors.
    """
    err: list[str] = []
    lines: list[str] = []
    cur = ""
    for raw in text.splitlines():
        s = raw.split(" #", 1)[0].strip() if not raw.lstrip().startswith("#") else ""
        cont = s.endswith("\\")
        cur += " " + (s[:-1] if cont else s)
        if not cont:
            if cur.strip():
                lines.append(cur.strip())
            cur = ""
    if cur.strip():
        lines.append(cur.strip())
    out: list[tuple[str, str, str, str]] = []
    for line in lines:
        if line.startswith("-") or "://" in line or "@" in line:
            err.append(f"{line[:80]!r}: options, URLs and direct references are not allowed")
            continue
        m = _REQ.fullmatch(line)
        if not m:
            err.append(f"{line[:80]!r}: expected name==version[; marker] --hash=sha256:<hex>")
            continue
        out.append((m["name"], m["ver"], (m["marker"] or "").strip(), line))
    if len(out) > MAX_REQUIREMENTS:
        err.append(f"{len(out)} requirements (max {MAX_REQUIREMENTS})")
    markers: dict[str, list[str]] = {}
    for n, _v, mk, _l in out:
        markers.setdefault(norm(n), []).append(mk)
    dup = sorted(n for n, mks in markers.items() if len(mks) > 1 and not all(mks))
    if dup:
        err.append(f"listed more than once without a marker on each: {dup}")
    return out, err


def same_version(installed: str, pinned: str) -> bool:
    """PEP 440 ==: if the pin has no local version (such as +cu128), ignore the local version of the installed one.

    So torch==2.8.0 equals 2.8.0+cu128 in alpasim-base. packaging is in the alpasim-base venv (a dependency of
    hydra-core).
    """
    from packaging.version import InvalidVersion, Version

    try:
        a, b = Version(installed), Version(pinned)
    except InvalidVersion:
        return installed == pinned
    return a == b if b.local else Version(a.public) == b


# --- configs (PyYAML) -------------------------------------------------------------------------------------------------
# Hydra 1.3 FileConfigSource reads the header with f.read(512) in text mode (counted after newlines become \n).
HYDRA_HEADER_CHARS = 512
_DIRECTIVE = re.compile(r"^\s*#\s*@")


def _header_package(text: str) -> str | None:
    """Read the header as Hydra does (ConfigSource._get_header_dict): only the leading '# @<key> <value>' lines.

    Empty lines are skipped, and any other line stops the read. For the same key, the later line wins. A value that is
    not one word is an error (ValueError), as in Hydra.
    """
    pkg = None
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if not _DIRECTIVE.match(s):
            break
        words = [w for w in s.lstrip("#").strip().split(" ") if w]
        if len(words) != 2:
            raise ValueError(f"header {s!r}: expected '# @<key> <value>'")
        if words[0] == "@package":
            pkg = words[1]
    return pkg


def _package_header(text: str) -> str | None:
    """The value of '# @package', as Hydra reads it.

    So that this check and Hydra never see different values, a '# @' line can only be the first non-blank line, and it
    must end within the first HYDRA_HEADER_CHARS characters that Hydra reads. Hydra does not see a later line, and a
    line across that limit gives a different value.
    """
    t = text.replace("\r\n", "\n").replace("\r", "\n")  # the same as Python text mode
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if any(_DIRECTIVE.match(ln) for ln in lines[1:]):
        raise ValueError(
            "a '# @' directive is allowed only as the first non-blank line (Hydra stops reading the "
            "header at the first other line)"
        )
    pkg = _header_package(t)
    try:
        seen = _header_package(t[:HYDRA_HEADER_CHARS])
    except ValueError:
        seen = ""
    if seen != pkg:
        raise ValueError(
            f"the '# @package' header must end within the first {HYDRA_HEADER_CHARS} characters "
            "(Hydra reads no further)"
        )
    return pkg


def _scalars(node):
    if isinstance(node, dict):
        for k, v in node.items():
            yield k
            yield from _scalars(v)
    elif isinstance(node, list):
        for v in node:
            yield from _scalars(v)
    else:
        yield node


def _builtin_models_of(pyproject: str | None) -> set[str]:
    if not pyproject:
        return set()
    try:
        import tomllib
    except ImportError:  # python3.10 (the caller is the wizard venv, 3.12)
        return set()
    with open(pyproject, "rb") as f:
        d = tomllib.load(f)
    return set((d.get("project", {}).get("entry-points", {}) or {}).get("alpasim.models", {}) or {})


def _model_type(rel: str, parsed: dict[str, tuple[dict, str | None]], seen: tuple[str, ...] = ()):
    """Find model.model_type of the driver in Hydra's composition order.

    In the defaults list (_self_ is last if it is not listed), the later entry wins. A _global_ config does not go
    under driver.
    """
    if rel in seen:
        raise ValueError(f"defaults cycle {' -> '.join((*seen, rel))}")
    doc, pkg = parsed.get(rel, ({}, "_global_"))
    if pkg == "_global_":
        return None
    order = [e for e in (doc.get("defaults") or []) if isinstance(e, str)]
    if "_self_" not in order:
        order.append("_self_")
    mt = None
    for e in order:
        if e == "_self_":
            m = doc.get("model")
            if isinstance(m, dict) and "model_type" in m:
                mt = m["model_type"]
        else:
            sub = _model_type(f"driver/{e}.yaml", parsed, (*seen, rel))
            mt = mt if sub is None else sub
    return mt


def check_configs(
    whl: str,
    info: dict,
    dest: str,
    driver: str,
    pinned_configs: str,
    driver_pyproject: str | None = None,
    builtin: bool = False,
) -> tuple[str | None, list[str]]:
    """Extract and check the YAML of alpasim.configs, and write it to dest/driver/*.yaml. builtin: the wheel of a
    driver of this repository (driver_plugin_builtin), which may use the names of BUILTIN_PLUGINS.

    Return (model_type of the driver, errors).
    """
    import yaml  # the wizard venv (uv run --with pyyaml)

    err: list[str] = []
    cfg_dir = info["configs_dir"]
    files: dict[str, bytes] = {}
    with zipfile.ZipFile(whl) as zf:
        for n in zf.namelist():
            if not (n.startswith(cfg_dir) and n.endswith((".yaml", ".yml"))):
                continue
            rel = n[len(cfg_dir) :]
            parts = rel.split("/")
            if len(parts) != 2 or parts[0] != "driver" or not _YAML_NAME.fullmatch(parts[1]):
                err.append(f"{n}: only driver/<name>.yaml ([a-z][a-z0-9_]*) is accepted from a plugin")
                continue
            files[rel] = zf.read(n)
    if builtin:
        driver = BUILTIN_PLUGIN_CONFIGS.get(driver, driver)
    want = f"driver/{driver}.yaml"
    if want not in files:
        err.append(f"{info['wheel']} has no {cfg_dir}{want} (DRIVER={driver})")
    pinned = Path(pinned_configs)
    for rel in sorted(files):
        if (pinned / rel).exists():
            err.append(f"{rel}: AlpaSim ships the same config (src/wizard/configs/{rel}); rename it in the plugin")
        stem = rel.split("/")[1][:-5]
        if stem in RESERVED_DRIVERS and not (builtin and stem in BUILTIN_PLUGINS):
            err.append(f"{rel}: {stem} is a built-in driver name")
    builtin = set(BUILTIN_MODELS) | _builtin_models_of(driver_pyproject)
    clash = sorted(set(info["models"]) & builtin)
    if clash:
        err.append(f"[alpasim.models] {clash}: names of AlpaSim's own models at the pinned commit")
    model_type = None
    parsed: dict[str, tuple[dict, str | None]] = {}
    for rel, data in sorted(files.items()):
        try:
            text = data.decode("utf-8")
            docs = list(yaml.safe_load_all(text))
        except (UnicodeDecodeError, yaml.YAMLError) as e:
            err.append(f"{rel}: not plain UTF-8 YAML ({str(e).splitlines()[0]})")
            continue
        if len(docs) > 1:
            err.append(f"{rel}: one YAML document per file")
            continue
        doc = docs[0] if docs else {}
        doc = {} if doc is None else doc
        if not isinstance(doc, dict):
            err.append(f"{rel}: the top level must be a mapping")
            continue
        try:
            pkg = _package_header(text)
        except ValueError as e:
            err.append(f"{rel}: {e}")
            continue
        if pkg not in (None, "_group_", "driver", "_global_"):
            err.append(f"{rel}: '# @package {pkg}' (only absent, _group_, driver or _global_)")
            continue
        parsed[rel] = (doc, pkg)
        if pkg == "_global_":
            extra = sorted(set(doc) - {"runtime", "eval"})
            if extra:
                err.append(f"{rel}: a _global_ config may set runtime and eval only, not {extra}")
            if rel == want:
                err.append(f"{rel}: the driver config itself belongs to the driver group (no '# @package _global_')")
        else:
            # Only _self_ and the plugin's own driver/<name> files (transfuser: [<driver>_runtime, _self_]).
            for e in doc.get("defaults") or []:
                if not (isinstance(e, str) and (e == "_self_" or re.fullmatch(r"[a-z][a-z0-9_]{0,63}", e))):
                    err.append(
                        f"{rel}: defaults entry {e!r} (only _self_ and the plugin's own driver/<name> files, "
                        "driver group or '# @package _global_')"
                    )
                elif e != "_self_" and f"driver/{e}.yaml" not in files:
                    err.append(f"{rel}: defaults entry {e!r} is not driver/{e}.yaml in the plugin")
            if doc.get("defaults") is not None and not isinstance(doc.get("defaults"), list):
                err.append(f"{rel}: defaults must be a list")
        for s in _scalars(doc):
            bad = _bad_interpolation(s) if isinstance(s, str) else None
            if bad:
                err.append(
                    f"{rel}: interpolation {bad!r} is not allowed (only ${{driver.…}}, ${{runtime.…}}, "
                    "${eval.…} and ${wizard.log_level}; resolvers such as ${oc.env:…} and other nodes would "
                    "copy host values into driver-config.yaml)"
                )
    if want in parsed:
        # model_type can come from a defaults entry, so read them in Hydra's order.
        try:
            mt = _model_type(want, parsed)
        except (ValueError, RecursionError) as e:
            err.append(f"{want}: {e}")
        else:
            if mt not in info["models"]:
                err.append(
                    f"{want}: model.model_type {mt!r} (after its defaults) is not one of the plugin's models "
                    f"{sorted(info['models'])}"
                )
            else:
                model_type = mt
    if err:
        return None, err
    out = Path(dest) / "driver"
    out.mkdir(parents=True, exist_ok=False)
    for rel, data in files.items():
        (Path(dest) / rel).write_bytes(data)
    return model_type, []


# --- compose (PyYAML) -------------------------------------------------------------------------------------------------
# The IMDS block (iptables DOCKER-USER) sees only traffic forwarded from a bridge network: no host namespaces,
# privileges, capabilities, or Docker and host-root mounts. The mount checks cannot see what volumes_from takes.
_COMPOSE_HOST_KEYS = (
    "network_mode",
    "pid",
    "ipc",
    "uts",
    "userns_mode",
    "cgroup",
    "cgroup_parent",
    "privileged",
    "cap_add",
    "security_opt",
    "devices",
    "device_cgroup_rules",
    "sysctls",
    "volumes_from",
)
_HOST_MOUNTS = re.compile(r"(.*/)?docker\.sock|/|/run|/var/run|/var/lib/docker|/proc(/.*)?|/sys(/.*)?|/dev(/.*)?")


def compose_errors(compose: dict, image: str) -> list[str]:
    """Check the services of the wizard's docker-compose.yaml that run image.

    In the pinned AlpaSim, networks is microservices_network (driver bridge), and network_mode: host appears only with
    wizard.debug_flags.use_localhost.
    """
    if not isinstance(compose, dict) or not isinstance(compose.get("services"), dict):
        return ["docker-compose.yaml has no services"]
    nets = compose.get("networks") if isinstance(compose.get("networks"), dict) else {}
    mine = {n: s for n, s in compose["services"].items() if isinstance(s, dict) and s.get("image") == image}
    if not mine:
        return [f"no service in docker-compose.yaml runs {image} (the driver must run in the plugin image)"]
    err: list[str] = []
    for name, s in sorted(mine.items()):
        for k in _COMPOSE_HOST_KEYS:
            if s.get(k) not in (None, False, "", [], {}):
                err.append(f"{name}: {k}: {s[k]!r} (the service must stay on a bridge network without host access)")
        sn = s.get("networks")
        for n in list(sn) if isinstance(sn, (list, dict)) else []:  # none = the compose default network (bridge)
            d = nets.get(n) if isinstance(nets.get(n), dict) else {}
            if (d.get("driver") or "bridge") != "bridge" or d.get("external"):
                err.append(f"{name}: network {n!r} is not a compose bridge network ({d})")
        for v in s.get("volumes") or []:
            src = str(v.get("source") or "") if isinstance(v, dict) else str(v).split(":", 1)[0]
            if _HOST_MOUNTS.fullmatch(src.rstrip("/") or "/"):
                err.append(f"{name}: mounts {src!r} (Docker or the host's root, /proc, /sys, /dev)")
    return err


def compose_check(path: str, image: str) -> list[str]:
    import yaml  # the wizard venv

    try:
        compose = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        return [f"{path}: not readable YAML ({str(e).splitlines()[0]})"]
    return compose_errors(compose, image)


# --- In alpasim-base or the derived image ------------------------------------------------------------------------------
def base_check(info: dict, requirements: str | None = None) -> tuple[list[str], list[str]]:
    """In the alpasim-base venv: return (errors, the requirements lines to install).

    A line whose marker does not apply, or whose version alpasim-base already has (PEP 440 ==), is not installed. uv
    also skips those lines for this interpreter, so the base versions do not change.
    """
    from importlib import metadata, util

    err: list[str] = []
    installed: dict[str, str] = {}
    for d in metadata.distributions():
        n = d.metadata["Name"]
        if n:
            installed[norm(n)] = d.version
    if norm(info["dist"]) in installed:
        err.append(f"{info['dist']} is already installed in alpasim-base ({installed[norm(info['dist'])]})")
    try:
        found = util.find_spec(info["top"]) is not None
    except (ImportError, ValueError):
        found = True
    if found:
        err.append(f"the package {info['top']} is already importable in alpasim-base")
    for group, mine in (("alpasim.models", set(info["models"])), ("alpasim.configs", {info["configs_name"]})):
        have = {ep.name for ep in metadata.entry_points(group=group)}
        clash = sorted(mine & have)
        if clash:
            err.append(f"[{group}] {clash}: alpasim-base already registers these names")
    install: list[str] = []
    if not requirements:
        return err, install
    reqs, rerr = parse_requirements(Path(requirements).read_text(encoding="utf-8"))
    err += rerr
    try:
        from packaging.markers import Marker
    except ImportError:
        return err + [
            "packaging is not importable in alpasim-base (needed for the requirements' markers and versions)"
        ], []
    active: dict[str, str] = {}
    for name, ver, marker, line in reqs:
        if marker:
            try:
                applies = Marker(marker).evaluate()
            except Exception as e:  # InvalidMarker, UndefinedEnvironmentName, …
                err.append(f"{name}: marker {marker!r} cannot be evaluated ({e})")
                continue
            if not applies:
                continue
        n = norm(name)
        if n in active:
            err.append(f"{name}: more than one entry applies here ({active[n]}, {ver})")
            continue
        active[n] = ver
        if n == norm(info["dist"]):
            err.append(f"{name}: the requirements list the plugin itself")
        elif n in installed:
            if not same_version(installed[n], ver):
                err.append(
                    f"{name}=={ver} would change alpasim-base's {name} {installed[n]} "
                    "(requirements may add packages, not change the base's versions)"
                )
        else:
            install.append(line)
    return err, (install if not err else [])


def driver_check(config: str, info: dict, model: str) -> list[str]:
    from importlib import metadata

    from alpasim_driver.models.base import BaseTrajectoryModel
    from alpasim_driver.schema import DriverConfig
    from omegaconf import OmegaConf

    try:
        cfg = OmegaConf.merge(OmegaConf.structured(DriverConfig), OmegaConf.load(config))
    except Exception as e:  # unknown key or wrong type (omegaconf ValidationError, …)
        return [f"driver-config.yaml does not fit AlpaSim's DriverConfig: {e}"]
    err: list[str] = []
    if OmegaConf.is_missing(cfg, "model") or OmegaConf.is_missing(cfg.model, "model_type"):
        return ["driver-config.yaml has no model.model_type"]
    if cfg.model.model_type != model:
        err.append(f"driver-config.yaml model.model_type is {cfg.model.model_type!r}, expected {model!r}")
    if OmegaConf.is_missing(cfg.model, "checkpoint_path"):
        err.append("model.checkpoint_path is not set (set it in the driver config, or pass DRIVER_WEIGHTS)")
    eps = [ep for ep in metadata.entry_points(group="alpasim.models") if ep.name == model]
    if len(eps) != 1:
        return err + [f"[alpasim.models] {model}: {len(eps)} entry points in the image (expected 1)"]
    ep = eps[0]
    dist = getattr(ep, "dist", None)
    if dist is None or norm(dist.metadata["Name"] or "") != norm(info["dist"]):
        err.append(f"[alpasim.models] {model} is not provided by {info['dist']}")
    try:
        cls = ep.load()
    except Exception as e:
        return err + [f"import of {ep.value} failed: {type(e).__name__}: {e}"]
    if not (isinstance(cls, type) and issubclass(cls, BaseTrajectoryModel)):
        err.append(f"{ep.value} is not a subclass of alpasim_driver.models.base.BaseTrajectoryModel")
    elif getattr(cls, "__abstractmethods__", None):
        err.append(f"{ep.value} leaves abstract methods unimplemented: {sorted(cls.__abstractmethods__)}")
    return err


def s3_checksum(value: str, ctype: str, pin: str) -> tuple[int, str]:
    """(0 = match or cannot check, 1 = mismatch, message). A composite checksum (multipart, with '-N') is not the sha256
    of the whole object."""
    if not value or value == "None":
        return 0, "no SHA256 checksum on the object (checked by sha256sum on the instance)"
    if "-" in value or ctype.upper() == "COMPOSITE":
        return 0, "composite (multipart) checksum: checked by sha256sum on the instance"
    try:
        raw = base64.b64decode(value, validate=True)
    except ValueError:
        raw = b""
    if len(raw) != 32:
        return 0, "unreadable checksum: checked by sha256sum on the instance"
    got = raw.hex()
    if got != pin:
        return 1, f"S3 SHA256 {got} != pinned {pin}"
    return 0, "S3 SHA256 matches the pin"


def printable(s: str) -> str:
    """Replace control characters (newlines, terminal escapes, C1) with \\xNN.

    The reasons for a refusal contain text that the plugin author wrote (wheel name, METADATA, RECORD, entry_points,
    YAML). This makes each reason safe to print as one line in the log and on a terminal.
    """
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", lambda m: f"\\x{ord(m.group()):02x}", s)


def _fail(errors: list[str]) -> int:
    for e in errors:
        print(f"ERROR: {printable(e)}", file=sys.stderr)
    return 1 if errors else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--bucket", default="")
    v.add_argument("--batch", action="store_true")
    w = sub.add_parser("wheel-name")
    w.add_argument("name")
    i = sub.add_parser("inspect")
    i.add_argument("wheel")
    i.add_argument("--out", required=True)
    r = sub.add_parser("requirements")
    r.add_argument("file")
    c = sub.add_parser("configs")
    c.add_argument("wheel")
    for a in ("--info", "--dest", "--driver", "--pinned-configs"):
        c.add_argument(a, required=True)
    c.add_argument("--driver-pyproject")
    c.add_argument("--builtin", action="store_true", help="the wheel of a driver of this repository (BUILTIN_PLUGINS)")
    b = sub.add_parser("base-check")
    b.add_argument("--info", required=True)
    b.add_argument("--requirements")
    k = sub.add_parser("compose-check")
    k.add_argument("compose")
    k.add_argument("--image", required=True)
    d = sub.add_parser("driver-check")
    for a in ("--config", "--info", "--model"):
        d.add_argument(a, required=True)
    s = sub.add_parser("s3-checksum")
    s.add_argument("value")
    s.add_argument("type")
    s.add_argument("pin")
    a = ap.parse_args(argv)

    if a.cmd == "validate":
        return _fail(plugin_errors(dict(os.environ), a.bucket, a.batch))
    if a.cmd == "wheel-name":
        return _fail(wheel_name_errors(a.name))
    if a.cmd == "inspect":
        try:
            info, errs = inspect_wheel(a.wheel)
        except (zipfile.BadZipFile, OSError, ValueError, EOFError) as e:  # a member with a bad CRC or length, …
            info, errs = None, [f"{os.path.basename(a.wheel)}: unreadable member ({e})"]
        if errs:
            return _fail(errs)
        Path(a.out).write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
        return 0
    if a.cmd == "requirements":
        _reqs, errs = parse_requirements(Path(a.file).read_text(encoding="utf-8"))
        return _fail(errs)
    if a.cmd == "compose-check":
        return _fail(compose_check(a.compose, a.image))
    info = json.loads(Path(a.info).read_text(encoding="utf-8")) if getattr(a, "info", None) else {}
    if a.cmd == "configs":
        if a.builtin and a.driver not in BUILTIN_PLUGINS:
            return _fail([f"--builtin is for the drivers {list(BUILTIN_PLUGINS)} only (got {a.driver!r})"])
        model_type, errs = check_configs(
            a.wheel, info, a.dest, a.driver, a.pinned_configs, a.driver_pyproject, a.builtin
        )
        if errs:
            return _fail(errs)
        print(model_type)
        return 0
    if a.cmd == "base-check":
        errs, install = base_check(info, a.requirements)
        if errs:
            return _fail(errs)
        for line in install:
            print(line)
        return 0
    if a.cmd == "driver-check":
        return _fail(driver_check(a.config, info, a.model))
    rc, msg = s3_checksum(a.value, a.type, a.pin)
    print(msg, file=sys.stderr if rc else sys.stdout)
    return rc


if __name__ == "__main__":
    sys.exit(main())
