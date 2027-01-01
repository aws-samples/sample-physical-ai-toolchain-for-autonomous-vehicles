#!/usr/bin/env python3
"""job.py — the Batch job of `pai scenario preview`: one compiled folder of the scenario builder -> a preview run
folder. The launcher (bin/scenario.py) sets RUN_ID, SCENARIO_S3 and, for map.scene, NUREC_RUN. The job definition sets
BUCKET, REGION, CATALOG_BUCKET and CATALOG_REGION (the data lake: the run's records).

The log and run.json hold the label and the files, never a measured number: a preview of a PhysicalAI-AV scene is
confidential. Exit codes: 0 previewed (any label), 1 refused or failed (run.json's failure.phase says why), 2 a bad
env var or no claim (nothing written).
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SP = _load("_pai_scenario_spec_job", HERE / "spec.py")  # loads preview.py, openscenario.py and map_check.py
PV, O = SP.PV, SP.O
RC = _load("_pai_run_catalog_scenario", HERE.parent / "run_catalog.py")
RM = _load("_pai_run_manifest_scenario", HERE.parent / "lineage" / "run_manifest.py")
S3P = _load("_pai_s3_put_scenario", HERE.parent / "s3_put.py")  # the class tag of each object (it finds layout.py)
L = RC.L
SYNTHETIC_MAPS = ("template", "road")  # the roads that compile makes: no place, no person (pii_class)

STAGE = "scenario"
# esmini runs with the flags and limits of scripts/openscenario.sh, an empty environment and a folder of its own, as
# uid NOBODY. The job starts as root only to drop esmini to that uid, so that esmini cannot read the job's environment
# (/proc) or write its files. Unlike openscenario.sh's docker run, esmini shares the task's network: the job's security
# group lets out HTTPS only. ESMINI_BIN is where the scenario image installs it.
ESMINI_BIN = "/usr/local/bin/esmini"
ESMINI_STEP_S = 0.05  # openscenario.sh ESMINI_STEP_S: half the AlpaSim control period of 100 ms
ESMINI_TIMEOUT_S = 600  # openscenario.sh ESMINI_RUN_TIMEOUT=10m (also its CPU time)
ESMINI_MEMORY_BYTES = 4 << 30  # openscenario.sh ESMINI_MEMORY=4g (here its address space)
ESMINI_PIDS = 256  # openscenario.sh ESMINI_PIDS
ESMINI_OPEN_FILES = 64
NOBODY = 65534
# The readers' limits
FOLDER_LIMITS = {
    "scenario.yaml": SP.MAX_SPEC_BYTES,
    "scenario.xosc": O.MAX_XOSC_BYTES,
    "map.xodr": PV.MAX_MAP_BYTES,
    "scenario.json": PV.MAX_JSON_BYTES,
}
MAX_USDZ_BYTES = 8 << 30  # a NuRec scene's last.usdz on the job's disk
USDZ_RE = re.compile(r"(?:^|/)(?:artifacts|usd-out)/last\.usdz$")  # under output/ (as scripts/run_alpasim.sh finds it)
FOLDER_RE = re.compile(r"datasets/scenarios/(?P<name>[a-z0-9][a-z0-9_.-]{0,63})/(?P<sha12>[0-9a-f]{12})/")
CONTENT_TYPES = {
    ".json": "application/json",
    ".mp4": "video/mp4",
    ".png": "image/png",
    ".xosc": "application/xml",
    ".xodr": "application/xml",
    ".csv": "text/csv",
}
FAILURE_MAX = 2000  # characters of run.json's failure.phase


def _now() -> str:
    """The only time form that run_manifest.py reads (timings, duration_s)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def esmini_argv(esmini: str = ESMINI_BIN) -> list[str]:
    """esmini's command line: the flags of scripts/openscenario.sh (a test keeps them equal)."""
    return [
        esmini,
        "--headless",
        "--osc",
        "resolved.xosc",
        "--fixed_timestep",
        f"{ESMINI_STEP_S:g}",
        "--csv_logger",
        "esmini.csv",
        "--ignore_odr_offset",
        "--disable_stdout",
        "--logfile_path",
        "esmini.log",
    ]


def _limits() -> None:
    """esmini's limits, set in the child before exec (after the uid change). Off Linux (a developer's test run), a limit
    that the system does not take is left out."""
    import resource

    for name, want in (
        ("RLIMIT_AS", ESMINI_MEMORY_BYTES),
        ("RLIMIT_NPROC", ESMINI_PIDS),
        ("RLIMIT_FSIZE", O.MAX_CSV_BYTES),
        ("RLIMIT_NOFILE", ESMINI_OPEN_FILES),
        ("RLIMIT_CORE", 0),
        ("RLIMIT_CPU", ESMINI_TIMEOUT_S),
    ):
        try:
            res = getattr(resource, name)
            hard = resource.getrlimit(res)[1]
            value = want if hard == resource.RLIM_INFINITY else min(want, hard)
            resource.setrlimit(res, (value, value))
        except (ValueError, OSError, AttributeError):
            if sys.platform.startswith("linux"):
                raise


def run_esmini(
    resolved: bytes, xodr: bytes, *, esmini: str = ESMINI_BIN, own_uid: bool = False, timeout_s=ESMINI_TIMEOUT_S
):
    """esmini in a new folder of its own -> (exit code, esmini.csv text or None, esmini.log text or None). The job must
    run as root (own_uid: tests only). Refused (ESMINI) when esmini cannot run as NOBODY, cannot start or runs longer
    than timeout_s."""
    uid = os.geteuid() if hasattr(os, "geteuid") else None
    if uid != 0 and not own_uid:  # fail closed: as the job's own uid, esmini could read the job's environment
        raise O.Refused([("ESMINI", f"the job runs as uid {uid}, not root: it cannot run esmini as uid {NOBODY}")])
    user = None if own_uid else NOBODY
    box = Path(tempfile.mkdtemp(prefix="pai-esmini-"))
    try:
        (box / "resolved.xosc").write_bytes(resolved)
        (box / "map.xodr").write_bytes(xodr)
        drop = {}
        if user is not None:
            for p in (box, box / "resolved.xosc", box / "map.xodr"):
                os.chown(p, user, user)
            drop = {"user": user, "group": user, "extra_groups": []}
        try:
            # ESMINI_BIN in the job, a stub in a test
            # nosemgrep: dangerous-subprocess-use-audit - esmini_argv(): an argv list of fixed flags, no shell
            proc = subprocess.Popen(
                esmini_argv(esmini),
                cwd=box,
                env={},
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                start_new_session=True,
                preexec_fn=_limits,
                **drop,
            )
        except (OSError, subprocess.SubprocessError) as e:
            raise O.Refused([("ESMINI", f"esmini cannot start ({getattr(e, 'strerror', None) or type(e).__name__})")])
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            rc = None
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)  # esmini's session: also what it left running
        proc.wait()
        if rc is None:
            raise O.Refused([("ESMINI", f"esmini ran longer than {timeout_s} s")])
        out = []
        for name in ("esmini.csv", "esmini.log"):
            try:
                out.append(O.read_output(str(box / name)))
            except O.Refused:
                out.append(None)
        return rc, out[0], out[1]
    finally:
        shutil.rmtree(box, ignore_errors=True)


# --- the job's values and inputs -------------------------------------------------------------------------------------
def job_values(env) -> dict:
    """The job's env vars, checked. Raises ValueError with the name of the first one that breaks its rule."""
    v = {k: env.get(k, "") for k in ("BUCKET", "REGION", "CATALOG_BUCKET", "CATALOG_REGION")}
    missing = [k for k, x in v.items() if not x]
    if missing:
        raise ValueError(f"{', '.join(missing)}: not set (the job definition sets them)")
    run_id = L.run_id_of(env.get("RUN_ID", ""))
    if not L.RUN_ID_RE.fullmatch(run_id or ""):
        raise ValueError("RUN_ID: expected the run ID that the launcher allocated")
    nurec = L.run_id_of(env.get("NUREC_RUN", ""))
    if nurec and not L.RUN_ID_RE.fullmatch(nurec):
        raise ValueError("NUREC_RUN: expected the run ID of a nurec run")
    uri = env.get("SCENARIO_S3", "")
    m = re.fullmatch(r"s3://([^/]+)/(.+)", uri)
    folder = FOLDER_RE.fullmatch(m.group(2)) if m else None
    if not (m and m.group(1) == v["BUCKET"] and folder):
        raise ValueError("SCENARIO_S3: expected s3://<BUCKET>/datasets/scenarios/<name>/<sha12>/ (the launcher's key)")
    key = L.scenario_prefix(folder["name"], folder["sha12"])
    if key != m.group(2):
        raise ValueError("SCENARIO_S3: not the key of stacks/layout.py scenario_prefix()")
    return {
        "run_id": run_id,
        "bucket": v["BUCKET"],
        "region": v["REGION"],
        "catalog": v["CATALOG_BUCKET"],
        "catalog_region": v["CATALOG_REGION"],
        "key": key,
        "name": folder["name"],
        "sha12": folder["sha12"],
        "nurec_run": nurec or None,
    }


def download_folder(s3, bucket: str, key: str, sha12: str, dest: Path) -> dict[str, bytes]:
    """The compiled folder at key -> {name: bytes}, written to dest. Refused (INPUT) for an extra file, a file over its
    limit, a scenario.json that does not hash to sha12, or a file whose sha256 scenario.json does not give."""

    def refuse(text: str):
        raise O.Refused([("INPUT", f"{text}: compile the spec again and run the preview again")])

    got = s3.list_objects_v2(Bucket=bucket, Prefix=key, MaxKeys=len(FOLDER_LIMITS) + 1)
    objs = {o["Key"][len(key) :]: o for o in got.get("Contents", [])}
    other = sorted(set(objs) - set(FOLDER_LIMITS))
    if other or got.get("IsTruncated"):
        refuse(f"the folder holds a file that a compiled folder does not ({', '.join(other)[:200]})")
    files = {}
    for name, o in sorted(objs.items()):
        limit = FOLDER_LIMITS[name]
        body = b"" if o.get("Size", 0) > limit else s3.get_object(Bucket=bucket, Key=key + name)["Body"].read(limit + 1)
        if o.get("Size", 0) > limit or len(body) > limit:
            refuse(f"{name} has more than {limit} bytes")
        files[name] = body
    if "scenario.json" not in files or _sha(files["scenario.json"])[:12] != sha12:
        refuse("scenario.json is missing or does not hash to the folder's key")
    try:
        doc = json.loads(files["scenario.json"])
        want = {
            "scenario.yaml": doc["sha256"]["yaml"],
            "scenario.xosc": doc["sha256"]["xosc"],
            "map.xodr": doc["sha256"]["xodr"],
        }
    except (ValueError, TypeError, KeyError):
        refuse("scenario.json is not the file that compile writes")
    for name, sha in want.items():
        if sha is None and name in files:
            refuse(f"{name}: scenario.json lists no such file")
        if sha is not None and (name not in files or _sha(files[name]) != sha):
            refuse(f"{name} is missing or its sha256 is not the one of scenario.json")
    dest.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (dest / name).write_bytes(body)
    return files


def scene_key(s3, bucket: str, run_id: str) -> str:
    """The key of a nurec run's last.usdz under its output/, else Refused (SCENE). The launcher's plan reads it too."""
    prefix = L.run_prefix("nurec", run_id) + "output/"
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for o in page.get("Contents", []):
            if USDZ_RE.search(o["Key"][len(prefix) :]):
                return o["Key"]
    raise O.Refused([("SCENE", f"nurec run {run_id}: no artifacts/ or usd-out/last.usdz under its output/")])


def download_scene(s3, bucket: str, key: str, dest: Path) -> None:
    """The scene to dest, in pieces, at most MAX_USDZ_BYTES. Refused (SCENE) for a larger file."""
    body, n = s3.get_object(Bucket=bucket, Key=key)["Body"], 0
    with open(dest, "wb") as f:
        while chunk := body.read(8 << 20):
            n += len(chunk)
            if n > MAX_USDZ_BYTES:
                raise O.Refused([("SCENE", f"last.usdz has more than {MAX_USDZ_BYTES} bytes")])
            f.write(chunk)


def scene_run(doc: dict, nurec_run) -> str | None:
    """The NuRec run of the scene: NUREC_RUN, which a spec of map.scene needs and a spec of another map refuses.
    Refused (SCENE) when NUREC_RUN is not the run of map.scene."""
    m = doc.get("map") if isinstance(doc.get("map"), dict) else {}
    if m.get("kind") == "scene":
        ref = L.run_id_of(str(m.get("ref") or ""))
        if nurec_run != ref:
            raise O.Refused([("SCENE", f"map.scene is {ref[:40]}: NUREC_RUN must be that run")])
        return ref
    if nurec_run:
        raise O.Refused([("SCENE", f"NUREC_RUN is set, but the spec's map is {m.get('kind')}, not scene")])
    return None


def map_key(doc: dict, bucket: str) -> str | None:
    """The key of a spec's map.xodr on S3, else None. Refused (MAP) outside datasets/ of the artifacts bucket: the job
    reads only there. The launcher's plan reads it too."""
    m = doc.get("map") if isinstance(doc.get("map"), dict) else {}
    if m.get("kind") != "xodr":
        return None
    ref = str(m.get("ref") or "")
    got, _, key = ref.removeprefix("s3://").partition("/")
    if not SP.S3_XODR.fullmatch(ref) or ".." in ref or got != bucket:
        raise O.Refused([("MAP", f"map.xodr: give a map under s3://{bucket}/datasets/ (the artifacts bucket)")])
    return key


def download_map(s3, bucket: str, key: str) -> bytes:
    """A spec's map.xodr from S3, at most preview.MAX_MAP_BYTES. Refused (MAP) for a larger file."""
    body = s3.get_object(Bucket=bucket, Key=key)["Body"].read(PV.MAX_MAP_BYTES + 1)
    if len(body) > PV.MAX_MAP_BYTES:
        raise O.Refused([("MAP", f"map.xodr has more than {PV.MAX_MAP_BYTES} bytes")])
    return body


# --- the preview ----------------------------------------------------------------------------------------------------
def _render():
    """render.py (numpy, Pillow, PyAV: the job's image)."""
    return _load("_pai_scenario_render_job", HERE / "render.py")


def make_preview(v: dict, s3, work: Path, out: Path, final: dict, runner=run_esmini) -> None:
    """The files of the run folder in out: the checked inputs, esmini's run and the preview. final gets the input
    records, the phases and the label."""

    def mark(phase: str) -> None:  # the phases of run.json's timings
        final["records"].append(["mark", _now(), phase])

    mark("input")
    files = download_folder(s3, v["bucket"], v["key"], v["sha12"], out / "input")
    SP.check_dir(out / "input")
    doc = json.loads(files["scenario.json"])
    nurec, mkey = scene_run(doc, v["nurec_run"]), map_key(doc, v["bucket"])
    final["pii"] = pii_class(doc, nurec)
    # The code that runs after esmini, loaded before it: esmini never runs ahead of a file that the job then loads
    render = _render()
    render.load_depth_tool()
    if nurec:
        key = scene_key(s3, v["bucket"], nurec)
        final["records"].append(["input", f"s3://{v['bucket']}/{key}", "scene_usdz"])
        download_scene(s3, v["bucket"], key, work / "scene.usdz")
        (work / "prepare").mkdir()
        resolved = PV.resolve_preview(out / "input", scene=work / "scene.usdz", work=work / "prepare")
        xodr = (work / "prepare" / "map.xodr").read_bytes()
    elif mkey:
        xodr = download_map(s3, v["bucket"], mkey)
        final["records"].append(["input", f"s3://{v['bucket']}/{mkey}", "map", f"sha256:{_sha(xodr)}"])
        (work / "map.xodr").write_bytes(xodr)
        resolved = PV.resolve_preview(out / "input", map_path=work / "map.xodr")
    else:
        resolved = PV.resolve_preview(out / "input")
        xodr = files["map.xodr"]
    (out / "resolved.xosc").write_bytes(resolved)
    mark("esmini")
    rc, csv_text, log_text = runner(resolved, xodr)
    for name, text in (("esmini.csv", csv_text), ("esmini.log", log_text)):
        if text is not None:
            (out / name).write_text(text)
    if rc != 0 or csv_text is None or log_text is None:
        raise O.Refused([("ESMINI", f"esmini exited with {rc} (esmini.log of the run folder)")])
    mark("render")
    tracks = PV.tracks_json(csv_text, doc, resolved)  # esmini's run: the Ego that does nothing, the verdict's
    verdict = PV.verdict(tracks, log_text, doc)
    shown, verdict["shown"] = PV.brake_run(tracks, doc)  # the same actors, an Ego that brakes: the videos' run
    (out / "preview").mkdir()
    (out / "preview/tracks.json").write_text(json.dumps(shown, separators=(",", ":")))
    render.render_preview(
        shown, xodr.decode("utf-8"), out / "preview", fps=verdict["fps"], poster_t_s=verdict["shown"]["t_min_ttc_s"]
    )
    (out / "preview/verdict.json").write_text(json.dumps(verdict, indent=1, sort_keys=True) + "\n")
    final["label"] = verdict["label"]


def pii_class(doc: dict | None, nurec: str | None) -> str:
    """The PII class of the run folder: none for a road that the spec makes, else unredacted (fail closed)
    (docs/design/s3-layout.md)."""
    kind = doc["map"]["kind"] if doc else None  # scenario.json of a checked folder (SP.check_dir)
    return "none" if kind in SYNTHETIC_MAPS and not nurec else L.PII_CLASSES[0]


def upload(s3, bucket: str, prefix: str, out: Path, run_id: str, pii: str) -> list[str]:
    """Every regular file under out to the run folder, preview/verdict.json last: a reader that finds the verdict finds
    every other file. Each object gets its class tag and run (scripts/s3_put.py)."""
    rels = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file() and not p.is_symlink())
    rels.sort(key=lambda r: r == "preview/verdict.json")
    for rel in rels:
        S3P.put(
            s3,
            bucket,
            prefix + rel,
            body=(out / rel).read_bytes(),
            pii=pii,
            run=run_id,
            content_type=CONTENT_TYPES.get(Path(rel).suffix, "text/plain"),
            ChecksumAlgorithm="SHA256",
        )
    return rels


def run_json(v: dict, final: dict) -> dict:
    """run.json of the preview (run_manifest.py build()). The NuRec run is its parent, so lineage finds the scene's
    sources. No measured number: `pai runs show` prints this file."""
    run_uri = f"s3://{v['bucket']}/{L.run_prefix(STAGE, v['run_id'])}"
    ok = final["failure"] is None
    records = [
        *final["records"],
        ["param", "scenario", v["name"]],
        ["param", "sha12", v["sha12"]],
        ["param", "files", str(len(final["uploaded"]))],
    ]
    if v["nurec_run"]:
        records.append(
            ["parent", "nurec", v["nurec_run"], f"s3://{v['bucket']}/{L.run_prefix('nurec', v['nurec_run'])}"]
        )
    if ok:
        records += [["output", run_uri + "preview/", "preview"], ["param", "label", final["label"]]]
    else:
        records.append(["mark", _now(), final["failure"]])
    doc = RM.build(
        records,
        stage=STAGE,
        run_id=v["run_id"],
        run_uri=run_uri,
        started=final["started"],
        exit_code=0 if ok else 1,
        status=None,
        build_info=None,
        resolve=False,
        compute=final["compute"],
    )
    if not ok:  # the whole reason: a phase of timings keeps 200 characters
        doc["failure"] = {"phase": final["failure"][:FAILURE_MAX]}
    return doc


def _why(e: Exception) -> str:
    if isinstance(e, (O.Refused, SP.Refused)):
        return "FAIL: " + "; ".join(f"{rule}: {text}" for rule, text in e.fails)
    resp = getattr(e, "response", None)  # botocore's ClientError: its error code, never its message
    code = resp.get("Error", {}).get("Code") if isinstance(resp, dict) else None
    return f"FAIL: error:{code or type(e).__name__}"


def _client(region: str):
    import boto3

    return boto3.client("s3", region_name=region)


def run_job(env=os.environ, s3=None, lake=None, runner=run_esmini) -> int:
    """The job. s3: the client of REGION (the artifacts bucket), lake: of CATALOG_REGION (the records)."""
    try:
        v = job_values(env)
    except ValueError as e:
        print(f"refused: {e}: nothing is written", file=sys.stderr)
        return 2
    s3 = s3 or _client(v["region"])
    store = RC.Boto3Store(v["catalog"], v["catalog_region"], client=lake or _client(v["catalog_region"]))
    compute = RC.compute_ids(env, RC.Imds({"AWS_EC2_METADATA_DISABLED": "true"}))
    try:
        rec, _ = RC.claim(store, STAGE, v["run_id"], compute=compute)
    except (ValueError, RC.CatalogError) as e:
        print(f"refused: {e}: nothing is written", file=sys.stderr)
        return 2
    final = {
        "started": _now(),
        "compute": compute,
        "records": [["input", f"s3://{v['bucket']}/{v['key']}", "scenario"]],
        "uploaded": [],
        "failure": None,
        "label": None,
        "pii": pii_class(None, None),  # until the spec says which road (make_preview)
    }
    work = Path(tempfile.mkdtemp(prefix="pai-scenario-"))
    prefix = L.run_prefix(STAGE, v["run_id"])
    try:
        out = work / "run"
        out.mkdir()
        try:
            make_preview(v, s3, work, out, final, runner)
        except Exception as e:  # a refusal or an error ends the run failed, with the files made before it
            final["failure"] = _why(e)
        try:
            final["uploaded"] = upload(s3, v["bucket"], prefix, out, v["run_id"], final["pii"])
        except Exception as e:
            final["failure"] = final["failure"] or _why(e)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    try:
        RC.finish(
            store,
            RC.Boto3Store(v["bucket"], v["region"], client=s3),
            STAGE,
            v["run_id"],
            attempt=rec["attempt"],
            run_json=run_json(v, final),
        )
    except (ValueError, RC.CatalogError) as e:
        print(f"ERROR: {STAGE}/{v['run_id']}: run.json or the final status is not written ({e})", file=sys.stderr)
        return 1
    if final["failure"]:
        print(final["failure"][:FAILURE_MAX], file=sys.stderr)
        return 1
    print(f"previewed: label {final['label']}, {len(final['uploaded'])} files in s3://{v['bucket']}/{prefix}")
    return 0


if __name__ == "__main__":
    sys.exit(run_job())
