#!/usr/bin/env python3
"""run_manifest.py: builds the lineage record of each run, run.json in its run folder (shared by all runners).

A runner sources scripts/lineage/run_manifest.sh and appends records to a TSV with run_record while it runs (no
Python start per record). At the end (EXIT trap), run_manifest_finish calls this script once:

  python3 run_manifest.py write --state <records.tsv> --out <run.json> --stage S --run-id R \
      --run-uri s3://<bucket>/runs/stage=<stage>/dt=<dt>/run_id=<run-id>/ --started <ISO> --exit-code N [--status X] [--build-info F] \
      [--gpu-samples <gpu-samples.csv> --gpu-interval <seconds>]

The script resolves each S3 input at run_record time (just after the read, with the `resolve` subcommand) and each
output at the end, with aws CLI head-object / list-objects-v2. It keeps the ETag, VersionId and size, so the record
shows which version a run used even if the key is overwritten later. A prefix listing has ETags only, no VersionId.
It gets the digest of each container with docker image inspect, and the instance type and purchase option from
IMDSv2. If a lookup fails, the script still writes run.json (the value is null).
A run that downloads from HF keeps the HF account name of the token's owner in "hf_account" (the name that the
licence check of scripts/hf_token.sh read from the Hub's whoami). It never records the token. A run that did not
succeed has "failure" (the phase that failed).
The GPU values come from the run itself: run_manifest.sh takes nvidia-smi samples, and this script puts them in
compute.gpus (per GPU: the type, UUID, total memory and the largest sample of the used memory) and
compute.gpu_sampling. It adds duration_s to each phase in timings (to choose an instance type and estimate GPU
memory). compute.attempt is the attempt number (RUN_ATTEMPT for a Step Functions restart, AWS_BATCH_JOB_ATTEMPT for
Batch). "resume" is the resume after a Spot interruption (scripts/resume.sh: where the run continued, why it started
from the beginning, the number and size of the saves, the seconds, the interruption notice).
Only this script writes "request", "harness" and "identity" (docs/orchestration.md "Run identity"): the request
that the launcher passed in RUN_REQUEST; for readers, the digests of the deployed scripts and pins (_build.json) and
the AlpaSim patches; and one SHA-256 over the request, the scripts digest and the versions of the inputs, models,
components and images (identity(): the same request and versions give the same hash).
"licence" is the licence block of a model that the run made from Alpamayo weights (scripts/lineage/model_licence.py:
the base model, its revision, its licence, the uploaded folders that hold LICENSE.<licence> and NOTICE, and the licence
records of the training data). All of these are optional extra keys (build_lineage.py does not read them). The run.json of
launch alpasim-batch (batch_record in scripts/alpasim_batch.py) has scenarios / results; build_lineage.py makes Scenario
and Result nodes from them.

Standard library only (it runs on the DLAMI's python3.10, the Ubuntu python3 of the Batch containers and AL2023's
python3.12). build_lineage.py (PhysicalAiAutoLineage) reads this file into the Iceberg tables lineage.runs /
lineage.run_io and the Neptune graph. If you change the schema, increase SCHEMA_VERSION and change build_lineage.py
to match.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys

SCHEMA = "physical-ai/run-manifest"
# 2 = build_lineage.py reads the batch scenarios / results (the reader accepts 1 and 2)
SCHEMA_VERSION = 2
MAX_OBJECTS = 1000  # per prefix (above it, truncated=true)
CLI_TIMEOUT = 60  # seconds per aws / docker / curl call, so the trap does not hang
KINDS = (
    "input",
    "output",
    "model",
    "image",
    "code",
    "param",
    "parent",
    "mark",
    "attribution",
    "hf_account",
    "resume",
    "licence",
)
# NVIDIA Open Model License 3.2: a product or service that uses a Cosmos model (or its output) must show
# "Built on NVIDIA Cosmos". run_record attribution records it, and build() adds it for a model of _COSMOS_MODEL.
COSMOS_ATTRIBUTION = "Built on NVIDIA Cosmos"
# Alpamayo and the Harmonizer build on Cosmos models, as each model card says.
_COSMOS_MODEL = re.compile(r"(^|/)((cosmos|alpamayo)[-_\d]|harmonizer\b)", re.I)
# The order of RUN_MANIFEST_GPU_QUERY of run_manifest.sh (nvidia-smi CSV, no units)
GPU_QUERY = "index,uuid,name,memory.total,memory.used"
# identity.v: a reader compares the hashes of one version only
IDENTITY_VERSION = 1
_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_RUN_ID = re.compile(r"[0-7][0-9a-hjkmnp-tv-z]{25}")  # RUN_ID_RE of stacks/layout.py
_LABEL = []  # sources.label, loaded once


def _label(text: str) -> str:
    """A phase label for run.json without the names of the data that it reads (sources.py label, next to this file:
    the helper downloads both). Without sources.py the words with a digit, a slash or an @ go (fail closed). The log
    line keeps the names."""
    if not _LABEL:
        try:
            spec = importlib.util.spec_from_file_location(
                "_pai_lineage_sources", os.path.join(os.path.dirname(os.path.abspath(__file__)), "sources.py")
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _LABEL.append(mod.label)
        except (OSError, ImportError, AttributeError, SyntaxError):
            _LABEL.append(lambda t: " ".join(w for w in t.split() if not re.search(r"[0-9/@]", w)))
    return _LABEL[0](text)


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_time(s: str | None) -> dt.datetime | None:
    if not s:
        return None
    try:
        return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return None


def _aws(*args: str, timeout: int = CLI_TIMEOUT) -> str | None:
    """The stdout of an aws CLI call, None if it fails."""
    try:
        p = subprocess.run(["aws", *args], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return p.stdout if p.returncode == 0 else None


def _docker_inspect(ref: str, sudo: bool) -> str | None:
    """The stdout of docker image inspect (Id and RepoDigests), with sudo -n or without; None if it fails."""
    args = ["image", "inspect", "--format", "{{json .Id}}\t{{json .RepoDigests}}", ref]
    try:
        if sudo:
            p = subprocess.run(["sudo", "-n", "docker", *args], capture_output=True, text=True, timeout=CLI_TIMEOUT)
        else:
            p = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=CLI_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return p.stdout if p.returncode == 0 else None


def split_s3(uri: str) -> tuple[str, str] | None:
    if not uri.startswith("s3://"):
        return None
    rest = uri[5:]
    bucket, _, key = rest.partition("/")
    return (bucket, key) if bucket else None


def _etag(v: str | None) -> str | None:
    return v.strip('"') if isinstance(v, str) else None


def resolve_s3(uri: str, region: str | None = None) -> dict:
    """For one object: ETag / VersionId / size. For a prefix that ends in '/': the objects under it (up to
    MAX_OBJECTS)."""
    loc = split_s3(uri)
    if not loc:
        return {}
    bucket, key = loc
    reg = ["--region", region] if region else []
    if key and not key.endswith("/"):
        out = _aws("s3api", "head-object", "--bucket", bucket, "--key", key, "--output", "json", *reg)
        if out is None:
            return {"resolved": False}
        try:
            h = json.loads(out)
        except ValueError:
            return {"resolved": False}
        return {
            "resolved": True,
            "etag": _etag(h.get("ETag")),
            "version_id": h.get("VersionId"),
            "size": h.get("ContentLength"),
            "last_modified": h.get("LastModified"),
        }
    out = _aws(
        "s3api",
        "list-objects-v2",
        "--bucket",
        bucket,
        "--prefix",
        key,
        "--max-items",
        str(MAX_OBJECTS + 1),
        "--output",
        "json",
        *reg,
        timeout=CLI_TIMEOUT * 2,
    )
    if out is None:
        return {"resolved": False}
    try:
        contents = (json.loads(out) if out.strip() else {}).get("Contents") or []
    except ValueError:
        return {"resolved": False}
    objs = [
        {"key": o["Key"], "etag": _etag(o.get("ETag")), "size": o.get("Size"), "last_modified": o.get("LastModified")}
        for o in contents[:MAX_OBJECTS]
    ]
    return {"resolved": True, "object_count": len(objs), "truncated": len(contents) > MAX_OBJECTS, "objects": objs}


def resolve_image(ref: str) -> dict:
    """Get the Id and RepoDigests (the registry digests) with docker image inspect."""
    out = _docker_inspect(ref, sudo=False)
    if out is None:
        out = _docker_inspect(ref, sudo=True)
    if not out:
        return {"image_id": None, "repo_digests": []}
    try:
        iid, digests = out.strip().split("\t", 1)
        return {"image_id": json.loads(iid), "repo_digests": json.loads(digests) or []}
    except ValueError:
        return {"image_id": None, "repo_digests": []}


_IMDS_TOKEN: list[str | None] = []


def imds(path: str) -> str | None:
    """IMDSv2 (urllib, so it also works in a slim container without curl). None outside EC2 or when unreachable."""
    import urllib.request

    base = "http://169.254.169.254/latest"
    # Plain HTTP, no proxy: any other URL type (file:, ftp:, data:) fails as unknown
    opener = urllib.request.OpenerDirector()
    for h in (
        urllib.request.HTTPHandler(),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
    ):
        opener.add_handler(h)
    try:
        if not _IMDS_TOKEN:
            req = urllib.request.Request(
                f"{base}/api/token", method="PUT", headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"}
            )
            with opener.open(req, timeout=2) as r:
                _IMDS_TOKEN.append(r.read().decode())
        if not _IMDS_TOKEN[0]:
            return None
        req = urllib.request.Request(f"{base}/meta-data/{path}", headers={"X-aws-ec2-metadata-token": _IMDS_TOKEN[0]})
        with opener.open(req, timeout=2) as r:
            return r.read().decode().strip() or None
    except Exception:
        if not _IMDS_TOKEN:
            _IMDS_TOKEN.append(None)  # no 2 s wait per call outside EC2
        return None


def compute_info(env=os.environ) -> dict:
    info = {
        "instance_id": imds("instance-id"),
        "instance_type": imds("instance-type"),
        "market": imds("instance-life-cycle"),  # spot / on-demand
        "availability_zone": imds("placement/availability-zone"),
        "region": env.get("AWS_REGION") or env.get("AWS_DEFAULT_REGION") or None,
    }
    if env.get("AWS_BATCH_JOB_ID"):
        info.update(
            batch_job_id=env["AWS_BATCH_JOB_ID"],
            batch_job_attempt=env.get("AWS_BATCH_JOB_ATTEMPT"),
            batch_job_queue=env.get("AWS_BATCH_JQ_NAME"),
            batch_compute_environment=env.get("AWS_BATCH_CE_NAME"),
        )
    # From 1. Every path uses this key, so restarts and retries show. None: the first attempt of a direct EC2 run.
    attempt = env.get("RUN_ATTEMPT") or env.get("AWS_BATCH_JOB_ATTEMPT") or ""
    info["attempt"] = int(attempt) if attempt.isdigit() else None
    return info


def _mib(value: str) -> int | None:
    value = value.strip()
    return int(value) if value.isdigit() else None  # [N/A] / [Not Supported] give None


def gpu_summary(samples: str | None, interval_s: float | None) -> dict:
    """Group the GPU samples (CSV lines of GPU_QUERY) into one entry per GPU (UUID): index, type, total memory, the
    largest used memory and the number of valid samples. The largest value is the largest sample, so it is a lower
    bound of the true peak (a short peak between samples does not show). A broken line (half written at a stop) is
    skipped. samples is None if there was no nvidia-smi (a CPU job, a container without the utility)."""
    if samples is None:
        return {"gpus": [], "gpu_sampling": {"source": None, "reason": "nvidia-smi not found"}}
    gpus: dict[str, dict] = {}
    for line in samples.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 5 or _mib(f[0]) is None or not f[1]:
            continue
        g = gpus.setdefault(
            f[1],
            {
                "index": int(f[0]),
                "uuid": f[1],
                "name": ", ".join(f[2:-2]),
                "memory_total_mib": _mib(f[-2]),
                "peak_memory_used_mib": None,
                "samples": 0,
            },
        )
        used = _mib(f[-1])
        if used is not None:
            g["samples"] += 1
            g["peak_memory_used_mib"] = max(used, g["peak_memory_used_mib"] or 0)
    sampling = {"source": "nvidia-smi", "interval_s": interval_s, "peak": "sampled lower bound"}
    if not gpus:
        sampling["reason"] = "no GPU in the nvidia-smi samples"
    return {"gpus": sorted(gpus.values(), key=lambda g: g["index"]), "gpu_sampling": sampling}


def hf_cached_revision(repo: str, env=os.environ) -> str | None:
    """refs/main of the HF cache (the commit that was downloaded). It identifies the version of a model that was
    downloaded without a revision."""
    roots = [
        env.get("HF_HUB_CACHE"),
        os.path.join(env["HF_HOME"], "hub") if env.get("HF_HOME") else None,
        os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub"),
    ]
    for kind in ("models", "datasets"):
        name = f"{kind}--{repo.replace('/', '--')}"
        for r in roots:
            if not r:
                continue
            try:
                with open(os.path.join(r, name, "refs", "main"), encoding="utf-8") as f:
                    return f.read().strip() or None
            except OSError:
                continue
    return None


# As parse_run_folder of stacks/layout.py (not loaded here)
_RUN_URI = re.compile(
    r"^s3://[^/]+/runs/stage=(?P<stage>[a-z0-9-]+)/dt=[0-9]{4}-[0-9]{2}-[0-9]{2}/"
    r"run_id=(?P<run_id>[0-7][0-9a-hjkmnp-tv-z]{25})/"
)


def parent_of(uri: str) -> tuple[str, str, str] | None:
    """(stage, run_id, run_uri) if the input is the output of another run (in a run folder)."""
    mt = _RUN_URI.match(uri)
    if not mt:
        return None
    return (mt["stage"], mt["run_id"], mt.group(0))


def read_records(path: str) -> list[list[str]]:
    """One TSV line = kind<TAB>field1<TAB>field2... (run_manifest.sh writes TABs and newlines in values as spaces)."""
    rows = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if parts and parts[0] in KINDS:
                    rows.append(parts)
    except OSError:
        pass
    return rows


def _field(parts: list[str], i: int) -> str | None:
    return parts[i] if len(parts) > i and parts[i] != "" else None


def _resume(r: dict, p: list[str]) -> None:
    """Put run_record resume <key> ... into "resume" of run.json (the lines that scripts/resume.sh writes)."""
    key = _field(p, 1)
    if key == "source":
        r["source"] = _field(p, 2)
    elif key == "fresh_reason" and _field(p, 2):
        r["fresh_reason"] = "; ".join(x for x in (r.get("fresh_reason"), p[2]) if x)
    elif key == "identity":
        r["identity_sha256"], r["identity_complete"] = _field(p, 2), _field(p, 3) == "1"
    elif key == "restored" and _field(p, 2):
        r["restored"].append(p[2])
    elif key == "save" and _field(p, 2):
        r["saves"] += 1
        r["last_save"] = {
            "tag": p[2],
            "bytes": _int(_field(p, 3)),
            "seconds": _num(_field(p, 4)),
            "trigger": _field(p, 5),
        }
    elif key == "save_skipped":
        r["saves_skipped"] += 1
    elif key in ("items_saved", "items_restored") and _int(_field(p, 2)) is not None:
        # Item counts of this attempt and of earlier ones (Transfer). No names.
        r[key] = (r.get(key) or 0) + int(p[2])
    elif key == "notice":
        r["notice"] = {"action": _field(p, 2), "time": _field(p, 3), "seen_at": _field(p, 4)}


def _int(v: str | None) -> int | None:
    return int(v) if v and v.isdigit() else None


def _num(v: str | None) -> float | None:
    try:
        return float(v) if v else None
    except ValueError:
        return None


# --- Identity (docs/orchestration.md) ----------------------------------------------------------------------------
def _canon(obj) -> str:
    # the same canonical form as scripts/resume.py
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _dicts(v) -> list[dict]:
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def parse_request(raw: str | None) -> dict | None:
    """RUN_REQUEST of the launcher (stacks/sfn_runner/stages.py request): any JSON object. None if absent or not an
    object."""
    try:
        v = json.loads(raw) if raw else None
    except ValueError:
        return None
    return v if isinstance(v, dict) else None


def _input_row(e: dict) -> tuple[list[str], bool]:
    """[uri, version] of one input and whether the version is pinned. An object with a sha256 pin: sha256:<hex> alone,
    the bytes that the runner used (each PhysicalAiAutoBase deploy uploads code/scripts/ again, with new VersionIds
    for the same bytes; an NVIDIA scene's hf:// file, whose branch revision can change in place). S3: vid:<VersionId>,
    else etag:<ETag>; a prefix: list:<sha256 of the sorted key<TAB>ETag lines> (unresolved above MAX_OBJECTS), with
    ;sha256:<hex> when pinned. hf://: rev:<revision>, a 40-hex commit. Any other location: its sha256 pin only."""
    uri, rev = str(e.get("uri") or ""), e.get("revision")
    pin = f";sha256:{e['sha256']}" if e.get("sha256") else ""
    if uri.startswith("s3://") and isinstance(e.get("objects"), list):
        lines = sorted(f"{o.get('key')}\t{o.get('etag') or ''}" for o in _dicts(e["objects"]))
        return [uri, f"list:{_sha(chr(10).join(lines))}{pin}"], bool(e.get("resolved")) and not e.get("truncated")
    if e.get("sha256"):
        return [uri, f"sha256:{e['sha256']}"], True
    if uri.startswith("hf://"):
        return [uri, f"rev:{rev or ''}"], isinstance(rev, str) and bool(_HEX40.fullmatch(rev))
    if uri.startswith("s3://"):
        vid = e.get("version_id")
        if vid and vid != "null":  # "null": an object written while the bucket had no versioning
            return [uri, f"vid:{vid}"], bool(e.get("resolved"))
        return [uri, f"etag:{e.get('etag') or ''}"], bool(e.get("resolved") and e.get("etag"))
    return [uri, f"rev:{rev or ''}"], False


def input_version(e: dict) -> tuple[str, bool]:
    """The version of one input as the identity hashes it, and whether it is pinned (_input_row). A reader of a stored
    run.json uses it: launch alpasim-batch takes the list: version of an AlpaSim launch's AlpaGym driver/ input."""
    row, pinned = _input_row(e)
    return row[1], pinned


def _model_row(x: dict) -> tuple[list[str], bool]:
    """[name, revision]: not pinned when empty or main, an hf revision that is not a 40-hex commit, or a revision read
    from the host's HF refs/main (host-hf-cache-refs-main)."""
    rev = str(x.get("revision") or "")
    ok = (
        bool(rev)
        and rev != "main"
        and x.get("revision_source") != "host-hf-cache-refs-main"
        and (x.get("source") != "hf" or bool(_HEX40.fullmatch(rev)))
    )
    return [str(x.get("name") or ""), rev], ok


def _component_row(x: dict) -> tuple[list[str], bool]:
    """[name, ref, git_sha]: not pinned without a git_sha, or when ref is a git URL and git_sha is no 40-hex commit (a
    tag or a branch can move)."""
    ref, sha = str(x.get("ref") or ""), str(x.get("git_sha") or "")
    git_url = "://" in ref or ref.startswith("git@")
    return [str(x.get("name") or ""), ref, sha], bool(sha) and (not git_url or bool(_HEX40.fullmatch(sha)))


def _image_row(x: dict) -> tuple[list[str], bool]:
    """[ref, digest]: the ref's own @sha256: digest, else the digest of the first sorted repo digest, else the image
    ID."""
    ref = str(x.get("ref") or "")
    repo = sorted(
        str(d) for d in (x.get("repo_digests") if isinstance(x.get("repo_digests"), list) else []) if "@" in str(d)
    )
    digest = (
        (ref.rpartition("@")[2] if "@sha256:" in ref else "")
        or (repo[0].rpartition("@")[2] if repo else "")
        or str(x.get("image_id") or "")
    )
    return [ref, digest], bool(digest)


def identity(m: dict) -> dict:
    """The identity of a run.json: {"v", "sha256", "complete", "unresolved"}. sha256 is the SHA-256 of the canonical
    JSON of its parts: request, scripts_sha256 (of harness), inputs, models, components (code.components) and images
    (containers), each list sorted. A part without a pinned value is in unresolved, and then complete is false. Not
    hashed: the run ID and URI, times, status, compute, timings, outputs, params and code.git_sha. It reads the record
    only, so a reader can check a stored hash."""
    unresolved: set[str] = set()

    def part(name: str, rows: list[tuple[list[str], bool]]) -> list[list[str]]:
        if not all(ok for _, ok in rows):
            unresolved.add(name)
        return sorted(row for row, _ in rows)

    req = m.get("request") if isinstance(m.get("request"), dict) else None
    scripts = (m.get("harness") if isinstance(m.get("harness"), dict) else {}).get("scripts_sha256")
    scripts = scripts if isinstance(scripts, str) and _HEX64.fullmatch(scripts) else None
    unresolved.update(k for k, v in (("request", req), ("scripts_sha256", scripts)) if v is None)
    code = m.get("code") if isinstance(m.get("code"), dict) else {}
    parts = {
        "request": req,
        "scripts_sha256": scripts,
        "inputs": part("inputs", [_input_row(e) for e in _dicts(m.get("inputs"))]),
        "models": part("models", [_model_row(x) for x in _dicts(m.get("models"))]),
        "components": part("components", [_component_row(x) for x in _dicts(code.get("components"))]),
        "images": part("images", [_image_row(x) for x in _dicts(m.get("containers"))]),
    }
    return {
        "v": IDENTITY_VERSION,
        "sha256": _sha(_canon(parts)),
        "complete": not unresolved,
        "unresolved": sorted(unresolved),
    }


def harness(build_info: dict | None, params: dict, request: dict | None = None) -> dict:
    """The harness block for readers (its parts are in the identity already): the digests of the deployed scripts and
    pins (_build.json), the AlpaSim patches that the runner applied (param alpasim_patches; null for a run without an
    AlpaSim tree), the metric contract (null here: scripts/alpasim_batch.py batch_record sets its version) and the
    harness candidate: the flywheel-candidate run of the request's HARNESS (a batch sets it from --harness). The
    candidate's pin values reach the identity through what the runner records (the AlpaSim commit, the image digests)."""
    bi = build_info or {}
    digest = lambda k: bi[k] if isinstance(bi.get(k), str) and _HEX64.fullmatch(bi[k]) else None  # noqa: E731
    patches = None  # run_alpasim.sh records the applied list, or none
    if "alpasim_patches" in params:
        patches = [p for p in (params["alpasim_patches"] or "").split() if p != "none"]
    req = (request or {}).get("params") if isinstance((request or {}).get("params"), dict) else {}
    cand = req.get("HARNESS")
    return {
        "pins_sha256": digest("pins_sha256"),
        "scripts_sha256": digest("scripts_sha256"),
        "alpasim_patches": patches,
        "metric_contract": None,
        "candidate": cand if isinstance(cand, str) and _RUN_ID.fullmatch(cand) else None,
    }


# An EC2 instance type (g6e.12xlarge, p5.48xlarge)
_EC2_TYPE = re.compile(r"[a-z][a-z0-9-]{0,15}\.[a-z0-9-]{1,24}")
MARKETS = ("spot", "on-demand")  # compute.market: the instance-life-cycle of IMDS


def time_block(x) -> dict:
    """One run's time with checked types, for readers (a board's time columns, `pai runs lineage --time`; no price):
    started and finished (ISO text), duration_s (the seconds of the attempt that wrote the record), instance_type (an
    EC2 type, else None), market (spot, on-demand or None), gpus (the GPUs that nvidia-smi listed) and attempt. A value
    of another type is None: runner code writes run.json, and a batch copies it into its runs.json."""
    x = x if isinstance(x, dict) else {}
    count = lambda v: v if type(v) is int and v >= 0 else None  # noqa: E731
    text = lambda v: v[:40] if isinstance(v, str) else None  # noqa: E731
    it = x.get("instance_type")
    return {
        "started": text(x.get("started")),
        "finished": text(x.get("finished")),
        "duration_s": count(x.get("duration_s")),
        "instance_type": it if isinstance(it, str) and _EC2_TYPE.fullmatch(it) else None,
        "market": x.get("market") if x.get("market") in MARKETS else None,
        "gpus": count(x.get("gpus")),
        "attempt": count(x.get("attempt")),
    }


def run_time(m) -> dict | None:
    """time_block of a stored run.json: its started, finished and duration_s, and compute's instance type, market,
    GPUs (the length of compute.gpus) and attempt. The instance type counts only with the instance ID that IMDS gave
    (compute_info): a batch's run.json names the types of its launches, and its own time is no instance time. None for
    a value that is not a dict (no run.json)."""
    if not isinstance(m, dict):
        return None
    c = m.get("compute") if isinstance(m.get("compute"), dict) else {}
    gpus = c.get("gpus")
    return time_block(
        {
            **{k: m.get(k) for k in ("started", "finished", "duration_s")},
            **{k: c.get(k) for k in ("market", "attempt")},
            "instance_type": c.get("instance_type") if isinstance(c.get("instance_id"), str) else None,
            "gpus": len(_dicts(gpus)) if isinstance(gpus, list) else None,
        }
    )


def build(
    records: list[list[str]],
    *,
    stage: str,
    run_id: str,
    run_uri: str,
    started: str | None,
    exit_code: int,
    status: str | None,
    build_info: dict | None,
    resolve: bool = True,
    compute: dict | None = None,
    finished: str | None = None,
    request: str | None = None,
) -> dict:
    """run.json from the records. request: RUN_REQUEST of the launcher (JSON text; None: the identity is
    incomplete)."""
    run_uri = run_uri.rstrip("/") + "/"
    finished = finished or _now()
    t0, t1 = _parse_time(started), _parse_time(finished)
    m = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "stage": stage,
        "run_id": run_id,
        "status": status or ("SUCCEEDED" if exit_code == 0 else "FAILED"),
        "exit_code": exit_code,
        "started": started,
        "finished": finished,
        "duration_s": int((t1 - t0).total_seconds()) if t0 and t1 else None,
        "run_uri": run_uri,
        "manifest_uri": run_uri + "run.json",
        "parents": [],
        "inputs": [],
        "outputs": [],
        "models": [],
        "containers": [],
        "code": {
            "repo": "sample-physical-ai-autonomous-vehicle-toolchain",
            "git_sha": (build_info or {}).get("git_sha"),
            "git_dirty": (build_info or {}).get("git_dirty"),
            "components": [],
        },
        "compute": compute or {},
        "params": {},
        "timings": [],
    }
    # One listing of the run prefix serves the output prefixes under it.
    own = {"uri": run_uri, "name": "run_prefix"}
    if resolve:
        own.update(resolve_s3(run_uri, None))
    run_bucket, run_key = split_s3(run_uri) or ("", "")

    def from_own(uri: str) -> dict | None:
        b, k = split_s3(uri) or ("", "")
        if not (
            own.get("resolved")
            and not own.get("truncated")
            and b == run_bucket
            and k.startswith(run_key)
            and k.endswith("/")
        ):
            return None
        objs = [o for o in own.get("objects") or [] if o["key"].startswith(k)]
        return {"resolved": True, "object_count": len(objs), "truncated": False, "objects": objs}

    seen_io: dict[tuple[str, str], dict] = {}
    attributions: list[str] = []
    for p in records:
        kind = p[0]
        if kind in ("input", "output"):
            uri = _field(p, 1)
            if not uri:
                continue
            if (kind, uri) in seen_io:
                # The first record wins. A later one with the sha256 of the bytes read (a NuRec scene, hashed after
                # its download) pins it
                first, rev = seen_io[(kind, uri)], _field(p, 3)
                if not first.get("sha256") and re.fullmatch(r"sha256:[0-9a-f]{64}", rev or ""):
                    first.update(revision=rev, sha256=rev[len("sha256:") :])
                continue
            entry = {"uri": uri, "name": _field(p, 2)}
            seen_io[(kind, uri)] = entry
            rev = _field(p, 3)
            if rev:
                entry["revision"] = rev  # a non-S3 input such as hf:// (the dataset revision)
                # A sha256 pin (an AlpaSim custom driver's wheel or weights) also gets its own key, which
                # build_lineage.py does not read.
                if re.fullmatch(r"sha256:[0-9a-f]{64}", rev):
                    entry["sha256"] = rev[len("sha256:") :]
            early = None
            if kind == "input" and _field(p, 5):  # the value that run_record resolved at read time
                try:
                    early = json.loads(p[5])
                except ValueError:
                    early = None
            if early and early.get("resolved"):
                entry.update(early, resolved_at="record")
            elif resolve and uri.startswith("s3://"):
                entry.update((kind == "output" and from_own(uri)) or resolve_s3(uri, _field(p, 4)))
                if kind == "input" and entry.get("resolved"):
                    entry["resolved_at"] = "finish"
            m["inputs" if kind == "input" else "outputs"].append(entry)
        elif kind == "model":
            if _field(p, 1):
                rev, src = _field(p, 2), _field(p, 3)
                model = {"name": p[1], "revision": rev, "source": src}
                if not rev and src == "hf" and resolve:
                    # The host's HF refs/main (null for weights downloaded in a container): not pinned.
                    model["revision"] = hf_cached_revision(p[1])
                    model["revision_source"] = "host-hf-cache-refs-main" if model["revision"] else None
                m["models"].append(model)
        elif kind == "image":
            ref = _field(p, 1)
            if ref and all(c["ref"] != ref for c in m["containers"]):
                m["containers"].append({"ref": ref, **(resolve_image(ref) if resolve else {})})
        elif kind == "code":
            if _field(p, 1):
                m["code"]["components"].append({"name": p[1], "ref": _field(p, 2), "git_sha": _field(p, 3)})
        elif kind == "param":
            if _field(p, 1):
                m["params"][p[1]] = _field(p, 2)
        elif kind == "parent":
            pstage, pid = _field(p, 1), _field(p, 2)
            if pstage and pid:
                m["parents"].append({"stage": pstage, "run_id": pid, "run_uri": _field(p, 3)})
        elif kind == "resume":
            # only runners that resume
            _resume(
                m.setdefault(
                    "resume",
                    {
                        "source": None,
                        "fresh_reason": None,
                        "identity_sha256": None,
                        "identity_complete": None,
                        "restored": [],
                        "saves": 0,
                        "saves_skipped": 0,
                        "last_save": None,
                        "notice": None,
                    },
                ),
                p,
            )
        elif kind == "hf_account":
            # null: looked up but not known
            m["hf_account"] = _field(p, 1)
        elif kind == "attribution":
            if _field(p, 1) and _field(p, 1) not in attributions:
                attributions.append(p[1])
        elif kind == "licence":
            # the licence block of a model made from Alpamayo weights (licence.json of scripts/lineage/model_licence.py,
            # one JSON line): the last record wins
            try:
                doc = json.loads(_field(p, 1) or "")
            except ValueError:
                doc = None
            if isinstance(doc, dict):
                m["licence"] = doc
        elif kind == "mark":
            t = _parse_time(_field(p, 1))
            if t and _field(p, 2):
                # the label without the clip and dataset names of the log line (failure.phase comes from it)
                m["timings"].append(
                    {"t_s": int((t - t0).total_seconds()) if t0 else None, "at": p[1], "phase": _label(p[2])[:200]}
                )
    # A phase runs to the next one, the last to finished.
    for mark, end in zip(m["timings"], [t["at"] for t in m["timings"][1:]] + [finished]):
        a, b = _parse_time(mark["at"]), _parse_time(end)
        mark["duration_s"] = int((b - a).total_seconds()) if a and b else None
    # The cause of the Step Functions failure (stacks/sfn_runner/handler.py). FAIL: wins: it names what did not pass,
    # and an INCOMPLETE: after it is only a count summary.
    if m["status"] != "SUCCEEDED":
        phases = [t["phase"] for t in m["timings"]]
        failed = [p for p in phases if p.startswith("FAIL:")]
        incomplete = [p for p in phases if p.startswith("INCOMPLETE:")]
        stopped = [p for p in phases if not p.startswith(("EXIT trap", "SUCCESS:"))]
        if failed or incomplete or stopped:
            m["failure"] = {"phase": (failed or incomplete or stopped)[-1]}
    if any(_COSMOS_MODEL.search(x["name"]) for x in m["models"]) and COSMOS_ATTRIBUTION not in attributions:
        attributions.append(COSMOS_ATTRIBUTION)
    if attributions:
        m["attribution"] = "; ".join(attributions)
    for e in m["inputs"]:
        par = parent_of(e["uri"])
        if par and par[2] != run_uri and all(x["run_uri"] != par[2] for x in m["parents"]):
            m["parents"].append({"stage": par[0], "run_id": par[1], "run_uri": par[2]})
    # What the run wrote beyond the named outputs. run.json and resume/ are not outputs.
    if resolve:
        if own.get("objects"):
            listed = set()
            for e in m["outputs"]:
                b, k = split_s3(e["uri"]) or ("", "")
                listed.update(f"{b}/{o['key']}" for o in e.get("objects") or [])
                listed.add(f"{b}/{k}")
            own["objects"] = [
                o
                for o in own["objects"]
                if not o["key"].endswith("/run.json")
                and not o["key"].startswith(run_key + "resume/")
                and f"{run_bucket}/{o['key']}" not in listed
            ]
            own["object_count"] = len(own["objects"])
    m["outputs"].append(own)
    m["request"] = parse_request(request)
    m["harness"] = harness(build_info, m["params"], m["request"])
    m["identity"] = identity(m)
    return m


def validate(m: dict) -> list[str]:
    """The minimum shape that build_lineage.py needs. The tests and the reader both use it."""
    errs = []
    for k in ("schema", "schema_version", "stage", "run_id", "status", "run_uri", "inputs", "outputs"):
        if k not in m:
            errs.append(f"missing {k}")
    if m.get("schema") != SCHEMA:
        errs.append(f"schema is {m.get('schema')!r}")
    for side in ("inputs", "outputs"):
        for e in m.get(side) or []:
            if not isinstance(e, dict) or not e.get("uri"):
                errs.append(f"{side} entry without uri: {e!r}")
    return errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--state", required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--stage", required=True)
    w.add_argument("--run-id", required=True)
    w.add_argument("--run-uri", required=True)
    w.add_argument("--started")
    w.add_argument("--exit-code", type=int, default=0)
    w.add_argument("--status")
    w.add_argument("--build-info")
    w.add_argument("--no-resolve", action="store_true", help="skip aws / docker / IMDS lookups (tests)")
    w.add_argument("--gpu-samples", help="nvidia-smi samples (GPU_QUERY); without it nvidia-smi was not found")
    w.add_argument("--gpu-interval", help="seconds between GPU samples")
    v = sub.add_parser("validate")
    v.add_argument("file")
    r = sub.add_parser("resolve", help="print the S3 ETag / VersionId (or prefix listing) of one URI as one JSON line")
    r.add_argument("--uri", required=True)
    r.add_argument("--region")
    a = ap.parse_args(argv)

    if a.cmd == "resolve":
        print(json.dumps(resolve_s3(a.uri, a.region), separators=(",", ":")))
        return 0

    if a.cmd == "validate":
        with open(a.file, encoding="utf-8") as f:
            errs = validate(json.load(f))
        for e in errs:
            print(e, file=sys.stderr)
        return 1 if errs else 0

    bi = None
    if a.build_info:
        try:
            with open(a.build_info, encoding="utf-8") as f:
                bi = json.load(f)
        except (OSError, ValueError):
            bi = None
    samples = None
    if a.gpu_samples:
        try:
            with open(a.gpu_samples, encoding="utf-8", errors="replace") as f:
                samples = f.read()
        except OSError:
            samples = ""
    try:  # write run.json even if the interval cannot be read (no argparse type, so no exit)
        interval = float(a.gpu_interval) if a.gpu_interval else None
    except ValueError:
        interval = None
    compute = {} if a.no_resolve else compute_info()
    compute.update(gpu_summary(samples, interval))  # local samples only, so also with --no-resolve
    m = build(
        read_records(a.state),
        stage=a.stage,
        run_id=a.run_id,
        run_uri=a.run_uri,
        started=a.started,
        exit_code=a.exit_code,
        status=a.status,
        build_info=bi,
        resolve=not a.no_resolve,
        compute=compute,
        request=os.environ.get("RUN_REQUEST"),
    )
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1, ensure_ascii=False)
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
