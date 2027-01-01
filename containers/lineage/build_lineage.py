#!/usr/bin/env python3
"""build_lineage.py: the data lineage runner. It scans the data lake and the run.json of each run that catalog/status/
names, writes the lineage tables through the S3 Tables Iceberg REST catalog, and loads the graph into Neptune.

Needs an instance in Neptune's VPC (the loader and openCypher are VPC endpoints). IAM auth is on, so every HTTP call
is SigV4-signed.
"""

import argparse
import csv
import functools
import importlib.util
import io
import json
import os
import re
import sys
import time
import urllib.parse

REGION = os.environ.get("AWS_REGION", "us-east-1")


@functools.lru_cache(maxsize=None)
def layout():
    """stacks/layout.py by path: next to this file (PhysicalAiAutoLineage deploys both), else the checkout's."""
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, "layout.py"), os.path.join(here, "..", "..", "stacks", "layout.py")):
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("_pai_lineage_layout", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError(f"layout.py: not next to {here} (redeploy PhysicalAiAutoLineage)")


# Data lake prefix -> (node label, stage number)
LAKE_PREFIXES = [
    ("raw/", "RawRecording", 1),
    ("validated/", "QCManifest", 2),
    ("quarantine/", "QCQuarantine", 2),
    # Scan before clips/: the clip sources have this label
    ("anonymised/", "AnonymisedVideo", 2),
    ("clips/", "Clip", 3),
]
# run.json stage -> pipeline stage number
RUN_STAGES = {
    "anonymise": 2,
    "ncore": 2,
    "caption": 3,
    "curate": 3,
    "autolabel": 3,
    "search": 4,
    "transfer": 5,
    "nurec": 6,
    "alpagym": 7,
    "alpamayo": 7,
    "alpasim": 8,
    "alpasim-batch": 8,
}
STAGE_COUNT = 8


def stage_number(stage):
    """The pipeline stage of a run.json stage, or None: RUN_STAGES, else the N of an external stage ext<N>-<name>
    (docs/design/external-stages.md D2)."""
    return RUN_STAGES.get(stage) or layout().ext_stage(stage)


MAX_PER_PREFIX = 500  # demo-size guard (the object count per data lake prefix)
# The most runs of one stage that the lineage reads, the newest. Past it, a warning.
MAX_RUNS_PER_STAGE = 2000
MAX_GRAPH_OBJECTS = 200  # how many objects of a run.json prefix list go into the graph (the run_io table gets all)

NODE_FIELDS = [
    ":ID",
    ":LABEL",
    "uri:String",
    "stage:Int",
    "drive:String",
    "bytes:Long",
    "modified:String",
    "run_id:String",
    "status:String",
    "git_sha:String",
    "instance_type:String",
    "odd:String",
    "scene:String",
    "start_us:Long",
    "load_gen:String",
]
EDGE_FIELDS = [":ID", ":START_ID", ":END_ID", ":TYPE", "load_gen:String"]


def sigv4_request(method, url, service, region, payload=None, headers=None):
    """Sign with botocore SigV4 and send with requests (for Neptune IAM auth)."""
    import boto3
    import requests
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest

    session = boto3.Session()
    creds = session.get_credentials().get_frozen_credentials()
    data = json.dumps(payload) if isinstance(payload, dict) else payload
    req = AWSRequest(method=method, url=url, data=data, headers={"Content-Type": "application/json", **(headers or {})})
    SigV4Auth(creds, service, region).add_auth(req)
    return requests.request(method, url, data=data, headers=dict(req.headers), timeout=60)


def uri(bucket, key):
    return f"s3://{bucket}/{key}"


def split_uri(u):
    if not u or not u.startswith("s3://"):
        return None, None
    b, _, k = u[5:].partition("/")
    return b, k


def drive_of(key):
    """The <drive> of raw/<drive>/…, validated/<drive>/… or clips/<drive>/…."""
    parts = key.split("/")
    return parts[1] if len(parts) > 2 else ""


class Graph:
    def __init__(self):
        self.nodes, self.edges = {}, {}

    def node(self, nid, label, **props):
        n = self.nodes.setdefault(nid, {":ID": nid, ":LABEL": label})
        # An S3Object takes the scan's label (such as Clip); other nodes keep theirs. Empty values never overwrite.
        if n[":LABEL"] == "S3Object" and label != "S3Object":
            n[":LABEL"] = label
        for k, v in props.items():
            if v is not None and v != "":
                n[k] = v
        return nid

    def edge(self, src, dst, typ):
        eid = f"{typ}:{src}->{dst}"
        self.edges.setdefault(eid, {":ID": eid, ":START_ID": src, ":END_ID": dst, ":TYPE": typ})

    def asset(self, u, label="S3Object", **props):
        b, _ = split_uri(u)
        return self.node(u, label if b else "External", **{"uri:String": u, **props})


def _list(s3, bucket, prefix, limit=MAX_PER_PREFIX):
    out = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if not obj["Key"].endswith("/"):
                out.append(obj)
                if len(out) >= limit:
                    return out
    return out


def _get_json(s3, bucket, key, missing_ok=False):
    try:
        return json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
    except Exception as e:  # one broken or unreadable object must not stop the whole build
        code = getattr(e, "response", {}).get("Error", {}).get("Code")
        # The artifacts bucket allows a list of runs/* only, so a GET of a missing key gives 403, not 404
        if not (missing_ok and code in ("NoSuchKey", "404", "AccessDenied", "403")):
            print(f"[warn] s3://{bucket}/{key}: {e}")
        return None


def scan_lake(s3, bucket, g):
    """Data lake Stage 1-3a. The derivations come from the QC manifests and the clip manifest.json files."""
    for n in range(1, STAGE_COUNT + 1):
        g.node(f"stage:{n}", "Stage", **{"stage:Int": n})
        if n > 1:
            g.edge(f"stage:{n - 1}", f"stage:{n}", "FEEDS")
    lake = {}
    for prefix, label, stage_no in LAKE_PREFIXES:
        objs = _list(s3, bucket, prefix)
        for obj in objs:
            key = obj["Key"]
            lbl = label
            if prefix == "anonymised/" and key.endswith(".anon.json"):
                lbl = "AnonymiseManifest"
            if prefix == "clips/":
                lbl = (
                    "ClipManifest"
                    if key.endswith("/manifest.json")
                    else "Captions"
                    if key.endswith("captions.json")
                    else "ClipTags"
                    if key.endswith("tags.json")
                    else label
                )
            nid = g.asset(
                uri(bucket, key),
                lbl,
                **{
                    "stage:Int": stage_no,
                    "drive:String": drive_of(key),
                    "bytes:Long": obj["Size"],
                    "modified:String": obj["LastModified"].isoformat(),
                },
            )
            g.edge(f"stage:{stage_no}", nid, "PRODUCES")
            lake[key] = nid
        print(f"[scan] s3://{bucket}/{prefix} -> {len(objs)} objects ({label})")
    # QC manifest -> source video
    for key, nid in list(lake.items()):
        if key.startswith(("validated/", "quarantine/")) and key.endswith(".json"):
            qc = _get_json(s3, bucket, key) or {}
            src = qc.get("s3_source")
            if src:
                g.edge(nid, g.asset(src, "RawRecording"), "DERIVED_FROM")
    # clip manifest.json -> source video; clip, captions.json and tags.json -> manifest
    folders = {}
    for key, nid in lake.items():
        if key.startswith("clips/"):
            folders.setdefault(key.rsplit("/", 1)[0], []).append((key, nid))
    for folder, items in folders.items():
        man_key = f"{folder}/manifest.json"
        if man_key not in lake:
            continue
        man_id = lake[man_key]
        src = (_get_json(s3, bucket, man_key) or {}).get("source")
        if src:
            g.edge(man_id, g.asset(src, "RawRecording"), "DERIVED_FROM")
        for _, nid in items:
            if nid != man_id:
                g.edge(nid, man_id, "DERIVED_FROM")
    return lake


def status_entries(s3, lake_bucket, lake_region=None, runs_region=None):
    """{bucket kind: [(stage, run_id)]} of the runs that catalog/status/ names, the newest MAX_RUNS_PER_STAGE of each
    stage. The key sets the identity; the record gives only the Region and the bucket. A record of another bucket or
    Region is skipped."""
    from concurrent.futures import ThreadPoolExecutor

    L = layout()
    keys = [o["Key"] for o in _list(s3, lake_bucket, "catalog/status/", limit=10**9)]
    with ThreadPoolExecutor(max_workers=16) as ex:
        recs = list(ex.map(lambda k: _get_json(s3, lake_bucket, k, missing_ok=True), keys))
    out = {}
    regions = {"datalake": lake_region, "artifacts": runs_region}
    for key, rec in zip(keys, recs):
        p = L.parse_key("datalake", key)
        if not p or p["template"] != "status" or not isinstance(rec, dict):
            if rec is not None:
                print(f"[warn] s3://{lake_bucket}/{key}: not a status record of stacks/layout.py; skipped")
            continue
        stage, rid = p["stage"], p["run_id"]
        kind = L.stage_bucket(stage)
        if kind is None or rec.get("bucket") != kind:
            continue  # a status-only stage has no run folder
        want = regions.get(kind)
        if want and rec.get("region") != want:
            print(f"[warn] s3://{lake_bucket}/{key}: run in {rec.get('region')!r}, this build reads {want}; skipped")
            continue
        out.setdefault(kind, []).append((stage, rid))
    for kind, runs in out.items():
        by_stage = {}
        for stage, rid in sorted(runs):  # a ULID sorts by time: the newest runs of a stage are the last
            by_stage.setdefault(stage, []).append(rid)
        out[kind] = []
        for stage, rids in by_stage.items():
            if len(rids) > MAX_RUNS_PER_STAGE:
                print(
                    f"[warn] catalog/status/stage={stage}/: {len(rids)} records; the newest {MAX_RUNS_PER_STAGE} "
                    "are in the lineage"
                )
            out[kind] += [(stage, r) for r in rids[-MAX_RUNS_PER_STAGE:]]
    return out


def _read_status_runs(s3, bucket, kind, known):
    """(run folder, run.json) of each run that a status record names; a run without run.json is skipped."""
    from concurrent.futures import ThreadPoolExecutor

    L = layout()

    def one(entry):
        try:
            prefix = L.run_prefix(entry[0], entry[1], kind)
        except ValueError:
            return None
        m = _get_json(s3, bucket, prefix + "run.json", missing_ok=True)
        if m is None:
            return None
        # The status key, not run.json, sets the run identity: a role that can write only its own prefix must not
        # overwrite the record of another stage or role.
        if valid_manifest(m) and (m["stage"], m["run_id"]) != tuple(entry):
            print(
                f"[warn] s3://{bucket}/{prefix}run.json: claims run {m['stage']}/{m['run_id']}, "
                f"not its prefix {entry[0]}/{entry[1]}; skipped"
            )
            return None
        return prefix, m

    with ThreadPoolExecutor(max_workers=16) as ex:
        return [r for r in ex.map(one, known) if r]


def scan_runs(s3, bucket, g, lake_bucket, lake_keys, runs_rows, io_rows, known=()):
    """The run nodes, their input and output edges and the table rows of each run of known in this bucket."""
    kind = "datalake" if bucket == lake_bucket else "artifacts"  # the bucket's name in stacks/layout.py
    known = sorted(set(known))
    items = _read_status_runs(s3, bucket, kind, known)
    print(f"[runs] catalog/status -> {len(items)} run.json ({len(known)} records for s3://{bucket})")
    n = 0
    for prefix, m in items:
        if not valid_manifest(m):
            if m is not None:
                print(f"[warn] s3://{bucket}/{prefix}run.json: not a run manifest, skipped")
            continue
        add_run(g, m, bucket, lake_bucket, lake_keys, runs_rows, io_rows, prefix)
        n += 1
    return n


# The node ID prefixes of the graph's own nodes: an input or output URI cannot use them
RESERVED_IDS = ("run:", "stage:", "req:", "scenario:", "result:", "cycle:")
# Copies of REQ_RE, NAME_RE and DRIVER_RE of scripts/alpasim_library.py, which this container lacks: a test compares
# them (docs/design/safety-evidence.md D6)
REQ_RE = re.compile(r"[A-Za-z][A-Za-z0-9._:-]{0,63}")
SCENARIO_KEY_RE = re.compile(r"[a-z][a-z0-9_-]{0,63}@[1-9][0-9]{0,8}/[a-z][a-z0-9_-]{0,63}")
DRIVER_RE = re.compile(r"[a-z][a-z0-9_]{1,63}(?:@(?:alpagym|candidate):[0-7][0-9a-hjkmnp-tv-z]{25})?")
LAUNCH_RE = re.compile(r"[A-Za-z0-9._-]{1,128}")
ODD_RE = re.compile(r"[a-z_]{1,32}=[a-z0-9_]{1,64}")  # key=value of containers/search_tags/tag_schema_v1.json, no tag_
SCENE_RE = re.compile(r"[A-Za-z0-9._:/-]{1,1024}")
# Stages whose params.requirement makes Run -> Requirement. A library launch has none: its requirements stay in the
# batch's scenarios.
REQUIREMENT_STAGES = ("alpasim",)
# Not in lineage.assets
EVIDENCE_LABELS = ("Requirement", "Scenario", "Result")
# A copy of the run reference rule of stacks/layout.py. The graph gets only the IDs and the edges of a Flywheel cycle:
# the verdict and the gain stay in cycle.json.
CYCLE_STAGE = "flywheel-cycle"
CYCLE_REF_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,31}/[0-7][0-9a-hjkmnp-tv-z]{25}")
RECORD_LABELS = ("Cycle",)
# run.json is untrusted, so its outputs (GENERATED_BY) are only the objects in its own run folder. The exceptions are
# the stages whose IAM write scope is outside it: caption writes the captions and tags of clips/, anonymise writes
# anonymised/.
LAKE_OUTPUTS = {"caption": re.compile(r"clips/.+\.(?:captions|tags)\.json"), "anonymise": re.compile(r"anonymised/.+")}


def run_key(m):
    return f"run:{m['stage']}/{m['run_id']}"


def _int(v) -> int:
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def valid_manifest(m) -> bool:
    """True if m has the form that add_run needs. GPU runtimes can write runs/: one broken record must not stop all."""
    if not isinstance(m, dict) or m.get("schema") != "physical-ai/run-manifest":
        return False
    if not (isinstance(m.get("stage"), str) and m["stage"] and isinstance(m.get("run_id"), str) and m["run_id"]):
        return False
    for k in ("compute", "code", "params"):
        if m.get(k) is not None and not isinstance(m[k], dict):
            return False
    for k in ("inputs", "outputs", "parents"):
        v = m.get(k)
        if v is not None and not (isinstance(v, list) and all(isinstance(e, dict) for e in v)):
            return False
        for e in v or []:
            if k != "parents" and not (isinstance(e.get("uri"), str) and e["uri"]):  # an empty :ID fails the bulk load
                return False
            # A URI becomes a node ID as it is, so it cannot claim a run or stage node
            if k != "parents" and e["uri"].startswith(RESERVED_IDS):
                return False
            if "objects" in e and not (
                isinstance(e["objects"], list) and all(isinstance(o, dict) for o in e["objects"])
            ):
                return False
    for k in ("exit_code", "duration_s"):
        if m.get(k) is not None and not isinstance(m[k], int):
            return False
    return True


def own_output(m, bucket, lake_bucket, u, folder) -> bool:
    """True if u can be an output of this run (LAKE_OUTPUTS)."""
    b, k = split_uri(u)
    if not b or b != bucket:
        return False
    if k.startswith(folder):
        return True
    lake = LAKE_OUTPUTS.get(m["stage"])
    return bool(lake and bucket == lake_bucket and lake.fullmatch(k))


def add_run(g, m, bucket, lake_bucket, lake_keys, runs_rows, io_rows, folder):
    rk = run_key(m)
    comp = m.get("compute") or {}
    code = m.get("code") or {}
    g.node(
        rk,
        "Run",
        **{
            "uri:String": m.get("run_uri"),
            "run_id:String": m.get("run_id"),
            "status:String": m.get("status"),
            "git_sha:String": code.get("git_sha"),
            "instance_type:String": comp.get("instance_type"),
            "stage:Int": stage_number(m.get("stage")),
            "modified:String": m.get("finished"),
        },
    )
    if stage_number(m.get("stage")):
        g.edge(rk, f"stage:{stage_number(m['stage'])}", "RAN_IN")
    for par in m.get("parents") or []:
        if par.get("stage") and par.get("run_id"):
            pk = f"run:{par['stage']}/{par['run_id']}"
            # The parent's own run.json sets its values: make a placeholder only if there is no node yet
            if pk not in g.nodes:
                g.node(pk, "Run", **{"run_id:String": par["run_id"], "uri:String": par.get("run_uri")})
            g.edge(rk, pk, "CHILD_OF")
    foreign = []
    for direction, side in (("in", "inputs"), ("out", "outputs")):
        for e in m.get(side) or []:
            objs = _entry_objects(e)
            # An input (USED) is this run's claim about itself, so any place is accepted. Outputs: only its own place.
            if direction == "out":
                foreign += [o[0] for o in objs if not own_output(m, bucket, lake_bucket, o[0], folder)]
                objs = [o for o in objs if own_output(m, bucket, lake_bucket, o[0], folder)]
            for u, etag, vid, size in objs:
                io_rows.append(
                    {
                        "run_key": rk,
                        "direction": direction,
                        "uri": u,
                        "name": e.get("name") or "",
                        "etag": str(etag or ""),
                        "version_id": str(vid or ""),
                        "size_bytes": _int(size),
                    }
                )
            for u, *_ in objs[:MAX_GRAPH_OBJECTS]:
                nid = g.asset(u, "Clip" if "/clips/" in u else "S3Object")
                if direction == "in":
                    g.edge(rk, nid, "USED")
                else:
                    g.edge(nid, rk, "GENERATED_BY")
                b, k = split_uri(u)
                # The artifacts bucket's clips/ are copies of the data lake's: link only a key that the scan found
                if b and b != lake_bucket and k.startswith("clips/") and k in lake_keys:
                    g.edge(nid, g.asset(uri(lake_bucket, k), "Clip"), "COPY_OF")
    if foreign:
        print(f"[warn] {rk}: {len(foreign)} output(s) outside s3://{bucket}/{folder} skipped (first: {foreign[0]!r})")
    # Requirements, scenarios and results come only from the artifacts bucket's records, never the data lake's runs/
    if bucket != lake_bucket:
        if m["stage"] in REQUIREMENT_STAGES:
            req = (m.get("params") or {}).get("requirement")
            for q in req.split(",") if isinstance(req, str) else []:
                nid = _requirement(g, q, rk)
                if nid:
                    g.edge(rk, nid, "VERIFIES")
        if m["stage"] == "alpasim-batch":
            add_batch_evidence(g, m, rk, bucket, folder)
        if m["stage"] == CYCLE_STAGE:
            add_cycle(g, m, rk)
    runs_rows.append(
        {
            "run_key": rk,
            "stage": m.get("stage") or "",
            "run_id": m.get("run_id") or "",
            "status": str(m.get("status") or ""),
            "exit_code": _int(m.get("exit_code")),
            "started": str(m.get("started") or ""),
            "finished": str(m.get("finished") or ""),
            "duration_s": _int(m.get("duration_s")),
            "instance_type": comp.get("instance_type") or "",
            "market": comp.get("market") or "",
            "git_sha": code.get("git_sha") or "",
            "run_uri": m.get("run_uri") or "",
            "parents": json.dumps(m.get("parents") or []),
            "params": json.dumps(m.get("params") or {}),
            "models": json.dumps(m.get("models") or []),
            "containers": json.dumps(m.get("containers") or []),
            "components": json.dumps(code.get("components") or []),
        }
    )


def _requirement(g, rid, where):
    """The requirement node req:<id>, or None with a warning for an ID of another format."""
    if not (isinstance(rid, str) and REQ_RE.fullmatch(rid)):
        print(f"[warn] {where}: requirement {rid!r} skipped (not an id {REQ_RE.pattern})")
        return None
    return g.node(f"req:{rid}", "Requirement")


def add_batch_evidence(g, m, rk, bucket, folder):
    """The Scenario, Requirement and Result nodes of an alpasim-batch run.json; a Result's uri is the file with its
    verdict. run.json is untrusted: a result must lie in the batch's folder and name a scenario of the same record."""
    own = f"s3://{bucket}/{folder}"
    listed = set()
    scenarios, results = m.get("scenarios"), m.get("results")
    for sc in scenarios if isinstance(scenarios, list) else []:
        key = sc.get("key") if isinstance(sc, dict) else None
        if not (isinstance(key, str) and SCENARIO_KEY_RE.fullmatch(key)):
            print(f"[warn] {rk}: scenario {key!r} skipped (not <library>@<version>/<id>)")
            continue
        odd = sc.get("odd") if isinstance(sc.get("odd"), list) else []
        scene, start = sc.get("scene"), sc.get("start_us")
        sid = g.node(
            f"scenario:{key}",
            "Scenario",
            **{
                "odd:String": ";".join(t for t in odd if isinstance(t, str) and ODD_RE.fullmatch(t)),
                "scene:String": scene if isinstance(scene, str) and SCENE_RE.fullmatch(scene) else None,
                "start_us:Long": int(start)
                if isinstance(start, str) and start.isdigit() and len(start) <= 12
                else None,
            },
        )
        listed.add(key)
        reqs = sc.get("requirements")
        for q in reqs if isinstance(reqs, list) else []:
            nid = _requirement(g, q, rk)
            if nid:
                g.edge(sid, nid, "VERIFIES")
    for res in results if isinstance(results, list) else []:
        res = res if isinstance(res, dict) else {}
        key, drv, u, launches = res.get("scenario"), res.get("driver"), res.get("uri"), res.get("runs")
        if not (
            key in listed
            and isinstance(drv, str)
            and DRIVER_RE.fullmatch(drv)
            and isinstance(u, str)
            and u.startswith(own)
            and ".." not in u
            and isinstance(launches, list)
            and all(isinstance(x, str) and LAUNCH_RE.fullmatch(x) for x in launches)
        ):
            print(
                f"[warn] {rk}: result {key!r} / {drv!r} skipped (its scenario must be listed in the same record, "
                f"its uri under {own})"
            )
            continue
        nid = g.node(f"result:alpasim-batch/{m['run_id']}/{key.split('/', 1)[1]}/{drv}", "Result", **{"uri:String": u})
        g.edge(nid, f"scenario:{key}", "OF")
        g.edge(nid, rk, "GENERATED_BY")
        for x in launches:
            pk = f"run:alpasim/{x}"
            if pk not in g.nodes:  # a placeholder, as for parents
                g.node(pk, "Run", **{"run_id:String": x, "uri:String": None})
            g.edge(nid, pk, "FROM")


def add_cycle(g, m, rk):
    """A Flywheel cycle run.json -> cycle:<run-id>, with USED and PRODUCED edges to the runs of cycle_used and
    cycle_produced."""
    params = m.get("params") or {}
    cid = g.node(f"cycle:{m['run_id']}", "Cycle", **{"run_id:String": m["run_id"], "uri:String": m.get("run_uri")})
    for param, typ in (("cycle_used", "USED"), ("cycle_produced", "PRODUCED")):
        value = params.get(param)
        for ref in value.split() if isinstance(value, str) else []:
            if not CYCLE_REF_RE.fullmatch(ref):
                print(f"[warn] {rk}: {param} {ref[:80]!r} skipped (not <stage>/<run-id>)")
                continue
            pk = f"run:{ref}"
            if pk not in g.nodes:  # a placeholder, as for parents
                g.node(pk, "Run", **{"run_id:String": ref.split("/", 1)[1], "uri:String": None})
            g.edge(cid, pk, typ)


def _entry_objects(e):
    """One input or output of run.json -> [(uri, etag, version_id, size)]. A prefix expands to each listed object."""
    u = e.get("uri") or ""
    if isinstance(e.get("objects"), list):  # a listed prefix (if empty, nothing; the prefix is not a node)
        b, _ = split_uri(u)
        return [(uri(b, o["key"]), o.get("etag"), None, o.get("size")) for o in e["objects"] if o.get("key")]
    if e.get("name") == "run_prefix" or not u:
        return []  # the run prefix itself (nothing if its list is empty)
    return [(u, e.get("etag"), e.get("version_id") or e.get("revision"), e.get("size"))]


def _write_table(catalog, ident, rows, schema):
    import pyarrow as pa

    tbl = pa.Table.from_pylist(rows, schema=schema)
    try:
        table = catalog.load_table(ident)
        # A derived table (rebuilt in full every time), so make it again if the columns change
        if [f.name for f in table.schema().fields] != schema.names:
            catalog.drop_table(ident)
            table = catalog.create_table(ident, schema=schema)
    except Exception:
        table = catalog.create_table(ident, schema=schema)
    table.overwrite(tbl)
    print(f"[iceberg] wrote {tbl.num_rows} rows to {ident}")
    return tbl.num_rows


def write_iceberg(g, runs_rows, io_rows, table_bucket_arn):
    """Write lineage.assets, runs and run_io to the Iceberg REST catalog of S3 Tables (pyiceberg)."""
    from pyiceberg.catalog import load_catalog
    import pyarrow as pa

    catalog = load_catalog(
        "s3tables",
        **{
            "type": "rest",
            "warehouse": table_bucket_arn,
            "uri": f"https://s3tables.{REGION}.amazonaws.com/iceberg",
            "rest.sigv4-enabled": "true",
            "rest.signing-name": "s3tables",
            "rest.signing-region": REGION,
        },
    )
    ns = "lineage"
    if (ns,) not in catalog.list_namespaces():
        catalog.create_namespace(ns)
    s, i64 = pa.string(), pa.int64()
    assets = [
        {
            "node_id": n[":ID"],
            "label": n[":LABEL"],
            "s3_key": split_uri(n.get("uri:String", ""))[1] or "",
            "stage": int(n.get("stage:Int") or 0),
            "drive_id": n.get("drive:String", ""),
            "size_bytes": int(n.get("bytes:Long") or 0),
            "modified_at": n.get("modified:String", ""),
        }
        for n in g.nodes.values()
        if n[":LABEL"] not in ("Stage", "Run", *EVIDENCE_LABELS, *RECORD_LABELS)
    ]
    counts = {
        "assets": _write_table(
            catalog,
            f"{ns}.assets",
            assets,
            pa.schema(
                [
                    ("node_id", s),
                    ("label", s),
                    ("s3_key", s),
                    ("stage", i64),
                    ("drive_id", s),
                    ("size_bytes", i64),
                    ("modified_at", s),
                ]
            ),
        ),
        "runs": _write_table(
            catalog,
            f"{ns}.runs",
            runs_rows,
            pa.schema(
                [
                    ("run_key", s),
                    ("stage", s),
                    ("run_id", s),
                    ("status", s),
                    ("exit_code", i64),
                    ("started", s),
                    ("finished", s),
                    ("duration_s", i64),
                    ("instance_type", s),
                    ("market", s),
                    ("git_sha", s),
                    ("run_uri", s),
                    ("parents", s),
                    ("params", s),
                    ("models", s),
                    ("containers", s),
                    ("components", s),
                ]
            ),
        ),
        "run_io": _write_table(
            catalog,
            f"{ns}.run_io",
            io_rows,
            pa.schema(
                [
                    ("run_key", s),
                    ("direction", s),
                    ("uri", s),
                    ("name", s),
                    ("etag", s),
                    ("version_id", s),
                    ("size_bytes", i64),
                ]
            ),
        ),
    }
    return counts


def to_csv(rows, fieldnames):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def prune_neptune(endpoint, gen, batch=10000):
    """Deletes the nodes and edges of older loads: the bulk loader only adds and updates. Run it after a successful
    load, so that a failed load leaves the graph in its last state, not empty."""
    base = f"https://{endpoint}:8182"
    if not re.fullmatch(r"[0-9TZ:-]+", gen):
        raise ValueError(f"bad load generation {gen!r}")
    total = 0
    for what, query in (
        (
            "edges",
            f"MATCH ()-[r]->() WHERE r.load_gen IS NULL OR r.load_gen <> '{gen}' "
            f"WITH r LIMIT {int(batch)} DELETE r RETURN count(*) AS deleted",
        ),
        (
            "nodes",
            f"MATCH (n) WHERE n.load_gen IS NULL OR n.load_gen <> '{gen}' "
            f"WITH n LIMIT {int(batch)} DETACH DELETE n RETURN count(*) AS deleted",
        ),
    ):
        for _ in range(1000):
            r = sigv4_request("POST", f"{base}/openCypher", "neptune-db", REGION, payload={"query": query})
            r.raise_for_status()
            n = int((r.json().get("results") or [{}])[0].get("deleted") or 0)
            total += n
            if n < batch:
                break
        print(f"[neptune] pruned stale {what} (not in load {gen})")
    print(f"[neptune] pruned {total} stale records after the load")
    return total


def load_neptune(s3, bucket, endpoint, loader_role_arn, g, gen):
    """Writes openCypher CSV to S3, loads it with the bulk loader and waits. Each node and edge gets load_gen = gen for
    prune_neptune."""
    s3.put_object(
        Bucket=bucket,
        Key="lineage/neptune/nodes.csv",
        Body=to_csv([{**n, "load_gen:String": gen} for n in g.nodes.values()], NODE_FIELDS),
    )
    s3.put_object(
        Bucket=bucket,
        Key="lineage/neptune/edges.csv",
        Body=to_csv([{**e, "load_gen:String": gen} for e in g.edges.values()], EDGE_FIELDS),
    )
    base = f"https://{endpoint}:8182"
    r = sigv4_request(
        "POST",
        f"{base}/loader",
        "neptune-db",
        REGION,
        payload={
            "source": f"s3://{bucket}/lineage/neptune/",
            "format": "opencypher",
            "iamRoleArn": loader_role_arn,
            "region": REGION,
            "failOnError": "TRUE",
            # Every load puts all records again: overwrite changed values
            "updateSingleCardinalityProperties": "TRUE",
        },
    )
    r.raise_for_status()
    load_id = r.json()["payload"]["loadId"]
    print(f"[neptune] load started: {load_id}")
    for _ in range(60):
        time.sleep(10)
        st = sigv4_request("GET", f"{base}/loader/{urllib.parse.quote(load_id)}", "neptune-db", REGION).json()
        status = st["payload"]["overallStatus"]["status"]
        print(f"[neptune] {status}")
        if status == "LOAD_COMPLETED":
            return load_id
        if status.startswith(("LOAD_FAILED", "LOAD_CANCELLED")):
            raise RuntimeError(f"Neptune load failed: {json.dumps(st)[:2000]}")
    raise TimeoutError("Neptune load did not complete in 10 min")


def verify_neptune(endpoint):
    """The graph's node and edge counts."""
    base = f"https://{endpoint}:8182"
    q = "MATCH (n) WITH count(n) AS nodes MATCH ()-[r]->() RETURN nodes, count(r) AS edges"
    r = sigv4_request("POST", f"{base}/openCypher", "neptune-db", REGION, payload={"query": q})
    r.raise_for_status()
    res = r.json()["results"][0]
    print(f"[verify] graph has {res['nodes']} nodes / {res['edges']} edges")
    return res


def build_graph(s3_lake, lake_bucket, s3_runs=None, runs_bucket=None, lake_region=None, runs_region=None):
    """Scans only, with no AWS writes. The *_region values skip the runs of another Region (None: no check)."""
    g, runs_rows, io_rows = Graph(), [], []
    lake = scan_lake(s3_lake, lake_bucket, g)
    known = status_entries(s3_lake, lake_bucket, lake_region, runs_region)
    nruns = scan_runs(
        s3_lake,
        lake_bucket,
        g,
        lake_bucket,
        lake,
        runs_rows,
        io_rows,
        known.get("datalake", ()),
    )
    if runs_bucket and runs_bucket != lake_bucket:
        nruns += scan_runs(s3_runs, runs_bucket, g, lake_bucket, lake, runs_rows, io_rows, known.get("artifacts", ()))
    return g, runs_rows, io_rows, nruns


def main():
    import boto3

    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", required=True, help="data lake bucket (PhysicalAiAutoIngest)")
    ap.add_argument("--table-bucket-arn", required=True)
    ap.add_argument("--neptune-endpoint", required=True)
    ap.add_argument("--loader-role-arn", required=True)
    ap.add_argument("--runs-bucket", help="Artifacts bucket with runs/<stage>/<run-id>/run.json (PhysicalAiAutoBase)")
    ap.add_argument("--runs-region", help="region of --runs-bucket (default: this region)")
    args = ap.parse_args()

    s3 = boto3.client("s3", region_name=REGION)
    s3_runs = boto3.client("s3", region_name=args.runs_region or REGION)
    g, runs_rows, io_rows, nruns = build_graph(
        s3, args.bucket, s3_runs, args.runs_bucket, REGION, args.runs_region or REGION
    )
    counts = write_iceberg(g, runs_rows, io_rows, args.table_bucket_arn)
    gen = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    load_id = load_neptune(s3, args.bucket, args.neptune_endpoint, args.loader_role_arn, g, gen)
    prune_neptune(args.neptune_endpoint, gen)
    res = verify_neptune(args.neptune_endpoint)

    brief = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "iceberg_rows": counts,
        "neptune_load_id": load_id,
        "runs": nruns,
        "graph": res,
        "nodes": len(g.nodes),
        "edges": len(g.edges),
    }
    s3.put_object(Bucket=args.bucket, Key="lineage/brief/latest.json", Body=json.dumps(brief, indent=2))
    print(f"[done] {json.dumps(brief)}")


if __name__ == "__main__":
    sys.exit(main())
