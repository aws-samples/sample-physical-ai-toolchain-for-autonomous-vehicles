#!/usr/bin/env python3
"""dataset_import.py: the job of `pai data import` (docs/design/datasets.md D2, D3): one child of an import's Batch
array job, which imports one shard of scenes of a public dataset.

  python3 dataset_import.py --lake L --restricted R
      L the data lake (the catalogue, the run folders and the clips), R the restricted bucket (the staged origin).
      env from pai data import: IMPORT_RUN_IDS (the run ID of each shard, in shard order), IMPORT_NCORE (1: the job
      definition installed the NCore sets) and IMPORT_NCORE_SET (the adapter's ncore_pip set, which it installed too);
      from Batch: AWS_BATCH_JOB_ARRAY_INDEX (none for one shard); from the job
      definition: IMPORT_TARGETS (<region>=<artifacts bucket>,…, the only buckets that the role writes outside the
      home Region), IMPORT_CAMERA_SOURCE (anonymised with -c anonymise=true, else origin: the camera frames of an
      NCore sequence of the raw/ route) and, with PhysicalAiAutoBase in the home Region, HF_TOKEN (an ECS secret of
      base/hf-secret-arn that only the execution role reads). The job takes HF_TOKEN out of the environment first,
      before anything else runs and before any subprocess (ffmpeg, pyarrow, ncore), and gives it only to the Hub
      origin of a Hugging Face adapter (dataset_origin.Hub: an Authorization header to huggingface.co over https).

The steps of one child:
1. Its run ID (IMPORT_RUN_IDS[index]) and plan.json in its run folder runs/stage=dataset-import/…/run_id=<id>/ of the
   data lake: pai data import wrote it with the run's register and status records (plan_record(), plan_errors()).
2. The claim of the run (scripts/run_catalog.py claim). Before it nothing is written; a refusal exits 2.
3. The checks, each a reason in run.json: the source record (catalog/sources/<src>.json), no source tombstone
   (catalog/erasures/source-<src>.json), the licence record of the plan (of this source: the import carries its texts
   with the data and decides nothing from them), the plan's target that of the source's class (route, pii_class), the
   source's adapter (dataset_adapters.get), and for a fetched origin the values of its pins (pins.env, the adapter's
   origin_pins; a release index beside pins.env must have the sha256 of its pin), the revision of the shard's scenes
   (the adapter's revision(): the release pins and those scenes' pins) the same as the plan's (plan.json revision:
   the job's pins.env is the deployed copy of pins/), and on the Hub the token.
4. The adapter's fetch of the shard, through dataset_origin: Staged reads the staged origin (no pin), Pinned checks
   each upstream file against its pin. The job writes nothing before fetch returns, and run.json lists each file read
   (its URI, size, sha256 and version); a list of more than READ_INLINE files goes to reads-<sha256>.json beside
   it, which run.json names with its sha256. A manifest sha256 that the adapter made in the fetch (Fetched.meta
   manifest_sha256: an origin pinned by its release, not by scene) goes to run.json params.manifests.
5. For each scene: the adapter's camera streams (a scene that fails their checks, or lacks a camera of the plan, is
   refused before anything of it is written), its map (dataset_maps.prepare: the adapter's maps(), checked; a map is
   never discarded), its measured facts (dataset_clips.measure: frames, frame rates, duration and windows; the map's
   files; the adapter's measure(); stacks/modalities.py), its drive record catalog/drives/<drive_id>.json (drive_id:
   dataset_adapters.drive_id; with the measured facts), created once with If-None-Match (an earlier import's record
   of the same scene goes on; another drive's, an erasing or an erased one refuses the scene), the fence, then each
   camera's clips and done
   record (dataset_clips.write_camera), clips.json (dataset_clips.join; not with --no-caption, so that no caption job
   starts), the map into maps/source=<src>/drive_id=<id>/run_id=<run>/ of the artifacts bucket (dataset_maps.write:
   native/ unchanged, map.xodr, map_check.json last), and with --ncore the adapter's NCore sequence and its checks
   (dataset_ncore.py) into ncore/source=<src>/drive_id=<id>/run_id=<run>/ there, its checks/checks.json last; its
   facts of the poses and the lidar join the drive's measured facts. A scene of an unredacted source takes the raw/
   route instead (_raw): one video of each camera with the records of pai data upload in the restricted bucket, so
   that QC, EgoBlur (with -c anonymise=true) and split make its clips, as they do for the operator's upload. Its NCore
   sequence then takes each camera's frames from the anonymise job's blurred video of that raw/ video (the data
   lake's anonymised/…/<camera>.mp4, only with a PASS .anon.json that names it: blurred_fresh; else the scene fails
   with anonymised_missing:<camera>), as the recording's NCore job does with --camera-source anonymised: so a
   scene's sequence comes from a second import with --ncore after its anonymise jobs.
6. run.json in its run folder and the final status (drive_catalog.job_end). Its params.profile holds the source's
   declared profile (the adapter's), the measured facts of each drive done with its checks (the verdict, S3 URI and
   sha256 of each check's output: NCore's checks.json, the map check's map_check.json) and their total
   (docs/design/datasets.md D10).
The pin mode (plan.json pin: true; D13): after step 3, the adapter's pin() reads every file of each scene's pins and
the job writes their pins.toml lines to pins.txt of its run folder, then step 6. Nothing else is written.
Exit codes: 0 every scene done; 1 a check, the fetch or a scene failed (run.json names each reason); 2 a bad env var,
a bad plan or no claim (nothing written).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # the modules next to this one under python3 -I

import dataset_adapters as A  # noqa: E402  (standard library at import)
import dataset_clips as C  # noqa: E402
import dataset_maps as MP  # noqa: E402
import dataset_origin as O  # noqa: E402

STAGE = "dataset-import"
PLAN_SCHEMA = 1
PLAN_MAX = 1 << 20
RUN_SCHEMA = "physical-ai/run-manifest"  # run.json (scripts/lineage/run_manifest.py SCHEMA)
# A longer list of origin reads goes to reads-<sha256>.json, so that run.json stays below the 1 MiB that the CLI reads
READ_INLINE = 1000
# Where a source's scenes go, by its class (D3)
TARGETS = ("datalake", "raw")
# The raw/ records, as bin/data_upload.py writes them for a camera video
FILES_SCHEMA = "physical-ai/recording-files"
CONTENT_TYPES = {".json": "application/json", ".png": "image/png", ".jpg": "image/jpeg", ".mp4": "video/mp4"}
# NCore copies hold poses and can hold a georeference, so they get the class of the restricted payloads
NCORE_PII = "unredacted"
# IMPORT_CAMERA_SOURCE (-c anonymise sets it in the job definition): an NCore sequence takes the origin's frames, or
# on the raw/ route the anonymise job's blurred videos
CAMERA_SOURCES = ("origin", "anonymised")
ANON_JSON_MAX = 1 << 20
_CAMERA = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


def drive_catalog():
    return C.split().drive_catalog()


# --- plan.json -----------------------------------------------------------------------------------------------------
def plan_record(
    run_id: str,
    *,
    source: str,
    licence_record: str,
    shard: int,
    shards: int,
    scenes: list,
    cameras: list,
    window: int,
    caption: bool,
    ncore: bool,
    target: str,
    region: str,
    revision=None,
    pin: bool = False,
) -> dict:
    """plan.json of one shard's run (pai data import writes it, the job reads it). scenes: [{id, drive_id}];
    revision: the pins of a fetched origin that the plan named ({role: value}; the job refuses other ones); pin: the
    pin mode (D13: the scenes' pins.toml lines into pins.txt, nothing else)."""
    return {
        "schema_version": PLAN_SCHEMA,
        "run_id": run_id,
        "source": source,
        "licence_record": licence_record,
        "shard": shard,
        "shards": shards,
        "scenes": list(scenes),
        "cameras": list(cameras),
        "window": window,
        "caption": caption,
        "ncore": ncore,
        "target": target,
        "region": region,
        **({"revision": dict(revision)} if revision is not None else {}),
        **({"pin": True} if pin else {}),
    }


def plan_errors(doc, run_id: str) -> list:
    """The errors of plan.json ([] when it passes): its run, each value by its rule, and each scene's drive ID by the
    D2 rule, so that a plan cannot make the job write another source's or another drive's keys."""
    L = A.L
    if not isinstance(doc, dict) or doc.get("schema_version") != PLAN_SCHEMA:
        return [f"not a plan.json of schema_version {PLAN_SCHEMA}"]
    errors = [] if doc.get("run_id") == run_id else ["plan.json names another run"]
    src = doc.get("source")
    if not isinstance(src, str) or not L.SOURCE_RE.fullmatch(src):
        return errors + ["source: not a source ID"]
    whole = lambda v, lo, hi: isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi  # noqa: E731
    if not (isinstance(doc.get("licence_record"), str) and doc["licence_record"].startswith(src + "-l")):
        errors.append(f"licence_record: expected {src}-l<NNN>")
    if not (whole(doc.get("shards"), 1, 1000) and whole(doc.get("shard"), 0, doc["shards"] - 1)):
        errors.append("shard, shards: expected 0 <= shard < shards")
    if not whole(doc.get("window"), 1, 9999):
        errors.append("window: 1 to 9999 seconds")
    if not (
        isinstance(doc.get("cameras"), list)
        and doc["cameras"]
        and all(isinstance(c, str) and _CAMERA.fullmatch(c) for c in doc["cameras"])
    ):
        errors.append("cameras: a list of camera IDs")
    if doc.get("target") not in TARGETS or not all(isinstance(doc.get(k), bool) for k in ("caption", "ncore")):
        errors.append(f"target: one of {', '.join(TARGETS)}; caption and ncore: true or false")
    if doc.get("pin", False) is not False and doc.get("pin") is not True:
        errors.append("pin: true, or left out")
    if not (isinstance(doc.get("region"), str) and re.fullmatch(r"[a-z]{2}(-gov)?-[a-z]+-[0-9]", doc["region"])):
        errors.append("region: the GPU Region of the artifacts bucket")
    rev = doc.get("revision", {})
    if not (
        isinstance(rev, dict)
        and len(rev) <= A.REVISION_MAX  # dataset_adapters.get refuses an adapter whose shards give more
        and all(isinstance(k, str) and isinstance(v, str) and len(k) <= 64 and len(v) <= 128 for k, v in rev.items())
    ):
        errors.append("revision: {role: pin value} of the fetched origin")
    scenes = doc.get("scenes")
    if not (isinstance(scenes, list) and scenes):
        return errors + ["scenes: a list of {id, drive_id}"]
    for i, s in enumerate(scenes):
        try:
            ok = isinstance(s, dict) and set(s) == {"id", "drive_id"} and s["drive_id"] == A.drive_id(src, s["id"])
        except ValueError:
            ok = False
        if not ok:
            errors.append(f"scenes[{i}]: expected {{id, drive_id}} with the drive ID of the D2 rule")
    return errors


# --- the records of a drive ---------------------------------------------------------------------------------------
def _utc(t_ns: int) -> datetime.datetime:
    return datetime.datetime.fromtimestamp(t_ns / 1e9, datetime.timezone.utc)


def start_of(policy: str, t_ns):
    """The scene's start in shared records, by the source's metadata_policy: precise -> the UTC time, date-only -> the
    date, month-only -> the month. None without a time base."""
    if t_ns is None:
        return None
    d = _utc(t_ns)
    return {
        "precise": d.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "date-only": d.strftime("%Y-%m-%d"),
        "month-only": d.strftime("%Y-%m"),
    }[policy]


# An earlier import's drive record with the same values of these fields goes on
IDENTITY = ("drive_id", "source", "kind", "pii", "scene")


def drive_record(source: dict, scene_id: str, did: str, t_ns, licence: dict, cameras=None, measured=None) -> dict:
    """The shared drive record of an imported scene (the fence of every later job reads it), with the licence values
    that split puts into its sidecars and the drive's measured facts (stacks/modalities.py measured()). cameras: the
    raw/ route's video drive (kind video, QC's expected cameras); else kind import."""
    rec = {
        "schema_version": 1,
        "drive_id": did,
        "source": source["source"],
        "kind": "video" if cameras else "import",
        "pii": source["pii"],
        "status": "active",
        "scene": scene_id,
        "licence": licence,
        **({"cameras": list(cameras)} if cameras else {}),
        **({"measured": measured} if measured else {}),
    }
    if t_ns is not None:
        if source["metadata_policy"] == "month-only":
            rec["month"] = start_of("month-only", t_ns)
        else:
            rec["date"] = start_of("date-only", t_ns)
        if source["metadata_policy"] == "precise":
            rec["time_base_ns"] = t_ns
    return rec


def claim_drive(dc, lake, rec: dict) -> None:
    """Creates the drive record once; an earlier import's record of the same scene (IDENTITY; its licence values can
    be an older record's) goes on. Refused (RC.Refused) for another drive's record or one that is erasing or erased;
    then the fence."""
    key = dc.L.drive_key(rec["drive_id"])
    if not dc.RC._create(lake, key, rec):
        got = dc.read(lake, key)
        old = got[0] if got else {}
        if any(old.get(k) != rec[k] for k in IDENTITY) or old.get("status") != "active":
            raise dc.RC.Refused(f"{key} holds another drive, or the drive is erasing or erased: not imported")
    dc.fence(lake, rec["drive_id"])


def licence_view(lic: dict) -> dict:
    """The licence values that every sidecar and run record carries: the record, the licence and its URL, the
    attribution, the entire notice and the citation."""
    keys = ("licence_record", "licence_id", "url", "attribution", "notice", "citation")
    return {k: lic[k] for k in keys if lic.get(k) is not None}


def route(pii: str) -> str:
    """The target of a source's scenes by its pii class (D3): redacted or none -> clips/ of the data lake
    ("datalake"); unredacted -> camera videos in raw/ of the restricted bucket with the records of pai data upload
    ("raw"), so that the chain of the operator's upload runs (QC, EgoBlur with -c anonymise=true, split into
    clips/)."""
    return "datalake" if pii in A.L.PII_READABLE else "raw"


def pii_class(source: dict) -> str:
    """The class that routes a source's scenes: its pii, or unredacted with private_places, as for a drive of the
    operator (s3_put.clip_class: a blur does not remove a place that identifies a person). Such a source takes the raw/
    route, and the anonymise job and split keep its clips unredacted."""
    return "unredacted" if source.get("private_places") else source["pii"]


def blurred_key(L, source: str, drive_id: str, camera: str) -> str:
    """The data lake's key of the anonymise job's blurred video of a raw/ camera (its .anon.json is beside it)."""
    return L.drive_prefix("anonymised", source, drive_id) + f"{camera}.mp4"


def blurred_fresh(doc, L, restricted: str, source: str, drive_id: str, camera: str) -> bool:
    """A .anon.json of the anonymise job that is PASS and names the raw/ video of the camera as its original (the
    rule of ncore_convert.anonymised_fresh)."""
    original = f"s3://{restricted}/{L.payload_key('raw', source, drive_id, f'{camera}.mp4')}"
    return isinstance(doc, dict) and doc.get("verdict") == "PASS" and (doc.get("original") or {}).get("uri") == original


# --- the job --------------------------------------------------------------------------------------------------------
def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def targets(text: str) -> dict:
    """IMPORT_TARGETS (<region>=<bucket>,…) -> {region: bucket}."""
    out = {}
    for item in (text or "").split(","):
        region, _, bucket = item.strip().partition("=")
        if region and bucket:
            out[region] = bucket
    return out


def _json(store, key: str, limit: int = PLAN_MAX):
    dc = drive_catalog()
    got = store.get(key, limit=limit)
    return None if got is None else dc.RC._loads(got[0], key, limit)


def _load_pins(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return O.read_pins(f.read())


def checks(dc, lake, plan: dict, adapter_of=A.get) -> tuple:
    """(source record, licence record, adapter) of the plan, or RC.Refused with the reason. lake: the catalogue's
    store."""
    L, RC, src = dc.L, dc.RC, plan["source"]
    if lake.get(L.source_tombstone_key(src), limit=dc.RECORD_MAX_BYTES) is not None:
        raise RC.Refused(f"the source {src} is erased (catalog/erasures/source-{src}.json): never imported again")
    got = dc.read(lake, L.source_key(src))
    source = got[0] if got else None
    if source is None or dc.validate("sources", source):
        raise RC.Refused(f"no valid source record catalog/sources/{src}.json")
    got = dc.read(lake, f"catalog/licences/{plan['licence_record']}.json")
    lic = got[0] if got else None
    if lic is None or lic.get("source") != src or dc.validate("licences", lic):
        raise RC.Refused(
            f"no valid licence record {plan['licence_record']} of {src}: the import names it in each "
            "sidecar (pai data catalog import)"
        )
    if route(pii_class(source)) != plan["target"]:
        raise RC.Refused(
            f"the source {src} is of class {pii_class(source)} (pii, private_places): its clips go to "
            f"{route(pii_class(source))}, not {plan['target']} (docs/design/datasets.md D3)"
        )
    try:
        adapter = adapter_of(src)
    except A.NoAdapter as e:
        raise RC.Refused(str(e)) from None
    return source, lic, adapter


def origin_of(adapter, s3, restricted: str, source: str, pins_path: str, token=None, hub=None):
    """The adapter's origin (dataset_origin): Staged for a staged one; for a fetched one, the values of pins.env
    (Refused when a pin has no value) in Pinned, or in Hub with the token for a Hugging Face upstream (Refused
    without one). hub: the Hub's HTTPS opener (the tests give a fake one)."""
    if adapter.origin == "staged":
        return O.Staged(s3, restricted, source)
    pins = O.expected(adapter, _load_pins(pins_path))
    if adapter.upstream.startswith(O.HUB_SCHEME) and not token:
        raise O.Refused(
            "no Hugging Face token in the job (HF_TOKEN: the ECS secret of base/hf-secret-arn, with "
            "PhysicalAiAutoBase in the data lake's Region and PhysicalAiAutoIngest deployed after it), or "
            "it holds no hf_ token (secrets set hf)"
        )
    # A release index lies beside pins.env (the PhysicalAiAutoIngest deploy puts both into the code prefix)
    return O.fetched(adapter, pins, token, hub, index_dir=os.path.dirname(os.path.abspath(pins_path)))


def take_token(env) -> str:
    """HF_TOKEN (and HUGGING_FACE_HUB_TOKEN) taken out of env and of os.environ, so that no subprocess gets it; the
    value only when it is a token (hf_…: the secret's generated value before secrets set hf is not one)."""
    got = ""
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        for e in (env, os.environ):
            v = e.pop(name, None) if hasattr(e, "pop") else None
            got = got or (v or "")
    return got if got.startswith("hf_") and got.isprintable() and " " not in got else ""


def run_job(
    s3,
    lake_bucket: str,
    restricted: str,
    env=None,
    clients=None,
    adapter_of=A.get,
    encode=None,
    pins_path=None,
    hub=None,
    token=None,
) -> int:
    """One child (module doc). s3: the client of the home Region; clients(region): an S3 client of a GPU Region
    (default boto3); encode: the frame encoder of dataset_clips (the tests give one); pins_path: pins.env (default:
    next to this file); hub: the HTTPS opener of a Hugging Face origin (default dataset_origin.https_opener); token:
    the HF token that main() took (None: take it from env here)."""
    env = os.environ if env is None else env
    token = take_token(env) if token is None else token  # first: no later step, and no subprocess, sees it in env
    dc = drive_catalog()
    L, RC = dc.L, dc.RC
    ids = [x for x in (env.get("IMPORT_RUN_IDS") or "").split(",") if x]
    index = env.get("AWS_BATCH_JOB_ARRAY_INDEX", "0")
    if not index.isdigit() or int(index) >= len(ids) or not L.RUN_ID_RE.fullmatch(ids[int(index)]):
        print(f"unexpected environment: IMPORT_RUN_IDS has no run ID at index {index[:8]!r}", file=sys.stderr)
        return 2
    run_id = ids[int(index)]
    lake = RC.Boto3Store(lake_bucket, RC.host_region(env) or "", client=s3)
    run_key = L.key_for("run", "datalake", stage=STAGE, run_id=run_id, path="plan.json")
    try:
        plan = _json(lake, run_key)
        errors = plan_errors(plan, run_id)
        if errors:
            raise ValueError(f"{run_key}: " + "; ".join(errors))
        rec, _ = RC.claim(
            lake, STAGE, run_id, compute=RC.compute_ids(env, RC.Imds({"AWS_EC2_METADATA_DISABLED": "true"}))
        )
    except (ValueError, RC.CatalogError) as e:
        print(f"refused: {e}: nothing is written", file=sys.stderr)
        return 2
    job = dc.Job(STAGE, run_id, rec["attempt"])
    final = {
        "started": _now(),
        "done": [],
        "failed": {},
        "reasons": [],
        "revision": {},
        "manifests": {},
        "outputs": [],
        "licence": {},
        "origin": {},
        "read": [],
        "profile": {},
        "inputs": [],
    }
    try:
        _import(dc, s3, lake, restricted, plan, env, clients, adapter_of, encode, pins_path, final, token, hub)
    except (RC.Refused, O.Refused, A.NoAdapter, ValueError) as e:
        final["reasons"].append(str(e)[:300])
    except Exception as e:  # noqa: BLE001  an unexpected error ends the run failed (error:<type> (<S3 call>))
        op = getattr(e, "operation_name", "")  # botocore's call, e.g. PutObject: which grant is missing
        final["reasons"].append(f"error:{type(e).__name__}" + (f" ({op})" if op else ""))
    ok = not final["reasons"] and not final["failed"]
    try:
        _reads(dc, s3, lake, plan, final)
    except Exception as e:  # noqa: BLE001  run.json keeps the whole list; the reason names the failed write
        final["reasons"].append(f"reads:{type(e).__name__}")
        ok = False
    dc.job_end(lake, job, succeeded=True, passed=ok, run_store=lake, run_json=_run_json(plan, lake_bucket, final, L))
    for scene, why in final["failed"].items():
        print(f"refused: scene {scene[:40]}: {why}", file=sys.stderr)
    for why in final["reasons"]:
        print(f"refused: {why}", file=sys.stderr)
    print(f"imported {len(final['done'])} of {len(plan['scenes'])} scenes of shard {plan['shard']} ({run_id})")
    return 0 if ok else 1


def _import(
    dc, s3, lake, restricted, plan, env, clients, adapter_of, encode, pins_path, final, token=None, hub=None
) -> None:
    RC, src = dc.RC, plan["source"]
    source, lic, adapter = checks(dc, lake, plan, adapter_of)
    final["licence"] = licence_view(lic)
    final["profile"] = {**A.profile_of(adapter), "drives": {}}
    cameras = [c for c in plan["cameras"] if c in adapter.cameras]
    if cameras != plan["cameras"]:
        raise ValueError(f"cameras {plan['cameras']}: the adapter has {list(adapter.cameras)}")
    if plan["ncore"] and (
        not adapter.ncore or env.get("IMPORT_NCORE") != "1" or env.get("IMPORT_NCORE_SET", "") != adapter.ncore_pip
    ):
        raise RC.Refused(
            "--ncore: the adapter writes no NCore, or the NCore sets are not installed (IMPORT_NCORE, IMPORT_NCORE_SET)"
        )
    cam_source = env.get("IMPORT_CAMERA_SOURCE") or "origin"
    if cam_source not in CAMERA_SOURCES:
        raise RC.Refused(f"IMPORT_CAMERA_SOURCE {cam_source[:20]!r}: one of {', '.join(CAMERA_SOURCES)}")
    cam_source = cam_source if plan["target"] == "raw" else "origin"  # a redacted source's frames are blurred
    if plan["ncore"] and cam_source == "anonymised" and not adapter.ncore_blurred:
        raise RC.Refused(
            "--ncore: with [stages.anonymise] enabled = true the sequence takes each camera from the blurred video, and "
            "this adapter's to_ncore takes only the origin's frames (dataset_adapters.Adapter.ncore_blurred)"
        )
    origin = origin_of(
        adapter,
        s3,
        restricted,
        src,
        pins_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "pins.env"),
        token,
        hub,
    )
    # Reads and checks the release index, if any, before any read of the upstream
    revision = adapter.revision(origin, [s["id"] for s in plan["scenes"]])
    final.update(origin={"kind": origin.kind, "uri": origin.uri}, revision=revision, read=origin.read)
    if "revision" in plan and plan["revision"] != revision:
        raise O.Refused(
            "the job's pins.env has other origin revisions than the plan named (pins/ of the checkout): "
            "deploy PhysicalAiAutoIngest from that checkout, then plan the import again"
        )
    if plan.get("pin"):
        _pin(dc, s3, lake, plan, adapter, origin, final)
        return
    origin.want = {"cameras": list(cameras), "ncore": plan["ncore"]}
    region = plan["region"]
    arts = targets(env.get("IMPORT_TARGETS", ""))
    # NCore and maps go to the artifacts bucket of the plan's GPU Region
    gpu = plan["ncore"] or A.writes_maps(adapter)
    if gpu and region not in arts:
        raise RC.Refused(f"{region}: no artifacts bucket of this deployment (IMPORT_TARGETS: [global] gpu_regions)")
    gpu_s3 = (clients or _boto3_client)(region) if gpu else None
    out_s3, out_store = s3, lake
    scenes = [A.Scene(s["id"]) for s in plan["scenes"]]
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        fetched = adapter.fetch(origin, scenes, work / "origin")
        final["manifests"] = {
            f.scene.id: f.meta["manifest_sha256"] for f in fetched if isinstance(f.meta.get("manifest_sha256"), str)
        }
        by_id = {f.scene.id: f for f in fetched}
        for s in plan["scenes"]:
            f = by_id.get(s["id"])
            if f is None:
                final["failed"][s["id"]] = "the origin does not hold the scene"
                continue
            try:
                _scene(
                    dc,
                    plan,
                    source,
                    lic,
                    adapter,
                    f,
                    s["drive_id"],
                    cameras,
                    lake,
                    out_s3,
                    out_store,
                    gpu_s3,
                    arts.get(region),
                    origin,
                    work / s["drive_id"],
                    encode,
                    final,
                    restricted,
                    cam_source,
                )
                final["done"].append(s["id"])
            except (RC.Refused, ValueError, RuntimeError) as e:
                final["failed"][s["id"]] = str(e)[:300]


def _reads(dc, s3, lake, plan, final) -> None:
    """A list of more than READ_INLINE origin reads (a TruckScenes shard reads each member of a zip) goes to
    reads-<sha256>.json in the run folder, and run.json's params.read names that file with its sha256, its count of
    files and their bytes. run.json stays small for the readers that read every run (pai runs, pai data sources)."""
    read = final["read"]
    if not isinstance(read, list) or len(read) <= READ_INLINE:
        return
    body = (json.dumps(read, indent=0, sort_keys=True) + "\n").encode("utf-8")
    sha = hashlib.sha256(body).hexdigest()
    # Named by its content: a second attempt of the run writes another file, never the one that run.json names
    key = dc.L.key_for("run", "datalake", stage=STAGE, run_id=plan["run_id"], path=f"reads-{sha}.json")
    dc.s3_put().put(s3, lake.bucket, key, body=body, pii="none", run=plan["run_id"], content_type="application/json")
    final["read"] = {
        "uri": f"s3://{lake.bucket}/{key}",
        "sha256": sha,
        "files": len(read),
        "bytes": sum(int(r.get("bytes") or 0) for r in read),
    }


def _pin(dc, s3, lake, plan, adapter, origin, final) -> None:
    """The pin mode (D13): the adapter's pins.toml lines of the plan's scenes -> pins.txt of the run folder in the data
    lake. It writes no drive record, clip, raw/ video, map or NCore sequence. A scene that the adapter cannot pin is a
    failed scene of run.json."""
    if not A.writes_pins(adapter):
        raise dc.RC.Refused(f"--pin: the {plan['source']} adapter makes no pins in the job")
    scenes = [A.Scene(s["id"]) for s in plan["scenes"]]
    other = [sc.id for sc in scenes if sc.id not in adapter.pinnable]
    if other:
        raise dc.RC.Refused(f"--pin: {other[0][:60]!r} is not a scene that the {plan['source']} adapter pins")
    with tempfile.TemporaryDirectory() as td:
        got = adapter.pin(origin, scenes, Path(td))
    final["failed"].update(got["failed"])
    final["done"] += [sc.id for sc in scenes if sc.id not in got["failed"]]
    if not got["lines"]:
        return
    key = dc.L.key_for("run", "datalake", stage=STAGE, run_id=plan["run_id"], path="pins.txt")
    body = ("\n".join(got["lines"]) + "\n").encode("utf-8")
    dc.s3_put().put(s3, lake.bucket, key, body=body, pii="none", run=plan["run_id"], content_type="text/plain")
    final["outputs"].append(("pins", f"s3://{lake.bucket}/{key}"))
    print(body.decode("utf-8"), end="")
    print(
        f"pins: s3://{lake.bucket}/{key}: add these lines to pins/pins.toml and SCENES of the adapter, then deploy "
        "PhysicalAiAutoIngest"
    )


def _measured(streams: dict, window: int, raw: bool, scene_map=None, extra=None) -> dict:
    """The drive's measured facts (dataset_clips.measure, the map's files and the adapter's measure(), then
    stacks/modalities.py measured(): a fact outside the vocabulary refuses the scene). The raw/ route leaves the
    windows out: split cuts them later, from the video's first frame."""
    got = C.measure(streams, window)
    if raw:
        got.pop("windows", None)
        for c in got["cameras"].values():
            c.pop("windows", None)
    return A.M.measured({**(extra or {}), **got, "map": scene_map.facts if scene_map else MP.no_map()})


def _scene(
    dc,
    plan,
    source,
    lic,
    adapter,
    f,
    did,
    cameras,
    lake,
    out_s3,
    out_store,
    gpu_s3,
    gpu_bucket,
    origin,
    work,
    encode,
    final,
    restricted="",
    cam_source="origin",
) -> None:
    L, src = dc.L, plan["source"]
    streams = adapter.streams(f, cameras)
    missing = [c for c in cameras if c not in streams]
    if missing:
        raise ValueError(f"the scene has no camera {', '.join(missing)}")
    scene_map = (
        MP.prepare(adapter, f, work / "map", work.parent, src, did, plan["run_id"])
        if A.writes_maps(adapter) or A.declares_map(adapter)
        else None
    )
    if scene_map is None and A.writes_maps(adapter):
        print(f"{did}: the source has no map of this scene")
    measured = _measured(streams, plan["window"], plan["target"] == "raw", scene_map, adapter.measure(f))
    facts = final["profile"]["drives"][did] = {**measured, "checks": {}}
    if plan["target"] == "raw":
        _raw(dc, plan, source, lic, f, did, cameras, streams, lake, out_s3, restricted, work, encode, final, measured)
        _map(dc, plan, did, lake, gpu_s3, gpu_bucket, scene_map, final, facts["checks"])
        if plan["ncore"]:
            videos = (
                _blurred(dc, out_s3, lake, restricted, plan, did, cameras, work / "blurred", final)
                if cam_source == "anonymised"
                else {}
            )
            _ncore(
                dc,
                plan,
                adapter,
                f,
                did,
                lake,
                gpu_s3,
                gpu_bucket,
                work / "ncore",
                final,
                facts,
                _ncore_meta(plan, did, lic, cam_source, videos, origin),
            )
        return
    claim_drive(dc, lake, drive_record(source, f.scene.id, did, f.time_base_ns, licence_view(lic), measured=measured))
    # A staged origin has no revision: run.json lists each file read
    sidecar = {
        "origin": {
            **{k: v for k, v in f.meta.items() if k not in ("scene", "revision")},
            "scene": f.scene.id,
            **({"revision": adapter.revision(origin, [f.scene.id])} if origin.revision else {}),
        },
        "start": start_of(source["metadata_policy"], f.time_base_ns),
        "licence": licence_view(lic),
        "modification": adapter.modification,
    }
    t = C.Target(
        out_s3,
        out_store,
        src,
        did,
        plan["window"],
        pii_class(source),
        plan["run_id"],
        origin.uri,
        sidecar,
        lambda: dc.fence(lake, did),
    )
    work.mkdir(parents=True, exist_ok=True)
    for cam in cameras:
        C.write_camera(t, cam, streams[cam], work, encode)
    final["outputs"].append(("clips", f"s3://{out_store.bucket}/{L.clips_prefix(src, did, plan['window'])}"))
    if plan["caption"]:
        print(f"{did}: clips.json {C.join(t, cameras)}")
    _map(dc, plan, did, lake, gpu_s3, gpu_bucket, scene_map, final, facts["checks"])
    if plan["ncore"]:
        _ncore(
            dc,
            plan,
            adapter,
            f,
            did,
            lake,
            gpu_s3,
            gpu_bucket,
            work / "ncore",
            final,
            facts,
            _ncore_meta(plan, did, lic, "origin", {}, origin),
        )


def _ncore_meta(plan, did, lic, cam_source, videos, origin) -> dict:
    """The job's values that an adapter's to_ncore takes (dataset_adapters.Adapter.to_ncore)."""
    return {
        "run": plan["run_id"],
        "drive": did,
        "licence": licence_view(lic),
        "camera_source": cam_source,
        "videos": videos,
        "origin": origin,
    }


def _blurred(dc, s3, lake, restricted, plan, did, cameras, work: Path, final) -> dict:
    """{camera: the local copy of its blurred video} of a raw/ scene, each read at the version of one HeadObject and
    listed in run.json's inputs. RuntimeError ncore:anonymised_missing:<camera> without a fresh .anon.json
    (blurred_fresh): the NCore sequence never takes a camera's unblurred frames."""
    L, src, out = dc.L, plan["source"], {}
    work.mkdir(parents=True, exist_ok=True)
    for cam in cameras:
        key = blurred_key(L, src, did, cam)
        got = lake.get(key + ".anon.json", limit=ANON_JSON_MAX)
        try:
            doc = json.loads(got[0]) if got and len(got[0]) <= ANON_JSON_MAX else None
        except ValueError:
            doc = None
        if not blurred_fresh(doc, L, restricted, src, did, cam) or not _there(s3, lake.bucket, key):
            raise RuntimeError(f"ncore:anonymised_missing:{cam}")
        version = s3.head_object(Bucket=lake.bucket, Key=key).get("VersionId")
        out[cam] = work / f"{cam}.mp4"
        s3.download_file(lake.bucket, key, str(out[cam]), ExtraArgs={"VersionId": version} if version else None)
        final["inputs"].append(
            {
                "uri": f"s3://{lake.bucket}/{key}",
                "name": f"anonymised:{cam}",
                **({"version_id": version} if version else {}),
            }
        )
    return out


def _there(s3, bucket: str, key: str) -> bool:
    """True if key is in the bucket (HeadObject; with no ListBucket, S3 answers a key that is not there with 403)."""
    try:
        s3.head_object(Bucket=bucket, Key=key)
    except Exception as e:  # noqa: BLE001  botocore's error
        if O.is_missing(e):
            return False
        raise
    return True


def _compact(doc: dict) -> bytes:
    return json.dumps(doc, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _raw(
    dc, plan, source, lic, f, did, cameras, streams, lake, s3, restricted, work, encode, final, measured=None
) -> None:
    """The raw/ route of an unredacted scene (D3): what pai data upload writes for camera videos, so that the chain of
    the operator's upload runs. Each camera's whole stream becomes one MP4 first (nothing is written before); then the
    drive record (kind video, its cameras: QC's expected cameras), private/drives/<id>.json, each camera's
    raw/…/<camera>.mp4 (each starts QC) and raw/…/upload.json last, each with If-None-Match. A scene whose
    upload.json is there was imported already and stays; an earlier attempt's private record or video is kept (the
    pinned encoder gives the same bytes again). QC hands each video to split at its first frame (t0_ns 0), as it does
    for the operator's video."""
    L, RC, put, src, run_id = dc.L, dc.RC, dc.s3_put().put, plan["source"], plan["run_id"]
    rs = RC.Boto3Store(restricted, lake.region, client=s3)
    up_key = L.upload_key(src, did)
    rec = drive_record(source, f.scene.id, did, f.time_base_ns, licence_view(lic), cameras, measured)
    if _there(s3, restricted, up_key):
        claim_drive(dc, lake, rec)  # a drive of the operator with the same ID is refused, not counted as done
        print(f"warning: {did}: {up_key} is there: the scene went through raw/ already and stays", file=sys.stderr)
        return
    work.mkdir(parents=True, exist_ok=True)
    videos = {}
    for cam in cameras:
        path, t0, t1 = C.encode_stream(streams[cam], work / f"{cam}.mp4", encode)
        videos[cam] = (path, t0, t1, *O.sha256_file(path))
    claim_drive(dc, lake, rec)
    files = [{"path": f"{cam}.mp4", "bytes": n, "sha256": sha} for cam, (_, _, _, sha, n) in videos.items()]
    private = {
        "schema_version": 1,
        "drive_id": did,
        "source": src,
        "recording_id": f.scene.id,
        "time_base_ns": f.time_base_ns,
        "time_base_from": "import",
        "files": [{"path": x["path"], "original": f"{f.scene.id}/{x['path']}", "sha256": x["sha256"]} for x in files],
    }
    try:
        rs.put(L.private_drive_key(did), _compact(private), if_none_match=True)
    except (RC.PreconditionFailed, RC.Conflict):
        pass  # an earlier attempt wrote it (no role reads it back)
    for cam, (path, *_) in videos.items():
        dc.fence(lake, did)
        try:
            put(
                s3,
                restricted,
                L.payload_key("raw", src, did, f"{cam}.mp4"),
                body=Path(path).read_bytes(),
                pii=pii_class(source),
                run=run_id,
                content_type="video/mp4",
                IfNoneMatch="*",
            )
        except Exception as e:  # noqa: BLE001  botocore's error of a key that is there
            if O.error_code(e) not in ("PreconditionFailed", "ConditionalRequestConflict"):
                raise
    upload = {
        "schema": FILES_SCHEMA,
        "schema_version": 1,
        "drive_id": did,
        "source": src,
        "kind": "video",
        "time_base": did,
        "files": files,
        "masks": [],
        "units": [
            {"path": f"{cam}.mp4", "t_start_ns": t0, "t_end_ns": t1} for cam, (_, t0, t1, _, _) in videos.items()
        ],
    }
    try:
        rs.put(up_key, _compact(upload), if_none_match=True, tags={L.PII_TAG: RC.RECORD_PII})
    except (RC.PreconditionFailed, RC.Conflict):
        pass
    final["outputs"].append(("raw", f"s3://{restricted}/{L.drive_prefix('raw', src, did)}"))
    print(f"{did}: {len(videos)} camera videos in s3://{restricted}/{L.drive_prefix('raw', src, did)} (QC next)")


def _map(dc, plan, did, lake, gpu_s3, bucket, scene_map, final, checks: dict) -> None:
    """The scene's map (dataset_maps.prepare) -> maps/…/run_id=<run>/ of the artifacts bucket after the fence, before
    the NCore sequence (an NCore check that fails keeps the map). checks gets the drive's map check: its verdict and
    the S3 URI and sha256 of map_check.json; a FAIL keeps the map and does not fail the scene."""
    if scene_map is None:
        return
    dc.fence(lake, did)
    got = MP.write(dc.s3_put().put, gpu_s3, bucket, scene_map, plan["run_id"], final["outputs"])
    if got:
        checks["map"] = got
    print(
        f"{did}: map in s3://{bucket}/{dc.L.drive_prefix('maps', plan['source'], did, plan['run_id'])} "
        f"({scene_map.facts['native_files']} native files" + (f", map.xodr {got['verdict']})" if got else ")")
    )


def _ncore(dc, plan, adapter, f, did, lake, gpu_s3, bucket, out: Path, final, facts: dict, meta: dict) -> None:
    """The adapter's NCore sequence -> ncore/…/run_id=<run>/ of the artifacts bucket, checks/checks.json last, after
    the fence. facts gets the drive's ncore check (its verdict and the S3 URI and sha256 of checks.json) and the
    facts that the conversion measured."""
    L, put, src, run_id = dc.L, dc.s3_put().put, plan["source"], plan["run_id"]
    out.mkdir(parents=True, exist_ok=True)
    got = adapter.to_ncore(f, out, meta)
    if got is None:
        return
    more = got.get("measured") if isinstance(got.get("measured"), dict) else {}
    errors = A.M.measured_errors({**facts, **more})
    if errors:
        print(f"warning: {did}: the conversion's facts break the vocabulary, left out: {errors[0]}", file=sys.stderr)
    else:
        facts.update(more)
    checks = facts["checks"]
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    last = "checks/checks.json"
    for rel in [r for r in files if r != last] + ([last] if last in files else []):
        key = L.ncore_checks_key(src, did, run_id) if rel == last else L.payload_key("ncore", src, did, rel, run_id)
        if rel == last:
            dc.fence(lake, did)
        put(
            gpu_s3,
            bucket,
            key,
            path=out / rel,
            pii=NCORE_PII,
            run=run_id,
            content_type=CONTENT_TYPES.get(Path(rel).suffix, "application/octet-stream"),
        )
    prefix = f"s3://{bucket}/{L.drive_prefix('ncore', src, did, run_id)}"
    final["outputs"].append(("ncore", prefix))
    print(f"{did}: ncore {got.get('verdict')}: DATASET_S3={prefix}sequence/")
    if last in files:
        verdict = got.get("verdict") if got.get("verdict") in A.M.VERDICTS else "FAIL"
        checks["ncore"] = A.M.check(
            verdict, f"s3://{bucket}/{L.ncore_checks_key(src, did, run_id)}", O.sha256_file(out / last)[0]
        )
    if got.get("verdict") != "PASS":
        raise RuntimeError("ncore:" + ",".join(map(str, got.get("reasons") or ["FAIL"]))[:200])


def _run_json(plan: dict, lake_bucket: str, final: dict, L) -> dict:
    """run.json of one shard (the fields of scripts/lineage/run_manifest.py that its readers take)."""
    run_uri = f"s3://{lake_bucket}/{L.run_prefix(STAGE, plan['run_id'], 'datalake')}"
    ok = not final["reasons"] and not final["failed"]
    return {
        "schema": RUN_SCHEMA,
        "schema_version": 2,
        "stage": STAGE,
        "run_id": plan["run_id"],
        "status": "SUCCEEDED" if ok else "FAILED",
        "exit_code": 0 if ok else 1,
        "started": final["started"],
        "finished": _now(),
        "run_uri": run_uri,
        "manifest_uri": run_uri + "run.json",
        "parents": [],
        "inputs": [
            {"uri": f"s3://{lake_bucket}/{L.run_prefix(STAGE, plan['run_id'], 'datalake')}plan.json", "name": "plan"},
            *([{"uri": final["origin"]["uri"], "name": "origin"}] if final["origin"] else []),
            *final["inputs"],
        ],
        "outputs": [{"uri": o[1], "name": o[0], **({"sha256": o[2]} if len(o) > 2 else {})} for o in final["outputs"]],
        "models": [],
        "containers": [],
        "params": {
            "source": plan["source"],
            "licence_record": plan["licence_record"],
            "shard": plan["shard"],
            "shards": plan["shards"],
            "scenes": len(plan["scenes"]),
            "done": final["done"],
            "failed": final["failed"],
            "reasons": final["reasons"],
            "revision": final["revision"],
            **({"manifests": final["manifests"]} if final.get("manifests") else {}),
            "target": plan["target"],
            "window": plan["window"],
            "cameras": plan["cameras"],
            "licence": final["licence"],
            "origin": final["origin"].get("kind"),
            "read": final["read"],
            **({"profile": _profile(plan, final)} if final["profile"] else {}),
        },
        "timings": [],
    }


def _profile(plan: dict, final: dict) -> dict:
    """params.profile of run.json: the declared profile, the measured facts of each drive done (a scene that failed
    after its facts were taken keeps them only with its NCore check: a FAIL verdict and its checks.json) and their
    total."""
    p = final["profile"]
    done = {s["drive_id"] for s in plan["scenes"] if s["id"] in final["done"]}
    drives = {d: v for d, v in p["drives"].items() if d in done or v["checks"]}
    return {**p, "drives": drives, "total": A.M.total(drives.values())}


def _boto3_client(region: str):
    import boto3

    return boto3.client("s3", region_name=region)


def main(argv=None, s3=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--lake", required=True, help="the data lake bucket")
    ap.add_argument("--restricted", required=True, help="the restricted bucket (the staged origin)")
    args = ap.parse_args(argv)
    token = take_token(os.environ)  # before boto3 and every subprocess
    if s3 is None:
        import boto3

        s3 = boto3.client("s3")
    return run_job(s3, args.lake, args.restricted, token=token)


if __name__ == "__main__":
    sys.exit(main())
