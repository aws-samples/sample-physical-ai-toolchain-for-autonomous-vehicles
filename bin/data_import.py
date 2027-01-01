#!/usr/bin/env python3
"""The CLI's data import: scenes of a public dataset as drives of the clip layout (docs/design/datasets.md D1–D3).

  SOURCE=<source> [SCENES=<id>,… | MANIFEST=<file> | LIMIT=<n>] [CAMERAS=front|all|<camera>,…] [WINDOW=<s>]
    [NO_CAPTION=1] [NCORE=1] [PIN=1] [REGION=<GPU region>] [SRC_REGION=<data-lake region>] [DRY_RUN=1] python3 -I bin/data_import.py

The plan reads only, with the operator's credentials. A staged origin is listed, never read. A licence's term only
warns: nothing is refused for a licence's content. plan.json carries the pins of its shard's scenes only, never a
whole release index (the job: containers/dataset_import/dataset_import.py).
Exit codes: 0 submitted (or the plan passed), 1 an AWS call failed, 2 refused.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import runpy
import stat
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# By path: -I puts no repository on sys.path
CLI = runpy.run_path(str(ROOT / "pipeline_cli/core/repo.py"))["cli_name"]()
STAGE = "dataset-import"
JOB_HOURS = 6  # the job timeout of stacks/ingest_stack.py DATASET_IMPORT_TIMEOUT (the register's deadline)
JOB_SIZE = "4 vCPU, 16 GiB"
INDEX_READS = 16  # the parallel clips.json reads of the plan
MAX_SCENES = 4000  # the scenes of one import (shards x SHARD_MAX)
MAX_SHARDS = 100  # the children of one array job
SHARD_MAX = 40  # scenes per shard at most: the register's CLIPS value names each drive (2048 characters)
MANIFEST_MAX = 1 << 20
# PhysicalAI-AV outputs are confidential: its import opens only once the lineage checks treat imported copies as
# confidential, so no CLI read prints values derived from it.
CONFIDENTIAL_SOURCE = "physicalai-av"
CONFIDENTIAL_CHECKS = ROOT / "scripts" / "lineage" / "sources.py"


def confidential_checks_cover_imports(path: Path = CONFIDENTIAL_CHECKS) -> bool:
    try:
        return "def confidential_source(" in path.read_text(encoding="utf-8")
    except OSError:
        return False


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DC = _load("pai_drive_catalog", "scripts/drive_catalog.py")
RC, L = DC.RC, DC.L
DA = _load("pai_dataset_adapters", "containers/dataset_import/dataset_adapters.py")
DO = _load("pai_dataset_origin", "containers/dataset_import/dataset_origin.py")
DJ = _load("pai_dataset_import", "containers/dataset_import/dataset_import.py")


def pin_value(name: str):
    """A pin's value, or None when pins/ has no such name."""
    try:
        return _load("pai_pins", "stacks/pins.py").value(name)
    except KeyError:
        return None


class Refused(Exception):
    """A reason not to start (nothing is written)."""


def contract(component: str, key: str, region: str, verb: str = "get") -> str:
    """An SSM contract value (contract.sh get|find), '' when there is none."""
    env = {**os.environ, **({"AWS_REGION": region, "AWS_DEFAULT_REGION": region} if region else {})}
    got = subprocess.run(
        ["bash", str(ROOT / "bin/lib/contract.sh"), verb, component, key],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if verb == "find" and got.returncode not in (0, 1):
        raise RuntimeError(f"the SSM contract could not be read: {got.stderr.strip()[:300]}")
    return got.stdout.strip() if got.returncode == 0 else ""


def scene_ids(env, staged: list, adapter=None) -> tuple:
    """(scene IDs, how they were chosen) from SCENES, MANIFEST or LIMIT, else every scene. Refuses a withdrawn scene.
    SCENES and MANIFEST also take an unlisted ID that matches the adapter's scene_pattern."""
    ids, how = _chosen(
        env,
        staged,
        getattr(adapter, "scene_pattern", ""),
        "staged origin" if getattr(adapter, "origin", "staged") == "staged" else "origin",
    )
    gone = [s for s in ids if s in getattr(adapter, "withdrawn", ())]
    if gone:
        raise Refused(
            f"{len(gone)} scenes were withdrawn by the provider, first {gone[0][:40]!r}: its licence asks for "
            "the updated version (delete earlier copies: data erase)"
        )
    return ids, how


def _chosen(env, staged: list, pattern: str, where: str) -> tuple:
    given = [k for k in ("SCENES", "MANIFEST", "LIMIT") if env.get(k)]
    if len(given) > 1:
        raise Refused("--scenes, --manifest and --limit are alternatives: give one")
    if env.get("SCENES"):
        want = [s for s in re.split(r"[\s,]+", env["SCENES"]) if s]
        how = "--scenes"
    elif env.get("MANIFEST"):
        path = env["MANIFEST"]
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)) if os.path.isabs(path) else None
        if fd is None:
            raise Refused("--manifest: the absolute path of a file of scene IDs")
        with os.fdopen(fd, "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                raise Refused("--manifest: not a regular file")
            text = f.read(MANIFEST_MAX + 1).decode("utf-8", "replace")
        if len(text) > MANIFEST_MAX:
            raise Refused(f"--manifest: more than {MANIFEST_MAX} bytes")
        want = [ln.split("#", 1)[0].strip() for ln in text.splitlines()]
        want, how = [w for w in want if w], "--manifest"
    elif env.get("LIMIT"):
        if not env["LIMIT"].isdigit() or int(env["LIMIT"]) < 1:
            raise Refused(f"--limit {env['LIMIT'][:20]!r}: a whole number, 1 or more")
        return staged[: int(env["LIMIT"])], f"--limit {env['LIMIT']}"
    else:
        return list(staged), f"every scene of the {where}"
    known = set(staged)
    unknown = [s for s in want if s not in known and not (pattern and re.fullmatch(pattern, s))]
    if unknown:
        raise Refused(
            f"{len(unknown)} scenes are not in the {where}, first {unknown[0][:40]!r}"
            + (f" (a scene ID of this source matches {pattern})" if pattern else "")
        )
    return list(dict.fromkeys(want)), how


def origin_scenes(adapter, s3, restricted: str, hub=None, pin: bool = False) -> tuple:
    """(the origin's view, {scene ID: bytes or None}), or Refused after it prints each problem. hub: the HTTPS
    opener of a Hugging Face origin (tests give a fake)."""
    src = adapter.source
    if adapter.origin == "staged":
        view = DO.Listing.s3(s3, restricted, src)
    else:
        missing = [name for name in adapter.origin_pins.values() if not pin_value(name)]
        if missing:
            raise Refused(
                f"no value of the pin {', '.join(missing)} in pins/ (the {src} adapter's origin_pins): the "
                "origin is not pinned"
            )
        view = DO.fetched(
            adapter,
            {role: pin_value(name) for role, name in adapter.origin_pins.items()},
            opener=hub,
            index_dir=str(ROOT / "pins" / "datasets"),  # the checkout's release index (its sha256 is checked)
        )
    if pin:
        return view, {s: None for s in adapter.pinnable}
    try:
        scenes, problems = adapter.scenes(view)
    except ValueError as e:
        scenes, problems = [], [str(e)[:300]]
    if not scenes and not problems:
        problems = ["no scene"]
    if problems:
        for line in problems[:20]:
            print(f"  - {line}", file=sys.stderr)
        if len(problems) > 20:
            print(f"  - … and {len(problems) - 20} more", file=sys.stderr)
        if adapter.origin == "staged":
            print(f"expected layout of {view.where}:\n{adapter.layout.rstrip()}", file=sys.stderr)
            raise Refused(
                f"the staged origin {view.where} is not the layout of {src} ({len(problems)} problems above; "
                f"aws s3 sync, or {CLI} data stage {src} <dir>)"
            )
        raise Refused(f"the fetched origin {adapter.upstream} gives no scenes ({len(problems)} problems above)")
    return view, {sc.id: sc.bytes for sc in scenes}


def plan(env, clients, store=None, hub=None) -> dict:
    """The checks of an import -> what the start needs. Refused with the first reason."""
    src, region = env.get("SOURCE", ""), env.get("REGION", "")
    lake_region = env.get("SRC_REGION") or region
    if not L.SOURCE_RE.fullmatch(src):
        raise Refused(f"{src[:40]!r}: not a source ID")
    try:
        adapter = DA.get(src)
    except DA.NoAdapter as e:
        raise Refused(f"{e}: no import of this source is built") from None
    if src == CONFIDENTIAL_SOURCE and not confidential_checks_cover_imports():
        raise Refused(
            f"the import of {src} waits for the confidentiality checks of imported copies "
            f"({CONFIDENTIAL_CHECKS.relative_to(ROOT)} confidential_source()): without them a CLI read could "
            f"print values derived from {src}; nothing was started"
        )
    lake, restricted = (
        contract("datalake", "bucket", lake_region),
        contract("datalake", "restricted-bucket", lake_region),
    )
    if not (lake and restricted):
        raise Refused(
            f"the data lake buckets (SSM /pai-auto/datalake/bucket, restricted-bucket) could not be read in "
            f"{lake_region or 'the default region'}: deploy PhysicalAiAutoDataLake"
        )
    queue = contract("ingest", "dataset-import-job-queue", lake_region)
    jobdef = contract("ingest", "dataset-import-job-definition", lake_region)
    if not (queue and jobdef):
        raise Refused(
            f"no dataset import job in {lake_region or 'this region'}: set [stages.dataset-import] enabled = true "
            "in pai.toml, then deploy PhysicalAiAutoIngest"
        )
    s3 = clients("s3", lake_region)
    store = store or DC.Store(lake, lake_region)
    if store.get(L.source_tombstone_key(src), limit=DC.RECORD_MAX_BYTES) is not None:
        raise Refused(f"the source {src} is erased (catalog/erasures/source-{src}.json): it is never imported again")
    got = DC.read(store, L.source_key(src))
    source = got[0] if got else None
    if source is None or DC.validate("sources", source):
        raise Refused(f"no valid source record catalog/sources/{src}.json: {CLI} data catalog import <records file>")
    lic = DC.current_licence(store, src)
    if lic is None:
        raise Refused(
            f"no licence record of {src} (catalog/licences/{src}-l<NNN>.json): the import names it in each "
            f"sidecar ({CLI} data catalog import <records file>; docs/design/datasets.md D1)"
        )
    term = DC.term_line(lic, DC.first_import_at(store, src) if lic.get("expires_days") is not None else None)
    pii = DJ.pii_class(source)
    try:
        target = DJ.route(pii)
    except ValueError as e:
        raise Refused(str(e)) from None
    if adapter.upstream.startswith(DO.HUB_SCHEME) and not contract("base", "hf-secret-arn", lake_region, "find"):
        raise Refused(
            f"the {src} origin is on the Hugging Face Hub, and {lake_region or 'this region'} has no "
            "/pai-auto/base/hf-secret-arn: the import job gets the HF token of PhysicalAiAutoBase in the data "
            "lake's Region (the first [global] gpu_regions entry; deploy it, then PhysicalAiAutoIngest, then "
            f"{CLI} secrets set hf)"
        )
    pin = env.get("PIN") == "1"
    if pin and not DA.writes_pins(adapter):
        raise Refused(f"--pin: the {src} adapter makes no pins in the job (its pins: pins/pins.toml)")
    if pin and (env.get("NCORE") == "1" or env.get("NO_CAPTION") == "1" or env.get("WINDOW")):
        raise Refused("--pin writes only pins.txt: no --ncore, --no-caption or --window")
    view, found = origin_scenes(adapter, s3, restricted, hub, pin)
    ids, how = scene_ids(env, list(found), adapter)
    bad = [(s, why) for s in ids if (why := adapter.scene_problem(view, s))]
    if bad:
        raise Refused(f"{len(bad)} scene(s) not in the origin, first {bad[0][0][:40]!r}: {bad[0][1][:200]}")
    if not ids or len(ids) > MAX_SCENES:
        raise Refused(f"{len(ids)} scenes: an import takes 1 to {MAX_SCENES} (--limit, --scenes or --manifest)")
    try:
        cameras = DA.cameras_of(adapter, env.get("CAMERAS", ""))
    except ValueError as e:
        raise Refused(str(e)) from None
    window = env.get("WINDOW") or str(L.WINDOW_SECONDS)
    if not window.isdigit() or not 1 <= int(window) <= 9999:
        raise Refused(f"--window {window[:20]!r}: whole seconds, 1 to 9999")
    window, caption, ncore = int(window), env.get("NO_CAPTION") != "1", env.get("NCORE") == "1"
    anonymise, blurred = None, False
    if pin:
        caption = False
    elif target == "raw":
        if not caption or window != L.WINDOW_SECONDS:
            raise Refused(
                f"the source {src} is of class {pii}: its scenes go through raw/ and split, which cuts "
                f"{L.WINDOW_SECONDS} s windows and writes clips.json as for an upload of your own: no --window or "
                "--no-caption"
            )
        blurred, anonymise = anonymisation(store, lake_region, env)
    if caption and window != L.WINDOW_SECONDS:
        raise Refused(f"--window {window}: the caption job reads {L.WINDOW_SECONDS} s windows: add --no-caption")
    if ncore and not adapter.ncore:
        raise Refused(f"--ncore: the {src} adapter writes no NCore sequence")
    if ncore and blurred and not adapter.ncore_blurred:
        raise Refused(
            f"--ncore: with [stages.anonymise] enabled = true the NCore sequence of a scene of {src} (class "
            f"{pii}) takes each camera from the anonymise job's blurred video, and the {src} "
            "adapter converts only the origin's frames: import it without --ncore"
        )
    if ncore and blurred:
        waiting = [d for d in (DA.drive_id(src, i) for i in ids) if blurred_waiting(store, restricted, src, d, cameras)]
        if waiting:
            raise Refused(
                f"--ncore takes each camera of a scene of {src} from the anonymise job's blurred video "
                f"([stages.anonymise] enabled = true), which {len(waiting)} of {len(ids)} scenes lack, first "
                f"{waiting[0]}: "
                f"import them without --ncore, wait for their anonymise jobs ({CLI} runs jobs --queue "
                f"anonymise; {CLI} data status --drive {waiting[0]}), then run this import again"
            )
    # NCore and the drives' maps go to the artifacts bucket (docs/design/datasets.md D11)
    gpu = ncore or DA.writes_maps(adapter)
    regions = {lake_region} | ({region} if gpu else set())
    outside = sorted(r for r in regions if r and r not in source["allowed_regions"])
    if outside:
        raise Refused(f"the source {src} allows {', '.join(source['allowed_regions'])}, not {', '.join(outside)}")
    arts = contract("artifacts", "bucket", region) if gpu else ""
    if gpu and not arts:
        raise Refused(f"no artifacts bucket in {region or 'this region'}: deploy PhysicalAiAutoArtifacts (--region)")
    size = min(adapter.shard_scenes, SHARD_MAX)
    shards = [ids[i : i + size] for i in range(0, len(ids), size)]
    if len(shards) > MAX_SHARDS:
        raise Refused(f"{len(shards)} shards: an import has at most {MAX_SHARDS} (--limit)")
    auto = caption and bool(contract("ingest", "caption-state-machine-arn", lake_region, "find"))
    # Only the creation of clips.json starts a caption job, so a drive that has one starts none. In parallel: up to
    # MAX_SCENES GETs
    drives = [DA.drive_id(src, i) for i in ids] if auto else []
    with ThreadPoolExecutor(INDEX_READS) as pool:
        there = list(pool.map(lambda d: store.get(L.clips_index_key(src, d, window), limit=0), drives))
    indexed = [d for d, got in zip(drives, there) if got]
    return {
        "indexed": indexed,
        "pin": pin,
        "src": src,
        "adapter": adapter,
        "source": source,
        "pii": pii,
        "lic": lic,
        "term": term,
        "target": target,
        "lake": lake,
        "restricted": restricted,
        "arts": arts,
        "queue": queue,
        "jobdef": jobdef,
        "region": region,
        "lake_region": lake_region,
        "view": view,
        "found": found,
        "how": how,
        "shards": shards,
        "cameras": cameras,
        "window": window,
        "caption": caption,
        "ncore": ncore,
        "auto_caption": auto,
        "anonymise": anonymise,
        "camera_source": "anonymised" if blurred else "origin",
        "store": store,
    }


def blurred_waiting(store, restricted: str, src: str, drive: str, cameras: list) -> list:
    """The cameras of a drive whose blurred video the job would refuse (no PASS .anon.json of its raw/ video)."""
    out = []
    for cam in cameras:
        got = store.get(DJ.blurred_key(L, src, drive, cam) + ".anon.json", limit=DJ.ANON_JSON_MAX)
        try:
            doc = json.loads(got[0]) if got and len(got[0]) <= DJ.ANON_JSON_MAX else None
        except ValueError:
            doc = None
        if not DJ.blurred_fresh(doc, L, restricted, src, drive, cam):
            out.append(cam)
    return out


def anonymisation(store, lake_region: str, env) -> tuple:
    """(whether the anonymise queue exists, the plan line of the raw/ chain). Without the queue, split cuts the
    unblurred video. Refuses a missing model file, or the anonymise gate on with no queue."""
    anon = runpy.run_path(str(ROOT / "bin/lib/anonymise_setup.py"))
    gate = anon["gate"](runpy.run_path(str(ROOT / "stacks/config.py"))["effective"](ROOT, env))
    if contract("ingest", "anonymise-job-queue", lake_region, "find"):
        missing = [f for f in anon["FILES"] if anon["PREFIX"] + f not in set(store.keys(anon["PREFIX"]))]
        if missing:
            raise Refused(
                f"PhysicalAiAutoIngest anonymises every video after QC, and s3://{store.bucket}/"
                f"{anon['PREFIX']} lacks {' '.join(missing)}: upload the models first ({CLI} data "
                "anonymise-upload --dir <folder>)"
            )
        return True, "EgoBlur on each camera ([stages.anonymise] enabled = true: the clips are redacted)"
    if gate == "on":
        raise Refused(
            "pai.toml sets [stages.anonymise] enabled = true, and PhysicalAiAutoIngest has no anonymisation "
            f"queue: the videos would reach clips/ unblurred. Deploy PhysicalAiAutoIngest first ({CLI} infra diff "
            "PhysicalAiAutoIngest)"
        )
    return False, (
        "no anonymisation ([stages.anonymise] enabled = false: split cuts the unblurred video, and the clips "
        "stay unredacted, as with an upload of your own)"
    )


def show(p: dict) -> None:
    """The plan's lines."""
    a, lic, src = p["adapter"], p["lic"], p["src"]
    n = sum(len(s) for s in p["shards"])
    sizes = [p["found"].get(sc) for sh in p["shards"] for sc in sh]
    print(
        f"source {src}: pii {p['source']['pii']}, metadata {p['source']['metadata_policy']}; adapter "
        f"{DA.ADAPTERS.get(src, 'registered')} ({a.form}, {a.origin})"
    )
    print(
        f"licence {lic['licence_record']}: {lic['licence_id']} ({lic['url']}); each operator reads and accepts it "
        "for their own use, and the import carries these texts with the data"
    )
    print(f"  attribution: {lic['attribution']}")
    for k in ("notice", "citation"):
        if lic.get(k):
            print(f"  {k}: {lic[k]}")
    level, line = p["term"]
    print(f"  term: {line}" if level == "PASS" else f"warning: {line}")
    if a.origin == "staged":
        print(
            f"origin: staged {p['view'].where} (the provider's layout, checked against the adapter's; "
            f"{len(p['found'])} scenes; no pin: run.json lists the key, size and sha256 of each file read)"
        )
    else:
        pins = ", ".join(f"{name}={p['view'].pins[role]}" for role, name in a.origin_pins.items())
        print(f"origin: fetched {a.upstream} (pinned: {pins}; each file is checked against the pin)")
    print(
        f"scenes: {n} ({p['how']}) in {len(p['shards'])} shards of at most {len(p['shards'][0])}; cameras "
        f"{', '.join(p['cameras'])}; window {p['window']} s"
    )
    drives = [DA.drive_id(src, s) for sh in p["shards"] for s in sh]
    some = f"{', '.join(drives[:5])}{' …' if len(drives) > 5 else ''}"
    if p["pin"]:
        print(
            f"pin mode: each child reads every file of its scenes once and writes their pins.toml lines to "
            f"s3://{p['lake']}/runs/stage={STAGE}/dt=<dt>/run_id=<run>/pins.txt; nothing else (no drive record, "
            "clip or raw/ video)"
        )
        print(
            f"  then: add the lines to pins/pins.toml and SCENES of {DA.ADAPTERS.get(src, 'the adapter')}, deploy "
            f"PhysicalAiAutoIngest, and run {CLI} data import {src} --scenes <id>,… without --pin"
        )
        print("bytes: not known before the job (run.json lists each file that it reads)")
        print(
            f"bound: at most {len(p['shards'])} jobs x {JOB_HOURS} h on Fargate on demand ({JOB_SIZE}): "
            f"{len(p['shards']) * JOB_HOURS} job-hours"
        )
        return
    if p["target"] == "raw":
        print(
            f"target: s3://{p['restricted']}/raw/source={src}/drive_id=<drive>/<camera>.mp4 with the records of "
            f"{CLI} data upload (class {p['pii']}: the chain of an upload of your own): {some}"
        )
        print(
            f"  then QC, {p['anonymise']}, and split into s3://{p['lake']}/clips/source={src}/drive_id=<drive>/"
            f"window={L.WINDOW_SECONDS}s/"
        )
        if p["source"].get("private_places"):
            print(
                "  private_places: true, so the clips stay unredacted also after EgoBlur (a place can identify a "
                "person)"
            )
    else:
        print(
            f"target: s3://{p['lake']}/clips/source={src}/drive_id=<drive>/window={p['window']}s/ in the data lake "
            f"(pii {p['source']['pii']}): {some}"
        )
    if DA.writes_maps(a):
        print(
            f"maps: s3://{p['arts']}/maps/source={src}/drive_id=<drive>/run_id=<run>/ (unredacted): native/ holds the "
            "source's map files unchanged; map.xodr, where the adapter converts the map, with its check "
            "map_check.json (--scene-map of launch alpasim)"
        )
    if p["ncore"]:
        frames = (
            "the anonymise job's blurred video of each camera"
            if p["camera_source"] == "anonymised"
            else "the origin's frames"
            + (" (unblurred: [stages.anonymise] enabled = false)" if p["target"] == "raw" else "")
        )
        print(
            f"ncore: s3://{p['arts']}/ncore/source={src}/drive_id=<drive>/run_id=<run>/ (unredacted; checks last); "
            f"camera frames: {frames}"
            + (f"; the job also installs the pip set {a.ncore_pip} of the adapter's converter" if a.ncore_pip else "")
        )
        print(
            f"  then: {CLI} launch nurec{' --region ' + p['region'] if p['region'] else ''} --dataset-s3 "
            f"s3://{p['arts']}/ncore/source={src}/drive_id=<drive>/run_id=<run>/sequence/ (the job log prints each "
            "DATASET_S3=)"
        )
    for line in a.plan_lines(p["view"], [sc for sh in p["shards"] for sc in sh]):
        print(line)
    whole = a.shard_bytes(p["view"])
    if whole is not None:
        print(f"bytes: the children read about {whole * len(p['shards'])} bytes of the origin ({whole} each)")
    elif all(b is not None for b in sizes):
        print(f"bytes: the children read about {sum(sizes)} bytes of the origin")
    else:
        print("bytes: not known before the job (run.json lists each file that it reads)")
    print(
        f"bound: at most {len(p['shards'])} jobs x {JOB_HOURS} h on Fargate on demand ({JOB_SIZE}): "
        f"{len(p['shards']) * JOB_HOURS} job-hours"
    )
    if p["auto_caption"]:
        whose = "split's " if p["target"] == "raw" else ""
        old = p["indexed"]
        print(
            f"captions: {whose}clips.json starts {n - len(old)} executions of pai-auto-caption (one GPU Batch job per "
            "drive, billed)"
        )
        if old:
            print(
                f"  {len(old)} drive(s) already have their clips.json, which the import keeps, so they start none "
                f"(first {old[0]}): {CLI} launch caption --drive <drive> captions one again"
            )
    else:
        why = "--no-caption: no clips.json" if not p["caption"] else "[stages.captions] enabled = false"
        print(f"captions: none ({why})")


def start(p: dict, clients) -> int:
    """Check each shard's plan.json, then register one run per shard and submit the array job.
    A failure after the first run's records cancels the runs."""
    src, store = p["src"], p["store"]
    RC.check_clock(store, RC.stages().CLOCK_SKEW_S)
    ids = [L.new_run_id() for _ in p["shards"]]
    put = DC.s3_put().put
    s3 = clients("s3", p["lake_region"])
    plans = []
    for i, (rid, shard) in enumerate(zip(ids, p["shards"])):
        drives = [DA.drive_id(src, s) for s in shard]
        doc = DJ.plan_record(
            rid,
            source=src,
            licence_record=p["lic"]["licence_record"],
            shard=i,
            shards=len(ids),
            scenes=[{"id": s, "drive_id": d} for s, d in zip(shard, drives)],
            cameras=p["cameras"],
            window=p["window"],
            caption=p["caption"],
            ncore=p["ncore"],
            target=p["target"],
            region=p["region"],
            revision=p["adapter"].revision(p["view"], shard) if p["adapter"].origin == "fetched" else None,
            pin=p["pin"],
        )
        if DJ.plan_errors(doc, rid):  # the job's own rule: a plan that it would refuse is never written
            raise Refused("; ".join(DJ.plan_errors(doc, rid)))
        plans.append((rid, drives, doc))
    kw = {
        "jobName": f"dataset-import-{src}",
        "jobQueue": p["queue"],
        "jobDefinition": p["jobdef"],
        "containerOverrides": {
            "environment": [
                {"name": "IMPORT_RUN_IDS", "value": ",".join(ids)},
                {"name": "IMPORT_NCORE", "value": "1" if p["ncore"] else "0"},
                # The job definition installs only a set of its fixed list by this name
                {"name": "IMPORT_NCORE_SET", "value": p["adapter"].ncore_pip if p["ncore"] else ""},
            ]
        },
    }
    if len(ids) > 1:
        kw["arrayProperties"] = {"size": len(ids)}
    try:
        for rid, drives, doc in plans:
            RC.allocate(
                store,
                stage=STAGE,
                job=STAGE,
                region=p["lake_region"],
                launcher="bin/data_import.py",
                command="data import",
                backend="batch",
                wait_min=JOB_HOURS * 60,
                max_skew_s=RC.stages().CLOCK_SKEW_S,
                run_id=rid,
                label=f"import:{src}:{ids[0]}",
                params={} if p["pin"] else {"CLIPS": " ".join(f"clips/source={src}/drive_id={d}/" for d in drives)},
            )
            put(
                s3,
                p["lake"],
                L.key_for("run", "datalake", stage=STAGE, run_id=rid, path="plan.json"),
                body=json.dumps(doc, indent=1).encode(),
                pii="none",
                run=rid,
                content_type="application/json",
            )
        clients("batch", p["lake_region"]).submit_job(**kw)
    except Exception:
        # Only the runs of this start, and only those still allocated (a run without its records stays as it is)
        RC.cancel_unstarted(
            store,
            [{"stage": STAGE, "run_id": r, "job": STAGE} for r in ids],
            reason="data import: the start ended before its array job was submitted",
        )
        raise
    print(
        f"submitted the import of {sum(len(s) for s in p['shards'])} scenes of {src} ({len(ids)} children, "
        f"{p['jobdef']})"
    )
    for rid in ids:
        print(f"RUN_ID={rid}")
    print(f"next: {CLI} runs watch {STAGE}/{ids[0]}")
    return 0


def _boto3_clients():
    import boto3

    made = {}

    def client(service: str, region: str):
        if (service, region) not in made:
            made[(service, region)] = boto3.client(service, **({"region_name": region} if region else {}))
        return made[(service, region)]

    return client


def main(environ=None, clients=None, store=None, hub=None) -> int:
    environ = os.environ if environ is None else environ
    clients = clients or _boto3_clients()
    try:
        p = plan(environ, clients, store, hub)
        show(p)
        if environ.get("DRY_RUN") == "1":
            print(
                f"dry run: would allocate {len(p['shards'])} runs (register and status records in "
                f"s3://{p['lake']}/catalog/), write each run's plan.json and submit one array job of "
                f"{len(p['shards'])} children ({p['jobdef']}, queue {p['queue']}); nothing written"
            )
            return 0
        return start(p, clients)
    except (Refused, RC.Refused, DA.NoAdapter, DO.Refused) as e:
        print(f"ERROR: {e} (nothing was started)", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001  an AWS call that failed
        code = str(getattr(e, "response", {}).get("Error", {}).get("Code", "")) or type(e).__name__
        print(f"ERROR: {code}: {str(e)[:300]} (nothing was started, or see above)", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
