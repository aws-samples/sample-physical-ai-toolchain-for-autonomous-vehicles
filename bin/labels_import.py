#!/usr/bin/env python3
"""labels_import.py — the CLI's labels import: a tool's label-exchange/v1 labels of a labelling package into a
reviewed-labels/v1 label set that launch autolabel-train --labels-s3 reads (docs/design/external-labelling.md).

  EXCHANGE=<file> PACKAGE=<folder of labels download> SET=<name> SPLIT=train|eval [ACCEPT=reviewed|labelled]
      [MIN_POINTS=<n>] [REGION=<GPU region>] [DRY_RUN=1] python3 -I bin/labels_import.py

All checks run before any AWS call. A tool keeps the status per sample, so every frame of an accepted sample is a
reviewed frame. The training role reads only datasets/, so an ncore/ sequence is copied first to
datasets/ncore/<sequence_id>/<run>/ (the folder that data erase finds by the run). A PhysicalAI-AV sequence is
refused. labels.json goes last.
Exit codes: 0 done (or the plan passed), 1 an AWS step failed, 2 refused.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import runpy
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# By path: -I puts no repository on sys.path
CLI = runpy.run_path(str(ROOT / "pipeline_cli/core/repo.py"))["cli_name"]()


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PK = _load("_pai_labelling_package", "scripts/labelling/package.py")
RL = _load("_pai_reviewed_labels", "scripts/autolabel/reviewed_labels.py")
L = _load("_pai_layout_labels", "stacks/layout.py")
SRC = _load("_pai_sources_labels", "scripts/lineage/sources.py")
TAGGING = f"{L.PII_TAG}={L.PII_CLASSES[0]}"
SET_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
S3_URI = re.compile(r"s3://([a-z0-9][a-z0-9.-]{1,61}[a-z0-9])/(.+/)")
COPY_MAX = 5 << 30  # one CopyObject call
MIN_POINTS = 5  # a tool can carry a box into frames where the object is out of the lidar's view


class Refused(Exception):
    pass


def _aws(env: dict, *args: str, capture: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["aws", *args], env=env, capture_output=capture, text=True)


def _bucket(env: dict) -> str:
    """The artifacts bucket in REGION, '' when it cannot be read."""
    got = subprocess.run(
        ["bash", str(ROOT / "bin/lib/contract.sh"), "get", "artifacts", "bucket"],
        env=env,
        capture_output=True,
        text=True,
    )
    return got.stdout.strip() if got.returncode == 0 else ""


def _get_json(env: dict, bucket: str, key: str, tmp: str):
    """A JSON object of the bucket, None when there is none (Refused when it is not JSON)."""
    path = os.path.join(tmp, "get.json")
    got = _aws(env, "s3api", "get-object", "--bucket", bucket, "--key", key, path)
    if got.returncode != 0:
        if "NoSuchKey" in got.stderr or "Not Found" in got.stderr or "404" in got.stderr:
            return None
        raise RuntimeError(f"s3://{bucket}/{key}: {got.stderr.strip()[-300:]}")
    try:
        return json.loads(Path(path).read_bytes())
    except ValueError:
        raise Refused(f"s3://{bucket}/{key} is not JSON") from None


def _listing(env: dict, bucket: str, prefix: str) -> dict:
    """{name: size} of the objects directly under prefix (the aws CLI reads every page)."""
    args = ["s3api", "list-objects-v2", "--bucket", bucket, "--prefix", prefix, "--delimiter", "/", "--output", "json"]
    got = _aws(env, *args)
    if got.returncode != 0:
        raise RuntimeError(f"s3://{bucket}/{prefix}: {got.stderr.strip()[-300:]}")
    doc = json.loads(got.stdout or "{}") or {}
    return {o["Key"][len(prefix) :]: int(o.get("Size") or 0) for o in doc.get("Contents") or ()}


def labels(package: dict, batch: dict, exchange: dict, root: Path, accept: str, min_points: int) -> dict:
    """The observations of the accepted samples, in the rig frame."""
    classes = set(package["classes"])
    bad = sorted(
        {
            b["class"]
            for s in exchange["samples"]
            for f in s["frames"]
            for b in f.get("boxes", [])
            if b["class"] not in classes
        }
    )
    if bad:
        raise Refused(
            f"classes {', '.join(c[:40] for c in bad[:10])} are not the package's ({', '.join(sorted(classes))}): "
            "name the tool's categories after them"
        )
    pkg_samples = {s["sample"]: s for s in package["samples"]}
    batch_samples = {s["sample"]: s for s in batch["samples"]}
    tool = exchange.get("tool") if isinstance(exchange.get("tool"), dict) else {}
    version = re.sub(r"[^A-Za-z0-9_.:+-]", "_", f"{tool.get('name', 'tool')}:{tool.get('release', '')}")[:128]
    out = {"observations": [], "frames": [], "statuses": {}, "kept": 0, "dropped": 0, "by_class": {}, "skipped": []}
    for s in exchange["samples"]:
        sid = s["sample"]
        out["statuses"][sid] = s["status"]
        if s["status"] not in PK.ACCEPT[accept]:
            out["skipped"].append(sid)
            continue
        rows, boxes = batch_samples[sid]["frames"], {f["index"]: f.get("boxes", []) for f in s["frames"]}
        for k, bf in enumerate(rows):
            ts = int(bf["timestamp_us"])
            out["frames"].append(ts)
            if not boxes.get(k):
                continue
            grid = PK.PointGrid(PK.read_pcd(root / PK.PACKAGE_DIR / pkg_samples[sid]["frames"][k]["lidar"]["file"]))
            for b in boxes[k]:
                centre, yaw = PK.world_to_rig(b, bf["T_world_rig"], batch["origin_world"])
                if min_points and grid.count(centre, b["size"], yaw) < min_points:
                    out["dropped"] += 1
                    continue
                out["kept"] += 1
                out["by_class"][b["class"]] = out["by_class"].get(b["class"], 0) + 1
                out["observations"].append(
                    {
                        "track_id": f"x-{b['track']}",
                        "class_id": b["class"],
                        "timestamp_us": ts,
                        "reference_frame_id": batch["reference_frame_id"],
                        "reference_frame_timestamp_us": ts,
                        "bbox3": {
                            "centroid": [round(v, 4) for v in centre],
                            "dim": [round(float(v), 4) for v in b["size"]],
                            "rot": [0.0, 0.0, round(yaw, 6)],
                        },
                        "source": RL.SOURCE,
                        "source_version": version,
                    }
                )
    return out


def sequence_source(batch: dict, bucket: str) -> tuple[str, str | None]:
    """(the sequence's source URI, the folder to copy it from or None); a folder of datasets/ is the source as it is."""
    m = S3_URI.fullmatch(batch["sequence"]["uri"])
    got = L.sequence_folder(m.group(2)) if m else None
    if got is None or m.group(1) != bucket:
        raise Refused(
            f"{batch['sequence']['uri'][:200]}: not a sequence folder of s3://{bucket}/ (the artifacts bucket of REGION)"
        )
    seq = batch["sequence"]["sequence_id"]
    if any(SRC.confidential_source(x) for x in (m.group(2), seq)):
        raise Refused(f"{seq}: PhysicalAI-AV data is not imported from a labelling tool")
    if "folder" in got:
        return f"s3://{bucket}/{m.group(2)}", None
    if not RL._SEQ.fullmatch(seq):
        raise Refused(f"sequence ID {seq[:80]!r}: [A-Za-z0-9_-] (a folder name of the label set)")
    return f"s3://{bucket}/datasets/ncore/{seq}/{got['run_id']}/", m.group(2)


def _put(env: dict, body: bytes, bucket: str, key: str, tmp: str) -> None:
    fd, path = tempfile.mkstemp(dir=tmp)
    with os.fdopen(fd, "wb") as f:
        f.write(body)
    args = ["s3api", "put-object", "--bucket", bucket, "--key", key, "--body", path, "--content-type"]
    args += ["application/json", "--tagging", TAGGING, "--checksum-algorithm", "SHA256"]
    print("+ aws " + shlex.join(args), flush=True)
    try:
        subprocess.run(["aws", *args], env=env, check=True, stdout=subprocess.DEVNULL)
    finally:
        os.unlink(path)


def main(environ=None) -> int:
    env = dict(os.environ if environ is None else environ)
    region = env.get("REGION", "")
    if region:
        env.update(AWS_REGION=region, AWS_DEFAULT_REGION=region)
    dry = env.get("DRY_RUN") == "1"
    name, split = env.get("SET", ""), env.get("SPLIT", "")
    accept, mp = env.get("ACCEPT") or "reviewed", env.get("MIN_POINTS") or str(MIN_POINTS)
    try:
        if not SET_NAME.fullmatch(name) or split not in RL.SPLITS or accept not in PK.ACCEPT or not mp.isdigit():
            raise Refused(
                f"SET={name[:80]!r} SPLIT={split[:10]!r} ACCEPT={accept[:20]!r} MIN_POINTS={mp[:10]!r}: a set name of "
                "1-64 [A-Za-z0-9._-], train or eval, reviewed or labelled, and a number"
            )
        root = Path(env.get("PACKAGE", ""))
        package, batch, _ = PK.load_package(root)
        exchange = PK.read_json(Path(env.get("EXCHANGE", "")))
        errors = PK.exchange_errors(exchange, package)
        if errors:
            raise Refused(*errors)
        got = labels(package, batch, exchange, root, accept, int(mp))
    except (Refused, PK.Refused) as r:
        for why in r.args:
            print(f"refused: {why}", file=sys.stderr)
        return 2
    seq = batch["sequence"]["sequence_id"]
    for sid, status in got["statuses"].items():
        print(
            f"sample   {sid}: {status}"
            + ("" if sid not in got["skipped"] else f" (not counted with --accept {accept})")
        )
    if not got["frames"]:
        print(
            f"refused: no sample of the exchange is {' or '.join(PK.ACCEPT[accept])}: nothing to import",
            file=sys.stderr,
        )
        return 2
    print(
        f"labels   {got['kept']} boxes on {len(got['frames'])} reviewed frames of {seq} (lidar {batch['lidar_id']}); "
        f"by class: {', '.join(f'{c} {n}' for c, n in sorted(got['by_class'].items())) or 'none'}"
    )
    print(f"left out {got['dropped']} boxes with fewer than {mp} lidar points (--min-points)")
    bucket = _bucket(env)
    if not bucket:
        print(
            f"refused: no artifacts bucket in {region or 'this region'}: deploy PhysicalAiAutoArtifacts",
            file=sys.stderr,
        )
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        try:
            source, copy_from = sequence_source(batch, bucket)
            prefix = f"datasets/labels/{name}/"
            current = _get_json(env, bucket, prefix + "labels.json", tmp)
            if current is not None and not (
                isinstance(current, dict)
                and current.get("schema") == RL.SCHEMA
                and isinstance(current.get("sequences"), list)
            ):
                raise Refused(f"s3://{bucket}/{prefix}labels.json is not a {RL.SCHEMA} label set: name another --set")
            copies = []
            if copy_from:
                dest = source[len(f"s3://{bucket}/") :]
                files = _listing(env, bucket, copy_from)
                meta = sorted(n for n in files if n.endswith(".json"))
                if len(meta) != 1:
                    raise Refused(f"s3://{bucket}/{copy_from}: one meta .json, found {', '.join(meta[:5]) or 'none'}")
                if _listing(env, bucket, dest).get(meta[0]) is None:
                    big = [n for n, size in files.items() if size > COPY_MAX]
                    if big:
                        raise Refused(f"{', '.join(big[:3])}: larger than 5 GiB, more than one copy call")
                    # the meta .json last: a copy with it is complete
                    copies = [n for n in sorted(files) if n != meta[0]] + meta
        except (Refused, PK.Refused) as r:
            print(f"refused: {r.args[0]}", file=sys.stderr)
            return 2
        except RuntimeError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        cuboids = PK.dumps({"cuboid_track_observations": got["observations"]})
        entry = {
            "sequence_id": seq,
            "split": split,
            "source": {"type": "s3", "uri": source},
            "autolabel_run": None,
            "lidar_id": batch["lidar_id"],
            "reference_frame_id": batch["reference_frame_id"],
            "frames_reviewed": got["frames"],
            "cuboids": f"{seq}/cuboids.json",
            "sha256": hashlib.sha256(cuboids).hexdigest(),
            "review": {
                "tool": (exchange.get("tool") or {}).get("name"),
                "release": (exchange.get("tool") or {}).get("release"),
                "package": package["package"],
                "statuses": got["statuses"],
                "accept": accept,
                "min_points": int(mp),
                "boxes_left_out": got["dropped"],
                "sequence_s3": batch["sequence"]["uri"],
            },
        }
        others = [
            s for s in (current or {}).get("sequences", []) if isinstance(s, dict) and s.get("sequence_id") != seq
        ]
        pai = any((s.get("source") or {}).get("type") == "pai" for s in others)
        doc = {
            "schema": RL.SCHEMA,
            "label_set": name,
            "desktop": None,
            "sequences": [*others, entry],
            "data_terms": RL.DATA_TERMS_PAI if pai else RL.DATA_TERMS_OWN,
        }
        errors = RL.set_errors(doc, bucket, None) + RL.observation_errors(json.loads(cuboids), entry)
        waiting = [e for e in errors if e.startswith("no ") and e.endswith("(training needs both splits)")]
        errors = [e for e in errors if e not in waiting]
        if errors:
            for e in errors:
                print(f"refused: {e}", file=sys.stderr)
            return 2
        for n in copies:
            print(f"copy     s3://{bucket}/{copy_from}{n} -> {source}{n}")
        if copy_from and not copies:
            print(f"copy     {source} holds the sequence already")
        verb = "replace" if any(s.get("sequence_id") == seq for s in (current or {}).get("sequences", [])) else "add"
        print(f"set      s3://{bucket}/{prefix}: {verb} {seq} ({split}); {len(others)} other sequence(s) kept")
        labels_s3 = f"s3://{bucket}/{prefix}"
        later = (
            "; ".join(w.split(" (")[0] for w in waiting) + ": import a sequence of that split before training"
            if waiting
            else f"{CLI} launch autolabel-train --labels-s3 {labels_s3} --lidar-id {batch['lidar_id']}"
        )
        if dry:
            print(f"dry run: would copy {len(copies)} files and write 2 objects, labels.json last; nothing written")
            print(f"then: {later}")
            return 0
        try:
            for n in copies:
                args = ["s3", "cp", "--only-show-errors", f"s3://{bucket}/{copy_from}{n}", f"{source}{n}"]
                print("+ aws " + shlex.join(args), flush=True)
                subprocess.run(["aws", *args], env=env, check=True)
            _put(env, cuboids, bucket, f"{prefix}{seq}/cuboids.json", tmp)
            _put(env, PK.dumps(doc), bucket, prefix + "labels.json", tmp)
        except subprocess.CalledProcessError as e:
            print(
                f"ERROR: aws exit {e.returncode}: the set is not updated (labels.json last); run it again",
                file=sys.stderr,
            )
            return 1
    print(f"LABELS={labels_s3}")
    print(f"next: {later}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
