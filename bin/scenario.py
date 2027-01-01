#!/usr/bin/env python3
"""The CLI's scenario preview (docs/scenario-builder.md).

SCENARIO=<spec file | compiled folder> [NUREC_RUN=<nurec run>] [REGION=<GPU region>] [SRC_REGION=<data-lake region>]
[DRY_RUN=1]. The deployed job's code must be the checkout's: the job checks the folder again by its own rules."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# By path: -I puts no repository on sys.path
CLI = runpy.run_path(str(ROOT / "pipeline_cli/core/repo.py"))["cli_name"]()
STAGE = "scenario"
OUT = ROOT / "build" / "scenarios"  # pai scenario compile's default
UPLOAD_ORDER = ("scenario.yaml", "scenario.xosc", "map.xodr", "scenario.json")  # scenario.json last: the folder's key
CONTENT_TYPES = {"scenario.json": "application/json", "scenario.yaml": "text/plain"}


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


J = _load("pai_scenario_job", "scripts/scenario/job.py")  # the job's own rules
SP, RC, L, O = J.SP, J.RC, J.L, J.O
S3P = _load("pai_s3_put_scenario", "scripts/s3_put.py")
PII = "none"  # the spec and its compile: no personal data
WRITER = "scenario-compile"  # the folder is written before the preview run exists


class Refused(Exception):
    """A reason not to start (nothing is written)."""


def contract(component: str, key: str, region: str) -> str:
    """The SSM contract value in region, or '' when it cannot be read (contract.sh prints the AWS error)."""
    env = {**os.environ, **({"AWS_REGION": region, "AWS_DEFAULT_REGION": region} if region else {})}
    got = subprocess.run(
        ["bash", str(ROOT / "bin/lib/contract.sh"), "get", component, key], env=env, stdout=subprocess.PIPE, text=True
    )
    return got.stdout.strip() if got.returncode == 0 else ""


def _code(e: BaseException) -> str:
    return getattr(e, "response", {}).get("Error", {}).get("Code", "") if hasattr(e, "response") else ""


def compiled(path: Path) -> tuple[dict[str, bytes], dict, bool]:
    """(files, spec, is a spec file) of a spec file or a compiled folder. Raises SP.Refused."""
    if path.is_dir():
        files, spec, _ = SP.check_dir(path)
        return files, spec, False
    files, spec, _ = SP.compile_spec(SP.read_spec(path))
    return files, spec, True


def scene_of(doc: dict, nurec_run: str) -> str | None:
    """The preview's NuRec run: NUREC_RUN, else the spec's map.scene, by the job's rule."""
    if nurec_run and not L.RUN_ID_RE.fullmatch(nurec_run):
        raise Refused(f"NUREC_RUN={nurec_run[:80]!r}: expected the run ID of a nurec run")
    m = doc["map"]
    return J.scene_run(doc, nurec_run or (m["ref"] if m["kind"] == "scene" else ""))


def map_object(s3, bucket: str, key: str) -> None:
    """Refused unless the spec's map.xodr is on S3 and within the job's limit."""
    try:
        size = s3.head_object(Bucket=bucket, Key=key)["ContentLength"]
    except Exception as e:
        if _code(e) in ("404", "NoSuchKey", "NotFound"):
            raise Refused(f"map.xodr: no object at s3://{bucket}/{key}") from None
        raise
    if size > SP.PV.MAX_MAP_BYTES:
        raise Refused(f"map.xodr: s3://{bucket}/{key} has more than {SP.PV.MAX_MAP_BYTES} bytes")


def uploaded(s3, bucket: str, key: str, files: dict[str, bytes]) -> bool:
    """True when the folder holds these files at the same sizes and the same scenario.json (it has the others' sha256).
    Refused when it holds another file."""
    got = s3.list_objects_v2(Bucket=bucket, Prefix=key, MaxKeys=len(SP.FILES) + 1)
    there = {o["Key"][len(key) :]: o.get("Size") for o in got.get("Contents", [])}
    other = sorted(set(there) - set(files))
    if other or got.get("IsTruncated"):
        raise Refused(f"s3://{bucket}/{key} holds a file that the compile does not make ({', '.join(other)[:200]})")
    if there != {n: len(b) for n, b in files.items()}:
        return False
    body = s3.get_object(Bucket=bucket, Key=key + "scenario.json")["Body"].read(len(files["scenario.json"]) + 1)
    return body == files["scenario.json"]


def upload(s3, bucket: str, key: str, files: dict[str, bytes]) -> None:
    for name in UPLOAD_ORDER:
        if name in files:
            S3P.put(
                s3,
                bucket,
                key + name,
                body=files[name],
                pii=PII,
                run=WRITER,
                content_type=CONTENT_TYPES.get(name, "application/xml"),
                ChecksumAlgorithm="SHA256",
            )


def job_name(name: str) -> str:
    """A Batch job name of the scenario: letters, digits, - and _ only."""
    return "scenario-" + re.sub(r"[^A-Za-z0-9_-]", "-", name)[:100]


def require_job(region: str) -> tuple[str, str]:
    """(queue, job definition) of the deployed job. Refused when its code is not the checkout's: another spec.py or
    preview.py would judge the folder by other rules."""
    queue, jobdef = contract(STAGE, "job-queue", region), contract(STAGE, "job-definition", region)
    if not (queue and jobdef):
        raise Refused(
            f"no /pai-auto/scenario/job-queue or job-definition in {region or 'this region'}: set [stages.scenario] "
            "enabled = true in pai.toml, then deploy PhysicalAiAutoScenario"
        )
    got = contract(STAGE, "code-sha256", region)
    if got != RC.stages().scenario_job_sha256(ROOT):
        raise Refused(
            "the preview job's code (stages.scenario_job_files) is not the checkout's "
            f"(scenario/code-sha256 {'holds another digest' if got else 'is missing'}): run "
            f"`{CLI} infra deploy PhysicalAiAutoScenario` (its plan first)"
        )
    return queue, jobdef


def require_image(clients, region: str) -> str:
    """The job's image in ECR, else refused: only the cache fill pushes it, and a job without it never starts."""
    repo, tag = _load("pai_pins_scenario", "stacks/pins.py").SCENARIO_IMAGE_REPO, contract(STAGE, "image-tag", region)
    if not tag:
        raise Refused(f"no /pai-auto/scenario/image-tag in {region or 'this region'}: deploy PhysicalAiAutoScenario")
    try:
        found = clients("ecr", region).describe_images(repositoryName=repo, imageIds=[{"imageTag": tag}])
    except Exception as e:
        if _code(e) not in ("ImageNotFoundException", "RepositoryNotFoundException"):
            raise
        found = {}
    if not any(tag in (d.get("imageTags") or ()) for d in found.get("imageDetails") or ()):
        raise Refused(
            f"{repo}:{tag}, the preview job's image, is not in ECR: run `{CLI} cache fill --fill scenario` (its plan "
            "first)"
        )
    return f"{repo}:{tag}"


def cmd_preview(env, clients) -> int:
    path = Path(env.get("SCENARIO", ""))
    if not env.get("SCENARIO") or not path.exists():
        raise Refused("SCENARIO: expected a spec file or a compiled folder")
    region = env.get("REGION", "")
    src_region = env.get("SRC_REGION", "") or region
    dry = env.get("DRY_RUN") == "1"
    files, spec, is_spec = compiled(path)
    name = spec["scenario"]["name"]
    out = OUT / name
    if is_spec:
        SP.check_out(files, out)  # the refusal of write_folder, also in the plan
    doc = json.loads(files["scenario.json"])
    nurec = scene_of(doc, L.run_id_of(env.get("NUREC_RUN", "")))
    if nurec:  # the job previews a scene as route a: each actor on a track
        bind = ",".join(f"{e}:{t}" for e, t in (doc.get("bind") or {}).items())
        fails = O.binding(bind, [a["name"] for a in doc["actors"]])[1]
        if fails:
            raise Refused(f"bind: {fails[0][1]} (`{CLI} scenario bind SPEC` proposes the tracks; add them to bind:)")
    bucket, lake = contract("artifacts", "bucket", region), contract("datalake", "bucket", src_region)
    if not bucket:
        raise Refused(f"no artifacts bucket (SSM /pai-auto/artifacts/bucket) in {region or 'this region'}")
    if not lake:
        raise Refused(f"no data lake bucket (SSM /pai-auto/datalake/bucket) in {src_region or 'this region'}")
    queue, jobdef = require_job(region)
    image = require_image(clients, region)
    s3 = clients("s3", region)
    key = SP.folder_key(files, name)
    uri = f"s3://{bucket}/{key}"
    scene = J.scene_key(s3, bucket, nurec) if nurec else None
    mkey = J.map_key(doc, bucket)
    if mkey:
        map_object(s3, bucket, mkey)
    same = uploaded(s3, bucket, key, files)
    print(f"scenario {name} ({'the spec ' + str(path) if is_spec else 'the compiled folder ' + str(path)})")
    if scene:
        print(f"scene: nurec run {nurec} (s3://{bucket}/{scene})")
    if mkey:
        print(f"map: s3://{bucket}/{mkey}")
    if dry:
        steps = ([f"write the compile to {out}/"] if is_spec else []) + [
            f"the same files are in {uri} (no upload)" if same else f"upload {len(files)} files to {uri}",
            f"allocate the run ID (scripts/run_catalog.py allocate: register and status records in s3://{lake}/catalog/)",
            f"submit the scenario job ({jobdef}, queue {queue}, image {image})",
        ]
        print("dry run: would " + "; ".join(steps) + "; nothing written")
        return 0
    if is_spec:
        SP.write_folder(files, out)
        print(f"wrote {out}/")
    if not same:
        upload(s3, bucket, key, files)
        print(f"uploaded {len(files)} files to {uri}")
    store = RC.Boto3Store(lake, src_region)
    rid = RC.allocate(
        store,
        stage=STAGE,
        job=STAGE,
        region=region,
        launcher="bin/scenario.py",
        command="scenario preview",
        backend="batch",
        wait_min=RC.stages().SCENARIO_PREVIEW_MIN,  # the job's timeout: the register's deadline
        max_skew_s=RC.stages().CLOCK_SKEW_S,
        params={"SCENARIO_S3": uri, **({"NUREC_RUN": nurec} if nurec else {})},
    ).run_id
    values = {"RUN_ID": rid, "SCENARIO_S3": uri, "NUREC_RUN": nurec or ""}
    try:
        clients("batch", region).submit_job(
            jobName=job_name(name),
            jobQueue=queue,
            jobDefinition=jobdef,
            containerOverrides={"environment": [{"name": k, "value": v} for k, v in values.items() if v]},
        )
    except Exception:
        RC.cancel_unstarted(
            store, [{"stage": STAGE, "run_id": rid, "job": STAGE}], reason="scenario preview: the submit failed"
        )
        raise
    print(f"submitted the scenario job of {name} ({jobdef})")
    print(f"RUN_ID={rid}")
    print(f"RUN_URI=s3://{bucket}/{L.run_prefix(STAGE, rid)}")
    print(f"output: s3://{bucket}/{L.run_prefix(STAGE, rid)} (preview/verdict.json last)")
    print(f"next: {CLI} runs watch {STAGE}/{rid}; then {CLI} scenario show {rid}")
    return 0


def _boto3_clients():
    import boto3

    made = {}

    def client(service: str, region: str):
        if (service, region) not in made:
            made[(service, region)] = boto3.client(service, **({"region_name": region} if region else {}))
        return made[(service, region)]

    return client


def main(argv=None, environ=None, clients=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    environ = os.environ if environ is None else environ
    if argv != ["preview"]:
        print("usage: scenario.py preview (the env of the module doc)", file=sys.stderr)
        return 2
    try:
        return cmd_preview(environ, clients or _boto3_clients())
    except (Refused, RC.Refused) as e:
        print(f"ERROR: {e} (nothing was started)", file=sys.stderr)
        return 2
    except (SP.Refused, O.Refused) as e:
        for where, text in e.fails:
            print(f"FAIL {where}: {text}", file=sys.stderr)
        print("ERROR: the scenario fails its checks (nothing was started)", file=sys.stderr)
        return 2
    except SP.MC.Unreadable as e:
        print(f"ERROR: {e} (nothing was started)", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001  an AWS call that failed
        print(
            f"ERROR: {_code(e) or type(e).__name__}: {str(e)[:300]} (nothing was started, or see above)",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
