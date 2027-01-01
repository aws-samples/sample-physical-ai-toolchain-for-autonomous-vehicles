#!/usr/bin/env python3
"""lake_machine.py — the CLI's starts of the GPU state machines of the data lake region (docs/orchestration.md).

  DRIVE=<drive> [MAX_CLIPS=<n>] [FORCE=1] [TAGS_ONLY=1] [RUN_TAG=<label>] [REGION=<data-lake region>] [DRY_RUN=1] \
    python3 -I bin/lake_machine.py caption
  [FORCE=1] [INDEX_VERSION=<label>] [RUN_TAG=<label>] [REGION=<data-lake region>] [DRY_RUN=1] \
    python3 -I bin/lake_machine.py embed

caption runs the caption job on the drive's clips.json. The job stores no caption without its text check, so the plan
refuses when the deployed text check is missing or not the checkout's. TAGS_ONLY=1 keeps the stored captions and
writes only the tags. embed runs the embed job on every clip, and refuses while another embed runs (both write the
same index) unless FORCE=1. Each start checks the deployed pins.env, writes the run's records, then calls
StartExecution named by the run ID. DRY_RUN=1 does the reads only. It runs with the operator's credentials.
Exit codes: 0 started (or the plan passed), 1 an AWS call failed, 2 refused.
"""

from __future__ import annotations

import functools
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


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RC = _load("pai_run_catalog", "scripts/run_catalog.py")
L = RC.L

# queues: in the order that the machine tries them. pins: the deployed pins.env that the job reads
MACHINES = {
    "caption": {
        "component": "ingest",
        "machine": "caption-state-machine-arn",
        "queues": ("caption-job-queue", "caption-spot-job-queue"),
        "job_definition": "caption-job-definition",
        "stage": "caption",
        "job": "caption",
        "command": "launch caption",
        "order": "on-demand, then Spot",
        "stack": "PhysicalAiAutoIngest",
        "pins": "pipeline/ingest/pins.env",
        "turn_on": "set [stages.captions] enabled = true in pai.toml (the default), then "
        f"`{CLI} infra deploy PhysicalAiAutoIngest`",
    },
    "embed": {
        "component": "search",
        "machine": "embed-state-machine-arn",
        "queues": ("embed-spot-job-queue", "embed-job-queue"),
        "job_definition": "embed-job-definition",
        "stage": "search",
        "job": "embed",
        "command": "search embed",
        "order": "Spot, then on-demand",
        "stack": "PhysicalAiAutoSearch",
        "pins": "pipeline/search/pins.env",
        "turn_on": f"set [stages.search] enabled = true in pai.toml, then `{CLI} infra deploy PhysicalAiAutoSearch`",
    },
}
PINS_SHA = re.compile(r"^PIN_SOURCE_SHA256='([0-9a-f]{64})'$", re.M)
# The text check's fill list and word-list model (containers/curation/run_caption.sh reads the same key)
LAKE_LIST = "pipeline/ingest/lake_cache_manifest.json"
WORD_LISTS = "cosmos_guardrail1_lists"
# HeadObject without the object: 404, or 403 for a reader without a list grant
MISSING = ("NoSuchKey", "404", "NotFound", "403", "AccessDenied", "Forbidden")
# Rough seconds with Cosmos-Reason1-7B: per clip (a window and camera), per chunk (model load, text check), setup once
ESTIMATE_S = {"caption": 15, "tags": 15, "chunk": 60, "setup": 600}
CHUNK_WINDOWS = 32  # as containers/curation/run_caption.sh (a test keeps both equal)
# As LABEL_RE of containers/search/index_version.py (a test keeps them equal)
INDEX_LABEL = re.compile(r"[a-z0-9][a-z0-9-]{0,15}")


class Refused(Exception):
    """A reason not to start (nothing is written)."""


@functools.cache
def pins_module():
    """stacks/pins.py of the checkout, loaded by path (it needs the standard library only)."""
    return _load("pai_pins", "stacks/pins.py")


@functools.cache
def checkout_pins_sha() -> str:
    """PIN_SOURCE_SHA256 of the pins.env that the checkout's pins/ renders; Refused when they do not render."""
    try:
        text = pins_module().env_file()
    except Exception:  # noqa: BLE001
        text = ""
    m = PINS_SHA.search(text)
    if not m:
        raise Refused(f"cannot render pins.env from the checkout's pins/ (stacks/pins.py): {CLI} pins check")
    return m.group(1)


@functools.cache
def checkout_lake_list() -> dict:
    """The lake_cache_manifest.json that the checkout renders; Refused when it does not render."""
    try:
        return json.loads(pins_module().LAKE_GENERATED["lake_cache_manifest.json"]())
    except Exception:  # noqa: BLE001
        raise Refused(
            f"cannot render lake_cache_manifest.json from the checkout (stacks/pins.py): {CLI} pins check"
        ) from None


def _names(names: list[str]) -> str:
    return ", ".join(names[:6]) + (f", … ({len(names)})" if len(names) > 6 else "")


def _text(s3, bucket: str, key: str) -> str | None:
    """The text of s3://bucket/key, None when it is missing."""
    try:
        return s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001
        if _code(e) not in ("NoSuchKey", "404", "NotFound"):
            raise
        return None


def require_pins_at(s3, bucket: str, key: str, stack: str, what: str) -> None:
    """Refused when a pin that the readers of the deployed pins.env use differs from the checkout's (as
    pai_require_pins of bin/lib/launch.sh). A difference only in pins that no reader uses gives a note."""
    body = _text(s3, bucket, key) or ""
    want = checkout_pins_sha()
    m = PINS_SHA.search(body)
    if m and m.group(1) == want:
        return
    folder = key.rpartition("/")[0]
    state, names = pins_module().stale(key, body, beside=lambda f: _text(s3, bucket, f"{folder}/{f}"))
    if state == "same":
        return
    if state == "unused":
        print(
            f"note: s3://{bucket}/{key} differs only in pins that {what} does not read ({_names(names)}): "
            f"`{CLI} infra deploy {stack}` updates it",
            file=sys.stderr,
        )
        return
    reads = f"; its readers use {_names(names)}" if names else ""
    raise Refused(
        f"the pins changed since {stack} was deployed: run `{CLI} infra deploy {stack}` "
        f"(s3://{bucket}/{key} {'holds other pins' if m else 'is missing'}{reads}; {CLI} pins deployed "
        "names them)"
    )


def require_pins(s3, lake: str, name: str) -> None:
    """require_pins_at for the job of MACHINES[name]."""
    spec = MACHINES[name]
    require_pins_at(s3, lake, spec["pins"], spec["stack"], f"the {spec['job']} job")


def find(component: str, key: str, region: str) -> str | None:
    """A value of the SSM contract in region, None when it is not published; any other error raises (fail closed)."""
    env = {**os.environ, **({"AWS_REGION": region, "AWS_DEFAULT_REGION": region} if region else {})}
    got = subprocess.run(
        ["bash", str(ROOT / "bin/lib/contract.sh"), "find", component, key], env=env, capture_output=True, text=True
    )
    if got.returncode == 1:
        return None
    if got.returncode != 0:
        raise RuntimeError(f"cannot read /pai-auto/{component}/{key}: {got.stderr.strip()[:300]}")
    return got.stdout.strip()


def _code(e: BaseException) -> str:
    return str(getattr(e, "response", {}).get("Error", {}).get("Code", "")) if hasattr(e, "response") else ""


def clips_index(s3, lake: str, drive: str) -> str:
    """The key of the drive's clips.json under one of the sources of clips/."""
    if not L.DRIVE_ID_RE.fullmatch(drive):
        raise Refused(f"DRIVE={drive[:80]!r}: a drive ID")
    r = s3.list_objects_v2(Bucket=lake, Prefix="clips/source=", Delimiter="/")
    for p in r.get("CommonPrefixes") or ():
        source = p["Prefix"].removeprefix("clips/source=").rstrip("/")
        if not L.SOURCE_RE.fullmatch(source):
            continue
        key = L.clips_index_key(source, drive)
        try:
            s3.head_object(Bucket=lake, Key=key)
        except Exception as e:  # noqa: BLE001
            if _code(e) in ("NoSuchKey", "404", "NotFound"):
                continue
            raise
        return key
    raise Refused(
        f"no clips.json of drive {drive} in s3://{lake}/clips/ (split incomplete? {CLI} data status --drive {drive})"
    )


def clip_counts(s3, lake: str, key: str, max_clips: int) -> tuple[int, int]:
    """(windows, clips) that the caption job plans, as caption.py plan: the first max_clips windows with a camera."""
    try:
        doc = json.loads(_text(s3, lake, key) or "")
    except ValueError:
        raise Refused(f"s3://{lake}/{key} is not JSON: the caption job refuses it") from None
    clips = doc.get("clips") if isinstance(doc, dict) else None
    windows = pairs = 0
    for c in clips if isinstance(clips, list) else ():
        cams = c.get("cameras") if isinstance(c, dict) else None
        if isinstance(cams, list) and cams:
            windows, pairs = windows + 1, pairs + len(cams)
            if windows == max_clips:
                break
    return windows, pairs


def estimate(windows: int, pairs: int, tags: bool, tags_only: bool, limit_s: int | None, again: str) -> list[str]:
    """The plan lines of the caption run's estimate and its job limit."""
    each = (0 if tags_only else ESTIMATE_S["caption"]) + (ESTIMATE_S["tags"] if tags else 0)
    chunks = -(-windows // CHUNK_WINDOWS)
    total = ESTIMATE_S["setup"] + chunks * ESTIMATE_S["chunk"] + pairs * each
    what = "the tags" if tags_only else "a caption and its tags" if tags else "a caption"
    limit = f"{limit_s / 3600:g} h" if limit_s else "unknown (its job definition was not readable)"
    out = [
        f"estimate: about {total / 3600:.1f} h: {pairs} clip(s) at about {each} s each ({what}), {chunks} chunk(s) "
        f"of up to {CHUNK_WINDOWS} windows and the setup; a clip that is done is skipped. Job limit: {limit} "
        "([stages.captions] timeout_hours)"
    ]
    if limit_s and total > limit_s:
        out.append(
            f"the estimate is above the job limit: the job stores its captions chunk by chunk, so it keeps what fits "
            f"in {limit}, and `{again}` again continues (it skips what is done)"
        )
    return out


def wait_min(sfn, arn: str) -> int:
    """The machine's TimeoutSeconds in minutes: the run's completion wait."""
    d = json.loads(sfn.describe_state_machine(stateMachineArn=arn)["definition"])
    return max(1, int(d["TimeoutSeconds"]) // 60)


def lake_machine(name: str, region: str) -> tuple[str, str]:
    """(lake bucket, machine ARN) of MACHINES[name] in region; Refused when one is missing."""
    spec = MACHINES[name]
    lake = find("datalake", "bucket", region)
    if not lake:
        raise Refused(f"no data lake in {region or 'this region'}: deploy PhysicalAiAutoDataLake")
    arn = find(spec["component"], spec["machine"], region)
    if not arn:
        raise Refused(f"no pai-auto-{name} state machine in {region or 'this region'}: {spec['turn_on']}")
    return lake, arn


def start(name: str, env, clients, lake: str, arn: str, inp: dict, params: dict, before=None) -> int:
    """Print the plan and, unless DRY_RUN=1, start the machine. before() runs after the pins check: it returns a plan
    line or raises Refused."""
    spec, region, label = MACHINES[name], env.get("REGION", ""), env.get("RUN_TAG") or None
    require_pins(clients("s3", region), lake, name)
    if before is not None:
        print(before())
    queues = [find(spec["component"], q, region) or "-" for q in spec["queues"]]
    job_def = find(spec["component"], spec["job_definition"], region) or "-"
    sfn = clients("stepfunctions", region)
    wait = wait_min(sfn, arn)
    print(
        f"state machine: {arn.rsplit(':', 1)[-1]} (Batch, {spec['order']}: {' then '.join(queues)}; then the "
        f"capacity rounds; at most {wait} min)"
    )
    print(f"job definition: {job_def}")
    inp = {**inp, "run_id": "<run-id>", **({"label": label} if label else {})}
    print(f"input: {json.dumps(inp)}")
    if env.get("DRY_RUN") == "1":
        print(
            f"dry run: would allocate the run ID (scripts/run_catalog.py: register and status records in "
            f"s3://{lake}/catalog/), then start the execution named by it; nothing written"
        )
        return 0
    store = RC.Boto3Store(lake, region)
    got = RC.allocate(
        store,
        stage=spec["stage"],
        job=spec["job"],
        region=region,
        launcher="bin/lake_machine.py",
        command=spec["command"],
        backend="sfn-batch",
        wait_min=wait,
        max_skew_s=RC.stages().CLOCK_SKEW_S,
        label=label,
        params=params,
    )
    rid = got.run_id
    try:
        x = sfn.start_execution(stateMachineArn=arn, name=rid, input=json.dumps({**inp, "run_id": rid}))
    except Exception:
        RC.cancel_unstarted(
            store,
            [{"stage": spec["stage"], "run_id": rid, "job": spec["job"]}],
            reason="never started: StartExecution failed",
        )
        raise
    print(f"started: {x['executionArn']}")
    print(f"RUN_ID={rid}")
    print(f"RUN_URI=s3://{lake}/{L.run_prefix(spec['stage'], rid, 'datalake')}")
    return 0


def tags_writers(clients, region: str) -> tuple[str, bool, str | None, int | None, int | None]:
    """Which deployed writer makes the tags: the caption job with TAGS=1, the Bedrock tags Lambda, both or none.
    -> (plan line, the job writes them, Lambda name, job limit in s, the job's CAPTION_WINDOWS), None where unknown."""
    out, job, limit, windows = [], False, None, None
    name = find("ingest", "caption-job-definition", region)
    try:
        defs = (
            clients("batch", region).describe_job_definitions(jobDefinitionName=name, status="ACTIVE") if name else {}
        )
        latest = max(defs.get("jobDefinitions") or [], key=lambda d: d.get("revision", 0), default={})
        env = {e.get("name"): e.get("value") for e in (latest.get("containerProperties") or {}).get("environment", [])}
        limit = (latest.get("timeout") or {}).get("attemptDurationSeconds")
        limit = limit if isinstance(limit, int) and limit > 0 else None
        w = env.get("CAPTION_WINDOWS")  # [stages.captions] windows
        windows = int(w) if isinstance(w, str) and re.fullmatch(r"0|[1-9][0-9]{0,5}", w) else None
        if env.get("TAGS") == "1":
            job = True
            out.append("Cosmos Reason in this job, from each caption ([stages.captions] tags)")
    except Exception as e:  # noqa: BLE001  the plan goes on: this line only informs
        out.append(f"unknown for this job ({_code(e) or type(e).__name__} on its job definition)")
    try:
        fn = find("search", "tags-function-name", region)
    except RuntimeError as e:  # the plan goes on: this line only informs
        fn = None
        out.append(f"unknown for the Bedrock tags Lambda ({type(e).__name__} on /pai-auto/search/tags-function-name)")
    if fn:
        out.append(
            f"the Bedrock tags Lambda {fn}, for each new captions file ([stages.search] tags)"
            + ("; both write the same files: turn one off" if job else "")
        )
    if not out:
        none = (
            "none: set [stages.captions] tags = true (Cosmos Reason in this job) or [stages.search] tags = true (the "
            "Bedrock Lambda), then deploy its stack"
        )
        return none, job, fn, limit, windows
    return "; ".join(out), job, fn, limit, windows


def text_check(clients, lake: str, region: str) -> str:
    """The plan line of the caption job's text check. The deployed fill list and caption image tag must be the
    checkout's (the tag covers build files that PIN_SOURCE_SHA256 does not), and the word-list tar and the image must
    exist. Any other read error raises (docs/design/cache-fill.md D12)."""
    where = region or "this region"
    deploy = f"`{CLI} infra deploy PhysicalAiAutoIngest" + (f" --region {region}`" if region else "`")
    want, s3 = checkout_lake_list(), clients("s3", region)
    img, lists = want["images"]["caption"], (want.get("models") or {}).get(WORD_LISTS)
    if not lists:
        raise Refused(f"the checkout's lake_cache_manifest.json has no {WORD_LISTS}, which run_caption.sh reads")
    body, tag = _text(s3, lake, LAKE_LIST), find("ingest", "caption-image-tag", region)
    try:
        got = json.loads(body) if body else None
    except ValueError:
        got = None
    if not isinstance(got, dict) or not tag:
        what = f"s3://{lake}/{LAKE_LIST}" if not isinstance(got, dict) else "/pai-auto/ingest/caption-image-tag"
        raise Refused(f"PhysicalAiAutoIngest in {where} has no text check of the captions (no {what}): {deploy}")
    if got != want or tag != img["tag"]:
        moved = [
            f"the deployed caption image tag {tag}, the checkout renders {img['tag']}" if tag != img["tag"] else "",
            "" if got == want else f"s3://{lake}/{LAKE_LIST} is not the checkout's render",
        ]
        raise Refused(
            f"the text check of PhysicalAiAutoIngest differs from the checkout's ({'; '.join(m for m in moved if m)}): "
            f"{deploy}"
        )
    tar = image = ""
    try:
        s3.head_object(Bucket=lake, Key=lists["key"])
    except Exception as e:  # noqa: BLE001
        if _code(e) not in MISSING:
            raise
        tar = f"s3://{lake}/{lists['key']} (the word lists; HeadObject {_code(e)})"
    try:
        found = clients("ecr", region).describe_images(repositoryName=img["repo"], imageIds=[{"imageTag": tag}])
    except Exception as e:  # noqa: BLE001
        if _code(e) == "RepositoryNotFoundException":
            raise Refused(f"no ECR repository {img['repo']} in {where}: {deploy}") from None
        if _code(e) != "ImageNotFoundException":
            raise
        found = {}
    # Fail closed: only an image detail with the tag counts
    if not any(tag in (d.get("imageTags") or ()) for d in found.get("imageDetails") or ()):
        image = f"{img['repo']}:{tag} (the caption image; not in ECR)"
    if tar or image:
        # The data-lake side only
        fill = f"{CLI} cache fill --models {WORD_LISTS}" + ("" if tar else " --fill image")
        fill += f" --src-region {region}" if region else ""
        raise Refused(
            f"no text check for the captions in {where}: no {' and no '.join(x for x in (tar, image) if x)}. The "
            f"data-lake fill makes {'them' if tar and image else 'it'}: `{fill}`"
        )
    P = pins_module()  # the pins check ran first: the deployed pins.env holds these values
    return (
        f"text check: framework {P.value('COSMOS_FRAMEWORK_REF')}, nvidia/Cosmos-Guardrail1@{lists['revision']} (the "
        f"word lists s3://{lake}/{lists['key']}) and Qwen3Guard {P.value('QWEN3GUARD_REV')}, in the caption image "
        f"{img['repo']}:{tag}; a caption that does not pass is stored as withheld"
    )


def cmd_caption(env, clients) -> int:
    region, drive = env.get("REGION", ""), env.get("DRIVE", "")
    tags_only, force, max_clips = env.get("TAGS_ONLY", ""), env.get("FORCE", ""), env.get("MAX_CLIPS", "")
    if tags_only not in ("", "0", "1"):
        raise Refused(f"TAGS_ONLY={tags_only[:20]!r}: 1 (--tags-only) or 0")
    if force not in ("", "0", "1"):
        raise Refused(f"FORCE={force[:20]!r}: 1 (--force) or 0")
    if max_clips and not re.fullmatch(r"0|[1-9][0-9]{0,5}", max_clips):
        raise Refused(
            f"MAX_CLIPS={max_clips[:20]!r}: a whole number of windows, 0 (every window) or more (--max-clips)"
        )
    tags_only, force = tags_only == "1", force == "1"
    if tags_only and force:
        raise Refused("--force captions every planned clip again and --tags-only captions none: give one of the two")
    lake, arn = lake_machine("caption", region)
    s3 = clients("s3", region)
    key = clips_index(s3, lake, drive)
    line, job, fn, limit_s, deployed = tags_writers(clients, region)
    # A job definition without a readable CAPTION_WINDOWS plans every window: the most that the job can plan
    if max_clips:
        planned, src = int(max_clips), "--max-clips"
    elif deployed is not None:
        planned, src = deployed, "CAPTION_WINDOWS of the deployed job definition, [stages.captions] windows"
    else:
        planned, src = 0, "at most: the job definition was not readable for its CAPTION_WINDOWS"
    windows, pairs = clip_counts(s3, lake, key, planned)
    which = f"the first {planned} windows" if planned else "every window"
    print(
        f"clips: {which} of s3://{lake}/{key}: {windows} window(s), {pairs} clip(s) with every camera of each ({src}"
        + ("; --max-clips 0 or [stages.captions] windows = 0 captions every window)" if planned else ")")
    )
    print(f"tags: {line}")
    if tags_only:
        # Only the caption job's tags writer reads the stored captions (caption.py TAGS_ONLY=1)
        if not job and fn:
            raise Refused(
                f"--tags-only writes the caption job's tags, and the deployed writer is the Bedrock tags Lambda {fn}: "
                f"`{CLI} search tags --drive {drive}` tags the drive again"
            )
        if not job and line.startswith("unknown for this job"):
            raise Refused(
                f"--tags-only needs the caption job's tags writer, and its job definition was not readable: {line}"
            )
        if not job:
            raise Refused(
                "--tags-only writes the caption job's tags, and its deployed job definition has no TAGS=1: set "
                f"[stages.captions] tags = true in pai.toml, then `{CLI} infra deploy PhysicalAiAutoIngest`"
            )
        print(
            "tags-only: the stored captions stay; the job reads each clip's <camera>.captions.json and writes only "
            "its <camera>.tags.json again (a clip without a caption that counts is skipped)"
        )
    elif force:
        print("force: the job captions every planned clip again, also one whose stored caption is of this model")
    else:
        print(
            "done clips: the job keeps each stored caption that counts of the pinned model and prompt and captions the "
            "rest (--force: every clip again)"
        )
    again = f"{CLI} launch caption --drive {drive}" + (f" --max-clips {max_clips}" if max_clips else "")
    for x in estimate(windows, pairs, job, tags_only, limit_s, again + (" --tags-only" if tags_only else "")):
        print(x)
    inp = {"tags_only": "1"} if tags_only else {}
    inp |= {"max_clips": max_clips} if max_clips else {}
    inp |= {"force": "1"} if force else {}
    return start(
        "caption",
        env,
        clients,
        lake,
        arn,
        {"key": key, **inp},
        {"CLIPS_INDEX": key, **{k.upper(): v for k, v in inp.items()}},
        before=lambda: text_check(clients, lake, region),
    )


def cmd_embed(env, clients) -> int:
    region = env.get("REGION", "")
    lake, arn = lake_machine("embed", region)
    running = (
        clients("stepfunctions", region)
        .list_executions(stateMachineArn=arn, statusFilter="RUNNING", maxResults=10)
        .get("executions")
        or []
    )
    names = ", ".join(x["name"] for x in running)
    if running and env.get("FORCE") != "1":
        raise Refused(
            f"an embed run is still running ({names}); both would write the same index. "
            f"{CLI} runs watch search/<run-id> follows it; FORCE=1 (--force) starts another"
        )
    label = env.get("INDEX_VERSION", "")
    if label and not INDEX_LABEL.fullmatch(label):
        raise Refused(
            f"INDEX_VERSION={label[:40]!r}: lower-case letters, digits and -, at most 16 (a letter or digit first)"
        )
    # The deploy that publishes these gives the job the same values (VECTOR_BUCKET, VECTOR_INDEX, VECTOR_INDEXES)
    vectors = find("search", "vector-bucket-name", region) or "<the vector bucket of PhysicalAiAutoSearch>"
    live = find("search", "vector-index-name", region)
    declared = (find("search", "vector-indexes", region) or live or "").split()
    if label and live and f"{live}-{label}" not in declared:
        raise Refused(
            f"PhysicalAiAutoSearch declares no index of the label {label!r} ({' '.join(declared)}): add it "
            f"to [stages.search] index_versions in pai.toml, then `{CLI} infra deploy PhysicalAiAutoSearch "
            "PhysicalAiAutoSearchRuntime`"
        )
    if live:
        where = (
            f"the S3 Vectors index {live}-{label} of {vectors}"
            if label
            else f"the S3 Vectors index {live} of {vectors}"
        )
    else:
        where = (
            f"the S3 Vectors index of {vectors} (the "
            f"{'labelled index ' + label if label else 'live index'} of the pinned model)"
        )
    print(
        f"clips: every clip of the layout in s3://{lake}/clips/ that has no vector yet (run_embed.sh), into {where}"
        + (f"; FORCE=1: {names} still running" if running else "")
    )
    return start(
        "embed",
        env,
        clients,
        lake,
        arn,
        {"index_version": label} if label else {},
        {"INDEX_VERSION": label} if label else {},
    )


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
    cmd = {"caption": cmd_caption, "embed": cmd_embed}.get(argv[0] if len(argv) == 1 else "")
    if cmd is None:
        print(f"usage: lake_machine.py {' | '.join(MACHINES)} (the env of the module doc)", file=sys.stderr)
        return 2
    try:
        return cmd(environ, clients or _boto3_clients())
    except (Refused, RC.Refused) as e:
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
