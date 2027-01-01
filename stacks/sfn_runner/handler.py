"""The Lambda of the Step Functions EC2 and HyperPod backends (PhysicalAiAutoOrchestration, -c orchestration=true).

Each state calls one action of ACTIONS, and an ended execution's EventBridge event calls cleanup. Every start needs its
catalogue records: no catalogue, or a write that S3 refuses, fails the execution before any launch (InvalidInput).
"""

from __future__ import annotations

import base64
import datetime as dt
import functools
import hashlib
import importlib.util
import json
import os
import re
import time

try:  # Lambda: stages.py is at the root of the asset (/var/task)
    import stages
except ImportError:  # tests and synth: as a package of the repository
    from stacks.sfn_runner import stages
InvalidInput = stages.InvalidInput
HERE = os.path.dirname(os.path.abspath(__file__))


def _bundled(name: str, rel: str):
    """A module of stages.RUNNER_EXTRA, loaded by path: the asset root in the Lambda, else the checkout's file rel."""
    for path in (os.path.join(HERE, os.path.basename(rel)), os.path.join(HERE, "..", "..", rel)):
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError(f"{os.path.basename(rel)}: not in {HERE} or the checkout's {os.path.dirname(rel)}/")


@functools.lru_cache(maxsize=None)
def verdict_mod():
    """scripts/flywheel/verdict.py (with metric_contract.py and .json next to it), loaded on first use."""
    return _bundled("_pai_verdict", "scripts/flywheel/verdict.py")


@functools.lru_cache(maxsize=None)
def manifest_mod():
    """scripts/lineage/run_manifest.py (the verdict run's run.json), loaded on first use."""
    return _bundled("_pai_run_manifest", "scripts/lineage/run_manifest.py")


@functools.lru_cache(maxsize=None)
def catalog():
    """scripts/run_catalog.py on first use: the asset root's in the Lambda (with layout.py), else the checkout's."""
    for path in (os.path.join(HERE, "run_catalog.py"), os.path.join(HERE, "..", "..", "scripts", "run_catalog.py")):
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("_pai_run_catalog", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise ImportError(f"run_catalog.py: not in {HERE} or the checkout's scripts/")


def _read_codes(path: str) -> frozenset[str]:
    """One code per line, without # lines and empty lines."""
    with open(path, encoding="utf-8") as f:
        return frozenset(ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#"))


# The codes that move on to the next type, AZ or market. bin/lib/launch.sh reads the same file.
CAPACITY_CODES = _read_codes(os.path.join(os.path.dirname(os.path.abspath(__file__)), "capacity_codes.txt"))
# A quota for the whole Region: stop the search and show the runbook (QUOTA_HINT, the text of bin/lib/launch.sh)
QUOTA_CODE = "VcpuLimitExceeded"
# The account's EC2 API throttle: the request started nothing (Ec2Throttled)
THROTTLE_CODE = "RequestLimitExceeded"
QUOTA_HINT = (
    "the On-Demand vCPU quota of this instance family is used up in this region, so other AZs cannot help; "
    "raise it or use another region (docs/runbooks/gpu-quota-blocked.md)"
)
ACTIVE = ("pending", "running")
# At a line start (or after \r) only: compose puts the service name before each line of container output.
SUCCESS_LINE = re.compile(r"(?:^|\r)\[PHASE \+\d+s\] SUCCESS:", re.M)
# IAM lets this Lambda terminate only instances with the Project and SfnExecution tags (stacks/orchestration_stack.py)
TAG_EXECUTION = "SfnExecution"
SLOT_PREFIX = "state/orchestration/runner-slots/"
# The sweep stops this long before the Lambda's time limit (one refused try can take 15 s), so it ends as
# GpuCapacityExhausted, which the state machine retries, not as a Lambda timeout.
SWEEP_MARGIN_S = 45
_clock = time.monotonic  # the tests replace it
_deadline: float | None = None  # _clock() at the Lambda's time limit (set by handler)
SLOT_STALE_S = 15 * 60  # s until a slot without an instance is free (a launching Lambda times out after 5 minutes)
_CONFLICT = {"PreconditionFailed", "ConditionalRequestConflict", "412", "409"}


class GpuCapacityExhausted(Exception):
    """No capacity in any type, AZ or market (the state machine waits and tries again)."""


class TooManyRunners(Exception):
    """The GPU instances started by Step Functions reach MAX_RUNNING (the cost limit; wait and try again)."""


class Ec2Throttled(Exception):
    """RunInstances was throttled and started nothing (the state machine waits and tries again)."""


class LaunchFailed(Exception):
    """A RunInstances failure that is not about capacity (permissions, launch template, parameters). No retry."""


class StateUnreadable(Exception):
    """run.json exists but is no JSON object. S3 writes a key atomically, so a retry does not fix it."""


class OutputsMissing(Exception):
    """A declared output is missing or is not from this attempt (CheckOutputs). A retry does not fix it."""


class RunnerFailed(Exception):
    """This attempt's run.json shows no success (a Batch job can exit 0 with a FAILED run.json)."""


_clients: dict[str, object] = {}


def client(name: str):
    """A boto3 client (the tests replace _clients)."""
    if name not in _clients:
        import boto3

        _clients[name] = boto3.client(name)
    return _clients[name]


def _now() -> float:
    return time.time()


def _err(e: Exception) -> tuple[str, str]:
    r = getattr(e, "response", None) or {}
    return r.get("Error", {}).get("Code", type(e).__name__), r.get("Error", {}).get("Message", str(e))


def _is_capacity(code: str) -> bool:
    return code in CAPACITY_CODES


def _run_id(event: dict) -> str:
    rid = str(event.get("run_id") or "")
    if not stages.RUN_ID_RE.fullmatch(rid):
        raise InvalidInput(f"run_id {rid[:80]!r}: expected a lower-case ULID")
    return rid


def _label(event: dict) -> str | None:
    """The run's --run-tag label (the register's label and the RunLabel tag), or None."""
    label = event.get("label") or None
    if label is not None and not (isinstance(label, str) and catalog().LABEL_RE.fullmatch(label)):
        raise InvalidInput(f"label {str(label)[:80]!r}: expected a cost tag value ({catalog().LABEL_RE.pattern})")
    return label


def _start_ms(event: dict) -> int:
    """$$.Execution.StartTime in ms: the time of the derived IDs."""
    t = _epoch(event.get("start"))
    if t is None:
        raise InvalidInput(f"start {event.get('start')!r}: expected the execution's start time")
    return int(round(t * 1000))


def _execution(event: dict) -> str:
    arn = str(event.get("execution") or "")
    if not re.fullmatch(
        r"arn:aws[a-z-]*:states:[a-z0-9-]+:[0-9]{12}:execution:[A-Za-z0-9_-]{1,80}:[A-Za-z0-9_-]{1,80}", arn
    ):
        raise InvalidInput(f"execution {arn[:200]!r}: expected the ARN of this execution")
    return arn


def _catalog_store():
    """The catalogue's Boto3Store (CATALOG_BUCKET in CATALOG_REGION), or None when the stack gave none."""
    bucket, region = os.environ.get("CATALOG_BUCKET"), os.environ.get("CATALOG_REGION")
    if not (bucket and region):
        return None
    if "s3-catalog" not in _clients:
        import boto3

        _clients["s3-catalog"] = boto3.client("s3", region_name=region)
    return catalog().Boto3Store(bucket, region, client=_clients["s3-catalog"])


# allocator.launcher of the records of derived IDs. Only the deriving execution uses such an ID, and never from its
# input, so _own_run and _own_pipeline_ids refuse it in an input.
LAUNCHER = "stacks/sfn_runner/handler.py"


def _allocator(event: dict, command: str) -> dict:
    """The values that every allocation of the runner Lambda shares."""
    return {
        "region": os.environ.get("AWS_REGION") or "us-east-1",
        "launcher": LAUNCHER,
        "command": command,
        "max_skew_s": stages.CLOCK_SKEW_S,
        "label": _label(event),
    }


def _register_stage_run(event: dict, stage: str, backend: str, run_id: str, params: dict) -> None:
    """Writes the records of a derived run ID (a retry finds its own). A refusal stops the execution."""
    rc, store = catalog(), _catalog_store()
    if store is None:
        raise InvalidInput(f"{stage}: run ID {run_id}: no catalogue (CATALOG_BUCKET): a start needs its records")
    try:
        rc.allocate(
            store,
            stage=stages.runs_dir(stage),
            job=stage,
            backend=f"sfn-{backend}",
            wait_min=rc.run_wait_min(stages, stage, backend),
            params=rc.launch_params(params),
            run_id=run_id,
            required=True,
            **_allocator(event, f"stage {stage}"),
        )
    except (rc.Refused, ValueError) as e:
        raise InvalidInput(f"{stage}: run ID {run_id}: {e}") from None


def _pipeline_ids(event: dict, kind: str, args: dict) -> tuple:
    """(run IDs, pipeline ID or None): the input's (bin/pipeline-run.sh registered them), else derived ones.
    It writes nothing."""
    rc = catalog()
    _label(event)
    try:
        ids = rc.run_ids_of(kind, args)
    except ValueError as e:
        raise InvalidInput(str(e)) from None
    if ids is not None:
        return ids, None
    pid, ids = rc.derived_ids(kind, args, _execution(event), _start_ms(event))
    return ids, pid


def _own_pipeline_ids(event: dict, kind: str, args: dict) -> None:
    """The run IDs of a pipeline input belong to this execution only: its name, its pipeline record and their register
    records agree. So a second execution cannot take the IDs of runs that wait for capacity or an earlier step."""
    arn = _execution(event)
    name, rc = arn.rsplit(":", 1)[1], catalog()
    pid = name[len(kind) + 1 :] if name.startswith(f"{kind}-") else ""
    if not stages.RUN_ID_RE.fullmatch(pid):
        raise InvalidInput(
            f"{kind}: an input with run IDs needs the execution name {kind}-<pipeline ID> (`pipeline "
            f"run|improve` names it so); start without run IDs to get IDs of this execution"
        )
    store = _catalog_store()
    if store is None:
        raise InvalidInput(f"pipeline {pid}: no catalogue (CATALOG_BUCKET) to check the input's run IDs")
    try:
        _, steps = rc.execution_children(kind, name, arn, None, args)
        rec, _ = rc.read_pipeline(store, pid)
        if rec["allocator"]["launcher"] == LAUNCHER:
            raise InvalidInput(
                f"pipeline {pid}: the runner Lambda derived its IDs for another execution; start without "
                "run IDs to get IDs of this execution"
            )
        if rec["kind"] != kind or rec["steps"] != steps:
            raise InvalidInput(f"pipeline {pid}: its record does not list the input's run IDs as {kind} steps")
        for c, s in zip(rc.pipeline_children(kind, args), steps):
            reg = rc.read_register(store, s["run_id"])
            if not (
                reg
                and reg.get("pipeline") == {"pipeline_id": pid, "step": s["step"], "iteration": s["iteration"]}
                and reg["job"] == c["job"]
                and reg["allocator"]["backend"] == c["backend"]
            ):
                raise InvalidInput(
                    f"pipeline {pid}: run ID {s['run_id']} has no register record of its step "
                    f"{s['step']} in this pipeline"
                )
    except InvalidInput:
        raise
    except (rc.CatalogError, ValueError) as e:
        raise InvalidInput(f"pipeline {pid}: the input's run IDs cannot be checked ({e})") from None


def _register_pipeline(event: dict, kind: str, args: dict, pid: str, ids: dict) -> None:
    """Writes the records of derived pipeline IDs (a retry finds its own). Required, as _register_stage_run."""
    rc, store = catalog(), _catalog_store()
    if store is None:
        raise InvalidInput(f"pipeline {pid}: no catalogue (CATALOG_BUCKET): a start needs its records")
    try:
        rc.allocate_pipeline(
            store,
            kind,
            args,
            pipeline_id=pid,
            ids=ids,
            required=True,
            wait_of=lambda job, backend: rc.run_wait_min(stages, job, backend),
            **_allocator(event, f"pipeline {kind}"),
        )
    except (rc.Refused, ValueError) as e:
        raise InvalidInput(f"pipeline {pid}: {e}") from None


def derive(event: dict) -> dict:
    """The first state of pai-auto-loop and pai-auto-transfer: it checks every Batch child as its stage's Validate does.
    The jobs take their env, time limit and parallel count from this result only."""
    kind = event.get("kind")
    if kind not in ("loop", "transfer"):
        raise InvalidInput(f"derive: kind {kind!r}: expected loop or transfer")
    args = event.get("args") if isinstance(event.get("args"), dict) else {}
    # A preset file is in the folder of one launch transfer run, so the Map's jobs take deployed presets only
    if kind == "transfer" and args.get("preset_files"):
        raise InvalidInput(
            "pipeline transfer: preset files (PRESET_FILES) are for `launch transfer --preset-file` only; deploy the "
            "preset (scripts/transfer_presets/, PhysicalAiAutoBase) to run it in a pipeline"
        )
    try:
        catalog().pipeline_children(kind, args)
    except ValueError as e:
        raise InvalidInput(str(e)) from None
    ids, pid = _pipeline_ids(event, kind, args)
    checked = stages.validate_pipeline(kind, args, ids)
    bucket, lake = os.environ["BUCKET"], os.environ.get("LAKE_BUCKET", "")
    if kind == "loop":
        for stage, v in checked.items():
            stages.check_locations(stage, v["params"], bucket, lake)
            _require_new_run(stage, v["run_id"])
        check_inputs("nurec", checked["nurec"]["params"])  # the NuRec step makes the scene of the AlpaSim step
        out = {"run_ids": ids, "batch": {k: v["batch"] for k, v in checked.items()}}
    else:
        jobs = checked["jobs"]
        _check_presets("transfer", jobs[0]["params"]["PRESET"])  # every job has the same presets
        for i, v in enumerate(jobs):
            try:
                stages.check_locations("transfer", v["params"], bucket, lake)
                _require_new_run("transfer", v["run_id"])
                check_inputs("transfer", v["params"])
            except InvalidInput as e:
                raise InvalidInput(f"transfer job {i}: {e}") from None
        out = {
            "jobs": [{"run_id": v["run_id"], "batch": v["batch"], "timeout_s": v["timeout_s"]} for v in jobs],
            "max_parallel": checked["max_parallel"],
        }
    if pid is not None:  # after every check: no records of runs that never start
        _register_pipeline(event, kind, args, pid, ids)
    else:
        _own_pipeline_ids(event, kind, args)
    return {**out, "derived": pid is not None}


def _run_prefix(stage: str, run_id: str) -> str:
    """runs/stage=<dir>/dt=<dt>/run_id=<run_id>/, the only folder that the run's runner writes (stacks/layout.py).
    A ULID run ID (RUN_ID_RE) always has one."""
    return stages.LAYOUT.run_prefix(stages.runs_dir(stage), run_id, "artifacts")


def _run_uri(stage: str, run_id: str) -> str:
    """The output s3://<bucket>/<run folder> (_run_prefix)."""
    return f"s3://{os.environ['BUCKET']}/{_run_prefix(stage, run_id)}"


def _require_lt(stage: str) -> str:
    """The stage's launch template ID in this deployment."""
    lt = os.environ.get(stages.lt_env(str(stage)))
    if not lt:
        raise InvalidInput(
            f"{stage}: no launch template in this deployment (set its stage in pai.toml and deploy its stack)"
        )
    return lt


def _subnets() -> list[tuple[str, str]]:
    """(subnet ID, AZ) pairs of SUBNET_IDS in AZ order, as bin/lib/launch.sh. A filter, not SubnetIds=: one missing ID
    fails the whole call. Subnets that assign public IPs or IPv6 are skipped: an existing VPC can change that later."""
    ids = [s for s in os.environ["SUBNET_IDS"].split(",") if s]
    kw: dict = {"Filters": [{"Name": "subnet-id", "Values": ids}]}
    res: list[dict] = []
    while True:
        r = client("ec2").describe_subnets(**kw)
        res += r.get("Subnets", [])
        if not r.get("NextToken"):
            break
        kw["NextToken"] = r["NextToken"]
    usable = [s for s in res if not s.get("MapPublicIpOnLaunch") and not s.get("AssignIpv6AddressOnCreation")]
    return sorted(((s["SubnetId"], s["AvailabilityZone"]) for s in usable), key=lambda x: (x[1], x[0]))


def _offerings(types: list[str]) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    kw = {"LocationType": "availability-zone", "Filters": [{"Name": "instance-type", "Values": types}]}
    while True:
        r = client("ec2").describe_instance_type_offerings(**kw)
        out |= {(o["InstanceType"], o["Location"]) for o in r.get("InstanceTypeOfferings", [])}
        if not r.get("NextToken"):
            return out
        kw["NextToken"] = r["NextToken"]


def _running_count() -> int:
    n = 0
    kw = {
        "Filters": [
            {"Name": "tag-key", "Values": [TAG_EXECUTION]},
            {"Name": "instance-state-name", "Values": list(ACTIVE)},
        ]
    }
    while True:
        r = client("ec2").describe_instances(**kw)
        n += sum(len(x.get("Instances", [])) for x in r.get("Reservations", []))
        if not r.get("NextToken"):
            return n
        kw["NextToken"] = r["NextToken"]


def _cost_tags(stage: str, run_id: str, label: str | None = None) -> list[dict[str, str]]:
    """The cost allocation tags, with the keys of bin/lib/cost-tags.sh (stacks/cost_tags.py RUNTIME_KEYS)."""
    try:
        common = json.loads(os.environ.get("COST_TAGS") or "{}")
    except ValueError:
        common = {}
    tags = {
        "Project": os.environ["PROJECT_TAG"],  # set by the stack (stacks/cost_tags.py)
        **{k: str(v) for k, v in common.items() if k in ("Application", "Environment", "CostCenter")},
        "Component": stage,
        "Stage": stages.STAGES[stage]["stage_tag"],
        "RunId": run_id,
        **({"RunLabel": label} if label else {}),
    }
    return [{"Key": k, "Value": v} for k, v in tags.items()]


def _slot_key(i: int) -> str:
    return f"{SLOT_PREFIX}{i}.json"


def _put_slot(i: int, body: dict, **cond) -> str:
    r = client("s3").put_object(
        Bucket=os.environ["BUCKET"],
        Key=_slot_key(i),
        Body=json.dumps(body).encode(),
        ContentType="application/json",
        **cond,
    )
    return str((r or {}).get("ETag", ""))


def _instance(iid: str) -> dict | None:
    """The instance, or None when it is gone (one that ended a while ago gives NotFound or no Reservations)."""
    try:
        r = client("ec2").describe_instances(InstanceIds=[iid])
    except Exception as e:
        if _err(e)[0] == "InvalidInstanceID.NotFound":
            return None
        raise
    insts = [i for x in r.get("Reservations", []) for i in x.get("Instances", [])]
    return insts[0] if insts else None


def _slot_free(body: dict) -> bool:
    """True if the slot's instance is not active, or the slot has none and is older than SLOT_STALE_S."""
    iid = body.get("instance_id")
    if not iid:
        return _now() - float(body.get("at") or 0) > SLOT_STALE_S
    inst = _instance(iid)
    return inst is None or inst["State"]["Name"] not in ACTIVE


def _acquire_slot(max_running: int, holder: dict) -> int:
    """Takes one of the MAX_RUNNING slots with a conditional write: Lambdas that start at once see the same count."""
    s3 = client("s3")
    for i in range(max_running):
        try:
            _put_slot(i, holder, IfNoneMatch="*")
            return i
        except Exception as e:
            if _err(e)[0] not in _CONFLICT:
                raise
        try:
            o = s3.get_object(Bucket=os.environ["BUCKET"], Key=_slot_key(i))
            body, etag = json.loads(o["Body"].read() or b"{}"), o.get("ETag", "")
        except ValueError:
            body, etag = {}, o.get("ETag", "")
        except Exception as e:
            # Deleted just now: the next retry can take it. Without ListBucket on the slots, S3 answers it with 403
            if _err(e)[0] in ("NoSuchKey", "404", "NotFound", *_DENIED):
                continue
            raise
        if not etag or not _slot_free(body):
            continue
        try:  # If-Match fails if another Lambda took it meanwhile
            _put_slot(i, holder, IfMatch=etag)
            return i
        except Exception as e:
            if _err(e)[0] not in _CONFLICT:
                raise
    raise TooManyRunners(f"all {max_running} runner slots are taken (GPU instances started by Step Functions)")


def _release_slot(i: int) -> None:
    try:
        client("s3").delete_object(Bucket=os.environ["BUCKET"], Key=_slot_key(i))
    except Exception as e:  # a slot that stays has no instance, so it is free after SLOT_STALE_S
        print(f"slot {i}: release failed ({_err(e)[0]})")


def launch(event: dict) -> dict:
    """The capacity fallback of step 2 of bin/run-gpu.sh: Spot, then On-Demand, over each offered type and AZ.
    It reads the HARNESS overrides again, so a version rejected meanwhile does not start."""
    stage = event.get("stage")
    params = stages.validate_params(stage, event.get("params"))
    harness = _harness(params, stage)
    run_id = _run_id(event)
    lt = _require_lt(stage)
    bucket = os.environ["BUCKET"]
    stages.check_locations(stage, params, bucket, os.environ.get("LAKE_BUCKET", ""))
    rid = stages.reservation_request(stage, "ec2", event.get("reservation"), event.get("types"))
    types = stages.instance_types(stage, params, event.get("types") or None)
    ud_guard, wait_min = stages.guard_minutes(stage, params)
    max_running = int(os.environ.get("MAX_RUNNING", "4"))
    # A fast check that also counts instances without a slot. The slots enforce the limit.
    if _running_count() >= max_running:
        raise TooManyRunners(f"{max_running} GPU instance(s) started by Step Functions are already running")
    # attempt: $.ec2Try.n, the relaunch count. RUN_ATTEMPT starts at 1.
    ud = stages.user_data(
        stage,
        bucket=bucket,
        run_id=run_id,
        params=params,
        secret_arn=os.environ.get("SECRET_ARN", ""),
        attempt=int(event.get("attempt") or 0) + 1,
        harness=harness,
    )
    execution = str(event.get("execution") or "")
    tags = _cost_tags(stage, run_id, _label(event))
    if execution:
        tags.append({"Key": TAG_EXECUTION, "Value": execution[:256]})
    tag_spec = [{"ResourceType": r, "Tags": tags} for r in ("instance", "volume")]
    holder = {"run_id": run_id, "stage": stage, "execution": execution, "at": int(_now())}
    slot = _acquire_slot(max_running, holder)
    try:
        if rid:
            r = _launch_reserved(stage, run_id, lt, rid, params, wait_min, ud, tag_spec)
        else:
            r = _launch_in_slot(stage, run_id, lt, types, ud, tag_spec, tags)
    except BaseException:
        _release_slot(slot)
        raise
    try:  # so the slot is free when the instance stops, not after SLOT_STALE_S
        _put_slot(slot, {**holder, "instance_id": r["instance_id"]})
    except Exception as e:
        print(f"slot {slot}: cannot record {r['instance_id']} ({_err(e)[0]})")
    return {
        **r,
        "slot": slot,
        "launched_at": int(_now()),
        "wait_min": wait_min,
        "ud_guard_min": ud_guard,
        "run_uri": _run_uri(stage, run_id),
    }


def _launch_in_slot(
    stage: str, run_id: str, lt: str, types: list[str], ud: str, tag_spec: list[dict], tags: list[dict]
) -> dict:
    subnets = _subnets()
    offer = _offerings(types)
    azs = sorted({az for _sn, az in subnets})
    if azs and not any((t, az) in offer for t in types for az in azs):
        # A wrong name or a type that the region lacks: waiting cannot help
        raise LaunchFailed(f"{stage}: EC2 offers none of {types} in {azs}: check the names, or take other --types")
    tried: list[str] = []
    quota: tuple[str, str] | None = None  # (code, message) of the last try over the vCPU quota
    capacity = False  # a try ran out of capacity, so waiting can help
    for market in ("spot", "on-demand"):
        for t in types:
            for sn, az in subnets:
                if (t, az) not in offer:
                    continue
                if _deadline is not None and _clock() > _deadline - SWEEP_MARGIN_S:
                    _sweep_end(stage, types, subnets, tried, quota, capacity, "before the Lambda's time limit")
                kw = dict(
                    LaunchTemplate={"LaunchTemplateId": lt, "Version": "$Latest"},
                    InstanceType=t,
                    SubnetId=sn,
                    MinCount=1,
                    MaxCount=1,
                    UserData=ud,
                    TagSpecifications=list(tag_spec),
                )
                if market == "spot":
                    kw["InstanceMarketOptions"] = {
                        "MarketType": "spot",
                        "SpotOptions": {"SpotInstanceType": "one-time", "InstanceInterruptionBehavior": "terminate"},
                    }
                    # only here: On-Demand has no Spot request, and this tag spec would fail
                    kw["TagSpecifications"].append({"ResourceType": "spot-instances-request", "Tags": tags})
                try:
                    r = client("ec2").run_instances(**kw)
                except Exception as e:  # a botocore ClientError, or the tests' fake
                    code, msg = _err(e)
                    tried.append(f"{t}/{az}/{market}:{code}")
                    print(f"try {t} {az} {market} -> {code}")
                    if code == THROTTLE_CODE:
                        raise Ec2Throttled(f"{code}: {msg}") from None
                    if code == QUOTA_CODE:
                        # The quota is for the whole region: another AZ cannot help, a smaller type can
                        quota = (code, msg)
                        break
                    if not _is_capacity(code):
                        raise LaunchFailed(f"{code}: {msg}") from None
                    capacity = True
                    continue
                inst = r["Instances"][0]
                print(f"launched {inst['InstanceId']} ({t}, {az}, {market}) run_id={run_id}")
                return {"instance_id": inst["InstanceId"], "instance_type": t, "az": az, "market": market}
    _sweep_end(stage, types, subnets, tried, quota, capacity)


def _reservation(rid: str) -> dict:
    """The capacity reservation rid. InvalidInput when it cannot be read here."""
    try:
        r = client("ec2").describe_capacity_reservations(CapacityReservationIds=[rid])
    except Exception as e:  # InvalidCapacityReservationId.NotFound and others
        code, msg = _err(e)
        if code == THROTTLE_CODE:
            raise Ec2Throttled(f"{code}: {msg}") from None
        raise InvalidInput(f"reservation {rid}: {code}: {msg}. {stages.RESERVATION_OUTSIDE}") from None
    items = r.get("CapacityReservations") or []
    if not items:
        raise InvalidInput(f"reservation {rid}: not found. {stages.RESERVATION_OUTSIDE}")
    return items[0]


def _launch_reserved(
    stage: str, run_id: str, lt: str, rid: str, params: dict, wait_min: int, ud: str, tag_spec: list[dict]
) -> dict:
    """One RunInstances into the capacity reservation rid, with the type, AZ and market of stages.reservation_launch.
    Any failure is LaunchFailed, with no wait for capacity: the operator decides (RESERVATION_OUTSIDE)."""
    subnets = _subnets()
    try:
        azs = [az for _sn, az in subnets]
        plan = stages.reservation_launch(stage, params, _reservation(rid), azs, wait_min, os.environ["PROJECT_TAG"])
    except InvalidInput as e:
        raise LaunchFailed(str(e)) from None
    for w in plan["warnings"]:
        print(f"WARNING: {w}")
    t, az, market = plan["type"], plan["az"], plan["market"]
    sn = next(sn for sn, a in subnets if a == az)
    kw = dict(
        LaunchTemplate={"LaunchTemplateId": lt, "Version": "$Latest"},
        InstanceType=t,
        SubnetId=sn,
        MinCount=1,
        MaxCount=1,
        UserData=ud,
        TagSpecifications=list(tag_spec),
        CapacityReservationSpecification={"CapacityReservationTarget": {"CapacityReservationId": rid}},
    )
    if market == "capacity-block":  # EC2 refuses a Capacity Block launch without it
        kw["InstanceMarketOptions"] = {"MarketType": "capacity-block"}
    try:
        r = client("ec2").run_instances(**kw)
    except Exception as e:
        code, msg = _err(e)
        print(f"try {t} {az} {market} {rid} -> {code}")
        if code == THROTTLE_CODE:
            raise Ec2Throttled(f"{code}: {msg}") from None
        raise LaunchFailed(f"{stage}: reservation {rid}: {code}: {msg}. {stages.RESERVATION_OUTSIDE}") from None
    inst = r["Instances"][0]
    print(f"launched {inst['InstanceId']} ({t}, {az}, {market}, {rid}) run_id={run_id}")
    return {"instance_id": inst["InstanceId"], "instance_type": t, "az": az, "market": market}


def _sweep_end(stage, types, subnets, tried, quota, capacity, stopped: str = "") -> None:
    """Raises LaunchFailed when only the quota stopped the tries (waiting cannot help), else GpuCapacityExhausted."""
    if quota and not capacity:
        raise LaunchFailed(f"{quota[0]}: {quota[1]} ({QUOTA_HINT})")
    when = f", stopped {stopped}" if stopped else ""
    raise GpuCapacityExhausted(
        f"{stage}: no capacity for {types} in {[a for _s, a in subnets]} (tried {len(tried)}{when}: "
        f"{', '.join(tried[-6:])})"
    )


# S3 answers a missing key with 403 when ListBucket has a prefix condition (NoSuchKey only without one).
_DENIED = ("403", "AccessDenied", "Forbidden")


def _listed(key: str) -> bool:
    """True if the key itself is listed (it comes first under its own prefix)."""
    r = client("s3").list_objects_v2(Bucket=os.environ["BUCKET"], Prefix=key, MaxKeys=1)
    return any(o.get("Key") == key for o in r.get("Contents", []))


def _fresh_object(key: str, since: float) -> dict | None:
    """The object written at or after since, else None. A 403 is missing only when the key is not listed: an
    unreadable object read as missing would fail a good run."""
    try:
        o = client("s3").get_object(Bucket=os.environ["BUCKET"], Key=key)
    except Exception as e:
        code = _err(e)[0]
        if code in ("NoSuchKey", "404", "NotFound") or (code in _DENIED and not _listed(key)):
            return None
        raise
    lm = o.get("LastModified")
    if isinstance(lm, dt.datetime) and lm.timestamp() < since - stages.CLOCK_SKEW_S:
        return None
    return o


def _parse_manifest(o: dict, key: str) -> dict:
    """run.json's body. StateUnreadable if it is no JSON object: the log's SUCCESS line does not then count."""
    try:
        m = json.loads(o["Body"].read())
    except ValueError:
        m = None
    if not isinstance(m, dict):
        raise StateUnreadable(f"s3://{os.environ['BUCKET']}/{key} is not a JSON object")
    return m


def _manifest(stage: str, run_id: str, since: float) -> dict | None:
    """The run.json written after since (not one of an earlier attempt), or None."""
    key = _run_prefix(stage, run_id) + "run.json"
    o = _fresh_object(key, since)
    return None if o is None else _parse_manifest(o, key)


def _runner_reason(m: dict) -> str:
    """Status, exit code and failure.phase of a failed run.json. It is the Step Functions cause, so it is short and
    has no control characters."""
    why = str(m.get("status"))[:40]
    if isinstance(m.get("exit_code"), int):
        why += f" (exit {m['exit_code']})"
    failure = m.get("failure") if isinstance(m.get("failure"), dict) else {}
    if isinstance(failure.get("phase"), str) and failure["phase"]:
        why += ": " + failure["phase"][:200]
    return stages._CTRL.sub(" ", why)


def _log_says_success(stage: str, run_id: str, since: float) -> bool:
    """The fallback without run.json: the runner log written after since has PHASE … SUCCESS."""
    d = stages.runs_dir(stage)  # transfer-mv: transfer.log of its transfer folder
    o = _fresh_object(f"{_run_prefix(stage, run_id)}{d}.log", since)
    return bool(o and SUCCESS_LINE.search(o["Body"].read().decode("utf-8", "replace")))


def _summary(stage: str, run_id: str, status: str, reason: str = "", m: dict | None = None) -> dict:
    out = {"done": True, "status": status, "reason": reason, "run_uri": _run_uri(stage, run_id)}
    if m:
        out["manifest"] = {k: m.get(k) for k in ("stage", "run_id", "status", "exit_code", "finished_at") if k in m}
    return out


def poll(event: dict) -> dict:
    """After wait_min (the billing guard and more, stages.guard_minutes) it terminates the instance. SPOT_INTERRUPTED
    and LAUNCH_LOST make the state machine launch again."""
    stage, run_id = event["stage"], _run_id(event)
    iid = event["instance_id"]
    launched = float(event["launched_at"])
    state, reason_code, reason = "terminated", "", ""
    inst = _instance(iid)
    if inst is not None:
        state = inst["State"]["Name"]
        reason_code = (inst.get("StateReason") or {}).get("Code", "")
        reason = (inst.get("StateReason") or {}).get("Message", "")
    if state in ACTIVE:
        if _now() - launched > int(event["wait_min"]) * 60:
            client("ec2").terminate_instances(InstanceIds=[iid])
            return _summary(
                stage, run_id, "TIMED_OUT", f"{iid} still {state} after {event['wait_min']} min; terminated"
            )
        return {"done": False, "state": state}
    m = _manifest(stage, run_id, launched)
    if m is not None:
        run_status = str(m.get("status") or "")
    else:
        run_status = "SUCCEEDED" if _log_says_success(stage, run_id, launched) else None
    if run_status == "SUCCEEDED":
        return _summary(
            stage, run_id, "SUCCEEDED", "" if m else "run.json missing; the runner log ends with PHASE … SUCCESS", m=m
        )
    # The relaunch rule of bin/run-gpu.sh (stages.relaunch_status)
    relaunch = stages.relaunch_status(reason_code, run_status)
    if relaunch == "SPOT_INTERRUPTED":
        return _summary(stage, run_id, relaunch, reason)
    if relaunch == "LAUNCH_LOST":
        return _summary(stage, run_id, relaunch, f"{iid} ended by EC2 before the runner wrote run.json ({reason})")
    return _summary(stage, run_id, "FAILED", f"no run.json ({state}: {reason})" if m is None else _runner_reason(m), m)


def _cancel_marker(run_id: str, why: str) -> None:
    client("s3").put_object(
        Bucket=os.environ["BUCKET"],
        Key=f"state/hyperpod/cancel/{run_id}.json",
        Body=json.dumps({"run_id": run_id, "reason": why}).encode(),
        ContentType="application/json",
    )


# The markers that a HyperPod request did not run (only those written after the submit count)
HYPERPOD_FAIL_MARKERS = (
    ("state/hyperpod/rejected/", "request rejected by sfn_inbox.sh"),
    ("state/hyperpod/failed/", "SLURM job ended before run_alpagym.sh wrote run.json"),
)
# The job records of sfn_inbox.sh. SLURM_FINAL equals that of scripts/run_catalog.py (tests compare them).
HYPERPOD_JOBS = "state/hyperpod/jobs/"
SLURM_FINAL = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "PREEMPTED", "OUT_OF_MEMORY", "BOOT_FAIL")


def _job_state(run_id: str, since: float) -> tuple:
    """(final state or None, SLURM job ID) of the job record written after since."""
    o = _fresh_object(f"{HYPERPOD_JOBS}{run_id}.json", since)
    try:
        rec = json.loads(o["Body"].read()) if o is not None else None
    except ValueError:
        rec = None
    if not isinstance(rec, dict) or rec.get("run_id") != run_id:
        return None, None
    # Code on the cluster can write the record
    job = stages._CTRL.sub(" ", str(rec.get("slurm_job_id") or "-"))[:40]
    return (rec["state"] if rec.get("state") in SLURM_FINAL else None), job


def _run_result(stage: str, run_id: str, m: dict) -> dict:
    if m.get("status") == "SUCCEEDED":
        return _summary(stage, run_id, "SUCCEEDED", "SUCCEEDED", m)
    return _summary(stage, run_id, "FAILED", _runner_reason(m), m)


def poll_run(event: dict) -> dict:
    """HyperPod: completion from run.json. After the limit, it puts a cancel marker: TIMED_OUT."""
    stage, run_id = event["stage"], _run_id(event)
    since = float(event["submitted_at"])
    m = _manifest(stage, run_id, since)
    if m is not None:
        return _run_result(stage, run_id, m)
    # A rejection or an early end fails at once, not at the limit.
    for prefix, why in HYPERPOD_FAIL_MARKERS:
        o = _fresh_object(f"{prefix}{run_id}.json", since)
        if o is not None:
            detail = ""
            try:
                # Code on the cluster can write it, and the cause shows in a terminal
                detail = stages._CTRL.sub(" ", str(json.loads(o["Body"].read()).get("reason") or "")[:200])
            except (ValueError, KeyError, AttributeError):
                pass
            return _summary(
                stage, run_id, "FAILED", f"{why}: {prefix}{run_id}.json" + (f" ({detail})" if detail else "")
            )
    state, job = _job_state(run_id, since)
    if state:
        # The runner writes run.json before its job ends: read it once more
        m = _manifest(stage, run_id, since)
        return (
            _run_result(stage, run_id, m)
            if m is not None
            else _summary(
                stage,
                run_id,
                "FAILED",
                f"SLURM job {job} ended {state} without run.json ({HYPERPOD_JOBS}{run_id}.json)",
            )
        )
    if _now() - since > int(event["wait_min"]) * 60:
        _cancel_marker(run_id, "timeout")
        return _summary(stage, run_id, "TIMED_OUT", f"no run.json after {event['wait_min']} min; cancel requested")
    return {"done": False}


def _epoch(value) -> float | None:
    """Epoch seconds of a number or a zoned ISO 8601 time ($$.Execution.StartTime), else None."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    try:
        t = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t.timestamp() if t.tzinfo else None


def _run_objects(prefix: str) -> list[tuple[str, float]]:
    """(key below prefix, LastModified epoch s) of each key. 0 without LastModified: outside the window."""
    out: list[tuple[str, float]] = []
    kw = {"Bucket": os.environ["BUCKET"], "Prefix": prefix}
    while True:
        r = client("s3").list_objects_v2(**kw)
        for o in r.get("Contents", []):
            lm = o.get("LastModified")
            out.append((o["Key"][len(prefix) :], lm.timestamp() if isinstance(lm, dt.datetime) else 0.0))
        if not r.get("NextContinuationToken"):
            return out
        kw["ContinuationToken"] = r["NextContinuationToken"]


def check_outputs(event: dict) -> dict:
    """Once after a success, on every backend: the declared outputs are in this attempt's window, and no key outside
    it. The window is run.json's started to its upload, else since (the attempt's start) to now."""
    stage, run_id = event.get("stage"), _run_id(event)
    if stage not in stages.STAGES:
        raise InvalidInput(f"unknown stage {stage!r}")
    since = _epoch(event.get("since"))
    if since is None:
        raise InvalidInput(f"since {event.get('since')!r}: expected epoch seconds or an ISO 8601 time with its zone")
    prefix = _run_prefix(stage, run_id)
    started, written = since, _now()
    o = _fresh_object(prefix + "run.json", since)
    if o is not None:
        m = _parse_manifest(o, prefix + "run.json")
        if m.get("status") != "SUCCEEDED":
            raise RunnerFailed(f"{stage}: {_runner_reason(m)}")
        started = _epoch(m.get("started")) or since
        if isinstance(o.get("LastModified"), dt.datetime):
            written = o["LastModified"].timestamp()
    params = event.get("params") if isinstance(event.get("params"), dict) else {}
    errors = stages.output_errors(stage, params, _run_objects(prefix), started, written)
    if errors:
        raise OutputsMissing(f"{stage}: s3://{os.environ['BUCKET']}/{prefix}: " + "; ".join(errors))
    return {"run_uri": _run_uri(stage, run_id)}


# Pipeline machine name -> kind of scripts/run_catalog.py
PIPELINE_MACHINES = {
    "pai-auto-loop": "loop",
    "pai-auto-transfer": "transfer",
    "pai-auto-improve-loop": "improve-loop",
    "pai-auto-alpasim-library": stages.LIBRARY_KIND,
}
# Pipelines whose children are stage executions: the child's Validate checks the pipeline record
STAGE_CHILD_KINDS = ("improve-loop", stages.LIBRARY_KIND)
STAGE_MACHINE = "pai-auto-stage-"


def _execution_runs(d: dict, arn: str) -> list:
    """The runs that an execution was to start, for run_catalog.cancel_unstarted: the stage run that Validate used, or
    the pipeline's steps. [] for an input that cannot be read."""
    rc, parts = catalog(), arn.split(":")
    machine, name = (parts[6] if len(parts) == 8 else ""), str(d.get("name") or parts[-1])
    try:
        inp, start = json.loads(d.get("input") or "{}"), int(d["startDate"])
        if not isinstance(inp, dict):
            return []
        if machine in PIPELINE_MACHINES:
            return rc.pipeline_runs(*rc.execution_children(PIPELINE_MACHINES[machine], name, arn, start, inp))
        stage = machine[len(STAGE_MACHINE) :]
        if not machine.startswith(STAGE_MACHINE) or stage not in stages.STAGES:
            return []
        rid = rc.stage_run_id(inp.get("run_id", name), name, arn, start, stage)
        return [{"stage": stages.runs_dir(stage), "run_id": rid, "job": stage}]
    except (ValueError, TypeError, KeyError):
        return []


def cleanup(event: dict) -> dict:
    """A stage or pipeline execution ended ABORTED, TIMED_OUT or FAILED: it terminates its instances, cancels its
    HyperPod job and moves its unclaimed runs to cancelled (an improve loop allocates all 4 children at its start)."""
    d = event.get("detail") or {}
    arn = d.get("executionArn") or ""
    if not arn:
        return {"terminated": []}
    ec2 = client("ec2")
    r = ec2.describe_instances(
        Filters=[
            {"Name": f"tag:{TAG_EXECUTION}", "Values": [arn[:256]]},
            {"Name": "instance-state-name", "Values": list(ACTIVE)},
        ]
    )
    ids = [i["InstanceId"] for x in r.get("Reservations", []) for i in x.get("Instances", [])]
    if ids:
        ec2.terminate_instances(InstanceIds=ids)
        print(f"{d.get('status')} {arn}: terminated {ids}")
    runs, cancelled = _execution_runs(d, arn), ""
    if os.environ.get("HYPERPOD") == "1" and ":pai-auto-stage-alpagym:" in arn and runs:
        cancelled = runs[0]["run_id"]
        _cancel_marker(cancelled, str(d.get("status")))
    store = _catalog_store() if runs else None
    status = stages._CTRL.sub(" ", str(d.get("status") or ""))[:20]
    closed = (
        catalog().cancel_unstarted(
            store, runs, reason=f"never started: execution {arn.rsplit(':', 1)[-1]} ended {status}"
        )
        if store
        else []
    )
    if closed:
        print(f"{status} {arn}: cancelled the runs that never started {closed}")
    return {"terminated": ids, "hyperpod_cancelled": cancelled, "runs_cancelled": closed}


# HeadObject codes of a missing key, 403 too (_DENIED)
_MISSING = ("404", "NoSuchKey", "NotFound", "403", "AccessDenied", "Forbidden")


def _preset_file_keys(stage: str, run_id: str, files: dict[str, str]) -> dict[str, str]:
    """{name: key} of the run's preset files, which the launcher puts before the start (scripts/run_transfer.sh)."""
    return {n: f"{_run_prefix(stage, run_id)}presets/{n}.json" for n in files}


def _check_presets(stage: str, presets: str, files: dict[str, str] | None = None, run_id: str = "") -> None:
    """Each preset is deployed (PRESET_DIRS) or one of files, PRESET_FILES ({name: sha256}) in the run's folder.
    A file must not take a deployed name and must keep its size limit and sha256: the GPU role can write there too."""
    where, missing, files = stages.PRESET_DIRS[stage], [], files or {}
    bucket = os.environ["BUCKET"]
    for p in presets.split(","):
        try:
            client("s3").head_object(Bucket=bucket, Key=f"{where}{p}.json")
        except Exception as e:
            if _err(e)[0] not in _MISSING:
                raise
            if p not in files:
                missing.append(p)
            continue
        if p in files:
            raise InvalidInput(
                f"{stage}: preset file {p}.json has the name of the deployed preset s3://{bucket}/{where}{p}.json "
                "(rename the file)"
            )
    if missing:
        raise InvalidInput(
            f"{stage}: unknown PRESET {missing} (not in s3://{bucket}/{where}; "
            f"see {where} or redeploy PhysicalAiAutoBase)"
        )
    for name, key in _preset_file_keys(stage, run_id, files).items():
        o = _fresh_object(key, 0)
        body = None if o is None else o["Body"].read(stages.PRESET_FILE_MAX_BYTES + 1)
        if body is None:
            raise InvalidInput(
                f"{stage}: preset file {name}: no s3://{bucket}/{key} (`launch transfer --preset-file` puts it there "
                "before the start)"
            )
        if len(body) > stages.PRESET_FILE_MAX_BYTES:
            raise InvalidInput(f"{stage}: preset file {name}: larger than {stages.PRESET_FILE_MAX_BYTES} bytes")
        if hashlib.sha256(body).hexdigest() != files[name]:
            raise InvalidInput(
                f"{stage}: preset file {name}: s3://{bucket}/{key} is not the file of this launch (its sha256 is not "
                "the one of PRESET_FILES)"
            )


# The Lambda's S3 reads cover only these prefixes (inputs, no secrets), and on maps/ only the map.xodr files
# (base_stack.SCENE_MAPS_READ).
INPUT_PREFIXES = ("clips/", "datasets/", "ncore/", "runs/", "maps/", "models/alpasim/")
AUTOLABEL_CHECKPOINT = "datasets/autolabel/model/centerpoint_v3.pth"  # the default of run-gpu.sh, run_autolabel*.sh


def _key(uri: str) -> str | None:
    """The key of an artifacts bucket URI under INPUT_PREFIXES, else None (not checked)."""
    head = f"s3://{os.environ['BUCKET']}/"
    if not uri.startswith(head):
        return None
    k = uri[len(head) :]
    return k if k.startswith(INPUT_PREFIXES) else None


def _exists(key: str) -> bool:
    try:
        client("s3").head_object(Bucket=os.environ["BUCKET"], Key=key)
        return True
    except Exception as e:
        if _err(e)[0] in _MISSING:
            return False
        raise


def _size(key: str) -> int | str | None:
    """ContentLength, None if missing, "unknown" without one (the size rule then stops the run)."""
    try:
        head = client("s3").head_object(Bucket=os.environ["BUCKET"], Key=key)
    except Exception as e:
        if _err(e)[0] in _MISSING:
            return None
        raise
    return (head or {}).get("ContentLength", "unknown")


def _nonempty(prefix: str) -> bool:
    r = client("s3").list_objects_v2(Bucket=os.environ["BUCKET"], Prefix=prefix, MaxKeys=1)
    return int(r.get("KeyCount") or 0) > 0


def checksum_differs(head: dict, pin: str) -> bool:
    """True if HeadObject's full-object SHA256 differs from the pin. False without one or with a composite one: the
    GPU's sha256sum then decides (as scripts/driver_plugin.py s3_checksum)."""
    value, ctype = str(head.get("ChecksumSHA256") or ""), str(head.get("ChecksumType") or "")
    if not value or "-" in value or ctype.upper() == "COMPOSITE":
        return False
    try:
        raw = base64.b64decode(value, validate=True)
    except ValueError:
        return False
    return len(raw) == 32 and raw.hex() != pin


def _differs(stage: str, key: str) -> InvalidInput:
    """The refusal when the deployed runner files (PhysicalAiAutoBase) lack what this launch needs."""
    return InvalidInput(
        f"{stage}: s3://{os.environ['BUCKET']}/{key} differs from this checkout: deploy PhysicalAiAutoBase"
    )


def _check_plugin(params: dict[str, str], missing: list[str]) -> None:
    """The AlpaSim custom driver: a runner with plugins, and the wheel, weights and data at their pinned sha256."""
    bucket = os.environ["BUCKET"]
    for key in stages.PLUGIN_RUNNER_SCRIPTS:
        try:
            client("s3").head_object(Bucket=bucket, Key=key)
        except Exception as e:
            if _err(e)[0] not in _MISSING:
                raise
            raise _differs("alpasim", key) from None
    whl = params["DRIVER_PLUGIN"]
    objects = [(whl, params.get("DRIVER_PLUGIN_SHA256", ""))]
    if params.get("DRIVER_PLUGIN_REQUIREMENTS_SHA256"):
        objects.append((whl[: -len(".whl")] + ".requirements.txt", params["DRIVER_PLUGIN_REQUIREMENTS_SHA256"]))
    for name in ("DRIVER_WEIGHTS", "DRIVER_DATA"):
        w = params.get(name, "")
        if w and not w.endswith("/"):
            objects.append((w, params.get(f"{name}_SHA256", "")))
        elif w:
            k = _key(w)
            if k and not _nonempty(k):
                missing.append(f"{w} (empty or not found)")
    for uri, pin in objects:
        k = _key(uri)
        if not k:
            continue
        try:
            head = client("s3").head_object(Bucket=bucket, Key=k, ChecksumMode="ENABLED")
        except Exception as e:
            if _err(e)[0] not in _MISSING:
                raise
            missing.append(f"{uri} (upload it first: docs/nurec-alpasim-extras.md §6)")
            continue
        if pin and checksum_differs(head or {}, pin):
            raise InvalidInput(
                f"alpasim: the S3 SHA256 checksum of {uri} differs from the pinned sha256 {pin} "
                "(wrong pin, or the object was replaced)"
            )


def _other_run(stage_dir: str, run: str) -> str:
    """The folder of a run that the params name, empty or not, so the check that follows names what is missing."""
    try:
        return stages.LAYOUT.run_prefix(stage_dir, run, "artifacts")
    except ValueError as e:
        raise InvalidInput(str(e)) from None


def _run_file(stage_dir: str, run: str, name: str) -> dict | None:
    """<run folder><name> of another run, or None (_fresh_object)."""
    return _fresh_object(_other_run(stage_dir, run) + name, 0)


def _scene_under(folder: str) -> bool:
    """True if <folder>output/ has the last.usdz that AlpaSim and AlpaGym read (as run-gpu.sh)."""
    kw = {"Bucket": os.environ["BUCKET"], "Prefix": folder + "output/"}
    while True:
        r = client("s3").list_objects_v2(**kw)
        if any(re.search(r"(artifacts|usd-out)/last\.usdz$", o.get("Key", "")) for o in r.get("Contents", [])):
            return True
        if not r.get("NextContinuationToken"):
            return False
        kw["ContinuationToken"] = r["NextContinuationToken"]


def _nurec_scene(run: str) -> bool:
    """True if the folder of the nurec run has the scene under output/."""
    return _scene_under(_other_run("nurec", run))


def _json_object(key: str):
    """An object's JSON, or None when it is missing or not JSON."""
    o = _fresh_object(key, 0)
    try:
        return json.loads(o["Body"].read()) if o else None
    except ValueError:
        return None


def _cosmos3_run(run_id: str):
    """The run.json of a cosmos3 run, or None."""
    return _json_object(_other_run("cosmos3", run_id) + "run.json")


def check_inputs(stage: str, params: dict[str, str]) -> None:
    """The existence checks of bin/run-gpu.sh, so a bad input stops before a GPU starts. The runners check the
    content of OPENSCENARIO and REWARD_FILE. The Lambda cannot read the clips in the data lake."""
    if not _exists(stages.PINS_ENV_SCRIPT):
        raise InvalidInput(
            f"{stage}: no {stages.PINS_ENV_SCRIPT} in s3://{os.environ['BUCKET']} (deploy PhysicalAiAutoBase): "
            "the runners read their pins from it"
        )
    missing: list[str] = []
    for c in params.get("CLIPS", "").split():
        k = _key(c)
        if k and not _exists(k):
            missing.append(c)
    for v in (
        params.get("DATASET_S3"),
        params.get("POINTS_S3"),
        params.get("NCORE_S3"),
        params.get("MV_CONTROL_S3"),
        params.get("CAPTIONS_S3"),
        params.get("DRIVER_CKPT_S3"),
    ):
        k = _key(v or "")
        if k and not _nonempty(k.rstrip("/") + "/"):
            missing.append(f"{v} (empty or not found)")
    if stage == "autolabel-train" and params.get("DATASET_S3"):
        # The layout of prepare_training_data.py
        k = _key(params["DATASET_S3"])
        for sub in ("train", "eval"):
            if k and not _nonempty(f"{k.rstrip('/')}/{sub}/"):
                missing.append(f"{params['DATASET_S3'].rstrip('/')}/{sub}/ (needs <seq>/ sub-directories)")
    if stage == "autolabel-train" and params.get("LABELS_S3"):
        if not _exists(stages.REVIEWED_LABELS_RUNNER_SCRIPT):
            raise _differs(stage, stages.REVIEWED_LABELS_RUNNER_SCRIPT)
        k = _key(params["LABELS_S3"])
        if k and not _exists(f"{k.rstrip('/')}/labels.json"):
            missing.append(
                f"{params['LABELS_S3'].rstrip('/')}/labels.json (pai-fiftyone labels-export, then copy the "
                "set to datasets/labels/)"
            )
    if stage in ("autolabel", "autolabel-train"):
        ckpt = params.get("CHECKPOINT_S3") or f"s3://{os.environ['BUCKET']}/{AUTOLABEL_CHECKPOINT}"
        for v in (ckpt, params.get("MODEL_CONFIG_S3")):
            k = _key(v or "")
            if k and not _exists(k):
                missing.append(f"{v} (no weights are shipped: upload your CenterPoint checkpoint)")
        k = _key(ckpt)
        if (
            k
            and not params.get("CHECKPOINT_SHA256")
            and params.get("ALLOW_UNPINNED") != "1"
            and not _exists(k + ".sha256")
        ):
            missing.append(f"{ckpt}.sha256 (checkpoint not pinned: set CHECKPOINT_SHA256 or ALLOW_UNPINNED=1)")
    if stage == "nurec" and params.get("AUTOLABEL_RUN") and not _exists(stages.NUREC_TRACKS_RUNNER_SCRIPT):
        raise _differs(stage, stages.NUREC_TRACKS_RUNNER_SCRIPT)
    if stage == "nurec" and params.get("NUREC_RUN") and not _exists(stages.NUREC_HARVEST_RUNNER_SCRIPT):
        raise _differs(stage, stages.NUREC_HARVEST_RUNNER_SCRIPT)
    if stage in stages.AUTOLABEL_RUN_FILES and params.get("AUTOLABEL_RUN"):
        # the autolabel run must be finished, as run-gpu.sh checks
        folder = _other_run("autolabel", params["AUTOLABEL_RUN"])
        for f in stages.AUTOLABEL_RUN_FILES[stage]:
            k = folder + f
            if not _exists(k):
                missing.append(f"s3://{os.environ['BUCKET']}/{k} (AUTOLABEL_RUN must be a finished autolabel run)")
    for v in (params.get("SCENE_USDZ"), params.get("SCENE_MAP"), params.get("RIG_JSON"), params.get("OPENSCENARIO")):
        k = _key(v or "")
        if k and not _exists(k):
            missing.append(v)
    # Only marker files here (run-gpu.sh compares whole runners), and a 403 counts as missing: a runner without its
    # marker would ignore the parameter, or refuse it after the GPU starts
    if params.get("SCENE_MAP") and not _exists(stages.SCENE_MAP_RUNNER_SCRIPT):
        raise _differs(stage, stages.SCENE_MAP_RUNNER_SCRIPT)
    if params.get("EGO", "closed") != "closed" and not _exists(stages.LOG_REPLAY_RUNNER_SCRIPT):
        raise _differs(stage, stages.LOG_REPLAY_RUNNER_SCRIPT)
    if (
        params.get("EGO") == "logged"
        and params.get("DRIVER", "vavam") in stages.LOGGED_HISTORY_DRIVERS
        and not _exists(stages.LOGGED_HISTORY_RUNNER_SCRIPT)
    ):
        raise _differs(stage, stages.LOGGED_HISTORY_RUNNER_SCRIPT)
    renderer = params.get("RENDERER", "nurec")
    if renderer != "nurec" and not _exists(stages.RENDERER_RUNNER_SCRIPTS[renderer]):
        raise _differs(stage, stages.RENDERER_RUNNER_SCRIPTS[renderer])
    own = stages.own_scene(params) or params.get("DRIVER_PLUGIN")
    if renderer == "omnidreams" and own and not _exists(stages.OMNIDREAMS_SCENE_RUNNER_SCRIPT):
        raise _differs(stage, stages.OMNIDREAMS_SCENE_RUNNER_SCRIPT)
    if renderer == "sim-auto" and own and not _exists(stages.OMNIDREAMS_SCENE_RUNNER_SCRIPT):  # OmniDreams' converter
        raise _differs(stage, stages.OMNIDREAMS_SCENE_RUNNER_SCRIPT)
    if params.get("OPENSCENARIO") and not _exists(stages.OPENSCENARIO_RUNNER_SCRIPT):
        raise _differs(stage, stages.OPENSCENARIO_RUNNER_SCRIPT)
    if params.get("SCENE_UUID") and not _exists(stages.SCENE_UUID_RUNNER_SCRIPT):
        raise _differs(stage, stages.SCENE_UUID_RUNNER_SCRIPT)
    # TRANSFER_AUTO_RUN, as bin/run-gpu.sh: the route b converter's files, its three runs and their files
    if stage == "alpasim" and params.get("TRANSFER_AUTO_RUN"):
        for key in stages.ROUTE_B_SCENE_RUNNER_SCRIPTS:
            if not _exists(key):
                raise _differs(stage, key)
        run = params["TRANSFER_AUTO_RUN"]
        auto = _cosmos3_run(run)
        p = auto.get("params") if isinstance(auto, dict) else None
        wsm_run = p.get("wsm_run") if isinstance(p, dict) else None
        ok = isinstance(wsm_run, str) and stages.RUN_ID_RE.fullmatch(wsm_run)
        errors = stages.transfer_auto_run_errors(auto, _cosmos3_run(wsm_run) if ok else None)
        if errors:
            raise InvalidInput("alpasim: TRANSFER_AUTO_RUN: " + "; ".join(errors))
        for family, run_id, name in stages.transfer_auto_run_files(run, auto):
            k = _other_run(family, run_id) + name
            if not _exists(k):
                missing.append(
                    f"s3://{os.environ['BUCKET']}/{k} (TRANSFER_AUTO_RUN: a file of route b that the scene needs)"
                )
    # cosmos3-auto reads a cosmos3-wsm run's control videos, so it needs that step's pins too
    if stage in ("cosmos3-wsm", "cosmos3-auto") and not _exists(stages.COSMOS3_WSM_RUNNER_SCRIPT):
        raise InvalidInput(
            f"{stage}: s3://{os.environ['BUCKET']}/{stages.COSMOS3_WSM_RUNNER_SCRIPT} is missing: the "
            "renderer's hash-locked environment comes from the pin step (docs/design/cosmos3.md D10); "
            "without it the runner would stop right after the launch"
        )
    if stage in ("cosmos3", "cosmos3-auto", "cosmos3-caption", "cosmos3-transfer") and not _exists(
        stages.COSMOS3_INTERFACE_SCRIPT
    ):
        raise InvalidInput(
            f"{stage}: s3://{os.environ['BUCKET']}/{stages.COSMOS3_INTERFACE_SCRIPT} is missing: the "
            "framework's CLI flags come from the pin step (docs/design/cosmos3.md D10); without it the "
            "runner would stop right after the launch"
        )
    if stage == "cosmos3-caption" and not _exists(f"{params['CLIPS_PREFIX']}/clips.json"):
        missing.append(
            f"s3://{os.environ['BUCKET']}/{params['CLIPS_PREFIX']}/clips.json (Stage 3a's clips: "
            "`data sync-clips --drive` or [storage.replica] enabled = true)"
        )
    if stage == "alpamayo-export" and not _exists(stages.ALPAMAYO_EXPORT_RUNNER_SCRIPT):
        raise InvalidInput(
            f"{stage}: s3://{os.environ['BUCKET']}/{stages.ALPAMAYO_EXPORT_RUNNER_SCRIPT} is missing: the "
            "exporter's hash-locked environment comes from the pin step (docs/design/alpamayo-export.md "
            "D10); without it the runner would stop right after the launch"
        )
    # Without the engines, runtime/ and the plugin, the runner would end without engines/sm120/ after the GPU hours
    # (docs/design/alpamayo-export.md D5, D7)
    if stage == "alpamayo-export" and not _exists(stages.ALPAMAYO_EXPORT_NATIVE_SCRIPT):
        raise _differs(stage, stages.ALPAMAYO_EXPORT_NATIVE_SCRIPT)
    # rollout-judge: the deployed judge and the source run's run.json (ReadRunManifests)
    if stage == "rollout-judge" and not _exists(stages.ROLLOUT_JUDGE_RUNNER_SCRIPT):
        raise _differs(stage, stages.ROLLOUT_JUDGE_RUNNER_SCRIPT)
    if stage == "rollout-judge":
        src_stage, _, src_id = params["SOURCE_RUN"].partition("/")
        src = stages.LAYOUT.run_prefix(src_stage, src_id, "artifacts") + "run.json"
        if not _exists(src):
            missing.append(f"s3://{os.environ['BUCKET']}/{src} (SOURCE_RUN: a run that has ended)")
    if stage == "nurec-render" and not _exists(stages.NUREC_RENDER_RUNNER_SCRIPT):
        raise _differs(stage, stages.NUREC_RENDER_RUNNER_SCRIPT)
    if stage == "nurec-serve" and not _exists(stages.NUREC_SERVE_RUNNER_SCRIPT):
        raise _differs(stage, stages.NUREC_SERVE_RUNNER_SCRIPT)
    k = _key(params.get("ALPAMAYO_CHECKPOINT", ""))
    if k and not _exists(k + "config.json"):
        missing.append(f"{params['ALPAMAYO_CHECKPOINT']}config.json (a fine-tune in R1's Hugging Face layout)")
    wsm = stages.wsm_control_run(params.get("MV_CONTROL_S3", ""), os.environ["BUCKET"])
    if stage == "transfer-mv" and wsm:
        errors = stages.wsm_control_errors(params, _cosmos3_run(wsm))
        if errors:
            raise InvalidInput("transfer-mv: MV_CONTROL_S3: " + "; ".join(errors))
    if stage == "cosmos3-auto":
        run = _cosmos3_run(params["WSM_RUN"])
        errors = stages.wsm_run_errors(run, params)
        if errors:
            raise InvalidInput("cosmos3-auto: WSM_RUN: " + "; ".join(errors))
        # One caption per view, as bin/run-gpu.sh. The content is confidential: the runner checks it, not this Lambda.
        # Without CAPTIONS_S3 (a scenario's WSM run): its scenario.json
        caps, k = params.get("CAPTIONS_S3", "").rstrip("/"), _key(params.get("CAPTIONS_S3", ""))
        for v in str(run["params"]["views"]).split(",") if caps else ():
            cam = stages.MV_VIEW_CAMERAS[v]
            if k and not _exists(f"{k.rstrip('/')}/{cam}.json"):
                missing.append(f"{caps}/{cam}.json (CAPTIONS_S3 holds one <camera>.json per view of WSM_RUN)")
        scn = _other_run("cosmos3", params["WSM_RUN"]) + "scenario/scenario.json"
        if not caps and not _exists(scn):
            missing.append(f"s3://{os.environ['BUCKET']}/{scn} (the captions of a scenario's WSM run)")
    # NCORE_S3, as bin/run-gpu.sh: the deployed converter and each file that it loads
    if stage == "cosmos3-wsm" and params.get("NCORE_S3"):
        for key in stages.SEQUENCE_WSM_RUNNER_SCRIPTS:
            if not _exists(key):
                raise _differs(stage, key)
    if stages.scenario_run_files(stage, params):  # transfer / cosmos3-wsm with SCENARIO_RUN, as bin/run-gpu.sh
        folder = _other_run("scenario", params["SCENARIO_RUN"])
        errors = stages.scenario_run_errors(
            stage, _json_object(folder + "run.json"), _json_object(folder + "preview/verdict.json")
        )
        if errors:
            raise InvalidInput(f"{stage}: SCENARIO_RUN: " + "; ".join(errors))
        missing += [
            f"s3://{os.environ['BUCKET']}/{folder}{f} (SCENARIO_RUN, a pai scenario preview run)"
            for f in stages.scenario_run_files(stage, params)
            if not _exists(folder + f)
        ]
    # NEGATIVE_PROMPT_S3: its size only. The runner checks the content before the generation (as run-gpu.sh).
    k = _key(params.get("NEGATIVE_PROMPT_S3", ""))
    if k:
        size = _size(k)
        if size is None:
            missing.append(params["NEGATIVE_PROMPT_S3"])
        else:
            errors = stages.negative_prompt_size_errors(size)
            if errors:
                raise InvalidInput(f"{stage}: " + "; ".join(errors))
    if (
        stage in ("alpasim", "alpagym", "nurec", "nurec-render", "nurec-serve")
        and params.get("NUREC_RUN")
        and not params.get("SCENE_USDZ")
        and not _nurec_scene(params["NUREC_RUN"])
    ):
        missing.append(
            f"nurec run {params['NUREC_RUN']}: no artifacts/ or usd-out/last.usdz under output/ of its "
            f"run folder in s3://{os.environ['BUCKET']}/"
        )
    ckpt = params.get("A2E_CHECKPOINT_RUN") if stage == "alpasim" else None
    if ckpt and not _nonempty(_other_run("alpamayo2edgesft", ckpt) + "model/"):
        missing.append(
            f"alpamayo2edgesft run {ckpt} (A2E_CHECKPOINT_RUN): no model/ in its run folder (a finished Tartan SFT)"
        )
    if stage == "alpagym":
        missing += [
            f"nurec run {r} (NUREC_RUNS): no artifacts/ or usd-out/last.usdz under output/ of its run folder"
            for r in params.get("NUREC_RUNS", "").split(",")
            if r and not _nurec_scene(r)
        ]
        init = params.get("INIT_ALPAGYM_RUN")
        if init and not _nonempty(_other_run("alpagym", init) + "driver/"):
            missing.append(f"alpagym run {init} (INIT_ALPAGYM_RUN): no driver/ in its run folder (a finished run)")
        k = _key(params.get("REWARD_FILE", ""))
        if k and not _exists(k):
            missing.append(params["REWARD_FILE"])
    if stage == "nurec-serve":
        missing += [
            f"nurec run {r} (NUREC_RUNS): no artifacts/ or usd-out/last.usdz under output/ of its run folder"
            for r in params.get("NUREC_RUNS", "").split(",")
            if r and not _nurec_scene(r)
        ]
    if stage == "alpasim-env":
        # The runner checks that each scene is operator data, and the reward terms, before any GPU set-up
        if not _exists(stages.ALPASIM_ENV_RUNNER_SCRIPT):
            raise _differs(stage, stages.ALPASIM_ENV_RUNNER_SCRIPT)
        missing += [
            f"nurec run {r} (NUREC_RUNS): no artifacts/ or usd-out/last.usdz under output/ of its run folder"
            for r in params.get("NUREC_RUNS", "").split(",")
            if r and not _nurec_scene(r)
        ]
        k = _key(params.get("REWARD_FILE", ""))
        if k and not _exists(k):
            missing.append(params["REWARD_FILE"])
    if stage == "alpasim" and params.get("DRIVER_PLUGIN"):
        _check_plugin(params, missing)
    if missing:
        raise InvalidInput(f"{stage}: input not found (or not readable): {'; '.join(missing)}")


def _harness(params: dict[str, str], stage: str) -> dict[str, str]:
    """The HARNESS candidate's overrides, from its candidate.json and the registry record of its version.
    A missing, unreadable or rejected record fails closed (candidates are made in the home GPU region)."""
    run = params.get("HARNESS")
    if not run:
        return {}

    def doc(key: str):
        body = _read_small(key, stages.HARNESS_MAX)
        try:
            return None if body is None else json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return None

    cand = doc(stages.harness_doc_key(run))
    if cand is None:
        raise InvalidInput(
            f"{stage}: HARNESS={run}: no readable s3://{os.environ['BUCKET']}/"
            f"{stages.harness_doc_key(run)} (`flywheel candidate create` makes it, in the home GPU region)"
        )
    return stages.harness_env(stage, run, cand, doc(stages.harness_record_key(run, cand)), params.get("HARMONIZER", ""))


def _check_resume_from(stage: str, run_id: str, params: dict[str, str]) -> None:
    """RESUME_FROM: a runner that handles it, and that run's saved state with this request's identity values."""
    src = params["RESUME_FROM"]
    if src == run_id:
        raise InvalidInput(f"{stage}: RESUME_FROM={src} is this run's own ID (name the earlier run)")
    if not _exists(stages.RESUME_RUNNER_SCRIPT):  # a deployed runner without it would train from the start
        raise _differs(stage, stages.RESUME_RUNNER_SCRIPT)
    o = _run_file(stages.runs_dir(stage), src, stages.RESUME_STATE)
    errors = stages.resume_from_errors(stage, src, None if o is None else o["Body"].read(), params)
    if errors:
        raise InvalidInput(f"{stage}: " + "; ".join(errors))


def _require_new_run(stage: str, run_id: str, allowed: tuple[str, ...] = ()) -> None:
    """A run ID is used once: its folder holds only allowed, the preset files. Outputs mixed with another execution's
    fail CheckOutputs after the GPU run. Relaunches and Batch retries do not call it."""
    prefix = _run_prefix(stage, run_id)
    if allowed:  # len(allowed) + 1 keys are enough to find one that is not allowed
        r = client("s3").list_objects_v2(Bucket=os.environ["BUCKET"], Prefix=prefix, MaxKeys=len(allowed) + 1)
        used = any(o.get("Key") not in allowed for o in r.get("Contents", []))
    else:
        used = _nonempty(prefix)
    if used:
        raise InvalidInput(
            f"{stage}: run ID {run_id!r} already used (s3://{os.environ['BUCKET']}/{prefix} holds "
            "objects): start the execution with another run ID"
        )


def _stage_run_id(event: dict, stage: str) -> tuple:
    """(run ID, derived): the input's ULID, else one derived from the execution."""
    rid = event.get("run_id")
    if isinstance(rid, str) and stages.RUN_ID_RE.fullmatch(rid):
        return rid, False
    arn = _execution(event)
    try:
        return catalog().stage_run_id(rid, arn.rsplit(":", 1)[1], arn, _start_ms(event), str(stage)), True
    except ValueError as e:
        raise InvalidInput(str(e)) from None


def _own_run(event: dict, stage: str, backend: str, run_id: str) -> None:
    """An input run ID belongs to this execution only: it is the execution's name, and its register record names this
    stage and backend. So a second execution cannot take the ID of a run that waits for capacity."""
    name, rc = _execution(event).rsplit(":", 1)[1], catalog()
    if run_id != name:
        raise InvalidInput(
            f"{stage}: run_id {run_id} is not the execution name {name!r}: an execution with a run ID "
            f"is named by it (`launch {stage}` does so); start without run_id to get one"
        )
    store = _catalog_store()
    if store is None:
        raise InvalidInput(f"{stage}: run ID {run_id}: no catalogue (CATALOG_BUCKET) to check its register record")
    try:
        reg = rc.read_register(store, run_id)
        if reg is None:
            raise InvalidInput(
                f"{stage}: run ID {run_id} has no register record ({rc.register_key(run_id)}): `launch "
                f"{stage}` allocates it before the start; start without run_id to get one"
            )
        p = reg.get("pipeline")
        if p is None and reg["allocator"]["launcher"] == LAUNCHER:
            raise InvalidInput(
                f"{stage}: run ID {run_id}: the runner Lambda derived it for another execution; start "
                "without run_id to get one"
            )
        mine = reg["job"] == stage and reg["allocator"]["backend"] == f"sfn-{backend}"
        if mine and p is not None:  # a child of an improve loop or library: its pipeline record lists it
            rec, _ = rc.read_pipeline(store, p["pipeline_id"])
            mine = (
                rec["kind"] in STAGE_CHILD_KINDS
                and {"step": p["step"], "iteration": p["iteration"], "stage": stage, "run_id": run_id} in rec["steps"]
            )
        if not mine:
            raise InvalidInput(
                f"{stage}: run ID {run_id} is registered for another run ({reg['job']} on "
                f"{reg['allocator']['backend']}{', pipeline ' + p['pipeline_id'] if p else ''})"
            )
    except InvalidInput:
        raise
    except (rc.CatalogError, ValueError) as e:
        raise InvalidInput(f"{stage}: run ID {run_id}: its register record cannot be checked ({e})") from None


def validate(event: dict) -> dict:
    """The first state of a stage machine: it checks the input on every backend before a GPU starts."""
    stage, backend = event.get("stage"), event.get("backend")
    if backend == "hyperpod" and os.environ.get("HYPERPOD") != "1":
        raise InvalidInput(
            "backend hyperpod is not deployed (set [stages.orchestration] hyperpod = true in pai.toml, then "
            "`infra deploy PhysicalAiAutoOrchestration`)"
        )
    _label(event)
    run_id, derived = _stage_run_id(event, stage)
    out = stages.validate_for(stage, backend, event.get("params"))
    stages.check_locations(stage, out["params"], os.environ["BUCKET"], os.environ.get("LAKE_BUCKET", ""))
    out["run_uri"] = _run_uri(stage, run_id)
    # The launcher puts preset files into the folder of the run ID that it allocated, so a derived ID has none
    files = stages.preset_files(out["params"].get("PRESET_FILES", ""))
    if files and derived:
        raise InvalidInput(
            f"{stage}: PRESET_FILES needs the run ID of `launch {stage} --preset-file` (it puts the files into the "
            "folder of that run before the start)"
        )
    if stage in stages.PRESET_DIRS and out["params"].get("PRESET"):
        _check_presets(stage, out["params"]["PRESET"], files, run_id)
    if not derived:
        _own_run(event, stage, backend, run_id)
    _require_new_run(stage, run_id, tuple(_preset_file_keys(stage, run_id, files).values()))
    check_inputs(stage, out["params"])
    harness = _harness(out["params"], stage)
    if out["params"].get("RESUME_FROM"):
        _check_resume_from(stage, run_id, out["params"])
    rid = stages.reservation_request(stage, backend, event.get("reservation"), event.get("types"))
    if backend == "ec2":
        stages.instance_types(stage, out["params"], event.get("types") or None)
        _require_lt(stage)
        if rid:  # refuse before any GPU starts: the launch checks the reservation again
            azs = [az for _sn, az in _subnets()]
            stages.reservation_launch(
                stage, out["params"], _reservation(rid), azs, out["wait_min"], os.environ["PROJECT_TAG"]
            )
        # The same build as Launch: InvalidInput if the user data is over the EC2 limit
        stages.user_data(
            stage,
            bucket=os.environ["BUCKET"],
            run_id=run_id,
            params=out["params"],
            secret_arn=os.environ.get("SECRET_ARN", ""),
            harness=harness,
        )
    if derived:  # pai launch registered its own records
        _register_stage_run(event, stage, backend, run_id, out["params"])
    return {**out, "run_id": run_id}


def validate_improve(event: dict) -> dict:
    """The first state of pai-auto-improve-loop: it checks all 4 children at once, so an AlpaGym error does not cost
    hours of NuRec and AlpaSim. backends: those of this deployment's child machines (fixed at synth time)."""
    b = event.get("backends") or {}
    a = event.get("args") or {}
    if (a.get("alpagym_backend") == "hyperpod") and os.environ.get("HYPERPOD") != "1":
        raise InvalidInput(
            "alpagym_backend hyperpod is not deployed (set [stages.orchestration] hyperpod = true in pai.toml, then "
            "`infra deploy PhysicalAiAutoOrchestration`)"
        )
    stages.validate_improve(a, nurec_backends=b.get("nurec"), alpagym_backends=b.get("alpagym"))  # the input first
    crit = _improve_criteria(a)
    run_ids, pid = _pipeline_ids(event, "improve-loop", a)
    out = stages.validate_improve(a, run_ids, nurec_backends=b.get("nurec"), alpagym_backends=b.get("alpagym"))
    bucket, lake = os.environ["BUCKET"], os.environ.get("LAKE_BUCKET", "")
    backends = {
        "nurec": a.get("nurec_backend") or "ec2",
        "alpasim_base": "ec2",
        "alpagym": a.get("alpagym_backend") or "ec2",
        "alpasim_trained": "ec2",
    }
    for child, v in out.items():
        stage = child.split("_")[0]
        stages.check_locations(stage, v["params"], bucket, lake)
        if backends[child] == "ec2":
            _require_lt(stage)
        # The child's Validate checks too, but after NuRec that is too late
        _require_new_run(stage, v["run_id"])
    # Only the inputs that exist now: the earlier steps make the inputs of the later ones
    if "nurec" in out:
        check_inputs("nurec", out["nurec"]["params"])
    else:
        check_inputs("alpasim", out["alpasim_base"]["params"])
    check_inputs(
        "alpagym", {k: v for k, v in out["alpagym"]["params"].items() if k != "NUREC_RUN" or "nurec" not in out}
    )
    if pid is not None:  # after every check: no records of runs that never start
        _register_pipeline(event, "improve-loop", a, pid, run_ids)
    else:
        _own_pipeline_ids(event, "improve-loop", a)
    if crit is not None:  # declared before any child starts, once
        key = _verdict_prefix(run_ids[stages.IMPROVE_VERDICT]) + "criteria.json"
        _put_once(key, (verdict_mod().canonical(crit) + "\n").encode("utf-8"), "criteria.json")
    # The children start with these params ($.v.params), never with the input's
    return {"checked": sorted(out), "run_ids": run_ids, "params": {c: v["params"] for c, v in out.items()}}


def _improve_criteria(args: dict) -> dict | None:
    """The improve input's criteria after verdict.py check, or None. InvalidInput if they break its rules."""
    text = args.get(stages.IMPROVE_CRITERIA_KEY) or ""
    if not text:
        return None
    try:
        return verdict_mod().check(json.loads(text))
    except ValueError as e:  # not JSON, or verdict.Refused
        raise InvalidInput(f"improve: criteria: {e}") from None


def _verdict_prefix(run_id: str) -> str:
    """runs/stage=improve/dt=<dt>/run_id=<run_id>/: the verdict run's folder (criteria.json, verdict.json)."""
    return stages.LAYOUT.run_prefix("improve", run_id, "artifacts")


def _put_once(key: str, body: bytes, what: str) -> None:
    """Writes body at key once (If-None-Match). The same bytes there count as done, other bytes are InvalidInput."""
    bucket = os.environ["BUCKET"]
    try:
        client("s3").put_object(Bucket=bucket, Key=key, Body=body, ContentType="application/json", IfNoneMatch="*")
        return
    except Exception as e:
        if _err(e)[0] not in _CONFLICT:
            raise
    got = client("s3").get_object(Bucket=bucket, Key=key)["Body"].read(len(body) + 1)
    if got != body:
        raise InvalidInput(f"s3://{bucket}/{key} holds another {what}: the run ID is in use")


SUMMARY_MAX = 16 << 20  # bytes of a results-summary.json that are read


def _read_small(key: str, limit: int) -> bytes | None:
    """An object's bytes, or None if missing, unreadable or over limit (a verdict then says MISSING, never PASS)."""
    try:
        body = client("s3").get_object(Bucket=os.environ["BUCKET"], Key=key)["Body"].read(limit + 1)
    except Exception as e:
        if _err(e)[0] in ("NoSuchKey", "404", "NotFound", *_DENIED):
            return None
        raise
    return body if len(body) <= limit else None


def _summary_of(run_id: str):
    body = _read_small(_run_prefix("alpasim", run_id) + "aggregate/results-summary.json", SUMMARY_MAX)
    try:
        return None if body is None else json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None


def verdict(event: dict) -> dict:
    """The improve loop's Verdict state: criteria.json against the results-summary.json of both AlpaSim runs.
    The verdict run ends succeeded on every verdict (evidence, not a run failure): no verdict word in run.json."""
    ids = event.get("run_ids") if isinstance(event.get("run_ids"), dict) else {}
    keys = (stages.IMPROVE_VERDICT, "alpasim_base", "alpagym", "alpasim_trained")
    if not all(isinstance(ids.get(k), str) and stages.RUN_ID_RE.fullmatch(ids[k]) for k in keys):
        raise InvalidInput(f"verdict: run_ids needs one lower-case ULID for each of {list(keys)}")
    rid, v, rc = ids[stages.IMPROVE_VERDICT], verdict_mod(), catalog()
    prefix = _verdict_prefix(rid)
    body = _read_small(prefix + "criteria.json", v.MAX_BYTES)
    if body is None:
        raise InvalidInput(f"verdict: no criteria.json in s3://{os.environ['BUCKET']}/{prefix}")
    try:
        doc = v.check(json.loads(body.decode("utf-8")))
    except ValueError as e:
        raise InvalidInput(f"verdict: criteria.json: {e}") from None
    args = event.get("args") or {}
    driver = args.get("baseline_driver") or stages.ALPAGYM_DRIVER
    init = args.get("init_alpagym_run") if stages.RUN_ID_RE.fullmatch(str(args.get("init_alpagym_run") or "")) else None
    base = {
        "run": f"alpasim/{ids['alpasim_base']}",
        "driver": stages.ALPAGYM_DRIVER if init else driver,
        **({"alpagym_run": init} if init else {}),
    }  # the starting weights of a second round are its baseline
    out = v.evaluate(
        doc,
        _summary_of(ids["alpasim_base"]),
        _summary_of(ids["alpasim_trained"]),
        criteria_sha256=hashlib.sha256(body).hexdigest(),
        ids={
            "run_id": rid,
            "baseline": base,
            "trained": {
                "run": f"alpasim/{ids['alpasim_trained']}",
                "alpagym_run": ids["alpagym"],
                "driver": stages.ALPAGYM_DRIVER,
            },
        },
    )
    data = (json.dumps(out, indent=1, sort_keys=True) + "\n").encode("utf-8")
    store = _catalog_store()
    if store is None:
        raise InvalidInput(f"verdict: run ID {rid}: no catalogue (CATALOG_BUCKET) for its status record")
    started = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        st, _ = rc.read_status(store, "improve", rid)
        if st["status"] == "succeeded":  # a retry after the end: its file is there
            _put_once(prefix + "verdict.json", data, "verdict.json")
        else:  # the only attempt: a running record is an earlier try of this state
            rec, _ = rc.claim(store, "improve", rid, compute={}, previous_stopped=lambda _r: True)
            try:
                _put_once(prefix + "verdict.json", data, "verdict.json")
            except Exception:
                rc.conclude(store, "improve", rid, attempt=rec["attempt"], succeeded=False)
                raise
            # run.json last: IDs, parents and files, no verdict word or value
            run_store = rc.Boto3Store(os.environ["BUCKET"], os.environ.get("AWS_REGION", ""), client=client("s3"))
            rc.finish(
                store, run_store, "improve", rid, attempt=rec["attempt"], run_json=_verdict_run_json(rid, ids, started)
            )
    except InvalidInput:
        raise
    except (rc.CatalogError, ValueError) as e:
        raise InvalidInput(f"verdict: run ID {rid}: its status record ({e})") from None
    return {"run_id": rid, "uri": f"s3://{os.environ['BUCKET']}/{prefix}verdict.json", "overall": out["overall"]}


def _verdict_run_json(rid: str, ids: dict, started: str) -> dict:
    """The verdict run's run.json: AlpaSim parents, criteria.json and their summaries in, verdict.json out."""
    uri = f"s3://{os.environ['BUCKET']}/"
    runs = [uri + _run_prefix("alpasim", ids[k]) for k in ("alpasim_base", "alpasim_trained")]
    records = [
        *(["parent", "alpasim", ids[k], u] for k, u in zip(("alpasim_base", "alpasim_trained"), runs)),
        ["input", uri + _verdict_prefix(rid) + "criteria.json", "criteria"],
        *(["input", u + "aggregate/results-summary.json", k] for k, u in zip(("baseline", "trained"), runs)),
        ["output", uri + _verdict_prefix(rid) + "verdict.json", "verdict"],
    ]
    return manifest_mod().build(
        records,
        stage="improve",
        run_id=rid,
        run_uri=uri + _verdict_prefix(rid),
        started=started,
        exit_code=0,
        status=None,
        build_info=None,
        resolve=False,
        compute={"backend": "sfn-lambda"},
    )


# --- pai-auto-alpasim-library: a scenario library's batch (the Report job: scripts/alpasim_batch.py --collect) --------
LIBRARY_PLAN = "launches.json"  # the launcher's plan in the batch's folder (bin/pipeline_library.py)
PLAN_MAX = 256 << 10  # bytes of it that are read (the execution input's limit)
RUN_JSON_MAX = 4 << 20  # bytes of a reused launch's run.json that are read


def expand_library(event: dict) -> dict:
    """The first state of pai-auto-alpasim-library: it checks each launch as pai-auto-stage-alpasim's Validate does.
    The launches must be the batch folder's launches.json, which the launcher wrote with the operator's credentials, so
    the Report job gates the launches that ran."""
    kind = stages.LIBRARY_KIND
    args = event.get("args") if isinstance(event.get("args"), dict) else {}
    try:
        catalog().pipeline_children(kind, args)
    except ValueError as e:
        raise InvalidInput(str(e)) from None
    ids, pid = _pipeline_ids(event, kind, args)
    if pid is not None:
        raise InvalidInput(
            f"{kind}: an input without run IDs: start it with `pipeline library`, which puts the library "
            "and its launches into the batch's folder first"
        )
    checked = stages.validate_pipeline(kind, args, ids)
    slots = int(os.environ.get("MAX_RUNNING", "4"))
    if checked["max_parallel"] > slots:
        # each launch of the Map takes a slot: one that waits past the TooManyRunners retries fails without a start
        raise InvalidInput(
            f"{kind}: max_parallel {checked['max_parallel']} is more than the {slots} runner slots "
            "([stages.orchestration] max_running)"
        )
    folder = stages.LAYOUT.run_prefix("alpasim-batch", checked["batch"], "artifacts")
    body = _read_small(folder + LIBRARY_PLAN, PLAN_MAX)
    try:
        plan = None if body is None else json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        plan = None
    want = {
        "batch_file": args["batch_file"],
        "baseline": checked["baseline"],
        "launches": args["launches"],
        **({"reuse": args["reuse"]} if args.get("reuse") is not None else {}),
    }
    if plan != want:
        raise InvalidInput(
            f"{kind}: s3://{os.environ['BUCKET']}/{folder}{LIBRARY_PLAN} is "
            f"{'not there' if plan is None else 'another plan'}: start it with `pipeline library`"
        )
    if not _exists(folder + args["batch_file"]):
        raise InvalidInput(f"{kind}: the batch's folder has no {args['batch_file']}, the library's copy")
    bucket, lake = os.environ["BUCKET"], os.environ.get("LAKE_BUCKET", "")
    for i, v in enumerate(checked["launches"]):
        try:
            stages.check_locations("alpasim", v["params"], bucket, lake)
            _require_new_run("alpasim", v["run_id"])
            check_inputs("alpasim", v["params"])
        except InvalidInput as e:
            raise InvalidInput(f"{kind} launch {i}: {e}") from None
    for x in (checked["reuse"] or {}).get("reused", []):
        _require_reused(kind, x)
    _require_lt("alpasim")
    _own_pipeline_ids(event, kind, args)
    items = [{"run_id": v["run_id"], "params": v["params"], "types": v["types"]} for v in checked["launches"]]
    first = 1 if checked["canary"] and len(items) > 1 else 0
    return {
        "run_id": checked["batch"],
        "canary": items[:first],
        "rest": items[first:],
        "max_parallel": checked["max_parallel"],
        "baseline": checked["baseline"],
        "launches": len(items),
    }


def _require_reused(kind: str, x: dict) -> None:
    """A launch that --reuse takes: a SUCCEEDED alpasim run whose run.json and results-summary.json (with metrics)
    have the sha256 that the plan read."""
    rid = x["run_id"]
    body = _read_small(_run_prefix("alpasim", rid) + "run.json", RUN_JSON_MAX)
    try:
        doc = None if body is None else json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        doc = None
    if not (
        isinstance(doc, dict)
        and doc.get("stage") == "alpasim"
        and doc.get("run_id") == rid
        and doc.get("status") == "SUCCEEDED"
    ):
        raise InvalidInput(f"{kind}: reused launch {x['n']}: alpasim/{rid} has no run.json of a SUCCEEDED run")
    summary = _summary_of(rid)
    if (
        stages.content_sha256(doc) != x["run_json_sha256"]
        or not _has_metrics(summary)
        or stages.content_sha256(summary) != x["summary_sha256"]
    ):
        raise InvalidInput(
            f"{kind}: reused launch {x['n']}: the run.json or results-summary.json of alpasim/{rid} is "
            "not the one that the plan read: plan the batch again"
        )


def _has_metrics(doc) -> bool:
    """True if the first metrics_results row has a finite number outside a _std column (as parse_summary)."""
    rows = doc.get("metrics_results") if isinstance(doc, dict) else None
    first = rows[0] if isinstance(rows, list) and rows and isinstance(rows[0], dict) else {}
    return any(
        isinstance(v, (int, float))
        and not isinstance(v, bool)
        and v == v
        and abs(v) != float("inf")
        and isinstance(k, str)
        and not k.endswith("_std")
        for k, v in first.items()
    )


def library_canary(event: dict) -> dict:
    """After the canary Map: the others start only if it SUCCEEDED with metrics, so a bad harness costs one launch.
    launched=canary: the Report job counts the others as not run."""
    got = event.get("canary") if isinstance(event.get("canary"), list) else []
    if not got:
        return {"go": True, "launched": "all"}
    c = got[0] if isinstance(got[0], dict) else {}
    rid = c.get("run_id")
    ok = (
        c.get("status") == "SUCCEEDED"
        and isinstance(rid, str)
        and bool(stages.RUN_ID_RE.fullmatch(rid))
        and _has_metrics(_summary_of(rid))
    )
    return {"go": ok, "launched": "all" if ok else "canary"}


def submit_hyperpod(event: dict) -> dict:
    """HyperPod: puts the request in state/hyperpod/inbox/, where sfn_inbox.sh on the controller runs sbatch.
    The nodes expose only SSM sessions, so SendCommand cannot submit."""
    stage, run_id = event.get("stage"), _run_id(event)
    out = stages.validate_for(stage, "hyperpod", event.get("params"))
    # request: sbatch_<stage>.sh passes it on to run.json as RUN_REQUEST
    body = {
        "stage": stage,
        "run_id": run_id,
        "params": out["params"],
        "execution": event.get("execution", ""),
        "request": stages.request(stage, out["params"]),
    }
    # A waiting request is never replaced: sfn_inbox.sh moves it out when it submits
    try:
        client("s3").put_object(
            Bucket=os.environ["BUCKET"],
            Key=f"state/hyperpod/inbox/{run_id}.json",
            Body=json.dumps(body).encode(),
            ContentType="application/json",
            IfNoneMatch="*",
        )
    except Exception as e:
        if _err(e)[0] in _CONFLICT:
            raise InvalidInput(
                f"{stage}: a request for run ID {run_id} already waits in "
                f"s3://{os.environ['BUCKET']}/state/hyperpod/inbox/: it is not replaced"
            ) from None
        raise
    return {
        "submitted_at": int(_now()),
        "wait_min": out["wait_min"],
        "request": f"s3://{os.environ['BUCKET']}/state/hyperpod/inbox/{run_id}.json",
    }


ACTIONS = {
    "validate": validate,
    "validate_improve": validate_improve,
    "derive": derive,
    "launch": launch,
    "poll": poll,
    "submit_hyperpod": submit_hyperpod,
    "poll_run": poll_run,
    "check_outputs": check_outputs,
    "verdict": verdict,
    "expand_library": expand_library,
    "library_canary": library_canary,
}


def handler(event, context=None):
    global _deadline
    _deadline = _clock() + context.get_remaining_time_in_millis() / 1000 if context is not None else None
    if event.get("source") == "aws.states":
        return cleanup(event)
    action = event.get("action")
    if action not in ACTIONS:
        raise InvalidInput(f"unknown action {action!r}")
    return ACTIONS[action](event)
