"""Fixtures and helpers that the pipeline UI test files share."""

from __future__ import annotations

import datetime as dt
import http.client
import json
import re
import shlex
import subprocess
import threading
import time

import pytest
from aws_fakes import ACCOUNT, MS, R_DIRECT, T0, ClientError, FakeAws, FakeEC2, run_key, sample_aws, ulid_run
from helpers import ui_namespace

from pipeline_cli.core import hints, repo
from pipeline_cli.lib import cache as cache_lib
from stacks import layout

ui = ui_namespace()


def cli(*words: str) -> list[str]:
    """The words of a command the page shows to copy: the CLI's name, then these."""
    return shlex.split(hints.cmd(list(words)))


@pytest.fixture
def fake(monkeypatch):
    # the copyable commands name the UI's AWS_PROFILE (as_profile): the shell's profile would change them all
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    return sample_aws()


@pytest.fixture
def server(fake):
    httpd = ui.Server((ui.HOST, 0), ui.Handler)
    httpd.app, httpd.port = ui.App(fake), httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def request(httpd, method, path, headers=None, body=None):
    conn = http.client.HTTPConnection(ui.HOST, httpd.port, timeout=5)
    h = {"Host": f"127.0.0.1:{httpd.port}", **(headers or {})}
    conn.request(method, path, body=body, headers={k: v for k, v in h.items() if v is not None})
    r = conn.getresponse()
    data = r.read()
    conn.close()
    return r, data


# The run ID that `data ncore` allocated (its job's RUN_ID)
NC_RUN = layout.new_run_id(ms=MS + 3600_000, rnd=7)


def facts_of(res) -> dict:
    """A result's facts by name, without their third element (a link or the value to copy)."""
    return {f[0]: f[1] for f in res["facts"]}


# --- Cache: cache fill's fake CodeBuild and ECR
CACHE_PROJECT = "pai-auto-cache-fill"
CACHE_PARAM = "/pai-auto/cache-fill/project-name"


LAKE_CACHE_PROJECT = "pai-auto-lake-cache-fill"  # the data-lake side (stacks/lake_cache_fill_stack.py)


def cache_build(n, status, phase="COMPLETED", end=True, models="default", fill="all", project=CACHE_PROJECT):
    bid = f"{project}:{n:08x}-0000-4000-8000-000000000000"
    return {
        "id": bid,
        "buildNumber": n,
        "buildStatus": status,
        "currentPhase": phase,
        "startTime": T0 + dt.timedelta(hours=n),
        **({"endTime": T0 + dt.timedelta(hours=n, minutes=40)} if end else {}),
        "logs": {
            "deepLink": "https://console.aws.amazon.com/cloudwatch/home?region=us-east-2#logEvent:group=/aws/cb;"
            f"stream={n}"
        },
        "environment": {
            "environmentVariables": [
                {"name": "MODELS", "value": models, "type": "PLAINTEXT"},
                {"name": "FILL", "value": fill, "type": "PLAINTEXT"},
                {
                    "name": "HF_TOKEN",
                    "value": f"arn:aws:secretsmanager:us-east-2:{ACCOUNT}:secret:hf",
                    "type": "SECRETS_MANAGER",
                },
            ]
        },
    }


class FakeCodeBuild:
    def __init__(self, builds):
        self.builds = builds  # newest first

    def list_builds_for_project(self, projectName, sortOrder):
        return {"ids": [b["id"] for b in self.builds if b["id"].startswith(projectName + ":")]}

    def batch_get_builds(self, ids):
        return {"builds": [b for b in self.builds if b["id"] in ids]}


class FakeECR:
    def __init__(self, tags, curator=(), caption=()):
        # the tags of alpasim-base, cosmos-curate and the caption image. None: no such repository
        self.tags, self.curator, self.caption = tags, curator, caption
        self.repos = []

    def describe_images(self, repositoryName, maxResults, filter, nextToken=None):
        self.repos.append(repositoryName)
        caption = cache_lib.manifest()["lake"]["images"]["caption"]["repo"]
        tags = (
            self.curator
            if repositoryName == ui.CURATOR_REPO
            else self.caption
            if repositoryName == caption
            else self.tags
        )
        if tags is None:
            raise ClientError("RepositoryNotFoundException")
        return {"imageDetails": [{"imageTags": [t], "imageSizeInBytes": 5 << 30, "imagePushedAt": T0} for t in tags]}


def flywheel_records(aws: FakeAws, folder) -> dict:
    """Made-up Flywheel records in aws for the UI's Flywheel pages. Returns the IDs.
    The caller sets PAI_CONTEXT_JSON to {"flywheelSpec": ids["spec"]}."""
    from test_flywheel import FW, GOOD, SPEC, spec_file  # noqa: PLC0415  test_flywheel imports the fakes of this module

    from stacks import pins  # noqa: PLC0415

    path = spec_file(folder, GOOD)
    sp, gpu, at = SPEC.load(path, pins), aws.s3["gpu"].objects, "2026-10-30T08:00:00Z"
    gpu[FW.PINS_ENV_KEY] = pins.env_file().encode()
    env = FW.pins_env(pins.env_file())

    def put(key: str, doc) -> None:
        gpu[key] = json.dumps(doc).encode()

    live = {}
    for name in ("simulator", "selector"):
        comp = SPEC.component(sp, name)
        live[name] = SPEC.version_key(SPEC.pin_values(comp, env))
        rec = FW.new_record(comp, live[name], {"pins_sha256": "b" * 64, "from": "deployed"}, sp)
        put(
            layout.registry_key(name, live[name]),
            FW.decide(rec, "approved", evidence=[], at=at, note=FW.INIT_NOTE, init=True),
        )
    ids = dict(
        zip(
            ("candidate", "gate", "batch", "base", "mine", "review", "cycle", "launch"),
            (layout.new_run_id(ms=MS - 3600_000 * (9 - n), rnd=40 + n) for n in range(8)),
        )
    )
    ids.update(spec=path, live=live["simulator"], version="c" * 64)
    rec = FW.new_record(
        SPEC.component(sp, "simulator"), ids["version"], {"pins_sha256": "d" * 64, "from": "candidate"}, sp
    )
    put(
        layout.registry_key("simulator", ids["version"]),
        FW.decide(
            rec, "candidate", evidence=[{"run": f"flywheel-candidate/{ids['candidate']}", "verdict": None}], at=at
        ),
    )
    run = lambda stage, rid, name: layout.run_prefix(stage, rid) + name  # noqa: E731
    for stage, rid in (
        ("flywheel-gate", ids["gate"]),
        ("flywheel-mine", ids["mine"]),
        ("flywheel-review", ids["review"]),
        ("flywheel-cycle", ids["cycle"]),
    ):
        put(run(stage, rid, "run.json"), {"stage": stage, "run_id": rid, "status": "SUCCEEDED", "started": at})
    batch, base = f"alpasim-batch/{ids['batch']}", f"alpasim-batch/{ids['base']}"
    metric = lambda m, tier, stat, pairs, state: {
        "metric": m,
        "tier": tier,
        "stat": stat,
        "pairs": pairs,  # noqa: E731
        "state": state,
        "pass_to_fail": 0,
        "fail_to_pass": 1,
    }  # nosec B105  # McNemar counts of a gate, no secret
    put(
        run("flywheel-gate", ids["gate"], "gate.json"),
        {
            "component": "simulator",
            "version_key": ids["version"],
            "candidate": f"flywheel-candidate/{ids['candidate']}",
            "state": "candidate",
            "live_version_key": live["simulator"],
            "library": {"name": "regression", "version": 3, "sha256": "e" * 64, "file": "library.yaml"},
            "contract": 1,
            "min_pairs": 10,
            "baseline": {"run": base, "reused": True, "exit_code": None},
            "candidate_batch": {"run": batch, "exit_code": 0},
            "verdict": "GO",
            "values": None,
            "metrics": [
                metric("collision_at_fault", "required", "new_events", 48, "PASS"),
                metric("wrong_lane", "advisory", "new_events", 8, "INSUFFICIENT_EVIDENCE"),
            ],
            "warm_up": {"baseline": [1.7], "candidate": [2.0], "same": False, "missing": ["candidate"]},
            "diff": {
                "pair": None,
                "verdict": "attributable",
                # a pin upgrade is a deploy: run_diff names it harness (the digest of the deployed pins)
                "changes": ["harness"],
                "line": "attributable: yes (1 change: harness)",
            },
            "run_id": ids["gate"],
        },
    )
    scene = lambda s, training, held: {  # noqa: E731
        "scene": s,
        "key": s,
        "uuid": None,
        "odd": ["weather=rain"],
        "scenarios": ["s1"],
        "drivers": ["alpamayo1_5"],
        "failures": [
            {
                "launch": f"alpasim/{ids['launch']}",
                "scenario": "s1",
                "driver": "alpamayo1_5",
                "repeat": 1,
                "rollout": 0,
                "metrics": {"collision_at_fault": 1},
                "videos": f"s3://gpu-bucket/{run('alpasim', ids['launch'], 'videos/')}",
            }
        ],
        "metrics": ["collision_at_fault"],
        "training": training,
        "held_out": held,
        "sources": [],
        "drives": [],
    }
    put(
        run("flywheel-mine", ids["mine"], "failures.json"),
        {
            "v": 1,
            "source": {"run": batch},
            "contract": 1,
            "rules": {"source": "metric contract v1"},
            "split": {"checked": True, "file": "split.csv"},
            "not_read": [],
            "counts": {"launches": 4, "read": 4, "rollouts": 20, "failures": 2},
            "scenes": [
                scene("clipgt-made-up-a", True, []),
                scene("clipgt-made-up-b", False, ["is in the validation set"]),
            ],
        },
    )
    put(
        run("flywheel-review", ids["review"], "review.json"),
        {
            "v": 1,
            "mine_run": f"flywheel-mine/{ids['mine']}",
            "kept": [],
            "undecided": ["clipgt-made-up-a"],
            "dropped": [{"scene": "clipgt-made-up-b", "key": "clipgt-made-up-b", "reason": "map-problem"}],
            "held_out": ["clipgt-made-up-b"],
            "complete": False,
            "split_checked": True,
            "note": None,
        },
    )
    put(
        run("flywheel-cycle", ids["cycle"], "cycle.json"),
        {
            "v": 1,
            "cycle_id": ids["cycle"],
            "loop": "inner",
            "pipeline": None,
            "changed": ["harness.policy"],
            "attributable": True,
            "diff": "attributable",
            "baseline": {"run": base},
            "runs": [
                {"run": batch, "role": "evaluation"},
                {"run": base, "role": "baseline"},
                {"run": f"flywheel-mine/{ids['mine']}", "role": "selection"},
            ],
            "selection": {
                "failure_set": {"run": f"flywheel-mine/{ids['mine']}", "scenes": [{"key": "clipgt-made-up-a"}]},
                "review": None,
                "search_runs": [],
                "pool_neighbours": [],
            },
            "generation": [],
            "training": None,
            "judgments": [],
            "evaluation": {
                "batches": [{"run": batch, "baseline": base, "verdict": "GO"}],
                "runs": [],
                "gates": [],
                "verdict": "GO",
            },
            "gain": {"collision_at_fault": {"baseline": 0.2, "candidate": 0.1, "delta": 0.1, "n": 48, "state": "PASS"}},
        },
    )
    return ids


def bench_records(aws: FakeAws) -> dict:
    """Made-up benchmark runs for the Benchmarks pages: on an own scene, a batch that an approval names and a newer
    one gated against it. On a PhysicalAI-AV scene, one library (confidential)."""
    from test_flywheel_bench import _batch, _put  # noqa: PLC0415  it imports the fakes of this module

    gpu = aws.s3["gpu"].objects
    ids = dict(
        zip(
            ("nurec", "base", "cand", "nv"),
            (layout.new_run_id(ms=MS - 3600_000 * (9 - n), rnd=70 + n) for n in range(4)),
        )
    )
    launch = lambda side, i: layout.new_run_id(ms=MS - 3600_000 * 9, rnd=100 * side + i)  # noqa: E731

    def runs(side: int, events: set) -> list[dict]:
        return [
            {
                "scenario": f"s{i}",
                "driver": "alpamayo1_5",
                "repeat": 1,
                "status": "OK",
                "record": {},
                "run_id": launch(side, i),
                "per_rollout": [
                    {
                        "error": False,
                        "metrics": {
                            "collision_at_fault": float((f"s{i}", k) in events),
                            "progress": 0.5 + 0.01 * (i + k + side),
                        },
                    }
                    for k in range(2)
                ],
            }
            for i in range(6)
        ]

    _put(
        gpu,
        "nurec",
        ids["nurec"],
        run_json={
            "stage": "nurec",
            "run_id": ids["nurec"],
            "inputs": [{"name": "dataset", "uri": "s3://gpu-bucket/datasets/ncore/drive-a/seq-1/"}],
        },
    )
    scene = f"nurec:{ids['nurec']}"
    _put(
        gpu,
        "alpasim-batch",
        ids["base"],
        run_json=_batch(ids["base"], scene=scene),
        gates_json={"status": "PASS"},
        runs_json=runs(1, {("s2", 0)}),
    )
    _put(
        gpu,
        "alpasim-batch",
        ids["cand"],
        run_json=_batch(ids["cand"], scene=scene),
        runs_json=runs(2, {("s1", 0)}),
        gates_json={"status": "PASS", "baseline": {"run_id": ids["base"], "verdict": "GO", "gate": "gate.json"}},
        gate_json={
            "verdict": "GO",
            "metrics": [
                {
                    "metric": "collision_at_fault",
                    "tier": "required",
                    "stat": "new_events",
                    "max_drop": 0,
                    "state": "PASS",
                },
                {"metric": "progress", "tier": "supporting", "stat": "mean_delta", "max_drop": 0.05, "state": "PASS"},
            ],
        },
    )
    _put(
        gpu,
        "alpasim-batch",
        ids["nv"],
        run_json=_batch(ids["nv"], lib="nv", sha="e" * 64, scene="clipgt-a1b2c3d4-0000-0000-0000-000000000000"),
        runs_json=runs(3, set()),
        gates_json={"status": "PASS"},
    )
    approved_record(gpu, f"alpasim-batch/{ids['base']}")
    ids["launch"] = launch
    return ids


def approved_record(objects: dict, evidence: str | None, key: str = "e" * 64) -> None:
    """A made-up simulator registry record whose approval names evidence (<stage>/<run-id>) as GO. None: approved at
    init."""
    from test_flywheel import FW  # noqa: PLC0415  test_flywheel imports the fakes of this module

    comp = {"name": "simulator", "role": "simulator", "pins": ["ALPASIM_REF"], "artefact": None}
    rec = FW.new_record(
        comp, key, {"pins_sha256": "f" * 64, "from": "candidate"}, {"name": "made-up", "version": 1, "sha256": "0" * 64}
    )
    objects[layout.registry_key("simulator", key)] = json.dumps(
        FW.decide(
            rec,
            "approved",
            evidence=[{"run": evidence, "verdict": "GO"}] if evidence else [],
            at="2026-10-30T08:00:00Z",
            note=FW.INIT_NOTE if evidence is None else "made up",
            init=evidence is None,
        )
    ).encode()


def cache_aws(builds=(), markers=(), tags=(), deployed=True, curator=(), lake=None) -> FakeAws:
    """The cache's fake AWS. lake: {"builds", "markers", "tag" (the caption job's tag), "caption" (the caption
    image's ECR tags)}, or None when the data-lake side is not deployed."""
    aws = sample_aws()
    if deployed:
        aws.ssm.params[CACHE_PARAM] = CACHE_PROJECT
    side = lake or {}
    if lake is not None:
        aws.ssm.params["/pai-auto/lake-cache-fill/project-name"] = LAKE_CACHE_PROJECT
        if side.get("tag"):
            aws.ssm.params["/pai-auto/ingest/caption-image-tag"] = side["tag"]
        objs = aws.s3["lake"].objects
        objs.update({f"cache-fill/markers/{m}": b"2026-10-30T09:00:00Z" for m in side.get("markers", ())})
    aws.others.update(
        codebuild=FakeCodeBuild([*builds, *side.get("builds", ())]),
        ecr=FakeECR(tags, curator, side.get("caption", ())),
    )
    aws.s3["gpu"].objects.update({f"cache-fill/markers/{m}": b"2026-10-30T09:00:00Z" for m in markers})
    return aws


# --- Launches: a fake Popen, and AlpaSim's start from an own NuRec scene (the values as typed, $HOME too)
LAUNCHED = ulid_run(310, 0)  # the RUN_ID= line of a FakePopen launch


class _Stdin:
    """A child's stdin pipe: what the runner writes goes to its call's `input`."""

    def __init__(self, call: dict):
        self.call = call

    def write(self, text: str) -> None:
        self.call["input"] = self.call.get("input", "") + text

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.call["closed"] = True


class FakePopen:
    calls: list[dict] = []

    def __init__(self, cmd, **kw):
        FakePopen.calls.append({"cmd": cmd, **kw})
        self.pid = 999999
        dry = kw["env"].get("DRY_RUN") == "1"
        self.stdout = iter(["[dry-run] ok\n"] if dry else ["started: arn:aws:states:x\n", f"RUN_ID={LAUNCHED}\n"])
        self.stdin = _Stdin(FakePopen.calls[-1]) if kw.get("stdin") == subprocess.PIPE else None

    def wait(self):
        return 0


def wait_done(app):
    for _ in range(100):
        if all(x["exit_code"] is not None for x in app.launches.list()):
            return
        time.sleep(0.02)
    raise AssertionError("launch did not finish")


def final_record(fake, stage: str, rid: str, job: str | None = None, status: str = "succeeded") -> None:
    """A run's final status record in the fake data lake, so the list reads no execution for it."""
    rc = repo.run_catalog()
    reg = rc.register_record(
        rid,
        stage=stage,
        job=job or stage,
        region="us-east-2",
        launcher="bin/run-gpu.sh",
        command=f"launch {job or stage}",
        backend="ec2",
        wait_min=60,
    )
    end = {
        "started_at": "2026-10-30T08:00:00Z",
        "ended_at": "2026-10-30T08:30:00Z",
        "updated_at": "2026-10-30T08:30:00Z",
    }
    fake.s3["lake"].objects[layout.status_key(stage, rid)] = json.dumps(
        {**rc.status_new(reg), "status": status, **end}
    ).encode()


NR1 = ulid_run(320, 0)
OWN_SCENE_START = {
    "NUREC_RUN": NR1,
    "START_OFFSET_US": "3000000",
    "WIZ_EXTRA": "++runtime.simulation_config.n_rollouts=2;defines.x=[a, b];y={c: d} $HOME",
}
OWN_SCENE_WORDS = ("--nurec-run", NR1, "--start-offset-us", "3000000", "--wiz-extra", OWN_SCENE_START["WIZ_EXTRA"])


# --- Stage 4 search results in the fake data lake
SQ = ulid_run(51)  # `search query`'s run ID (the RunId tag of its instance)


def ck(drive, n, cam="f"):
    """A data lake clip key (the document ID): clip n of drive drv<drive>, one camera."""
    return layout.clip_file("own", f"drv{drive}", n, cam)


def search_hit(key, score, lake="lake-bucket", **extra):
    """A hit as containers/search/vector_index.py returns it: the metadata, id (the S3 key) and score."""
    return {
        "clip_s3": f"s3://{lake}/{key}",
        "caption": f"Caption of {key}.",
        "caption_model": "nvidia/Cosmos-Reason1-7B",
        "clip_prefix": key.rsplit("/", 1)[0],
        "tag_weather": "rain",
        "id": key,
        "score": score,
        **extra,
    }


def search_result(
    query="rainy night pedestrian", *, example=None, same_drive=False, k=10, mode="hybrid", hits=(), sync=True, **extra
):
    """result.json in the order and shape containers/search/query.py writes it."""
    drive = re.search(r"/drive_id=([^/]+)/", example).group(1) if example else None
    out = {
        "query": None if example else query,
        "example": example,
        "excluded_drive": None if same_drive else drive,
        "same_drive": same_drive,
        "k": k,
        "mode": mode,
        "filter": "",
        "index": "clips-cosmos-embed1",
    }
    if sync:
        out["sync"] = sync if isinstance(sync, dict) else {"updated": 1, "unchanged": 9, "not_embedded": 0, "failed": 0}
    out.update(elapsed_s=0.84, hits=list(hits), **({"attribution": "Built on NVIDIA Cosmos"} if hits else {}), **extra)
    return out


def search_run(fake, rid=SQ, result=None, log=b"[PHASE +2s] fetch search code\n", d="search-query"):
    """A search folder as the runner leaves it: its log, and its result file once it is written."""
    name, log_name, _ = ui.RECORDLESS[("lake", d)]
    fake.s3["lake"].objects[run_key(d, rid, log_name)] = log
    if result is not None:
        fake.s3["lake"].objects[run_key(d, rid, name)] = json.dumps(result).encode()


def lake_clips(fake, *keys):
    for k in keys:
        fake.s3["lake"].objects[k] = b"clip"


# --- GPU desktop: its launch template and EC2 (desktop_aws)
DESKTOP_LT = "lt-0123456789abcdef0"


class FakeDesktopEC2(FakeEC2):
    """One persistent desktop, running unless a test sets state (a start is refused while one runs)."""

    def __init__(self):
        self.filters = None
        self.state = "running"

    def describe_instances(self, Filters):
        if Filters[0]["Name"] == "instance-id":
            return super().describe_instances(Filters)
        self.filters = Filters
        return {
            "Reservations": [
                {
                    "Instances": [
                        {
                            "InstanceId": R_DIRECT,
                            "State": {"Name": self.state},
                            "InstanceType": "g6.4xlarge",
                            "LaunchTime": T0,
                            "Placement": {"AvailabilityZone": "us-east-2a"},
                            "Tags": [{"Key": "Persistent", "Value": "true"}],
                        }
                    ]
                }
            ]
        }


@pytest.fixture
def desktop_aws(fake):
    fake.ssm.params["/pai-auto/desktop/launch-template-id"] = DESKTOP_LT
    fake.others["ec2"] = FakeDesktopEC2()
    return fake
