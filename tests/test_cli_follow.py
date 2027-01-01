"""Following a run (pipeline_cli/lib/follow.py): --wait, `runs logs --follow` and `runs watch` follow the masked log
and the states to the run's end. Offline: a fake runner and a fake clock (each sleep is one step of the run)."""

import json
import types

import pytest
from botocore.exceptions import ClientError as BotoClientError
from click.testing import CliRunner

from aws_fakes import (
    ACCOUNT,
    HF,
    LOOP_SM,
    MS,
    T0,
    ClientError,
    FakeEC2,
    FakeSFN,
    run_json,
    sample_aws,
    P_SFN,
    R_DIRECT,
    R_SFN,
    run_key,
)
from pipeline_cli import cli
from pipeline_cli.core import aws as core_aws
from pipeline_cli.core import repo, runner
from pipeline_cli.lib import follow, sfn, store
from pipeline_cli.lib.reader import Reader
from stacks import layout

ESCAPES = {"\x1b", "\x07", "\x9b"}
NAME = R_SFN  # sample_aws's running nurec execution
ARN = f"arn:aws:states:us-east-2:{ACCOUNT}:execution:pai-auto-stage-nurec:{NAME}"
LOG = P_SFN + "nurec.log"


class Sfn(FakeSFN):
    """FakeSFN with a history that grows, in pages (newest first with reverseOrder, as the service pages it)."""

    def __init__(self, executions):
        super().__init__(executions)
        self.events = []

    def get_execution_history(self, executionArn, maxResults, includeExecutionData, reverseOrder=False, nextToken=None):
        events, start = self.events[::-1] if reverseOrder else self.events, int(nextToken or 0)
        more = start + maxResults < len(events)
        return {
            "events": events[start : start + maxResults],
            **({"nextToken": str(start + maxResults)} if more else {}),
        }

    def describe_execution(self, executionArn):
        if not any(x["executionArn"] == executionArn for xs in self.executions.values() for x in xs):
            raise ClientError("ExecutionDoesNotExist")  # as the service answers for another machine's name
        return super().describe_execution(executionArn)

    def enter(self, *names):
        self.events += [
            {
                "id": len(self.events) + i,
                "type": "TaskStateEntered",
                "timestamp": T0,
                "stateEnteredEventDetails": {"name": n},
            }
            for i, n in enumerate(names, 1)
        ]

    def end(self, arn, status, **more):
        x = next(x for xs in self.executions.values() for x in xs if x["executionArn"] == arn)
        x.update(status=status, **more)


class Clock:
    """time for lib.follow and the Reader's cache: each sleep moves 20 s on and runs the next step."""

    def __init__(self, *steps):
        self.now, self.steps = 0.0, list(steps)

    def monotonic(self):
        return self.now

    def sleep(self, s):
        self.now += s
        assert self.steps, "followed past the run's end"
        self.steps.pop(0)()


@pytest.fixture
def fake(monkeypatch):
    aws = sample_aws()
    aws.others["stepfunctions"] = Sfn(aws.others["stepfunctions"].executions)
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: aws)
    return aws


@pytest.fixture
def launcher(monkeypatch):
    """A fake runner.run: records each call and prints `lines` as bin/pipeline-run.sh would after a start."""
    calls, lines = [], []

    def run(argv, options=None, env=None, *, line=None, **_):
        calls.append({"argv": list(argv), "options": dict(options or {})})
        for text in lines if line else ():
            print(text)
            line(text)
        return 0

    monkeypatch.setattr(runner, "run", run)
    return calls, lines


def _clock(monkeypatch, *steps) -> Clock:
    clock = Clock(*steps)
    monkeypatch.setattr(follow, "time", clock)
    monkeypatch.setattr(store, "time", clock)
    return clock


def _pai(*words):
    return CliRunner().invoke(cli.root, [*words, "--region", "us-east-2"])


def _grow(fake, key, data: bytes):
    s3 = fake.s3["gpu"].objects
    s3[key] = s3.get(key, b"") + data


def test_launch_follows_the_log_masked_with_the_states_to_the_execution_s_end(fake, launcher, monkeypatch):
    calls, lines = launcher
    lines += [f"started: {ARN}", f"RUN_ID={NAME}", f"RUN_URI=s3://gpu-bucket/{P_SFN}"]
    sfn = fake.others["stepfunctions"]
    sfn.enter("Validate", "Ec2Launch")
    _clock(
        monkeypatch,
        lambda: (
            _grow(
                fake,
                LOG,
                b"\n 10%|#    | 1/10\r 90%|#### | 9/10\r\x1b[31mloaded\x1b[0m " + f"HF_TOKEN={HF}\nhalf a li".encode(),
            ),
            sfn.enter("Ec2Wait", "Ec2Poll", "Ec2Wait"),
        ),
        lambda: (
            _grow(fake, LOG, b"ne\nPHASE train FAIL\n"),
            sfn.enter("Ec2Failed"),
            sfn.end(ARN, "FAILED", error="RunnerFailed", cause=f"\x1b]0;t\x07train: token {HF}"),
        ),
    )
    r = _pai("launch", "nurec", "--wait", "--yes")
    assert r.exit_code == 1, r.output  # the execution's status
    assert calls[0]["options"]["WAIT"] == "0"
    out = r.output.splitlines()
    want = [
        "09:00:00Z state Validate",
        "09:00:00Z state Ec2Launch",
        "09:00:00Z state Ec2Wait",
        "running",
        " 90%|#### | 9/10",
        "loaded HF_TOKEN=…(redacted)",
        "half a line",
        "PHASE train FAIL",
        "status: FAILED",
        "error: RunnerFailed",
        "cause: train: token hf_…(redacted)",
    ]
    assert [x for x in out if x in want] == want, out
    assert out.count("09:00:00Z state Ec2Wait") == 1 and not any("10%|" in x for x in out), out
    assert out[-1].split()[1:5] == [f"nurec/{NAME}", "end", "FAILED", "exit=1"], out  # the end line of runs watch
    assert HF not in r.output and not ESCAPES & set(r.output), repr(r.output)

    for words in ((), ("--no-wait",)):  # the default: return after the start, the watch command last
        calls.clear()
        fake.calls.clear()
        r = _pai("launch", "nurec", *words, "--yes")
        assert r.exit_code == 0 and calls[0]["options"]["WAIT"] == "0", r.output
        assert ("stepfunctions", "describe_execution") not in fake.calls
        assert r.output.splitlines()[-1] == f"next: pai runs watch nurec/{NAME}", r.output
    lines[:] = lines[1:]  # direct EC2: bin/run-gpu.sh follows its instance and declares RUN_ID= and RUN_URI= only
    r = _pai("launch", "nurec", "--orch", "ec2", "--yes")
    assert r.exit_code == 0 and r.output.splitlines()[-1] == f"next: pai runs watch nurec/{NAME}", r.output


def test_a_direct_ec2_start_echoes_no_result_line_of_a_confidential_run(fake, monkeypatch):
    """R-CONF: result lines are withheld until the launcher declares its run (fail closed), then as that run decides.
    A line of the same shape later in the log (a plugin's hook output) changes no decision."""
    metrics = "runtime-0-1  | Aggregated metrics for r-{}: {{'offroad': '0.4242'}}"
    other = f"RUN_URI=s3://gpu-bucket/{layout.run_prefix('transfer', R_DIRECT, 'artifacts')}"
    out = [metrics.format(0), f"RUN_ID={NAME}", f"RUN_URI=s3://gpu-bucket/{P_SFN}", other, metrics.format(1), "step 2"]

    def run(argv, options=None, env=None, *, line=None, show=None, **_):
        for text in out:
            print(show(text + "\n") if show else text + "\n", end="")
            if line:
                line(text)
        return 0

    monkeypatch.setattr(runner, "run", run)
    asked = []
    for confidential in (True, False):
        monkeypatch.setattr(follow, "confidential_run", lambda _r, *ref, c=confidential: asked.append(ref) or c)
        r = _pai("launch", "nurec", "--orch", "ec2", "--yes")
        assert r.exit_code == 0 and "r-0" not in r.output and "step 2" in r.output, r.output  # no run yet: withheld
        assert ("r-1" in r.output) is not confidential and r.output.count(follow.WITHHELD) == 1 + confidential
    assert asked == [("gpu", "nurec", NAME)] * 2  # asked once the run was declared, once per start


def test_ctrl_c_stops_following_only_and_prints_the_stop_command(fake, launcher, monkeypatch):
    launcher[1].append(f"started: {ARN}")

    def ctrl_c():
        raise KeyboardInterrupt

    _clock(monkeypatch, ctrl_c)
    r = _pai("launch", "nurec", "--wait", "--yes")
    assert r.exit_code == 130, r.output
    assert f"aws stepfunctions stop-execution --execution-arn {ARN} --region us-east-2" in r.output
    assert f"follow it again: pai runs logs --follow nurec/{NAME}" in r.output
    assert r.output.splitlines()[-1].endswith(f'end RUNNING exit=130 next="pai runs watch {NAME}"'), r.output
    assert not [c for c in fake.calls if c[0] == "stepfunctions" and not c[1].startswith(("describe", "get", "list"))]


def test_the_first_reads_after_the_start_are_retried_and_end_with_the_stop_lines(fake, launcher, monkeypatch):
    """The first poll reads the execution's machine, so a throttle right after `started:` is retried like any poll.
    After MAX_ERRORS it ends with exit 3, not a traceback's 1."""
    launcher[1].append(f"started: {ARN}")

    def throttled(**_kw):
        raise BotoClientError({"Error": {"Code": "ThrottlingException", "Message": "Rate exceeded"}}, "GetParameters")

    monkeypatch.setattr(fake.ssm, "get_parameters", throttled)
    _clock(monkeypatch, *[lambda: None] * (follow.MAX_ERRORS - 1))
    r = _pai("launch", "nurec", "--wait", "--yes")
    assert r.exit_code == follow.STOPPED, r.output
    assert f"{follow.MAX_ERRORS} reads failed in a row" in r.output
    assert f"{NAME} keeps running. Stop it with: aws stepfunctions stop-execution --execution-arn {ARN}" in r.output
    assert f"status: pai pipeline show {NAME}" in r.output


def test_improve_follows_its_children_in_turn(fake, launcher, monkeypatch):
    """The children are the run IDs of the execution's input (pipeline-run.sh allocated them), not of its name."""
    nurec, base, gym, trained = (layout.new_run_id(ms=MS, rnd=n) for n in range(1, 5))
    name = f"improve-loop-{layout.new_run_id(ms=MS, rnd=9)}"
    arn = f"arn:aws:states:us-east-2:{ACCOUNT}:execution:pai-auto-improve-loop:{name}"
    sfn = fake.others["stepfunctions"]
    ids = {"nurec": nurec, "alpasim_base": base, "alpagym": gym, "alpasim_trained": trained}
    sfn.executions[LOOP_SM] = [
        {
            "name": name,
            "status": "RUNNING",
            "startDate": T0,
            "executionArn": arn,
            "input": json.dumps({"clip_id": "c0ffee00-0000-4000-8000-000000000000", "run_ids": ids}),
        }
    ]
    launcher[1].append(f"started: {arn}")
    _grow(fake, run_key("nurec", nurec, "nurec.log"), b"nurec 1\n")
    _clock(
        monkeypatch,
        lambda: (
            _grow(fake, run_key("nurec", nurec, "nurec.log"), b"nurec done\n"),
            _grow(fake, run_key("alpasim", base, "alpasim.log"), b"alpasim 1\n"),
        ),
        lambda: sfn.end(arn, "SUCCEEDED"),
    )
    r = _pai("pipeline", "improve", "--clip-id", "c0ffee00-0000-4000-8000-000000000000", "--wait", "--yes")
    assert r.exit_code == 0, r.output
    want = [
        f"== {run_key('nurec', nurec, 'nurec.log')}",
        "nurec 1",
        "nurec done",
        f"== {run_key('alpasim', base, 'alpasim.log')}",
        "alpasim 1",
        "status: SUCCEEDED",
    ]
    assert [x for x in r.output.splitlines() if x in want] == want, r.output


def test_a_transfer_map_shows_each_child_s_status_then_writes_its_summary(fake, launcher, monkeypatch):
    """A Map's children are jobs[i].run_id of its input, each shown once its run.json is there."""
    name = f"transfer-{layout.new_run_id(ms=MS, rnd=9)}"
    r0, r1 = layout.new_run_id(ms=MS, rnd=1), layout.new_run_id(ms=MS, rnd=2)
    sm = f"arn:aws:states:us-east-2:{ACCOUNT}:stateMachine:pai-auto-transfer"
    arn = f"arn:aws:states:us-east-2:{ACCOUNT}:execution:pai-auto-transfer:{name}"
    fake.ssm.params["/pai-auto/orchestration/transfer-state-machine-arn"] = sm
    sfn = fake.others["stepfunctions"]
    jobs = [
        {"clips": "s3://gpu-bucket/clips/d1/a.mp4", "run_id": r0},
        {"clips": "s3://gpu-bucket/clips/d1/b.mp4", "run_id": r1},
    ]
    sfn.executions[sm] = [
        {"name": name, "status": "RUNNING", "startDate": T0, "executionArn": arn, "input": json.dumps({"jobs": jobs})}
    ]
    calls, lines = launcher
    lines.append(f"started: {arn}")
    s3 = fake.s3["gpu"].objects
    _clock(
        monkeypatch,
        lambda: s3.update({run_key("transfer", r0, "run.json"): run_json("transfer", r0)}),
        lambda: (
            s3.update({run_key("transfer", r1, "run.json"): run_json("transfer", r1, "FAILED")}),
            sfn.end(arn, "FAILED", error="TransferClipsFailed"),
        ),
    )
    r = _pai("pipeline", "run", "--clips", "clips/d1/", "--wait", "--yes")
    assert r.exit_code == 1, r.output
    want = [f"transfer/{r0}  SUCCEEDED", f"transfer/{r1}  FAILED", "children: 1 SUCCEEDED, 1 FAILED", "status: FAILED"]
    assert [x for x in r.output.splitlines() if x.startswith(("transfer/", "children:", "status:"))] == want, r.output
    assert calls[-1] == {"argv": ["bin/pipeline-run.sh", "summary"], "options": {"EXECUTION": name}}


def test_runs_logs_follow_attaches_to_a_direct_ec2_run_until_its_run_json(fake, monkeypatch):
    run_id = R_DIRECT  # sample_aws: a running instance, its log, no run.json
    _clock(
        monkeypatch,
        lambda: _grow(fake, run_key("nurec", run_id, "nurec.log"), b"\nstep 2\n"),
        lambda: fake.s3["gpu"].objects.update({run_key("nurec", run_id, "run.json"): run_json("nurec", run_id)}),
    )
    r = _pai("runs", "logs", f"nurec/{run_id}", "--follow")
    assert r.exit_code == 0, r.output
    assert [x for x in r.output.splitlines() if not x.startswith("==")] == [
        "direct",
        "step 2",
        "status: SUCCEEDED",
        f"next: pai runs show nurec/{run_id}",
    ]
    # its execution was looked for once, at the start: the polls read run.json and the instance only
    assert fake.calls.count(("stepfunctions", "list_executions")) == 1, fake.calls


def test_runs_logs_follow_withholds_the_result_lines_of_a_confidential_run(fake, monkeypatch):
    """R-CONF (flywheel-ops D9): also before run.json, as the register does not name a SUITE run's NVIDIA scenes."""
    from pipeline_cli.lib import bench as lib_bench

    run_id, said = R_DIRECT, []
    log, record = run_key("nurec", run_id, "nurec.log"), run_key("nurec", run_id, "run.json")
    metrics = "runtime-0-1  | 08:00:01.000 INFO:\tAggregated metrics for r-1: {'offroad': '0.4242'}"
    reads = [
        f"{metrics}\nruntime-0-1  | ┃ offroad ".encode() + b"\xe2",
        b"\x94\x82" + " 0.4242 │\nruntime-0-1  | └──┘\nstep 3\n".encode(),  # the rest of │, cut by the read
    ]

    def written():
        fake.s3["gpu"].objects[record] = run_json("nurec", run_id)

    def with_record():  # the lines and run.json come in one poll: the walk decides
        _grow(fake, log, reads[0] + reads[1])
        written()

    withheld = ["direct", follow.WITHHELD, "step 3"]
    shown = ["direct", metrics, "runtime-0-1  | ┃ offroad │ 0.4242 │", "runtime-0-1  | └──┘", "step 3"]
    for confidential, steps, want, asked in (
        # the lines come before run.json: withheld without a walk (fail closed)
        (False, (lambda: _grow(fake, log, reads[0]), lambda: _grow(fake, log, reads[1]), written), withheld, []),
        (True, (with_record,), withheld, [run_id]),
        (False, (with_record,), shown, [run_id]),
    ):
        said.clear()
        fake.s3["gpu"].objects[log] = b"direct\n"
        fake.s3["gpu"].objects.pop(record, None)
        monkeypatch.setattr(
            lib_bench, "lineage_confidential", lambda _r, d, rid, _doc=None, c=confidential: said.append(rid) or c
        )
        _clock(monkeypatch, *steps)
        r = _pai("runs", "logs", f"nurec/{run_id}", "--follow")
        assert r.exit_code == 0, r.output
        assert [x for x in r.output.splitlines() if not x.startswith(("==", "status:", "next:"))] == want, r.output
        assert said == asked, (confidential, steps, said)  # at most once per follow


def test_runs_logs_follow_finds_the_log_of_a_run_that_had_no_folder_yet(fake, monkeypatch):
    """A run that has written nothing has no folder form yet: the follow looks in both forms of stacks/layout.py."""
    layout = repo.layout()
    rid = layout.new_run_id(MS)
    base = layout.run_prefix("nurec", rid, "artifacts")
    fake.others["ec2"] = FakeEC2(tagged={rid: [{"InstanceId": "i-0aaaaaa1", "State": {"Name": "running"}}]})
    s3 = fake.s3["gpu"].objects
    _clock(
        monkeypatch,
        lambda: s3.update({base + "nurec.log": b"step 1\n"}),
        lambda: s3.update({base + "run.json": run_json("nurec", rid)}),
    )
    r = _pai("runs", "logs", f"nurec/{rid}", "--follow")
    assert r.exit_code == 0, r.output
    assert r.output.splitlines() == [
        f"== {base}nurec.log",
        "step 1",
        "status: SUCCEEDED",
        f"next: pai runs show nurec/{rid}",
    ]


def test_a_run_whose_status_is_not_known_yet_is_followed_until_its_run_json(fake, monkeypatch):
    """An anonymise job of the restricted bucket matches no execution, instance or job: UNKNOWN once."""
    layout = repo.layout()
    rid = layout.new_run_id(MS)
    base = layout.run_prefix("anonymise", rid, "restricted")
    objects, log = fake.s3["restricted"].objects, base + "anonymise.log"
    objects[log] = b"blur 1\n"
    _clock(
        monkeypatch,
        lambda: objects.update({log: b"blur 1\nblur 2\n"}),
        lambda: objects.update({base + "run.json": run_json("anonymise", rid)}),
    )
    r = _pai("runs", "logs", f"anonymise/{rid}", "--follow", "--lake")
    assert r.exit_code == 0, r.output
    assert [x for x in r.output.splitlines() if not x.startswith("==")] == [
        follow.UNKNOWN_NOTE,
        "blur 1",
        "blur 2",
        "status: SUCCEEDED",
        f"next: pai runs show --lake anonymise/{rid}",
    ]


def test_a_log_that_head_object_answers_with_403_is_not_there_yet(fake, monkeypatch):
    """Without s3:ListBucket, S3 answers HeadObject of a missing key with 403."""

    def head_object(Bucket, Key):
        raise ClientError("403")

    monkeypatch.setattr(fake.s3["gpu"], "head_object", head_object)
    assert follow.Log(Reader(fake), "gpu", "nurec", NAME).read() == []


def test_a_poll_shows_every_state_entered_since_the_last_one_past_one_page(fake):
    """A history page is 100 events; the older ones are shown too, in order."""
    sfn = fake.others["stepfunctions"]
    sfn.enter("Validate")
    x = follow.Execution(Reader(fake), ARN)
    assert [e.text for e in x.read()[1]] == ["09:00:00Z state Validate"]
    names = [f"Step{i}" for i in range(150)]
    sfn.enter(*names)
    assert [e.text for e in x.read()[1]] == [f"09:00:00Z state {n}" for n in names]
    assert x.read()[1] == []


def _watch(*words):
    r = _pai("runs", "watch", *words)
    return r, r.output.splitlines()


def test_runs_watch_prints_one_line_per_event_and_ends_with_the_result(fake, monkeypatch):
    """It repeats no earlier state or log line, and its exit code is the run's."""
    sfn = fake.others["stepfunctions"]
    sfn.enter("Validate", "Ec2Launch")
    _clock(
        monkeypatch,
        lambda: (_grow(fake, LOG, b"\n[PHASE +312s] train start\nstep 1\n"), sfn.enter("Ec2Wait", "Ec2Poll")),
        lambda: (_grow(fake, LOG, b"[PHASE +900s] export\n"), sfn.end(ARN, "SUCCEEDED")),
    )
    r, out = _watch(f"nurec/{NAME}")
    assert r.exit_code == 0, r.output
    assert [x.split()[1:3] for x in out] == [
        [f"nurec/{NAME}", k] for k in ("attach", "state", "state", "phase", "phase", "end")
    ], out
    assert "state Ec2Launch" in out[0] and out[3].endswith("phase [PHASE +312s] train start"), out
    assert out[-1].endswith(f'end SUCCEEDED exit=0 next="pai runs show nurec/{NAME}"'), out


def test_runs_watch_says_a_capacity_wait_once_not_each_tick_of_its_clock(fake, monkeypatch):
    """The clock beside a Batch submit (stacks/stage_machine.py _clock) passes four states each tick."""
    sfn = fake.others["stepfunctions"]
    tick = ("NurecSpotTick", "NurecSpotJobState", "NurecSpotQueueState", "NurecSpotStalled?")
    sfn.enter("NurecInit")
    _clock(
        monkeypatch,
        lambda: sfn.enter("NurecSpotQueue", "NurecSpot", "NurecSpotClock", *tick * 3),
        lambda: sfn.enter(
            "NurecSpotCancel",
            "NurecSpotClockOff",
            "NurecSpotCapacity?",
            "NurecOnDemandQueue",
            "NurecOnDemand",
            "NurecOnDemandClock",
            "NurecOnDemandTick",
            "NurecOnDemandClockOff",
        ),
        lambda: (sfn.enter("NurecDone"), sfn.end(ARN, "SUCCEEDED")),
    )
    r, out = _watch(f"nurec/{NAME}")
    assert r.exit_code == 0, r.output
    said = [x.split(" ", 3)[2:] for x in out]
    assert [d if k == "state" else k for k, *d in said] == [
        "attach",
        ["NurecSpotQueue"],
        ["NurecSpot"],
        "wait",
        "wait",
        ["NurecSpotCapacity?"],
        ["NurecOnDemandQueue"],
        ["NurecOnDemand"],
        "wait",
        ["NurecDone"],
        "end",
    ], out
    assert "Spot" in said[3][1] and "on-demand" in said[4][1] and "on-demand" in said[8][1], out
    events = follow.Execution(Reader(fake), ARN).read()[1]
    assert [e.kind for e in events] == ["state"] + [k for k, *_d in said[1:-1]] and all(e.text for e in events)


def test_runs_watch_ends_at_its_timeout_with_124_and_a_failed_run_with_1(fake, monkeypatch):
    """--timeout 0 is one look: attach, then the end (exit 124: the run goes on)."""
    _clock(monkeypatch)
    r, out = _watch(ARN, "--timeout", "0", "--json")
    assert r.exit_code == follow.TIMEOUT, r.output
    lines = [json.loads(x) for x in out]
    assert [(x["ref"], x["event"], x["status"], x["exit"]) for x in lines] == [
        (NAME, "attach", "RUNNING", None),
        (NAME, "end", "RUNNING", follow.TIMEOUT),
    ], out
    assert lines[-1]["next"] == f"pai runs watch {NAME}"
    _grow(fake, LOG, b"\n[PHASE +5s] FAIL: no last.usdz\n")
    fake.others["stepfunctions"].end(ARN, "FAILED", error="RunnerFailed", cause=f"no last.usdz {HF}")
    r, out = _watch(f"nurec/{NAME}")
    assert r.exit_code == 1, r.output
    assert [x.split()[2] for x in out] == ["attach", "end"], out
    assert out[-1].endswith(
        f'end FAILED exit=1 phase="[PHASE +5s] FAIL: no last.usdz" error=RunnerFailed '
        f'cause="no last.usdz hf_…(redacted)" next="pai runs logs --tail nurec/{NAME}"'
    ), out


def test_a_data_lake_machine_s_run_starts_and_is_watched_like_a_stage_s(fake, launcher, monkeypatch):
    """The watch takes caption/<run-id>, the ARN or the name, and reads caption.log in the data lake."""
    calls, lines = launcher
    rid = layout.new_run_id(MS)
    sm = f"arn:aws:states:us-east-2:{ACCOUNT}:stateMachine:pai-auto-caption"
    arn = sm.replace(":stateMachine:", ":execution:") + ":" + rid
    fake.ssm.params["/pai-auto/ingest/caption-state-machine-arn"] = sm
    sfn = fake.others["stepfunctions"]
    sfn.executions[sm] = [{"name": rid, "status": "RUNNING", "startDate": T0, "executionArn": arn}]
    folder, ref = layout.run_prefix("caption", rid, "datalake"), f"caption/{rid}"
    lines += [f"started: {arn}", f"RUN_ID={rid}", f"RUN_URI=s3://lake-bucket/{folder}"]
    sfn.enter("CaptionRunId?", "CaptionOnDemand")
    r = _pai("launch", "caption", "--drive", "d1", "--yes")
    assert r.exit_code == 0, r.output
    assert calls[0]["argv"][-2:] == ["bin/lake_machine.py", "caption"] and calls[0]["options"]["WAIT"] == "0"
    assert r.output.splitlines()[-1] == f"next: pai runs watch {ref}", r.output
    log = folder + "caption.log"
    _clock(
        monkeypatch,
        lambda: (
            fake.s3["lake"].objects.update({log: b"[PHASE +40s] captions\nclip 1\n"}),
            sfn.enter("CaptionDone"),
            sfn.end(arn, "SUCCEEDED"),
        ),
    )
    r, out = _watch(ref)
    assert r.exit_code == 0, r.output
    assert [x.split()[1:3] for x in out] == [[ref, k] for k in ("attach", "state", "phase", "end")], out
    assert "state CaptionOnDemand" in out[0] and out[2].endswith("phase [PHASE +40s] captions"), out
    for by in (arn, rid):  # the execution's ARN or its name
        r, out = _watch(by, "--timeout", "0")
        assert r.exit_code == 0 and [x.split()[1:4] for x in out] == [
            [rid, "attach", "SUCCEEDED"],
            [rid, "end", "SUCCEEDED"],
        ], out
    sfn.end(arn, "RUNNING")
    _clock(monkeypatch, lambda: sfn.end(arn, "SUCCEEDED"))
    r = _pai("launch", "caption", "--drive", "d1", "--wait", "--yes")
    out = r.output.splitlines()
    assert r.exit_code == 0 and "[PHASE +40s] captions" in out and "status: SUCCEEDED" in out, r.output
    assert out[-1].split()[1:5] == [ref, "end", "SUCCEEDED", "exit=0"], out


def test_an_s3_event_s_execution_is_watched_by_its_states(fake, monkeypatch):
    """An S3 event's execution has a name of its own, not a run ID: the watch takes its ARN or name."""
    sm = f"arn:aws:states:us-east-2:{ACCOUNT}:stateMachine:pai-auto-anonymise"
    name = "0f1e2d3c-4b5a-6978-8a9b-0c1d2e3f4a5b"
    arn = sm.replace(":stateMachine:", ":execution:") + ":" + name
    fake.ssm.params["/pai-auto/ingest/anonymise-state-machine-arn"] = sm
    sfn = fake.others["stepfunctions"]
    sfn.executions[sm] = [{"name": name, "status": "RUNNING", "startDate": T0, "executionArn": arn}]
    sfn.enter("AnonymiseOnDemand")
    _clock(monkeypatch, lambda: (sfn.enter("AnonymiseSucceeded"), sfn.end(arn, "SUCCEEDED")))
    r, out = _watch(arn)
    assert r.exit_code == 0, r.output
    assert [x.split()[1:3] for x in out] == [[name, k] for k in ("attach", "state", "end")], out
    r, out = _watch(name, "--timeout", "0")
    assert r.exit_code == 0 and [x.split()[2] for x in out] == ["attach", "end"], out


def test_search_embed_returns_with_the_watch_line_of_its_run(fake, launcher):
    """`search embed --yes` starts pai-auto-embed (bin/lake_machine.py embed) and returns like `launch caption`."""
    calls, lines = launcher
    rid = layout.new_run_id(MS)
    arn = f"arn:aws:states:us-east-2:{ACCOUNT}:execution:pai-auto-embed:{rid}"
    lines += [
        f"started: {arn}",
        f"RUN_ID={rid}",
        f"RUN_URI=s3://lake-bucket/{layout.run_prefix('search', rid, 'datalake')}",
    ]
    r = _pai("search", "embed", "--yes")
    assert r.exit_code == 0 and calls[0]["argv"][-2:] == ["bin/lake_machine.py", "embed"], r.output
    assert calls[0]["options"]["WAIT"] == "0" and r.output.splitlines()[-1] == f"next: pai runs watch search/{rid}"


def test_a_data_lake_machine_is_read_in_the_data_lake_region():
    seen = []
    aws = types.SimpleNamespace(
        region="us-east-2", src_region="us-west-2", client=lambda service, where="gpu": seen.append((service, where))
    )
    reader = types.SimpleNamespace(aws=aws)
    sfn.Executions.sfn_client(reader, f"arn:aws:states:us-west-2:{ACCOUNT}:execution:pai-auto-caption:r1")
    sfn.Executions.sfn_client(reader, ARN)
    assert seen == [("stepfunctions", "lake"), ("stepfunctions", "gpu")]


def test_a_search_embed_s_watch_and_show_give_its_progress_and_the_clips_left(fake, monkeypatch):
    """progress.json of the embed job (containers/search/embed_progress.py): a progress event when a group ended, with
    the rate and the estimated end; after a stop, the clips left for the next embed. Also in --json."""
    ep = repo.load("containers/search/embed_progress.py")
    rid = layout.new_run_id(MS)
    sm = f"arn:aws:states:us-east-2:{ACCOUNT}:stateMachine:pai-auto-embed"
    arn = sm.replace(":stateMachine:", ":execution:") + ":" + rid
    fake.ssm.params["/pai-auto/search/embed-state-machine-arn"] = sm
    sfn = fake.others["stepfunctions"]
    sfn.executions[sm] = [{"name": rid, "status": "RUNNING", "startDate": T0, "executionArn": arn}]
    key, ref = layout.run_prefix("search", rid, "datalake") + ep.NAME, f"search/{rid}"
    objects = fake.s3["lake"].objects

    def write(done, minutes=10):  # 200 clips in 10 minutes since the first group started
        objects[key] = json.dumps(ep.doc(done, 1000, 2, 1, 0, minutes * 60)).encode()

    sfn.enter("EmbedOnDemand")
    write(200)
    _clock(monkeypatch, lambda: write(400, 20), lambda: (write(500, 25), sfn.end(arn, "FAILED")))
    r, out = _watch(ref, "--json")
    assert r.exit_code == 1, r.output
    lines = [json.loads(x) for x in out]
    assert [x["event"] for x in lines] == ["attach", "progress", "progress", "end"], out
    assert "200 of 1,000 new clips, 20 clips/min, ends about 1970-01-01 00:50 UTC" in lines[0]["detail"], out
    assert lines[1]["progress"] == {
        **{"done": 400, "total": 1000, "skipped": 2, "refused": 1, "left": 600, "clips_per_min": 20.0},
        **{"updated": "1970-01-01T00:20:00Z", "eta": "1970-01-01T00:50:00Z", "say": lines[1]["progress"]["say"]},
    }
    # the stop: no estimate, the clips left and that the next embed takes them
    assert lines[2]["progress"]["eta"] is None and lines[-1]["progress"] == lines[2]["progress"]
    assert "500 of 1,000 new clips; 500 left: the next pai search embed continues with them" in lines[2]["detail"]
    assert "(2 skipped, 1 refused: the next embed tries them again)" in lines[2]["detail"]
    # runs show: the same numbers in the document, the words on stderr; a file that is not one shows nothing
    objects[key.replace(ep.NAME, "embed.log")] = b"[PHASE +1s] embed\n"
    r = CliRunner().invoke(cli.root, ["runs", "show", ref, "--region", "us-east-2"])
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["progress"]["left"] == 500 and "embed: 500 of 1,000" in r.stderr, r.output
    objects[key] = json.dumps({**ep.doc(5, 4, 0, 0, 0, 60)}).encode()  # done above total
    r = CliRunner().invoke(cli.root, ["runs", "show", ref, "--region", "us-east-2"])
    assert r.exit_code == 0 and "progress" not in json.loads(r.stdout) and "embed:" not in r.stderr, r.output
