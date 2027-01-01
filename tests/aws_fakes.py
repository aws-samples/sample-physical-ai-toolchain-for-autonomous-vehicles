"""Offline fake AWS clients for the CLI and UI reader tests (no boto3, no network). sample_aws() is the shared data."""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json

from stacks import layout

ACCOUNT = "123456789012"
NUREC_SM = f"arn:aws:states:us-east-2:{ACCOUNT}:stateMachine:pai-auto-stage-nurec"
LOOP_SM = f"arn:aws:states:us-east-2:{ACCOUNT}:stateMachine:pai-auto-improve-loop"
T0 = dt.datetime(2026, 10, 30, 9, 0, tzinfo=dt.timezone.utc)
MS = int(T0.timestamp() * 1000)
HF = "hf_" + "a" * 34  # the repository scanner refuses token-shaped literals
AKID = "AKIA" + "B" * 16


def ulid_run(n: int, hours: int = -1) -> str:
    """A ULID run ID at T0 plus the hours, with n as the random part."""
    return layout.new_run_id(ms=MS + hours * 3600_000, rnd=n)


def ru(name: str, hours: int = -1) -> str:
    """A stable ULID run ID for a test name, at T0 plus the hours."""
    return layout.new_run_id(
        ms=MS + hours * 3600_000, rnd=int.from_bytes(hashlib.sha256(name.encode()).digest()[:9], "big")
    )


# The runs of sample_aws()
R_DONE = ulid_run(1, -1)  # nurec, finished, run.json started 08:00
R_SFN = ulid_run(2, 0)  # nurec, a running Step Functions execution (its name is the run ID)
R_DIRECT = ulid_run(3, 0)  # nurec, a running direct run: a log, no run.json
R_GYM = ulid_run(4, -1)  # alpagym, the parent of R_SIM
R_SIM = ulid_run(5, -1)  # alpasim, a child of R_GYM
R_XFER = ulid_run(6, -1)  # transfer
R_BATCH = ulid_run(7, -2)  # alpasim-batch, a summary only
R_ANON = ulid_run(8, -1)  # anonymise, in the restricted bucket


def run_key(stage: str, run_id: str, path: str = "") -> str:
    """The key of a path in a run folder (runs/stage=<stage>/dt=<date>/run_id=<id>/)."""
    return layout.run_prefix(stage, run_id) + path


P_DONE, P_SFN, P_DIRECT = (run_key("nurec", r) for r in (R_DONE, R_SFN, R_DIRECT))
P_GYM, P_SIM, P_XFER = run_key("alpagym", R_GYM), run_key("alpasim", R_SIM), run_key("transfer", R_XFER)
P_BATCH = run_key("alpasim-batch", R_BATCH)


class ClientError(Exception):
    def __init__(self, code: str, message: str = ""):
        # str() as botocore builds it when a message is given
        super().__init__(f"An error occurred ({code}) when calling the operation: {message}" if message else code)
        self.response = {"Error": {"Code": code, **({"Message": message} if message else {})}}


class Body:
    def __init__(self, data: bytes):
        self._b = io.BytesIO(data)

    def read(self, n: int = -1) -> bytes:
        return self._b.read(n)

    def close(self) -> None:
        pass


class FakeS3:
    def __init__(self, objects: dict[str, bytes]):
        self.objects = objects
        self.uploads: list[tuple[str, str]] = []  # (key, upload ID) of the open multipart uploads
        self.modified: dict = {}  # key -> LastModified (else T0)

    def list_multipart_uploads(self, Bucket, Prefix, KeyMarker=None, UploadIdMarker=None):
        return {
            "Uploads": [{"Key": k, "UploadId": u} for k, u in self.uploads if k.startswith(Prefix)],
            "IsTruncated": False,
        }

    def list_objects_v2(self, Bucket, Prefix, MaxKeys=1000, Delimiter=None, ContinuationToken=None):
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        contents, prefixes = [], []
        for k in keys:
            rest = k[len(Prefix) :]
            if Delimiter and Delimiter in rest:
                p = Prefix + rest.split(Delimiter, 1)[0] + Delimiter
                if p not in prefixes:
                    prefixes.append(p)
            else:
                contents.append(
                    {
                        "Key": k,
                        "Size": len(self.objects[k]),
                        "LastModified": self.modified.get(k, T0),
                        "ETag": '"' + hashlib.md5(self.objects[k], usedforsecurity=False).hexdigest() + '"',
                    }
                )
        return {"Contents": contents, "CommonPrefixes": [{"Prefix": p} for p in prefixes], "IsTruncated": False}

    def get_object(self, Bucket, Key, Range=None, IfMatch=None):
        if Key not in self.objects:
            raise ClientError("NoSuchKey")
        data = self.objects[Key]
        etag = '"' + hashlib.md5(data, usedforsecurity=False).hexdigest() + '"'
        if IfMatch and IfMatch != etag:
            raise ClientError("PreconditionFailed")
        if not Range:
            return {"Body": Body(data), "ContentLength": len(data), "ETag": etag}
        a, b = Range[len("bytes=") :].split("-")
        if a == "":
            start = max(0, len(data) - int(b))
            end = len(data) - 1
        else:
            start, end = int(a), min(int(b) if b else len(data) - 1, len(data) - 1)
        if not data or start >= len(data):
            raise ClientError("InvalidRange")
        part = data[start : end + 1]
        cr = f"bytes {start}-{end}/{len(data)}"
        return {"Body": Body(part), "ContentLength": len(part), "ContentRange": cr, "ETag": etag}

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            raise ClientError("404")
        return {"ContentLength": len(self.objects[Key]), "LastModified": self.modified.get(Key, T0)}


class FakeSSM:
    def __init__(self, params: dict[str, str]):
        self.params = params
        self.calls: list[dict] = []
        self.ping: dict[str, str] = {}  # instance ID → its SSM agent's PingStatus (absent: not registered)

    def describe_instance_information(self, Filters):
        ids = next(f["Values"] for f in Filters if f["Key"] == "InstanceIds")
        return {
            "InstanceInformationList": [{"InstanceId": i, "PingStatus": self.ping[i]} for i in ids if i in self.ping]
        }

    def get_parameter(self, **kw):
        self.calls.append(kw)
        if kw["Name"] not in self.params:
            raise ClientError("ParameterNotFound")
        return {"Parameter": {"Value": self.params[kw["Name"]]}}

    def get_parameters(self, **kw):
        self.calls.append(kw)
        if len(kw["Names"]) > 10:  # the API's limit
            raise ClientError("ValidationException")
        return {
            "Parameters": [{"Name": n, "Value": self.params[n]} for n in kw["Names"] if n in self.params],
            "InvalidParameters": [n for n in kw["Names"] if n not in self.params],
        }


class FakeSFN:
    def __init__(self, executions: dict[str, list[dict]]):
        self.executions = executions

    def list_executions(self, stateMachineArn, maxResults):
        return {"executions": self.executions.get(stateMachineArn, [])}

    def describe_execution(self, executionArn):
        """The execution as listed. With no input of its own, it gets a stage input with a token to redact."""
        x = next(x for xs in self.executions.values() for x in xs if x["executionArn"] == executionArn)
        return {**x, "input": x.get("input") or json.dumps({"params": {"HF_TOKEN": HF}})}

    def describe_state_machine(self, stateMachineArn):
        return {
            "name": stateMachineArn.rsplit(":", 1)[-1],
            "type": "STANDARD",
            "definition": json.dumps(STAGE_DEFINITION),
        }

    def get_execution_history(self, executionArn, maxResults, includeExecutionData, nextToken=None):
        return {
            "events": [
                {"type": "TaskStateEntered", "timestamp": T0, "stateEnteredEventDetails": {"name": "Launch"}},
                {"type": "TaskStateExited", "timestamp": T0, "stateExitedEventDetails": {"name": "Launch"}},
                {"type": "TaskStateEntered", "timestamp": T0, "stateEnteredEventDetails": {"name": "Poll"}},
                {
                    "type": "LambdaFunctionFailed",
                    "timestamp": T0,
                    "lambdaFunctionFailedEventDetails": {"error": "RunnerFailed", "cause": f"token {HF}"},
                },
            ]
        }


# Shaped like PhysicalAiAutoOrchestration's stage machine (docs/orchestration.md)
STAGE_DEFINITION = {
    "StartAt": "Defaults",
    "States": {
        "Defaults": {"Type": "Pass", "Next": "Validate"},
        "Validate": {"Type": "Task", "Next": "Backend?", "Catch": [{"ErrorEquals": ["States.ALL"], "Next": "Failed"}]},
        "Backend?": {
            "Type": "Choice",
            "Choices": [{"Variable": "$.backend", "StringEquals": "batch", "Next": "SubmitJob"}],
            "Default": "Launch",
        },
        "Launch": {"Type": "Task", "Next": "BootWait"},
        "BootWait": {"Type": "Wait", "Seconds": 60, "Next": "Poll"},
        "Poll": {"Type": "Task", "Next": "Done?"},
        "Done?": {
            "Type": "Choice",
            "Choices": [{"Variable": "$.done", "BooleanEquals": True, "Next": "CheckOutputs"}],
            "Default": "BootWait",
        },
        "SubmitJob": {"Type": "Task", "Next": "CheckOutputs"},
        "CheckOutputs": {
            "Type": "Task",
            "Next": "Output",
            "Catch": [{"ErrorEquals": ["States.ALL"], "Next": "Failed"}],
        },
        "Output": {"Type": "Succeed"},
        "Failed": {"Type": "Fail"},
    },
}


class FakeEC2:
    def __init__(self, tagged: dict[str, list[dict]] | None = None):
        # RunId tag -> its instances (each attempt's instance carries the run ID)
        self.tagged = tagged or {}

    def describe_launch_templates(self, LaunchTemplateNames):
        return {"LaunchTemplates": []}

    def describe_instances(self, Filters):
        if Filters[0]["Name"] == "tag:RunId":
            return {
                "Reservations": [
                    {
                        "Instances": [
                            {**x, "Tags": [{"Key": "RunId", "Value": v}, *x.get("Tags", [])]}
                            for v in Filters[0]["Values"]
                            for x in self.tagged.get(v, [])
                        ]
                    }
                ]
            }
        ids = Filters[0]["Values"]
        return {"Reservations": [{"Instances": [{"InstanceId": i, "State": {"Name": "running"}} for i in ids]}]}


class FakeBatch:
    def __init__(self, jobs: list[dict]):
        self.jobs = jobs

    def list_jobs(self, jobQueue, filters, maxResults, nextToken=None):
        return {
            "jobSummaryList": [
                {k: v for k, v in j.items() if k != "_queue"} for j in self.jobs if j["_queue"] == jobQueue
            ]
        }

    def describe_jobs(self, jobs):
        # _log_group: the job definition's awslogs-group (none: the Batch default). _env: the RUN_ID of data ncore jobs
        return {
            "jobs": [
                {
                    **j,
                    "jobQueue": f"arn:aws:batch:us-east-2:{ACCOUNT}:job-queue/{j['_queue']}",
                    "container": {
                        "logStreamName": "qc/default/abc",
                        "exitCode": 1,
                        "environment": [
                            {"name": "QC_KEY", "value": "raw/d1/a.mp4"},
                            {"name": "HF_TOKEN", "value": "x"},
                            *j.get("_env", []),
                        ],
                        **(
                            {
                                "logConfiguration": {
                                    "logDriver": "awslogs",
                                    "options": {"awslogs-group": j["_log_group"], "awslogs-stream-prefix": "qc"},
                                }
                            }
                            if j.get("_log_group")
                            else {}
                        ),
                    },
                }
                for j in self.jobs
                if j["jobId"] in jobs
            ]
        }


class FakeLogs:
    def __init__(self):
        self.groups = []  # the logGroupName of each GetLogEvents call

    def get_log_events(self, **kw):
        self.groups.append(kw.get("logGroupName"))
        return {"events": [{"message": "start"}, {"message": f"export HF_TOKEN={HF}"}]}


class FakeSTS:
    def get_caller_identity(self):
        return {"Arn": f"arn:aws:sts::{ACCOUNT}:assumed-role/Operator/me", "Account": ACCOUNT}


class FakeAws:
    """ui.Aws with fakes: s3 per bucket alias, the rest shared."""

    region, src_region = "us-east-2", "us-east-2"

    def __init__(
        self,
        gpu: dict[str, bytes] | None = None,
        lake: dict[str, bytes] | None = None,
        params: dict[str, str] | None = None,
        executions: dict | None = None,
        jobs: list | None = None,
        restricted: dict[str, bytes] | None = None,
    ):
        self.calls: list[tuple[str, str]] = []
        self.ssm = FakeSSM(
            {
                "/pai-auto/artifacts/bucket": "gpu-bucket",
                "/pai-auto/datalake/bucket": "lake-bucket",
                "/pai-auto/datalake/restricted-bucket": "restricted-bucket",
                "/pai-auto/ingest/job-queue-name": "pai-auto-ingest",
                "/pai-auto/ingest/split-job-definition": f"arn:aws:batch:us-east-2:{ACCOUNT}:job-definition/pipeline-split:3",
                "/pai-auto/orchestration/nurec-stage-state-machine-arn": NUREC_SM,
                "/pai-auto/orchestration/improve-loop-state-machine-arn": LOOP_SM,
                **(params or {}),
            }
        )
        self.s3 = {"gpu": FakeS3(gpu or {}), "lake": FakeS3(lake or {}), "restricted": FakeS3(restricted or {})}
        self.others = {
            "stepfunctions": FakeSFN(executions or {}),
            "ec2": FakeEC2(),
            "batch": FakeBatch(jobs or []),
            "logs": FakeLogs(),
            "sts": FakeSTS(),
            "ssm": self.ssm,
        }

    @property
    def env(self):
        """The core.env.Env of a launch (the profile comes from AWS_PROFILE)."""
        from pipeline_cli.core.env import Env

        return Env(region=self.region, src_region=self.src_region, profile=None)

    def region_of(self, where):
        return self.src_region if where == "lake" else self.region

    def client(self, service, where="gpu"):
        target = self.s3[where] if service == "s3" else self.others[service]
        aws = self

        class Recorder:
            def __getattr__(self, name):
                aws.calls.append((service, name))
                return getattr(target, name)

        return Recorder()


def run_json(stage, run_id, status="SUCCEEDED", started="2026-10-30T08:00:00Z", parents=()):
    return json.dumps(
        {
            "stage": stage,
            "run_id": run_id,
            "status": status,
            "started": started,
            "finished": "2026-10-30T08:30:00Z",
            "duration_s": 1800,
            "params": {"epochs": "2"},
            "parents": [{"stage": s, "run_id": r, "run_uri": f"s3://gpu-bucket/{run_key(s, r)}"} for s, r in parents],
        }
    ).encode()


def sample_aws() -> FakeAws:
    """An artifacts bucket and data lake with finished, running and direct-EC2 runs, a drive and a failed QC job."""
    fake = FakeAws(
        gpu={
            run_key("nurec", R_DONE, "run.json"): run_json("nurec", R_DONE),
            run_key("nurec", R_DONE, "output/a/artifacts/last.usdz"): b"usd",
            run_key("nurec", R_DONE, "nurec.log"): f"line\nexport HF_TOKEN={HF}\nkey {AKID}\n".encode(),
            run_key("nurec", R_SFN, "nurec.log"): b"running",
            run_key("nurec", R_DIRECT, "nurec.log"): b"direct",
            run_key("alpagym", R_GYM, "run.json"): run_json("alpagym", R_GYM),
            run_key("alpasim", R_SIM, "run.json"): run_json("alpasim", R_SIM, parents=[("alpagym", R_GYM)]),
            run_key("alpasim", R_SIM, "aggregate/video.mp4"): b"0123456789",
            run_key("alpasim", R_SIM, "report.html"): b"<script>alert(1)</script><p>ok</p>",
            "runs/desktop/i-0123456789abcdef0/workspace/notes.txt": b"personal",
            run_key("transfer", R_XFER, "run.json"): run_json("transfer", R_XFER),
            run_key("alpasim-batch", R_BATCH, "summary.md"): b"# batch",
            "runs/scratch/x/a.txt": b"x",
            "models/alpasim/p/w.bin": b"w",
        },
        lake={
            "raw/d1/a.mp4": b"a",
            "raw/d1/b.mp4": b"b",
            "validated/d1/a.mp4.qc.json": b"{}",
            "quarantine/d1/b.mp4.qc.json": b"{}",
            "anonymised/d1/a.mp4": b"blur",
            "anonymised/d1/a.mp4.anon.json": b"{}",
            "clips/d1/a/clip_000.mp4": b"c",
            "raw/d1/rec.mcap": b"m",
            "extracted/d1/verdict.json": b'{"verdict": "RUNNING", "run": "r1"}',
            "extracted/d1/manifest/rec.mcap.json": b"{}",
            "lineage/other.json": b"{}",
        },
        restricted={run_key("anonymise", R_ANON, "run.json"): run_json("anonymise", R_ANON)},
        executions={
            NUREC_SM: [
                {
                    "name": R_SFN,
                    "status": "RUNNING",
                    "startDate": T0,
                    "executionArn": f"arn:aws:states:us-east-2:{ACCOUNT}:execution:pai-auto-stage-nurec:" + R_SFN,
                }
            ]
        },
        jobs=[
            {
                "jobId": "j-1",
                "jobName": "qc-auto",
                "status": "FAILED",
                "createdAt": MS + 2 * 3600_000,
                "_queue": "pai-auto-ingest",
            },
            {
                "jobId": "j-3",
                "jobName": "probe-auto",
                "status": "SUCCEEDED",
                "createdAt": MS - 3600_000,
                "_queue": "pai-auto-ingest",
            },
            {
                "jobId": "j-2",
                "jobName": "manual",
                "status": "SUCCEEDED",
                "createdAt": MS,
                "jobDefinition": f"arn:aws:batch:us-east-2:{ACCOUNT}:job-definition/pipeline-split:2",
                "_queue": "pai-auto-ingest",
            },
        ],
    )
    # the direct run's instance, tagged with its RunId
    fake.others["ec2"] = FakeEC2(
        tagged={R_DIRECT: [{"InstanceId": "i-0abcdef1", "State": {"Name": "running"}, "LaunchTime": T0}]}
    )
    return fake
