"""Fakes and event helpers for the Step Functions runner Lambda (stacks/sfn_runner/handler.py).

The fakes replace its boto3 clients, so nothing reaches AWS. conftest.py's `sfn_env` installs them.
"""

from __future__ import annotations

import email.utils
import io
import re
import time

from stacks import layout as L
from stacks.sfn_runner import handler as H
from stacks.sfn_runner import stages as S

BUCKET = "pai-gpu-bucket"
CLIP = "01d3588e-bca7-4a18-8e74-c6cfe9e996db"
# Lower-case ULIDs (stages.RUN_ID_RE): RUN of launch() and poll(), R1 of the other events
RUN = L.new_run_id(ms=1_800_000_000_000, rnd=1)
R1 = L.new_run_id(ms=1_800_000_000_000, rnd=2)


class ClientError(Exception):
    def __init__(self, code: str, msg: str = ""):
        super().__init__(f"{code}: {msg}")
        self.response = {"Error": {"Code": code, "Message": msg}}


def _precondition_failed() -> ClientError:
    return ClientError("PreconditionFailed", "At least one of the pre-conditions you specified did not hold")


class FakeEc2:
    def __init__(self, *, offers=None, fail=None, running=0, state="running", reason=None, missing=False, gone=False):
        self.offers = (
            offers
            if offers is not None
            else {(t, az) for t in S.all_instance_types() for az in ("us-east-2a", "us-east-2b", "us-east-2c")}
        )
        self.fail = fail or (lambda kw: None)  # kw -> exception or None
        self.running, self.state, self.reason, self.missing, self.gone = running, state, reason, missing, gone
        self.calls: list[dict] = []
        self.terminated: list[str] = []
        self.filters: list = []
        self.subnets = dict(self.SUBNETS)  # a test may set other subnets
        self.reservations: dict[str, dict] = {}  # capacity reservation ID -> its DescribeCapacityReservations item

    # subnet ID -> (AZ, MapPublicIpOnLaunch, AssignIpv6AddressOnCreation)
    SUBNETS = {
        "subnet-a": ("us-east-2a", False, False),
        "subnet-b": ("us-east-2b", False, False),
        "subnet-c": ("us-east-2c", False, False),
    }

    def describe_subnets(self, Filters):
        (f,) = Filters  # the runner filters by subnet ID only (a missing ID is left out, not an error)
        assert f["Name"] == "subnet-id", Filters
        keys = ("AvailabilityZone", "MapPublicIpOnLaunch", "AssignIpv6AddressOnCreation")
        return {
            "Subnets": [{"SubnetId": s, **dict(zip(keys, self.subnets[s]))} for s in f["Values"] if s in self.subnets]
        }

    def describe_instance_type_offerings(self, **kw):
        types = kw["Filters"][0]["Values"]
        return {
            "InstanceTypeOfferings": [
                {"InstanceType": t, "Location": az} for t, az in sorted(self.offers) if t in types
            ]
        }

    def describe_instances(self, InstanceIds=None, Filters=None, **_):
        if Filters is not None:
            self.filters.append(Filters)
            return {"Reservations": [{"Instances": [{"InstanceId": f"i-run{i}"} for i in range(self.running)]}]}
        if self.missing:
            raise ClientError("InvalidInstanceID.NotFound")
        if self.gone:  # long terminated: EC2 may answer with no reservation
            return {"Reservations": []}
        inst = {"InstanceId": InstanceIds[0], "State": {"Name": self.state}}
        if self.reason:
            inst["StateReason"] = {"Code": self.reason, "Message": self.reason}
        return {"Reservations": [{"Instances": [inst]}]}

    def describe_capacity_reservations(self, CapacityReservationIds):
        (rid,) = CapacityReservationIds
        if rid not in self.reservations:
            raise ClientError("InvalidCapacityReservationId.NotFound")
        return {"CapacityReservations": [self.reservations[rid]]}

    def run_instances(self, **kw):
        self.calls.append(kw)
        e = self.fail(kw)
        if e:
            raise e
        return {"Instances": [{"InstanceId": "i-0123456789abcdef0"}]}

    def terminate_instances(self, InstanceIds):
        self.terminated += InstanceIds


class FakeS3:
    """S3 with conditional writes (If-None-Match / If-Match on an ETag) for the runner slots."""

    def __init__(
        self,
        objects=None,
        presets=("real2real_snow", "real2real_rain"),
        missing=(),
        checksums=None,
        scripts=(
            "driver_plugin.sh",
            "driver_plugin.py",
            "map_check.py",
            "resume.py",
            "autolabel/reviewed_labels.py",
            "log_replay.sh",
            "patches/alpasim-0fceec9e-logged-history.patch",
            "recorded_frames.py",
            "alpasim_renderer.sh",
            "omnidreams_renderer/scene.py",
            "sim_auto_renderer/sim_auto.sh",
            "nurec_render/harmonize.py",
            "nurec_serve/scenes.py",
            "openscenario.py",
            "alpasim_scenes.py",
        ),
        unreadable=(),
        sizes=None,
        pins_env=True,
    ):
        self.objects = objects or {}  # key -> (bytes, LastModified)
        # keys that are listed but GetObject denies (a KMS or bucket-policy denial)
        self.unreadable = set(unreadable)
        # runner inputs exist unless a key starts with one of these
        self.missing = tuple(missing)
        # key -> (ChecksumSHA256, ChecksumType) of HeadObject with ChecksumMode=ENABLED
        self.checksums = checksums or {}
        # key -> ContentLength of HeadObject (else none)
        self.sizes = sizes or {}
        self.checksum_heads: list[str] = []
        self.listed: list[str] = []
        self.put: dict[str, bytes] = {}
        self.slots: dict[str, tuple[bytes, str]] = {}  # key -> (body, etag)
        self.presets = set(presets)
        self.scripts = set(scripts)  # deployed scripts/<name> (PhysicalAiAutoBase) that Validate looks for
        if pins_env:  # False: a deployment without pins.env
            self.scripts.add("pins.env")
        self.deleted: list[str] = []
        self.heads: list[str] = []
        self._n = 0

    def get_object(self, Bucket, Key):
        assert Bucket == BUCKET
        if Key in self.slots:
            body, etag = self.slots[Key]
            return {"Body": io.BytesIO(body), "ETag": etag}
        if Key in self.unreadable:
            raise ClientError("AccessDenied", "Access Denied")
        if Key in self.put and Key not in self.objects:  # what the Lambda wrote (a read back)
            return {"Body": io.BytesIO(self.put[Key])}
        if Key not in self.objects:
            # run state: the Lambda's ListBucket is prefix-conditioned, so S3 answers a missing key with 403
            raise ClientError("AccessDenied" if Key.startswith(("runs/", "hyperpod/")) else "NoSuchKey")
        body, lm = self.objects[Key]
        return {"Body": io.BytesIO(body), "LastModified": lm}

    def head_object(self, Bucket, Key, ChecksumMode=None):
        assert Bucket == BUCKET
        self.heads.append(Key)
        if Key.startswith(("clips/", "datasets/", "runs/", "models/")):
            if Key.startswith(self.missing):
                raise ClientError("403", "Forbidden")  # S3 without ListBucket on the prefix
            if ChecksumMode == "ENABLED":
                self.checksum_heads.append(Key)
                if Key in self.checksums:
                    value, ctype = self.checksums[Key]
                    return {"ChecksumSHA256": value, "ChecksumType": ctype}
            return {"ContentLength": self.sizes[Key]} if Key in self.sizes else {}
        m = re.fullmatch(r"code/scripts/transfer_presets/(.+)\.json", Key)
        if (
            m
            and m.group(1) in self.presets
            or Key.startswith("code/scripts/")
            and Key[len("code/scripts/") :] in self.scripts
        ):
            return {}
        raise ClientError("403", "Forbidden")  # the Lambda has no ListBucket on scripts/: a missing key is a 403

    def list_objects_v2(self, Bucket, Prefix, MaxKeys=1000, ContinuationToken=None):
        assert Bucket == BUCKET
        self.listed.append(Prefix)
        # A run folder holds only what the test wrote: a new run ID is unused
        keys = sorted(k for k in {*self.objects, *self.unreadable} if k.startswith(Prefix))
        if keys or re.fullmatch(r"runs/stage=[^/]+/dt=[^/]+/run_id=[^/]+/", Prefix):
            start = int(ContinuationToken or 0)
            page = keys[start : start + MaxKeys]
            r = {
                "KeyCount": len(page),
                "Contents": [
                    {"Key": k, **({"LastModified": self.objects[k][1]} if k in self.objects else {})} for k in page
                ],
            }
            if start + MaxKeys < len(keys):
                r["NextContinuationToken"] = str(start + MaxKeys)
            return r
        if Prefix.startswith(self.missing):
            return {"KeyCount": 0}
        key = Prefix + ("artifacts/last.usdz" if Prefix.startswith("runs/stage=nurec/") else "x")
        return {"KeyCount": 1, "Contents": [{"Key": key}]}

    def put_object(self, Bucket, Key, Body, ContentType, IfNoneMatch=None, IfMatch=None, Metadata=None):
        assert Bucket == BUCKET
        if Key.startswith(H.SLOT_PREFIX):
            cur = self.slots.get(Key)
            if (IfNoneMatch == "*" and cur is not None) or (IfMatch is not None and (cur is None or cur[1] != IfMatch)):
                raise _precondition_failed()
            self._n += 1
            self.slots[Key] = (Body, f'"etag-{self._n}"')
            return {"ETag": f'"etag-{self._n}"'}
        if IfNoneMatch == "*" and (Key in self.put or Key in self.objects):
            raise _precondition_failed()
        self.put[Key] = Body
        return {}

    def delete_object(self, Bucket, Key):
        assert Bucket == BUCKET
        self.deleted.append(Key)
        self.slots.pop(Key, None)


class FakeCatalog:
    """The catalogue's S3 client (the home Region's data lake) with conditional writes, in the order written."""

    def __init__(self):
        self.objects: dict[str, tuple[bytes, str]] = {}
        self.order: list[str] = []

    def head_bucket(self, Bucket):  # S3's Date header, which the catalogue's clock check reads
        return {"ResponseMetadata": {"HTTPHeaders": {"date": email.utils.formatdate(time.time(), usegmt=True)}}}

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            raise ClientError("NoSuchKey")
        body, etag = self.objects[Key]
        return {"Body": io.BytesIO(body), "ETag": etag}

    def put_object(self, Bucket, Key, Body, ContentType, IfNoneMatch=None, IfMatch=None, Tagging=None, Metadata=None):
        cur = self.objects.get(Key)
        if (IfNoneMatch == "*" and cur is not None) or (IfMatch is not None and (cur is None or cur[1] != IfMatch)):
            raise _precondition_failed()
        etag = f'"c{len(self.order) + 1}"'
        self.objects[Key] = (Body, etag)
        self.order.append(Key)
        return {"ETag": etag}


def use(ec2=None, s3=None, catalog=None):
    """Replace the clients. s3 and catalog default to fakes: launch takes a runner slot, and a start without IDs needs
    catalogue records."""
    H._clients.clear()
    if ec2 is not None:
        H._clients["ec2"] = ec2
    H._clients["s3"] = s3 if s3 is not None else FakeS3()
    H._clients["s3-catalog"] = catalog if catalog is not None else FakeCatalog()


# --- handler events ---------------------------------------------------------------------------------------------
def launch(stage="nurec", params=None, **kw):
    return H.handler(
        {
            "action": "launch",
            "stage": stage,
            "run_id": RUN,
            "params": {"CLIP_ID": CLIP} if params is None else params,
            "execution": f"arn:aws:states:us-east-2:123456789012:execution:pai-auto-stage-nurec:{RUN}",
            **kw,
        }
    )


def stage_arn(stage, name=R1):
    return f"arn:aws:states:us-east-2:123456789012:execution:pai-auto-stage-{stage}:{name}"


def register(stage, backend, run_id=R1, pipeline=None):
    """Write the register record that pai launch writes before StartExecution. It replaces an earlier record of the run
    ID. Nothing for a stage or backend that no record can name."""
    rc = H.catalog()
    try:
        rec = rc.register_record(
            run_id,
            stage=S.runs_dir(stage),
            job=stage,
            region="us-east-2",
            launcher="bin/pipeline-run.sh",
            command=f"launch {stage}",
            backend=f"sfn-{backend}",
            wait_min=60,
            pipeline=pipeline,
        )
    except (KeyError, TypeError, ValueError, rc.CatalogError):
        return
    H._clients["s3-catalog"].objects[rc.register_key(run_id)] = (rc._dumps(rec), '"r1"')


def validate(stage, backend, params, **kw):
    """Validate of a pai launch start (R1, with its register record). An event with its own execution (a console start)
    gets no record."""
    if "execution" not in kw:
        register(stage, backend)
        kw["execution"] = stage_arn(stage)
    return H.handler({"action": "validate", "stage": stage, "backend": backend, "run_id": R1, "params": params, **kw})


def poll(**kw):
    return H.handler(
        {
            "action": "poll",
            "stage": "nurec",
            "run_id": RUN,
            "instance_id": "i-1",
            "launched_at": 1_000_000,
            "wait_min": 330,
            **kw,
        }
    )
