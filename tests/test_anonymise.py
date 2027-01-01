"""Face and licence-plate anonymisation (-c anonymise=true, docs/design/anonymisation.md).

anonymise.py imports with numpy only, so its pure parts run offline. EgoBlur, PyAV and S3 run on the GPU host only.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

import cfn
from helpers import CLI, CLI_FILES, CONFIG_FILES, fake_aws_env, load_module, write_exe
from stacks import ingest_stack, pins, storage

ROOT = cfn.REPO_ROOT
RAW_READER = f"arn:aws:iam::{cfn.TEST_ACCOUNT}:role/pai-test-raw-reader"
RAW_CONTEXT = {"anonymise": "true", **cfn.ANON_CONTEXT, "rawReaders": RAW_READER, "rawRetentionDays": "30"}
A = load_module("anonymise", ROOT / "containers/anonymisation/anonymise.py")
SPLIT = load_module("split", ROOT / "containers/curation/split.py")
SETUP = load_module("anonymise_setup", ROOT / "bin/lib/anonymise_setup.py")


def _clamped(box, w, h):
    x1, y1, x2, y2 = A.scale_box(box)
    return max(0, int(np.floor(x1))), max(0, int(np.floor(y1))), min(w, int(np.ceil(x2))), min(h, int(np.ceil(y2)))


def test_fill_covers_the_scaled_box():
    rng = np.random.default_rng(0)
    h, w = 120, 200
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    face, plate = (40, 30, 80, 90), (170, 100, 230, 130)  # the plate runs past the right and bottom edges
    out = A.blur(img.copy(), [face], [plate])

    fx1, fy1, fx2, fy2 = _clamped(face, w, h)
    cx, cy = (face[0] + face[2]) // 2, (face[1] + face[3]) // 2
    centre = out[cy - 5 : cy + 5, cx - 5 : cx + 5].reshape(-1, 3)
    assert (centre == centre[0]).all(), "the face ellipse is one colour"
    for x, y in ((fx1, fy1), (fx2 - 1, fy1), (fx1, fy2 - 1), (fx2 - 1, fy2 - 1)):
        assert (out[y, x] == img[y, x]).all(), f"face box corner {(x, y)} is outside the ellipse"

    px1, py1, px2, py2 = _clamped(plate, w, h)
    assert (px2, py2) == (w, h) and px1 > 0 and py1 > 0
    region = out[py1:py2, px1:px2].reshape(-1, 3)
    assert (region == region[0]).all(), "the plate rectangle is one colour up to the frame edge"

    outside = np.ones((h, w), dtype=bool)
    outside[fy1:fy2, fx1:fx2] = False
    outside[py1:py2, px1:px2] = False
    assert (out[outside] == img[outside]).all(), "nothing outside the scaled boxes changes"
    assert A.scale_box(face)[2] - A.scale_box(face)[0] == pytest.approx((face[2] - face[0]) * A.BOX_SCALE)


def test_a_box_seen_in_one_frame_covers_its_neighbours():
    box = (1, 2, 3, 4)
    stream = [(i, [box] if i == 2 else [], []) for i in range(5)]
    got = list(A.dilate(iter(stream), n=1))
    assert [frame for frame, _, _ in got] == [0, 1, 2, 3, 4]
    assert [bool(faces) for _, faces, _ in got] == [False, True, True, True, False]
    assert [f for f, *_ in A.dilate(iter(stream), n=0)] == [0, 1, 2, 3, 4]


def test_keyframes_fall_on_split_clip_edges():
    rng = np.random.default_rng(1)
    times = [i / 30 + rng.uniform(-0.004, 0.004) for i in range(400)]
    times[0] = 0.0
    marked, next_t = [], 0.0
    for t in times:
        is_kf, next_t = A.next_keyframe(t, next_t)
        if is_kf:
            marked.append(t)
    edges = list(np.arange(0.0, times[-1], SPLIT.CLIP_SECONDS))
    expected = [next(t for t in times if t >= e) for e in edges]
    assert marked == expected, (marked, expected)


def test_split_takes_a_camera_manifest_of_either_tier_and_only_its_own_video():
    """validated/ (restricted bucket) and anonymised/ (data lake) give the same drive and camera."""
    drive = "source=own/drive_id=dr-anon1/"
    buckets = {"restricted": "r", "datalake": "lake"}
    val = SPLIT.input_of(f"validated/{drive}cam.mp4.qc.json", buckets)
    ano = SPLIT.input_of(f"anonymised/{drive}cam.mp4.anon.json", buckets)
    assert [(i["bucket_name"], i["source"], i["drive_id"], i["camera"]) for i in (val, ano)] == [
        ("r", "own", "dr-anon1", "cam"),
        ("lake", "own", "dr-anon1", "cam"),
    ]
    for key in (
        f"raw/{drive}cam.mp4",
        f"validated/{drive}part-0000.mcap.qc.json",
        f"anonymised/{drive}cam.mp4.qc.json",
        f"validated/{drive}sub/cam.mp4.qc.json",
        f"validated/{drive}Cam.mp4.qc.json",
        "validated/d/cam.mp4.qc.json",
        f"validated/{drive}../cam.mp4.qc.json",
    ):
        with pytest.raises(SPLIT.Refused):
            SPLIT.input_of(key, buckets)
    run = "run_id=01jcx8q2m5v6w7y8z9a0b1c2d3/"  # pragma: allowlist secret  a made-up run ID
    assert SPLIT.source_key(val, f"s3://r/extracted/{drive}{run}cameras/cam.mp4")
    assert SPLIT.source_key(ano, f"s3://lake/anonymised/{drive}cam.mp4") == f"anonymised/{drive}cam.mp4"
    for wrong in (
        f"s3://lake/raw/{drive}cam.mp4",
        "s3://r/raw/source=own/drive_id=dr-other/cam.mp4",
        f"s3://r/extracted/{drive}{run}lidars/cam.mp4",
        f"s3://r/raw/{drive}rear.mp4",
    ):
        assert SPLIT.source_key(val, wrong) is None, wrong
    assert SPLIT.source_key(ano, f"s3://lake/anonymised/{drive}rear.mp4") is None


def _anonymise_jd(templates: dict) -> dict:
    (jd,) = [
        r["Properties"]
        for lid, r in templates["PhysicalAiAutoIngest"]["Resources"].items()
        if r["Type"] == "AWS::Batch::JobDefinition" and lid.startswith("AnonymiseJobDef")
    ]
    return jd


def _rule(res: dict, prefix: str) -> dict:
    (rule,) = [r for lid, r in res.items() if r["Type"] == "AWS::Events::Rule" and lid.startswith(prefix)]
    return rule["Properties"]


def _target(rule: dict) -> tuple[str, str, str]:
    """(queue, job definition, env variable) of a rule's only Batch target."""
    (t,) = rule["Targets"]
    env = re.search(r'"Name":"(\w+)"', t["InputTransformer"]["InputTemplate"]).group(1)
    return cfn.base_id(t["Arn"]["Fn::GetAtt"][0]), cfn.base_id(t["BatchParameters"]["JobDefinition"]["Ref"]), env


def _machine_target(rule: dict) -> tuple[str, list[str]]:
    """(state machine, input event fields) of a rule's only state machine target."""
    (t,) = rule["Targets"]
    return cfn.base_id(t["Arn"]["Ref"]), sorted(t["InputTransformer"]["InputPathsMap"].values())


def test_anonymise_gate_rewires_ingest(full_asm, default_asm):
    res = full_asm.templates["PhysicalAiAutoIngest"]["Resources"]
    on_validated, on_anonymised = _rule(res, "OnValidated"), _rule(res, "OnAnonymised")
    assert on_validated["EventPattern"]["detail"]["object"]["key"] == [{"wildcard": "validated/*.mp4.qc.json"}]
    assert "restrictedbucket" in cfn.render(on_validated["EventPattern"]["detail"]["bucket"]["name"]).lower()
    # the event's time and ID give the run ID
    assert _machine_target(on_validated) == ("AnonymiseStateMachine", ["$.detail.object.key", "$.id", "$.time"])
    asl = cfn.state_machines(full_asm, "PhysicalAiAutoIngest")["pai-auto-anonymise"]["asl"]
    env = {
        e["Name"]: e["Value.$"]
        for e in dict(cfn.iter_states(asl))["AnonymiseOnDemand"]["Parameters"]["ContainerOverrides"]["Environment"]
    }
    assert env == {"ANON_QC_KEY": "$.args.key", "PAI_EVENT_TIME": "$.args.time", "PAI_EVENT_ID": "$.args.id"}
    assert on_anonymised["EventPattern"]["detail"]["object"]["key"] == [{"wildcard": "anonymised/*.anon.json"}]
    assert "restrictedbucket" not in cfn.render(on_anonymised["EventPattern"]["detail"]["bucket"]["name"]).lower()
    assert _target(on_anonymised) == ("QcQueue", "SplitJobDef", "SPLIT_QC_KEY")
    assert '"Name":"PAI_EVENT_ID"' in on_anonymised["Targets"][0]["InputTransformer"]["InputTemplate"]

    jd = _anonymise_jd(full_asm.templates)
    assert jd["Timeout"] == {"AttemptDurationSeconds": 6 * 3600}
    assert jd["RetryStrategy"]["EvaluateOnExit"] == [
        {"Action": "RETRY", "OnStatusReason": "Host EC2*"},
        {"Action": "EXIT", "OnReason": "*"},
    ]
    command = jd["ContainerProperties"]["Command"][2]
    assert 'case "$K" in validated/*.mp4.qc.json) ;; *) echo "unexpected key: $K"; exit 2' in command
    assert 'case "$K" in *..*)' in command
    # each model and self-test file is checked before the pip install and before anything loads it
    check = command.index("sha256sum -c")
    for digest in [*cfn.ANON_CONTEXT.values(), *pins.ANON_SELFTEST_SHA256.values()]:
        assert command.index(digest) < check
    assert check < command.index("torch==") < command.index("exec bash /tmp/run_anonymise.sh")
    assert not [e for e in jd["ContainerProperties"]["Environment"] if e["Name"].startswith("PIN_")]

    lake = full_asm.templates["PhysicalAiAutoDataLake"]["Resources"]
    tiering = [{"StorageClass": "INTELLIGENT_TIERING", "TransitionInDays": 0}]
    assert _lifecycle(lake)["anonymised/"]["Transitions"] == tiering

    off = default_asm.templates["PhysicalAiAutoIngest"]["Resources"]
    assert _target(_rule(off, "OnValidated")) == ("QcQueue", "SplitJobDef", "SPLIT_QC_KEY")
    assert not [lid for lid in off if lid.startswith(("Anonymise", "OnAnonymised"))]


def _lifecycle(res: dict, prefix: str = "DataLake") -> dict:
    """The lifecycle rules of the data lake (or the restricted bucket) by prefix."""
    (bucket,) = [
        r["Properties"]
        for lid, r in res.items()
        if r["Type"] == "AWS::S3::Bucket"
        and lid.startswith(prefix)
        and "LifecycleConfiguration" in r["Properties"]
        and "AccessLogs" not in lid
    ]
    return {r.get("Prefix"): r for r in bucket["LifecycleConfiguration"]["Rules"]}


def _policy(res: dict, prefix: str) -> list[dict]:
    (pol,) = [
        r
        for r in res.values()
        if r["Type"] == "AWS::S3::BucketPolicy"
        and r["Properties"]["Bucket"]["Ref"].startswith(prefix)
        and "AccessLogs" not in r["Properties"]["Bucket"]["Ref"]
    ]
    return pol["Properties"]["PolicyDocument"]["Statement"]


# PhysicalAiAutoIngest's fixed role names: the data lake's denies name them, so the data lake deploys first
FIXED = {
    r: f"arn:aws:iam::{cfn.TEST_ACCOUNT}:role/pai-auto-ingest-{r}-{cfn.TEST_REGION}" for r in storage.RESTRICTED_READERS
}
# the data lake's prefixes of data copied outside `pai data upload`
OUTSIDE_UPLOAD = ("raw/", "extracted/", "runs/ncore/")


@pytest.mark.parametrize("gate", [True, False], ids=["gate", "no-gate"])
def test_payload_reads_are_denied_outside_the_ingest_roles_and_raw_readers(gate):
    """With the gate, DenyCameraReads leaves the camera videos to the anonymise role and -c rawReaders."""
    asm = cfn.synth({**RAW_CONTEXT, "anonymise": str(gate).lower()})
    res = asm.templates["PhysicalAiAutoDataLake"]["Resources"]
    sts = {st.get("Sid"): st for st in _policy(res, "Restricted")}
    # without -c recordings and -c datasetImport, only QC, split (no gate) and the anonymise job (gate) are exempt
    assert sts["DenyPayloadReads"]["Condition"]["ArnNotEquals"]["aws:PrincipalArn"] == [
        *([FIXED["qc"], FIXED["anonymise"]] if gate else [FIXED["qc"], FIXED["split"]]),
        RAW_READER,
    ]
    if gate:
        assert sts["DenyCameraReads"]["Condition"]["ArnNotEquals"]["aws:PrincipalArn"] == [
            FIXED["anonymise"],
            RAW_READER,
        ]
    else:
        assert "DenyCameraReads" not in sts
    lake = {st.get("Sid") for st in _policy(res, "DataLake")}
    assert (
        {"DenyRawReads", "DenyExtractedVideoReads"} <= lake
        if gate
        else not lake & {"DenyRawReads", "DenyExtractedVideoReads"}
    )
    # the roles of PhysicalAiAutoIngest carry those names
    ingest = asm.templates["PhysicalAiAutoIngest"]
    for role, name in (("QcJobRole", "qc"), ("SplitJobRole", "split"), *([("AnonymiseJobRole", "anonymise")] * gate)):
        props = ingest["Resources"][cfn.role_logical_id(ingest, role)]["Properties"]
        assert props["RoleName"] == f"pai-auto-ingest-{name}-{cfn.TEST_REGION}", role
    assert "PhysicalAiAutoDataLake" in asm.manifest["artifacts"]["PhysicalAiAutoIngest"]["dependencies"]


@pytest.mark.parametrize("gate", [True, False], ids=["gate", "no-gate"])
def test_raw_retention_expires_the_restricted_payloads(gate):
    """The data lake keeps its rules on the prefixes of data copied outside `pai data upload`."""
    res = cfn.synth({**RAW_CONTEXT, "anonymise": str(gate).lower()}).templates["PhysicalAiAutoDataLake"]["Resources"]
    rules = _lifecycle(res, "Restricted")
    for prefix in ("raw/", "extracted/", "ncore/"):
        assert rules[prefix]["ExpirationInDays"] == 30, prefix
        assert rules[prefix]["Transitions"] == [{"StorageClass": "INTELLIGENT_TIERING", "TransitionInDays": 0}]
    assert set(OUTSIDE_UPLOAD) <= set(_lifecycle(res))


@pytest.mark.parametrize(
    "ctx,msg",
    [
        ({"anonymize": "true", **cfn.ANON_CONTEXT}, "-c anonymize: the gate is spelt anonymise"),
        ({"anonymise": "true", "anonymiseFaceSha256": "a" * 63}, r"\[stages\.anonymise\] face_sha256: not the sha256"),
        (
            {"rawReaders": f"arn:aws:iam::{cfn.TEST_ACCOUNT}:user/someone"},
            r"\[storage\] raw_readers: not an IAM role ARN",
        ),
    ],
    ids=["spelling", "sha256", "rawReaders"],
)
def test_anonymise_context_is_checked(ctx, msg):
    """Other refused values: tests/test_context.py. The range of -c rawRetentionDays: tests/test_layout.py."""
    with pytest.raises(RuntimeError, match=msg):
        cfn.synth(ctx)


def test_the_model_sha256_are_pinned_and_cdk_json_overrides_them(full_asm):
    # the gate alone checks the models against stacks/pins.py. The two keys of cfn.ANON_CONTEXT replace the pins
    face, lp = pins.ANON_MODEL_SHA256["face.jit"], pins.ANON_MODEL_SHA256["lp.jit"]
    pinned = _anonymise_jd(cfn.synth({"anonymise": "true"}).templates)["ContainerProperties"]["Command"][2]
    assert f"{face} /tmp/models/face.jit" in pinned and f"{lp} /tmp/models/lp.jit" in pinned
    assert f"ANON_FACE_SHA256={face} ANON_LP_SHA256={lp}" in pinned
    override = _anonymise_jd(full_asm.templates)["ContainerProperties"]["Command"][2]
    want = cfn.ANON_CONTEXT
    assert f"ANON_FACE_SHA256={want['anonymiseFaceSha256']} ANON_LP_SHA256={want['anonymiseLpSha256']}" in override
    assert face not in override and lp not in override


def test_the_setup_helper_names_what_the_stack_and_the_job_read():
    # preflight reads what the job reads, and the gate as app.py's ctx_bool does
    assert ingest_stack.ANON_MODEL_PREFIX == SETUP.PREFIX
    assert SETUP.SELFTEST_SHA256 == pins.ANON_SELFTEST_SHA256 and SETUP.SELFTEST_REF == pins.ANON_SELFTEST_REF
    assert set(SETUP.MODELS.values()) == set(re.findall(r'sha256_ctx\("(\w+)"\)', (ROOT / "app.py").read_text()))
    for value, want in (
        (True, "on"),
        ("TRUE", "on"),
        ("false", "off"),
        (False, "off"),
        ("", "off"),
        (None, "off"),
        ("yes", "invalid"),
        (1, "invalid"),
    ):
        assert SETUP.gate({} if value is None else {"anonymise": value}) == want, value


def test_preflight_gives_the_setup_steps_until_the_models_are_in_place():
    sha = {"anonymiseFaceSha256": "a" * 64, "anonymiseLpSha256": "b" * 64}
    levels = lambda out: [lv for lv, _ in out if lv != "STEP"]
    # off, not deployed: one SKIP, no steps
    off = SETUP.preflight(False, True, "us-east-2", set(), {})
    assert levels(off) == ["SKIP"] and "unblurred" in off[0][1] and SETUP.DOC in off[0][1]
    # on, a bad override, two files missing, not deployed
    out = SETUP.preflight(False, True, "us-east-2", {"face.jit", "lp.jit"}, {"anonymise": True, "anonymiseLpSha256": 1})
    assert levels(out) == ["FAIL", "FAIL", "WARN"]
    assert "anonymiseLpSha256 not 64 lowercase hex" in out[0][1] and "anonymiseFaceSha256" not in out[0][1]
    assert (
        "test_face_image.png, test_lp_image.png" in out[1][1]
        and "deploy PhysicalAiAutoDataLake PhysicalAiAutoIngest" in out[2][1]
    )
    steps = [m for lv, m in out if lv == "STEP"]
    assert steps == SETUP.steps("us-east-2") and steps[0].startswith("1. ") and SETUP.FORM in steps[0]
    # on, deployed, all in place, with the pins or a valid override
    for ctx in ({"anonymise": True}, {"anonymise": True, **sha}):
        done = SETUP.preflight(True, True, "us-east-2", set(SETUP.FILES), ctx)
        assert done == [("PASS", f"{SETUP.PREFIX}: the 4 files are in the data lake (us-east-2)")], ctx
    # deployed but not in pai.toml: the next deploy without the gate removes it. The pai.toml line is the whole fix
    gate_only = SETUP.preflight(True, True, "us-east-2", set(SETUP.FILES), {})
    assert levels(gate_only) == ["WARN", "PASS"] and len(gate_only) == 2 and SETUP.GATE_LINE in gate_only[0][1]
    # no data lake yet, and a gate value synth refuses
    assert (
        "deploy PhysicalAiAutoDataLake and PhysicalAiAutoIngest first"
        in SETUP.preflight(False, False, "us-east-2", set(), {"anonymise": True, **sha})[0][1]
    )
    assert SETUP.preflight(False, True, "us-east-2", set(), {"anonymise": "yes"})[0][0] == "FAIL"
    # the commands are the CLI's, with the data lake's region and never a bucket name
    cmds = SETUP.commands("us-east-2")
    assert cmds[0] == f"{CLI} data anonymise-stage --dir <folder>" and f"{CLI} smoke" in cmds
    assert f"{CLI} data anonymise-upload --dir <folder> --src-region us-east-2" in cmds
    assert not any("s3://" in c for c in cmds)


def _models_tree(tmp_path):
    """A copy of what bin/anonymise-models.sh uses, with pins of the served images and of "model <file>" contents."""
    repo = tmp_path / "repo"
    for rel in (
        "bin/anonymise-models.sh",
        "bin/lib/anonymise_setup.py",
        "bin/lib/checklist.py",
        *CONFIG_FILES,
        "bin/lib/contract.sh",
        "bin/lib/region.sh",
        *CLI_FILES,
    ):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, repo / rel)
    served = tmp_path / "served"
    served.mkdir()
    shas = {}
    for name in pins.ANON_SELFTEST_SHA256:
        (served / name).write_bytes(f"image {name}".encode())
        shas[name] = hashlib.sha256((served / name).read_bytes()).hexdigest()
    model_pins = {f: hashlib.sha256(f"model {f}".encode()).hexdigest() for f in ("face.jit", "lp.jit")}
    (repo / "stacks/pins.py").write_text(
        f"ANON_SELFTEST_SHA256 = {shas!r}\nANON_SELFTEST_REF = {'c' * 40!r}\nANON_MODEL_SHA256 = {model_pins!r}\n"
    )
    log = tmp_path / "aws.log"
    env = fake_aws_env(tmp_path, f'echo "$*" >> "{log}"\ncase "$1 $2" in "ssm get-parameter") echo lake ;; esac\n')
    write_exe(tmp_path / "bin", "curl", f'cp "{served}/$(basename "$3")" "$2"\n')  # curl -fsSLo <file> <url>
    env["PATH"] = f"{env['PATH'].split(':', 1)[0]}:{os.path.dirname(sys.executable)}:{os.environ['PATH']}"
    env["PAI_CDK_JSON"] = str(repo / "cdk.json")  # the copy's own cdk.json, which the test writes
    models = tmp_path / "models"
    models.mkdir()
    return repo, env, log, models


def test_anonymise_stage_and_upload_check_every_file_then_copy_the_four(tmp_path):
    repo, env, log, models = _models_tree(tmp_path)

    def run(cmd, **extra):
        return subprocess.run(
            ["bash", str(repo / "bin/anonymise-models.sh"), cmd],
            capture_output=True,
            text=True,
            env={**env, "DIR": str(models), **extra},
            timeout=60,
        )

    # no models yet: the error says where they come from
    r = run("stage")
    assert r.returncode == 2 and SETUP.FORM in r.stderr and "face.jit" in r.stderr
    for f in SETUP.MODELS:
        (models / f).write_bytes(f"model {f}".encode())
    # upload refuses before stage fetched the self-test images
    r = run("upload")
    assert r.returncode == 2 and f"{CLI} data anonymise-stage" in r.stderr and not log.exists()
    # models that match the pins need only the gate
    r = run("stage")
    assert r.returncode == 0, r.stderr
    assert (
        r.stdout.split("pai.toml (next to the other settings):\n")[1].split("\n\n")[0]
        == "  [stages.anonymise] enabled = true"
    )
    assert not log.exists()
    # other files, no override: it stops and gives the override line
    (models / "lp.jit").write_bytes(b"another lp model")
    lp = hashlib.sha256(b"another lp model").hexdigest()
    r = run("stage")
    assert r.returncode == 2 and "Meta has published new files" in r.stderr and "download it again" in r.stderr
    assert f'[stages.anonymise] lp_sha256 = "{lp}"' in r.stderr and "face_sha256" not in r.stderr
    assert "pai.toml (next to" not in r.stdout
    # that override passes. One that differs stops (the job would refuse the model)
    (repo / "cdk.json").write_text(json.dumps({"context": {"anonymiseLpSha256": lp}}))
    r = run("stage")
    assert r.returncode == 0 and "  [stages.anonymise] enabled = true\n" in r.stdout, r.stderr
    (repo / "cdk.json").write_text(json.dumps({"context": {"anonymiseFaceSha256": "0" * 64, "anonymiseLpSha256": lp}}))
    r = run("stage")
    assert r.returncode == 2 and "differs: anonymiseFaceSha256" in r.stderr
    (repo / "cdk.json").unlink()
    (models / "lp.jit").write_bytes(b"model lp.jit")
    # a changed self-test image is refused
    (models / "test_lp_image.png").write_bytes(b"not the pinned image")
    assert "pinned" in run("stage").stderr
    (models / "test_lp_image.png").unlink()
    assert run("stage").returncode == 0
    # DRY_RUN copies nothing
    r = run("upload", DRY_RUN="1")
    assert r.returncode == 0 and r.stdout.count("[dry-run] aws s3 cp") == 4
    assert not [x for x in log.read_text().splitlines() if x.startswith("s3 cp")]
    r = run("upload")
    assert r.returncode == 0, r.stderr
    keys = [x.split()[-3] for x in log.read_text().splitlines() if x.startswith("s3 cp")]
    assert keys == [f"s3://lake/{SETUP.PREFIX}{f}" for f in SETUP.FILES]
    # both stacks deploy in the data lake's region: the gate's read denies are on the data lake
    assert r.stdout.splitlines()[-1] == SETUP.next_line(env["REGION"])
    assert f"infra deploy PhysicalAiAutoDataLake PhysicalAiAutoIngest --region {env['REGION']}" in r.stdout
    assert "--yes" not in r.stdout


def test_the_ingest_gpu_queues_take_on_demand_first(full_asm):
    # Batch moves a job to the next compute environment only at the first's maximum, not when it has no capacity:
    # with Spot first, a job waits RUNNABLE while Spot has none. So each GPU job's machine submits to the on-demand
    # queue first, then to the Spot queue, where Batch cancels a job that waits for capacity
    res = dict(full_asm.resources("PhysicalAiAutoIngest", "AWS::Batch::JobQueue"))
    queues = {cfn.base_id(lid): q for lid, q in res.items() if lid.startswith(("AnonymiseQueue", "CaptionQueue"))}
    assert set(queues) == {"AnonymiseQueue", "AnonymiseQueueSpot", "CaptionQueue", "CaptionQueueSpot"}

    def ces(q):
        order = sorted(q["Properties"]["ComputeEnvironmentOrder"], key=lambda o: o["Order"])
        return [
            cfn.base_id(c["Ref"] if "Ref" in c else c["Fn::GetAtt"][0])
            for c in (o["ComputeEnvironment"] for o in order)
        ]

    for job, machine in (("Anonymise", "pai-auto-anonymise"), ("Caption", "pai-auto-caption")):
        assert (ces(queues[f"{job}Queue"]), ces(queues[f"{job}QueueSpot"])) == ([f"{job}CeOnDemand"], [f"{job}CeSpot"])
        for qid in (f"{job}Queue", f"{job}QueueSpot"):
            (limit,) = queues[qid]["Properties"]["JobStateTimeLimitActions"]
            assert (limit["Reason"], limit["State"], limit["Action"]) == (
                "CAPACITY:INSUFFICIENT_INSTANCE_CAPACITY",
                "RUNNABLE",
                "CANCEL",
            ), qid
        sm = cfn.state_machines(full_asm, "PhysicalAiAutoIngest")[machine]
        states = sm["asl"]["States"]
        assert states[f"{job}Init"]["Next"] == f"{job}OnDemandQueue"
        assert states[f"{job}OnDemandCapacity?"]["Choices"][0]["Next"] == f"{job}SpotQueue"
        # each token rendered in its JSON string: a JobQueue is "${<queue>.JobQueueArn}"
        parts = sm["props"]["DefinitionString"]["Fn::Join"][1]
        asl = json.loads("".join(p if isinstance(p, str) else json.dumps(cfn.render(p))[1:-1] for p in parts))
        rendered = dict(cfn.iter_states(asl))
        queue_of = {
            s: cfn.base_id(re.match(r"\$\{(\w+)\.", rendered[s]["Parameters"]["JobQueue"]).group(1))
            for s in (f"{job}OnDemand", f"{job}Spot")
        }
        assert queue_of == {f"{job}OnDemand": f"{job}Queue", f"{job}Spot": f"{job}QueueSpot"}
