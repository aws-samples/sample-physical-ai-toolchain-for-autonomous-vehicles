"""`launch nurec-serve` (scripts/run_nurec_serve.sh): the NuRec render service (docs/design/byo-models.md D15)."""

from __future__ import annotations

import json
import math
import re
import shlex
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

import cfn
from helpers import (
    ALPASIM_PIN,
    CLI,
    OWN_SCENE_UUID,
    alpasim_clone,
    claim_stub,
    load_module,
    pins_env,
    stage_sandbox,
    write_exe,
    write_pins_env,
)
from sfn_fakes import FakeEc2, FakeS3, use, validate
from stacks import base_stack, layout, pins
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
RUNNER = ROOT / "scripts/run_nurec_serve.sh"
TOOLS = ROOT / "scripts/nurec_serve"
client = load_module("nurec_serve_client", TOOLS / "client_example.py")
scenes = load_module("nurec_serve_scenes", TOOLS / "scenes.py")
B = "gpu-bucket"
RR = layout.new_run_id(ms=1_800_000_000_000, rnd=3)  # the service's run
NR = layout.new_run_id(ms=1_800_000_000_000, rnd=4)  # the NuRec run of its scene
CLIP = "0a1b2c3d-0000-4000-8000-000000000001"  # a made-up PhysicalAI-AV clip ID
ECR = "123456789012.dkr.ecr.us-east-2.amazonaws.com"  # the aws stub's account and region


def _var(name: str) -> str:
    """The value of NAME=<value> in the runner."""
    return re.search(rf"\b{name}=(\S+)", RUNNER.read_text()).group(1)


# --- the stage, its values and its grant -----------------------------------------------------------------------------
def test_the_stage_runs_on_the_alpasim_template_and_role_and_writes_only_its_folder():
    st = S.STAGES["nurec-serve"]
    assert (st["lt"], st["role"], st["backends"], st["ngc_key"]) == ("alpasim", "alpasim", ["ec2"], False)
    assert S.HF_REPOS["nurec-serve"] == () and "nurec-serve" in layout.RUN_DIRS["artifacts"]
    assert base_stack.RUNS_WRITE_PREFIXES["nurec-serve"] == ["runs/stage=nurec-serve/*"]
    assert "nurec-serve" in base_stack.ALPASIM_INSTANCE_WRITE_STAGES


@pytest.mark.parametrize(
    "params,error",
    [
        ({"NUREC_RUNS": ",".join(layout.new_run_id(ms=1_800_000_000_000, rnd=i) for i in range(5))}, "up to 4"),
        ({"NUREC_RUNS": f"{NR},{NR}"}, "up to 4 different"),
        ({"NUREC_RUN": NR, "IDLE_MINUTES": "3"}, r"IDLE_MINUTES='3' must be an integer in \[5, 240\]"),
        ({"NUREC_RUN": NR, "HOURS": "5"}, "HOURS=5 does not fit the billing guard of 300 minutes"),
        ({"NUREC_RUN": NR, "NUREC_RUNS": NR}, "exactly one of NUREC_RUN"),
    ],
)
def test_validate_refuses_before_a_launch(params, error):
    with pytest.raises(S.InvalidInput, match=error):
        S.validate_params("nurec-serve", params)


def test_the_hours_fit_the_deployments_billing_guard(monkeypatch):
    """HOURS takes the setup and the runner's margin out of the effective guard ([stages.nurec-serve] guard_min)."""
    assert S.validate_params("nurec-serve", {"NUREC_RUN": NR, "HOURS": "4"})["HOURS"] == "4"
    monkeypatch.setenv(S.CONTEXT_ENV, json.dumps({S.guard_key("nurec-serve"): 600}))
    assert S.validate_params("nurec-serve", {"NUREC_RUN": NR, "HOURS": "9"})["HOURS"] == "9"
    with pytest.raises(S.InvalidInput, match="HOURS=10 does not fit the billing guard of 600 minutes"):
        S.validate_params("nurec-serve", {"NUREC_RUN": NR, "HOURS": "10"})
    # without HOURS the guard must leave one hour of service after the setup: a shorter one would serve nothing
    monkeypatch.setenv(S.CONTEXT_ENV, json.dumps({S.guard_key("nurec-serve"): 60}))
    with pytest.raises(S.InvalidInput, match="leaves less than one hour of service"):
        S.validate_params("nurec-serve", {"NUREC_RUN": NR})
    monkeypatch.setenv(S.CONTEXT_ENV, json.dumps({S.guard_key("nurec-serve"): 60 + S.NUREC_SERVE_SETUP_MIN + 20}))
    assert S.validate_params("nurec-serve", {"NUREC_RUN": NR})["NUREC_RUN"] == NR


def test_validate_needs_the_deployed_runner(sfn_env):
    use(FakeEc2(), FakeS3(scripts=()))
    with pytest.raises(
        S.InvalidInput, match="scripts/nurec_serve/scenes.py differs from this checkout: deploy PhysicalAiAutoBase"
    ):
        validate("nurec-serve", "ec2", {"NUREC_RUN": NR})


def test_one_value_of_each_limit_in_stages_the_runner_and_the_client():
    assert int(_var("PORT")) == S.NUREC_SERVE_PORT == client.PORT
    assert int(_var("MAX_SCENES")) == S.NUREC_SERVE_MAX_SCENES
    assert (int(_var("IDLE_LO")), int(_var("IDLE_HI"))) == S.NUREC_SERVE_IDLE_RANGE


def test_the_metadata_service_drop_is_the_rule_of_a_driver_plugin_run():
    rule = re.compile(r"^\s*\w*IMDS_RULE=\((.*)\)$", re.M)
    plugin = rule.search((ROOT / "scripts/driver_plugin.sh").read_text()).group(1).split()
    serve = rule.search(RUNNER.read_text()).group(1).split()
    assert serve == [("pai-nurec-serve" if w == "pai-driver-plugin" else w) for w in plugin]


def test_the_guard_denies_the_start():
    guard = load_module("agent_guard", ROOT / "tools/agent_guard.py")
    hits = guard.decide(f"{CLI} launch nurec-serve --nurec-run {NR} --yes", cwd=str(ROOT), desktop=False)
    assert hits


# --- AlpaSim at the pin ---------------------------------------------------------------------------------------------
def _pinned():
    clone = alpasim_clone()
    if clone is None:
        pytest.skip(f"no local AlpaSim clone with {ALPASIM_PIN[:12]} (set ALPASIM_CLONE); nothing is fetched")

    def show(p: str) -> str:
        return subprocess.run(
            ["git", "-C", str(clone), "show", f"{ALPASIM_PIN}:{p}"], capture_output=True, text=True, check=True
        ).stdout

    return show


def test_the_renderer_is_alpasims_renderer_service_at_the_pin():
    """Our image is built from source, at the release that AlpaSim names."""
    show = _pinned()
    base = yaml.safe_load(show("src/wizard/configs/base_config.yaml"))
    topo = yaml.safe_load(show("src/wizard/configs/topology/1gpu.yaml"))
    svc, defines = base["services"]["renderer"], {**base["defines"], **topo["defines"]}
    words = []
    for item in svc["command"]:
        item = re.sub(r"\$\{defines\.(\w+)\}", lambda m: str(defines[m[1]]), str(item))
        words += item.replace("{port}", str(S.NUREC_SERVE_PORT)).replace("{sceneset}", ".").split()
    text = RUNNER.read_text()
    cmd = re.search(r"^RENDERER_CMD=\((.*?)\)$", text, re.M | re.S).group(1)
    assert shlex.split(cmd.replace("$PORT", str(S.NUREC_SERVE_PORT))) == words
    run = re.search(r"sudo docker run -d (.*?)\|\| fail", text, re.S).group(1)
    assert re.findall(r"-e (\S+)", run) == svc["environments"]
    assert {m.split(":")[1] for m in svc["volumes"]} == set(re.findall(r'-v "?\$[\w/{}-]+"?:(/mnt/[\w-]+):ro', run))
    release = pins.cache_manifest()["nurec_images"]["release"]
    assert svc["image"].rsplit(":", 1)[1].startswith(release + "."), (svc["image"], release)


def test_the_client_names_only_messages_fields_and_calls_of_the_pinned_protos():
    show = _pinned()
    protos = show("src/grpc/alpasim_grpc/v0/sensorsim.proto") + show("src/grpc/alpasim_grpc/v0/common.proto")
    code = (TOOLS / "client_example.py").read_text()
    for call in re.findall(r"api\.(\w+)\(", code):
        assert re.search(rf"\brpc {call} \(", protos), call
    for msg, fields in re.findall(r"\b(?:ss|common)\.(\w+)\((.*?)\)", code, re.S):
        assert re.search(rf"\bmessage {msg} \{{", protos) or re.search(rf"\b{msg} = \d+;", protos), msg
        for f in re.findall(r"(\w+)=", fields):
            assert re.search(rf"\b{f} = \d+;", protos), (msg, f)
    for f in ("rig_to_camera", "intrinsics", "logical_id", "resolution_h", "resolution_w", "image_bytes"):
        assert re.search(rf"\b{f} = \d+;", protos), f
    # the renderer loads a scene only from a request's headers, else its scene list is empty
    headers = show("src/utils/alpasim_utils/scene_artifact_headers.py")
    assert f'"{client.SCENE_URL_HEADER}"' in headers and f'"{client.SCENE_ID_HEADER}"' in headers
    assert code.count("metadata=md") == len(re.findall(r"api\.(\w+)\(", code))


# --- the client example's pose math (AlpaSim's composition and interpolation) ---------------------------------------
def _yaw(deg: float) -> tuple:
    return (math.cos(math.radians(deg) / 2), 0.0, 0.0, math.sin(math.radians(deg) / 2))


# 1.5 m ahead of the rear axle, 1.2 m up, in an NCore camera's optical frame: camera +z = rig +x, +x = rig -y,
# +y = rig -z
FRONT = ((1.5, 0.0, 1.2), (0.5, -0.5, 0.5, -0.5))


def _close(a, b, tol=1e-6) -> bool:
    return all(abs(x - y) < tol for x, y in zip(a, b))


def test_the_camera_pose_is_the_rig_pose_then_rig_to_camera():
    assert _close(client.rotate(FRONT[1], client.OPTICAL_AXIS), (1, 0, 0))
    assert _close(client.rotate(FRONT[1], (1, 0, 0)), (0, -1, 0)) and _close(
        client.rotate(FRONT[1], (0, 1, 0)), (0, 0, -1)
    )
    rig = ((10.0, 5.0, 0.0), _yaw(90))  # the rig heads along the local +y
    pos, q = client.camera_pose(rig, FRONT)
    assert _close(pos, (10.0, 6.5, 1.2))  # 1.5 m ahead of the rig, along its heading
    assert _close(client.rotate(q, client.OPTICAL_AXIS), (0, 1, 0))


def test_a_rolling_shutter_frame_of_a_moving_rig_has_two_poses_at_its_own_times():
    path = [(0, ((0.0, 0.0, 0.0), _yaw(0))), (1_000_000, ((10.0, 0.0, 0.0), _yaw(10)))]  # 10 m/s, turning
    start, end = client.frame_poses(path, FRONT, 500_000, 530_000)
    yaw = math.radians(5)  # halfway: 5 m and 5°, the camera 1.5 m ahead along that heading
    assert _close(start[0], (5 + 1.5 * math.cos(yaw), 1.5 * math.sin(yaw), 1.2))
    assert abs(end[0][0] - start[0][0] - 0.3) < 0.01  # 0.3 m in the 30 ms of the exposure
    assert not _close(start[1], end[1])  # and a turn of 0.3°
    assert client.frame_times(0, 1_000_000, 50, 100_000, 30_000)[-1] == (900_000, 930_000)  # inside the path
    with pytest.raises(ValueError, match="outside the recorded path"):
        client.interpolate(path, 1_000_001)


@pytest.mark.parametrize("flag", ["--frames", "--every-us", "--shutter-us"])
def test_the_client_takes_only_positive_frame_counts_and_times(tmp_path, flag, capsys):
    """A step of 0 rewrites one frame file, a negative one leaves the path."""
    for bad in ("0", "-100000"):
        with pytest.raises(SystemExit) as e:
            client.main(["--alpasim", str(tmp_path), "--out", str(tmp_path), flag, bad])
        assert e.value.code == 2 and "is not above 0" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["../x", "a/b", ".hidden", "", "camera\nfront"])
def test_a_camera_name_of_the_answer_cannot_write_outside_the_output_folder(tmp_path, name):
    assert client.camera_dir(tmp_path, "camera_front_wide_120fov") == tmp_path / "camera_front_wide_120fov"
    with pytest.raises(ValueError, match="not a name"):
        client.camera_dir(tmp_path, name)


# --- operator data only (scripts/nurec_serve/scenes.py) -----------------------------------------------------------
def _nurec_record(rid: str, **params) -> dict:
    return {"stage": "nurec", "run_id": rid, "inputs": [], "params": params, "parents": []}


def test_only_operator_data_is_served_and_an_unreadable_record_is_refused():
    own = _nurec_record(NR)
    own["inputs"] = [{"name": "dataset", "uri": f"s3://{B}/datasets/own-drive/"}]
    docs = {f"s3://{B}/{layout.run_prefix('nurec', NR, 'artifacts')}run.json": own}
    read = scenes.walk_read(B, "us-east-2", fetch=lambda uri, region: docs.get(uri))
    assert scenes.refusal(NR, read) is None
    docs[f"s3://{B}/{layout.run_prefix('nurec', NR, 'artifacts')}run.json"] = _nurec_record(NR, clip_id=CLIP)
    read = scenes.walk_read(B, "us-east-2", fetch=lambda uri, region: docs.get(uri))
    assert f"clip:{CLIP}" in scenes.refusal(NR, read)
    missing = scenes.walk_read(B, "us-east-2", fetch=lambda uri, region: None)
    assert "no register record and no run.json" in scenes.refusal(NR, missing)  # fail closed
    assert "not a run ID" in scenes.refusal("../x", missing)
    # a record that names no data says nothing of its source
    docs[f"s3://{B}/{layout.run_prefix('nurec', NR, 'artifacts')}run.json"] = _nurec_record(NR)
    read = scenes.walk_read(B, "us-east-2", fetch=lambda uri, region: docs.get(uri))
    assert "name no input" in scenes.refusal(NR, read)


_PLAN_AWS = f"""echo "$*" >> "$HOME/aws.log"
case "$*" in
  *"ssm get-parameter"*artifacts/bucket*) echo {B} ;;
  *"ssm get-parameter"*) echo "An error occurred (ParameterNotFound) when calling GetParameter" >&2; exit 254 ;;
  *"s3 cp s3://{B}/{layout.run_prefix("nurec", NR, "artifacts")}run.json -"*) cat "$HOME/nurec-run.json" ;;
  *) echo "unexpected: $*" >&2; exit 1 ;;
esac
"""


@pytest.mark.parametrize("confidential", [False, True])
def test_the_plan_refuses_a_scene_of_physicalai_av_and_prints_the_port_forward(tmp_path, confidential):
    """The check runs before both launch paths (ORCH=0 here)."""
    repo, env = stage_sandbox(tmp_path, _PLAN_AWS, extra=("scripts/nurec_serve",))
    rec = _nurec_record(NR, **({"clip_id": CLIP} if confidential else {}))
    rec["inputs"] = [{"name": "dataset", "uri": f"s3://{B}/datasets/own-drive/"}]
    (tmp_path / "nurec-run.json").write_text(json.dumps(rec))
    r = subprocess.run(
        ["bash", str(repo / "bin/pipeline-run.sh"), "stage", "nurec-serve"],
        capture_output=True,
        text=True,
        timeout=60,
        env={**env, "NUREC_RUN": NR, "ORCH": "0", "DRY_RUN": "1"},
    )
    if confidential:
        assert r.returncode != 0 and "takes scenes of operator data only" in r.stderr, r.stderr
        assert f"clip:{CLIP}" in r.stdout, r.stdout
        assert "port forward" not in r.stdout
    else:
        assert r.returncode == 0 and f"operator data: nurec/{NR}" in r.stdout, r.stdout + r.stderr
        # runs forward finds the run's instance (the runner reads none)
        assert S.serve_forward("us-east-2") in r.stdout and "runs forward nurec-serve/<run-id>" in r.stdout


@pytest.mark.parametrize("runs,said", [(f"{NR},{NR}", "named twice"), (f"nurec/{NR}", "not a nurec run ID")])
def test_the_plan_tells_a_bad_run_list_from_a_refused_scene(tmp_path, runs, said):
    """A bad argument of the check (exit 2), not a refused PhysicalAI-AV scene."""
    repo, env = stage_sandbox(tmp_path, _PLAN_AWS, extra=("scripts/nurec_serve",))
    r = subprocess.run(
        ["bash", str(repo / "bin/pipeline-run.sh"), "stage", "nurec-serve"],
        capture_output=True,
        text=True,
        timeout=60,
        env={**env, "NUREC_RUNS": runs, "ORCH": "0", "DRY_RUN": "1"},
    )
    assert r.returncode != 0 and said in r.stderr and "fix the nurec runs" in r.stderr, r.stderr
    assert "operator data only" not in r.stderr


@pytest.mark.parametrize("in_ecr", [True, False])
def test_the_step_functions_plan_stops_without_the_nurec_run_image(tmp_path, in_ecr):
    """The refusal names the fill (bin/lib/nurec_images.sh)."""
    tag = pins.value("NUREC_SRC_REF")[:12]
    missing = (
        'echo "An error occurred (ImageNotFoundException) when calling the DescribeImages operation" >&2; exit 254'
    )
    aws = _PLAN_AWS.replace(
        '  *"ssm get-parameter"*) echo',
        '  *"ssm get-parameter"*nurec-serve-stage-state-machine-arn*) '
        "echo arn:aws:states:us-east-2:123456789012:stateMachine:pai-auto-stage-nurec-serve ;;\n"
        '  *"ecr describe-images --region us-east-2 --repository-name pai-auto/cache/nurec-run --image-ids '
        f'imageTag={tag}"*) {":" if in_ecr else missing} ;;\n'
        '  *"ssm get-parameter"*) echo',
    )
    extra = (
        "scripts/nurec_serve",
        "stacks/pins.py",
        "pins",
        "requirements.txt",
        "requirements-dev.txt",
        "scripts/scenario/Dockerfile",  # the cache manifest names the scenario image by these files
        "scripts/scenario/requirements.txt",
    )
    repo, env = stage_sandbox(tmp_path, aws, extra=extra)
    rec = _nurec_record(NR)
    rec["inputs"] = [{"name": "dataset", "uri": f"s3://{B}/datasets/own-drive/"}]
    (tmp_path / "nurec-run.json").write_text(json.dumps(rec))
    r = subprocess.run(
        ["bash", str(repo / "bin/pipeline-run.sh"), "stage", "nurec-serve"],
        capture_output=True,
        text=True,
        timeout=60,
        env={**env, "NUREC_RUN": NR, "ORCH": "1", "DRY_RUN": "1"},
    )
    assert "ecr describe-images" in (tmp_path / "aws.log").read_text()
    if in_ecr:
        assert r.returncode == 0 and "[dry-run] aws stepfunctions start-execution" in r.stdout, r.stdout + r.stderr
    else:
        assert r.returncode != 0 and f"pai-auto/cache/nurec-run:{tag}" in r.stderr, r.stdout + r.stderr
        assert "cache fill --fill nurec" in r.stderr and "start-execution" not in r.stdout


# --- the runner against stubs -----------------------------------------------------------------------------------------
# FAKE_NUREC_IMAGE=0 empties ECR. ss shows a connection for $FAKE_CONN samples. date +%s steps $FAKE_STEP s per read.
FAKE_AWS = r"""
echo "aws $*" >> "$CALLS"
loc() { local u="${1#s3://}"; echo "$FAKE_S3/$u"; }
case "$1 $2" in
  "s3 cp")
    src="$3" dst="$4"
    if [[ "$src" == s3://* ]]; then s=$(loc "$src")
      [ -f "$s" ] || { echo "An error occurred (404) when calling the HeadObject operation: Not Found" >&2; exit 1; }
    else s="$src"; fi
    [ "$dst" = - ] && { cat "$s"; exit 0; }
    if [[ "$dst" == s3://* ]]; then d=$(loc "$dst"); else d="$dst"; fi
    [ "$s" = - ] && { mkdir -p "$(dirname "$d")"; cat > "$d"; exit 0; }
    mkdir -p "$(dirname "$d")" && cp "$s" "$d" ;;
  "s3 ls")
    p=$(loc "$3"); [ -d "$p" ] || exit 1
    (cd "$FAKE_S3/$B" && find "${3#s3://$B/}" -type f) | while read -r k; do echo "2026-01-01 00:00:00 9 $k"; done ;;
  "s3api list-objects-v2")
    [ -d "$FAKE_S3/$4/$6" ] && [ -n "$(find "$FAKE_S3/$4/$6" -type f | head -n 1)" ] && echo '{"Contents": [{"Key": "k"}]}' \
      || echo '{}' ;;
  "sts get-caller-identity") echo 123456789012 ;;
  "ecr describe-images") [ "${FAKE_NUREC_IMAGE:-1}" = 1 ] \
      || { echo "An error occurred (ImageNotFoundException) when calling the DescribeImages operation" >&2; exit 254; } ;;
  "ecr get-login-password") echo ecr-token ;;
  *) exit 2 ;;
esac
"""
FAKE_DOCKER = r"""
echo "docker $*" >> "$CALLS"
case "$*" in
  login*) cat > /dev/null ;;
  "inspect -f {{.State.Pid}}"*) echo 4242 ;;
  "inspect -f {{.State.Running}}"*) echo "${FAKE_RUNNING:-true}" ;;
  "port "*) echo "${FAKE_PUBLISH:-50051/tcp -> 127.0.0.1:50051}" ;;
  "logs "*) echo "the renderer's log" ;;
  *"169.254.169.254"*) exit "${FAKE_IMDS_RC:-0}" ;;   # the IMDS probe from a bridge container: 3 = reachable
  "run -d"*) echo 0123456789ab ;;
esac
exit 0
"""
FAKE_SS = r"""
echo "ss $*" >> "$CALLS"
case "$*" in
  *-Hltn*) echo "LISTEN 0 4096 ${FAKE_LISTEN:-127.0.0.1}:50051 0.0.0.0:*" ;;
  *established*)
    n=$(cat "$STATE/samples" 2>/dev/null || echo 0); echo $((n + 1)) > "$STATE/samples"
    [ "$n" -lt "${FAKE_CONN:-0}" ] && echo "ESTAB 0 0 127.0.0.1:40000 127.0.0.1:50051" ;;
esac
exit 0
"""
FAKE_DATE = r"""
if [ "$*" = +%s ]; then
  t=$(cat "$STATE/clock" 2>/dev/null || echo 1800000000); echo "$t"; echo $((t + ${FAKE_STEP:-10})) > "$STATE/clock"
else
  exec /bin/date "$@"
fi
"""


def _usdz(path: Path, scene_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "metadata.yaml", f"scene_id: {scene_id}\nuuid: {OWN_SCENE_UUID}\ntime_range:\n  start: 0\n  end: 20000000\n"
        )
        z.writestr("rig_trajectories.json", json.dumps({"rig_trajectories": []}))
        z.writestr("sequence_tracks.json", "{}")


def _sandbox(tmp_path: Path, record: dict, **env) -> tuple[dict, Path, Path]:
    bindir, s3, state = tmp_path / "bin", tmp_path / "s3", tmp_path / "state"
    for d in (bindir, s3, state):
        d.mkdir(parents=True)
    write_exe(bindir, "aws", FAKE_AWS)
    write_exe(bindir, "docker", FAKE_DOCKER)
    write_exe(bindir, "ss", FAKE_SS)
    write_exe(bindir, "nsenter", 'echo "nsenter $*" >> "$CALLS"; echo "LISTEN 0 4096 0.0.0.0:50051 0.0.0.0:*"\n')
    write_exe(bindir, "date", FAKE_DATE)
    write_exe(bindir, "nvidia-smi", 'echo "${FAKE_DRIVER:-580.95.05}"\n')
    write_exe(bindir, "sudo", 'while [[ "${1:-}" == -* ]]; do shift; done; exec env "$@"\n')
    write_exe(bindir, "timeout", 'shift; exec "$@"\n')
    write_exe(
        bindir,
        "sha256sum",
        f'"{sys.executable}" -c "import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest(), sys.argv[1])" "$1"\n',
    )
    write_exe(bindir, "python3", f'exec "{sys.executable}" "$@"\n')
    write_exe(bindir, "iptables", 'echo "iptables $*" >> "$CALLS"; [ "$1" != -C ]\n')
    write_exe(bindir, "shutdown", 'echo "shutdown $*" >> "$CALLS"\n')
    write_exe(bindir, "sleep", '[ "$1" != 60 ]\n')  # ends the log sync's minute loop, passes the serve loop's 10 s
    code = s3 / B / "code/scripts"
    for src, name in (
        ("scripts/run_paths.sh", "run_paths.sh"),
        ("stacks/layout.py", "layout.py"),
        ("scripts/lineage/run_manifest.sh", "lineage/run_manifest.sh"),
        ("scripts/lineage/run_manifest.py", "lineage/run_manifest.py"),
        ("scripts/lineage/sources.py", "lineage/sources.py"),
        ("scripts/nurec_serve/scenes.py", "nurec_serve/scenes.py"),
        ("scripts/own_scene.sh", "own_scene.sh"),
        ("scripts/nurec_images.sh", "nurec_images.sh"),
        ("scripts/usdz_add_flat_ground.py", "usdz_add_flat_ground.py"),
        ("scripts/scene_edit_usdz.py", "scene_edit_usdz.py"),
    ):
        (code / name).parent.mkdir(parents=True, exist_ok=True)
        (code / name).write_bytes((ROOT / src).read_bytes())
    write_pins_env(code / "pins.env")
    claim_stub(code)
    nr = s3 / B / layout.run_prefix("nurec", NR, "artifacts")
    _usdz(nr / "output/a/artifacts/last.usdz", "own-scene-a")
    (nr / "run.json").write_text(json.dumps(record))
    calls = tmp_path / "calls.log"
    calls.write_text("")
    base = {
        "PATH": f"{bindir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "CALLS": str(calls),
        "FAKE_S3": str(s3),
        "STATE": str(state),
        "B": B,
        "BUCKET": B,
        "RUN_ID": RR,
        "UD_GUARD_MIN": "300",
        "NUREC_RUN": NR,
        "IDLE_MINUTES": "5",
        "GROUND": "none",  # flat ground needs a whole scene (tests/test_usdz_flat_ground.py)
        "PAI_SCRATCH": str(tmp_path / "scratch"),
        "AWS_DEFAULT_REGION": "us-east-2",
    }
    return {**base, **env}, s3 / B / layout.run_prefix("nurec-serve", RR, "artifacts"), calls


def _run(env: dict) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(RUNNER)], env=env, capture_output=True, text=True, timeout=180)


def _own() -> dict:
    rec = _nurec_record(NR)
    rec["inputs"] = [{"name": "dataset", "uri": f"s3://{B}/datasets/own-drive/"}]
    return rec


def test_runner_serves_on_the_loopback_without_imds_or_secret_until_its_idle_stop(tmp_path):
    """The metadata-service drop is checked before the renderer starts."""
    e, out, calls = _sandbox(tmp_path, _own(), FAKE_CONN="3")
    r = _run(e)
    log = calls.read_text().splitlines()
    assert r.returncode == 0 and "SUCCESS: served own-scene-a" in r.stdout and "stop: idle" in r.stdout, r.stdout[
        -3000:
    ]
    image = f"{ECR}/pai-auto/cache/nurec-run:{pins_env()['PIN_NUREC_SRC_REF'][:12]}"
    at = {k: next(i for i, line in enumerate(log) if line.startswith(k)) for k in ("docker login", "docker pull")}
    assert (
        log[at["docker login"]] == f"docker login --username AWS --password-stdin {ECR}"
        and "nvcr.io" not in calls.read_text()
    )
    assert log[at["docker pull"]] == f"docker pull -q {image}" and not [c for c in log if "secretsmanager" in c]
    run = [i for i, line in enumerate(log) if line.startswith("docker run -d ")]
    drop = [i for i, line in enumerate(log) if line.startswith("iptables -I DOCKER-USER -d 169.254.169.254/32")]
    probe = [
        i
        for i, line in enumerate(log)
        if line.startswith(f"docker run --rm --network bridge --entrypoint python3 {image} ")
    ]
    assert len(run) == 1 and drop and probe and at["docker login"] < at["docker pull"] < drop[0] < probe[0] < run[0]
    words = shlex.split(log[run[0]])
    assert [words[i + 1] for i, w in enumerate(words) if w == "-p"] == ["127.0.0.1:50051:50051"]
    mounts = [words[i + 1] for i, w in enumerate(words) if w == "-v"]
    assert [m.split(":", 1)[1] for m in mounts] == ["/mnt/nre-data:ro", "/mnt/ego-hoods:ro"]
    assert sorted(p.name for p in Path(mounts[0].split(":")[0]).rglob("*") if p.is_file()) == ["scene.usdz"]
    assert image in words and "NGC" not in log[run[0]] and "SECRET" not in log[run[0]] and "--privileged" not in words
    assert "--security-opt" in words and "--network" in words and words[words.index("--network") + 1] == "bridge"
    serve = json.loads((out / "serve.json").read_text())
    assert (serve["state"], serve["end_reason"], serve["port"], serve["connections_peak"]) == (
        "ended",
        "idle",
        50051,
        1,
    )
    assert serve["port_forward"] == S.serve_forward("us-east-2") and serve["image"] == image
    assert serve["scenes"][0]["nurec_run"] == NR and serve["scenes"][0]["scene_id"] == "own-scene-a"
    assert serve["scenes"][0]["scene_url"] == client.SCENE_URL == "/mnt/nre-data/1/scene.usdz"
    assert serve["connected_s"] == 30 and serve["idle_minutes"] == 5
    assert {p.name for p in out.iterdir()} >= {"serve.json", "nurec-serve.log", "renderer.log", "run.json"}
    assert not [p for p in out.rglob("*.png")]
    run_json = json.loads((out / "run.json").read_text())
    assert run_json["params"]["end_reason"] == "idle" and run_json["params"]["port"] == "50051"
    shut = [line for line in log if line.startswith("shutdown")]
    assert shut[0] == "shutdown -h +290" and shut[-1] == "shutdown -h +2", shut


def test_runner_stops_at_its_hours_and_at_the_end_of_the_renderer(tmp_path):
    e, out, _ = _sandbox(tmp_path / "a", _own(), FAKE_CONN="100000", FAKE_STEP="120", HOURS="1")
    r = _run(e)
    assert r.returncode == 0 and "stop: hours" in r.stdout, r.stdout[-2000:]
    assert json.loads((out / "serve.json").read_text())["end_reason"] == "hours"
    e, out, _ = _sandbox(tmp_path / "b", _own(), FAKE_RUNNING="false")
    r = _run(e)
    assert r.returncode == 1 and "FAIL: the renderer ended while it served" in r.stdout, r.stdout[-2000:]
    assert json.loads((out / "serve.json").read_text())["end_reason"] == "renderer"


def test_runner_fails_when_its_setup_used_up_the_billing_guard(tmp_path):
    """A renderer ready 10 minutes or less before the guard serves nothing. UD_GUARD_MIN=21 gives the runner 11
    minutes."""
    e, out, calls = _sandbox(tmp_path, _own(), UD_GUARD_MIN="21")
    r = _run(e)
    assert r.returncode == 1 and "FAIL: no time left to serve" in r.stdout, r.stdout[-2000:]
    assert "] serving " not in r.stdout and not (out / "serve.json").exists()
    assert any(line.startswith("docker rm -f pai-nurec-serve") for line in calls.read_text().splitlines())


@pytest.mark.parametrize(
    "record,env,said",
    [
        (_nurec_record(NR, clip_id=CLIP), {}, "a scene is not operator data"),
        (None, {"FAKE_IMDS_RC": "3"}, "a container still reaches the instance metadata service"),
        (None, {"NUREC_RUNS": NR}, "set only one of NUREC_RUN, NUREC_RUNS"),
        (None, {"IDLE_MINUTES": "1"}, "IDLE_MINUTES must be 5 to 240 minutes"),
        (
            None,
            {"FAKE_DRIVER": "570.172.08"},
            "NVIDIA driver '570.172.08' is below R580",
        ),  # NuRec's skills/nurec/SKILL.md
        # the fill did not build the image
        (None, {"FAKE_NUREC_IMAGE": "0"}, "the NuRec image pai-auto/cache/nurec-run:"),
    ],
)
def test_runner_refuses_before_the_renderer_starts(tmp_path, record, env, said):
    e, out, calls = _sandbox(tmp_path, record or _own(), **env)
    r = _run(e)
    log = calls.read_text()
    assert r.returncode == 1 and f"FAIL: {said}" in r.stdout, r.stdout[-2000:]
    assert "docker run -d" not in log and not (out / "serve.json").exists()
    assert [line for line in log.splitlines() if line.startswith("shutdown")][-1] == "shutdown -h +2"


@pytest.mark.parametrize(
    "env,said",
    [
        ({"FAKE_PUBLISH": "50051/tcp -> 0.0.0.0:50051"}, "the renderer's port is published as"),
        ({"FAKE_LISTEN": "[::]"}, "a listener on port 50051 beyond the loopback: [::]:50051"),  # every IPv6 address
    ],
)
def test_runner_stops_the_renderer_when_its_port_is_open_beyond_the_loopback(tmp_path, env, said):
    e, out, calls = _sandbox(tmp_path, _own(), **env)
    r = _run(e)
    log = calls.read_text().splitlines()
    assert r.returncode == 1 and f"FAIL: {said}" in r.stdout, r.stdout[-2000:]
    started = next(i for i, line in enumerate(log) if line.startswith("docker run -d "))
    assert any(line.startswith("docker rm -f pai-nurec-serve") for line in log[started:])
    assert "] serving " not in r.stdout and not (out / "serve.json").exists()


# --- the client's hash lock -----------------------------------------------------------------------------------------
def test_the_client_lock_holds_the_sets_versions_each_with_its_hashes():
    lock = (TOOLS / "requirements.txt").read_text()
    reqs = dict(re.findall(r"^([a-z0-9_.-]+)==(\S+) \\$", lock, re.M))
    pinned = dict(
        re.findall(
            r"^([a-z0-9_.-]+)==(\S+)$", (ROOT / "pins/pip/nurec-serve-client/requirements.txt").read_text(), re.M
        )
    )
    assert pinned and all(reqs.get(k) == v for k, v in pinned.items()), (pinned, reqs)
    blocks = re.split(r"\n(?=[a-z0-9_.-]+==)", lock.split("\n", 2)[2])
    assert all("--hash=sha256:" in b for b in blocks), "every requirement of the lock has its hashes"
    [rec] = [r for r in pins.records() if r.name == "NUREC_SERVE_CLIENT_LOCK"]
    assert rec.kind == "lock" and rec.value == "scripts/nurec_serve/requirements.txt"
    assert "-r ../../pins/pip/nurec-serve-client/requirements.txt" in (TOOLS / "requirements.in").read_text()
