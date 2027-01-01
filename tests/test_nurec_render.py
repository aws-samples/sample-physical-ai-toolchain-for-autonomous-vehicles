"""`launch nurec-render` (scripts/run_nurec_render.sh): a NuRec scene rendered for a target rig, then the NVIDIA
Harmonizer."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import types
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import cfn
from helpers import (
    CLI,
    claim_stub,
    load_module,
    pins_env,
    run_gpu_types,
    run_gpu_ud_block,
    run_python,
    write_exe,
    write_pins_env,
)
from sfn_fakes import FakeEc2, FakeS3, use, validate
from stacks import base_stack, layout, pins
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
RUNNER = ROOT / "scripts/run_nurec_render.sh"
TOOLS = ROOT / "scripts/nurec_render"
rt = load_module("render_tools", TOOLS / "render_tools.py")
fm = load_module("fetch_models", TOOLS / "fetch_models.py")
B = "gpu-bucket"
FAKE_NGC_ARN = "arn:ngc"  # the runner's SECRET_ARN: FAKE_AWS answers any secret read with ngc-key
# FAKE_AWS's account and region (scripts/nurec_images.sh)
RUN_IMAGE = (
    "123456789012.dkr.ecr.us-east-2.amazonaws.com/pai-auto/cache/nurec-run:" + pins_env()["PIN_NUREC_SRC_REF"][:12]
)
CAM = "camera_front_wide_120fov"


# --- the stage, its guard and its grant ----------------------------------------------------------------------------
def test_stage_runs_on_the_nurec_template_and_role_with_its_guard():
    """The direct launch passes what Step Functions passes (the guard: test_orchestration_backends.py)."""
    st = S.STAGES["nurec-render"]
    assert (st["lt"], st["role"], st["runner"], st["backends"]) == ("nurec", "gpu", "run_nurec_render.sh", ["ec2"])
    assert st["types"] == S.STAGES["nurec"]["types"] == run_gpu_types("nurec-render")
    assert S.guard_minutes("nurec-render", {}) == (st["ud_guard_min"], st["ud_guard_min"] + S.WAIT_MARGIN_MIN)
    assert st["env"] == ["NUREC_RUN", "SCENE_USDZ", "RIG_JSON", "HARMONIZE"]
    passed = re.search(r"\bfor v in ([A-Z_ ]+); do", run_gpu_ud_block("nurec-render"))
    assert passed and passed[1].split() == st["env"], "bin/run-gpu.sh passes the variables of stages.py"


@pytest.mark.parametrize(
    "params,error",
    [
        ({}, "exactly one of NUREC_RUN"),
        (
            {"NUREC_RUN": "01mcc5rm0000000000000000hg", "SCENE_USDZ": f"s3://{B}/runs/x/last.usdz"},
            "exactly one of NUREC_RUN",
        ),
        ({"SCENE_USDZ": f"s3://{B}/runs/x/scene.json"}, "must be a .usdz"),
        ({"NUREC_RUN": "01mcc5rm0000000000000000hg", "HARMONIZE": "off"}, "HARMONIZE"),
        ({"NUREC_RUN": "01mcc5rm0000000000000000hg", "RIG_JSON": f"s3://{B}/datasets/rig.yaml"}, "RIG_JSON"),
    ],
)
def test_validate_refuses_before_a_launch(params, error):
    with pytest.raises(S.InvalidInput, match=error):
        S.validate_params("nurec-render", params)


def test_validate_accepts_a_run_or_a_scene_and_a_rig_under_datasets():
    assert S.validate_params("nurec-render", {"NUREC_RUN": "01mcc5rm0000000000000000hg", "HARMONIZE": "0"}) == {
        "NUREC_RUN": "01mcc5rm0000000000000000hg",
        "HARMONIZE": "0",
    }
    p = S.validate_params(
        "nurec-render",
        {
            "SCENE_USDZ": f"s3://{B}/runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm0000000000000000hg/output/a/artifacts/last.usdz",
            "RIG_JSON": f"s3://{B}/datasets/rigs/target.json",
        },
    )
    S.check_locations("nurec-render", p, B)
    with pytest.raises(S.InvalidInput, match="RIG_JSON must be under"):
        S.check_locations("nurec-render", {"RIG_JSON": f"s3://{B}/runs/x/rig.json"}, B)


def test_validate_needs_the_deployed_nurec_render_runner(sfn_env):
    """Without the deployed runner the instance would start and stop for nothing."""
    use(FakeEc2(), FakeS3(scripts=()))
    with pytest.raises(
        S.InvalidInput, match="scripts/nurec_render/harmonize.py differs from this checkout: deploy PhysicalAiAutoBase"
    ):
        validate("nurec-render", "ec2", {"NUREC_RUN": "01mcc5rm0000000000000000hg"})
    use(FakeEc2(), FakeS3())
    assert validate("nurec-render", "ec2", {"NUREC_RUN": "01mcc5rm0000000000000000hg"})["params"] == {
        "NUREC_RUN": "01mcc5rm0000000000000000hg"
    }


def test_gpu_role_writes_only_the_nurec_render_prefix():
    assert base_stack.RUNS_WRITE_PREFIXES["nurec-render"] == ["runs/stage=nurec-render/*"]
    assert "nurec-render" in base_stack.GPU_INSTANCE_WRITE_STAGES


def test_the_guard_denies_the_start():
    # the CLI runs bin/pipeline-run.sh (tests/test_cli_safety.py)
    guard = load_module("agent_guard", ROOT / "tools/agent_guard.py")
    hits = guard.decide(
        f"{CLI} launch nurec-render --nurec-run 01mcc5rm0000000000000000hg --yes", cwd=str(ROOT), desktop=False
    )
    assert hits and "billed" in " ".join(h.what for h in hits)


def test_both_launch_paths_refuse_a_guardrail_switch():
    """The Cosmos video guardrail stays on (NVIDIA Open Model License)."""
    refusal = '[ -z "${DISABLE_GUARDRAIL:-}${DISABLE_GUARDRAILS:-}" ] || die '
    sfn = (ROOT / "bin/pipeline-run.sh").read_text().split(";;")
    ec2 = (
        (ROOT / "bin/run-gpu.sh").read_text().split('elif [ "$JOB" = nurec-render ]; then', 1)[1].split("\nelif ", 1)[0]
    )
    assert any(re.search(r"^\s*nurec-render\)", b, re.M) and refusal in b for b in sfn), "bin/pipeline-run.sh"
    assert refusal in ec2, "bin/run-gpu.sh"


# name==version, then its sha256 lines
LOCKED = re.compile(r"^([A-Za-z0-9_.-]+)==\S+(?: \\\n    --hash=sha256:[0-9a-f]{64})+$", re.M)


def test_lock_pins_every_package_with_its_hashes():
    """pip --no-deps installs only the lock, and PyPI lists no dependency of an sdist: the lock must hold what the
    sdists' setup.py require, or the Harmonizer stops at its first import."""
    for f in ("harmonizer-requirements.txt", "harmonizer-build-requirements.txt"):
        text = (TOOLS / f).read_text()
        lines = [l for l in text.splitlines() if l and not l.startswith(("#", "    "))]
        assert lines and len(LOCKED.findall(text)) == len(lines), f
    names = {n.lower() for n in LOCKED.findall((TOOLS / "harmonizer-requirements.txt").read_text())}
    assert not {"torch", "torchvision", "triton", "opencv-python"} & names  # the image's, or the headless one
    sdist_requires = {
        "iopath": {"tqdm", "typing-extensions", "portalocker"},
        "fvcore": {"numpy", "yacs", "pyyaml", "tqdm", "termcolor", "pillow", "tabulate", "iopath"},
    }
    for sdist, needs in sdist_requires.items():
        assert sdist in names and needs <= names, (sdist, sorted(needs - names))
    # transformers imports any installed torchao: upstream's pure-Python wheel, not the image's build (one hash: pip
    # takes only the file whose hash the lock lists)
    torchao = re.search(
        r"^torchao==(\S+)((?: \\\n    --hash=sha256:[0-9a-f]{64})+)$",
        (TOOLS / "harmonizer-requirements.txt").read_text(),
        re.M,
    )
    assert torchao and torchao[2].count("--hash=") == 1, "torchao: one pinned wheel"


# --- host helpers --------------------------------------------------------------------------------------------------
def _rig(tmp_path: Path, model: str = "ftheta") -> Path:
    sensor = {
        "name": "camera:front:wide:120fov",
        "properties": {"Model": model, "width": "1920", "height": "1080"},
        "nominalSensor2Rig_FLU": {"roll-pitch-yaw": [0, 0, 0], "t": [1.5, 0, 1.4]},
    }
    p = tmp_path / "rig.json"
    p.write_text(json.dumps({"rig": {"sensors": [sensor, {"name": "lidar:top"}]}}))
    return p


def test_rig_check_names_the_ftheta_cameras(tmp_path):
    assert rt.rig_cameras(str(_rig(tmp_path))) == [CAM]
    with pytest.raises(rt.ToolError, match="ftheta"):
        rt.rig_cameras(str(_rig(tmp_path, "pinhole")))
    (tmp_path / "bad.json").write_text("{}")
    with pytest.raises(rt.ToolError, match="rig.sensors"):
        rt.rig_cameras(str(tmp_path / "bad.json"))


@pytest.mark.parametrize("layout", ["color/{cam}", "{cam}", "color/{cam}@clip-1"])
def test_collect_renumbers_frames_and_keeps_the_renderer_timestamps(tmp_path, layout):
    d = tmp_path / "render" / layout.format(cam=CAM)
    d.mkdir(parents=True)
    for t in (100_000_033_000, 100_000_000_000, 100_000_066_000):
        (d / f"{t:020d}.png").write_bytes(b"png")
    (d / "timestamps.json").write_text(json.dumps({"frames": [100_000_000_000, 100_000_033_333, 100_000_066_666]}))
    (tmp_path / "render" / f"{CAM}-extra").mkdir()
    (tmp_path / "render" / f"{CAM}-extra" / "render-min.png").write_bytes(b"x")
    got = rt.collect(str(tmp_path / "render"), str(tmp_path / "raw"), str(tmp_path / "ts.json"))
    assert got == {CAM: 3}
    assert sorted(p.name for p in (tmp_path / "raw" / CAM).iterdir()) == ["000000.png", "000001.png", "000002.png"]
    ts = json.loads((tmp_path / "ts.json").read_text())[CAM]
    assert ts["source_names"][0] == f"{100_000_000_000:020d}.png" and ts["fps"] == pytest.approx(30.0, abs=0.01)
    (d / f"{100_000_099_000:020d}.png").symlink_to("/etc/hosts")
    with pytest.raises(rt.ToolError, match="symbolic links"):
        rt.collect(str(tmp_path / "render"), str(tmp_path / "raw2"), str(tmp_path / "ts2.json"))
    assert not (tmp_path / "raw2").exists()
    # NuRec makes out/ itself, and os.walk follows a top link
    (d / f"{100_000_099_000:020d}.png").unlink()
    (tmp_path / "out").symlink_to(tmp_path / "render")
    with pytest.raises(rt.ToolError, match="symbolic link"):
        rt.collect(str(tmp_path / "out"), str(tmp_path / "raw3"), str(tmp_path / "ts3.json"))
    assert not (tmp_path / "raw3").exists()


def test_scene_files_need_a_nurec_rig(tmp_path):
    z = tmp_path / "s.usdz"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("rig_trajectories.json", "{}")
        f.writestr("sequence_tracks.json", "{}")
    assert rt.scene_files(str(z), str(tmp_path / "out")) == ["rig_trajectories.json", "sequence_tracks.json"]
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("other.json", "{}")
    with pytest.raises(rt.ToolError, match="rig_trajectories"):
        rt.scene_files(str(z), str(tmp_path / "out2"))


def test_weights_must_match_the_hub_record_and_the_pin(tmp_path):
    (tmp_path / "w.pkl").write_bytes(b"weights")
    (tmp_path / "c.json").write_text("{}")
    good = hashlib.sha256(b"weights").hexdigest()
    blob = hashlib.sha1(b"blob 2\0{}", usedforsecurity=False).hexdigest()  # the git blob ID of "{}"
    files = [("w.pkl", good, "x"), ("c.json", None, blob)]
    assert fm.check(files, str(tmp_path), {"w.pkl": good}) == []
    assert "not the pinned" in fm.check(files, str(tmp_path), {"w.pkl": "0" * 64})[0]
    assert "not the Hub's" in fm.check([("w.pkl", "1" * 64, "x")], str(tmp_path), {})[0]
    assert "git blob differs" in fm.check([("c.json", None, "2" * 40)], str(tmp_path), {})[0]
    assert "not in the revision" in fm.check([], str(tmp_path), {"w.pkl": good})[0]


def test_harmonizer_does_not_load_weights_that_miss_the_pin(tmp_path):
    (tmp_path / "w.pkl").write_bytes(b"not the pinned weights")
    r = run_python(
        "-I",
        TOOLS / "harmonize.py",
        "--mode",
        "temporal",
        "--raw",
        tmp_path,
        "--work",
        tmp_path,
        "--model",
        tmp_path / "w.pkl",
        "--sha256",
        "0" * 64,
        "--report",
        tmp_path / "h.json",
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 3 and "not loaded" in r.stderr
    assert json.loads((tmp_path / "h.json").read_text())["state"] == "failed"


def test_fetch_checks_the_copied_bytes_and_removes_them_on_a_mismatch(tmp_path, monkeypatch):
    """The sha256 covers the copy that the container loads, not the writable shared cache."""
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "w.pkl").write_bytes(b"weights")
    good = hashlib.sha256(b"weights").hexdigest()
    entry = SimpleNamespace(path="w.pkl", blob_id="x", lfs=SimpleNamespace(sha256=good))
    hub, errors = types.ModuleType("huggingface_hub"), types.ModuleType("huggingface_hub.errors")
    hub.HfApi = lambda: SimpleNamespace(list_repo_tree=lambda *a, **k: [entry])
    hub.snapshot_download = lambda *a, **k: str(snap)
    errors.GatedRepoError = errors.RepositoryNotFoundError = errors.HfHubHTTPError = type("HubError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)
    dest = tmp_path / "dest"
    args = ["--repo", "nvidia/x", "--revision", "a" * 40, "--dest", str(dest), "--pin", f"w.pkl={good}"]
    assert fm.main(args) == 0 and (dest / "w.pkl").read_bytes() == b"weights"
    (dest / "w.pkl").unlink()
    monkeypatch.setattr(fm.shutil, "copyfile", lambda src, out: Path(out).write_bytes(b"swapped"))
    assert fm.main(args) == 1 and not (dest / "w.pkl").exists()


# Per camera the guardrail stub passes with changed frames (7, as a face blur), blocks, raises, then logs a
# FAILED_CHECK line and still returns the frames. The pipeline stub records its config: the runner must keep
# upstream's config as it is.
HZ_STUBS = {
    "torch.py": "device = str\nbfloat16 = 'bfloat16'\n",
    "pix2pix_turbo_harmonizer.py": """
import json, os, types

def get_pipeline_config(*a, **kw):   # a stand-in for upstream's config; the runner does not change it
    return types.SimpleNamespace(guardrail_config=types.SimpleNamespace(enabled="as-provided"))

class Pix2Pix_Turbo:
    def __init__(self, **kw):
        cfg = get_pipeline_config()
        with open("pipeline.json", "w") as f:
            json.dump({"enabled": cfg.guardrail_config.enabled}, f)
        if os.environ.get("FAKE_PIPELINE") == "raise":
            raise RuntimeError("model.pt is not in checkpoints/")
""",
    "inference_pix2pix_turbo_harmonizer.py": """
import argparse, os
from PIL import Image
Pix2Pix_Turbo = None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_image")
    ap.add_argument("--model_identifier")
    a, _ = ap.parse_known_args()
    out = f"{a.input_image}_{a.model_identifier}"
    os.makedirs(out, exist_ok=True)
    for f in sorted(os.listdir(a.input_image)):
        Image.new("RGB", (4, 2), (200, 200, 200)).save(os.path.join(out, f))
""",
    "cosmos_predict2/auxiliary/guardrail/common/presets.py": """
import numpy as np
SEEN = []

def create_video_guardrail_runner(checkpoint_dir, offload_model_to_cpu):
    import os
    if os.environ.get("FAKE_PIPELINE") == "no-video-guardrail":
        raise FileNotFoundError("video_content_safety_filter is not in checkpoints/")
    if os.environ.get("FAKE_PIPELINE") == "lazy-import":
        try:
            raise ImportError("the real cause")
        except ImportError as e:
            raise ModuleNotFoundError("Could not import module 'T5EncoderModel'") from e
    return "runner"

def run_video_guardrail(frames, runner):
    SEEN.append(frames.shape)
    if len(SEEN) == 2:
        return None
    if len(SEEN) == 3:
        raise RuntimeError("the content filter failed")
    if len(SEEN) == 4:
        from imaginaire.utils import log
        log.warning("Warning: Failed to run safety classifier on frame_number 0. Exception: CUDA error")
    return np.full_like(frames, 7)
""",
    "imaginaire/utils/log.py": """
import itertools

class Message(str):
    pass

class Logger:  # loguru: add(sink, level, filter) -> id, remove(id); a sink gets the message with its record
    def __init__(self):
        self.sinks, self.ids = {}, itertools.count()

    def add(self, sink, level, filter):
        i = next(self.ids)
        self.sinks[i] = (sink, filter)
        return i

    def remove(self, i):
        del self.sinks[i]

logger = Logger()

def warning(message):
    record = {"message": message}
    for sink, keep in list(logger.sinks.values()):
        if keep(record):
            m = Message(message)
            m.record = record
            sink(m)
""",
}


def _harmonize(tmp_path: Path, **env) -> tuple[subprocess.CompletedProcess, dict, Path]:
    src, raw, work = tmp_path / "src", tmp_path / "raw", tmp_path / "work"
    for rel, body in HZ_STUBS.items():
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text(body)
    for cam in ("cam_a", "cam_b", "cam_c", "cam_d"):
        (raw / cam).mkdir(parents=True)
        for i in range(2):
            (raw / cam / f"{i:06d}.png").write_bytes(b"raw")
    work.mkdir()
    (tmp_path / "w.pkl").write_bytes(b"weights")
    r = run_python(
        "-I",
        TOOLS / "harmonize.py",
        "--mode",
        "temporal",
        "--raw",
        raw,
        "--work",
        work,
        "--model",
        tmp_path / "w.pkl",
        "--sha256",
        hashlib.sha256(b"weights").hexdigest(),
        "--report",
        work / "h.json",
        cwd=src,
        env={"PATH": "/usr/bin:/bin", **env},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert json.loads((src / "pipeline.json").read_text()) == {"enabled": "as-provided"}, r.stderr
    return r, json.loads((work / "h.json").read_text()), work


def test_harmonizer_builds_the_guardrail_and_keeps_only_frames_it_passed(tmp_path):
    import numpy as np
    from PIL import Image

    r, rep, work = _harmonize(tmp_path)
    assert r.returncode == 0 and rep["state"] == "done", r.stderr
    assert rep["guardrail"]["pipeline"].startswith("upstream")
    assert rep["guardrail"]["video"] == {
        "cam_a": "pass",
        "cam_b": "blocked",
        "cam_c": "error: RuntimeError: the content filter failed",
        "cam_d": "error: RuntimeError: the video guardrail did not check every frame (upstream: Warning: Failed to run "
        "safety classifier on frame_number 0. Exception: CUDA error)",
    }
    assert sorted(p.name for p in work.iterdir() if p.name.endswith("_harmonized")) == ["cam_a_harmonized"]
    saved = sorted((work / "cam_a_harmonized").iterdir())
    assert [p.name for p in saved] == ["000000.png", "000001.png"]
    assert all((np.asarray(Image.open(p)) == 7).all() for p in saved), "the guardrail's frames are saved"


@pytest.mark.parametrize("pipeline", ["no-video-guardrail", "raise", "lazy-import"])
def test_harmonizer_stops_when_the_guardrail_does_not_load(tmp_path, pipeline):
    r, rep, work = _harmonize(tmp_path, FAKE_PIPELINE=pipeline)
    assert r.returncode == 4 and rep["state"] == "skipped", r.stderr
    assert rep["reason"].startswith("the Harmonizer did not start with its video guardrail")
    if pipeline == "lazy-import":  # the cause that a lazy import hides
        assert rep["reason"].endswith("<- ImportError: the real cause"), rep["reason"]
        assert "Traceback" in r.stderr and "the real cause" in r.stderr
    assert not [p for p in work.iterdir() if p.name.endswith("_harmonized")]


# --- the runner against stubs ----------------------------------------------------------------------------------------
# aws acts out S3, the NGC secret, the account and ECR, and fails on anything else. docker acts on the host side of
# the -v mounts.
FAKE_AWS = r"""
echo "aws $*" >> "$CALLS"
loc() { local u="${1#s3://}"; echo "$FAKE_S3/$u"; }
case "$1 $2" in
  "s3 cp")
    src="$3" dst="$4"
    if [[ "$src" == s3://* ]]; then s=$(loc "$src"); [ -f "$s" ] || exit 1; else s="$src"; fi
    if [[ "$dst" == s3://* ]]; then d=$(loc "$dst"); else d="$dst"; fi
    [ "$s" = - ] && { mkdir -p "$(dirname "$d")"; cat > "$d"; exit 0; }
    mkdir -p "$(dirname "$d")" && cp "$s" "$d" ;;
  "s3 sync") d=$(loc "$4"); mkdir -p "$d" && cp -R "$3". "$d" ;;
  "s3 ls")
    p=$(loc "$3"); [ -d "$p" ] || exit 1
    (cd "$FAKE_S3/$B" && find "${3#s3://$B/}" -type f) | while read -r k; do echo "2026-01-01 00:00:00 9 $k"; done ;;
  "s3api list-objects-v2")   # the folder probe of scripts/run_paths.sh: --bucket <b> --prefix <p> ...
    [ -d "$FAKE_S3/$4/$6" ] && [ -n "$(find "$FAKE_S3/$4/$6" -type f | head -n 1)" ] && echo '{"Contents": [{"Key": "k"}]}' \
      || echo '{}' ;;
  "secretsmanager get-secret-value") echo ngc-key ;;
  "sts get-caller-identity") echo 123456789012 ;;
  "ecr describe-images") ;;
  "ecr get-login-password") echo ecr-token ;;
  *) exit 2 ;;
esac
"""
FAKE_DOCKER = r"""
echo "docker $*" >> "$CALLS"
host() {   # <container path> -> its host path (from the -v mounts of this call)
  local m best="" bl=0 c
  for m in "${MOUNTS[@]}"; do
    c="${m#*:}"; c="${c%:ro}"
    if [[ "$1" == "$c" || "$1" == "$c"/* ]] && [ ${#c} -gt $bl ]; then best="${m%%:*}${1#$c}"; bl=${#c}; fi
  done
  echo "$best"
}
MOUNTS=(); prev=""
for a in "$@"; do [ "$prev" = -v ] && MOUNTS+=("$a"); prev="$a"; done
case "$*" in
  login*) cat > /dev/null ;;
  "network inspect -f"*) echo 0123456789abcdef ;;
  "network inspect"*) [ -f "$STATE/net" ] ;;
  "network create"*) touch "$STATE/net" ;;
  *" render --help"*) echo "--artifact-path --output-dir --image-format --image-scale --replicate-training-views --custom-rig-trajectory" ;;
  *" export-custom-rig-trajectory --help"*) echo "--artifact-path --reference-rig-trajectory --rig-json --output" ;;
  *" export-custom-rig-trajectory "*) t="$(host /workdir/render/custom_rig_trajectories.json)"
    # a container that links its output to a host JSON file (root's Docker login)
    if [ "${FAKE_RENDER_LINK:-}" = trajectory ]; then ln -s "$HOST_SECRET" "$t"; else echo '{"rig_trajectories": []}' > "$t"; fi ;;
  *" render --artifact-path"*)
    d="$(host /workdir/render/out)/color/camera_front_wide_120fov"; mkdir -p "$d"
    for i in 0 1 2; do printf png > "$d/00000000000$i.png"; done
    [ "${FAKE_RENDER_LINK:-}" != metrics ] || ln -s "$HOST_SECRET" "$(host /workdir/render/out)/metrics.yaml" ;;
  *"169.254.169.254"*) exit "${FAKE_IMDS_RC:-0}" ;;   # the install network's IMDS probe: 3 = reachable
  *"pip install"*) h=$(host /hz/site); mkdir -p "$h/cosmos_predict2/tokenizers" "$h/cosmos_predict2/models"
    touch "$h/cosmos_predict2/tokenizers/tokenizer.py" "$h/cosmos_predict2/models/text2image_dit.py" ;;
  *"/tools/harmonize.py"*)
    w=$(host /data)
    if [ "${FAKE_HZ_RC:-0}" = 0 ]; then
      mkdir -p "$w/camera_front_wide_120fov_harmonized"
      for i in 0 1 2; do printf hz > "$w/camera_front_wide_120fov_harmonized/00000$i.png"; done
      echo '{"state": "done", "guardrail": {"video": {"camera_front_wide_120fov": "pass"}}}' > "$w/harmonize.json"
      # a container that plants a link to a host file in its writable /data
      case "${FAKE_HZ_LINK:-}" in
        report) rm "$w/harmonize.json"; ln -s /etc/hosts "$w/harmonize.json" ;;
        frames) ln -s /etc/hosts "$w/camera_front_wide_120fov_harmonized/000003.png" ;;
      esac
    elif [ "$FAKE_HZ_RC" = 3 ]; then
      echo '{"state": "failed", "reason": "diffusion_harmonizer.pkl sha256 x is not the pinned y: not loaded"}' > "$w/harmonize.json"
    else
      echo '{"state": "skipped", "reason": "the Harmonizer did not start with its guardrail enabled: x"}' > "$w/harmonize.json"
    fi
    exit "${FAKE_HZ_RC:-0}" ;;
esac
exit 0
"""


RR = layout.new_run_id(ms=1_800_000_000_000, rnd=1)  # the render's run ID


def _sandbox(tmp_path: Path, **env) -> tuple[dict, Path, Path]:
    bindir, s3, state = tmp_path / "bin", tmp_path / "s3", tmp_path / "state"
    for d in (bindir, s3, state):
        d.mkdir()
    write_exe(bindir, "aws", FAKE_AWS)
    write_exe(bindir, "docker", FAKE_DOCKER)
    write_exe(bindir, "sudo", 'while [[ "${1:-}" == -* ]]; do shift; done; exec env "$@"\n')  # env: sudo VAR=value cmd
    write_exe(
        bindir,
        "git",
        'echo "git $*" >> "$CALLS"\n[ "$1" = clone ] && mkdir -p "$4/.git" '
        '&& touch "$4/tokenizer.patch" "$4/text2image_dit.patch"; exit 0\n',
    )
    write_exe(bindir, "uvx", 'echo "uvx $*" >> "$CALLS"; echo "{}"; exit "${FAKE_UVX_RC:-0}"\n')
    write_exe(bindir, "ffmpeg", 'echo "ffmpeg $*" >> "$CALLS"; for a; do last="$a"; done; : > "$last"\n')
    write_exe(bindir, "timeout", 'shift; exec "$@"\n')
    write_exe(bindir, "apt-get", 'echo "apt-get $*" >> "$CALLS"\n')
    for name in ("shutdown", "iptables", "patch", "sleep", "curl"):
        write_exe(bindir, name, f'echo "{name} $*" >> "$CALLS"; [ {name} != curl ] && [ {name} != sleep ]\n')
    scripts = s3 / B / "code/scripts"
    (scripts / "nurec_render").mkdir(parents=True)
    (scripts / "nurec_images.sh").write_bytes((ROOT / "scripts/nurec_images.sh").read_bytes())
    for f in TOOLS.iterdir():
        if f.suffix in (".py", ".txt"):
            (scripts / "nurec_render" / f.name).write_bytes(f.read_bytes())
    write_exe(
        scripts,
        "hf_token.sh",
        "hf_token_export() { export HF_TOKEN=hf_test; }\n"
        'hf_token_check() { echo "hf_token_check $*" >> "$CALLS"; HF_ACCOUNT=test; }\n',
        plain=True,
    )  # downloaded and sourced
    write_exe(
        scripts,
        "fetch_verified.sh",
        "install_uv() { :; }\n"
        'install_ffmpeg() { echo "install_ffmpeg $*" >> "$CALLS"; '
        '[ "${FAKE_FFMPEG_RC:-0}" = 0 ] && mkdir -p "$1" && printf "%s\\n" "#!/bin/bash" '
        '\'echo "ffmpeg $*" >> "$CALLS"; for a; do last="$a"; done; : > "$last"\' > "$1/ffmpeg" '
        '&& chmod +x "$1/ffmpeg"; }\n',
        plain=True,
    )
    write_pins_env(scripts / "pins.env")
    (scripts / "lineage").mkdir()
    for f in ("run_manifest.sh", "run_manifest.py"):
        (scripts / "lineage" / f).write_bytes((ROOT / "scripts/lineage" / f).read_bytes())
    # PhysicalAiAutoBase deploys stacks/layout.py next to run_paths.sh
    for src, name in (("scripts/run_paths.sh", "run_paths.sh"), ("stacks/layout.py", "layout.py")):
        (scripts / name).write_bytes((ROOT / src).read_bytes())
    claim_stub(scripts)  # each start claims its status record
    run = s3 / B / "runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm0000000000000000hg/output/a/artifacts"
    run.mkdir(parents=True)
    with zipfile.ZipFile(run / "last.usdz", "w") as z:
        z.writestr("rig_trajectories.json", "{}")
        z.writestr("sequence_tracks.json", "{}")
    (s3 / B / "datasets").mkdir()
    (s3 / B / "datasets/rig.json").write_text(_rig(tmp_path).read_text())
    calls = tmp_path / "calls.log"
    calls.write_text("")
    (state / "docker-config.json").write_text('{"auths": {"nvcr.io": {"auth": "host-secret"}}}')
    base = {
        "PATH": f"{bindir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "CALLS": str(calls),
        "FAKE_S3": str(s3),
        "STATE": str(state),
        "B": B,
        "BUCKET": B,
        "SECRET_ARN": FAKE_NGC_ARN,
        "AWS_DEFAULT_REGION": "us-east-2",
        "RUN_ID": RR,
        "UD_GUARD_MIN": "240",
        "PAI_SCRATCH": str(tmp_path / "scratch"),
        "HOST_SECRET": str(state / "docker-config.json"),
    }
    return {**base, **env}, s3 / B / layout.run_prefix("nurec-render", RR, "artifacts"), calls


def _run(env: dict) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(RUNNER)], env=env, capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize(
    "env,error",
    [
        (
            {"NUREC_RUN": "01mcc5rm0000000000000000hg", "HARMONIZE": "on"},
            "HARMONIZE must be temporal, nontemporal or 0",
        ),
        (
            {"NUREC_RUN": "01mcc5rm0000000000000000hg", "SCENE_USDZ": f"s3://{B}/runs/x.usdz"},
            "set only one of NUREC_RUN, SCENE_USDZ",
        ),
        ({}, "NUREC_RUN=<nurec run ID> or SCENE_USDZ"),
        ({"SCENE_USDZ": f"s3://{B}/datasets/x.usdz"}, "SCENE_USDZ must be a .usdz under"),
        (
            {"NUREC_RUN": "01mcc5rm0000000000000000hg", "RIG_JSON": f"s3://{B}/runs/rig.json"},
            "RIG_JSON must be a .json under",
        ),
    ],
)
def test_runner_refuses_bad_arguments_before_any_download(tmp_path, env, error):
    e, _, calls = _sandbox(tmp_path, **env)
    r = _run(e)
    assert r.returncode == 1 and f"FAIL: {error}" in r.stdout, r.stdout[-2000:]
    assert "docker" not in calls.read_text() and "scripts/nurec_render/" not in calls.read_text()


def test_runner_without_pins_env_stops_before_any_download_and_shuts_down(tmp_path):
    """The billing guard is set first, then the log reaches S3 and the instance stops at +2."""
    e, s3_out, calls = _sandbox(tmp_path, NUREC_RUN="01mcc5rm0000000000000000hg")
    (Path(e["FAKE_S3"]) / B / "code/scripts/pins.env").unlink()
    r = _run(e)
    log = calls.read_text()
    assert r.returncode == 1 and "FAIL: no complete code/scripts/pins.env in s3://gpu-bucket" in r.stdout, r.stdout[
        -2000:
    ]
    assert "docker" not in log and "scripts/nurec_render/" not in log
    assert [l for l in log.splitlines() if l.startswith("shutdown")] == ["shutdown -h +240", "shutdown -h +2"], log
    assert "no complete code/scripts/pins.env" in (s3_out / "nurec-render.log").read_text()


def test_runner_renders_the_target_rig_then_harmonizes_offline_with_the_guardrail(tmp_path):
    """The install container has its own network and the hash lock. The Harmonizer has no network."""
    e, out, calls = _sandbox(tmp_path, NUREC_RUN="01mcc5rm0000000000000000hg", RIG_JSON=f"s3://{B}/datasets/rig.json")
    r = _run(e)
    assert r.returncode == 0 and "SUCCESS: 1 camera(s) rendered, harmonizer done" in r.stdout, r.stdout[-3000:]
    log = calls.read_text().splitlines()
    docker = [l for l in log if l.startswith(("docker run", "iptables", "patch"))]
    order = [
        next(i for i, l in enumerate(docker) if k in l)
        for k in (
            " render --help",
            "export-custom-rig-trajectory --help",
            "export-custom-rig-trajectory --artifact-path",
            " render --artifact-path",
            "iptables -I DOCKER-USER",
            "python -I -S -c import socket",
            "pip install",
            "patch -s",
            "/tools/harmonize.py",
        )
    ]
    assert order == sorted(order), docker
    render = next(l for l in docker if " render --artifact-path" in l)
    assert (
        "--custom-rig-trajectory /workdir/render/custom_rig_trajectories.json --no-replicate-training-views" in render
    )
    assert "--image-format png" in render and "--replicate-training-views " not in render + " "
    pip = next(l for l in docker if "pip install" in l)
    assert "--network pai-hz-install" in pip and "--require-hashes" in pip and pins.HARMONIZER_IMAGE in pip
    # sdists' setup.py runs here: it writes only build/ and site/, not the checked weights or upstream's code
    assert [m.split(":")[1] for m in re.findall(r"-v (\S+)", pip)] == ["/req", "/hz/build", "/hz/site"], pip
    hz = next(l for l in docker if "/tools/harmonize.py" in l)
    assert "--network none" in hz and "HF_TOKEN" not in hz and f"--sha256 {pins.HARMONIZER_WEIGHTS[3]}" in hz
    assert re.search(r"-v \S+/hz/site:/hz/site:ro", hz) and "--mode temporal" in hz
    assert any(
        l.endswith("hf_token_check nvidia/Cosmos-Predict2-0.6B-Text2Image nvidia/Cosmos-Guardrail1") for l in log
    )
    repo, rev, name, sha = pins.HARMONIZER_WEIGHTS
    pulled = {l.split()[-1] for l in log if l.startswith("docker pull")}
    assert pulled == {RUN_IMAGE, pins.HARMONIZER_IMAGE}, pulled  # the NuRec run image of private ECR, and NGC PyTorch
    assert any(l.startswith("git ") and " checkout " in l and l.endswith(f" {pins.HARMONIZER_REF}") for l in log)
    fetches = [l for l in log if l.startswith("uvx ") and "fetch_models.py" in l]
    assert {re.search(r"--repo (\S+) --revision (\S+)", l).groups() for l in fetches} == {
        (repo, rev),
        pins.COSMOS_PREDICT2_T2I,
        ("nvidia/Cosmos-Guardrail1", pins_env()["PIN_GUARDRAIL1_REV"]),
    }, fetches
    assert any(f"--pin {name}={sha}" in l for l in fetches), "the weights are checked against the pinned sha256"
    assert all(f"huggingface_hub[hf_xet]=={pins.HF_HUB_VERSION} " in l for l in fetches), fetches
    for k in (
        "raw/camera_front_wide_120fov/000000.png",
        "harmonized/camera_front_wide_120fov/000002.png",
        "video/camera_front_wide_120fov.mp4",
        "timestamps.json",
        "scene/rig_trajectories.json",
        "scene/sequence_tracks.json",
        "scene/rig.json",
        "scene/custom_rig_trajectories.json",
        "harmonize.json",
        "render-help.txt",
        "run.json",
    ):
        assert (out / k).is_file(), k
    syncs = [l for l in log if l.startswith("aws s3 sync")]
    assert len(syncs) == 2 and all("--no-follow-symlinks" in l for l in syncs), syncs
    # the NGC key leaves /root/.docker after the last pull
    assert log.index("docker logout nvcr.io") > max(i for i, l in enumerate(log) if l.startswith("docker pull"))
    params = json.loads((out / "run.json").read_text())["params"]
    assert params["harmonize"] == "temporal" and params["harmonize_state"] == "done"
    assert params["harmonize_guardrail"] == "camera_front_wide_120fov:pass"


def test_runner_encodes_with_the_pinned_ffmpeg_and_reads_no_ngc_key_without_the_harmonizer(tmp_path):
    """apt-get is only the fallback. The NuRec run image comes from private ECR, so no NGC key is needed."""
    e, out, calls = _sandbox(tmp_path, NUREC_RUN="01mcc5rm0000000000000000hg", HARMONIZE="0")
    r = _run(e)
    assert r.returncode == 0 and (out / "video/camera_front_wide_120fov.mp4").is_file(), r.stdout[-3000:]
    log = calls.read_text().splitlines()
    assert any(l.startswith("install_ffmpeg ") for l in log) and not any(l.startswith("apt-get") for l in log), log
    # the index (moov) first: the run page plays the video while it loads
    assert [l for l in log if l.startswith("ffmpeg ") and "-movflags +faststart" in l], log
    assert all(
        f"] {p}" in r.stdout
        for p in ("upload: the raw frames", "video: 1 camera(s) to mp4", "upload: the videos and the other outputs")
    ), r.stdout[-3000:]
    pull, render = (
        next(i for i, l in enumerate(log) if k in l) for k in (f"docker pull -q {RUN_IMAGE}", " render --artifact-path")
    )
    assert pull < render, log
    assert not [l for l in log if "nvcr.io" in l or "secretsmanager" in l], log
    (tmp_path / "apt").mkdir()
    e, out, calls = _sandbox(
        tmp_path / "apt", NUREC_RUN="01mcc5rm0000000000000000hg", HARMONIZE="0", FAKE_FFMPEG_RC="1"
    )
    r = _run(e)
    assert r.returncode == 0 and "WARNING: no static FFmpeg" in r.stdout, r.stdout[-3000:]
    assert any(l.startswith("apt-get") and l.endswith("install -y -q ffmpeg") for l in calls.read_text().splitlines())
    assert (out / "video/camera_front_wide_120fov.mp4").is_file()


def test_runner_copies_no_link_nurec_wrote(tmp_path):
    """A trajectory linked to a host JSON file passes json.tool: the run must stop before root's cp."""
    e, out, _ = _sandbox(
        tmp_path,
        NUREC_RUN="01mcc5rm0000000000000000hg",
        RIG_JSON=f"s3://{B}/datasets/rig.json",
        HARMONIZE="0",
        FAKE_RENDER_LINK="trajectory",
    )
    r = _run(e)
    assert r.returncode == 1 and "custom_rig_trajectories.json as a symbolic link" in r.stdout, r.stdout[-3000:]
    assert not (out / "scene/custom_rig_trajectories.json").exists()
    (tmp_path / "m").mkdir()
    e, out, _ = _sandbox(
        tmp_path / "m", NUREC_RUN="01mcc5rm0000000000000000hg", HARMONIZE="0", FAKE_RENDER_LINK="metrics"
    )
    r = _run(e)
    assert r.returncode == 0 and "metrics.yaml is a symbolic link" in r.stdout, r.stdout[-3000:]
    assert (out / "raw/camera_front_wide_120fov/000000.png").is_file() and not (out / "render-metrics.yaml").exists()
    for run in (tmp_path / "s3", tmp_path / "m/s3"):
        assert not [f for f in run.rglob("*") if f.is_file() and b"host-secret" in f.read_bytes()]


@pytest.mark.parametrize(
    "env,reason",
    [
        ({"FAKE_HZ_RC": "4"}, "the Harmonizer did not start with its guardrail enabled"),
        ({"FAKE_HZ_RC": "3"}, "diffusion_harmonizer.pkl sha256 x is not the pinned y: not loaded"),
        ({"FAKE_UVX_RC": "1"}, "the pinned weights could not be fetched and checked"),
        ({"FAKE_IMDS_RC": "3"}, "the install container still reaches the instance metadata service"),
        ({"FAKE_HZ_LINK": "report"}, "harmonize.json is a symbolic link"),
        ({"FAKE_HZ_LINK": "frames"}, "camera_front_wide_120fov: the harmonized frames contain a symbolic link"),
    ],
)
def test_runner_keeps_the_raw_frames_when_the_harmonizer_cannot_run_with_its_guardrail(tmp_path, env, reason):
    e, out, calls = _sandbox(tmp_path, NUREC_RUN="01mcc5rm0000000000000000hg", HARMONIZE="nontemporal", **env)
    r = _run(e)
    assert r.returncode == 0 and "harmonizer skipped, the raw renders are kept" in r.stdout, r.stdout[-3000:]
    assert (out / "raw/camera_front_wide_120fov/000001.png").is_file() and not (out / "harmonized").exists()
    assert (out / "video/camera_front_wide_120fov.mp4").is_file()
    params = json.loads((out / "run.json").read_text())["params"]
    assert params["harmonize_state"] == "skipped" and params["harmonize_reason"].startswith(reason)
    if "FAKE_IMDS_RC" in env:
        assert "pip install" not in calls.read_text()
