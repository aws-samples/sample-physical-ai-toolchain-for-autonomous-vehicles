"""The AlpaSim driver alpamayo2_edge, offline: no GPU, no AlpaSim (docs/design/alpamayo2-edge.md D13)."""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest

import cfn
from helpers import alpasim_clone, code_only, load_module, popen_python, run_bash, run_python

ROOT = cfn.REPO_ROOT
DRV = ROOT / "scripts/alpasim_a2e_driver"
PKG = DRV / "plugin/pai_alpamayo2_edge"
T0 = 5_000_000
SIX = [
    "camera_cross_left_120fov",
    "camera_front_wide_120fov",
    "camera_cross_right_120fov",
    "camera_rear_left_70fov",
    "camera_rear_right_70fov",
    "camera_front_tele_30fov",
]


def _frames():
    return load_module("a2e_frames", PKG / "frames.py")


def _cams(ids, n=21, start=T0, step=100_000, lag=30_000, size=(8, 12)):
    """AlpaSim's camera_images: n frames per camera, step µs apart, the newest lag µs before start. A frame's value is
    its camera index × 10 + its age in steps."""
    return {
        c: [(start - lag - k * step, np.full((*size, 3), (i * 10 + k) % 256, np.uint8)) for k in range(n)]
        for i, c in enumerate(ids)
    }


def test_the_rig_picks_one_frame_per_offset_and_refuses_a_missing_one():
    """The newest frame at or before each offset, and less than 100 ms before it. 5 Hz or fewer than 21 frames is
    refused."""
    f = _frames()
    slots = f.plan_slots(SIX)
    rig = f.rig_frames(_cams(SIX), T0, slots)
    wide = rig["CAMERA_FRONT_WIDE_120FOV"]
    assert [t - T0 for t, _ in wide] == [-2_030_000, -1_030_000, -530_000, -130_000, -30_000]
    assert [t - T0 for t, _ in rig["CAMERA_REAR_LEFT_70FOV"]] == [-1_030_000, -130_000, -30_000]
    assert [int(a[0, 0, 0]) for _, a in wide] == [10 + 20, 10 + 10, 10 + 5, 10 + 1, 10]  # its index, its age
    assert set(slots.values()) == {"rendered"} and list(rig) == [n for _, _, n in f.CAMERAS]
    for bad in (_cams(SIX, n=11, step=200_000), _cams(SIX, n=20)):
        with pytest.raises(f.RigError, match="no frame for t0"):
            f.rig_frames(bad, T0, slots)


def test_a_front_camera_scene_fills_tele_with_a_crop_and_the_others_with_grey():
    """alpamayo2_edge_1cam renders front wide only. A rig without it is refused."""
    f = _frames()
    slots = f.plan_slots(["camera_front_wide_120fov"])
    assert slots["camera_front_tele_30fov"] == "crop" and slots["camera_rear_right_70fov"] == "uniform"
    cams = _cams(["camera_front_wide_120fov"], size=(40, 80))
    t0_frame = cams["camera_front_wide_120fov"][0][1]
    t0_frame[15:25, 30:50] = 250  # the centre: a quarter of 40 x 80 is 10 x 20
    rig = f.rig_frames(cams, T0, slots, crop_fraction=0.25)
    tele = rig["CAMERA_FRONT_TELE_30FOV"]
    assert [t for t, _ in tele] == [t for t, _ in rig["CAMERA_FRONT_WIDE_120FOV"]]
    assert tele[-1][1].shape == (40, 80, 3) and int(tele[-1][1].min()) == 250
    assert all((a == f.UNIFORM_GREY).all() for _, a in rig["CAMERA_CROSS_LEFT_120FOV"])
    with pytest.raises(f.RigError, match="front_wide"):
        f.plan_slots(["camera_front_tele_30fov"])


def test_the_reasoning_budget_is_a_launch_option_of_the_edge_drivers_only():
    """A2E_REASONING_TOKENS (--a2e-reasoning-tokens) is refused before any GPU start with another driver. The runner
    writes it as upstream's max_generation_length."""
    stages = load_module("a2e_stages", ROOT / "stacks/sfn_runner/stages.py")
    for driver in ("alpamayo2_edge", "alpamayo2_edge_1cam"):
        env = stages.validate_params("alpasim", {"DRIVER": driver, "A2E_REASONING_TOKENS": "1024"})
        assert env["A2E_REASONING_TOKENS"] == "1024" and stages.rule_errors("alpasim", env) == []
    with pytest.raises(stages.InvalidInput, match="needs DRIVER=alpamayo2_edge or alpamayo2_edge_1cam"):
        stages.validate_params("alpasim", {"DRIVER": "vavam", "A2E_REASONING_TOKENS": "1024"})
    with pytest.raises(stages.InvalidInput, match="expected"):
        stages.validate_params("alpasim", {"DRIVER": "alpamayo2_edge", "A2E_REASONING_TOKENS": "lots"})
    a2e = (DRV / "a2e_driver.sh").read_text()
    assert "A2E_DEFAULT_REASONING_TOKENS=512" in a2e and '"max_generation_length": int(tokens)' in a2e


def test_the_fine_tuned_model_is_an_sft_run_of_the_edge_drivers_only():
    """A2E_CHECKPOINT_RUN (--a2e-checkpoint-run) is an alpamayo2edgesft run ID, never with DRIVER_CKPT_S3. Anything
    else is refused before any GPU start."""
    from stacks import layout

    stages = load_module("a2e_stages_ckpt", ROOT / "stacks/sfn_runner/stages.py")
    rid = layout.new_run_id(ms=1_700_000_000_000)
    for driver in ("alpamayo2_edge", "alpamayo2_edge_1cam"):
        env = stages.validate_params("alpasim", {"DRIVER": driver, "A2E_CHECKPOINT_RUN": rid})
        assert env["A2E_CHECKPOINT_RUN"] == rid and stages.rule_errors("alpasim", env) == []
    with pytest.raises(stages.InvalidInput, match="needs DRIVER=alpamayo2_edge or alpamayo2_edge_1cam"):
        stages.validate_params("alpasim", {"DRIVER": "vavam", "A2E_CHECKPOINT_RUN": rid})
    with pytest.raises(stages.InvalidInput, match="DRIVER_CKPT_S3, A2E_CHECKPOINT_RUN"):
        stages.validate_params(
            "alpasim",
            {
                "DRIVER": "alpamayo2_edge",
                "A2E_CHECKPOINT_RUN": rid,
                "DRIVER_CKPT_S3": "s3://gpu-bucket/datasets/drivers/sft-1/",
            },
        )
    with pytest.raises(stages.InvalidInput, match="expected"):
        stages.validate_params("alpasim", {"DRIVER": "alpamayo2_edge", "A2E_CHECKPOINT_RUN": "runs/x"})


def test_the_driver_takes_the_last_checkpoint_with_config_and_weights(tmp_path):
    """The rule of the bench's --checkpoint-run. No complete checkpoint is exit 1."""
    folder = "runs/stage=alpamayo2edgesft/dt=2026-12-03/run_id=r/model"
    keys = [
        f"{folder}/checkpoint-5/config.json",
        f"{folder}/checkpoint-5/model.safetensors",
        f"{folder}/checkpoint-15/config.json",
        f"{folder}/checkpoint-15/model-00001-of-00002.safetensors",
        f"{folder}/checkpoint-20/config.json",
        f"{folder}/checkpoint-150/model.safetensors",
    ]
    script = f'. "{DRV}/a2e_driver.sh"\nprintf "%s\\n" "${{@:2}}" | a2e_checkpoint_pick; echo "rc=$?"\n'
    r = run_bash(script, "x", *keys, capture_output=True, text=True, timeout=30)
    assert r.stdout.split() == ["15", "rc=0"], r.stdout + r.stderr
    r = run_bash(script, "x", f"{folder}/checkpoint-20/config.json", capture_output=True, text=True, timeout=30)
    assert r.stdout.split() == ["rc=1"], r.stdout + r.stderr


def test_a_scene_camera_of_another_name_fills_the_front_wide_slot():
    """settings.json camera_map (the runner's FRONT_CAMERA). A map that does not take one rendered camera to one rig
    slot is refused."""
    f = _frames()
    slot_of = f.slot_names(["camera_front"], {"camera_front": "camera_front_wide_120fov"})
    assert slot_of == {"camera_front": "camera_front_wide_120fov"}
    assert f.plan_slots(list(slot_of.values())) == f.plan_slots(["camera_front_wide_120fov"])
    assert f.slot_names(SIX, {}) == {c: c for c in SIX}
    for ids, cmap in (
        (["camera_front"], {"camera_rear": "camera_front_wide_120fov"}),
        (["camera_front"], {"camera_front": "camera_side"}),
        (["camera_front", "camera_front_wide_120fov"], {"camera_front": "camera_front_wide_120fov"}),
        (["camera_front"], ["camera_front"]),
    ):
        with pytest.raises(f.RigError, match="camera_map"):
            f.slot_names(ids, cmap)


def test_the_request_gives_upstream_the_layout_of_the_bench(tmp_path):
    """The rig goes over protocol.py to worker.py, which builds the raw sample with the bench's raw_from_frames."""
    f = _frames()
    proto = load_module("a2e_protocol", PKG / "protocol.py")
    worker = load_module("a2e_worker", DRV / "worker.py")
    samples = load_module("a2e_samples_drv", ROOT / "scripts/alpamayo2edge/samples.py")
    rig = f.rig_frames(_cams(SIX), T0, f.plan_slots(SIX))
    model = _model(tmp_path)
    header, arrays = model.request_of(
        rig,
        np.zeros((20, 3)),
        np.tile(np.eye(3), (20, 1, 1)),
        "Turn left in 20m",
        T0,
        7,
        {"top_p": 0.98, "temperature": 0.6, "max_generation_length": 256, "diffusion_steps": 10},
        1,
    )
    buf = io.BytesIO()
    proto.send(buf, header, arrays)
    buf.seek(0)
    h, a = proto.recv(buf)
    names = tuple(n for _, n in samples.CAMERAS)
    raw = samples.raw_from_frames(
        worker.rig_from_request(h, a, names),
        a["ego_history_xyz"],
        a["ego_history_rot"],
        h["nav_text"],
        h["t0_us"],
        "alpasim",
        {},
        from_numpy=np.asarray,
        pixel_bounds={},
    )
    assert raw["image_frames"].shape == (22, 1, 3, 8, 12) and raw["ego_history_xyz"].shape == (1, 20, 3)
    assert raw["camera_indices"].tolist() == [0] * 3 + [1] * 5 + [2] * 3 + [3] * 3 + [5] * 3 + [6] * 5
    assert raw["absolute_timestamps"].tolist()[3:8] == [t for t, _ in rig["CAMERA_FRONT_WIDE_120FOV"]]
    assert raw["nav_text"] == ["Turn left in 20m"] and h["seed"] == 7 and h["num_traj_samples"] == 1


def _model(tmp_path):
    """model.py, with stand-ins for the modules of AlpaSim's driver venv."""
    stubs = {
        "alpasim_driver": {},
        "alpasim_driver.models": {},
        "alpasim_driver.models.alpamayo_base": dict.fromkeys(
            (
                "_validate_camera_frame_at_or_before_t0",
                "_validate_ego_history_span",
                "build_ego_history",
            ),
            lambda *a, **k: None,
        ),
        "alpasim_driver.models.base": {
            "BaseTrajectoryModel": type("BaseTrajectoryModel", (), {}),
            "DriveCommand": int,
            "ModelInputValidationError": ValueError,
            "PredictionInput": object,
            "ModelPrediction": lambda **k: types.SimpleNamespace(**k),
        },
        "alpasim_driver.models.trajectory_selection": {
            "TrajectorySelectionStrategy": str,
            "plan_in_local_frame": lambda *a: "plan",
            "select_trajectory": lambda **k: len(k["candidate_positions"]) - 1,
        },
    }
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update({k: types.SimpleNamespace(**v) for k, v in stubs.items()})
    pkg = types.ModuleType("pai_alpamayo2_edge")
    pkg.__path__ = [str(PKG)]
    sys.modules["pai_alpamayo2_edge"] = pkg
    out_dir = os.environ.get("PAI_A2E_OUTPUT_DIR")
    try:
        os.environ["PAI_A2E_OUTPUT_DIR"] = str(tmp_path)  # model.py reads it once, at import
        return load_module("pai_alpamayo2_edge.model", PKG / "model.py")
    finally:
        if out_dir is None:  # restore it for the later tests
            os.environ.pop("PAI_A2E_OUTPUT_DIR", None)
        else:
            os.environ["PAI_A2E_OUTPUT_DIR"] = out_dir
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_the_answer_goes_back_to_alpasim_with_its_times_and_the_step_is_logged(tmp_path):
    """A <NOMINAL> text reads as nominal driving. steps.jsonl is keyed by the driver process's step number, in the
    folder that run_alpasim.sh uploads."""
    m = _model(tmp_path)
    edge = object.__new__(m.Alpamayo2EdgeModel)
    edge._strategy, edge._max_points, edge._skip_points = "ALWAYS_FIRST", 64, 0
    xyz = np.stack([np.stack([np.arange(1, 65) * 1.0, np.full(64, k), np.zeros(64)], axis=1) for k in range(2)])
    rot = np.tile(np.eye(3), (2, 64, 1, 1))
    pi = types.SimpleNamespace(previous_plan=None, inference_seed=11)
    for texts, want in (
        (["Slow down for the cyclist.", " <NOMINAL> "], m.NOMINAL_TEXT),
        (["a", "Yield to the pedestrian."], "Yield to the pedestrian."),
    ):
        p = edge.prediction(
            {"ok": True, "cot": texts, "infer_s": 1.5},
            {"xyz": xyz.astype(np.float32), "rot": rot.astype(np.float32)},
            pi,
            T0,
            "pose",
            "Turn left in 20m",
            "route",
        )
        assert p.selected_index == 1 and p.reasoning_text == want and p.model_t0_us == T0
        assert p.candidate_positions.shape == (2, 64, 3) and p.selected_plan == "plan"
        assert p.waypoint_timestamps_us[0] == T0 + 100_000 and p.waypoint_timestamps_us[-1] == T0 + 6_400_000
    lines = [json.loads(x) for x in (tmp_path / "alpamayo2_edge/steps.jsonl").read_text().splitlines()]
    assert [(x["nominal"], x["selected"], x["nav_source"], x["seed"], x["step"]) for x in lines] == [
        (True, 1, "route", 11, 1),
        (False, 1, "route", 11, 2),
    ]
    run = code_only((ROOT / "scripts/run_alpasim.sh").read_text())
    assert re.search(rf"\bupload_dir driver/{m.OUTPUT_DIR.name}\b", run), "run_alpasim.sh does not upload the step log"


def test_missing_trajectory_retries_once_with_a_new_seed(tmp_path, monkeypatch):
    """The new seed is deterministic. Other worker errors do not retry."""
    m = _model(tmp_path)
    edge = object.__new__(m.Alpamayo2EdgeModel)
    edge._camera_ids = ["camera_front_wide_120fov"]
    edge._slot_of = {"camera_front_wide_120fov": "CAMERA_FRONT_WIDE_120FOV"}
    edge._slots = {}
    edge._settings = {"tele_crop_fraction": 0.25, "sampling": {"max_generation_length": 512}}
    edge._num_samples = 1
    edge._validate_cameras = lambda cameras: None
    edge.nav_text = lambda prediction_input: ("Continue straight", "default")
    edge.prediction = lambda *args, **kwargs: kwargs
    monkeypatch.setattr(m, "build_ego_history", lambda *args: (np.zeros((1, 1, 3)), np.zeros((1, 1, 3, 3)), "pose"))
    monkeypatch.setattr(m.frames, "rig_frames", lambda *args: {})
    monkeypatch.setattr(m, "request_of", lambda *args: ({"seed": args[5]}, {}))

    class Worker:
        def __init__(self):
            self.seeds = []

        def predict(self, header, arrays):
            self.seeds.append(header["seed"])
            if len(self.seeds) == 1:
                return {"ok": False, "error": f"ValueError: {m.MISSING_TRAJECTORY} in generated rows [0]"}, {}
            return {"ok": True}, {"xyz": np.zeros((1, 64, 3)), "rot": np.zeros((1, 64, 3, 3))}

        def close(self):
            pass

    worker = Worker()
    edge._worker = worker
    prediction_input = types.SimpleNamespace(
        camera_images={"camera_front_wide_120fov": []},
        ego_pose_history=[types.SimpleNamespace(timestamp_us=T0)],
        inference_seed=41,
    )

    result = edge.predict(prediction_input)

    assert worker.seeds == [41, 42]
    assert result["seed"] == 42 and result["initial_seed"] == 41 and result["retry_count"] == 1

    class BadWorker(Worker):
        def predict(self, header, arrays):
            self.seeds.append(header["seed"])
            return {"ok": False, "error": "ValueError: invalid input"}, {}

    bad_worker = BadWorker()
    edge._worker = bad_worker
    with pytest.raises(RuntimeError, match="invalid input"):
        edge.predict(prediction_input)
    assert bad_worker.seeds == [41]


FAKE_WORKER = """
import importlib.util, sys
spec = importlib.util.spec_from_file_location("p", sys.argv[1])
p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
import numpy as np
p.send(sys.stdout.buffer, {"ready": True, "torch": "0", "transformers": "5.17.0", "gpu": "none", "load_s": 0})
while True:
    try:
        h, a = p.recv(sys.stdin.buffer)
    except EOFError:
        break
    k = h["num_traj_samples"]
    p.send(sys.stdout.buffer, {"ok": True, "infer_s": 0.1, "cot": [h["nav_text"]] * k},
           {"xyz": np.zeros((k, 64, 3), np.float32) + a["frames"].shape[0], "rot": np.zeros((k, 64, 3, 3), np.float32)})
"""


def test_the_worker_runs_in_its_own_process_over_the_pipe(tmp_path):
    """A worker that dies stops the driver with an error, not a hang. The ready wait is shorter than run_alpasim.sh's
    STARTUP_TIMEOUT_S, so the driver reports its own timeout first."""
    m = _model(tmp_path)
    startup = re.search(r"STARTUP_TIMEOUT_S=([0-9]+)$", (ROOT / "scripts/run_alpasim.sh").read_text(), re.M).group(1)
    assert m.READY_TIMEOUT_S < int(startup)
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER)
    w = m.Worker.__new__(m.Worker)
    w._proc = popen_python(script, PKG / "protocol.py", stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    w._lock = threading.Lock()
    assert w._call(None, 30)[0]["ready"]
    answer, arrays = w.predict(
        {"nav_text": "Continue straight", "num_traj_samples": 2}, {"frames": np.zeros((22, 2, 2, 3), np.uint8)}
    )
    assert (
        answer["cot"] == ["Continue straight"] * 2
        and arrays["xyz"].shape == (2, 64, 3)
        and arrays["xyz"][0, 0, 0] == 22
    )
    w._proc.stdin.close()
    w._proc.wait(10)
    with pytest.raises(RuntimeError, match="worker stopped"):
        w.predict({"nav_text": "x", "num_traj_samples": 1}, {})


# Stand-ins for torch, transformers and upstream, then worker.py main() (argv: worker.py, the checkpoint). predict's
# text holds the request's seed and the shape of the frames that upstream got
WORKER_STUBS = """
import importlib.util, sys, types
import numpy as np

class Tensor:   # worker.py reads upstream's output back with .detach().float().cpu().numpy()
    def __init__(self, a):
        self.a = a
    def detach(self):
        return self
    float = cpu = detach
    def numpy(self):
        return self.a

def load_model(ckpt, *, local_files_only, **kw):
    assert ckpt == sys.argv[2] and local_files_only is True
    print("a library line on stdout")   # must reach stderr, not the pipe
    return types.SimpleNamespace(config=None, tokenizer=None), {}

def predict(model, prepared, settings, device):
    k = settings["num_traj_samples"]
    text = f"seed {settings['seed']} frames {list(prepared['image_frames'].shape)}"
    return (Tensor(np.zeros((1, 1, k, 64, 3), np.float32)), Tensor(np.zeros((1, 1, k, 64, 3, 3), np.float32)),
            {"cot": [[text] * k]})

def module(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m

module("torch", __version__="0.0-stub", from_numpy=np.asarray,
       cuda=types.SimpleNamespace(get_device_name=lambda i: "stub GPU", synchronize=lambda: None))
module("transformers", __version__="5.17.0")
module("alpamayo2_edge")
module("alpamayo2_edge.checkpoint", load_model=load_model)
module("alpamayo2_edge.helper", prepare_model_inputs=lambda raw, config, tokenizer: raw, to_device=lambda x, device: x)
module("alpamayo2_edge.inference", _json_value=lambda x: x, predict=predict, validate_predictions=lambda *a: None)
module("alpamayo2_edge.sample", CAMERA_PIXEL_BOUNDS={}, validate_sample=lambda raw: None)
spec = importlib.util.spec_from_file_location("worker", sys.argv[1])
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
sys.exit(worker.main(["--ckpt", sys.argv[2]]))
"""


def test_the_worker_main_answers_a_request_over_its_pipe(tmp_path):
    """From the folder that a2e_driver.sh makes. A library's print goes to stderr, never into the pipe. At the end of
    stdin the worker exits 0."""
    a2e = tmp_path / "a2e"
    a2e.mkdir()
    for src in (DRV / "worker.py", ROOT / "scripts/alpamayo2edge/samples.py", PKG / "protocol.py"):
        shutil.copy(src, a2e / src.name)
    (tmp_path / "stubs.py").write_text(WORKER_STUBS)
    f, proto = _frames(), load_module("a2e_protocol", PKG / "protocol.py")
    rig = f.rig_frames(_cams(SIX), T0, f.plan_slots(SIX))
    sampling = {"top_p": 0.98, "temperature": 0.6, "max_generation_length": 256, "diffusion_steps": 10}
    header, arrays = _model(tmp_path).request_of(
        rig, np.zeros((20, 3)), np.tile(np.eye(3), (20, 1, 1)), "Turn left in 20m", T0, 7, sampling, 2
    )
    request = io.BytesIO()
    proto.send(request, header, arrays)
    r = run_python(
        tmp_path / "stubs.py",
        a2e / "worker.py",
        tmp_path / "ckpt",
        input=request.getvalue(),
        capture_output=True,
        timeout=60,
    )
    assert r.returncode == 0 and b"a library line on stdout" in r.stderr, r.stderr.decode()
    out = io.BytesIO(r.stdout)
    ready, _ = proto.recv(out)
    assert ready["ready"] is True and "load_s" in ready
    assert (ready["torch"], ready["transformers"], ready["gpu"]) == ("0.0-stub", "5.17.0", "stub GPU")
    answer, got = proto.recv(out)
    assert set(answer) == {"ok", "infer_s", "cot"} and answer["ok"] is True, answer
    assert answer["cot"] == ["seed 7 frames [22, 1, 3, 8, 12]"] * 2
    assert got["xyz"].shape == (2, 64, 3) and got["rot"].shape == (2, 64, 3, 3) and set(got) == {"xyz", "rot"}
    assert out.read() == b""


def test_the_wheel_passes_the_plugin_contract_only_as_the_repositorys_own_driver(tmp_path):
    """The wheel is reproducible. Without --builtin its configs are refused, because alpamayo2_edge is a built-in name.
    A custom plugin cannot use --builtin for another name."""
    pytest.importorskip("yaml")
    dp = ROOT / "scripts/driver_plugin.py"
    out = [
        run_python(
            "-I",
            DRV / "build_wheel.py",
            "--src",
            DRV / "plugin",
            "--out",
            tmp_path / d,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
        for d in ("a", "b")
    ]
    assert out[0][1] == out[1][1]  # the same sha256 twice
    whl, info = out[0][0], tmp_path / "info.json"
    run_python("-I", dp, "inspect", whl, "--out", info, check=True)
    assert list(json.loads(info.read_text())["models"]) == ["pai_alpamayo2_edge"]
    clone = alpasim_clone()
    if clone is None:
        pytest.skip("no local AlpaSim clone (set ALPASIM_CLONE)")
    base = (
        "-I",
        dp,
        "configs",
        whl,
        "--info",
        info,
        "--dest",
        tmp_path / "cfg",
        "--pinned-configs",
        Path(clone) / "src/wizard/configs",
    )
    ok = run_python(*base, "--driver", "alpamayo2_edge", "--builtin", capture_output=True, text=True)
    assert ok.returncode == 0 and ok.stdout.strip() == "pai_alpamayo2_edge", ok.stderr
    plain = run_python(*base, "--driver", "alpamayo2_edge_1cam", capture_output=True, text=True)
    assert plain.returncode == 1 and "is a built-in driver name" in plain.stderr
    other = run_python(*base, "--driver", "my_driver", "--builtin", capture_output=True, text=True)
    assert other.returncode == 1 and "--builtin is for the drivers" in other.stderr


def test_the_worker_venv_installs_from_pins_without_the_hf_token():
    """Each uv sync and install also has a time limit. The weights come at the pinned revision."""
    a2e = code_only((DRV / "a2e_driver.sh").read_text()).replace("\\\n", " ")
    uv = re.compile(r'\buv"? (--no-config )?(sync|pip install)\b')
    installs = [c for c in re.split(r"&&|\|\||[;{}]", a2e) if uv.search(c)]
    assert installs, "no uv sync or install found"
    for c in installs:
        assert c.lstrip().startswith("env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN "), f"gets the HF token: {c}"
        assert "timeout " in c and ("--locked" in c or "--require-hashes" in c), c
        # The AlpaSim checkout's [tool.uv] constraint is not pinned with ==, so --require-hashes needs --no-config
        assert "--require-hashes" not in c or "--no-config" in c, c
    assert re.search(r'\bdownload \S+\s+--revision "?\$rev\b', a2e), "the weights are not at the pinned revision"


def test_every_third_frame_of_the_world_model_gives_the_rig_its_frames():
    """RENDERER=omnidreams frames come 33 333 µs apart. Subsample 3 puts them in each slot's 100 ms window. At
    subsample 1, 24 frames cover less than 1 s (generative-simulation.md D35)."""
    f = _frames()
    slots = f.plan_slots([f.FRONT_WIDE])
    for lag in (0, 33_333):
        rig = f.rig_frames(_cams([f.FRONT_WIDE], n=24, step=3 * 33_333, lag=lag), T0, slots)
        assert [len(v) for v in rig.values()] == [len(f.offsets(c)) for c, _, _ in f.CAMERAS]
        with pytest.raises(f.RigError, match="no frame for t0"):
            f.rig_frames(_cams([f.FRONT_WIDE], n=24, step=33_333, lag=lag), T0, slots)


def test_the_driver_configs_leave_the_first_plan_margin_for_its_oldest_frame(tmp_path):
    """The rig needs a frame 2 s before t0, so the force-GT prefix is longer than that history. The model takes any
    context_length at or above the rig's own."""
    import yaml

    f = _frames()
    for name in ("pai_alpamayo2_edge", "alpamayo2_edge_1cam"):
        cfg = yaml.safe_load((PKG / f"configs/driver/{name}.yaml").read_text())
        run = yaml.safe_load((PKG / f"configs/driver/{name}_configs.yaml").read_text())
        context = cfg["inference"]["context_length"]
        force_gt = run["runtime"]["simulation_config"]["force_gt_duration_us"]
        assert context > f.CONTEXT_LENGTH, name
        assert force_gt > (f.CONTEXT_LENGTH - 1) * f.FRAME_INTERVAL_US, (name, force_gt)
        assert run["runtime"]["simulation_config"]["skip_driver_during_force_gt"] is True
        assert all(
            c["frame_interval_us"] == f.FRAME_INTERVAL_US for c in run["runtime"]["simulation_config"]["cameras"]
        )
    m = _model(tmp_path)
    cfg = types.SimpleNamespace(
        checkpoint_path="c",
        num_trajectory_samples=1,
        trajectory_selection=types.SimpleNamespace(
            strategy="ALWAYS_FIRST", max_num_distance_points=64, skip_first_n_distance_points=0
        ),
    )
    with pytest.raises(ValueError, match="context_length"):
        m.Alpamayo2EdgeModel.from_config(cfg, "cuda", list(SIX), f.CONTEXT_LENGTH - 1, 10)
    with pytest.raises(ValueError, match="10 Hz"):
        m.Alpamayo2EdgeModel.from_config(cfg, "cuda", list(SIX), f.CONTEXT_LENGTH, 5)


def test_the_navigation_text_is_the_one_that_the_runtime_sends(tmp_path):
    """The text comes in PredictionInput.navigation, not as a route to classify. Without it the model gets the
    settings' default (AlpaSim 0fceec9)."""
    import yaml

    m = _model(tmp_path)
    model = m.Alpamayo2EdgeModel.__new__(m.Alpamayo2EdgeModel)
    model._settings = {"default_nav_text": "Continue straight"}
    send = lambda text: types.SimpleNamespace(
        navigation=None if text is None else types.SimpleNamespace(instruction_text=text)
    )  # noqa: E731
    assert model.nav_text(send(" Turn left in 20m ")) == ("Turn left in 20m", "route")
    assert model.nav_text(send("")) == ("Continue straight", "default")
    assert model.nav_text(send(None)) == ("Continue straight", "default")
    for name in ("pai_alpamayo2_edge", "alpamayo2_edge_1cam"):
        run = yaml.safe_load((PKG / f"configs/driver/{name}_configs.yaml").read_text())
        assert run["runtime"]["simulation_config"]["nav_instruction"] == {"source": "geometry"}
