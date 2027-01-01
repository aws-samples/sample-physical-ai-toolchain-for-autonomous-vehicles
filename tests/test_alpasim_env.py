"""The environment API of `launch alpasim-env`: scripts/alpasim_env/ without gRPC, its client, the runner's
preparation and the upstream interfaces at the pin (docs/design/byo-models.md D10-D12)."""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import socket
import subprocess
import threading
import time
import zipfile

import pytest

from helpers import ALPASIM_PIN, ROOT, alpasim_clone, load_module, run_bash, stage_sandbox, write_exe
from sfn_fakes import BUCKET, FakeEc2, FakeS3, use, validate
from stacks import layout
from stacks.sfn_runner import stages as S
from test_run_manifest import _ended, _launched

ENV = ROOT / "scripts/alpasim_env"
CORE = load_module("_t_env_core", ENV / "core.py")
PREP = load_module("_t_env_prepare", ENV / "prepare.py")
CLIENT = load_module("_t_env_client", ENV / "client.py")
RUN = layout.new_run_id(ms=1_800_000_000_000, rnd=21)
SCENE = {"scene": "own-scene", "nurec_run": RUN, "start_us": 600_000, "min_start_us": 100_000}
CAM = "camera_front_wide_120fov"


class FakeRuntime:
    """simulate() that calls the driver as AlpaSim's runtime does, until `steps` drives or a terminate."""

    def __init__(self, env, steps: int = 3, aggregated: dict | None = None):
        self.env, self.steps, self.plans, self.calls = env, steps, [], []
        self.aggregated = aggregated or {"collision_any": 0.0, "progress_rel": 0.5}

    def __call__(self, scene, start_us, seed, session_uuid):
        self.calls.append((scene, start_us, seed))
        env = self.env
        env.on_start_session(session_uuid, [{"logical_id": CAM}])
        for i in range(self.steps):
            t = start_us + i * 100_000
            frame = {"camera": CAM, "frame_start_us": t - 30_000, "frame_end_us": t, "format": "jpeg", "image": "AA=="}
            env.on_image(session_uuid, frame)
            pose = {"timestamp_us": t, "position": [float(i), 0.0, 0.0], "quaternion": [1.0, 0.0, 0.0, 0.0]}
            env.on_egomotion(session_uuid, [{**pose, "dynamic_state": None}])
            env.on_route(session_uuid, {"timestamp_us": t, "waypoints": [[10.0, 0.0, 0.0]]})
            plan, terminate = env.on_drive(session_uuid, t, t + 100_000)
            self.plans.append(plan)
            if terminate:
                break
        env.on_close_session(session_uuid)
        return {
            "success": True,
            "rollout_uuid": "rollout-1",
            "aggregated": dict(self.aggregated),
            "timestep": [
                {"name": name, "timestamps_us": [start_us], "values": [v], "valid": [v == v]}
                for name, v in self.aggregated.items()
            ],
        }


def _env(tmp_path=None, steps: int = 3, aggregated: dict | None = None, **kw):
    env = CORE.Env([SCENE], log=tmp_path / "episodes.jsonl" if tmp_path else None, **kw)
    env.simulate = FakeRuntime(env, steps, aggregated)
    return env


def _plan(t: int) -> list:
    """A plan from time_now_us `t`: AlpaSim's controller reads the ego pose at its first time."""
    return [
        {"timestamp_us": t + dt, "position": [dt / 1e5, 0.0, 0.0], "quaternion": [1.0, 0.0, 0.0, 0.0]}
        for dt in (0, 100_000)
    ]


def _episodes(tmp_path) -> list:
    return [json.loads(x) for x in (tmp_path / "episodes.jsonl").read_text().splitlines()]


def _refused(fn, body) -> int:
    with pytest.raises(CORE.Refused) as e:
        fn(body)
    return e.value.status


def test_an_episode_steps_to_its_end_with_its_reward_and_metrics(tmp_path):
    """Each step answers the waiting drive call with its plan."""
    terms = [{"kind": "metric", "metric_name": "progress_rel", "scale": 2.0}]
    env = _env(tmp_path, terms=terms)
    obs = env.reset({"scene": "own-scene", "seed": 7})
    assert env.simulate.calls == [("own-scene", 600_000, 7)]
    assert (obs["done"], obs["steps"], obs["time_now_us"], obs["time_query_us"]) == (False, 0, 600_000, 700_000)
    assert [f["camera"] for f in obs["frames"]] == [CAM] and obs["calibration"] == [{"logical_id": CAM}]
    assert obs["ego"][0]["position"] == [0.0, 0.0, 0.0] and obs["route"]["waypoints"] == [[10.0, 0.0, 0.0]]
    obs = env.step({"plan": _plan(obs["time_now_us"])})
    assert (obs["done"], obs["steps"], len(obs["frames"]), obs["ego"][0]["position"]) == (False, 1, 1, [1.0, 0.0, 0.0])
    obs = env.step({"plan": _plan(obs["time_now_us"])})
    end = env.step({"plan": _plan(obs["time_now_us"])})
    assert (end["done"], end["end"], end["steps"], end["reward"]) == (True, "steps", 3, 1.0)
    assert end["reward_terms"] == {"progress_rel": 0.5} and end["metrics"]["aggregated"]["collision_any"] == 0.0
    assert env.simulate.plans[0] == [
        (600_000, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
        (700_000, (1.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    ]
    (rec,) = _episodes(tmp_path)
    assert (rec["episode"], rec["scene"], rec["seed"], rec["steps"], rec["end"], rec["reward"]) == (
        1,
        "own-scene",
        7,
        3,
        "steps",
        1.0,
    )


def test_done_ends_an_episode_at_once_and_a_reset_ends_the_running_one(tmp_path):
    """step(done=true) answers the pending drive call with terminate_session."""
    env = _env(tmp_path, steps=50)
    env.reset({"scene": "own-scene"})
    end = env.step({"plan": [], "done": True})
    assert (end["done"], end["end"], end["reward"]) == (True, "done", None)
    assert env.simulate.plans == [[]]
    env.reset({"scene": "own-scene", "start_us": 200_000})
    env.reset({"scene": "own-scene"})
    env.close("stop")
    assert [(r["end"], r["start_us"]) for r in _episodes(tmp_path)] == [
        ("done", 600_000),
        ("reset", 200_000),
        ("stop", 600_000),
    ]


def _to_end(env, obs) -> dict:
    while not obs["done"]:
        obs = env.step({"plan": _plan(obs["time_now_us"])})
    return obs


def test_a_metric_without_a_value_ends_the_episode_as_null(tmp_path):
    """AlpaSim aggregates a metric without valid values to NaN, which JSON does not have."""
    terms = [{"kind": "metric", "metric_name": "offroad", "scale": 1.0}]
    env = _env(tmp_path, aggregated={"offroad": float("nan"), "progress_rel": 0.5}, terms=terms)
    end = _to_end(env, env.reset({"scene": "own-scene"}))
    json.dumps(end, allow_nan=False)
    assert (end["end"], end["reward"], end["metrics"]["aggregated"]["offroad"]) == ("steps", None, None)
    assert end["metrics"]["timestep"][0]["values"] == [None] and "offroad" in end["reward_note"]
    (rec,) = _episodes(tmp_path)
    assert rec["aggregated"] == {"offroad": None, "progress_rel": 0.5}


def test_an_observation_with_a_value_that_is_not_finite_is_json():
    """A NaN pose becomes null, so the answer is JSON and the step stays the trainer's."""
    env = CORE.Env([SCENE])

    def simulate(scene, start_us, seed, session_uuid):
        pose = {"timestamp_us": start_us, "position": [float("nan"), 0.0, 0.0], "quaternion": [1.0, 0.0, 0.0, 0.0]}
        env.on_egomotion(session_uuid, [{**pose, "dynamic_state": None}])
        env.on_drive(session_uuid, start_us, start_us + 100_000)
        return {"success": True}

    env.simulate = simulate
    obs = env.reset({"scene": "own-scene"})
    json.dumps(obs, allow_nan=False)
    assert obs["ego"][0]["position"] == [None, 0.0, 0.0]
    env.close("stop")


def test_a_reset_that_the_limit_refuses_leaves_the_running_episode(tmp_path):
    env = _env(tmp_path, max_episodes=1)
    obs = env.reset({"scene": "own-scene"})
    assert _refused(env.reset, {"scene": "own-scene"}) == 410
    assert env.ep.result is None and not (tmp_path / "episodes.jsonl").exists()
    assert _to_end(env, obs)["end"] == "steps"
    assert [r["end"] for r in _episodes(tmp_path)] == ["steps"]


def test_steps_out_of_order_and_bad_values_are_refused():
    env = _env(steps=5)
    assert _refused(env.step, {"plan": _plan(0)}) == 409  # no episode
    for body in (
        {"scene": "clipgt-of-nvidia"},
        {"scene": "own-scene", "start_us": 5},  # before the scene's first start
        {"scene": "own-scene", "seed": -1},
        {"scene": "own-scene", "seed": True},
        {"scene": "own-scene", "other": 1},
    ):
        assert _refused(env.reset, body) == 400, body
    obs = env.reset({"scene": "own-scene"})
    t = obs["time_now_us"]
    pose = _plan(t)[0]
    for body in (
        {"plan": []},  # no pose and not done
        {"plan": [{**pose, "position": [0.0, 0.0]}]},
        {"plan": [pose, pose]},  # times must increase
        {"plan": [{**pose, "timestamp_us": t + 1}]},  # the first pose after time_now_us
        {"plan": [{**pose, "position": [float("nan"), 0.0, 0.0]}]},
        {"plan": [{**pose, "quaternion": [0.0, 0.0, 0.0, 0.0]}]},
        {"plan": [{**pose, "frame": "rig"}]},
        {"plan": _plan(t), "done": "yes"},
    ):
        assert _refused(env.step, body) == 400, body
    env.close("stop")


def test_the_idle_stop_and_the_episode_limit_end_the_environment(tmp_path):
    """The billing guard stops the environment even while a request waits."""
    env = _env(tmp_path, steps=5, idle_s=0.3, max_episodes=1)
    env.reset({"scene": "own-scene"})
    deadline = time.monotonic() + 10
    with env.cond:
        while env.ep.result is None and time.monotonic() < deadline:
            env.cond.wait(1)
    assert [r["end"] for r in _episodes(tmp_path)] == ["idle"]
    assert env.should_stop() == "episodes" and _refused(env.reset, {"scene": "own-scene"}) == 410
    quiet = _env(idle_s=0.2)
    assert quiet.should_stop() is None
    quiet.last -= 1
    assert quiet.should_stop() == "idle"
    quiet.touch(1)
    assert quiet.should_stop() is None
    quiet.stop_at = time.time() - 1
    assert quiet.should_stop() == "guard"


@pytest.mark.parametrize(
    "headers, why",
    [
        ({"Host": "evil.example:8765"}, "Host"),  # DNS rebinding
        ({"Host": "127.0.0.1.evil.example"}, "Host"),
        ({"Host": "localhost.evil.example:8765"}, "Host"),
        ({"Host": "127.0.0.1:65536"}, "Host"),
        ({"Host": "localhost:"}, "Host"),
        ({}, "Host"),
        ({"Host": "127.0.0.1:8765", "Origin": "https://evil.example"}, "Origin"),
        ({"Host": "localhost:8765", "Sec-Fetch-Site": "cross-site"}, "Sec-Fetch-Site"),
        ({"Host": "localhost:8765", "Sec-Fetch-Site": "same-origin"}, "Sec-Fetch-Site"),
    ],
)
def test_a_web_page_gets_no_answer(headers, why):
    assert why in CORE.request_refusal("POST", headers)


def test_a_trainer_on_the_loopback_passes():
    """The local port of the forward can be another one than the instance's (localPortNumber)."""
    for host in ("127.0.0.1:8765", "localhost:18765", "127.0.0.1:1", "localhost:65535", "127.0.0.1", "localhost"):
        assert CORE.request_refusal("POST", {"Host": host}) is None, host
    assert CORE.request_refusal("GET", {"Host": "127.0.0.1:8765", "Sec-Fetch-Site": "none"}) is None


def _post(port: int, path: str, body: bytes, **headers) -> tuple:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("POST", path, body=body, headers={"Content-Type": "application/json", **headers})
    r = c.getresponse()
    return r.status, json.loads(r.read())


def test_the_http_api_takes_one_json_object_from_the_loopback_only():
    env = _env()
    httpd = CORE.serve_http(env, 0)
    port = httpd.server_address[1]
    try:
        assert httpd.server_address[0] == "127.0.0.1"
        assert _post(port, "/reset", b'{"scene": "own-scene"}', Host="evil.example")[0] == 403
        assert _post(port, "/reset", b"scene=own-scene", **{"Content-Type": "text/plain"})[0] == 415
        assert _post(port, "/reset", b"[1]")[0] == 400
        assert _post(port, "/nowhere", b"{}")[0] == 404
        status, got = _post(port, "/step", b'{"plan": []}')
        assert status == 400 and "pose" in got["error"]
    finally:
        env.close("stop")
        httpd.shutdown()
        httpd.server_close()


def test_a_stalled_request_frees_the_api_after_the_socket_timeout(monkeypatch):
    """Until the timeout, a body cut short holds the one request slot and the idle stop."""
    monkeypatch.setattr(CORE, "SOCKET_TIMEOUT_S", 0.5)
    env = _env()
    httpd = CORE.serve_http(env, 0)
    port = httpd.server_address[1]
    stalled = socket.create_connection(("127.0.0.1", port))
    try:
        head = (
            b"POST /reset HTTP/1.0\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{"
        )
        stalled.sendall(head)
        deadline = time.monotonic() + 10
        while not env.inflight and time.monotonic() < deadline:
            time.sleep(0.01)
        assert env.inflight == 1 and env.should_stop() is None
        while env.inflight and time.monotonic() < deadline:
            time.sleep(0.05)
        assert env.inflight == 0 and not env.busy.locked()
        assert [s["scene"] for s in CLIENT.Env(port, timeout_s=10).info()["scenes"]] == ["own-scene"]
    finally:
        stalled.close()
        env.close("stop")
        httpd.shutdown()
        httpd.server_close()


def test_the_client_runs_episodes_until_the_environment_ends(tmp_path):
    env = _env(tmp_path, terms=[{"kind": "metric", "metric_name": "progress_rel", "scale": -1.0}])
    httpd = CORE.serve_http(env, 0)
    c = CLIENT.Env(httpd.server_address[1], timeout_s=30)
    assert [s["scene"] for s in c.info()["scenes"]] == ["own-scene"]
    with pytest.raises(CLIENT.Refused) as e:
        c.step(_plan(0))
    assert e.value.status == 409
    obs = c.reset("own-scene", seed=3)
    assert CLIENT.frame_bytes(obs["frames"][0]) == b"\x00"
    while not obs["done"]:
        obs = c.step(_plan(obs["time_now_us"]))
    assert (obs["end"], obs["reward"], obs["steps"]) == ("steps", -0.5, 3)
    env.stopping = "episodes"
    assert CORE.run_until_stop(env, httpd, poll_s=0.01) == "episodes"
    with pytest.raises(CLIENT.Ended):
        c.info()


def test_the_answer_goes_out_after_the_request_slot_is_free(tmp_path):
    """Else a client that sends its next request at once gets a false 409."""
    env = _env(tmp_path)
    httpd = CORE.serve_http(env, 0)
    taken, write = [], httpd.RequestHandlerClass._write

    def watched(self, status, body):
        taken.append(env.busy.locked())
        write(self, status, body)

    httpd.RequestHandlerClass._write = watched
    try:
        c = CLIENT.Env(httpd.server_address[1], timeout_s=30)
        c.info()
        with pytest.raises(CLIENT.Refused):
            c.step(_plan(0))  # a refusal (no episode) too
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert taken == [False, False]


def test_an_answer_cut_off_is_ended():
    """The environment stops while it sends an answer."""
    srv = socket.create_server(("127.0.0.1", 0))

    def answer():
        conn, _ = srv.accept()
        conn.recv(65536)
        conn.sendall(b"HTTP/1.0 200 OK\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{")
        conn.close()

    t = threading.Thread(target=answer, daemon=True)
    t.start()
    try:
        with pytest.raises(CLIENT.Ended):
            CLIENT.Env(srv.getsockname()[1], timeout_s=10).info()
    finally:
        t.join(5)
        srv.close()


def test_the_reward_file_is_checked_and_distance_to_gt_is_refused():
    rw = CORE.reward_module()
    ok = json.dumps({"terms": [{"kind": "metric", "metric_name": "progress_rel", "scale": 1}]}).encode()
    assert CORE.reward_terms(ok, hashlib.sha256(ok).hexdigest()) == [
        {"kind": "metric", "metric_name": "progress_rel", "scale": 1.0}
    ]
    gt = json.dumps({"terms": [{"kind": "distance_to_gt", "scale": 1}]}).encode()
    with pytest.raises(rw.Refused, match="distance_to_gt"):
        CORE.reward_terms(gt, hashlib.sha256(gt).hexdigest())
    with pytest.raises(rw.Refused, match="sha256"):
        CORE.reward_terms(ok, "0" * 64)
    terms = [{"kind": "metric", "metric_name": "offroad", "scale": 1.0}]
    assert CORE.episode_reward(terms, {"progress_rel": 1.0}) == (None, {}, "the episode has no finite value of offroad")
    assert CORE.episode_reward(None, {"offroad": 1.0}) == (None, None, None)


def _read_json(docs: dict):
    return lambda key: docs.get(key)


def test_the_scene_check_takes_operator_data_only():
    """Only a NuRec run of the operator's NCore upload passes. A PhysicalAI-AV clip, or a record that does not read,
    is refused."""
    own, pai, gone, odd = (layout.new_run_id(ms=1_800_000_000_000, rnd=n) for n in (31, 32, 33, 34))

    def doc(rid, **extra):
        return {"run_id": rid, "stage": "nurec", "inputs": [], "params": {}, **extra}

    docs = {
        layout.run_prefix("nurec", own, "artifacts") + "run.json": doc(
            own, inputs=[{"name": "dataset", "uri": "s3://bucket/datasets/my-drive/"}]
        ),
        layout.run_prefix("nurec", pai, "artifacts") + "run.json": doc(
            pai, params={"clip_id": "01d503d4-449b-46fc-8d78-9085e70d3554"}
        ),
        layout.run_prefix("nurec", odd, "artifacts") + "run.json": doc(odd, parents=[{"stage": "qc", "run_id": own}]),
    }
    assert PREP.scene_refusal(own, layout, _read_json(docs)) is None
    assert "clip:01d503d4" in PREP.scene_refusal(pai, layout, _read_json(docs))
    assert "no register record and no run.json" in PREP.scene_refusal(gone, layout, _read_json(docs))
    assert f"qc/{own}: its records did not read" in PREP.scene_refusal(odd, layout, _read_json(docs))


def test_each_camera_renders_at_its_size_in_the_scene(tmp_path):
    usdz = tmp_path / "scene.usdz"
    rig = {
        "camera_calibrations": {
            "a": {"logical_sensor_name": "camera_front", "camera_model": {"parameters": {"resolution": [1280, 720]}}}
        }
    }
    with zipfile.ZipFile(usdz, "w") as z:
        z.writestr("rig_trajectories.json", json.dumps(rig))
    sizes = PREP.camera_sizes(usdz)
    assert PREP.cameras_override(["camera_front"], sizes) == (
        "runtime.simulation_config.cameras=[{logical_id:camera_front,height:720,width:1280,"
        "frame_interval_us:100000,shutter_duration_us:30000}]"
    )
    with pytest.raises(PREP.Refused, match="its cameras: camera_front"):
        PREP.cameras_override([CAM], sizes)
    with pytest.raises(PREP.Refused, match="different camera names"):
        PREP.cameras_override(["camera_front", "camera_front"], sizes)


SCENES = "/home/ubuntu/alpasim-env/own-usdz"  # the runner's USDZ_ROOT
SRC = "/home/ubuntu/alpasim/src"  # the runner's "$PWD/src"
NET = {"microservices_network": {"driver": "bridge"}}


def test_the_compose_publishes_each_port_on_the_loopback_only():
    doc = {
        "services": {
            "renderer-0": {"image": "nre"},
            "prometheus-0": {"ports": ["9090:9090"]},
            "runtime-0": {"ports": ["6999:6999", 7100]},
        }
    }
    out = PREP.checked_compose(doc, 6999, SCENES, SRC)["services"]
    assert out["runtime-0"]["ports"] == ["127.0.0.1:6999:6999", "127.0.0.1:7100:7100"]
    assert out["prometheus-0"]["ports"] == ["127.0.0.1:9090:9090"] and "ports" not in out["renderer-0"]
    for svc, why in (
        ({"ports": ["0.0.0.0:6999:6999"]}, "port entry"),
        ({"ports": ["6999-7000:6999-7000"]}, "port entry"),
        ({"ports": ["6999:7000"]}, "port entry"),
        ({"ports": ["7100:7100"]}, "runtime's port 6999"),
    ):
        with pytest.raises(PREP.Refused, match=why):
            PREP.checked_compose({"services": {"runtime-0": svc}}, 6999, SCENES, SRC)


def test_the_compose_keeps_the_bridge_and_mounts_only_the_scenes_of_the_launch_read_only():
    """The trainer's plans and poses reach the runtime, the controller and the renderer. So no service gets a host
    namespace, a network other than the file's bridge, or the shared scene cache."""
    runtime = {"ports": ["6999:6999"], "networks": ["microservices_network"]}
    doc = {
        "networks": NET,
        "services": {
            "renderer-0": {
                "networks": ["microservices_network"],
                "volumes": [f"{SCENES}:/mnt/nre-data", "/opt/alpasim/data/nre-artifacts/ego-hoods:/mnt/ego-hoods"],
            },
            "runtime-0": {**runtime, "volumes": [f"{SCENES}/:/mnt/nre-data:rw", "/w/run:/mnt/log_dir", "/cache"]},
        },
    }
    out = PREP.checked_compose(doc, 6999, SCENES, SRC)["services"]
    assert out["renderer-0"]["volumes"] == [
        f"{SCENES}:/mnt/nre-data:ro",
        "/opt/alpasim/data/nre-artifacts/ego-hoods:/mnt/ego-hoods:ro",
    ]
    assert out["runtime-0"]["volumes"] == [f"{SCENES}/:/mnt/nre-data:ro", "/w/run:/mnt/log_dir", "/cache"]
    for change, why in (
        ({"network_mode": "host"}, "network_mode"),  # wizard.debug_flags.use_localhost=true
        ({"pid": "host"}, "pid"),
        ({"ipc": "host"}, "ipc"),
        ({"userns_mode": "host"}, "userns_mode"),
        ({"networks": ["hostnet"]}, "networks"),
        ({"volumes": ["/mnt/cache/alpasim/nre-artifacts:/mnt/nre-data"]}, "scene data"),  # the shared scene cache
        ({"volumes": ["/mnt/cache/alpasim/nre-artifacts:/mnt/nre-data/cache"]}, "scene data"),  # below the scene data
        ({"volumes": [f"{SCENES}/s0:/mnt/scene"]}, "scene data"),
        ({"volumes": [{"type": "bind", "source": "/mnt/cache/alpasim", "target": "/mnt/nre-data"}]}, "scene data"),
    ):
        with pytest.raises(PREP.Refused, match=why):
            PREP.checked_compose({"networks": NET, "services": {"runtime-0": {**runtime, **change}}}, 6999, SCENES, SRC)
    for nets in ({"n": {"driver": "host"}}, {"n": {"driver": "bridge", "external": True, "name": "host"}}):
        with pytest.raises(PREP.Refused, match="bridge networks"):
            PREP.checked_compose(
                {"networks": nets, "services": {"runtime-0": {"ports": ["6999:6999"]}}}, 6999, SCENES, SRC
            )


def test_every_service_mounts_alpasims_src_read_only(tmp_path):
    """server.py on the host imports alpasim_grpc from AlpaSim's src/, so no container may change it (D11)."""
    src = tmp_path / "alpasim/src"
    (src / "grpc").mkdir(parents=True)
    (tmp_path / "link").symlink_to(src / "grpc")
    src, link = str(src), str(tmp_path / "link")
    runtime = {"ports": ["6999:6999"], "networks": ["microservices_network"]}
    long_src = {"type": "bind", "source": src, "target": "/repo/src"}
    doc = {
        "networks": NET,
        "services": {
            "physics-0": {
                "volumes": [{"type": "bind", "source": SCENES, "target": "/mnt/nre-data"}, f"{src}:/repo/src"]
            },
            "controller-0": {"volumes": ["/w/run:/mnt/config", f"{src}/grpc/:/repo/src/grpc:rw", long_src]},
            "runtime-0": {**runtime, "volumes": [f"{link}:/g:z", "/proc:/host/proc:ro", "/w/run:/mnt/log_dir"]},
        },
    }
    assert len(PREP.writable_mounts(doc["services"], src)) == 4  # the wizard's form before the rewrite
    out = PREP.checked_compose(doc, 6999, SCENES, src)["services"]
    assert out["physics-0"]["volumes"] == [
        {"type": "bind", "source": SCENES, "target": "/mnt/nre-data", "read_only": True},
        f"{src}:/repo/src:ro",
    ]
    assert out["controller-0"]["volumes"] == [
        "/w/run:/mnt/config",
        f"{src}/grpc/:/repo/src/grpc:ro",
        {**long_src, "read_only": True},
    ]
    assert out["runtime-0"]["volumes"] == [f"{link}:/g:ro", "/proc:/host/proc:ro", "/w/run:/mnt/log_dir"]
    assert PREP.writable_mounts(out, src) == []
    # plugins/ is in the uv workspace of src/
    plugins = str(tmp_path / "alpasim/plugins")
    got = PREP.checked_compose(
        {"networks": NET, "services": {"runtime-0": {**runtime, "volumes": [f"{plugins}:/repo/plugins"]}}},
        6999,
        SCENES,
        src,
    )["services"]["runtime-0"]["volumes"]
    assert got == [f"{plugins}:/repo/plugins:ro"]
    # server.py's .venv and the runner's copy of scripts/
    venv, code = str(tmp_path / "alpasim/.venv"), str(PREP.HERE.parent)
    got = PREP.checked_compose(
        {"networks": NET, "services": {"runtime-0": {**runtime, "volumes": [f"{venv}:/v", f"{code}:/c"]}}},
        6999,
        SCENES,
        src,
    )["services"]["runtime-0"]["volumes"]
    assert got == [f"{venv}:/v:ro", f"{code}:/c:ro"]
    for volume, why in (
        (f"{tmp_path}/alpasim:/repo", "writable mount of AlpaSim's src/"),  # the checkout that holds src/
        ("/:/rootfs:rw", "writable mount of AlpaSim's src/"),
        ({"type": "bind", "source": str(tmp_path), "target": "/t", "read_only": "yes"}, "writable mount"),
        ("alpasim-src:/repo/src", "absolute path"),  # a named volume can bind any folder
        ("/home/${USER}/alpasim/src:/repo/src", "absolute path"),  # compose interpolates it
        ({"type": "volume", "source": "alpasim-src", "target": "/repo/src"}, "type bind"),
    ):
        with pytest.raises(PREP.Refused, match=why):
            PREP.checked_compose(
                {"networks": NET, "services": {"runtime-0": {**runtime, "volumes": [volume]}}}, 6999, SCENES, src
            )


def test_the_runner_checks_its_compose_with_the_src_of_its_checkout(tmp_path):
    yaml = pytest.importorskip("yaml")
    runner = (ROOT / "scripts/run_alpasim_env.sh").read_text()
    assert re.search(r"^cd alpasim \|\| exit 1$", runner, re.M)
    call = re.search(r'"\$PREP" compose (.*?) \\$', runner, re.M).group(1).split()
    assert call == ['"$WORK/run/docker-compose.yaml"', '"$COMPOSE"', '"$RUNTIME_PORT"', '"$USDZ_ROOT"', '"$PWD/src"']
    wizard = {
        "networks": NET,
        "services": {
            "runtime-0": {
                "networks": ["microservices_network"],
                "ports": ["6999:6999"],
                "volumes": [f"{SCENES}:/mnt/nre-data", f"{SRC}:/repo/src"],
            }
        },
    }
    (tmp_path / "in.yaml").write_text(yaml.safe_dump(wizard))
    args = ["compose", str(tmp_path / "in.yaml"), str(tmp_path / "out.yaml"), "6999", SCENES, SRC]
    assert PREP.main(args) == 0
    out = yaml.safe_load((tmp_path / "out.yaml").read_text())["services"]["runtime-0"]
    assert out["volumes"] == [f"{SCENES}:/mnt/nre-data:ro", f"{SRC}:/repo/src:ro"]
    assert PREP.main(args[:-1]) == 2  # no src folder: the usage


def _services_up(tmp_path, **rc) -> tuple:
    """Run services_up with a sudo stub that logs each call. `rc` sets the exit codes of iptables -I, docker compose
    and the IMDS probe."""
    runner = (ROOT / "scripts/run_alpasim_env.sh").read_text()
    parts = [
        re.search(p, runner, re.S | re.M).group(0)
        for p in (r"^IMDS_RULE=\(.*?\)$", r"^IMDS_PROBE='.*?'$", r"^services_up\(\) \{.*?^\}")
    ]
    stub = tmp_path / "stub"
    stub.mkdir(parents=True)
    calls = tmp_path / "calls.log"
    write_exe(
        stub,
        "sudo",
        f'echo "${{*//$\'\\n\'/ }}" >> "{calls}"\n'
        'case "$1 $2 ${*: -1}" in\n'
        '  "iptables -C "*) exit 1 ;;\n  "iptables -I "*) exit "${IPTABLES_RC:-0}" ;;\n'
        '  "docker compose "*) exit "${COMPOSE_RC:-0}" ;;\n'
        '  "docker run "*"169.254.169.254"*) exit "${PROBE_RC:-0}" ;;\nesac\n',
    )
    write_exe(stub, "timeout", '[ "$1" = -k ] && shift 2\nshift\nexec "$@"\n')
    (tmp_path / "run").mkdir()
    script = 'phase() { echo "phase $*"; }\n' + "\n".join(parts) + "\n"
    script += 'WORK=$1 COMPOSE_PROJECT=pai-alpasim-env LOCAL_IMG=alpasim-base:1\nservices_up "$WORK/run/c.yaml"\n'
    env = {"PATH": f"{stub}:/usr/bin:/bin", **{k.upper(): str(v) for k, v in rc.items()}}
    r = run_bash(script, tmp_path, capture_output=True, text=True, timeout=30, env=env)
    return r, calls.read_text().splitlines() if calls.exists() else []


def test_every_container_of_the_run_is_cut_off_from_imds_before_the_services_start(tmp_path):
    """The probe runs on the run's own bridge network."""
    r, calls = _services_up(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    rule = "iptables -I DOCKER-USER -d 169.254.169.254/32 -m comment --comment pai-alpasim-env -j DROP"
    create = next(i for i, c in enumerate(calls) if c.startswith("docker compose") and "up --no-start" in c)
    probe = next(i for i, c in enumerate(calls) if c.startswith("docker run") and "169.254.169.254" in c)
    start = next(i for i, c in enumerate(calls) if c.startswith("docker compose") and c.endswith("up -d"))
    assert calls.index(rule) < create < probe < start
    assert "--network pai-alpasim-env_microservices_network" in calls[probe]
    for n, (rc, said, first) in enumerate(
        (({"iptables_rc": 1}, "cannot block IMDS", "docker"), ({"probe_rc": 3}, "still reaches IMDS", "up -d"))
    ):
        r, calls = _services_up(tmp_path / f"fail{n}", **rc)
        assert r.returncode == 1 and said in r.stdout, r.stdout + r.stderr
        assert not any(first in c for c in calls), calls


def test_the_imds_drop_is_the_rule_of_a_driver_plugin_run():
    rule = re.compile(r"^\s*\w*IMDS_RULE=\((.*)\)$", re.M)
    plugin = rule.search((ROOT / "scripts/driver_plugin.sh").read_text()).group(1).split()
    env = rule.search((ROOT / "scripts/run_alpasim_env.sh").read_text()).group(1).split()
    assert env == [("pai-alpasim-env" if w == "pai-driver-plugin" else w) for w in plugin]


def test_the_runner_takes_the_operators_scenes_only(tmp_path):
    """A PhysicalAI-AV scene stops it before any download of tools or AlpaSim."""
    path = "scripts/run_alpasim_env.sh"
    code = {
        f"gpu-bucket/code/scripts/{f}": (ROOT / "scripts" / f).read_text()
        for f in (
            "alpasim_env/core.py",
            "alpasim_env/server.py",
            "alpasim_env/prepare.py",
            "lineage/sources.py",
            "flywheel/reward.py",
            "flywheel/metric_contract.py",
            "flywheel/metric_contract.json",
            "flywheel/mini_yaml.py",
        )
    }
    run_json = {
        "run_id": RUN,
        "stage": "nurec",
        "inputs": [],
        "params": {"clip_id": "01d503d4-449b-46fc-8d78-9085e70d3554"},
    }
    files = {**code, "gpu-bucket/" + layout.run_prefix("nurec", RUN, "artifacts") + "run.json": json.dumps(run_json)}
    launched = _launched(tmp_path, path, pins=True, files=files, NUREC_RUNS=RUN)
    _ended(launched, path, f"nurec/{RUN} is no operator data (nurec/{RUN} read clip:01d503d4")
    assert "alpasim.git" not in launched[0].stdout + launched[0].stderr


_ENV_SFN = """case "$*" in
  *"ssm get-parameter"*artifacts/bucket*) echo gpu-bucket ;;
  *"ssm get-parameter"*orchestration/*) echo arn:aws:states:us-east-2:123456789012:stateMachine:pai-auto-stage-alpasim-env ;;
  "s3 cp s3://gpu-bucket/runs/"*) printf '{"stage": "nurec", "inputs": [], "params": {}}' > "$4" ;;
  "s3 cp s3://gpu-bucket/datasets/r.json "*) cp "$HOME/r.json" "$4" ;;
  *) echo "unexpected: $*" >&2; exit 1 ;;
esac
"""


@pytest.mark.parametrize("kind, ok", [("metric", True), ("distance_to_gt", False)])
def test_the_step_functions_plan_checks_the_reward_file_as_the_runner(tmp_path, kind, ok):
    """bin/pipeline-run.sh checks the scenes and the reward terms before the start, as bin/run-gpu.sh does."""
    repo, env = stage_sandbox(tmp_path, _ENV_SFN, extra=("scripts/alpasim_env",))
    term = {"kind": kind, "scale": 1, **({"metric_name": "progress_rel"} if kind == "metric" else {})}
    data = json.dumps({"terms": [term]}).encode()
    (tmp_path / "r.json").write_bytes(data)
    reward = {"REWARD_FILE": "s3://gpu-bucket/datasets/r.json", "REWARD_FILE_SHA256": hashlib.sha256(data).hexdigest()}
    r = subprocess.run(
        ["bash", str(repo / "bin/pipeline-run.sh"), "stage", "alpasim-env"],
        env={**env, "NUREC_RUNS": RUN, **reward, "DRY_RUN": "1", "WAIT": "0"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    assert ok or ("distance_to_gt" in r.stderr and "nothing started" in r.stderr), r.stderr


def test_validate_takes_the_operators_scenes_with_their_limits_and_the_deployed_runner(sfn_env):
    for bad in (
        {},
        {"NUREC_RUNS": f"{RUN},{RUN}"},
        {"NUREC_RUNS": ",".join(layout.new_run_id(ms=1_800_000_000_000, rnd=n) for n in range(40, 57))},
        {
            "NUREC_RUNS": f"{RUN},{layout.new_run_id(ms=1_800_000_000_000, rnd=22)}",
            "SCENE_MAP": f"s3://{BUCKET}/datasets/m.xodr",
        },
        {"NUREC_RUNS": RUN, "CAMERAS": "Camera-Front"},
        {"NUREC_RUNS": RUN, "CAMERAS": "camera_front,camera_front"},  # prepare.py on the instance refuses it too
        {"NUREC_RUNS": RUN, "IDLE_MINUTES": "1441"},
        {"NUREC_RUNS": RUN, "MAX_EPISODES": "100001"},
        {"NUREC_RUNS": RUN, "REWARD_FILE": f"s3://{BUCKET}/datasets/r.yaml"},
        {"NUREC_RUNS": RUN, "DRIVER": "vavam"},
    ):
        with pytest.raises(S.InvalidInput):
            S.validate_params("alpasim-env", bad)
    with pytest.raises(S.InvalidInput, match="alpasim_env/server.py differs from this checkout"):
        validate("alpasim-env", "ec2", {"NUREC_RUNS": RUN})
    s3 = FakeS3(missing=(layout.run_prefix("nurec", RUN, "artifacts"),))
    s3.scripts.add("alpasim_env/server.py")
    use(FakeEc2(), s3)
    with pytest.raises(S.InvalidInput, match=f"nurec run {RUN} \\(NUREC_RUNS\\)"):
        validate("alpasim-env", "ec2", {"NUREC_RUNS": RUN})
    s3 = FakeS3()
    s3.scripts.add("alpasim_env/server.py")
    use(FakeEc2(), s3)
    params = {"NUREC_RUNS": RUN, "CAMERAS": "camera_front", "IDLE_MINUTES": "15"}
    assert validate("alpasim-env", "ec2", params)["params"] == params
    # IDLE_MINUTES shares its format with nurec-serve, whose range is shorter
    longest = {"NUREC_RUNS": RUN, "IDLE_MINUTES": str(S.ALPASIM_ENV_MAX_IDLE_MIN)}
    assert validate("alpasim-env", "ec2", longest)["params"] == longest


def test_the_ports_of_the_runner_are_the_apis():
    runner = (ROOT / "scripts/run_alpasim_env.sh").read_text()
    assert re.search(rf"^ENV_PORT={CORE.PORT}\b", runner, re.M)
    assert CLIENT.Env().base.endswith(f":{CORE.PORT}")
    # a slow answer must be the API's 504, not Ended. A reset ends the episode, then waits for the first observation.
    assert CLIENT.Env().timeout_s > CORE.STEP_WAIT_S + CORE.START_WAIT_S


def test_a_failed_rollout_ends_its_episode_without_a_retry():
    runner = (ROOT / "scripts/run_alpasim_env.sh").read_text()
    assert "runtime.max_rollout_retries=0" in re.search(r"^WIZ_ARGS=\((.*?)\)$", runner, re.S | re.M).group(1).split()


def test_the_wizard_keeps_the_bridge_network_and_sends_no_recorded_path():
    """The runner's last two overrides, so no override of a scene can undo them (D10, D12)."""
    runner = (ROOT / "scripts/run_alpasim_env.sh").read_text()
    wiz = re.search(r"^WIZ_ARGS=\((.*?)\)$", runner, re.S | re.M).group(1).split()
    assert wiz[-2:] == [
        "wizard.debug_flags.use_localhost=false",
        "runtime.simulation_config.send_recording_ground_truth=false",
    ]


def _at_pin(clone, rel: str) -> str:
    return subprocess.run(
        ["git", "-C", str(clone), "show", f"{ALPASIM_PIN}:{rel}"], capture_output=True, text=True, check=True
    ).stdout


def test_the_upstream_interfaces_are_those_of_the_pin():
    """What server.py, prepare.py and the runner take from AlpaSim. Read them again when ALPASIM_REF moves."""
    clone = alpasim_clone()
    if clone is None:
        pytest.skip("no local AlpaSim clone with the pinned commit (ALPASIM_CLONE=<path>)")
    ego = _at_pin(clone, "src/grpc/alpasim_grpc/v0/egodriver.proto")
    for rpc in ("start_session", "close_session", "submit_image_observation", "submit_egomotion_observation"):
        assert re.search(rf"rpc {rpc} \(", ego), rpc
    assert re.search(r"rpc drive \(DriveRequest\) returns \(DriveResponse\)", ego)
    assert re.search(r"bool terminate_session = 4;", ego)
    rt = _at_pin(clone, "src/grpc/alpasim_grpc/v0/runtime.proto")
    for field in (
        "repeated DriverAddress available_drivers = 1;",
        "uint32 n_concurrent_per_driver = 3;",
        "repeated string session_uuids = 3;",
        'reserved "scenario_id", "start_time_offset_us";',
        "SceneInfo scene = 6;",
        "common.Trajectory ego_history = 7;",
        "optional fixed64 policy_start_us = 5;",
        "fixed64 random_seed = 5;",
        "map<string, double> aggregated_metrics = 6;",
        "rpc get_runtime_info (common.Empty) returns (RuntimeInfo);",
    ):
        assert field in rt, field
    src = _at_pin(clone, "src/wizard/configs/driver_source/external_dynamic.yaml")
    assert "skip: true" in src and '"runtime"' in src and '"driver"' not in src
    schema = _at_pin(clone, "src/wizard/alpasim_wizard/schema.py")
    assert 'SERVER = "server"' in schema and 'NONE = "none"' in schema and "runtime_server_port" in schema
    # the runner's last overrides. network_mode is the only namespace key that the wizard writes.
    assert "use_localhost: bool = False" in schema
    compose = _at_pin(clone, "src/wizard/alpasim_wizard/deployment/docker_compose.py")
    assert compose.count('f"{port}:{port}"') == 1 and compose.count('f"{addr.port}:{addr.port}"') == 1
    assert [k for k in PREP.NAMESPACE_KEYS if f'ret["{k}"]' in compose] == ["network_mode"]
    base = _at_pin(clone, "src/wizard/configs/base_config.yaml")
    assert "skip_driver_during_force_gt" in base and "send_recording_ground_truth: false" in base
    assert "\nruntime:\n" in base and "\n  max_rollout_retries: " in base
    # the renderer, physics and runtime mount scenes.scene_cache, which the launch's scenes replace
    assert base.count(f'"${{scenes.scene_cache}}:{PREP.SCENE_DATA}"') == 3
    assert base.count(f'"${{ego_hoods.banks}}:{PREP.EGO_HOODS}"') == 1
    # each service mounts the checkout's src/ as a short volume entry
    assert base.count("\"${repo-relative:'src'}:/repo/src\"") == 5
    assert 'ret["volumes"] = [v.to_str() for v in container.volumes]' in compose
    omegaconf = _at_pin(clone, "src/wizard/alpasim_wizard/setup_omegaconf.py")
    assert 'register_new_resolver("repo-relative", lambda path: str(REPO_ROOT / path))' in omegaconf
    context = _at_pin(clone, "src/wizard/alpasim_wizard/context.py")
    assert "os.path.abspath(str(cfg.scenes.local_usdz_dir))" in context
    assert "cfg.scenes.scene_cache = sceneset_dir_abs_path" in context


def test_a_scene_line_with_auto_start_has_no_start_us():
    """The runtime serves a local USDZ at policy_start_us AUTO, so reset takes no start."""
    out = PREP.scenes_json([f"own-scene\t{RUN}\tAUTO\t0\n"])
    assert out == [{"scene": "own-scene", "nurec_run": RUN, "start_us": None, "min_start_us": 0}]
    env = CORE.Env(out)
    env.simulate = FakeRuntime(env, 1)
    # refused before an episode starts
    assert _refused(env.reset, {"scene": "own-scene", "start_us": 600_000}) == 400 and env.simulate.calls == []
    obs = env.reset({"scene": "own-scene"})
    assert env.simulate.calls == [("own-scene", None, 0)] and obs["scene"] == "own-scene"
