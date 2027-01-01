#!/usr/bin/env python3
"""server.py: the external AlpaSim driver of `pai launch alpasim-env` (docs/design/byo-models.md D10-D12).

It runs on the GPU instance in AlpaSim's venv at ALPASIM_REF (grpcio, protobuf and the compiled alpasim_grpc), after
scripts/run_alpasim_env.sh started AlpaSim's services with driver_source=external_dynamic:

  python -I server.py --runtime 127.0.0.1:<port> --bind <bridge gateway> --scenes scenes.json --episodes episodes.jsonl
      [--port 8765] [--reward-terms terms.json] [--idle-minutes N] [--max-episodes N] [--stop-at <epoch s>]

- The EgodriverService listens on the gateway address of the compose bridge network only (an ephemeral port): only
  AlpaSim's containers on that network reach it. Each call goes to core.Env.
- Each reset calls RuntimeService.simulate with one RolloutSpec (one rollout, the served scene of the
  episode, its session UUID and seed), this server's address and n_concurrent_per_driver 1.
- The trainer's HTTP API is core.serve_http() on 127.0.0.1:<port>.

It prints `ready: …` when the API listens, and `stopped: <reason> episodes=<n>` at the end (exit 0); exit 2 when the
runtime does not answer or does not know a scene, or when --stop-at comes before the API is ready.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from concurrent import futures
from pathlib import Path

import grpc
from alpasim_grpc.v0 import common_pb2, egodriver_pb2, egodriver_pb2_grpc, runtime_pb2, runtime_pb2_grpc
from google.protobuf import json_format

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("_pai_env_core", HERE / "core.py")
CORE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CORE)
# Camera images are larger than gRPC's default limit of 4 MiB
MESSAGE_BYTES = 64 << 20
OPTIONS = [("grpc.max_receive_message_length", MESSAGE_BYTES), ("grpc.max_send_message_length", MESSAGE_BYTES)]


class Driver(egodriver_pb2_grpc.EgodriverServiceServicer):
    """EgodriverService: each call to core.Env (a refusal is FAILED_PRECONDITION)."""

    def __init__(self, env):
        self.env = env

    def _call(self, context, fn, *args):
        try:
            return fn(*args)
        except CORE.Refused as e:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(e))

    def get_version(self, request, context):
        return common_pb2.VersionId(version_id="pai-alpasim-env")

    def start_session(self, request, context):
        cams = [
            json_format.MessageToDict(c, preserving_proto_field_name=True)
            for c in request.rollout_spec.vehicle.available_cameras
        ]
        self._call(context, self.env.on_start_session, request.session_uuid, cams)
        return common_pb2.SessionRequestStatus()

    def submit_image_observation(self, request, context):
        self._call(context, self.env.on_image, request.session_uuid, CORE.frame_json(request.camera_image))
        return common_pb2.Empty()

    def submit_egomotion_observation(self, request, context):
        poses = CORE.ego_json(request.trajectory, request.dynamic_states)
        self._call(context, self.env.on_egomotion, request.session_uuid, poses)
        return common_pb2.Empty()

    def submit_route(self, request, context):
        self._call(context, self.env.on_route, request.session_uuid, CORE.route_json(request.route))
        return common_pb2.Empty()

    def submit_recording_ground_truth(self, request, context):
        return common_pb2.Empty()  # not sent: the runner sets send_recording_ground_truth=false (D12)

    def drive(self, request, context):
        got = self._call(
            context, self.env.on_drive, request.session_uuid, int(request.time_now_us), int(request.time_query_us)
        )
        plan, terminate = got
        resp = egodriver_pb2.DriveResponse(terminate_session=bool(terminate))
        for ts, (x, y, z), (w, qx, qy, qz) in plan:
            p = resp.trajectory.poses.add()
            p.timestamp_us = ts
            p.pose.vec.x, p.pose.vec.y, p.pose.vec.z = x, y, z
            p.pose.quat.w, p.pose.quat.x, p.pose.quat.y, p.pose.quat.z = w, qx, qy, qz
        return resp

    def close_session(self, request, context):
        self.env.on_close_session(request.session_uuid)
        return common_pb2.Empty()


def scene_key(clip_id: str, policy_start_us) -> str:
    """AlpaSim's scene key: <clip>@t0=<policy start in µs, or AUTO> (alpasim_utils.types.Scene.scene_key)."""
    return f"{clip_id}@t0={'AUTO' if policy_start_us is None else int(policy_start_us)}"


def info_key(info) -> str:
    return scene_key(info.source.clip.clip_id, info.policy_start_us if info.HasField("policy_start_us") else None)


def simulator(stub, ip: str, port: int, timeout_s: float, served: dict):
    """core.Env's simulate: one RuntimeService.simulate call of one rollout on this server's driver address.

    served: {scene key: SceneInfo} of runtime_scenes(). The scene of a spec is one of them, as the runtime resolves a
    spec by its scene key (a start other than a served one needs an ego_history fork, which this server does not
    send). start_us None is AUTO."""

    def simulate(scene: str, start_us, seed: int, session_uuid: str) -> dict:
        req = runtime_pb2.SimulationRequest(n_concurrent_per_driver=1)
        drv = req.available_drivers.add()
        drv.ip, drv.port = ip, port
        key = scene_key(scene, start_us)
        info = served.get(key)
        if info is None:
            return {
                "success": False,
                "error": f"the runtime serves no scene {key} (it serves {', '.join(sorted(served))})",
            }
        spec = req.rollout_specs.add()
        spec.nr_rollouts = 1
        spec.scene.CopyFrom(info)  # the served scene as it is: its clip, USDZ UUID and policy start (AUTO or fixed)
        spec.session_uuids.append(session_uuid)
        spec.random_seed = seed
        ret = stub.simulate(req, timeout=timeout_s)
        if not ret.rollout_returns:
            return {"success": False, "error": "the runtime returned no rollout"}
        r = ret.rollout_returns[0]
        return {
            "success": bool(r.success),
            "error": r.error or None,
            "rollout_uuid": r.rollout_uuid,
            "aggregated": dict(r.aggregated_metrics),
            "timestep": [
                {
                    "name": m.name,
                    "timestamps_us": list(m.timestamps_us),
                    "values": list(m.values),
                    "valid": list(m.valid),
                    "time_aggregation": runtime_pb2.TimeAggregation.Name(m.time_aggregation),
                }
                for m in r.timestep_metrics
            ],
        }

    return simulate


def runtime_scenes(stub, wait_s: float) -> dict:
    """{scene key: SceneInfo} that the runtime serves, once it answers get_runtime_info (it starts after them)."""
    deadline = time.monotonic() + wait_s
    while True:
        try:
            info = stub.get_runtime_info(common_pb2.Empty(), timeout=30)
            return {info_key(s): s for s in info.scenes}
        except grpc.RpcError as e:
            if time.monotonic() >= deadline:
                print(f"FAIL: the AlpaSim runtime does not answer ({e.code().name})", file=sys.stderr)
                raise SystemExit(2) from None  # the exit code of the module doc
            time.sleep(10)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runtime", required=True)
    ap.add_argument("--bind", required=True)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--port", type=int, default=CORE.PORT)
    ap.add_argument("--reward-terms")
    ap.add_argument("--idle-minutes", type=float, default=30)
    ap.add_argument("--max-episodes", type=int, default=1000)
    ap.add_argument("--stop-at", type=float)
    ap.add_argument("--runtime-wait-s", type=float, default=1800)
    a = ap.parse_args(argv)
    scenes = json.loads(Path(a.scenes).read_text(encoding="utf-8"))
    terms = json.loads(Path(a.reward_terms).read_text(encoding="utf-8")) if a.reward_terms else None
    stub = runtime_pb2_grpc.RuntimeServiceStub(grpc.insecure_channel(a.runtime, options=OPTIONS))
    # The wait for the runtime ends at the billing guard's stop too: no API gets ready after it
    wait_s = a.runtime_wait_s if a.stop_at is None else min(a.runtime_wait_s, a.stop_at - time.time())
    known = runtime_scenes(stub, wait_s)
    if a.stop_at is not None and a.stop_at <= time.time():
        print("FAIL: the stop of the billing guard (--stop-at) came before the API was ready", file=sys.stderr)
        return 2
    wanted = [scene_key(s["scene"], s.get("start_us")) for s in scenes]
    missing = sorted(k for k in wanted if k not in known)
    if missing:
        print(f"FAIL: the AlpaSim runtime does not serve {missing} (it serves {sorted(known)})", file=sys.stderr)
        return 2
    env = CORE.Env(
        scenes, terms=terms, log=a.episodes, max_episodes=a.max_episodes, idle_s=a.idle_minutes * 60, stop_at=a.stop_at
    )
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8), options=OPTIONS)
    egodriver_pb2_grpc.add_EgodriverServiceServicer_to_server(Driver(env), server)
    port = server.add_insecure_port(f"{a.bind}:0")
    if not port:
        print(f"FAIL: cannot bind the EgodriverService on {a.bind}", file=sys.stderr)
        return 2
    left = (a.stop_at - time.time()) if a.stop_at else 6 * 3600
    env.simulate = simulator(stub, a.bind, port, max(60.0, left), known)
    server.start()
    httpd = CORE.serve_http(env, a.port)
    print(f"ready: driver {a.bind}:{port}, API 127.0.0.1:{a.port}, scenes {', '.join(sorted(env.scenes))}", flush=True)
    reason = CORE.run_until_stop(env, httpd)
    server.stop(grace=10).wait()
    print(f"stopped: {reason} episodes={env.ended}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
