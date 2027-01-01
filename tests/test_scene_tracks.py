"""scripts/scene_tracks.py and `pai runs tracks`: the cuboid tracks that one camera of a NuRec scene sees, and the
source of a finished nurec run for a harvest only (NUREC_RUN)."""

import io
import json
import math
import zipfile

import pytest
from click.testing import CliRunner

from aws_fakes import FakeAws, run_key, ulid_run
from helpers import ROOT, load_module
from pipeline_cli import cli
from pipeline_cli.core import aws as core_aws

ST = load_module("scene_tracks", ROOT / "scripts/scene_tracks.py")
CAM = "camera_front_wide_120fov"
TS = [i * 100_000 for i in range(101)]  # 10 s of rig poses
# 1.5 m ahead of the rig origin, 1.6 m up, looking forward: OpenCV axes in FLU
T_CAM = [[0, 0, 1, 1.5], [-1, 0, 0, 0], [0, -1, 0, 1.6], [0, 0, 0, 1]]
PINHOLE = {
    "type": "opencv-pinhole",
    "parameters": {"resolution": [1920, 1080], "principal_point": [960, 540], "focal_length": [1000, 1000]},
}


def _usdz() -> bytes:
    """The rig drives at 1 m/s. a1 is a parked car 20 m ahead, b2 a car behind, c3 a truck ahead on the left at
    2 m/s."""
    rig = {
        "rig_trajectories": [
            {
                "T_rig_world_timestamps_us": TS,
                "T_rig_worlds": [[[1, 0, 0, t / 1e6], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]] for t in TS],
                "cameras_frame_timestamps_us": {f"{CAM}@seq": [[t, t + 1000] for t in TS]},
            }
        ],
        "camera_calibrations": {
            f"{CAM}@seq": {"logical_sensor_name": CAM, "camera_model": PINHOLE, "T_sensor_rig": T_CAM}
        },
    }
    tracks = {
        "seq": {
            "tracks_data": {
                "tracks_id": ["a1", "b2", "c3"],
                "tracks_label_class": ["automobile", "automobile", "heavy_truck"],
                "tracks_flags": ["", "", ""],
                "tracks_timestamps_us": [TS, TS, TS],
                "tracks_poses": [
                    [[20, 0, 0.8, 0, 0, 0, 1]] * len(TS),
                    [[-10, 0, 0.8, 0, 0, 0, 1]] * len(TS),
                    [[6 + 2 * t / 1e6, 6, 1.5, 0, 0, 0, 1] for t in TS],
                ],
            },
            "cuboidtracks_data": {"cuboids_dims": [[4.5, 1.9, 1.6], [4.5, 1.9, 1.6], [10, 2.5, 3.5]]},
        }
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        z.writestr("default.usda", "#usda 1.0\n")
        z.writestr("rig_trajectories.json", json.dumps(rig))
        z.writestr("seq/sequence_tracks.json", json.dumps(tracks))
    return buf.getvalue()


def test_a_camera_sees_the_tracks_ahead_with_the_fit_of_their_box():
    sc = ST.scene(*ST.read_usdz(io.BytesIO(_usdz())))
    now = ST.in_view(sc, CAM, 0)
    assert [r["id"] for r in now["rows"]] == ["c3", "a1"]  # b2 is behind the camera
    a1 = now["rows"][1]
    # its crop is 0.56% of the frame, above Asset Harvester's 0.2%
    assert (a1["distance_m"], a1["bearing_deg"], a1["fit"], a1["moving"]) == (18.5, 0.0, "whole", False)
    assert 0.5 < a1["image_pct"] < 0.6
    assert now["rows"][0]["fit"] == "cut"  # the near end of the truck is outside the frame
    # every 0.5 s: the largest view of the parked car is the last, closest one
    best = {r["id"]: r for r in ST.best_views(sc, CAM)["rows"]}
    assert best["a1"]["at_s"] == 9.5 and best["a1"]["distance_m"] == 9.0 and "b2" not in best
    with pytest.raises(ST.SceneError, match="outside the scene"):
        ST.in_view(sc, CAM, 11)
    with pytest.raises(ST.SceneError, match=f"it has {CAM}"):
        ST.in_view(sc, "camera_rear_left_70fov", 0)


def test_an_ftheta_camera_projects_by_its_polynomial_either_way():
    """An equidistant lens (rho = 800 theta), given forward or only backward."""
    for poly in ({"angle_to_pixeldist_poly": [0, 800]}, {"pixeldist_to_angle_poly": [0, 1 / 800]}):
        cam = ST.camera_model(
            {
                "camera_model": {
                    "type": "ftheta",
                    "parameters": {"resolution": [1920, 1280], "principal_point": [960, 640], **poly},
                },
                "T_sensor_rig": T_CAM,
            }
        )
        assert ST.project(cam, [0, 0, 5]) == pytest.approx((960, 640))
        u, v = ST.project(cam, [math.tan(math.radians(30)), 0, 1])
        assert (u, v) == pytest.approx((960 + 800 * math.pi / 6, 640), abs=0.5)


def _nurec_run(**over) -> dict:
    return {
        "stage": "nurec",
        "status": "SUCCEEDED",
        "inputs": [{"name": "clip:" + "1" * 8 + "-2222-3333-4444-" + "5" * 12, "uri": "hf://x", "revision": "a" * 40}],
        "outputs": [{"name": "usdz", "uri": "s3://gpu-bucket/runs/x/output/n/artifacts/last.usdz", "sha256": "b" * 64}],
        **over,
    }


def test_the_source_of_a_finished_run_is_its_input_and_its_pinned_scene():
    assert ST.source(_nurec_run()) == {
        "CLIP_ID": "11111111-2222-3333-4444-555555555555",
        "HF_DATASET_REV": "a" * 40,
        "USDZ_S3": "s3://gpu-bucket/runs/x/output/n/artifacts/last.usdz",
        "USDZ_SHA256": "b" * 64,
    }
    al = ulid_run(3)
    own = _nurec_run(
        inputs=[
            {"name": "dataset", "uri": "s3://gpu-bucket/datasets/seq/"},
            {"name": "tracks", "uri": f"s3://gpu-bucket/{run_key('autolabel', al, 'cuboids.json')}"},
        ]
    )
    assert {k: v for k, v in ST.source(own).items() if not k.startswith("USDZ")} == {
        "DATASET_S3": "s3://gpu-bucket/datasets/seq/",
        "AUTOLABEL_RUN": al,
    }
    for bad, why in (
        ({"status": "FAILED"}, "only a SUCCEEDED nurec run"),
        ({"outputs": []}, "no scene"),
        ({"outputs": [{"name": "usdz", "uri": "s3://gpu-bucket/runs/x/last.usdz"}]}, "with its sha256"),
        ({"inputs": []}, "neither one PhysicalAI-AV clip nor one NCore sequence"),
        ({"stage": "alpasim"}, "not the run.json of a nurec run"),
    ):
        with pytest.raises(ST.SceneError, match=why):
            ST.source(_nurec_run(**bad))


def test_runs_tracks_reads_a_render_runs_scene_from_its_first_video_frame(cli_calls, monkeypatch):
    """Time 0 is the first frame of the render's video, 2 s into the scene here."""
    nr, rr = ulid_run(1), ulid_run(2)
    scene = run_key("nurec", nr, "output/n/artifacts/last.usdz")
    fake = FakeAws(
        gpu={
            scene: _usdz(),
            run_key("nurec-render", rr, "run.json"): json.dumps(
                {
                    "inputs": [{"name": "scene", "uri": f"s3://gpu-bucket/{scene}"}],
                    "parents": [{"stage": "nurec", "run_id": nr, "run_uri": "s3://gpu-bucket/x/"}],
                }
            ).encode(),
            run_key("nurec-render", rr, "timestamps.json"): json.dumps(
                {CAM: {"frames": 81, "renderer_timestamps": {"0": TS[20:]}}}
            ).encode(),
        }
    )
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: fake)
    monkeypatch.setenv("REGION", "us-east-2")
    r = CliRunner().invoke(cli.root, ["runs", "tracks", f"nurec-render/{rr}", "--camera", CAM, "--at", "0", "--json"])
    assert r.exit_code == 0, r.output
    doc = json.loads(r.stdout)
    assert doc["nurec_run"] == nr and doc["time_us"] == 2_000_000
    assert {x["id"]: x["distance_m"] for x in doc["rows"]}["a1"] == 16.5
    r = CliRunner().invoke(cli.root, ["runs", "tracks", f"nurec-render/{rr}", "--camera", CAM, "--at", "0"])
    assert r.exit_code == 0, r.output
    assert "time 0: the first frame of the render's video" in r.stderr
    assert f"pai launch nurec --harvest --nurec-run {nr} --harvest-tracks a1" in r.stderr
    r = CliRunner().invoke(cli.root, ["runs", "tracks", f"alpasim/{rr}"])
    assert r.exit_code == 1 and "give a nurec or nurec-render run" in r.stderr
