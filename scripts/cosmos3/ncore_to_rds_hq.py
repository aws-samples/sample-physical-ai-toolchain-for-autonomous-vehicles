#!/usr/bin/env python3
"""ncore_to_rds_hq.py: PhysicalAI-AV NCore clip -> WSM control inputs (RDS-HQ times, poses) and review images.

Run it in the NCore venv (ncore_venv of scripts/ncore_clip.sh, with pillow). The maths is in wsm_scene.py. NCore
reading is in scripts/annotation/ncore_frames.py, projection and drawing in scripts/annotation/overlay.py, and the
timeline in scripts/transfer_ncore/ncore_plan.py. Deploy it in the same layout as scripts/. See
docs/design/cosmos3.md D6.

  ncore_to_rds_hq.py scene --meta <clip>/pai_<clip>.json --cameras cam,… --start S --out SCENE
      SCENE/scene.json (times, cameras, f-theta, object tracks), timeline.json (the same shape as ncore_to_mp4.py),
      rig_world.npy (the rig poses in the clip's world), vehicle_to_world.npy, camera_to_world/<camera>.npy (in the
      frame of frame 0)
  ncore_to_rds_hq.py align --scene SCENE --rig-trajectories <USDZ rig_trajectories.json> --max-m M --out map-alignment.json
      The transform that puts the map at frame 0, and its check (wsm_scene.anchor). On a stop, the exit code is 3,
      and map-alignment.json is still written.
  ncore_to_rds_hq.py review --meta … --scene SCENE --out REVIEW
      REVIEW/<camera>_{first,mid,last}.jpg: the SCENE boxes drawn with the SCENE poses on the recorded frames (to
      check the transform)
  ncore_to_rds_hq.py review-wsm --review REVIEW --controls <controls/wsm4>
      After the render: puts the same frame of the camera's WSM control video (extracted with ffmpeg) to the right
      of each REVIEW image
WARNING: data made from PhysicalAI-AV and the NuRec maps is confidential under the dataset terms. Keep it in the
artifacts bucket (runs/cosmos3/) and on the desktop only.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / "annotation", HERE.parent / "transfer_ncore"):
    sys.path.insert(0, str(d))
import ncore_plan  # noqa: E402
import overlay  # noqa: E402
import wsm_scene  # noqa: E402

log = logging.getLogger("ncore_to_rds_hq")
ALIGN_FAILED = 3
REVIEW_FRAMES = {"first": 0, "mid": wsm_scene.WSM_FRAMES // 2, "last": wsm_scene.WSM_FRAMES - 1}


def _clip(meta: Path):
    import ncore_frames

    return ncore_frames.Clip(meta)


def _pose(clip, src: str, dst: str, t: int) -> np.ndarray:
    T = clip.pose(src, dst, int(t))
    if T is None:
        raise SystemExit(f"no {src} -> {dst} pose at {t} us in the clip")
    return T


def _ftheta(params) -> dict:
    """The f-theta values of the NCore camera model (only those it has). The RDS-HQ form uses the forward polynomial."""
    poly = getattr(params, "angle_to_pixeldist_poly", None)
    if poly is None:
        raise SystemExit(f"{type(params).__name__}: not an f-theta camera (no angle_to_pixeldist_poly)")
    raw = {
        k: np.asarray(getattr(params, k)).reshape(-1).tolist()
        for k in ("principal_point", "resolution", "angle_to_pixeldist_poly", "pixeldist_to_angle_poly", "linear_cde")
        if getattr(params, k, None) is not None
    }
    if getattr(params, "max_angle", None) is not None:
        raw["max_angle"] = float(params.max_angle)
    packed = wsm_scene.pack_ftheta(
        raw["principal_point"], raw["resolution"], raw["angle_to_pixeldist_poly"], False, raw.get("linear_cde")
    )
    return {"ftheta_intrinsic": packed, "ncore": raw}


def _world_boxes(clip, inv_rig0: np.ndarray) -> dict[str, dict]:
    """The clip's ground-truth cuboids -> the observations of each track (time, box in the frame of frame 0)."""
    tracks: dict[str, dict] = {}
    skipped = 0
    for o in clip.ground_truth():
        try:
            d = o.transform("world", int(o.timestamp_us), clip.pose_graph).to_dict()
        except (KeyError, ValueError, AssertionError, IndexError):
            skipped += 1
            continue
        tr = tracks.setdefault(str(d.get("track_id")), {"label": str(d.get("class_id")), "t": [], "boxes": []})
        tr["t"].append(int(o.timestamp_us))
        tr["boxes"].append(overlay.transform_box(overlay.box_of_observation(d), inv_rig0))
    if skipped:
        log.warning("%d cuboid observation(s) without a world pose skipped", skipped)
    return tracks


def cmd_scene(a) -> int:
    clip = _clip(a.meta)
    cams = [c for c in a.cameras.split(",") if c]
    missing = [c for c in cams if c not in clip.camera_ids]
    if not cams or missing:
        raise SystemExit(f"cameras {missing or cams} not in the clip (have: {', '.join(clip.camera_ids)})")
    ref = wsm_scene.REF_CAMERA if wsm_scene.REF_CAMERA in cams else cams[0]
    plan = ncore_plan.plan_timeline(
        {c: [int(t) for t in clip.camera(c).timestamps] for c in cams},
        ref,
        wsm_scene.FPS,
        a.start,
        wsm_scene.POSES / wsm_scene.FPS,
        wsm_scene.POSES,
    )
    times = plan["times_us"]
    frames = times[: wsm_scene.WSM_FRAMES]
    rig_world = np.stack([_pose(clip, "rig", "world", t) for t in times])
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "camera_to_world").mkdir(exist_ok=True)
    np.save(a.out / "rig_world.npy", rig_world)
    np.save(a.out / "vehicle_to_world.npy", wsm_scene.relative_to_first(rig_world))
    cameras = {}
    for c in cams:
        cam = clip.camera(c)
        idx = plan["cameras"][c][: wsm_scene.WSM_FRAMES]
        cam_world = np.stack([_pose(clip, c, "world", int(cam.timestamps[j])) for j in idx])
        np.save(a.out / "camera_to_world" / f"{c}.npy", wsm_scene.camera_to_frame0(rig_world[0], cam_world))
        cameras[c] = {"resolution": cam.resolution, "frames": idx, **_ftheta(cam.sensor.model_parameters)}
    tracks = _world_boxes(clip, np.linalg.inv(rig_world[0]))
    objects = []
    for tid, tr in sorted(tracks.items()):
        cls = wsm_scene.rds_class(tr["label"])
        rec = wsm_scene.interpolate_track(tr["t"], tr["boxes"], frames) if cls else []
        if rec:
            objects.append(
                {
                    "track_id": tid,
                    "label": tr["label"],
                    "rds_class": cls,
                    "frames": [i for i, _ in rec],
                    "boxes": [b for _, b in rec],
                }
            )
    # The WSM range map needs the LiDAR mount. The ring model is the renderer's default (docs/design/cosmos3.md).
    lidar_to_rig = clip.pose(clip.lidar_id, "rig", int(times[0])) if clip.lidar_id else None
    scene = {
        "clip": clip.sequence_id,
        "fps": wsm_scene.FPS,
        "start_s": a.start,
        "ref_camera": ref,
        "times_us": times,
        "frames": wsm_scene.WSM_FRAMES,
        "lidar_sweep_frames": [
            [k * wsm_scene.LIDAR_EVERY, (k + 1) * wsm_scene.LIDAR_EVERY] for k in range(wsm_scene.LIDAR_SWEEPS)
        ],
        "cameras": cameras,
        "objects": objects,
        "classes": wsm_scene.class_summary([tr["label"] for tr in tracks.values()]),
        "lidar": None
        if lidar_to_rig is None
        else {"id": clip.lidar_id, "lidar_to_vehicle": np.asarray(lidar_to_rig).tolist()},
    }
    (a.out / "scene.json").write_text(json.dumps(scene))
    (a.out / "timeline.json").write_text(
        json.dumps(
            {
                "fps": wsm_scene.FPS,
                "start_s": a.start,
                "ref_camera": ref,
                "times_us": frames,
                "cameras": {c: v["frames"] for c, v in cameras.items()},
            }
        )
    )
    print(json.dumps({"frames": len(frames), "cameras": len(cams), "objects": len(objects), **scene["classes"]}))
    return 0


def cmd_align(a) -> int:
    scene = json.loads((a.scene / "scene.json").read_text())
    rig = json.loads(a.rig_trajectories.read_text())
    trajs = rig.get("rig_trajectories") or []
    try:
        if len(trajs) != 1:
            raise wsm_scene.AlignError(f"the USDZ has {len(trajs)} rig trajectories, expected one")
        report = wsm_scene.anchor(
            scene["times_us"],
            np.load(a.scene / "rig_world.npy"),
            trajs[0].get("T_rig_world_timestamps_us") or [],
            np.asarray(trajs[0].get("T_rig_worlds") or [], dtype=np.float64),
            a.max_m,
        )
        rc = 0
    except wsm_scene.AlignError as e:
        report, rc = {**e.report, "error": str(e)}, ALIGN_FAILED
        print(f"map alignment: {e}", file=sys.stderr)
    a.out.write_text(json.dumps({"ok": rc == 0, **report}, indent=1))
    return rc


def cmd_review(a) -> int:
    from PIL import Image

    clip = _clip(a.meta)
    scene = json.loads((a.scene / "scene.json").read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    for c, info in scene["cameras"].items():
        cam = clip.camera(c)
        c2w = np.load(a.scene / "camera_to_world" / f"{c}.npy")
        for name, i in REVIEW_FRAMES.items():
            boxes = [
                {
                    "source": "rds-hq",
                    "label": o["rds_class"],
                    "track_id": o["track_id"],
                    "score": None,
                    "box": o["boxes"][o["frames"].index(i)],
                }
                for o in scene["objects"]
                if i in o["frames"]
            ]
            b2d = overlay.project_boxes(boxes, np.linalg.inv(c2w[i]), cam.project, cam.resolution)
            data, _fmt = cam.encoded_image(info["frames"][i])
            img = overlay.draw_boxes(Image.open(io.BytesIO(data)).convert("RGB"), b2d)
            img.save(a.out / f"{c}_{name}.jpg", quality=90)
    return 0


def cmd_review_wsm(a) -> int:
    from PIL import Image

    for video in sorted(a.controls.glob("*.mp4")):
        for name, i in REVIEW_FRAMES.items():
            jpg = a.review / f"{video.stem}_{name}.jpg"
            png = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    # Files and the MP4 demuxer only: the offline runtime wrote this video
                    "-protocol_whitelist",
                    "file",
                    "-f",
                    "mov,mp4,m4a,3gp,3g2,mj2",
                    "-i",
                    str(video),
                    "-vf",
                    f"select=eq(n\\,{i})",
                    "-frames:v",
                    "1",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "png",
                    "-",
                ],
                check=True,
                capture_output=True,
                timeout=300,
            ).stdout
            rec = Image.open(jpg).convert("RGB")
            wsm = Image.open(io.BytesIO(png)).convert("RGB")
            wsm = wsm.resize((round(wsm.width * rec.height / wsm.height), rec.height))
            pair = Image.new("RGB", (rec.width + wsm.width, rec.height))
            pair.paste(rec, (0, 0))
            pair.paste(wsm, (rec.width, 0))
            pair.save(jpg, quality=90)
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("scene")
    p.add_argument("--meta", required=True, type=Path)
    p.add_argument("--cameras", required=True)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--out", required=True, type=Path)
    p = sp.add_parser("align")
    p.add_argument("--scene", required=True, type=Path)
    p.add_argument("--rig-trajectories", required=True, type=Path)
    p.add_argument("--max-m", type=float, default=wsm_scene.MAP_ALIGN_MAX_M)
    p.add_argument("--out", required=True, type=Path)
    p = sp.add_parser("review")
    p.add_argument("--meta", required=True, type=Path)
    p.add_argument("--scene", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p = sp.add_parser("review-wsm")
    p.add_argument("--review", required=True, type=Path)
    p.add_argument("--controls", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "scene" and not 0 <= a.start <= wsm_scene.MAX_START_S:
        ap.error(f"--start must be 0-{wsm_scene.MAX_START_S}")
    try:
        return {"scene": cmd_scene, "align": cmd_align, "review": cmd_review, "review-wsm": cmd_review_wsm}[a.cmd](a)
    except ncore_plan.PlanError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
