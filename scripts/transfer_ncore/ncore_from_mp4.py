#!/usr/bin/env python3
"""ncore_from_mp4.py — Cosmos output mp4 -> NCore sequence (the reverse of ncore_to_mp4.py; NCORE_OUT=1)

It writes a one-camera sequence with scripts/ncore_write.py write_sequence. The sequence replaces the source frames
that ncore_to_mp4.py chose by time (the camera frame indices of timeline.json) with the frames at the same positions
of the Transfer output:
  - The world does not change: rig -> world is the source poses cut in time (from the first to the last pose that
    covers the frame exposures), and world -> world_global is copied if the source has it. A map (xodr in world
    coordinates), occupancy grid or labels made from the source sequence still match. AlpaSim START_OFFSET_US counts
    from the first rig pose of this sequence (the window in checks.json).
  - The static extrinsics and intrinsics of the camera (the source camera model) and the ego mask do not change.
  - Frame = the Transfer output without the pad of ncore_to_mp4.py (scale + pad), as JPEG at the source resolution
    (the source intrinsics still match). The exposure times (start / end) are those of the source frame at the same
    position of the timeline.
  - The frame rate: Cosmos runs on a fixed timeline (ncore_plan.SV_FPS), and each slot holds the recorded
    frame whose exposure end is nearest its time. A camera slower than the timeline, or one with a gap, gives one
    recorded frame to two or more slots. NCore tells frames apart by their exposure times, so each recorded frame is
    written once, from the slot nearest its exposure end, and the generated frames of the other slots are dropped.
    checks.json frame_rate says so (the timeline's and the camera's rate, the slots, the frames written and each
    dropped slot). No frame is interpolated, and no time is made up: every written frame keeps the exposure times of
    its recorded frame, so the poses, a map and the other sensors stay as they are.
  - If the frame count differs from timeline.json, or the frames go back in time, it refuses. No LiDAR.
  - Sequence meta: the source (NCORE_S3, sequence ID, camera), the Transfer run, the preset and the sha256 of the mp4.

  <python of the NCore venv> ncore_from_mp4.py convert --ncore-dir D --timeline T --camera C --mp4 M --summary S \
      --preset P --stem STEM --transfer-run R --ncore-s3 URI --out-dir OUT
      -> OUT/<seq>.json, <seq>.ncore4.zarr.itar, <seq>.ncore4-<camera>.zarr.itar, and last OUT/checks.json (PASS / FAIL)
  python3 -I ncore_from_mp4.py fail --checks F --reason R      set checks.json to FAIL (upload failure, timeout)
  python3 -I ncore_from_mp4.py sync-plan --checks F --transfer-run R --preset P --stem S --gpu-bucket G
      for data sync-ncore transfer/<run> (bin/recording.sh): the files to copy and the launch nurec variables (PASS only)
Exit codes: 0 = PASS / 1 = FAIL (the reason is in checks.json or stderr) / 2 = invalid arguments (nothing is written)
Dependencies: sync-plan and fail use only the standard library. convert needs nvidia-ncore (with numpy and Pillow) and
ffmpeg / ffprobe.
⚠️ It never makes a sequence derived from PhysicalAI-AV (run_transfer.sh calls it only with NCORE_S3; CLIP_ID outputs
stay in runs/).
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
# Also with python3 -I, import ncore_plan.py from the same directory (on the instance, ncore_write.py is there too).
# In the repository, ncore_write.py is in scripts/.
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if os.path.dirname(HERE) not in sys.path:
    sys.path.append(os.path.dirname(HERE))
import ncore_plan  # noqa: E402  (standard library only)

CHECKS_SCHEMA = "pai-auto/transfer-ncore-checks"
JPEG_QUALITY = 93  # as in containers/recording/ncore_convert.py
# Max difference between the aspect ratio of the Transfer output and the input canvas (Transfer scales the whole
# frame; 1280×704 of 720p is 2.3 %)
ASPECT_TOLERANCE = 0.03
# Name rules: the sequence ID is a datasets/ncore/<name>/ and NuRec name ([A-Za-z0-9_-]: bin/run-gpu.sh
# check_ncore_names), the Transfer run ID is stages.py RUN_ID_RE, the preset is transfer_spec.py, and the stem is
# ncore_plan.clip_id + "_<preset>".
SEQ_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,199}")
RUN_RE = re.compile(r"[A-Za-z0-9_-]{1,80}")
PRESET_RE = re.compile(r"[a-z0-9_]{1,64}")
STEM_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,199}")
BUCKET_RE = re.compile(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]")


class Refused(Exception):
    """A reason not to write the sequence (the reasons of checks.json; args are the reasons)."""


# --- Pure parts (no NCore) -------------------------------------------------------------------------------------
def _rescale(a: int, b: int, c: int) -> int:
    """av_rescale of FFmpeg (a × b / c, rounded to nearest)."""
    return (a * b + c // 2) // c


def content_box(src: tuple[int, int], canvas: tuple[int, int]) -> tuple[int, int, int, int]:
    """The box (x, y, w, h) where the ffmpeg of ncore_to_mp4.py puts the source image (src = width, height).

    The filter is scale=W:H:force_original_aspect_ratio=decrease,pad=W:H:(ow-iw)/2:(oh-ih)/2, with the rounding of
    FFmpeg.
    """
    (sw, sh), (cw, ch) = src, canvas
    if min(sw, sh, cw, ch) <= 0:
        raise Refused(f"size:{sw}x{sh} in {cw}x{ch}")
    w, h = min(_rescale(ch, sw, sh), cw), min(_rescale(cw, sh, sw), ch)
    return (cw - w) // 2, (ch - h) // 2, w, h


def crop_box(src: tuple[int, int], canvas: tuple[int, int], out: tuple[int, int]) -> tuple[int, int, int, int]:
    """The box (x0, y0, x1, y1) of the source image in the Transfer output (out = width, height).

    If the output size differs from the input canvas, the box scales by the same ratio. An output whose aspect ratio
    differs by more than ASPECT_TOLERANCE (cropped, another shape) is refused.
    """
    (cw, ch), (ow, oh) = canvas, out
    if min(cw, ch, ow, oh) <= 0 or abs((ow / oh) / (cw / ch) - 1) > ASPECT_TOLERANCE:
        raise Refused(f"mp4_size:{ow}x{oh} is not a scaled copy of the {cw}x{ch} input")
    x, y, w, h = content_box(src, canvas)
    sx, sy = ow / cw, oh / ch
    return round(x * sx), round(y * sy), round((x + w) * sx), round((y + h) * sy)


def frame_indices(timeline: dict, camera: str) -> list[int]:
    """timeline.json -> the source frame indices of the camera (in timeline order).

    They must not go back in time. A repeat (the same recorded frame in consecutive slots: a camera slower than the
    timeline, or a gap) is kept here; keep_slots() chooses the one slot that is written.
    """
    idx, times = (timeline.get("cameras") or {}).get(camera), timeline.get("times_us")
    if not isinstance(idx, list) or not idx or not isinstance(times, list) or len(idx) != len(times):
        raise Refused(f"timeline:{camera} has no frame list of the timeline's length")
    if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in idx):
        raise Refused(f"timeline:{camera} frame numbers")
    for k in range(1, len(idx)):
        if idx[k] < idx[k - 1]:
            raise Refused(f"timeline:{camera} slot {k} goes back to source frame {idx[k]} (after {idx[k - 1]})")
    return idx


def keep_slots(slot_us: list[int], idx: list[int], ends_us: list[int]) -> tuple[list[int], list[int]]:
    """(kept, dropped) slot positions: of the consecutive slots that hold the same recorded frame, the one whose time is
    nearest that frame's exposure end is kept (the first of a tie); the other slots are dropped. slot_us: the
    timeline's times_us; idx: frame_indices(); ends_us: the exposure end of each recorded frame (the time that
    ncore_plan.plan_timeline matched)."""
    if len(slot_us) != len(idx):
        raise Refused(f"timeline:{len(slot_us)} times for {len(idx)} frames")
    kept, dropped, k = [], [], 0
    while k < len(idx):
        j = k
        while j + 1 < len(idx) and idx[j + 1] == idx[k]:
            j += 1
        best = min(range(k, j + 1), key=lambda n: (abs(slot_us[n] - ends_us[idx[k]]), n))
        kept.append(best)
        dropped.extend(n for n in range(k, j + 1) if n != best)
        k = j + 1
    return kept, dropped


def frame_rate(timeline: dict, kept: list[int], dropped: list[int], times: list[tuple[int, int]]) -> dict:
    """checks.json frame_rate: the timeline's rate, the camera's rate over the written frames, the slots, the frames
    written and the dropped slots (the first 1000)."""
    span = (times[-1][1] - times[0][1]) / 1e6 if len(times) > 1 else 0
    return {
        "timeline_fps": timeline.get("fps"),
        "camera_fps": round((len(times) - 1) / span, 2) if span > 0 else None,
        "slots": len(kept) + len(dropped),
        "written": len(kept),
        "dropped": len(dropped),
        "dropped_slots": dropped[:1000],
        "rule": "each recorded frame once, from the slot nearest its exposure end; the other slots' generated "
        "frames are dropped; no interpolation, no made-up time",
    }


def check_frame_count(mp4_frames: int, timeline_frames: int) -> None:
    """The frame count of the Transfer output must equal that of the timeline (else refuse; no dropping, no
    interpolation)."""
    if mp4_frames != timeline_frames:
        raise Refused(f"frame_count:the mp4 has {mp4_frames} frames, timeline.json {timeline_frames}")


def frame_times(indices: list[int], source_us: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Source frame indices of the timeline -> their exposures (start_us, end_us) (rows of frames_timestamps_us)."""
    if any(i >= len(source_us) for i in indices):
        raise Refused(f"timeline:frame numbers past the source camera's {len(source_us)} frames")
    return [(int(source_us[i][0]), int(source_us[i][1])) for i in indices]


def pose_window(pose_us: list[int], first_us: int, last_us: int) -> tuple[int, int]:
    """The rig pose indices [i0, i1] that cover the frame exposures [first_us, last_us].

    From the last pose at or before first_us to the first pose at or after last_us (the interval of an NCore sequence =
    its first and last pose, and the frames must be inside it).
    """
    i0, i1 = bisect.bisect_right(pose_us, first_us) - 1, bisect.bisect_left(pose_us, last_us)
    if i0 < 0 or i1 >= len(pose_us) or i1 <= i0:
        raise Refused(f"poses:the source's rig poses do not cover the frames {first_us}..{last_us} us")
    return i0, i1


def out_sequence_id(source_id: str, preset: str) -> str:
    """Output sequence ID = <source sequence ID>-<preset> (characters outside [A-Za-z0-9_-] -> _).

    It is the <name> of datasets/ncore/<name>/.
    """
    base = re.sub(r"[^A-Za-z0-9_-]+", "_", source_id).strip("_-")[:120] or "ncore"
    return f"{base}-{preset}"


def sequence_files(seq: str, camera: str) -> list[str]:
    """The files of a one-camera sequence of write_sequence (the layout of scripts/ncore_write.py)."""
    return [f"{seq}.json", f"{seq}.ncore4.zarr.itar", f"{seq}.ncore4-{camera}.zarr.itar"]


def sample_errors(summary: dict, preset: str, stem: str) -> list[str]:
    """Did the sample in summary.json (transfer_spec.py summary) pass the output checks, and is it in outputs/?

    The checks: guardrail evidence, generation and upload, and no quality gate reject (a rejected video is in
    rejected/). Empty = the conversion can go on.
    """
    mine = [
        s
        for s in summary.get("samples") or []
        if isinstance(s, dict) and s.get("preset") == preset and f"{s.get('clip_id')}_{preset}" == stem
    ]
    if len(mine) != 1:
        return [f"summary:{len(mine)} samples for {preset}/{stem}"]
    s = mine[0]
    if s.get("guardrail") != "passed":
        return [f"guardrail:{s.get('guardrail')}"]
    if s.get("ok") is not True:
        return [f"transfer:{s.get('error') or 'not ok'}"]
    if s.get("verdict") == "reject" or not str(s.get("output", "")).endswith(f"/outputs/{preset}/{stem}.mp4"):
        return ["quality_gate:reject"]
    return []


def base_doc(transfer_run: str, preset: str, stem: str, camera: str, ncore_s3: str) -> dict:
    return {
        "schema": CHECKS_SCHEMA,
        "schema_version": 1,
        "verdict": "FAIL",
        "reasons": [],
        "transfer_run": transfer_run,
        "preset": preset,
        "stem": stem,
        "camera": camera,
        "source": {"ncore_s3": ncore_s3, "sequence_id": None},
        "sequence_id": None,
        "files": [],
        "nurec": {"CAMERAS": camera, "LIDAR": "none"},
    }


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- NCore and ffmpeg (convert only) ---------------------------------------------------------------------------
def read_source(ncore_dir: Path, camera: str) -> dict:
    """One camera and the rig trajectory of the source sequence (the *.zarr.itar of ncore_to_mp4.py load_ncore_clip)."""
    import numpy as np
    from ncore.data.v4 import PosesComponent, SequenceComponentGroupsReader, SequenceLoaderV4

    stores = sorted(Path(ncore_dir).glob("*.zarr.itar"))
    if not stores:
        raise Refused("source:no .zarr.itar")
    reader = SequenceComponentGroupsReader(stores)
    loader = SequenceLoaderV4(reader)
    if camera not in loader.camera_ids:
        raise Refused(f"camera:{camera} is not in the source (has {', '.join(loader.camera_ids)})")
    cam = loader.get_camera_sensor(camera)
    poses = reader.open_component_readers(PosesComponent.Reader)["default"]
    try:
        T_rig_world, rig_us = poses.get_dynamic_pose("rig", "world")
    except KeyError:
        raise Refused("poses:the source has no rig -> world trajectory") from None
    try:
        T_camera_rig = poses.get_static_pose(camera, "rig")
    except KeyError:
        try:
            T_camera_rig = np.linalg.inv(poses.get_static_pose("rig", camera))
        except KeyError:
            raise Refused(f"poses:no static pose between {camera} and rig") from None
    try:
        T_world_global = poses.get_static_pose("world", "world_global")
    except KeyError:
        T_world_global = None
    try:
        mask = cam.get_mask_images().get("ego")
    except KeyError:
        mask = None
    params = cam.model_parameters
    # Keep the source generic_meta_data (the ego box vehicle-bbox, project items): NuRec makes the box rig_bbox, and
    # AlpaSim refuses a scene without rig_bbox with INVALID_SCENE
    try:
        generic = dict(reader.get_sequence_meta().to_dict().get("generic_meta_data") or {})
    except Exception:  # noqa: BLE001  unreadable: not kept (the sequence is written; own_scene.sh stops AlpaSim)
        generic = {}
    return {
        "sequence_id": str(reader.sequence_id),
        "params": params,
        "generic_meta": generic,
        "resolution": tuple(int(v) for v in np.asarray(params.resolution).reshape(-1)[:2]),
        "frames_us": [(int(s), int(e)) for s, e in np.asarray(cam.frames_timestamps_us)],
        "rig_us": [int(t) for t in rig_us],
        "T_rig_world": np.asarray(T_rig_world),
        "T_camera_rig": T_camera_rig,
        "T_world_global": T_world_global,
        "mask": mask,
    }


def probe(mp4: Path) -> dict:
    """ffprobe: the video size and the count of decoded frames."""
    # list arguments (no shell); the only value is a path of this script
    r = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",  # nosec B603 B607
            "stream=width,height,nb_read_frames",
            "-of",
            "json",
            str(mp4),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    s = json.loads(r.stdout)["streams"][0]
    return {"width": int(s["width"]), "height": int(s["height"]), "frames": int(s["nb_read_frames"])}


def decode_frames(mp4: Path, width: int, height: int):
    """mp4 -> RGB (H, W, 3) uint8 frames, one at a time (not all frames in memory)."""
    import numpy as np

    size = width * height * 3
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(mp4),
                "-f",
                "rawvideo",  # nosec B603 B607
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            stdout=subprocess.PIPE,
            stderr=err,
        )
        try:
            while chunk := proc.stdout.read(size):
                if len(chunk) != size:
                    raise Refused("decode:a partial frame")
                yield np.frombuffer(chunk, np.uint8).reshape(height, width, 3)
        finally:
            proc.stdout.close()
            rc = proc.wait()
        if rc != 0:
            err.seek(0)
            raise RuntimeError(f"ffmpeg failed ({rc}): {err.read()[-2000:].decode(errors='replace')}")


def transfer_frames(
    frames,
    box: tuple[int, int, int, int],
    resolution: tuple[int, int],
    times: list[tuple[int, int]],
    quality: int = JPEG_QUALITY,
    kept: list[int] | None = None,
    slots: int | None = None,
):
    """Transfer output frames -> (JPEG, "jpeg", start_us, end_us) (the form of write_sequence), without the pad (box),
    at the source resolution. kept: the slot positions to write (keep_slots; default all), times: their exposures;
    slots: the timeline's frame count (default len(times)).

    If the count of decoded frames differs from the timeline, raise Refused (a partial sequence stays as a FAIL).
    """
    from PIL import Image

    kept = list(range(len(times))) if kept is None else kept
    slots = len(times) if slots is None else slots
    if len(kept) != len(times):
        raise Refused(f"frame_count:{len(kept)} slots to write, {len(times)} exposures")
    at = {k: i for i, k in enumerate(kept)}
    n = 0
    for n, rgb in enumerate(frames, 1):
        if n > slots:
            raise Refused(f"frame_count:the mp4 decodes to more than the timeline's {slots} frames")
        if n - 1 not in at:
            continue  # a slot that repeats a recorded frame (keep_slots)
        img = Image.fromarray(rgb).crop(box).resize(resolution, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=quality)
        yield buf.getvalue(), "jpeg", *times[at[n - 1]]
    if n != slots:
        raise Refused(f"frame_count:the mp4 decodes to {n} frames, timeline.json {slots}")


def read_back(out_dir: Path, seq: str, camera: str, frames: int, ends: tuple[int, int]) -> list[str]:
    """Read <seq>.json back with the SequenceLoaderV4 defaults: one camera only, its frame count, and rig and camera to
    world at both ends."""
    import numpy as np
    from ncore.data.v4 import SequenceComponentGroupsReader, SequenceLoaderV4

    try:
        loader = SequenceLoaderV4(SequenceComponentGroupsReader([Path(out_dir) / f"{seq}.json"]))
        if list(loader.camera_ids) != [camera] or list(loader.lidar_ids):
            return ["read_back:sensors"]
        if loader.get_camera_sensor(camera).frames_count != frames:
            return ["read_back:frames"]
        t = np.array(ends, np.uint64)
        return [
            f"read_back:pose:{n}"
            for n in ("rig", camera)
            if not np.isfinite(loader.pose_graph.evaluate_poses(n, "world", t)).all()
        ]
    except Exception as e:  # a sequence that cannot be opened or read is a FAIL (the output stays for analysis)
        return [f"read_back:{type(e).__name__}"]


def convert(
    ncore_dir: Path,
    timeline: dict,
    camera: str,
    mp4: Path,
    summary: dict,
    preset: str,
    stem: str,
    transfer_run: str,
    ncore_s3: str,
    out_dir: Path,
) -> dict:
    """Convert one sample -> the items of checks.json (except verdict). A reason not to write raises Refused."""
    idx = frame_indices(timeline, camera)
    refused = sample_errors(summary, preset, stem)
    if refused:
        raise Refused(*refused)
    info = probe(mp4)
    check_frame_count(info["frames"], len(idx))
    src = read_source(ncore_dir, camera)
    canvas = (int(timeline["width"]), int(timeline["height"]))
    box = crop_box(src["resolution"], canvas, (info["width"], info["height"]))
    kept, dropped = keep_slots(timeline["times_us"], idx, [e for _, e in src["frames_us"]])
    times = frame_times([idx[k] for k in kept], src["frames_us"])
    i0, i1 = pose_window(src["rig_us"], times[0][0], times[-1][1])
    seq = out_sequence_id(src["sequence_id"], preset)
    if not SEQ_RE.fullmatch(seq):
        raise Refused(f"sequence_id:{seq[:80]}")
    sha = _sha256(mp4)
    meta = {
        **src.get("generic_meta", {}),
        "source": {"ncore_s3": ncore_s3, "sequence_id": src["sequence_id"], "camera": camera},
        "transfer": {
            "run": transfer_run,
            "preset": preset,
            "stem": stem,
            "mp4_sha256": sha,
            "fps": timeline.get("fps"),
            "start_s": timeline.get("start_s"),
            "slots": len(idx),
            "frames": len(kept),
        },
    }
    from ncore_write import write_sequence

    written = write_sequence(
        out_dir,
        seq,
        src["rig_us"][i0 : i1 + 1],
        src["T_rig_world"][i0 : i1 + 1],
        {camera: src["T_camera_rig"]},
        {
            camera: (
                src["params"],
                transfer_frames(
                    decode_frames(mp4, info["width"], info["height"]),
                    box,
                    src["resolution"],
                    times,
                    kept=kept,
                    slots=len(idx),
                ),
            )
        },
        {},
        {camera: src["mask"]},
        meta,
        T_world_global=src["T_world_global"],
    )
    n = written["counts"][camera]
    if n["written"] != len(kept) or n["outside"]:
        raise Refused(f"frames_written:{n['written']} of {len(kept)}")
    files = sequence_files(seq, camera)
    if sorted([files[0], *(Path(p).name for p in written["paths"])]) != sorted(files):
        raise Refused("stores:" + ",".join(sorted(Path(p).name for p in written["paths"]))[:200])
    ends = (src["rig_us"][i0], src["rig_us"][i1])
    reasons = read_back(out_dir, seq, camera, len(kept), ends)
    if reasons:
        raise Refused(*reasons)
    return {
        "source": {"ncore_s3": ncore_s3, "sequence_id": src["sequence_id"]},
        "sequence_id": seq,
        "files": files,
        "frames": len(kept),
        "frame_rate": frame_rate(timeline, kept, dropped, times),
        "resolution": list(src["resolution"]),
        "crop": list(box),
        "mp4": {"sha256": sha, **info},
        "world_global": src["T_world_global"] is not None,
        "window": {
            "first_rig_pose_us": ends[0],
            "last_rig_pose_us": ends[1],
            "source_first_rig_pose_us": src["rig_us"][0],
            "shift_us": ends[0] - src["rig_us"][0],
            "first_frame_start_us": times[0][0],
            "last_frame_end_us": times[-1][1],
        },
    }


# --- Operator (data sync-ncore transfer/<run>) -----------------------------------------------------------------
def sync_files(doc: dict, transfer_run: str, preset: str, stem: str) -> tuple[list[str], list[str]]:
    """checks.json -> (files to copy, reasons to refuse).

    It requires PASS, a run, preset and stem that match the location, a sequence ID and camera that follow the rules,
    and exactly the 3 files of a one-camera sequence (sequence_files).
    """
    # A checks.json of another schema names its schema, not its verdict: run the Transfer again with --ncore-out
    if doc.get("schema") != CHECKS_SCHEMA:
        return [], [f"schema:{doc.get('schema')}"]
    if doc.get("verdict") != "PASS":
        return [], [f"verdict:{doc.get('verdict')}"]
    errors = []
    if not RUN_RE.fullmatch(transfer_run) or doc.get("transfer_run") != transfer_run:
        errors.append("transfer_run")
    if not PRESET_RE.fullmatch(preset) or doc.get("preset") != preset:
        errors.append("preset")
    if not STEM_RE.fullmatch(stem) or doc.get("stem") != stem:
        errors.append("stem")
    seq, camera = str(doc.get("sequence_id")), str(doc.get("camera"))
    if not SEQ_RE.fullmatch(seq) or not seq.endswith(f"-{preset}"):
        return [], errors + ["sequence_id"]
    if not ncore_plan.CAMERA_RE.fullmatch(camera):
        return [], errors + ["camera"]
    files = sequence_files(seq, camera)
    if not isinstance(doc.get("files"), list) or sorted(map(str, doc["files"])) != sorted(files):
        errors.append("files")
    w = doc.get("window") or {}
    if any(isinstance(w.get(k), bool) or not isinstance(w.get(k), int) for k in ("first_rig_pose_us", "shift_us")):
        errors.append("window")
    return ([] if errors else files), errors


def sync_plan(checks: str, transfer_run: str, preset: str, stem: str, gpu_bucket: str) -> int:
    try:
        doc = json.loads(Path(checks).read_text())
    except (OSError, ValueError):
        doc = None
    doc = doc if isinstance(doc, dict) else {}
    files, errors = sync_files(doc, transfer_run, preset, stem)
    if not BUCKET_RE.fullmatch(gpu_bucket):
        errors.append("gpu_bucket")
    if errors:
        for e in errors:
            print(f"refused: {e}", file=sys.stderr)
        return 1
    for f in files:
        print(f"copy {f}")
    print(f"DATASET_S3=s3://{gpu_bucket}/datasets/ncore/{doc['sequence_id']}/{transfer_run}/")
    print(f"CAMERAS={doc['camera']}")
    print("LIDAR=none")
    print(f"FIRST_RIG_POSE_US={doc['window']['first_rig_pose_us']}")
    print(f"SHIFT_US={doc['window']['shift_us']}")
    return 0


def frame_rate_line(checks: str, short: bool = False) -> str:
    """The runners' line on the frame rate of a written sequence (checks.json frame_rate), "" without one: the
    timeline's and the camera's rate, the generated frames written and dropped. --short: for run.json."""
    try:
        f = json.loads(Path(checks).read_text()).get("frame_rate") or {}
    except (OSError, ValueError):
        return ""
    if not f:
        return ""
    tl, cam, w, n, d = (f.get(k) for k in ("timeline_fps", "camera_fps", "written", "slots", "dropped"))
    if short:
        return f"timeline {tl} fps, camera {cam} fps: {w} of {n} generated frames written, {d} dropped"
    dropped = (
        f"{d} dropped: they repeat a recorded frame (the camera is slower than the timeline, or has a gap)"
        if d
        else "none dropped"
    )
    return (
        f"frame rate: Cosmos runs at {tl} fps and the camera at {cam} fps; the sequence has one generated "
        f"frame for each recorded frame, at its exposure times: {w} of {n} generated frames written, {dropped} "
        "(checks.json frame_rate)"
    )


def mark_fail(path: str, reason: str) -> None:
    """Set checks.json to FAIL (create it if it is missing or unreadable), after a failed upload or a timeout."""
    try:
        doc = json.loads(Path(path).read_text())
        doc = doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        doc = {}
    doc = {"schema": CHECKS_SCHEMA, "schema_version": 1, "reasons": [], **doc, "verdict": "FAIL"}
    doc["reasons"] = [*(doc["reasons"] if isinstance(doc["reasons"], list) else []), reason]
    Path(path).write_text(json.dumps(doc, indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    for k in (
        "--ncore-dir",
        "--timeline",
        "--camera",
        "--mp4",
        "--summary",
        "--preset",
        "--stem",
        "--transfer-run",
        "--ncore-s3",
        "--out-dir",
    ):
        c.add_argument(k, required=True)
    f = sub.add_parser("fail")
    f.add_argument("--checks", required=True)
    f.add_argument("--reason", required=True)
    p = sub.add_parser("sync-plan")
    for k in ("--checks", "--transfer-run", "--preset", "--stem", "--gpu-bucket"):
        p.add_argument(k, required=True)
    r = sub.add_parser("frame-rate")
    r.add_argument("--checks", required=True)
    r.add_argument("--short", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "frame-rate":
        line = frame_rate_line(a.checks, a.short)
        if line:
            print(line)
        return 0
    if a.cmd == "fail":
        mark_fail(a.checks, a.reason)
        return 1
    if a.cmd == "sync-plan":
        return sync_plan(a.checks, a.transfer_run, a.preset, a.stem, a.gpu_bucket)
    out = Path(a.out_dir)
    if not (
        RUN_RE.fullmatch(a.transfer_run)
        and PRESET_RE.fullmatch(a.preset)
        and STEM_RE.fullmatch(a.stem)
        and ncore_plan.CAMERA_RE.fullmatch(a.camera)
    ) or (out.is_dir() and any(out.iterdir())):
        print(f"bad arguments or --out-dir {out} not empty", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    doc = base_doc(a.transfer_run, a.preset, a.stem, a.camera, a.ncore_s3)
    try:
        doc.update(
            convert(
                Path(a.ncore_dir),
                json.loads(Path(a.timeline).read_text()),
                a.camera,
                Path(a.mp4),
                json.loads(Path(a.summary).read_text()),
                a.preset,
                a.stem,
                a.transfer_run,
                a.ncore_s3,
                out,
            )
        )
    except Refused as r:
        doc["reasons"] = [str(x) for x in r.args]
    except Exception as e:  # an unexpected error is also written as a verdict (FAIL error:<type>)
        doc["reasons"] = [f"error:{type(e).__name__}: {str(e)[:500]}"]
    doc["verdict"] = "FAIL" if doc["reasons"] else "PASS"
    (out / "checks.json").write_text(json.dumps(doc, indent=1))
    print(
        f"{doc['verdict']} {doc['preset']}/{doc['stem']}: "
        + (f"{doc['sequence_id']} frames={doc['frames']}" if not doc["reasons"] else "; ".join(doc["reasons"]))
    )
    return 0 if doc["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
