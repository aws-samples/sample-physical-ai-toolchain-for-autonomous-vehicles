#!/usr/bin/env python3
"""Stage 2: mask the faces and licence plates in camera videos with EgoBlur Gen2 on the GPU.

The output keeps the input's frame count, order and pts, so the recording's timing file stays valid. The .anon.json
starts split: a failed step writes none. Settings are constants only (a reviewed change). Copy no egoblur code.
"""

import argparse
import collections
import json
import math
import os
import re
import sys
import tempfile
import time
import urllib.parse
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# Find split.py under python3 -I too: in /tmp in the job, in ../curation in the repository.
for _d in (HERE, os.path.normpath(os.path.join(HERE, "..", "curation"))):
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.insert(0, _d)

import split  # noqa: E402  split.py owns the manifest keys, the source video rules and CLIP_SECONDS (one place)

# EgoBlur's camera-rgb defaults: measure the recall on your own frames and tune them (docs/design/anonymisation.md).
FACE_THRESHOLD = 0.67416
LP_THRESHOLD = 0.74475
NMS_IOU = 0.5  # the EgoBlur demo's default
RESIZE = 1200  # EgoBlur's RESIZE_MIN_GEN2 = RESIZE_MAX_GEN2: the short side for detection
BOX_SCALE = 1.2  # masks a bit past each box (EgoBlur's default is 1)
DILATE_FRAMES = 1  # also fill the boxes of n frames before and after (covers a miss in one frame)
FILL = "mean"  # a face can be restored from a mosaic or a weak blur
CRF = 17  # enough quality for split's re-encode at CRF 23
PRESET = "veryfast"  # the same as split.py
DETECT_BATCH = 1  # one frame at a time, as the demo does
SETTINGS = {
    "face_threshold": FACE_THRESHOLD,
    "lp_threshold": LP_THRESHOLD,
    "nms_iou": NMS_IOU,
    "resize": RESIZE,
    "box_scale": BOX_SCALE,
    "dilate_frames": DILATE_FRAMES,
    "fill": FILL,
    "crf": CRF,
    "preset": PRESET,
    "keyframe_s": split.CLIP_SECONDS,
    "detect_batch": DETECT_BATCH,
}

# The operator puts these in models/anonymise/egoblur-gen2/. The bootstrap checks their sha256, then copies them.
MODEL_FILES = {"face": "face.jit", "lp": "lp.jit"}
SELFTEST_FILES = {"face": "test_face_image.png", "lp": "test_lp_image.png"}


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def read_qc(s3, restricted: str, lake: str, qc_key: str) -> tuple[dict, str, dict]:
    """QC manifest key (validated/ only) -> (split.input_of, source video key, manifest).
    Exits 1 on a refused key or manifest, or an inactive drive."""
    try:
        inp = split.input_of(urllib.parse.unquote(qc_key), {"restricted": restricted, "datalake": lake})
        if inp["tier"] != "validated":
            raise split.Refused(f"unexpected key: {qc_key[:200]!r} (validated/…/<camera>.mp4.qc.json)")
        qc = json.loads(s3.get_object(Bucket=restricted, Key=inp["key"])["Body"].read(split.MANIFEST_MAX + 1))
        src, _, _ = split.check_manifest(inp, qc)
        fence(s3, lake, inp)
    except (split.Refused, ValueError, split.drive_catalog().RC.CatalogError) as e:
        fail(str(e))
    return inp, src, qc


def fence(s3, lake: str, inp: dict) -> None:
    """The drive's record must be active and of the key's source."""
    dc = split.drive_catalog()
    store = dc.RC.Boto3Store(lake, dc.RC.host_region() or "", client=s3)
    if dc.fence(store, inp["drive_id"]).get("source") != inp["source"]:
        raise dc.Fenced(f"{inp['drive_id']}: a drive of another source than {inp['source']}")


def out_class(s3, lake: str, inp: dict) -> str:
    """The video's PII class: unredacted if the source has private_places (a place can identify a person), else
    redacted. No source record means the operator's own recording. An unreadable record stops the job (fail closed)."""
    dc = split.drive_catalog()
    store = dc.RC.Boto3Store(lake, dc.RC.host_region() or "", client=s3)
    try:
        got = dc.read(store, dc.L.source_key(inp["source"]))
    except (dc.RC.CatalogError, ValueError) as e:
        fail(f"{inp['source']}: the source record cannot be read ({e}): the class of the video is not known")
    private = bool(got and got[0].get("private_places"))
    return dc.s3_put().clip_class(True, private)


def run_id_of(uri: str) -> str:
    """The run ID of …/run_id=<id>/run.json: the outputs' x-amz-meta-pai-run."""
    m = re.search(r"/run_id=([^/]+)/", uri or "")
    if not m:
        fail(f"--run {str(uri)[:120]!r}: no run_id=<id> folder")
    return m.group(1)


def output_key(inp: dict) -> str:
    """anonymised/source=<s>/drive_id=<id>/<camera>.mp4 of the data lake."""
    return split.drive_catalog().L.drive_prefix("anonymised", inp["source"], inp["drive_id"]) + inp["camera"] + ".mp4"


def records() -> list[tuple[str, str, str]]:
    """The param records of run.json."""
    return [("param", k, str(v)) for k, v in SETTINGS.items()]


# --- Fill (numpy only) ----------------------------------------------------------------------------------------
def scale_box(box) -> tuple[float, float, float, float]:
    """Enlarge (x1, y1, x2, y2) BOX_SCALE times from its centre. fill clips the part past the frame."""
    x1, y1, x2, y2 = (float(v) for v in box)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = (x2 - x1) * BOX_SCALE / 2, (y2 - y1) * BOX_SCALE / 2
    return cx - hw, cy - hh, cx + hw, cy + hh


def fill(img: np.ndarray, box, ellipse: bool) -> None:
    """Fill box in img (H x W x C) with its mean colour, in place. The ellipse uses the full box, also past the
    frame edge, so no part of a face at the edge stays."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    c1, r1 = max(0, math.floor(x1)), max(0, math.floor(y1))
    c2, r2 = min(w, math.ceil(x2)), min(h, math.ceil(y2))
    if c1 >= c2 or r1 >= r2:
        return
    crop = img[r1:r2, c1:c2]
    if ellipse:
        ys, xs = np.ogrid[r1:r2, c1:c2]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        ax, ay = max((x2 - x1) / 2, 1e-6), max((y2 - y1) / 2, 1e-6)
        mask = ((xs + 0.5 - cx) / ax) ** 2 + ((ys + 0.5 - cy) / ay) ** 2 <= 1.0  # test at the pixel centre
    else:
        mask = np.ones(crop.shape[:2], dtype=bool)
    if mask.any():
        crop[mask] = np.round(crop[mask].mean(axis=0)).astype(img.dtype)


def blur(img: np.ndarray, faces, plates) -> np.ndarray:
    """Faces get the ellipse inside the box. Plates get the full rectangle (an ellipse leaves the corner characters)."""
    for b in faces:
        fill(img, scale_box(b), ellipse=True)
    for b in plates:
        fill(img, scale_box(b), ellipse=False)
    return img


def dilate(stream, n: int = DILATE_FRAMES):
    """Add to each (frame, faces, plates) the boxes of the n frames before and after it, in order."""
    win = collections.deque()  # at most 2n+1 items. centre: the index of the next frame to return
    centre = 0

    def union(c):
        near = list(win)[max(0, c - n) : c + n + 1]
        return win[c][0], [b for _, f, _ in near for b in f], [b for _, _, p in near for b in p]

    for item in stream:
        win.append(item)
        if len(win) - 1 - centre >= n:
            yield union(centre)
            if centre < n:
                centre += 1
            else:
                win.popleft()
    while centre < len(win):
        yield union(centre)
        centre += 1


def next_keyframe(t_rel: float, next_t: float) -> tuple[bool, float]:
    """A keyframe on each clip boundary of split: when t_rel (s from the first frame) reaches next_t."""
    if t_rel < next_t:
        return False, next_t
    while next_t <= t_rel:
        next_t += split.CLIP_SECONDS
    return True, next_t


# --- EgoBlur (the installed library: the API of the egoblur 2.0.1 predictor) ----------------------------------
def _patch_instances():
    """Call EgoBlur's run inside this context, as the demo does. It writes generated modules to /tmp."""
    from gen2.script.detectron2.export.torchscript_patch import patch_instances
    from gen2.script.predictor import PATCH_INSTANCES_FIELDS

    return patch_instances(fields=PATCH_INSTANCES_FIELDS)


def load_detectors(models_dir: str):
    """The face and plate detectors. Refuses a run without CUDA (no silent slow CPU run)."""
    import torch
    from gen2.script.predictor import ClassID, EgoblurDetector

    if not torch.cuda.is_available():
        fail("CUDA is not available (the detectors run on the GPU)")
    resize = {"min_size_test": RESIZE, "max_size_test": RESIZE}

    def make(name: str, cls, threshold: float):
        return EgoblurDetector(
            model_path=str(Path(models_dir) / MODEL_FILES[name]),
            device="cuda:0",
            detection_class=cls,
            score_threshold=threshold,
            nms_iou_threshold=NMS_IOU,
            image_format="BGR",
            resize_aug=resize,
        )

    return make("face", ClassID.FACE, FACE_THRESHOLD), make("lp", ClassID.LICENSE_PLATE, LP_THRESHOLD)


def detect(det, bgr: np.ndarray) -> list[tuple[float, float, float, float]]:
    """The boxes (x1, y1, x2, y2) of one frame (H x W x 3, BGR, uint8). run takes B x C x H x W BGR."""
    import torch

    t = torch.from_numpy(np.ascontiguousarray(bgr.transpose(2, 0, 1))).to(det.device)
    out = det.run(t.unsqueeze(0))
    if len(out) != DETECT_BATCH:
        raise RuntimeError(f"EgoblurDetector.run returned {len(out)} results for a batch of {DETECT_BATCH}")
    return [tuple(float(v) for v in b[:4]) for b in out[0]]


def selftest(face, lp, models_dir: str) -> None:
    """Each detector must find a box on the EgoBlur demo image: a wrong model, colour order or broken CUDA must stop
    the job, not pass as an empty road."""
    from PIL import Image

    for name, det in (("face", face), ("lp", lp)):
        rgb = np.asarray(Image.open(Path(models_dir) / SELFTEST_FILES[name]).convert("RGB"))
        n = len(detect(det, np.ascontiguousarray(rgb[:, :, ::-1])))
        if n == 0:
            fail(f"self-test: the {name} detector found nothing on {SELFTEST_FILES[name]}")
        print(f"self-test {name}: {n} box(es)")


# --- Video ----------------------------------------------------------------------------------------------------
def anonymise_file(src: str, dst: str, face, lp) -> dict:
    """Fill the first video stream of src, write it to dst (H.264 yuv420p mp4, video only) and check the frames."""
    import av
    from av.video.frame import PictureType

    stats = {
        "frames_in": 0,
        "face_boxes": 0,
        "lp_boxes": 0,
        "frames_with_face": 0,
        "frames_with_lp": 0,
        "detect_s": 0.0,
    }
    times = []  # input frame times (s, Fraction)

    with av.open(src, format="mp4") as inp:  # mp4 input only: do not let the content select the demuxer
        if not inp.streams.video:
            fail(f"{src}: no video stream")
        vs = inp.streams.video[0]
        vs.thread_type = "AUTO"  # threaded decode keeps the frame order
        tb = vs.time_base

        def detected():
            prev = None
            for frame in inp.decode(vs):
                # A missing or non-increasing pts would misalign split and the recording's timing file.
                if frame.pts is None or (prev is not None and frame.pts <= prev):
                    fail(f"{src}: frame {stats['frames_in']} pts {frame.pts} after {prev} (not strictly increasing)")
                prev = frame.pts
                img = frame.to_ndarray(format="bgr24").copy()  # writable: blur fills it in place
                t0 = time.time()
                faces, plates = detect(face, img), detect(lp, img)
                stats["detect_s"] += time.time() - t0
                stats["frames_in"] += 1
                stats["face_boxes"] += len(faces)
                stats["lp_boxes"] += len(plates)
                stats["frames_with_face"] += bool(faces)
                stats["frames_with_lp"] += bool(plates)
                yield (frame.pts, img), faces, plates

        # faststart (moov first): a browser plays the video while it loads
        with av.open(dst, "w", format="mp4", container_options={"movflags": "faststart"}) as out:
            ost = out.add_stream(
                "libx264",
                rate=vs.average_rate,
                options={"crf": str(CRF), "preset": PRESET, "bf": "0", "forced-idr": "1"},
            )
            ost.codec_context.width = vs.codec_context.width
            ost.codec_context.height = vs.codec_context.height
            ost.codec_context.pix_fmt = "yuv420p"
            # Output pts = input pts, same time_base: never re-time to a fixed fps.
            ost.codec_context.time_base = tb
            ost.time_base = tb
            first, next_t = None, 0.0
            for (pts, img), faces, plates in dilate(detected()):
                nf = av.VideoFrame.from_ndarray(blur(img, faces, plates), format="bgr24").reformat(format="yuv420p")
                nf.pts, nf.time_base = pts, tb
                first = pts if first is None else first
                is_kf, next_t = next_keyframe(float((pts - first) * tb), next_t)
                if is_kf:
                    nf.pict_type = PictureType.I
                times.append(pts * tb)
                for pkt in ost.encode(nf):
                    out.mux(pkt)
            for pkt in ost.encode(None):
                out.mux(pkt)

    # Check the written file: the same frame count, each frame time within 1 output tick
    with av.open(dst) as chk:
        cs = chk.streams.video[0]
        got = [f.pts * cs.time_base for f in chk.decode(cs)]
        if len(got) != len(times):
            fail(f"{dst}: {len(got)} frames written, {len(times)} read")
        bad = next((i for i, (a, b) in enumerate(zip(times, got)) if abs(a - b) > cs.time_base), None)
        if bad is not None:
            fail(f"{dst}: frame {bad} at {float(got[bad]):.6f} s, the input at {float(times[bad]):.6f} s")
    stats["frames_out"] = len(got)
    stats["detect_s"] = round(stats["detect_s"], 2)
    return stats


def main(argv=None, s3=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", action="store_true", help="print the run.json records (tab-separated)")
    ap.add_argument(
        "--plan",
        action="store_true",
        help="check the key, the manifest and the drive; print the key, the source URI and the output URI",
    )
    ap.add_argument("--local-file")
    ap.add_argument("--out")
    ap.add_argument("--bucket", help="the restricted bucket (validated/ and the source videos)")
    ap.add_argument("--catalog", help="the data lake bucket (the drive records and anonymised/)")
    ap.add_argument("--qc-key", help="validated/source=<s>/drive_id=<id>/<camera>.mp4.qc.json")
    ap.add_argument("--models", help="directory with face.jit, lp.jit and the two self-test images")
    ap.add_argument("--run", help="s3:// URI of this job's run.json (written into the .anon.json)")
    args = ap.parse_args(argv)

    if args.records:
        from importlib.metadata import version

        for r in records() + [("code", "egoblur", "egoblur==" + version("egoblur"))]:
            print("\t".join(r))
        return 0

    t0 = time.time()
    if args.local_file:
        if not (args.out and args.models):
            ap.error("--local-file needs --out and --models")
        with _patch_instances():
            face, lp = load_detectors(args.models)
            selftest(face, lp, args.models)
            stats = anonymise_file(args.local_file, args.out, face, lp)
        print(json.dumps({**stats, "elapsed_s": round(time.time() - t0, 2)}))
        return 0

    if not (args.bucket and args.catalog and args.qc_key and (args.plan or (args.models and args.run))):
        ap.error("--bucket, --catalog and --qc-key with --plan, or with --models and --run (or --local-file)")
    restricted, lake = args.bucket, args.catalog
    if s3 is None:
        import boto3

        s3 = boto3.client("s3")
    inp, src_key, qc = read_qc(s3, restricted, lake, args.qc_key)
    out_key = output_key(inp)
    pii = out_class(s3, lake, inp)
    if args.plan:  # run_anonymise.sh reads these four tab-separated fields
        print(f"{inp['key']}\ts3://{restricted}/{src_key}\ts3://{lake}/{out_key}\t{pii}")
        return 0
    run, put = run_id_of(args.run), split.drive_catalog().s3_put().put
    original = f"s3://{restricted}/{src_key}"
    # Pin the version: the recorded and processed versions match if a write replaces the key during the job
    version_id = s3.head_object(Bucket=restricted, Key=src_key).get("VersionId")

    with tempfile.TemporaryDirectory() as td:
        src, dst = f"{td}/src.mp4", f"{td}/out.mp4"
        s3.download_file(restricted, src_key, src, ExtraArgs={"VersionId": version_id} if version_id else None)
        with _patch_instances():
            face, lp = load_detectors(args.models)
            selftest(face, lp, args.models)
            stats = anonymise_file(src, dst, face, lp)
        put(s3, lake, out_key, path=dst, pii=pii, run=run, content_type="video/mp4")

    manifest = {
        "verdict": "PASS",
        "s3_source": f"s3://{lake}/{out_key}",
        "original": {"uri": original, "version_id": version_id},
        "qc_manifest": f"s3://{restricted}/{inp['key']}",
        "run": args.run,
        "pii": pii,  # split gives it to the clips
        # Hand-off to split, from the QC manifest
        "drive_id": inp["drive_id"],
        "source": inp["source"],
        "camera": inp["camera"],
        "time_base": inp["drive_id"],
        **{k: qc.get(k) for k in ("t0_ns", "expected_cameras", "timing")},
        "frames": {"in": stats["frames_in"], "out": stats["frames_out"]},
        "detections": {k: stats[k] for k in ("face_boxes", "lp_boxes", "frames_with_face", "frames_with_lp")},
        "detect_s": stats["detect_s"],
        "elapsed_s": round(time.time() - t0, 2),
    }
    # Write it last: it starts split. The drive must still be active.
    try:
        fence(s3, lake, inp)
    except split.drive_catalog().RC.CatalogError as e:
        fail(f"{e}: no .anon.json")
    put(
        s3,
        lake,
        out_key + ".anon.json",
        body=json.dumps(manifest, indent=1).encode(),
        pii="none",
        run=run,
        content_type="application/json",
    )
    print(json.dumps(manifest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
