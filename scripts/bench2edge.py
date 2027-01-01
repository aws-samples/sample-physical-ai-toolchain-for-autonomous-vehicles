#!/usr/bin/env python3
"""The open-loop bench of Alpamayo 2 Edge (scripts/alpamayo2edge_bench.sh; docs/design/alpamayo2-edge.md D3, D4).

  bench2edge.py download --revision <A2E_REV> --out <dir> [--only <file> …]
  bench2edge.py run --ckpt <dir> --events <nav_demo_samples.json> --dataset-revision <rev> --out <dir> [--record k=v …]
                    [--video <render_video.py>]
  bench2edge.py run --ckpt <dir> --samples <dir> --samples-ref <name>/<sha256> --out <dir> […]

`run` loads the model once from the local copy. For each event, it reads the inputs with upstream's PhysicalAI-AV
loader at the pinned dataset revision, samples the candidates with upstream's `predict` and the defaults of upstream's
CLI, and compares them with the logged path. It writes samples.jsonl (one line per event) and result.json. With
--video (scripts/alpamayo2edge/render_video.py; design D9), it then draws one video per measured event into
videos/<clip>_<t0>.mp4 with the index videos/videos.json, outside the timed spans. All of them derive from
PhysicalAI-AV, NVIDIA Confidential (THIRD_PARTY_LICENSES.md §2): they stay in the artifacts bucket. The reasoning texts go
only into samples.jsonl and the videos, never to the log.
With --samples instead of --events (design D10), the input is an operator sample set that `samples.py fetch`
downloaded from its key (--samples-ref) and checked in full: alpamayo2edge/samples.py next to this file reads it
again without hashing every file twice, and builds upstream's raw sample dict, which upstream's validate_sample checks. A sample with logged_future_xyz gets the scores; one without, none. Its video is
videos/<sample-id>.mp4. The outputs are operator data, private: they stay in the artifacts bucket.
Exit codes: 0 at least one event measured, 1 none, 2 a bad event list, sample set or argument.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import statistics
import sys
import threading
import time
from pathlib import Path

MODEL_REPO = "nvidia/Alpamayo2-Edge"
# The loader reads 2 s of camera history before t0 (load_physical_aiavdataset)
MIN_T0_US = 2_000_000
# "Distances are integer metres within 250 m" (the README of recipes/alpamayo2edge_sft in NVlabs/alpamayo-recipes)
MAX_NAV_DISTANCE_M = 250
MAX_NAV_CHARS = 200
MAX_EVENTS = 50
# 64 waypoints 0.1 s apart; the scores use the first 5 s, the horizon of the card's minADE_6
STEP_US = 100_000
WAYPOINTS = 64
HORIZON_STEPS = 50
# The limit of one event's video: 19 events fit in the 15 minutes that the bench step keeps for the videos (D9)
VIDEO_TIMEOUT_S = 40
# Upstream's CLI defaults (alpamayo2_edge.inference.main at A2E_REF), with the card's six candidates and the AlpaSim
# driver's reasoning budget of 512 tokens (a2e_driver.sh). Generation stops at <traj_future_start>.
SETTINGS = {
    "seed": 43,
    "top_p": 0.98,
    "top_k": None,
    "temperature": 0.6,
    "num_traj_sets": 1,
    "num_traj_samples": 6,
    "max_generation_length": 512,
    "diffusion_kwargs": {"inference_step": 10},
}
# The model's text for routine driving (adaptive reasoning); same rule as is_nominal of alpamayo2edge/render_video.py
NOMINAL = "<NOMINAL>"
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_RECORD_KEY = re.compile(r"[a-z][a-z0-9_]{0,31}")


class BadInput(ValueError):
    """A bad event list or argument (exit 2)."""


def load_events(path: str | Path) -> tuple[list[dict], list[str]]:
    """The events of a list in the format of the nav_demo_samples.json of Alpamayo (1.5) (clip_id, t0_relative in µs
    from the clip start, nav_text, optional distance_m), and the reasons for the events that the bench leaves out."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise BadInput(f"{path}: {e}") from e
    if not isinstance(data, list) or not data:
        raise BadInput(f"{path}: not a non-empty JSON list of events")
    events, skipped = [], []
    for i, e in enumerate(data):
        where = f"{path}[{i}]"
        if not isinstance(e, dict):
            raise BadInput(f"{where}: not an object")
        clip, t0, nav, dist = e.get("clip_id"), e.get("t0_relative"), e.get("nav_text"), e.get("distance_m")
        if not isinstance(clip, str) or not _UUID.fullmatch(clip):
            raise BadInput(f"{where}: clip_id must be a lowercase UUID")
        if type(t0) is not int or t0 < 0:
            raise BadInput(f"{where}: t0_relative must be a whole number of µs")
        if not isinstance(nav, str) or not nav.strip() or len(nav) > MAX_NAV_CHARS:
            raise BadInput(f"{where}: nav_text must be a text of 1 to {MAX_NAV_CHARS} characters")
        if dist is not None and (isinstance(dist, bool) or not isinstance(dist, (int, float))):
            raise BadInput(f"{where}: distance_m must be a number")
        if t0 < MIN_T0_US:
            skipped.append(f"{clip}@{t0}: t0 is before {MIN_T0_US} µs (the 2 s camera history)")
        elif dist is not None and dist > MAX_NAV_DISTANCE_M:
            skipped.append(f"{clip}@{t0}: navigation distance {dist} m is above {MAX_NAV_DISTANCE_M} m")
        else:
            events.append({"clip_id": clip, "t0_us": t0, "nav_text": nav.strip()})
    if not events:
        raise BadInput(f"{path}: no event left to run")
    if len(events) > MAX_EVENTS:
        raise BadInput(f"{path}: {len(events)} events (at most {MAX_EVENTS})")
    return events, skipped


def logged_path(egomotion, t0_us: int):
    """The logged positions 0.1 to 6.4 s after t0, in the ego frame at t0 ([WAYPOINTS, 3]). This is the frame of the
    model's output and of the loader's history (load_physical_aiavdataset: the rotation at t0, inverted, applied to
    the positions relative to t0)."""
    import numpy as np

    stamps = t0_us + STEP_US * np.arange(WAYPOINTS + 1, dtype=np.int64)
    lo, hi = egomotion.time_range
    if stamps[0] < lo or stamps[-1] > hi:
        raise ValueError(f"egomotion covers [{lo}, {hi}] µs, not t0 to t0 + {WAYPOINTS * STEP_US} µs")
    pose = egomotion(stamps).pose
    xyz = np.asarray(pose.translation, dtype=np.float64)
    rot0 = np.asarray(pose.rotation.as_matrix(), dtype=np.float64)[0]
    # R0ᵀ (p − p0) for each row p: (p − p0) @ R0
    return (xyz[1:] - xyz[0]) @ rot0


def candidate_errors(pred_xyz, logged):
    """ADE and FDE of each candidate ([K] each), in x and y (metres), at the HORIZON_STEPS horizon."""
    import numpy as np

    pred = np.asarray(pred_xyz, dtype=np.float64).reshape(-1, WAYPOINTS, 3)[:, :HORIZON_STEPS, :2]
    err = np.linalg.norm(pred - np.asarray(logged, dtype=np.float64)[:HORIZON_STEPS, :2], axis=-1)
    return err.mean(axis=1), err[:, -1]


def scores_of(ade, fde) -> dict:
    """min ADE and min FDE over the candidates (candidate_errors)."""
    return {"candidates": int(ade.shape[0]), "min_ade_m": float(ade.min()), "min_fde_m": float(fde.min())}


def scores(pred_xyz, logged) -> dict:
    """min ADE and min FDE over the candidates, in x and y (metres), at the HORIZON_STEPS horizon."""
    return scores_of(*candidate_errors(pred_xyz, logged))


class OneEgomotion:
    """The dataset interface with each clip's egomotion read once. The bench reads it first for the logged path, outside
    the timed span. Upstream's loader takes no egomotion, only the interface (`avdi`), and gets the same object from
    here. The egomotion interpolator has no state, so one object serves both. Only the last clip is kept.
    It also keeps the last front wide camera reader that the loader opened, for the event's video (take_camera): the
    SDK's reader seeks for each decode, so the video reads its frames without a second stream from the Hub."""

    def __init__(self, avdi):
        self._avdi, self._clip, self._ego, self._camera = avdi, None, None, None

    def __getattr__(self, name):  # features, revision and the rest of the interface
        return getattr(self._avdi, name)

    def egomotion(self, clip_id: str):
        if clip_id != self._clip:
            self._ego = self._avdi.get_clip_feature(clip_id, self._avdi.features.LABELS.EGOMOTION, maybe_stream=True)
            self._clip = clip_id
        return self._ego

    def get_clip_feature(self, clip_id: str, feature, maybe_stream: bool = False):
        if feature == self._avdi.features.LABELS.EGOMOTION:
            return self.egomotion(clip_id)
        out = self._avdi.get_clip_feature(clip_id, feature, maybe_stream=maybe_stream)
        if feature == self._avdi.features.CAMERA.CAMERA_FRONT_WIDE_120FOV:
            self._camera = (clip_id, out)
        return out

    def take_camera(self, clip_id: str):
        """The front wide camera reader that the loader opened for clip_id, once (the video closes it), else None."""
        kept, self._camera = self._camera, None
        return kept[1] if kept is not None and kept[0] == clip_id else None


def cot_texts(cot) -> list[str]:
    """The reasoning texts of upstream's cot (as JSON: nested lists of strings), in order: one per candidate."""
    out: list[str] = []

    def walk(x):
        if isinstance(x, str):
            out.append(x)
        elif isinstance(x, (list, tuple)):
            for y in x:
                walk(y)

    walk(cot)
    return out


def is_nominal(text: str) -> bool:
    """True when a reasoning text is only the model's NOMINAL token."""
    upper = text.upper()
    return NOMINAL in upper and not upper.replace(NOMINAL, "").strip()


def _median(xs: list[float]) -> float | None:
    return round(statistics.median(xs), 4) if xs else None


def _mean(xs: list[float]) -> float | None:
    return round(statistics.fmean(xs), 4) if xs else None


def load_samples_lib():
    """alpamayo2edge/samples.py next to this file (the repository's layout; the bench downloads it there)."""
    return load_renderer(str(Path(__file__).resolve().parent / "alpamayo2edge" / "samples.py"), "a2e_samples")


def load_samples(args):
    """--samples: (the samples library, (name, sha256), the sample.json docs), or BadInput. The one full check is
    `samples.py fetch` of alpamayo2edge_bench.sh before the set-up (every sha256 against the manifest). Here the
    manifest against its key, the sample docs and the frame headers again, without hashing the frames twice."""
    lib = load_samples_lib()
    try:
        ref = lib.parse_ref(args.samples_ref)
        return lib, ref, lib.check_set(args.samples, ref[1], hashes=False)
    except lib.BadSet as e:
        raise BadInput(f"sample set: {e}") from e


def load_renderer(path: str, name: str = "a2e_render_video"):
    """scripts/alpamayo2edge/render_video.py, by path (the bench runs this file with -P, without its folder on
    sys.path)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def render_in_time(render, timeout_s: float, *args, **kw) -> dict:
    """The renderer's render_event or render_sample in a worker thread, with a time limit. It stops itself between
    frames at the deadline. A worker that is still blocked after it (a stalled Hub read cannot be stopped from outside)
    stays behind as a daemon thread, and the bench goes on: TimeoutError."""
    box: dict = {}

    def work():
        try:
            box["entry"] = render(*args, deadline=time.monotonic() + timeout_s, **kw)
        except Exception as exc:  # raised again in the bench's thread
            box["error"] = exc

    worker = threading.Thread(target=work, name="a2e-video", daemon=True)
    worker.start()
    worker.join(timeout_s + 1)
    if worker.is_alive():
        raise TimeoutError(f"the video took more than {timeout_s:g} s")
    if "error" in box:
        raise box["error"]
    return box["entry"]


def _write_json(path: Path, doc: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    os.replace(tmp, path)


def download(revision: str, out: str, only: list[str] | None = None) -> int:
    """The model at revision into out; with only, just those small files of it that out does not have yet (a
    fine-tuned checkpoint keeps its own weights and config, design D15). A weight file is never one of them."""
    if only:
        for name in only:
            if name.endswith((".safetensors", ".bin", ".index.json")) or "/" in name:
                raise ValueError(f"--only {name}: a small top-level file of the model, never its weights")
        from huggingface_hub import hf_hub_download

        for name in only:
            if not (Path(out) / name).exists():
                print(hf_hub_download(MODEL_REPO, name, revision=revision, local_dir=out), flush=True)
        return 0
    from huggingface_hub import snapshot_download

    print(snapshot_download(repo_id=MODEL_REPO, revision=revision, local_dir=out), flush=True)
    return 0


def run(args) -> int:
    lib = ref = None
    if args.samples:  # an operator sample set (D10): one line per sample, in the manifest's order
        lib, ref, docs = load_samples(args)
        events, skipped = (
            [
                {
                    "sample_id": d["sample_id"],
                    "t0_us": d["t0_us"],
                    "nav_text": d["nav_text"].strip(),
                    "uniform_cameras": list(d.get("uniform_cameras", [])),
                }
                for d in docs
            ],
            [],
        )
    else:
        events, skipped = load_events(args.events)
    record = dict(_record_arg(x) for x in args.record)
    import numpy as np
    import torch
    import transformers
    from alpamayo2_edge.checkpoint import load_model
    from alpamayo2_edge.helper import prepare_model_inputs, to_device

    # _json_value: upstream's JSON conversion of `extra` (run_data of the CLI)
    from alpamayo2_edge.inference import _json_value, predict, validate_predictions

    if lib is not None:
        from alpamayo2_edge.sample import CAMERA_PIXEL_BOUNDS, validate_sample

        provenance = {"dataset": "operator sample set", "set": ref[0], "manifest_sha256": ref[1]}
    else:
        import physical_ai_av
        from alpamayo2_edge.load_physical_aiavdataset import load_physical_aiavdataset

    for s in skipped:
        print(f"skip: {s}", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    video = None
    if args.video:
        try:
            video = load_renderer(args.video)
        except Exception as exc:  # the numbers do not need the videos
            print(f"video: off, the renderer does not load ({type(exc).__name__})", flush=True)
    avdi = None if lib else OneEgomotion(physical_ai_av.PhysicalAIAVDatasetInterface(revision=args.dataset_revision))
    t = time.perf_counter()
    model, _info = load_model(
        args.ckpt, device="cuda", dtype="bfloat16", attn_implementation="sdpa", local_files_only=True
    )
    model_load_s = time.perf_counter() - t
    print(f"model loaded in {model_load_s:.1f} s on {torch.cuda.get_device_name(0)}", flush=True)
    rows, load_s, infer_s, ade, fde, videos = [], [], [], [], [], []
    warmed = False  # the first event that succeeds also warms CUDA up: its time is infer_s_first

    def write_result() -> dict:
        """result.json over the events run so far (an event not yet run is neither measured nor failed)."""
        ok = sum("error" not in r for r in rows)
        result = {
            **record,
            "model": MODEL_REPO,
            "source": "samples" if lib else "physicalai_av",
            **({"sample_set": {"name": ref[0], "manifest_sha256": ref[1]}} if lib else {}),
            "dataset_revision": args.dataset_revision,
            "settings": SETTINGS,
            "attention": "sdpa",
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "events": len(events),
            "skipped": skipped,
            "measured": ok,
            "failed": len(rows) - ok,
            "model_load_s": round(model_load_s, 3),
            "load_s_median": _median(load_s),
            "infer_s_median": _median(infer_s),
            "infer_s_first": next((r["infer_s"] for r in rows if r.get("warm_up")), None),
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
            "horizon_s": HORIZON_STEPS * STEP_US / 1e6,
            "scored": len(ade),
            "min_ade_m_mean": _mean(ade),
            "min_fde_m_mean": _mean(fde),
            "nominal_texts": sum(len(r.get("nominal", [])) for r in rows),
            "videos": sum("file" in v for v in videos) if video is not None else None,
            "status": "measured" if ok == len(events) else "partial" if ok else "failed",
        }
        _write_json(out / "result.json", result)
        return result

    with (out / "samples.jsonl").open("w") as f:
        for n, e in enumerate(events):
            row, pred, errors = dict(e), None, None
            try:
                if lib is not None:
                    d = docs[n]
                    logged = None if "logged_future_xyz" not in d else np.asarray(d["logged_future_xyz"], float)
                    t = time.perf_counter()
                    data = lib.raw_sample(
                        d,
                        Path(args.samples) / d["sample_id"],
                        provenance,
                        from_numpy=torch.from_numpy,
                        pixel_bounds=CAMERA_PIXEL_BOUNDS,
                    )
                    validate_sample(data)  # upstream's, at A2E_REF (its loader runs it too)
                else:
                    logged = logged_path(avdi.egomotion(e["clip_id"]), e["t0_us"])  # outside the timed span
                    t = time.perf_counter()
                    data = load_physical_aiavdataset(e["clip_id"], t0_us=e["t0_us"], nav_text=e["nav_text"], avdi=avdi)
                row["load_s"] = round(time.perf_counter() - t, 3)
                torch.cuda.synchronize()
                t = time.perf_counter()
                prepared = to_device(prepare_model_inputs(data, model.config, model.tokenizer), device="cuda")
                xyz, rot, extra = predict(model, prepared, SETTINGS, "cuda")
                validate_predictions(xyz, rot, SETTINGS["num_traj_sets"], SETTINGS["num_traj_samples"])
                torch.cuda.synchronize()
                row["infer_s"] = round(time.perf_counter() - t, 3)
                pred = xyz.detach().float().cpu().numpy().reshape(-1, WAYPOINTS, 3)
                if logged is not None:
                    errors = candidate_errors(pred, logged)  # once: the scores and the video's table
                    row.update(scores_of(*errors))
                    row["best"] = int(np.argmin(errors[0]))  # the lowest ADE (the video's best; the judge's)
                else:  # no logged future: no scores
                    row["candidates"] = int(pred.shape[0])
                row["cot"] = _json_value(extra.get("cot"))
                # NOMINAL: routine driving, no reasoning to read or judge
                row["nominal"] = [k for k, text in enumerate(cot_texts(row["cot"])) if is_nominal(text)]
                row["pred_xyz"] = pred.round(3).tolist()
                load_s.append(row["load_s"])
                if warmed:
                    infer_s.append(row["infer_s"])
                else:
                    row["warm_up"] = warmed = True
                if errors is not None:
                    ade.append(row["min_ade_m"])
                    fde.append(row["min_fde_m"])
            except Exception as exc:  # one event's input (a camera or a pose missing at the revision) or its run
                row["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(
                f"event {n + 1}/{len(events)} {e.get('clip_id') or e['sample_id']}@{e['t0_us']}: "
                + (row["error"] if "error" in row else f"load {row['load_s']} s, infer {row['infer_s']} s"),
                flush=True,
            )
            # after each event and video, so a run that stops keeps result.json
            result = write_result()
            if video is not None and "error" not in row:
                # After the event's line, so a failed video keeps the numbers. Only the error's type is kept: a
                # message can carry the model's text
                try:
                    if lib is not None:
                        v = render_in_time(
                            video.render_sample,
                            args.video_timeout,
                            {**docs[n], **_speed(row)},
                            Path(args.samples) / e["sample_id"],
                            pred,
                            logged,
                            errors,
                            row["cot"],
                            out,
                            tag=record.get("tag"),
                            decode=lib.decode_frame,
                        )
                    else:
                        v = render_in_time(
                            video.render_event,
                            args.video_timeout,
                            avdi,
                            {**e, **_speed(row)},
                            pred,
                            logged,
                            errors,
                            row["cot"],
                            out,
                            tag=record.get("tag"),
                        )
                    print(
                        f"video {n + 1}/{len(events)}: {v['file']}, {v['frames']} frames, {v['render_s']} s", flush=True
                    )
                except Exception as exc:
                    v = {
                        **({"sample_id": e["sample_id"]} if lib else {"clip_id": e["clip_id"]}),
                        "t0_us": e["t0_us"],
                        "error": type(exc).__name__,
                        "reason": f"over the time limit of {args.video_timeout:g} s"
                        if isinstance(exc, TimeoutError)
                        else "the renderer failed; its message is not kept, because it can hold the model's text",
                    }
                    print(f"video {n + 1}/{len(events)}: failed ({type(exc).__name__})", flush=True)
                videos.append(v)
                try:
                    video.write_index(
                        out, videos, lib.FRONT_WIDE if lib else avdi.features.CAMERA.CAMERA_FRONT_WIDE_120FOV
                    )
                except Exception as exc:  # a full disk: the numbers matter more
                    print(f"video index: failed ({type(exc).__name__})", flush=True)
                result = write_result()
    ok = result["measured"]
    print(f"status={result['status']} measured={ok}/{len(rows)}", flush=True)
    return 0 if ok else 1


def _speed(row: dict) -> dict:
    """The event's inference time for its video's text panel."""
    return {"infer_s": row["infer_s"], "warm_up": bool(row.get("warm_up"))}


def _record_arg(x: str) -> tuple[str, str]:
    k, sep, v = x.partition("=")
    if not sep or not _RECORD_KEY.fullmatch(k) or not v or len(v) > 200:
        raise BadInput(f"--record {x!r}: want key=value")
    return k, v


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--revision", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--only", action="append", help="just this small file, when out has none (a checkpoint, D15)")
    r = sub.add_parser("run")
    r.add_argument("--ckpt", required=True)
    src = r.add_mutually_exclusive_group(required=True)
    src.add_argument("--events", help="the PhysicalAI-AV event list (nav_demo_samples.json)")
    src.add_argument("--samples", help="a downloaded operator sample set (design D10), with --samples-ref")
    r.add_argument("--dataset-revision", help="the PhysicalAI-AV revision (with --events)")
    r.add_argument("--samples-ref", help="<name>/<sha256> of the set's key (with --samples)")
    r.add_argument("--out", required=True)
    r.add_argument("--record", action="append", default=[], help="key=value for result.json (pins, the tag)")
    r.add_argument(
        "--video",
        help="the renderer (scripts/alpamayo2edge/render_video.py): one video per measured "
        "event in <out>/videos/ (design D9); without it, no video",
    )
    r.add_argument("--video-timeout", type=float, default=VIDEO_TIMEOUT_S, help="seconds for one event's video")
    args = ap.parse_args(argv)
    if args.cmd == "run" and (
        bool(args.events) != bool(args.dataset_revision) or bool(args.samples) != bool(args.samples_ref)
    ):
        ap.error("--events needs --dataset-revision, and --samples needs --samples-ref")
    try:
        if args.cmd == "download":  # alpamayo2edge_bench.sh checks that the revision is a commit
            return download(args.revision, args.out, args.only)
        return run(args)
    except BadInput as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
