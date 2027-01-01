#!/usr/bin/env python3
"""transfer_compare.py — the Stage 5 A/B of two finished transfer runs, side by side (docs/design/cosmos3.md D4).

Read only. It reads the run.json files of both runs and their sources to stdout first. It refuses when an input is
PhysicalAI-AV (under the dataset's licence those outputs never reach this machine's disk), and fails closed when a
run.json cannot be read or a data_licence note names no source.

  REGION=<GPU region> RUNS="<run-id> <run-id>" [OUT=<dir>] python3 -I bin/transfer_compare.py
  A transfer/ or cosmos3/ prefix, a run's folder key or its RUN_URI= also work (stacks/layout.py parse_run_ref).
Exit codes: 0 = written / 2 = refused (nothing was downloaded) / 1 = failed
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# By path: -I puts no repository on sys.path. repo.py stays standard library only.
CLI = runpy.run_path(str(ROOT / "pipeline_cli/core/repo.py"))["cli_name"]()
PRESETS = ROOT / "scripts" / "transfer_presets"
STAGES = ("transfer", "cosmos3")


def _load(name: str, rel: str):
    """A standard-library module of the checkout, loaded by path"""
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LAYOUT = _load("_pai_layout", "stacks/layout.py")
# PhysicalAI-AV detection and the walk over the source runs (the CLI's R-CONF rule)
SRC = _load("_pai_sources", "scripts/lineage/sources.py")
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
DESKTOP = (
    f"compare it on the desktop ({CLI} desktop connect), where PhysicalAI-AV outputs may live; this computer "
    "never writes them to disk"
)
# The side-by-side height, or the lower one of the inputs
HEIGHT = 720
FONT = "fontcolor=white:fontsize=28:box=1:boxcolor=black@0.6:boxborderw=8:x=16:y=16"


class Refused(Exception):
    pass


def refusal(doc) -> str | None:
    """Why to refuse a run.json whose input is PhysicalAI-AV or unreadable. data_licence is only a hint."""
    if not isinstance(doc, dict) or not isinstance(doc.get("inputs"), list):
        return "its run.json is missing or unreadable"
    for e in doc["inputs"]:
        if not isinstance(e, dict):
            return "its run.json has an unreadable input record"
        hit = next((v for v in (e.get("name"), e.get("uri")) if SRC.confidential_source(v)), None)
        if hit:
            return f"it read the PhysicalAI-AV data {hit[:200]}"
    params = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    if UUID.fullmatch(str(params.get("clip_id") or "")):
        return f"it ran on the PhysicalAI-AV clip {params['clip_id']}"
    return None


def ancestry(stage: str, rid: str, doc: dict, read_json) -> str | None:
    """Why to refuse a run whose data came from PhysicalAI-AV through earlier runs, or whose data_licence note names
    no source (sources.reason).

    A run of another bucket is not read: the key that leads to it names its source (ncore/source=<s>/…)."""

    def read(st: str, r: str):
        if LAYOUT.stage_bucket(st) in ("restricted", "datalake"):
            return None
        return None, read_json(LAYOUT.run_prefix(st, r, "artifacts") + "run.json")

    return SRC.reason(SRC.ancestors(stage, rid, read, doc=doc))


def kind(doc: dict) -> str:
    """transfer (Cosmos-Transfer2.5, single view) or cosmos3-transfer (Cosmos3-Nano). Other runs are refused."""
    params = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    if doc.get("stage") == "transfer" and not params.get("multiview_checkpoint"):
        return "transfer"
    if doc.get("stage") == "cosmos3" and params.get("mode") == "transfer":
        return "cosmos3-transfer"
    raise Refused(
        f"run {doc.get('run_id')} is not a single-view transfer run (stage {doc.get('stage')!r}, mode "
        f"{params.get('mode')!r}): {CLI} launch transfer and {CLI} launch cosmos3-transfer runs only"
    )


def _run_json(stage: str | None, rid: str, read_json) -> tuple[str | None, dict | None]:
    """(folder, run.json) in the stage, else in the first of STAGES that has one"""
    for d in [stage] if stage else STAGES:
        p = LAYOUT.run_prefix(d, rid, "artifacts")
        doc = read_json(p + "run.json")
        if doc is not None:
            return p, doc
    return None, None


def check_runs(runs: list[str], read_json) -> list[tuple[str, str, dict]]:
    """[(folder, run ID, run.json)] of the two runs. It reads only run.json files: a refusal has read no output.

    read_json(key) gives None for a missing or unreadable key."""
    if len(runs) != 2:
        raise Refused(f'RUNS="<run-id> <run-id>": two {CLI} launch transfer / {CLI} launch cosmos3-transfer runs')
    seen: dict = {}

    def once(key: str):
        if key not in seen:
            seen[key] = read_json(key)
        return seen[key]

    out = []
    for r in runs:
        try:
            stage, rid = LAYOUT.parse_run_ref(r)
        except ValueError:
            stage, rid = "", None
        if rid is None or stage not in (None, *STAGES):
            raise Refused(
                f"{r!r} is not a run ID (the RUN_ID= line), optionally after transfer/ or cosmos3/, or the "
                "run's folder or RUN_URI="
            )
        folder, doc = _run_json(stage, rid, once)
        why = refusal(doc) or ancestry(LAYOUT.parse_run_folder("artifacts", folder)["stage"], rid, doc, once)
        if why:
            raise Refused(f"run {rid}: {why}. Its outputs are confidential under the PhysicalAI-AV licence: {DESKTOP}")
        kind(doc)
        if doc.get("status") != "SUCCEEDED":
            raise Refused(f"run {rid} is {doc.get('status')!r}, not SUCCEEDED")
        out.append((folder, rid, doc))
    if out[0][:2] == out[1][:2]:
        raise Refused("RUNS names the same run twice")
    return out


# The names of the runners (scripts/transfer_spec.py, transfer_ncore/ncore_plan.py). The GPU instance writes
# summary.json, so its fields become file names and copy sources only after these checks.
CLIP_ID_RE = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,159}")
PRESET_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
OUTPUT_REST_RE = re.compile(r"(?:outputs|rejected)(?:/[A-Za-z0-9_-][A-Za-z0-9_.-]{0,199}){1,4}\.mp4")


def pairs(sum_a: dict, sum_b: dict, roots: tuple[str, str]) -> list[tuple[dict, dict]]:
    """The sample pairs with the same clip_id and preset in both runs.

    Each output must be an mp4 under its own run's root, so a changed summary.json cannot copy other objects or write
    outside OUT."""

    def index(s, root):
        out = {}
        for x in s.get("samples") or []:
            if not (isinstance(x, dict) and str(x.get("output", "")).endswith(".mp4")):
                continue
            cid, preset, uri = x.get("clip_id"), x.get("preset"), x["output"]
            if not (
                isinstance(cid, str)
                and CLIP_ID_RE.fullmatch(cid)
                and isinstance(preset, str)
                and PRESET_RE.fullmatch(preset)
                and uri.startswith(root)
                and OUTPUT_REST_RE.fullmatch(uri[len(root) :])
            ):
                raise Refused(
                    f"a sample of the summary.json in {root} has an unexpected clip_id, preset or output "
                    f"({str(cid)[:80]!r}, {str(preset)[:80]!r}, {uri[:200]!r})"
                )
            out[(cid, preset)] = x
        return out

    a, b = index(sum_a, roots[0]), index(sum_b, roots[1])
    return [(a[k], b[k]) for k in a if k in b]


def inside(path: Path, root: Path) -> Path:
    """path, if it resolves into root (a symbolic link in OUT cannot send a write elsewhere)"""
    p = path.resolve()
    if not p.is_relative_to(root.resolve()):
        raise Refused(f"{path} resolves outside {root}")
    return path


# guardrail_coverage of a Cosmos 3 run -> what ran
COSMOS3_COVERAGE = {
    "text+face_blur": (
        "text checks (Blocklist, Qwen3Guard) and face blur, run by the runner with cosmos-framework's own "
        "guardrail runners as provided at the pinned commit (docs/design/cosmos3.md D2)"
    ),
}


def _preset_doc(name: str) -> dict:
    try:
        return json.loads((PRESETS / f"{name}.json").read_text())
    except (OSError, ValueError):
        return {}


def preset_file_sha(doc: dict, name: str) -> str | None:
    """The sha256 of a preset from the run's --preset-file ("" if not recorded), or None for a shared preset."""
    p = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    src, shas = p.get("preset_source"), p.get("preset_sha256")
    if not (isinstance(src, str) and f"{name}=preset-file" in src.split(",")):
        return None
    return next((e.split("=", 1)[1] for e in str(shas or "").split(",") if e.startswith(f"{name}=")), "")


def preset_doc(name: str, doc: dict, folder: str, read_json) -> dict:
    """The run's own preset file (its presets/ folder, never the checkout's file of that name), else the shared one."""
    if preset_file_sha(doc, name) is None:
        return _preset_doc(name)
    got = read_json(f"{folder}presets/{name}.json")
    return got if isinstance(got, dict) else {}


def facts(k: str, doc: dict, summary: dict, preset: str, pr: dict | None = None) -> list[tuple[str, str]]:
    """One column of compare.md. pr defaults to the checkout's preset."""
    p = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    pr = _preset_doc(preset) if pr is None else pr
    sha = preset_file_sha(doc, preset)
    controls = [c for c in ("edge", "vis", "depth", "seg") if c in pr]
    ctl = p.get("ncore_control") or "preset"
    control = {
        "preset": ", ".join(controls),
        "lidar": "depth (LiDAR)",
        # the LiDAR depth replaces the preset's (transfer_spec.py add_controls)
        "both": ", ".join([*(c for c in controls if c != "depth"), "depth (LiDAR)"]),
    }.get(ctl, ctl)
    if k == "transfer":
        model = "nvidia/Cosmos-Transfer2.5-2B"
        cov = (
            "text checks, video safety classifier and face blur, run by the guardrail of Cosmos (Transfer 2.5)"
            if p.get("guardrails") == "on"
            else f"not verified ({p.get('guardrails')})"
        )
    else:
        model = "nvidia/Cosmos3-Nano"
        cov = COSMOS3_COVERAGE.get(
            p.get("guardrail_coverage"),
            f"{p.get('guardrail_coverage')}: not the coverage of the pinned cosmos-framework, "
            "check run.json and docs/design/cosmos3.md D2",
        )
    compute = doc.get("compute") if isinstance(doc.get("compute"), dict) else {}
    gen = [
        t for t in doc.get("timings") or [] if isinstance(t, dict) and str(t.get("phase", "")).startswith("generate")
    ]
    return [
        ("Run", f"{doc.get('stage')}/{doc.get('run_id')}"),
        ("Model", model),
        ("Preset", preset if sha is None else f"{preset} (a preset file of the run, sha256 {sha[:12] or '?'})"),
        ("Prompt", p.get("prompt_text") or pr.get("prompt") or "?"),
        ("Negative prompt", "the preset's" if pr.get("negative_prompt") else "the model's default"),
        ("Controls", control),
        ("Guidance", str(p.get("guidance") or pr.get("guidance") or "default")),
        ("Seed", str(p.get("seed") or "default")),
        ("Window", _window(p, summary)),
        ("Run time", f"{doc.get('duration_s')} s" if doc.get("duration_s") is not None else "?"),
        ("Generation", ", ".join(f"{t.get('phase')}: {t.get('duration_s')} s" for t in gen) or "?"),
        ("Instance type", str(compute.get("instance_type") or "?")),
        ("Guardrail coverage", cov),
        ("Quality gate", str(p.get("quality_gate_status") or "?")),
    ]


def _window(p: dict, summary: dict) -> str:
    if p.get("ncore_seconds"):
        return f"{p.get('ncore_camera')} from {p.get('ncore_start_s', 0)} s for {p['ncore_seconds']} s"
    return "the whole clip" + (" (Cosmos 3: its first 20 s)" if summary.get("mode") == "transfer" else "")


def compare_md(cols: list[list[tuple[str, str]]], videos: list[tuple[str, dict, dict, str]]) -> str:
    lines = [
        "# Transfer A/B",
        "",
        "Two finished runs, side by side. Read only: nothing was uploaded.",
        "",
        "| | A | B |",
        "|---|---|---|",
    ]
    for i, (key, va) in enumerate(cols[0]):
        vb = cols[1][i][1]
        lines.append(f"| {key} | {_cell(va)} | {_cell(vb)} |")
    lines += ["", "## Videos", "", "| Side by side | A frames / fps / size | B frames / fps / size |", "|---|---|---|"]
    for name, sa, sb, note in videos:
        lines.append(f"| `{name}` {note} | {_shape(sa)} | {_shape(sb)} |")
    return "\n".join(lines) + "\n"


def _cell(v: str) -> str:
    return " ".join(str(v).split()).replace("|", "\\|")


def _shape(s: dict) -> str:
    return f"{s.get('frames')} / {s.get('fps')} / {s.get('width')}x{s.get('height')}" if s else "?"


def probe(path: Path) -> dict:
    r = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=width,height,nb_read_frames,avg_frame_rate",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=600,
        check=True,
    )
    s = json.loads(r.stdout)["streams"][0]
    num, _, den = s["avg_frame_rate"].partition("/")
    return {
        "width": int(s["width"]),
        "height": int(s["height"]),
        "frames": int(s["nb_read_frames"]),
        "fps": round(float(num) / float(den or 1), 3),
    }


def hstack(a: Path, b: Path, sa: dict, sb: dict, labels: tuple[str, str], out: Path, text: bool = True) -> list[str]:
    """The ffmpeg arguments of the side by side, at the lower fps and length. text needs an ffmpeg with drawtext."""
    fps = min(sa["fps"], sb["fps"])
    seconds = min(sa["frames"] / sa["fps"], sb["frames"] / sb["fps"])
    h = min(HEIGHT, sa["height"], sb["height"]) // 2 * 2

    def side(i, label):
        draw = f",drawtext=text='{label}':{FONT}" if text else ""
        return f"[{i}:v]fps={fps},scale=-2:{h},setpts=PTS-STARTPTS{draw}[v{i}]"

    graph = f"{side(0, labels[0])};{side(1, labels[1])};[v0][v1]hstack=inputs=2[v]"
    return [
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-i",
        str(a),
        "-i",
        str(b),
        "-filter_complex",
        graph,
        "-map",
        "[v]",
        "-t",
        f"{seconds:.3f}",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(out),
    ]


def _label(k: str, run_id: str) -> str:
    return f"{'Cosmos (Transfer 2.5)' if k == 'transfer' else 'Cosmos 3 (Nano)'} {run_id}"


def main() -> int:
    runs = os.environ.get("RUNS", "").split()
    region = os.environ.get("REGION") or ""
    for tool in ("aws", "ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            print(f"ERROR: {tool} not found ({CLI} runs compare needs the AWS CLI and ffmpeg)", file=sys.stderr)
            return 1
    env = {**os.environ, "PAI_REGION": region}
    r = subprocess.run(
        ["bash", str(ROOT / "bin/lib/contract.sh"), "get", "artifacts", "bucket"],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    bucket = r.stdout.strip()
    if r.returncode != 0 or not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", bucket):
        print(f"ERROR: PhysicalAiAutoBase not found{' in ' + region if region else ''}", file=sys.stderr)
        return 1
    reg = ["--region", region] if region else []

    def read_json(key: str):  # to stdout only, never to disk
        p = subprocess.run(
            ["aws", "s3", "cp", f"s3://{bucket}/{key}", "-", "--quiet", *reg], capture_output=True, timeout=300
        )
        try:
            return json.loads(p.stdout) if p.returncode == 0 else None
        except ValueError:
            return None

    try:
        checked = check_runs(runs, read_json)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    sums = [read_json(folder + "summary.json") or {} for folder, _, _ in checked]
    try:
        matched = pairs(*sums, tuple(f"s3://{bucket}/{folder}" for folder, _, _ in checked))
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    if not matched:
        print("refused: the two runs have no sample in common (the same clip and preset)", file=sys.stderr)
        return 2
    out = Path(os.environ.get("OUT") or ROOT / "build" / "transfer-compare" / f"{checked[0][1]}-vs-{checked[1][1]}")
    out.mkdir(parents=True, exist_ok=True)
    kinds = [kind(doc) for _, _, doc in checked]
    labels = (_label(kinds[0], checked[0][1]), _label(kinds[1], checked[1][1]))
    try:  # every local path before the first download
        plan = [
            (
                sa,
                sb,
                [inside(out / side / f"{sa['clip_id']}_{sa['preset']}.mp4", out) for side in "ab"],
                inside(out / f"{sa['clip_id']}_{sa['preset']}.mp4", out),
            )
            for sa, sb in matched
        ]
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    videos = []
    for sa, sb, local, sbs in plan:
        for s, dst in zip((sa, sb), local):
            dst.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["aws", "s3", "cp", s["output"], str(dst), "--quiet", *reg], check=True, timeout=1800)
        shapes = [probe(p) for p in local]
        note = ""
        if subprocess.run(["ffmpeg", *hstack(*local, *shapes, labels, sbs)], capture_output=True).returncode != 0:
            subprocess.run(
                ["ffmpeg", *hstack(*local, *shapes, labels, sbs, text=False)], check=True, capture_output=True
            )
            note = "(no labels: this ffmpeg has no drawtext; A is left)"
        videos.append((sbs.name, shapes[0], shapes[1], note))
    name = matched[0][0]["preset"]
    cols = [
        facts(k, doc, s, name, preset_doc(name, doc, folder, read_json))
        for k, (folder, _, doc), s in zip(kinds, checked, sums)
    ]
    (out / "compare.md").write_text(compare_md(cols, videos))
    print(
        f"wrote {out}/compare.md and {len(videos)} side-by-side video(s) (A = {labels[0]}, B = {labels[1]}); "
        "nothing was uploaded"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
