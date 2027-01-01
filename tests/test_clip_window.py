"""The scene around a clip of the data lake for Cosmos (Transfer 2.5) (scripts/clip_window.py, CLIPS_SECONDS), and
the data ncore window of a NuRec scene by the same planner."""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys

import pytest

from helpers import ROOT, fake_aws_cli, load_module, run_bash, ui_namespace, write_exe
from stacks import layout as L
from stacks.sfn_runner import stages as S

CW = load_module("clip_window", ROOT / "scripts/clip_window.py")
NCP = load_module("ncore_plan", ROOT / "scripts/transfer_ncore/ncore_plan.py")
NS = 1_000_000_000


def key(k: int, window: int = 4, camera: str = "camera_front") -> str:
    return f"s3://lake-bucket/{L.clip_file('fleet', 'drv-001', k, camera, window=window)}"


def sidecars(first: int, last: int, window: int = 4, t0: float = 0.0, end: float | None = None) -> dict:
    """The sidecars of clips first..last as split.py writes them (window k = [k*L, (k+1)*L), the camera from t0 to
    end)."""
    out = {}
    for k in range(first, last + 1):
        a, b = max(k * window, t0), min((k + 1) * window, end if end is not None else (k + 1) * window)
        out[k] = {"t_start_ns": round(a * NS), "t_end_ns": round(b * NS)}
    return out


def test_the_scene_is_centred_on_the_clip_and_stays_inside_the_drive():
    drive = sidecars(0, 9)  # 40 s
    pl = CW.plan(key(4), 10, drive)  # clip [16, 20): centre 18
    assert (pl["start_s"], pl["end_s"], pl["length_s"]) == (13.0, 23.0, 10.0)
    assert [c["clip"] for c in pl["clips"]] == [3, 4, 5] and pl["offset_s"] == 1.0 and not pl["as_is"]
    assert pl["clips"][0]["uri"] == key(3)
    assert CW.describe(pl) == "10 s, 13-23 s of the drive, clips 000003-000005"
    first = CW.plan(key(0), 20, drive)
    assert (first["start_s"], first["end_s"], first["offset_s"]) == (0.0, 20.0, 0.0)
    last = CW.plan(key(9), 20, drive)
    assert (last["start_s"], last["end_s"]) == (20.0, 40.0) and [c["clip"] for c in last["clips"]] == [5, 6, 7, 8, 9]
    # a camera that starts late and ends early
    part = CW.plan(key(1), 10, sidecars(1, 3, t0=5.5, end=13.0))
    assert (part["start_s"], part["end_s"]) == (5.5, 13.0)
    # a gap (no clip, or one that does not read) ends the drive
    gap = dict(drive)
    del gap[5]
    assert CW.plan(key(4), 10, gap)["end_s"] == 20.0


def test_a_short_drive_gives_a_shorter_scene_and_the_clip_alone_is_as_it_is():
    short = CW.plan(key(1), 20, sidecars(0, 2))  # 12 s of drive
    assert (short["start_s"], short["end_s"], short["length_s"]) == (0.0, 12.0, 12.0)
    assert CW.plan(key(0), 20, sidecars(0, 0))["as_is"]
    # CLIPS_SECONDS equal to the window: no sidecar read
    assert CW.near(key(4), 4) == [] and CW.nominal(key(4), 4) is None
    assert CW.describe(None) == "the clip as it is"
    # a window of SECONDS or longer (data import --window 20) runs whole: a scene never cuts a clip
    for window in (10, 20, 30):
        assert CW.near(key(2, window=window), 10) == [] and CW.nominal(key(2, window=window), 10) is None, window
    assert CW.as_is(key(2, window=20), 10) == (
        "the clip as it is: its 20 s window is longer than 10 s, and a scene never cuts a clip"
    )
    assert CW.as_is(key(4), 4) == "the clip as it is"
    assert CW.as_is("s3://gpu-bucket/datasets/own/front.mp4", 10) == "as it is (not a clip of the data lake)"
    # plan itself places a shorter window inside a long clip (recording.scene_window)
    mid = CW.plan(key(2, window=20), 10, sidecars(2, 2, window=20))
    assert (mid["start_s"], mid["end_s"], mid["offset_s"], mid["as_is"]) == (45.0, 55.0, 5.0, False)
    # the plan reads the sidecars up to SECONDS - L away, on both sides
    assert [k for k, _, _ in CW.near(key(4), 20)] == list(range(0, 9))
    assert [k for k, _, _ in CW.near(key(1), 10)] == [0, 1, 2, 3]
    assert CW.near(key(4), 10)[0][1] == key(2).removesuffix(".mp4") + ".json"


def test_any_other_key_runs_as_it_is_and_a_clip_without_its_sidecar_stops():
    for uri in (
        "s3://gpu-bucket/datasets/own/front.mp4",
        "s3://gpu-bucket/runs/stage=transfer/dt=2026-01-01/run_id=x/outputs/a.mp4",
        "s3://gpu-bucket/clips/drive001/front.mp4",
        key(4).replace(".mp4", ".json"),
    ):
        assert CW.parse(uri) is None and CW.near(uri, 20) == [], uri
    # the key rule is that of stacks/layout.py
    for k in (key(4), key(12, window=20, camera="cam_left-1")):
        p, q = CW.parse(k), L.parse_clip_file("datalake", k.removeprefix("s3://lake-bucket/"))
        assert q["kind"] == "mp4" and (p["camera"], p["clip"], f"{p['window']}s") == (
            q["camera"],
            int(q["clip"]),
            q["window"],
        )
    with pytest.raises(CW.WindowError, match="no sidecar"):
        CW.plan(key(4), 10, sidecars(5, 6))
    with pytest.raises(CW.WindowError, match="t_start_ns"):
        CW.plan(key(4), 10, {4: {"t_start_ns": 5, "t_end_ns": 5}})


def test_the_cli_plans_from_the_downloaded_sidecars(tmp_path):
    for k, side in sidecars(2, 6).items():
        (tmp_path / f"{k}.json").write_text(json.dumps({"camera": "camera_front", **side}))
    (tmp_path / "3.json").write_text("not json")  # ends the drive
    pl = json.loads(
        subprocess.check_output(
            [
                "python3",
                "-I",
                str(ROOT / "scripts/clip_window.py"),
                "plan",
                "--seconds",
                "10",
                "--sidecars",
                str(tmp_path),
                key(4),
            ],
            text=True,
        )
    )
    assert (pl["start_s"], pl["end_s"]) == (16.0, 26.0)
    (tmp_path / "plan.json").write_text(json.dumps(pl))
    lines = subprocess.check_output(
        ["python3", "-I", str(ROOT / "scripts/clip_window.py"), "clips", "--plan", str(tmp_path / "plan.json")],
        text=True,
    ).splitlines()
    assert lines == [f"4\t{key(4)}", f"5\t{key(5)}", f"6\t{key(6)}"]


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="the build needs ffmpeg")
def test_the_scene_video_is_the_clips_joined_and_cut_at_the_transfer_rate(tmp_path):
    for k in (3, 4, 5):  # three 4 s clips at 30 fps
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=320x180:rate=30:duration=4",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libx264",
                str(tmp_path / f"{k}.mp4"),
            ],
            check=True,
            timeout=120,
        )
    pl = CW.plan(key(4), 10, sidecars(3, 5))
    out = tmp_path / "scene.mp4"
    CW.build(pl, str(tmp_path), str(out))
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=r_frame_rate,nb_read_frames",
                "-of",
                "json",
                str(out),
            ],
            text=True,
        )
    )["streams"][0]
    assert probe["r_frame_rate"] == f"{CW.FPS}/1" and abs(int(probe["nb_read_frames"]) - 10 * CW.FPS) <= 1
    again = tmp_path / "again.mp4"
    CW.build(pl, str(tmp_path), str(again))
    assert again.read_bytes() == out.read_bytes()  # the resume identity hashes the input
    with pytest.raises(CW.WindowError, match="as it is"):
        CW.build(CW.plan(key(0), 20, sidecars(0, 0)), str(tmp_path), str(out))


FFMPEG_STUB = 'for a; do out="$a"; done\necho scene > "$out"\n'
# a stub that reads stdin, as ffmpeg does without -nostdin (its key commands)
FFMPEG_READS_STDIN = 'case " $* " in *" -nostdin "*) ;; *) cat > /dev/null ;; esac\n' + FFMPEG_STUB


def _scenes(tmp_path, clips: list[str], lake: dict[str, bytes], fail: str = "", ffmpeg: str = FFMPEG_STUB):
    """The scene steps of run_transfer.sh alone against a fake S3. Returns (result, run.json records, {clip URI: clip
    ID}, the aws calls)."""
    tmp_path.mkdir(parents=True)
    env, s3, log = fake_aws_cli(tmp_path)
    for k, body in lake.items():
        (s3 / "lake-bucket" / k).parent.mkdir(parents=True, exist_ok=True)
        (s3 / "lake-bucket" / k).write_bytes(body)
    (s3 / "gpu-bucket/code/scripts").mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts/clip_window.py", s3 / "gpu-bucket/code/scripts/clip_window.py")
    write_exe(tmp_path / "fakebin", "ffmpeg", ffmpeg, plain=True)
    text = (ROOT / "scripts/run_transfer.sh").read_text()
    start = text.index('CLIPS_WINDOW=""\n') + len('CLIPS_WINDOW=""\n')
    plan = text[start : text.index("# --- The models that compute")]
    fetch = text[text.index("  SCENE_IN=()") : text.index("else\n  prepare_ncore_input")]
    script = 'set -uo pipefail\nphase() { echo "$1"; }\nrun_record() { echo "$*" >> "$T_REC"; }\n' + plan + fetch
    rec = tmp_path / "records"
    rec.write_text("")
    (tmp_path / "inputs").mkdir()  # the runner's setup makes IN_DIR
    run_env = {
        **env,
        "PATH": f"{tmp_path / 'fakebin'}:{pathlib.Path(sys.executable).parent}:/usr/bin:/bin",
        "BUCKET": "gpu-bucket",
        "CLIP_REGION": "us-east-1",
        "CLIPS_SECONDS": "10",
        "INPUT": "clips",
        "SCENARIO_RUN": "",
        "LIST": "\n".join(clips),
        "SPEC_PY": str(ROOT / "scripts/transfer_spec.py"),
        "CW": str(tmp_path / "clip_window.py"),
        "SCN_DIR": str(tmp_path / "scenes"),
        "IN_DIR": str(tmp_path / "inputs"),
        "MANIFEST": str(tmp_path / "manifest.tsv"),
        "PRESETS": "real2real_snow",
        "NCLIP": "0",
        "CLIPS_WINDOW": "",
        "T_REC": str(rec),
        **({"FAKE_FAIL": fail} if fail else {}),
    }
    r = run_bash(script, env=run_env, capture_output=True, text=True, timeout=120)
    manifest = tmp_path / "manifest.tsv"
    ids = dict(x.split("\t")[:2] for x in manifest.read_text().splitlines()) if manifest.exists() else {}
    return r, rec.read_text().splitlines(), ids, log.read_text()


def _lake(ks, window: int = 4) -> dict[str, bytes]:
    """The mp4 and sidecar of the clips ks of drv-001's front camera."""
    out = {}
    for k in ks:
        side = {"t_start_ns": k * window * NS, "t_end_ns": (k + 1) * window * NS}
        out[key(k, window).removeprefix("s3://lake-bucket/")] = b"mp4"
        out[key(k, window).removeprefix("s3://lake-bucket/").removesuffix(".mp4") + ".json"] = json.dumps(side).encode()
    return out


def test_the_runner_reads_each_scene_and_records_each_clip_of_clips_apart_from_the_rest_of_its_scene(tmp_path):
    """A missing neighbour (404) ends the drive. A clip of CLIPS is its input clip:<id>, the other clips of its scene
    scene-clip:<id>. The first record of a location names it, so a clip of CLIPS inside
    another's scene keeps its clip: name."""
    long = key(0, window=20)
    r, records, ids, calls = _scenes(tmp_path / "ok", [key(4), key(5), long], {**_lake((3, 4, 5)), **_lake((0,), 20)})
    assert r.returncode == 0 and "list-objects-v2" not in calls, r.stdout + r.stderr  # a 404 needs no listing
    a, b, c = (ids[u] for u in (key(4), key(5), long))
    assert f"scene {a}: 10 s, 13-23 s of the drive, clips 000003-000005" in r.stdout
    window = next(x for x in records if x.startswith("param clips_window "))
    assert window.endswith(f"; {c}: {CW.as_is(long, 10)}") and "a scene never cuts a clip" in window
    first: dict[str, str] = {}
    for x in records:
        if x.startswith("input "):
            first.setdefault(x.split(" ")[1], x.split(" ")[2])
    assert first == {key(4): f"clip:{a}", key(5): f"clip:{b}", long: f"clip:{c}", key(3): f"scene-clip:{a}"}
    assert (tmp_path / "ok/inputs" / f"{a}.mp4").read_text() == "scene\n"


def test_every_clip_of_clips_gets_its_scene_when_ffmpeg_reads_its_standard_input(tmp_path):
    """The runner reads the clips of CLIPS from stdin, which ffmpeg reads too unless told not to."""
    r, _, ids, _ = _scenes(tmp_path / "two", [key(1), key(8)], _lake(range(10)), ffmpeg=FFMPEG_READS_STDIN)
    assert r.returncode == 0, r.stdout + r.stderr
    assert sorted(ids) == sorted([key(1), key(8)])
    assert all((tmp_path / "two/inputs" / f"{ids[u]}.mp4").read_text() == "scene\n" for u in ids)


def test_a_sidecar_read_that_fails_for_another_reason_stops_the_run_before_the_setup(tmp_path):
    """Only a missing sidecar ends the drive: a 404, or an error on a key that the listing does not hold (a 403
    without a list grant). Any other failure stops the run, never a shorter scene."""
    side = key(5).removesuffix(".mp4") + ".json"
    gone = key(6).removesuffix(".mp4") + ".json"
    for case, fail, ok in (
        ("both", side.removeprefix("s3://lake-bucket/"), False),  # the listing fails too
        ("there", f"cp {side}", False),  # the listing holds it
        ("gone", f"cp {gone}", True),  # the listing does not hold it
    ):
        r, records, _, calls = _scenes(tmp_path / case, [key(4)], _lake((3, 4, 5)), fail)
        assert "list-objects-v2" in calls, case
        if ok:
            assert r.returncode == 0 and "13-23 s of the drive" in r.stdout, (case, r.stdout + r.stderr)
        else:
            assert r.returncode == 1 and f"FAIL: cannot read {side}, a clip of the scene of {key(4)}" in r.stdout, case
            assert not any(x.startswith(("input ", "param clips_window")) for x in records), case


def test_the_run_page_plays_and_the_relaunch_counts_the_clips_of_clips_not_the_rest_of_their_scenes():
    ui = ui_namespace()
    doc = {
        "params": {},
        "inputs": [
            {"uri": key(4), "name": "clip:a"},
            {"uri": key(9), "name": "clip:b"},
            *({"uri": key(k), "name": "scene-clip:a"} for k in (3, 5)),
            *({"uri": key(k), "name": "scene-clip:b"} for k in (8, 10)),
        ],
    }
    prefix = L.run_prefix("transfer", L.new_run_id(ms=1_800_000_000_000, rnd=7), "artifacts")
    got = ui.input_videos(doc, "gpu", prefix, set(), {"lake-bucket": "lake", "gpu-bucket": "gpu"})
    assert got == {
        "videos": [{"b": "lake", "key": u.removeprefix("s3://lake-bucket/")} for u in (key(4), key(9))],
        "more": 0,
        "note": None,
    }
    (hint,) = [n for n in ui.relaunch("transfer", doc)["named"] if n["key"] == "CLIPS"]
    assert hint["note"] == "the run read 2 inputs under this folder"


def test_the_scene_rate_and_default_are_those_of_the_transfer_guard():
    assert CW.FPS == NCP.SV_FPS == S.TRANSFER_FPS
    runner = (ROOT / "scripts/run_transfer.sh").read_text()
    assert f'\nCLIPS_SECONDS="${{CLIPS_SECONDS:-{S.TRANSFER_SECONDS}}}"' in runner
    assert S.TRANSFER_SECONDS == NCP.SV_SECONDS


def test_the_launch_plan_names_the_scene_of_each_clip():
    from pipeline_cli.lib import launch as lib

    lines = lib.clip_window_notes({"CLIPS": f"{key(4)} s3://gpu-bucket/datasets/own/front.mp4"})
    assert lines[0].startswith("scene      10 s around each clip of the data lake (the default;")
    assert lines[1:] == [
        f"  {key(4)}: 10 s, 13-23 s of the drive, clips 000003-000005",
        "  s3://gpu-bucket/datasets/own/front.mp4: as it is (not a clip of the data lake)",
    ]
    assert "billing guard" not in lines[0]
    twenty = lib.clip_window_notes({"CLIPS": key(0), "CLIPS_SECONDS": "20"})
    assert twenty[0].endswith("; the billing guard adds 20 min per sample for its length")
    assert twenty[1] == f"  {key(0)}: 20 s, 0-20 s of the drive, clips 000000-000004"
    assert lib.clip_window_notes({"CLIPS": key(4), "CLIPS_SECONDS": "4"})[1].endswith(": the clip as it is")
    assert lib.clip_window_notes({"CLIPS": key(2, window=20)})[1] == f"  {key(2, window=20)}: " + CW.as_is(
        key(2, window=20), 10
    )
    # nothing for a value that the dry run refuses, or for --model cosmos3
    assert lib.clip_window_notes({}) == lib.clip_window_notes({"CLIPS": key(4), "CLIPS_SECONDS": "30"}) == []
    assert lib.clip_window_notes({"CLIPS": key(4), "TRANSFER_MODEL": "cosmos3"}) == []


def test_a_nurec_scene_around_a_clip_is_the_data_ncore_window_of_20_s_inside_the_drive():
    """recording.scene_window: the Transfer planner on clips.json, in whole seconds (the start rounded down). Its length
    is the default window of the NCore job."""
    from pipeline_cli.core import repo
    from pipeline_cli.lib import recording as R

    assert R.SCENE_S == repo.load("containers/recording/ncore_convert.py").WINDOW_S == 20
    every = range(20)  # 80 s
    win = R.scene_window(key(10), every)
    assert win == {"start_s": 32, "duration_s": 20, "end_s": 52, "first": 8, "last": 12}
    assert R.scene_window(key(0), every)["start_s"] == 0 and R.scene_window(key(19), every)["start_s"] == 60
    # without clips 6 and 7 the drive ends at 24 s
    assert R.scene_window(key(4), [*range(6), *range(8, 20)]) == {
        "start_s": 4,
        "duration_s": 20,
        "end_s": 24,
        "first": 1,
        "last": 5,
    }
    assert R.scene_window(key(3), [3, 4]) == {"start_s": 12, "duration_s": 8, "end_s": 20, "first": 3, "last": 4}
    # a 5 s window centres clip 4 (20-25 s) at 12.5 s: data ncore takes 12
    assert R.scene_window(key(4, window=5), range(10))["start_s"] == 12
    # the key without the plain form of the data lake, or a clip that clips.json lacks
    assert R.scene_window(key(4).replace("s3://lake-bucket/", ""), every) == win | {
        "start_s": 8,
        "end_s": 28,
        "first": 2,
        "last": 6,
    }
    assert R.scene_window(key(30), every) is None and R.scene_window("s3://gpu-bucket/datasets/a.mp4", every) is None


class _Aws:
    def region_of(self, where):
        return {"lake": "eu-central-1"}[where]


class _Reader:
    """The reads of search show's NuRec lines: drv-001 is NCore-ready, drv-002 is not."""

    aws = _Aws()
    verdicts = {
        "drv-001": {"verdict": "PASS", "ncore_ready": True},
        "drv-002": {"verdict": "PASS", "ncore_ready": False},
    }

    def bucket(self, where):
        return "lake-bucket"

    def drive_record(self, drive):
        return {"drive_id": drive, "source": "fleet"} if drive in self.verdicts else None

    def recording_verdict(self, drive, rec):
        return self.verdicts[drive]

    def check_key(self, where, key):
        assert where == "lake" and key.endswith("/window=4s/clips.json")

    def get_json(self, where, key, **_):
        return {"clips": [{"clip": k} for k in range(20)]}


def test_search_show_gives_a_hit_of_a_passed_recording_the_data_ncore_plan_of_its_scene(monkeypatch):
    """In the region that the search read, as the UI's clip page gives it. A PhysicalAI-AV hit gets none."""
    from pipeline_cli.core import hints
    from pipeline_cli.lib import search as lib
    from pipeline_cli.ui import app_runs

    monkeypatch.delenv("AWS_PROFILE", raising=False)

    def hit(k, drive="drv-001", source="fleet"):
        clip = L.clip_file(source, drive, k, "camera_front")
        return {"id": clip, "clip_s3": f"s3://lake-bucket/{clip}", "score": 0.5}

    pai = "physicalai-av-00000000-0000-4000-8000-000000000001"
    result = {
        "query": "rain",
        "mode": "vector",
        "k": 4,
        "hits": [hit(10), hit(2, "drv-002"), hit(0, pai, pai[:13]), hit(0)],
    }
    scenes = lib.hit_scenes(_Reader(), result)
    cmd = hints.cmd("data ncore", drive="drv-001", start_s=32, duration_s=20, src_region="eu-central-1")
    start = hints.cmd("data ncore", drive="drv-001", start_s=0, duration_s=20, src_region="eu-central-1")
    assert scenes == {
        1: f"nurec: {cmd}  (20 s around the hit, 32-52 s)",
        4: f"nurec: {start}  (20 s around the hit, 0-20 s)",
    }
    assert cmd == app_runs.RunPages.ncore_rerun(_Reader(), {"drive": "drv-001", "start_s": "32", "duration_s": "20"})
    lines = lib.format_result(result, scenes)
    assert f"    nurec: {cmd}  (20 s around the hit, 32-52 s)" in lines and "--yes" not in "\n".join(lines)
    assert lib.hit_scenes(_Reader(), {"hits": "x"}) == {}
