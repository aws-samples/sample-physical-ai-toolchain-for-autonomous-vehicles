"""upload_videos() of scripts/run_alpasim.sh, with a fake `aws` on PATH. It follows no link."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import cfn
from helpers import load_module, run_bash, write_exe

RUNNER = cfn.REPO_ROOT / "scripts/run_alpasim.sh"
S3 = "s3://b/runs/alpasim/r"
# ffmpeg stub: logs its arguments, writes "h264" to its output (the last argument)
ENCODE = 'echo "$*" > "$CALLS.ffmpeg"; for a; do last="$a"; done; printf h264 > "$last"\n'
OVERLAY = "clipgt-028508ba_0a1b2c3d-0000_camera_front_wide_120fov_reasoning_overlay.mp4"


def _run(
    tmp: Path,
    caps: str = "",
    plugin: str = "0",
    ffmpeg: str | None = None,
    overlay: str = "0",
    install_rc: int = 0,
    aws: str = 'echo "aws $*" >> "$CALLS"\n',
    faststart: str = "/nonexistent/mp4_faststart.py",
) -> tuple[subprocess.CompletedProcess, list[str], list[str]]:
    """upload_videos() under the runner's shell flags."""
    stub = tmp / "stub"
    stub.mkdir(exist_ok=True)
    write_exe(stub, "aws", aws)
    write_exe(stub, "sudo", 'echo "sudo $*" >> "$CALLS.sudo"; exit 1\n')  # apt-get fails: ffmpeg is the stub or none
    write_exe(stub, "python3", f'exec "{sys.executable}" "$@"\n')  # mp4_faststart.py runs on the suite's Python
    if ffmpeg is not None:
        write_exe(stub, "ffmpeg", ffmpeg)
    calls, records = tmp / "calls.log", tmp / "records.log"
    calls.write_text("")
    records.write_text("")
    text = RUNNER.read_text()
    defaults = re.search(r"^VIDEO_MAX_BYTES=.*$", text, re.M).group(0)
    function = re.search(r"^upload_videos\(\) \{.*?^\}\n", text, re.S | re.M).group(0)
    # install_ffmpeg: <dir>/ffmpeg runs the ffmpeg stub, unless INSTALL_RC fails it
    script = (
        'set -uo pipefail\nphase() { echo "[PHASE] $*"; }; run_record() { echo "$*" >> "$RECORDS"; }\n'
        'install_ffmpeg() { echo "$*" >> "$CALLS.install"; [ "$INSTALL_RC" = 0 ] '
        '&& command -v ffmpeg >/dev/null && mkdir -p "$1" '
        '&& printf "#!/bin/bash\\nexec %q \\"\\$@\\"\\n" "$(command -v ffmpeg)" > "$1/ffmpeg" '
        '&& chmod +x "$1/ffmpeg"; }\n'
        f"PLUGIN=$1; REASONING_OVERLAY=$2; S3=$3; INSTALL_RC=$4\n{defaults}\n{function}{caps}\nupload_videos"
    )
    r = run_bash(
        script,
        plugin,
        overlay,
        S3,
        install_rc,
        cwd=tmp / "work",
        capture_output=True,
        text=True,
        timeout=60,
        env={
            "PATH": f"{stub}:/usr/bin:/bin:/usr/sbin:/sbin",
            "CALLS": str(calls),
            "RECORDS": str(records),
            "MP4_FASTSTART": faststart,  # the index-first copy (none by default)
        },
    )
    return r, calls.read_text().splitlines(), records.read_text().splitlines()


def _output(rel: str, data: bytes) -> str:
    """The run_record line of an uploaded video."""
    return f"output {S3}/videos/{rel} video:{rel} sha256:{hashlib.sha256(data).hexdigest()}"


def _rollout(
    tmp: Path,
    scene: str = "clipgt-028508ba",
    rollout: str = "0a1b2c3d-0000",
    name: str = "clipgt-028508ba_0a1b2c3d-0000_camera_front_wide_120fov_default.mp4",
    data: bytes = b"\x00\x00\x00\x18ftypmp42video",
) -> Path:
    d = tmp / "work/tutorial/rollouts" / scene / rollout
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_bytes(data)
    # AlpaSim's own layout: a relative link in aggregate/videos/all/
    agg = tmp / "work/tutorial/aggregate/videos/all"
    agg.mkdir(parents=True, exist_ok=True)
    (agg / name).symlink_to(os.path.relpath(d / name, agg))
    return d / name


def test_every_run_uploads_its_rollout_videos(tmp_path):
    data = b"\x00\x00\x00\x18ftypmp42" + b"x" * 1000
    video = _rollout(tmp_path, data=data)
    rel = video.relative_to(tmp_path / "work/tutorial/rollouts").as_posix()
    for plugin in ("0", "1"):
        r, calls, records = _run(tmp_path, plugin=plugin)
        assert r.returncode == 0, r.stderr
        real = os.path.realpath(video)
        assert calls == [
            f"aws s3 cp {real} {S3}/videos/{rel} --only-show-errors --no-follow-symlinks --content-type video/mp4"
        ]
        assert records == [_output(rel, data)]
        assert f"[PHASE] videos: 1 of 1 uploaded to {S3}/videos/" in r.stdout


def test_a_run_without_videos_says_so(tmp_path):
    (tmp_path / "a/work/tutorial/rollouts/clipgt-x/r1").mkdir(parents=True)
    r, calls, records = _run(tmp_path / "a")
    assert r.returncode == 0 and calls == [] and records == []
    assert "[PHASE] WARNING: no rollout video rendered" in r.stdout
    (tmp_path / "b/work/tutorial").mkdir(parents=True)
    r, calls, _ = _run(tmp_path / "b")
    assert calls == [] and "WARNING: no rollout video rendered (no tutorial/rollouts/)" in r.stdout


def test_links_never_reach_s3(tmp_path):
    """Plugin code can write tutorial/, so a link could upload a host file."""
    secret = tmp_path / "host/environ.mp4"
    secret.parent.mkdir()
    secret.write_bytes(b"AWS_SECRET")
    video = _rollout(tmp_path)
    scene = video.parent.parent
    (scene / "r-link").mkdir()
    (scene / "r-link/host.mp4").symlink_to(secret)
    (scene / "r-dir").symlink_to(secret.parent, target_is_directory=True)
    r, calls, _ = _run(tmp_path, plugin="1")
    assert r.returncode == 0, r.stderr
    assert len(calls) == 1 and calls[0].startswith(f"aws s3 cp {os.path.realpath(video)} "), calls
    assert "environ" not in "\n".join(calls)
    assert "WARNING: 1 symbolic link(s) named *.mp4 under tutorial/rollouts/: not followed" in r.stdout

    rollouts = tmp_path / "work/tutorial/rollouts"
    rollouts.rename(tmp_path / "elsewhere")
    rollouts.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    r, calls, records = _run(tmp_path, plugin="1")
    assert calls == [] and records == []
    assert "WARNING: tutorial/rollouts/ is a symbolic link: rollout videos not uploaded" in r.stdout


def test_unexpected_names_are_skipped_without_control_characters(tmp_path):
    _rollout(tmp_path, name="ok.mp4")
    _rollout(tmp_path, rollout="r2", name="bad\x1b[31m name.mp4")
    r, calls, _ = _run(tmp_path, plugin="1")
    assert r.returncode == 0, r.stderr
    assert len(calls) == 1 and "/videos/clipgt-028508ba/0a1b2c3d-0000/ok.mp4 " in calls[0], calls
    assert "rollout video clipgt-028508ba/r2/bad??31m?name.mp4 not uploaded (unexpected name or location)" in r.stdout
    assert "\x1b" not in r.stdout


def test_scene_key_names_upload(tmp_path):
    key = "clipgt-028508ba@t0=AUTO"
    video = _rollout(tmp_path, scene=key, name=f"{key}_0a1b2c3d_camera_front_wide_120fov_default.mp4")
    r, calls, _ = _run(tmp_path, plugin="1")
    assert r.returncode == 0, r.stderr
    rel = video.relative_to(tmp_path / "work/tutorial/rollouts").as_posix()
    assert len(calls) == 1 and f" {S3}/videos/{rel} " in calls[0], (calls, r.stdout)


def test_an_overlay_video_with_a_long_scene_name_is_converted(tmp_path):
    """The flattened scene, rollout and file names pass 255 bytes, so the converted copy needs a short name."""
    scene = "drive-20260101T000000Z-0s-60s-real2real_snow-own-scene-" + "x" * 34
    rid = "00000000-0000-1000-8000-000000000000"
    name = f"{scene}_{rid}_camera_front_wide_120fov_reasoning_overlay.mp4"
    _rollout(tmp_path, scene=scene, rollout=rid, name=name, data=b"mp4v")
    r, calls, records = _run(tmp_path, ffmpeg=ENCODE, overlay="1")
    assert r.returncode == 0 and "not converted" not in r.stdout, r.stdout + r.stderr
    assert _output(f"{scene}/{rid}/{name}", b"h264") in records


def test_size_limits_bound_the_upload(tmp_path):
    _rollout(tmp_path, rollout="r1", name="a.mp4", data=b"a" * 40)
    _rollout(tmp_path, rollout="r2", name="b.mp4", data=b"b" * 400)
    _rollout(tmp_path, rollout="r3", name="c.mp4", data=b"c" * 40)
    r, calls, records = _run(tmp_path, caps="VIDEO_MAX_BYTES=100 VIDEO_TOTAL_MAX_BYTES=60")
    assert r.returncode == 0, r.stderr
    assert "rollout video clipgt-028508ba/r2/b.mp4 not uploaded (400 bytes, over the size limit)" in r.stdout
    assert "rollout video clipgt-028508ba/r3/c.mp4 not uploaded (40 bytes, over the size limit)" in r.stdout
    assert len(calls) == 1 and "/r1/a.mp4 " in calls[0] and len(records) == 1
    assert "[PHASE] videos: 1 of 3 uploaded" in r.stdout


def test_a_failed_upload_is_reported_and_not_recorded(tmp_path):
    _rollout(tmp_path, name="a.mp4")
    r, _, records = _run(tmp_path, aws="exit 1\n")
    assert "WARNING: rollout video clipgt-028508ba/0a1b2c3d-0000/a.mp4: upload failed (S3 error above)" in r.stdout
    assert records == [] and "WARNING: 1 rollout video(s) found, none uploaded" in r.stdout
    assert "no rollout video rendered" not in r.stdout


def test_runner_uploads_videos_after_the_plugin_stop_and_before_post_eval():
    """No plugin container runs while upload_videos reads tutorial/. The call is top level, so every run makes it."""
    text = RUNNER.read_text()
    stop, post = text.index("driver_plugin_stop || exit 1"), text.index('driver_plugin_post_eval "$PWD/tutorial"')
    # the definition and every call, also one inside a line, sit between the two
    assert "\nupload_videos\n" in text and stop < text.index("upload_videos") and text.rindex("upload_videos") < post


def test_a_reasoning_overlay_video_is_uploaded_as_h264(tmp_path):
    """Browsers cannot play OpenCV's mp4v. A failed conversion goes up as rendered, with a warning."""
    _rollout(tmp_path)
    _rollout(tmp_path, name=OVERLAY, data=b"mp4v")
    rel = f"clipgt-028508ba/0a1b2c3d-0000/{OVERLAY}"
    r, calls, records = _run(tmp_path, ffmpeg=ENCODE, overlay="1")
    assert r.returncode == 0, r.stderr
    args = (tmp_path / "calls.log.ffmpeg").read_text()
    assert "-c:v libx264" in args and "-pix_fmt yuv420p" in args and "-movflags +faststart" in args
    assert " -protocol_whitelist file -f mov,mp4,m4a,3gp,3g2,mj2 -i " in args  # local files, the one MP4 demuxer
    up = next(c for c in calls if f" {S3}/videos/{rel} " in c)
    assert not up.startswith(f"aws s3 cp {os.path.realpath(tmp_path)}"), up  # the converted copy, not the rendered file
    assert _output(rel, b"h264") in records
    r, calls, records = _run(tmp_path, ffmpeg="exit 1\n", overlay="1")
    assert f"[PHASE] WARNING: rollout video {rel}: not converted to H.264" in r.stdout
    assert _output(rel, b"mp4v") in records
    # install_ffmpeg once. apt-get only when that install fails
    assert (tmp_path / "calls.log.install").read_text().count("\n") == 2 and not (tmp_path / "calls.log.sudo").exists()
    r, calls, records = _run(tmp_path, ffmpeg=ENCODE, overlay="1", install_rc=1)
    assert "[PHASE] WARNING: no static FFmpeg" in r.stdout  # then the ffmpeg on PATH (apt's) converts it
    assert _output(rel, b"h264") in records


def test_the_host_decodes_a_rollout_video_only_for_the_reasoning_view(tmp_path):
    """A container can write a *_reasoning_overlay.mp4: without REASONING_OVERLAY=1 no ffmpeg reads it."""
    _rollout(tmp_path, name=OVERLAY, data=b"mp4v")
    r, _, records = _run(tmp_path, ffmpeg=ENCODE)
    assert r.returncode == 0 and not (tmp_path / "calls.log.ffmpeg").exists(), r.stdout + r.stderr
    assert _output(f"clipgt-028508ba/0a1b2c3d-0000/{OVERLAY}", b"mp4v") in records


FASTSTART = cfn.REPO_ROOT / "scripts/mp4_faststart.py"


def _moov_last_mp4(path: Path, frames: int = 20) -> None:
    """An H.264 mp4 as upstream writes it: the index (moov) after the frames (mdat)."""
    av, np = pytest.importorskip("av"), pytest.importorskip("numpy")
    with av.open(str(path), "w", format="mp4") as c:
        s = c.add_stream("libx264", rate=10)
        s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
        for i in range(frames):
            for p in s.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), i * 10, np.uint8), format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


def _boxes(data: bytes) -> list[bytes]:
    out, at = [], 0
    while at + 8 <= len(data):
        size = int.from_bytes(data[at : at + 4], "big")
        out.append(data[at + 4 : at + 8])
        at += size if size >= 8 else len(data)
    return out


def _faststart(src: Path, dst: Path) -> int:
    return load_module("mp4_faststart", FASTSTART).main(["mp4_faststart.py", str(src), str(dst)])


def test_mp4_faststart_moves_the_index_first_and_keeps_every_frame(tmp_path):
    """A file with its index first, or not an mp4, is left: exit 3, no output."""
    av = pytest.importorskip("av")
    src, out = tmp_path / "in.mp4", tmp_path / "out.mp4"
    _moov_last_mp4(src)
    before = _boxes(src.read_bytes())
    assert before.index(b"mdat") < before.index(b"moov")
    assert _faststart(src, out) == 0
    after = _boxes(out.read_bytes())
    assert after.index(b"moov") < after.index(b"mdat") and sorted(after) == sorted(before)

    def frames(p: Path) -> list[bytes]:
        with av.open(str(p)) as c:
            return [f.to_ndarray(format="gray").tobytes() for f in c.decode(video=0)]

    assert frames(out) == frames(src) and len(frames(out)) == 20
    # a last moov of size 0 ("to the end of the file") moves with its real size
    data = bytearray(src.read_bytes())
    at = data.rindex(b"moov") - 4
    data[at : at + 4] = b"\x00\x00\x00\x00"
    (tmp_path / "zero.mp4").write_bytes(data)
    assert _faststart(tmp_path / "zero.mp4", tmp_path / "zero-first.mp4") == 0
    assert _boxes((tmp_path / "zero-first.mp4").read_bytes()) == after  # moov does not run over mdat
    assert frames(tmp_path / "zero-first.mp4") == frames(src)
    (tmp_path / "junk.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42video")
    for left in (out, tmp_path / "junk.mp4"):
        assert _faststart(left, tmp_path / "again.mp4") == 3 and not (tmp_path / "again.mp4").exists()


def test_a_rollout_video_goes_up_with_its_index_first(tmp_path):
    """No FFmpeg on the host reads it. A file that the tool leaves goes up as rendered, without a warning."""
    src, first = tmp_path / "src.mp4", tmp_path / "first.mp4"
    _moov_last_mp4(src)
    assert _faststart(src, first) == 0
    video = _rollout(tmp_path, data=src.read_bytes())
    rel = video.relative_to(tmp_path / "work/tutorial/rollouts").as_posix()
    r, calls, records = _run(tmp_path, ffmpeg=ENCODE, faststart=str(FASTSTART))
    assert r.returncode == 0 and not (tmp_path / "calls.log.ffmpeg").exists(), r.stdout + r.stderr
    assert records == [_output(rel, first.read_bytes())]
    assert not calls[0].startswith(f"aws s3 cp {os.path.realpath(video)} "), calls  # the copy, not the rendered file
    data = b"\x00\x00\x00\x18ftypmp42video"
    video.write_bytes(data)
    r, calls, records = _run(tmp_path, faststart=str(FASTSTART))
    assert records == [_output(rel, data)] and "WARNING" not in r.stdout, r.stdout
