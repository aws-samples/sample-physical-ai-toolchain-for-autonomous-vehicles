"""sim-auto-drive: the guardrail worker fails closed, the FlashDreams server binds loopback only
(docs/design/generative-simulation.md D17, D18)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from helpers import load_module, popen_python
from pipeline_cli.lib import desktop
from pipeline_cli.core.errors import BadKey

ROOT = Path(__file__).resolve().parent.parent
LIB = ROOT / "scripts/desktop/lib"
GUARD = LIB / "sim_auto_guard.py"
drive = load_module("sim_auto_drive", LIB / "sim_auto_drive.py")

STAND_IN = """
import numpy as np
FAIL = {fail!r}
if FAIL == "import": print("Error reading file custom/a.txt: denied")  # a word list read at the import
class Runner: pass
def create_text_guardrail_runner(offload_model_to_cpu=False, *, raise_on_error=False):
    if FAIL == "runner": raise RuntimeError("no model")
    if FAIL == "lists": print("Error reading file custom/a.txt: denied")
    return Runner()
def create_video_guardrail_runner(offload_model_to_cpu=False):
    return Runner()
def run_text_guardrail(prompt, runner):
    print("text guardrail: checked")  # a log line of every text check
    if "boom" in prompt: raise RuntimeError("check failed")
    if "qwen" in prompt:  # a FAIL_LINES line, then True
        print("Unexpected error occurred when running Qwen3Guard guardrail: x")
        return True
    return "unsafe" not in prompt
def run_video_guardrail(frames, runner):
    # a TEXT_FAIL_LINES line during a frames check, which does not count there
    print("Error reading file custom/b.txt: denied")
    if frames[0, 0, 0, 0] == 5:
        print("No postprocessors found, returning original frames")
        return frames
    if frames[0, 0, 0, 0] == 7: return None
    if frames[0, 0, 0, 0] == 9: return frames[:, :1]
    return np.zeros_like(frames)
"""


def start(tmp_path: Path, fail: str = "") -> subprocess.Popen:
    stand_in = tmp_path / "presets.py"
    stand_in.write_text(STAND_IN.format(fail=fail))
    return popen_python(GUARD, "--presets-module", stand_in, stdin=subprocess.PIPE, stdout=subprocess.PIPE)


def test_the_worker_passes_only_what_the_checks_pass(tmp_path):
    g = drive.Guard(start(tmp_path))
    try:
        assert [g.text(t) for t in ("a quiet street", "unsafe text", "boom")] == ["pass", "blocked", "error"]
        frames = np.full((2, 4, 6, 3), 200, dtype=np.uint8)
        assert not g.frames(frames).any()  # the stand-in's "blur"
        for first in (7, 9):  # None is blocked, a changed shape is an error
            frames[0, 0, 0, 0] = first
            with pytest.raises(drive.GuardError):
                g.frames(frames)
    finally:
        g.close()


def test_the_worker_stops_without_its_runners(tmp_path):
    proc = start(tmp_path, fail="runner")
    with pytest.raises(drive.GuardError):
        drive.Guard(proc)
    assert proc.wait(timeout=30) == 2


def test_a_check_that_the_framework_logs_as_not_run_in_full_is_an_error(tmp_path):
    """A FAIL line of the framework's log is an error: for a text, that verdict and every later one. For frames, a line
    of VIDEO_FAIL_LINES."""
    g = drive.Guard(start(tmp_path))
    try:
        assert g.text("a quiet street") == "pass"
        assert [g.text(t) for t in ("qwen text", "a quiet street")] == ["error", "error"]
    finally:
        g.close()
    g = drive.Guard(start(tmp_path))
    try:
        frames = np.full((1, 2, 2, 3), 200, dtype=np.uint8)
        frames[0, 0, 0, 0] = 5
        with pytest.raises(drive.GuardError):
            g.frames(frames)
    finally:
        g.close()


@pytest.mark.parametrize("fail", ["lists", "import"])
def test_the_worker_stops_when_a_word_list_did_not_load(tmp_path, fail):
    """At the text runner's start or at the framework's import: no ready, exit 2."""
    proc = start(tmp_path, fail=fail)
    with pytest.raises(drive.GuardError):
        drive.Guard(proc)
    assert proc.wait(timeout=30) == 2


def test_a_text_after_frames_still_passes(tmp_path):
    """A TEXT_FAIL_LINES line of a frames check never joins the next text check's log, as in a second session of the
    renderer."""
    g = drive.Guard(start(tmp_path))
    try:
        frames = np.full((1, 2, 2, 3), 200, dtype=np.uint8)
        assert g.text("a quiet street") == "pass"
        assert not g.frames(frames).any()
        assert [g.text("a quiet street"), g.text("rain at dusk")] == ["pass", "pass"]
    finally:
        g.close()


def test_the_fail_lines_are_those_of_the_text_check():
    guard = load_module("sim_auto_guard", GUARD)
    text_guard = load_module("text_guard_lines", ROOT / "scripts/cosmos3/text_guard.py")
    assert guard.TEXT_FAIL_LINES == text_guard.FAIL_LINES
    assert not set(guard.VIDEO_FAIL_LINES) & set(guard.TEXT_FAIL_LINES)


def test_the_worker_calls_the_framework_checks():
    guard = load_module("sim_auto_guard", GUARD)
    iface = json.loads((ROOT / "scripts/cosmos3/framework-interface.json").read_text())
    assert (guard.TEXT_CHECK, guard.VIDEO_CHECK) == (iface["text_check"], iface["video_check"])


def test_every_text_of_the_scene_is_checked_and_an_empty_scene_is_refused():
    sample = {
        "prompt": "rain at dusk",
        "multiview": {"views": [{"caption": "a wet road"}, {"caption": "rain at dusk"}]},
    }
    assert drive.scene_texts(sample) == ["rain at dusk", "a wet road"]
    with pytest.raises(drive.GuardError):
        drive.scene_texts({"prompt": " "})


def test_the_server_binds_loopback_with_the_guarded_window_and_no_prompt():
    argv = drive.runner_argv(Path("/s"), 4, 8092, "/c/index.json", no_ui=True)
    assert argv[:7] == [drive.APP, "--mode", drive.MODE, "--host", "127.0.0.1", "--port", "8092"]
    assert "--prompt" not in argv and argv[-1] == "--no-ui"


def test_desktop_open_words():
    assert desktop.sim_auto_words(["4", "rain"])[0] == ["--scene", "rain", "--views", "4"]
    with pytest.raises(BadKey):
        desktop.sim_auto_words(["--prompt"])
