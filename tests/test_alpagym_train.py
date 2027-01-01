"""scripts/run_alpagym.sh: the training watcher and the step count."""

import os
import time

from helpers import ROOT, run_bash

FAKE_UV = """#!/bin/bash
# A training that logs a failed process and keeps running
echo "[cosmos] 2026-01-01 00:00:00,000 - cosmos - ERROR - Process 2 failed with return code 1"
sleep 300 & echo $! > "$T_DIR/child.pid"
wait
"""
# GNU timeout is not on every developer machine: this one runs the command
FAKE_TIMEOUT = """#!/bin/bash
while [ "${1#-}" != "$1" ]; do shift 2; done
shift
exec "$@"
"""


def test_a_failed_cosmos_rl_process_ends_the_training_in_seconds(tmp_path):
    src = (ROOT / "scripts/run_alpagym.sh").read_text()
    start = src.index(": > $WORK/train.log")
    end = src.index("kill $TRAIN_WATCH 2>/dev/null\n", start) + len("kill $TRAIN_WATCH 2>/dev/null\n")
    block = src[start:end].replace("sleep 20", "sleep 1")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, text in (("uv", FAKE_UV), ("timeout", FAKE_TIMEOUT)):
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    # The left process holds tee's input: end it, so that tee closes its output
    script = 'WORK=$1; ARGS=(x); export T_DIR=$1 PATH="$2:$PATH"\n' + block
    script += 'echo "rc=$RC"; kill "$(cat "$T_DIR/child.pid")" 2>/dev/null\n'
    t0 = time.monotonic()
    try:
        r = run_bash(script, tmp_path, bin_dir, capture_output=True, text=True, timeout=60)
    finally:
        pid = tmp_path / "child.pid"
        if pid.exists():
            try:
                os.kill(int(pid.read_text()), 15)
            except ProcessLookupError:
                pass
    assert time.monotonic() - t0 < 30, r.stdout + r.stderr
    assert "the runner stops the training" in r.stdout and "rc=0" not in r.stdout, r.stdout + r.stderr
    assert "failed with return code 1" in (tmp_path / "train.log").read_text()


def test_the_steps_that_are_asked_for_do_not_end_with_the_scenes(tmp_path):
    """cosmos-rl makes min(max_num_steps, scenes x n_generation x epochs) steps: with 1 epoch, 30 steps on one scene
    would be 2."""
    lines = (ROOT / "scripts/run_alpagym.sh").read_text().splitlines()
    line = next(x for x in lines if x.startswith('[ -n "$STEPS" ] && ARGS+='))
    for steps, want in (("30", "cosmos.train.max_num_steps=30 cosmos.train.num_epochs=30"), ("", "")):
        r = run_bash(
            f'STEPS={steps}; ARGS=()\n{line}\necho "${{ARGS[*]-}}"\n', capture_output=True, text=True, timeout=30
        )
        assert r.stdout.strip() == want, r.stdout + r.stderr
