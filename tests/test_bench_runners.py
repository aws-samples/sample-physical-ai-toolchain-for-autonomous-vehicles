"""The Alpamayo bench runners: a training whose process raised ends in minutes, and a bench without a result fails."""

import re
import subprocess
import time

from helpers import ROOT, run_bash, write_exe


def test_an_sft_training_ends_when_its_log_has_a_traceback_and_does_not_grow(tmp_path):
    """scripts/alpamayo2edge_sft.sh. A slow training without an error runs on."""
    src = (ROOT / "scripts/alpamayo2edge_sft.sh").read_text()
    block = src[src.index(': > "$OUT/train.log"') : src.index("T_TRAIN=$((")]
    stubs = tmp_path / "bin"
    stubs.mkdir()
    write_exe(stubs, "timeout", 'shift; exec "$@"\n')
    write_exe(
        stubs,
        "torchrun",
        'echo "$FIRST_LINE"\nexec bash -c "exec -a alpamayo2edge_sft.train_hf sleep $TRAIN_S"\n',
        plain=True,
    )
    for first, secs, stopped in (("Traceback (most recent call last):", "120", True), ("step 1", "6", False)):
        out = tmp_path / f"out-{stopped}"
        out.mkdir()
        t = time.monotonic()
        r = run_bash(
            f'OUT={out} GPUS=1 CONFIG=c TRAIN_ARGS=(x)\n{block}\necho "rc=$RC"\n',
            capture_output=True,
            text=True,
            timeout=60,
            env={
                "PATH": f"{stubs}:/usr/bin:/bin",
                "TRAIN_POLL_S": "1",
                "TRAIN_STALL_S": "3",
                "FIRST_LINE": first,
                "TRAIN_S": secs,
            },
        )
        assert time.monotonic() - t < 40, r.stdout
        assert ("the runner ends it" in r.stdout) == stopped and ("rc=0" in r.stdout) != stopped, r.stdout + r.stderr


def test_the_super_bench_fails_when_a_mode_gave_no_result(tmp_path):
    """scripts/alpamayo2super_bench.sh: a mode's error other than out-of-memory fails the run."""
    src = (ROOT / "scripts/alpamayo2super_bench.sh").read_text()
    check = re.search(r"^  grep -q '\"ok\": true'.*?FAILED_MODES.*?$", src, re.S | re.M).group(0)
    for name, result, log, failed in (
        ("ok", '{"ok": true}', "", ""),
        ("oom", '{"ok": false}', "torch.OutOfMemoryError: CUDA out of memory", ""),
        ("bug", '{"ok": false}', "KeyError: x", " bug"),
        ("none", None, "", " none"),
    ):
        if result:
            (tmp_path / f"result2-{name}.json").write_text(result)
        (tmp_path / f"train2-{name}.log").write_text(log)
        r = subprocess.run(
            [
                "bash",
                "-c",
                'HOME="$1"; MODE="$2"; FAILED_MODES=""; eval "$3"; echo "[$FAILED_MODES]"',
                "_",
                str(tmp_path),
                name,
                check,
            ],
            capture_output=True,
            text=True,
        )
        assert r.stdout.strip() == f"[{failed}]", (name, r.stdout, r.stderr)
