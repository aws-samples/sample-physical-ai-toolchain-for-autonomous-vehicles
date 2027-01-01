"""Spot resume helper (scripts/resume.{py,sh}), offline: a checkpoint set is uploaded before its pointer names it."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time

import pytest

import cfn
from helpers import code_only, fake_aws_cli, load_module
from runners import RUNNERS
from stacks.sfn_runner import stages

ROOT = cfn.REPO_ROOT
rs = load_module("resume", ROOT / "scripts/resume.py")
rc = load_module("run_catalog_resume", ROOT / "scripts/run_catalog.py")
DIGEST = "sha256:" + "1" * 64
ROWS = [
    ("request", "CLIP_ID=c1"),
    ("request", "CAMERAS=a,b"),
    ("request", "EPOCHS="),
    ("images", DIGEST),  # the ID of the NuRec run image
    ("inputs", "rev:" + "a" * 40),
]
OTHER = [("request", "CAMERAS=a") if r == ("request", "CAMERAS=a,b") else r for r in ROWS]  # another request
# made-up run IDs of one day (dt=2027-01-15)
R1, R2, R3, R4, R5, R6, R7, R8, R9, RA, RB = (f"01mcc5rm{n:018x}" for n in range(1, 12))


@pytest.fixture()
def s3(tmp_path, monkeypatch):
    env, root, log = fake_aws_cli(tmp_path)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    for k in ("RUN_ATTEMPT", "AWS_BATCH_JOB_ATTEMPT", "FAKE_FAIL"):
        monkeypatch.delenv(k, raising=False)
    return root / "gpu-bucket", log


def _file(path, data: bytes, age: float = 120):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    t = time.time() - age
    os.utime(path, (t, t))
    return path


def _work(tmp_path, run: str, rows=ROWS) -> rs.Work:
    w = rs.Work(str(tmp_path / f"work-{run}"), f"s3://gpu-bucket/{rc.L.run_prefix('nurec', run)}")
    w.dump("identity.json", rs.identity(rows))
    return w


def _dir(bucket, run: str, stage: str = "nurec"):
    return bucket / rc.L.run_prefix(stage, run)


def _saved(bucket, run: str, rows=ROWS, **over) -> dict:
    """A run's saved state with one phase (aux/) whose file is in S3."""
    _file(_dir(bucket, run) / "aux/seq.aux.zarr.itar", b"aux")
    state = {
        **rs.new_state("nurec", run, 1, rs.identity(rows)),
        "phases": {"aux": {"prefix": "aux/", "files": [["seq.aux.zarr.itar", 3]]}},
        **over,
    }
    _file(_dir(bucket, run) / "resume/state.json", json.dumps(state).encode())
    return state


def test_identity_matches_only_the_same_parts(s3):
    bucket, _ = s3
    _file(bucket / "datasets/scene/seq.json", b"{}")
    rows = ROWS + [("inputs", rs.fingerprint("s3://gpu-bucket/datasets/scene/"))]
    saved = rs.identity(rows)
    assert rs.identity(list(reversed(rows)))["sha256"] == saved["sha256"]  # order does not matter
    assert rs.fresh_reason(saved, rs.identity(list(reversed(rows)))) is None
    assert saved["complete"] and saved["request"] == {"CLIP_ID": "c1", "CAMERAS": "a,b", "EPOCHS": ""}
    other = [("request", "CAMERAS=a") if r == ("request", "CAMERAS=a,b") else r for r in rows]
    assert rs.fresh_reason(saved, rs.identity(other)) == "identity differs: request (CAMERAS)"
    _file(bucket / "datasets/scene/added.zarr.itar", b"x")  # the dataset prefix changed
    grown = rows[:-1] + [("inputs", rs.fingerprint("s3://gpu-bucket/datasets/scene/"))]
    assert rs.fresh_reason(saved, rs.identity(grown)) == "identity differs: inputs"
    # an unresolved part (an image without a digest, a listing that failed) never matches
    assert rs.fresh_reason(saved, rs.identity(rows + [("images", "")])) == "identity incomplete: images"
    assert rs.fingerprint("s3://gpu-bucket/datasets/none/") == ""


def test_a_checkpoint_set_is_named_only_after_it_is_in_s3(s3, tmp_path, monkeypatch):
    bucket, log = s3
    w = _work(tmp_path, R2)
    w.dump("state.json", rs.new_state("nurec", R2, 1, rs.identity(ROWS)))
    out = tmp_path / "out"
    _file(out / "config/parsed.yaml", b"cfg")
    _file(out / "checkpoints/epoch=0-step=100.ckpt", b"A" * 100)
    _file(out / "checkpoints/writing.ckpt", b"PK\x03\x04 no end record")  # a zip still being written
    _file(out / "checkpoints/newest.ckpt", b"B", age=0)  # inside the quiet period
    args = {"root": str(out), "pattern": "checkpoints/*.ckpt", "with_dir": "config", "since": 0}
    pointer = _dir(bucket, R2) / "resume/state.json"

    first = rs.save(w, trigger="interval", **args)
    assert first["bytes"] == 103, first
    set1 = json.loads(pointer.read_text())["set"]
    assert (set1["checkpoint"], set1["step"]) == ("checkpoints/epoch=0-step=100.ckpt", 100)
    calls = log.read_text().splitlines()
    uploads = [i for i, c in enumerate(calls) if c.startswith("s3 cp") and "/resume/sets/" in c]
    named = [i for i, c in enumerate(calls) if c.startswith("s3 cp") and c.split()[3].endswith("resume/state.json")]
    assert uploads and named and max(uploads) < min(named), "the pointer is written after every file of its set"
    assert rs.save(w, trigger="interval", **args) == {"skipped": "unchanged"}

    # the old set is emptied, never deleted
    _file(out / "checkpoints/epoch=1-step=200.ckpt", b"C" * 200, age=90)
    second = rs.save(w, trigger="notice", **args)
    set2 = json.loads(pointer.read_text())["set"]
    assert set2["tag"] == second["tag"] != set1["tag"] and set2["step"] == 200
    assert (_dir(bucket, R2) / f"{set1['prefix']}checkpoints/epoch=0-step=100.ckpt").read_bytes() == b""
    kept = _dir(bucket, R2) / f"{set2['prefix']}checkpoints/epoch=1-step=200.ckpt"
    assert kept.read_bytes() == b"C" * 200

    # an upload cut short leaves the pointer and its set as they were
    _file(out / "checkpoints/epoch=2-step=300.ckpt", b"D" * 300, age=80)
    monkeypatch.setenv("FAKE_FAIL", "step=300.ckpt s3://")  # the upload only
    assert "failed" in rs.save(w, trigger="interval", **args)
    monkeypatch.delenv("FAKE_FAIL")
    assert json.loads(pointer.read_text())["set"]["tag"] == set2["tag"] and kept.read_bytes() == b"C" * 200

    # a changed object is refused and nothing is left behind
    kept.write_bytes(b"short")
    dest = tmp_path / "restore"
    assert "not 200 bytes" in rs.restore(w, "set", str(dest))
    assert not [p for p in dest.rglob("*") if p.is_file()]
    assert not [c for c in log.read_text().splitlines() if c.startswith(("s3 rm", "s3 mv")) or "delete" in c]


def test_a_notice_waits_for_a_checkpoint_that_is_too_new(s3, tmp_path, monkeypatch, capsys):
    """An interruption notice comes once, so the loop tries again at each tick until the quiet period is over."""
    bucket, _log = s3
    w = _work(tmp_path, R3)
    w.dump("state.json", rs.new_state("nurec", R3, 1, rs.identity(ROWS)))
    ckpt = _file(tmp_path / "out/checkpoints/last.ckpt", b"A" * 100, age=0)
    ticks = []

    class Stop(Exception):
        pass

    real_sleep = time.sleep

    def tick(s):
        if s != rs.TICK_S:  # the wait of subprocess also polls with short sleeps
            return real_sleep(s)
        ticks.append(1)
        if len(ticks) == 1:
            w.dump("notice.json", {"action": "terminate"})
        elif len(ticks) == 3:
            _file(ckpt, b"A" * 100, age=rs.QUIET_S + 1)
        elif len(ticks) == 6:
            raise Stop

    monkeypatch.setattr(rs.time, "sleep", tick)
    args = {"root": str(tmp_path / "out"), "pattern": "checkpoints/*.ckpt", "with_dir": "", "since": 0}
    with pytest.raises(Stop):
        rs.loop(w, False, args, 3600)
    saved = json.loads((_dir(bucket, R3) / "resume/state.json").read_text())["set"]
    out = capsys.readouterr().out
    assert saved["checkpoint"] == "checkpoints/last.ckpt"
    assert out.count(rs.NO_CHECKPOINT) == 1 and out.count("[resume] saved") == 1, out


def test_a_directory_checkpoint_is_saved_whole_once_its_markers_exist(s3, tmp_path):
    """cosmos-rl and transformers write a checkpoint as a directory. It counts only when every marker glob matches
    inside it, at any depth under `**`."""
    bucket, _ = s3
    w = _work(tmp_path, R9)
    w.dump("state.json", rs.new_state("nurec", R9, 1, rs.identity(ROWS)))
    out = tmp_path / "gym"
    step = out / "tmp/runs/r/cosmos/t/checkpoints/step_20/policy"
    _file(step / "model_rank_0.pth", b"M" * 10)
    _file(step / "cosmos_config", b"cfg")
    args = {
        "root": str(out),
        "pattern": "tmp/runs/**/checkpoints/step_*/policy",
        "with_dir": "",
        "since": 0,
        "require": ["cosmos_config", ".rank_*_complete"],
    }
    assert rs.save(w, trigger="interval", **args) == {"skipped": "no complete checkpoint yet"}  # rank marker missing
    assert rs.save(w, trigger="interval", **{**args, "require": []}) == {"skipped": "no complete checkpoint yet"}
    _file(step / ".rank_0_complete", b"")
    saved = rs.save(w, trigger="interval", **args)
    assert saved["bytes"] == 13, saved
    rel = "tmp/runs/r/cosmos/t/checkpoints/step_20/policy"
    s = json.loads((_dir(bucket, R9) / "resume/state.json").read_text())["set"]
    assert s["checkpoint"] == rel and sorted(f for f, _ in s["files"]) == [
        f"{rel}/.rank_0_complete",
        f"{rel}/cosmos_config",
        f"{rel}/model_rank_0.pth",
    ]
    assert rs.save(w, trigger="interval", **args) == {"skipped": "unchanged"}
    assert rs.restore(w, "set", str(tmp_path / "restored")) is None
    assert (tmp_path / "restored" / rel / "model_rank_0.pth").read_bytes() == b"M" * 10


def test_an_attempt_continues_only_its_own_run_and_identity(s3, tmp_path):
    bucket, _ = s3
    assert rs.begin(_work(tmp_path, R2), "nurec", R2, rs.identity(ROWS))["fresh"] == "no saved state"
    _saved(bucket, R2)
    out = rs.begin(_work(tmp_path, R2), "nurec", R2, rs.identity(ROWS))
    assert (out["source"], out["have"], out["fresh"]) == ("own", "aux", "")
    # the stale pointer is emptied before its sets
    _file(_dir(bucket, R2) / "resume/sets/a1-x/checkpoints/last.ckpt", b"old")
    out = rs.begin(_work(tmp_path, R2, OTHER), "nurec", R2, rs.identity(OTHER))
    assert (out["source"], out["fresh"]) == ("none", "identity differs: request (CAMERAS)")
    assert (_dir(bucket, R2) / "resume/state.json").read_bytes() == b""
    assert (_dir(bucket, R2) / "resume/sets/a1-x/checkpoints/last.ckpt").read_bytes() == b""
    # another run or a key outside the run's prefix is an error, never "nothing to resume"
    for over in (
        {"run_id": R8},
        {"phases": {"aux": {"prefix": f"../{R8}/aux/", "files": [["x", 1]]}}},
    ):
        _saved(bucket, R2, **over)
        with pytest.raises(rs.Refused):
            rs.begin(_work(tmp_path, R2), "nurec", R2, rs.identity(ROWS))
    # a phase is recorded only when every local file is in S3 with its size
    w = _work(tmp_path, R4)
    rs.begin(w, "nurec", R4, rs.identity(ROWS))
    _file(tmp_path / "aux4/seq.aux.zarr.itar", b"aux")
    assert "not uploaded" in rs.phase(w, "aux", "aux/", str(tmp_path / "aux4"))
    _file(_dir(bucket, R4) / "aux/seq.aux.zarr.itar", b"aux")
    _file(tmp_path / "aux4/raw/scratch.ply", b"not uploaded")
    assert "raw/scratch.ply" in rs.phase(w, "aux", "aux/", str(tmp_path / "aux4"))
    assert rs.phase(w, "aux", "aux/", str(tmp_path / "aux4"), ["seq.aux.zarr.itar"]) is None
    assert json.loads((_dir(bucket, R4) / "resume/state.json").read_text())["phases"]["aux"]["files"] == [
        ["seq.aux.zarr.itar", 3]
    ]


def test_resume_from_seeds_the_runs_own_state(s3, tmp_path):
    bucket, _ = s3
    theirs = _saved(bucket, R1)
    out = rs.begin(_work(tmp_path, R3), "nurec", R3, rs.identity(ROWS), R1)
    assert (out["source"], out["have"]) == ("from", "aux")
    mine = json.loads((_dir(bucket, R3) / "resume/state.json").read_text())
    assert (mine["run_id"], mine["resumed_from"], mine["phases"]) == (R3, R1, theirs["phases"])
    assert (_dir(bucket, R3) / "aux/seq.aux.zarr.itar").read_bytes() == b"aux"  # copied into its own prefix
    # the next attempt of R3 continues its own state: RESUME_FROM does not count
    assert rs.begin(_work(tmp_path, R3), "nurec", R3, rs.identity(ROWS), R1)["source"] == "own"
    with pytest.raises(rs.Refused, match="identity differs"):
        rs.begin(_work(tmp_path, R5, OTHER), "nurec", R5, rs.identity(OTHER), R1)
    (_dir(bucket, R1) / "resume/state.json").write_bytes(b"")  # released after it succeeded
    with pytest.raises(rs.Refused, match="no saved state"):
        rs.begin(_work(tmp_path, R6), "nurec", R6, rs.identity(ROWS), R1)


def test_resume_from_finds_the_run_of_another_day(s3, tmp_path):
    """RESUME_FROM names a run, not a sibling folder. The parent record gets that run's folder."""
    bucket, _ = s3
    day1, day3 = rc.L.new_run_id(ms=1_700_000_000_000), rc.L.new_run_id(ms=1_700_200_000_000)
    old, mine = rc.L.run_prefix("nurec", day1), rc.L.run_prefix("nurec", day3)
    assert old.split("/")[2] != mine.split("/")[2]  # two dt=
    state = {
        **rs.new_state("nurec", day1, 1, rs.identity(ROWS)),
        "phases": {"aux": {"prefix": "aux/", "files": [["seq.aux.zarr.itar", 3]]}},
    }
    _file(bucket / f"{old}aux/seq.aux.zarr.itar", b"aux")
    _file(bucket / f"{old}resume/state.json", json.dumps(state).encode())
    out = rs.begin(rs.Work(str(tmp_path / "w-1"), f"s3://gpu-bucket/{mine}"), "nurec", day3, rs.identity(ROWS), day1)
    assert (out["source"], out["from_uri"]) == ("from", f"s3://gpu-bucket/{old}")
    assert (bucket / f"{mine}aux/seq.aux.zarr.itar").read_bytes() == b"aux"  # copied into its own folder
    # a run URI that is no run folder is refused before any read
    with pytest.raises(rs.Refused, match="not the run folder"):
        rs.begin(rs.Work(str(tmp_path / "w-x"), f"s3://gpu-bucket/runs/nurec/{R7}/"), "nurec", R7, rs.identity(ROWS))


def test_an_alpamayo_sft_bench_continues_only_the_checkpoint_of_the_run_that_it_names(s3, tmp_path):
    """A resume is a new run that names the interrupted one (RESUME_FROM, from the launch tag AlpamayoResumeFrom)."""
    bucket, _ = s3
    # without resume_begin or a check of RESUME_FROM, the bench trains from the start and saves no checkpoint
    for path in (p for p, row in RUNNERS.items() if row["sft"]):
        code = code_only((ROOT / path).read_text())
        family = re.escape(RUNNERS[path]["family"])
        assert re.search(rf'\bresume_begin {family} "?\$\{{?RUN_ID\b', code), f"{path}: resume_begin not called"
        args = re.findall(r"\bresume_check\b(.*)", code)
        assert args and all(re.match(r' +"?\$\{?RESUME_FROM\b', a) for a in args), f"{path}: RESUME_FROM not checked"
    old = rc.L.new_run_id(ms=1_700_000_000_000)
    folder = rc.L.run_prefix("alpamayo15", old)
    ckpt = "checkpoint-10/trainer_state.json"
    state = {
        **rs.new_state("alpamayo15", old, 1, rs.identity(ROWS)),
        "set": {"prefix": "resume/sets/s1/", "tag": "s1", "checkpoint": "checkpoint-10", "files": [[ckpt, 2]]},
    }
    _file(bucket / f"{folder}resume/sets/s1/{ckpt}", b"{}")
    _file(bucket / f"{folder}resume/state.json", json.dumps(state).encode())
    for src, want in ((old, "from"), (None, "none")):
        rid = rc.L.new_run_id(ms=1_700_200_000_000)
        mine = rc.L.run_prefix("alpamayo15", rid)
        out = rs.begin(
            rs.Work(str(tmp_path / f"w-{want}"), f"s3://gpu-bucket/{mine}"), "alpamayo15", rid, rs.identity(ROWS), src
        )
        assert (out["source"], out["set_file"]) == (want, "checkpoint-10" if src else ""), out
        assert (bucket / f"{mine}resume/sets/s1/{ckpt}").is_file() == bool(src)


def test_the_shell_helper_stops_a_run_only_for_saved_state_it_cannot_use(s3, tmp_path):
    """An unreadable saved state stops the runner (exit 4); a failure of the helper itself only turns resume off."""
    bucket, _ = s3
    work = tmp_path / "w"
    work.mkdir()

    def check() -> str:
        # $1 the checkout, $2 the work folder: values are arguments, never part of the script
        script = (
            '. "$1/scripts/resume.sh"; RESUME_DIR="$2" RESUME_STAGE=nurec RESUME_RUN_ID=01mcc5rm000000000000000002 '
            'RESUME_URI=s3://gpu-bucket/runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm000000000000000002/; : > "$RESUME_DIR/identity.tsv"; '
            "resume_identity request CAMERAS=a; resume_identity images x; "
            'if resume_check; then echo "ok source=$RESUME_SOURCE saving=$RESUME_SAVING"; else echo "stop: $RESUME_ERROR"; fi'
        )
        r = subprocess.run(
            ["bash", "-c", script, "_", str(ROOT), str(work)],
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ},
        )
        return r.stdout.strip().splitlines()[-1]

    shutil.copy(ROOT / "scripts/resume.py", work / "resume.py")
    shutil.copy(ROOT / "stacks/layout.py", work / "layout.py")  # resume_begin copies both
    assert check() == "ok source=none saving=1"
    _file(_dir(bucket, R2) / "resume/state.json", b"{not json")
    assert check().startswith(
        f"stop: resume: s3://gpu-bucket/{rc.L.run_prefix('nurec', R2)}resume/state.json is not JSON"
    )
    (work / "resume.py").write_text("import sys\nsys.exit(3)\n")
    assert check() == "ok source=none saving=0"


def _items_work(tmp_path, name: str, rows=ROWS) -> rs.Work:
    w = rs.Work(
        str(tmp_path / f"work-{name}"),
        f"s3://gpu-bucket/{rc.L.run_prefix('transfer', RA)}",
    )
    w.dump("identity.json", rs.identity(rows))
    return w


def test_finished_items_are_marked_after_their_data_and_restored_only_for_the_same_identity(s3, tmp_path, monkeypatch):
    """A marker is written after the item's data and its attempt's evidence. A marker that the attempt cannot read stops
    the run (D6)."""
    bucket, log = s3
    state = _dir(bucket, RA, "transfer") / "resume"
    w = _items_work(tmp_path, "a1")
    assert rs.begin(w, "transfer", RA, rs.identity(ROWS), items=True)["fresh"] == "no saved state"
    out = tmp_path / "out"
    _file(out / "p/a_p.mp4", b"A" * 10)
    _file(out / "p/debug.log", b"[1/2] Processing sample a_p\n")
    done = [{"item": "p/a_p", "files": ["p/a_p.mp4"], "evidence": ["p/debug.log"]}]
    assert rs.mark(w, str(out), done) == {"marked": 1}
    dests = [c.split()[3] for c in log.read_text().splitlines() if c.startswith("s3 cp")]
    order = [
        next(i for i, d in enumerate(dests) if d.endswith(k))
        for k in ("items/p/debug-a1.log", "items/p/a_p.mp4", "done/p/a_p.json")
    ]
    assert order == sorted(order), dests
    marker = json.loads((state / "done/p/a_p.json").read_text())
    assert (marker["attempt"], marker["files"], marker["evidence"]) == (1, [["p/a_p.mp4", 10]], ["p/debug-a1.log"])
    # its attempt's log goes up again once it grows (a later FAILED_CHECK line)
    calls = len(log.read_text().splitlines())
    assert rs.mark(w, str(out), done) == {"marked": 0} and len(log.read_text().splitlines()) == calls
    _file(out / "p/debug.log", b"[1/2] Processing sample a_p\n[2/2] Processing sample b_p\n")
    assert rs.mark(w, str(out), done) == {"marked": 0}
    assert b"b_p" in (state / "items/p/debug-a1.log").read_bytes()

    monkeypatch.setenv("RUN_ATTEMPT", "2")
    w2 = _items_work(tmp_path, "a2")
    b = rs.begin(w2, "transfer", RA, rs.identity(ROWS), items=True)
    assert (b["source"], b["have"], b["fresh"]) == ("own", "items", "")
    assert rs.restore(w2, "items", str(tmp_path / "restored2")) is None
    assert (tmp_path / "restored2/p/a_p.mp4").read_bytes() == b"A" * 10
    assert (tmp_path / "restored2/p/debug-a1.log").is_file()
    assert [m["item"] for m in w2.load("restored.json")["markers"]] == ["p/a_p"]
    b = rs.begin(_items_work(tmp_path, "o", OTHER), "transfer", RA, rs.identity(OTHER), items=True)
    assert (b["source"], b["have"], b["fresh"]) == ("none", "", "identity differs: request")
    (state / "items/p/a_p.mp4").write_bytes(b"short")  # a changed object: the item is redone, nothing left behind
    w3 = _items_work(tmp_path, "a3")
    rs.begin(w3, "transfer", RA, rs.identity(ROWS), items=True)
    assert rs.restore(w3, "items", str(tmp_path / "restored3")) == "items: none restored"
    assert not (tmp_path / "restored3/p/a_p.mp4").exists()
    monkeypatch.setenv("RUN_ATTEMPT", "1")  # its evidence name would be this attempt's
    assert rs.begin(_items_work(tmp_path, "a1b"), "transfer", RA, rs.identity(ROWS), items=True)["have"] == ""

    monkeypatch.setenv("RUN_ATTEMPT", "2")
    for body, match in (
        (b"{not json", "not JSON"),
        (json.dumps({**marker, "item": "p/x_p"}).encode(), "marker's name"),
    ):
        _file(state / "done/p/b_p.json", body)
        with pytest.raises(rs.Refused, match=match):
            rs.begin(_items_work(tmp_path, "bad"), "transfer", RA, rs.identity(ROWS), items=True)
    assert rs.release(w) >= 3  # after a success: every marker is emptied, so nothing is restored
    assert rs.begin(_items_work(tmp_path, "after"), "transfer", RA, rs.identity(ROWS), items=True)["have"] == ""
    assert not [c for c in log.read_text().splitlines() if c.startswith(("s3 rm", "s3 mv")) or "delete" in c]


def test_the_item_glue_marks_what_the_stage_reports_and_a_later_attempt_restores_it(s3, tmp_path):
    """resume_items_stop's last cycle marks the sample whose successor started, not the one in progress."""
    bucket, _ = s3
    (bucket / "code/scripts").mkdir(parents=True)
    # PhysicalAiAutoBase deploys both
    shutil.copy(ROOT / "scripts/resume.py", bucket / "code/scripts/resume.py")
    shutil.copy(ROOT / "stacks/layout.py", bucket / "code/scripts/layout.py")
    ran = load_module("transfer_spec", ROOT / "scripts/transfer_spec.py").GUARDRAIL_RAN
    man, o1 = tmp_path / "m.tsv", tmp_path / "o1"
    man.write_text("s3://b/clips/a.mp4\ta\tp\ns3://b/clips/b.mp4\tb\tp\n")
    for n in ("a_p", "b_p"):
        _file(o1 / f"p/{n}.mp4", b"v")
    _file(
        o1 / "p/debug.log",
        "".join(
            f"[{i}/2] Processing sample {n}\n" + "\n".join(ran) + "\n" for i, n in enumerate(("a_p", "b_p"), 1)
        ).encode(),
    )
    spec = ROOT / "scripts/transfer_spec.py"
    # the paths are arguments, never part of the script
    script = """
        REPO=$1 TESTDIR=$2 SPEC=$3 MAN=$4
        . "$REPO/scripts/resume.sh"
        attempt() {
          export RUN_ATTEMPT=$1; RESUME_DIR="$TESTDIR/w$1"; OUT="$TESTDIR/o$1"
          resume_begin transfer 01mcc5rm00000000000000000b s3://gpu-bucket/runs/stage=transfer/dt=2027-01-15/run_id=01mcc5rm00000000000000000b s3://gpu-bucket/code/scripts items 2>/dev/null
          resume_identity request "PRESETS=p"; resume_check || { echo "stop: $RESUME_ERROR"; return; }
          if resume_restore items "$OUT"; then
            echo "attempt $1 restored $(python3 -I "$SPEC" resumed --restored "$RESUME_DIR/restored.json" \\
              --manifest "$MAN" --outputs "$OUT" --out "$OUT.tsv"): $(cut -f1 "$OUT.tsv")"
          fi
          resume_items_start "$OUT" python3 -I "$SPEC" done --manifest "$MAN" --outputs "$OUT" 2>/dev/null
          resume_items_stop; resume_stop
        }
        attempt 1; attempt 2
    """
    r = subprocess.run(
        ["bash", "-c", script, "_", str(ROOT), str(tmp_path), str(spec), str(man)],
        # a hang guard: the full suite's parallel load slows these bash runs on a CI host
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ},
    )
    assert [x for x in r.stdout.splitlines() if x.startswith("attempt ")] == ["attempt 2 restored 1: p/a_p"], (
        r.stdout + r.stderr
    )
    assert sorted(p.name for p in (_dir(bucket, RB, "transfer") / "resume/done/p").iterdir()) == ["a_p.json"]


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="the stop reads /proc/<pid>/cmdline (Linux)")
def test_a_stop_just_after_the_start_waits_for_the_loop_to_exec(tmp_path):
    """The loop's process may still be the shell's fork, before setsid. A stop that does not wait for
    resume.py leaves the loop alive, and the loop holds the runner's output open."""
    (tmp_path / "resume.py").write_text("import time\nwhile True:\n    time.sleep(0.1)\n")
    script = """
        . "$1/scripts/resume.sh"; RESUME_DIR=$2
        P="$2/resume.$3" bash -c 'sleep 1; exec python3 -I "$P" loop' >/dev/null 2>&1 &
        pid=$!; echo "$pid" > "$RESUME_DIR/items.pid"
        _resume_kill items; sleep 0.3
        if kill -0 "$pid" 2>/dev/null; then echo running; kill -KILL "$pid"; else echo stopped; fi
    """
    # "resume." and "py" apart: no command line in the test but the loop's names resume.py
    r = subprocess.run(
        ["bash", "-c", script, "_", str(ROOT), str(tmp_path), "py"], capture_output=True, text=True, timeout=60
    )
    assert r.stdout.split() == ["stopped"], r.stdout + r.stderr


@pytest.mark.parametrize(
    "status,body,want",
    [
        (404, b"", None),
        (
            200,
            b'{"action": "terminate", "time": "2026-10-31T08:22:00Z"}',
            {"action": "terminate", "time": "2026-10-31T08:22:00Z"},
        ),
        (200, b"<html>", None),
    ],
)
def test_spot_notice_from_imds(status, body, want):
    """resume.py and the trap of run_manifest.sh read the same notice: the attempt writes no run.json, so the relaunch
    rule sees a Spot reclaim (tests/test_orchestration_backends.py)."""
    assert rs.notice_from(status, body) == want
    assert rc.spot_notice(body.decode() if status == 200 else None) == want
    imds = type("Imds", (), {"get": lambda self, path: body.decode()})()
    assert (rc.stop_reason(143, {}, imds) is None) == (want is None)


def _called(text: str) -> set[str]:
    """resume_* names in command position (not definitions, not words such as `run_record param resume_ckpt`)."""
    return set(
        re.findall(
            r"(?:^|[;&|{(!]|\b(?:if|elif|then|else|do|while|until))\s*(resume_[a-z_]+)\b(?!\(\))", code_only(text), re.M
        )
    )


@pytest.mark.parametrize(
    "path",
    ["scripts/run_nurec.sh", "scripts/run_autolabel_train.sh", "scripts/run_alpagym.sh", "scripts/run_transfer.sh"],
)
def test_a_missing_helper_never_stops_a_run_that_did_not_ask_for_resume(path):
    """Each call on the default path has a no-op stub in the runner. RESUME_FROM stops a run without the helper."""
    text = (ROOT / path).read_text()
    helper = set(re.findall(r"^(resume_[a-z_]+)\(\) \{", (ROOT / "scripts/resume.sh").read_text(), re.M))
    called = _called(text) - {"resume_off"}
    assert called and called <= helper, sorted(called - helper)
    stubs = set(
        re.findall(r"(resume_[a-z_]+)\(\) \{", re.search(r"^resume_off\(\) \{\n(.*?)^\}", text, re.S | re.M)[1])
    )
    default = called - {"resume_begin"}
    assert default <= stubs, sorted(default - stubs)


def test_a_later_attempt_continues_from_the_phases_an_earlier_one_saved(s3, tmp_path):
    """The shell glue as run_nurec.sh uses it. After a success the state is released."""
    bucket, _ = s3
    (bucket / "code/scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts/resume.py", bucket / "code/scripts/resume.py")
    shutil.copy(ROOT / "stacks/layout.py", bucket / "code/scripts/layout.py")
    script = """
        REPO=$1 TESTDIR=$2 DIGEST=$3
        . "$REPO/scripts/resume.sh"
        attempt() {
          RESUME_DIR="$TESTDIR/w$1"
          resume_begin nurec 01mcc5rm000000000000000007 s3://gpu-bucket/runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm000000000000000007 s3://gpu-bucket/code/scripts || { echo "no helper"; return; }
          resume_identity request "CAMERAS=a,b"; resume_identity images "img@$DIGEST"
          resume_check || { echo "stop: $RESUME_ERROR"; return; }
          AUX="$TESTDIR/aux$1"
          if resume_restore aux "$AUX"; then echo "attempt $1: $RESUME_SOURCE, restored $(cat "$AUX"/x.aux.zarr.itar)"
          else
            mkdir -p "$AUX"; echo generated > "$AUX/x.aux.zarr.itar"
            aws s3 cp "$AUX/x.aux.zarr.itar" s3://gpu-bucket/runs/stage=nurec/dt=2027-01-15/run_id=01mcc5rm000000000000000007/aux/x.aux.zarr.itar --quiet
            resume_phase aux aux/ "$AUX"; echo "attempt $1: $RESUME_SOURCE ($RESUME_FRESH), generated"
          fi
          resume_stop
        }
        attempt 1; attempt 2; resume_release; attempt 3
    """
    r = subprocess.run(
        ["bash", "-c", script, "_", str(ROOT), str(tmp_path), DIGEST],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ},
    )
    lines = [x for x in r.stdout.splitlines() if x.startswith("attempt ")]
    assert lines == [
        "attempt 1: none (no saved state), generated",
        "attempt 2: own, restored generated",
        "attempt 3: none (no saved state), generated",
    ], r.stdout + r.stderr


def test_resume_from_accepts_the_overrides_as_the_request_gave_them(s3):
    """The runner saves NRE_OVERRIDES of a lidar run with its own lidar start first. Another value fails, also when it
    is the end of a saved value without that start."""
    bucket, _log = s3
    start = stages.NUREC_LIDAR_START
    runner = (ROOT / "scripts/run_nurec.sh").read_text()
    key = re.search(r'^NRE_INIT_KEY="([^"]+)"', runner, re.M)[1]
    assert start == f"{key}=lidar_rig_trajectory"
    assert 'NRE_OVERRIDES_DEFAULT="$NRE_INIT_KEY=lidar_rig_trajectory"' in runner

    def errors(saved: str, given: str) -> list[str]:
        state = _saved(bucket, R1, [*ROWS, ("request", f"NRE_OVERRIDES={saved}")])
        return stages.resume_from_errors("nurec", R1, json.dumps(state).encode(), {"NRE_OVERRIDES": given})

    full = f"{start};a.b=1;c=2"
    assert errors(full, "a.b=1;c=2") == errors(full, full) == []
    for saved, given in ((full, "a.b=2;c=2"), (full, "c=2"), (full, ""), (full, "a.b=1"), ("a.b=1;c=2", "c=2")):
        found = errors(saved, given)
        assert len(found) == 1 and "was saved with NRE_OVERRIDES" in found[0], (saved, given)


def test_the_lambda_copy_of_the_state_rules_agrees_with_the_helper():
    """stages.resume_state_errors (Validate) is a copy of resume.state_errors (the runner). A state counts only for its
    own run, with a complete identity and every key inside that run's prefix."""
    ok = {
        **rs.new_state("nurec", R1, 1, rs.identity(ROWS)),
        "phases": {"aux": {"prefix": "aux/", "files": [["seq.aux.zarr.itar", 3]]}},
        "set": {"tag": "a1-x", "prefix": "resume/sets/a1-x/", "files": [["checkpoints/epoch=0-step=10.ckpt", 9]]},
    }
    aux = ok["phases"]["aux"]
    bad = [
        ["not", "an", "object"],
        {**ok, "run_id": R8},
        {**ok, "stage": "alpasim"},
        {**ok, "v": 2},
        {**ok, "identity": {**ok["identity"], "complete": False}},
        {**ok, "identity": {**ok["identity"], "sha256": "x"}},
        {**ok, "phases": {"aux": {**aux, "prefix": f"../{R8}/aux/"}}},
        {**ok, "phases": {"aux": {**aux, "prefix": "aux"}}},
        {**ok, "phases": {"aux": {**aux, "prefix": "resume/sets/a/"}}},
        {**ok, "phases": {"Aux!": aux}},
        {**ok, "phases": {"aux": {**aux, "files": [["../../datasets/x", 3]]}}},
        {**ok, "phases": {"aux": {**aux, "files": [["x", -1]]}}},
        {**ok, "phases": {"aux": {**aux, "files": [["x", True]]}}},
        {**ok, "phases": {"aux": {**aux, "files": []}}},
        {**ok, "set": {**ok["set"], "prefix": "output/"}},
        {**ok, "phases": {}, "set": None},
    ]
    assert rs.state_errors(ok, "nurec", R1) == stages.resume_state_errors(ok, "nurec", R1) == []
    for state in bad:
        mine = rs.state_errors(state, "nurec", R1)
        assert mine and mine == stages.resume_state_errors(state, "nurec", R1), state
    assert (stages.RESUME_SCHEMA, stages.RESUME_VERSION) == (rs.SCHEMA, rs.VERSION) and (
        ROOT / stages.repo_path(stages.RESUME_RUNNER_SCRIPT)
    ).is_file()
    for stage, keys in stages.RESUME_IDENTITY_ENV.items():
        runner = (ROOT / "scripts" / stages.STAGES[stage]["runner"]).read_text()
        assert tuple(re.search(r"^RESUME_REQUEST=\(([^)]*)\)", runner, re.M)[1].split()) == keys, stage
