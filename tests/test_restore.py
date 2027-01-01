"""`pai data restore DRIVE` (scripts/restore.py, bin/data_restore.py), offline with in-memory stores."""

import json

import pytest

from helpers import ROOT, load_module
from stacks import layout as L

rs = load_module("restore", ROOT / "scripts/restore.py")
dr = load_module("data_restore", ROOT / "bin/data_restore.py")
rc = rs.RC  # the module whose errors restore.py raises

DRIVE, SRC = "lab03", "own"
BASE = f"source={SRC}/drive_id={DRIVE}/"
BIG, SMALL = 200 * 1024, 1000
ACTIVE = {"drive_id": DRIVE, "source": SRC, "status": "active"}
OBJECTS = {
    f"raw/{BASE}a.mcap": BIG,
    f"raw/{BASE}upload.json": SMALL,
    f"extracted/{BASE}run_id=r1/cam.mp4": BIG,
    f"ncore/{BASE}run_id=r2/seq.zarr": BIG,
    f"raw/source={SRC}/drive_id=lab04/b.mcap": BIG,
    f"validated/{BASE}a.qc.json": BIG,
}


class Err(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class Restricted:
    def __init__(self, answers=None):
        self.answers, self.called = answers or {}, []

    def objects(self, prefix):
        yield from ((k, n) for k, n in sorted(OBJECTS.items()) if k.startswith(prefix))

    def restore(self, key, days):
        self.called.append((key, days))
        got = self.answers.get(key, "started")
        if isinstance(got, Exception):
            raise got
        return got


class Lake:
    def __init__(self, rec=ACTIVE):
        self.rec = rec

    def get(self, key):
        return (json.dumps(self.rec).encode(), '"e"') if self.rec is not None and key == L.drive_key(DRIVE) else None


class Logs:
    def __init__(self, keys=(), missing=False):
        self.keys, self.missing = keys, missing

    def filter_log_events(self, **kw):
        if self.missing:
            raise Err("ResourceNotFoundException")
        return {"events": [{"message": json.dumps({"detail": {"object": {"key": k}}})} for k in self.keys]}


def test_the_plan_lists_only_payloads_of_128_kb_or_more_and_shows_what_is_back():
    store, back = Restricted(), f"raw/{BASE}a.mcap"
    r = rs.Restore(DRIVE, store, Lake(), Logs([back, "raw/elsewhere/x"]))
    p = r.plan()
    assert p["objects"] == 3 and p["small"] == 1 and p["back"] == 1 and store.called == []
    assert any("1 of 3 objects are back" in line for line in r.plan_lines(p, 7))


def test_a_restore_calls_each_object_and_counts_the_normal_answers():
    store = Restricted({f"raw/{BASE}a.mcap": "in_progress", f"ncore/{BASE}run_id=r2/seq.zarr": "active"})
    counts = rs.Restore(DRIVE, store, Lake(), Logs(), say=lambda *a: None).run(3)
    assert counts == {"started": 1, "in_progress": 1, "active": 1}
    assert sorted(store.called) == sorted(
        (k, 3) for k in (f"raw/{BASE}a.mcap", f"extracted/{BASE}run_id=r1/cam.mp4", f"ncore/{BASE}run_id=r2/seq.zarr")
    )


def test_a_refused_call_stops_the_restore():
    store = Restricted({f"raw/{BASE}a.mcap": rs.Failed("raw: AccessDenied")})
    with pytest.raises(rs.Failed, match="AccessDenied"):
        rs.Restore(DRIVE, store, Lake(), Logs(), say=lambda *a: None).run(7)


def test_refusals_and_a_missing_log_group(monkeypatch):
    for rec in (None, {**ACTIVE, "status": "erased"}):
        with pytest.raises(rc.Refused):
            rs.Restore(DRIVE, Restricted(), Lake(rec), Logs()).plan()
    p = rs.Restore(DRIVE, Restricted(), Lake(), Logs(missing=True)).plan()
    assert p["back"] == 0 and "no log group" in p["note"]
    monkeypatch.setattr(rs, "MAX_OBJECTS", 2)
    with pytest.raises(rc.Refused, match="Batch Operations"):
        rs.Restore(DRIVE, Restricted(), Lake(), Logs()).plan()


def test_the_launcher_reads_the_plan_and_refuses_a_bad_days_value(monkeypatch, capsys):
    store = Restricted()
    monkeypatch.setattr(dr, "contract", lambda c, k, region: "bucket")
    made = iter([store, Lake()])
    env = {"DRIVE": DRIVE, "DRY_RUN": "1", "DAYS": "5"}
    assert dr.main(env, store_factory=lambda b, r: next(made), logs=Logs()) == 0
    assert "payload objects" in capsys.readouterr().out and store.called == []
    assert dr.main({**env, "DAYS": "31"}, logs=Logs()) == 2
    assert dr.main({"DRIVE": "bad/id"}, logs=Logs()) == 2
