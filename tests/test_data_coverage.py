"""`pai data coverage` over a fake S3 Vectors listing of made-up clips and tags (docs/datasets.md "ODD coverage")."""

from __future__ import annotations

import json

import pytest
import yaml
from aws_fakes import FakeAws
from click.testing import CliRunner
from helpers import ROOT
from pipeline_cli import cli
from pipeline_cli.core import aws as core_aws, repo
from pipeline_cli.core.errors import BadKey
from pipeline_cli.lib import coverage as lib_coverage, reader as reader_mod, sources as lib_sources

INDEX = "clips-cosmos-embed1-0123456789ab"
PARAMS = {"/pai-auto/search/vector-bucket-name": "vec-bucket", "/pai-auto/search/vector-index-name": INDEX}
FRONT, REAR = "camera_front_wide_120fov", "camera_rear_tele_30fov"
EXAMPLE = ROOT / "docs/examples/odd-urban-day.yaml"


def key(src: str, drive: str, clip: int, cam: str, window: int = 4) -> str:
    return f"clips/source={src}/drive_id={drive}/window={window}s/clip={clip:06d}/{cam}.mp4"


def tags(**kw) -> dict:
    """As the embed job writes it (clip_index.load_metadata)."""
    return {"tag_schema_version": "v2", "tag_model": "made-up/tagger", "caption": "A made-up caption.", **kw}


class FakeVectors:
    """ListVectors of one index in pages of two. Anything else fails the test."""

    def __init__(self, vectors: list):
        self.vectors, self.calls = vectors, []

    def list_vectors(self, vectorBucketName, indexName, maxResults, returnMetadata=False, nextToken=None, **kw):
        assert (vectorBucketName, indexName, returnMetadata, kw) == ("vec-bucket", INDEX, True, {})
        self.calls.append(nextToken)
        i = int(nextToken or 0)
        page = {"vectors": self.vectors[i : i + 2]}
        return {**page, "nextToken": str(i + 2)} if i + 2 < len(self.vectors) else page


# drv01 window 0: two cameras that disagree, window 1: no tags. nuscenes: time of day unknown. One key is no clip.
VECTORS = [
    {
        "key": key("own", "drv01", 0, FRONT),
        "metadata": tags(
            tag_weather="rain",
            tag_time_of_day="afternoon",
            tag_has_pedestrians=False,
            tag_road_users=["car"],
            tag_interactions=["cut_in"],
            tag_timeline=json.dumps({"tag_events": [{"kind": "stopping"}]}),
            tag_scene_complexity=4.0,
            vehicle="van-01",
            rig=["kit-r01", "kit"],
        ),
    },
    {
        "key": key("own", "drv01", 0, REAR),
        "metadata": tags(tag_weather="overcast", tag_time_of_day="unknown", tag_has_pedestrians=True, vehicle="van-01"),
    },
    {"key": key("own", "drv01", 1, FRONT), "metadata": {"caption": "No tags yet.", "vehicle": "van-01"}},
    {
        "key": key("nuscenes", "nusc-0001", 0, FRONT, window=20),
        "metadata": tags(tag_weather="rain", tag_time_of_day="unknown", tag_has_pedestrians=False),
    },
    {"key": "clips/other/x.mp4", "metadata": {}},
]


def _fake(vectors=VECTORS) -> FakeAws:
    fake = FakeAws(params=PARAMS)
    fake.others["s3vectors"] = FakeVectors(vectors)
    return fake


def _run(monkeypatch, *args) -> tuple:
    fake = _fake()
    monkeypatch.setattr(core_aws, "session", lambda *_a, **_k: fake)
    r = CliRunner().invoke(cli.root, ["data", "coverage", *args, "--region", "us-east-2"])
    return r, fake


def _field(doc: dict, name: str) -> dict:
    return next(f for f in doc["fields"] if f["field"] == name)


def _value(doc: dict, field: str, value: str) -> dict:
    return next(v for v in _field(doc, field)["values"] if v["value"] == value)


def test_coverage_counts_each_window_once_with_the_values_of_any_camera_and_the_unknown_share(monkeypatch):
    """A bool is true when one camera says so. Every value of the schema shows, 0 too. Free text is left out."""
    r, fake = _run(monkeypatch, "--json")
    assert r.exit_code == 0, r.output
    assert {m for _, m in fake.calls} <= {"get_parameter", "get_parameters", "list_vectors", "list_objects_v2"}
    assert fake.others["s3vectors"].calls == [None, "2", "4"]
    doc = json.loads(r.output)
    assert doc["basis"]["index"] == INDEX and doc["basis"]["as_of"] is None
    assert doc["basis"]["tag_models"] == {"made-up/tagger": 3} and doc["vectors"] == 5 and doc["not_clips"] == 1
    assert doc["sources"] == [
        {"source": "nuscenes", "windows": 1, "hours": 0.0056, "tagged_windows": 1, "tagged_hours": 0.0056},
        {"source": "own", "windows": 2, "hours": 0.0022, "tagged_windows": 1, "tagged_hours": 0.0011},
    ]
    assert doc["total"] == {"windows": 3, "hours": 0.0078, "tagged_windows": 2, "tagged_hours": 0.0067}
    rain, overcast = _value(doc, "tag_weather", "rain"), _value(doc, "tag_weather", "overcast")
    assert (rain["windows"], rain["sources"]["own"]["windows"], overcast["windows"]) == (2, 1, 1)
    assert _value(doc, "tag_weather", "snow") == {
        "value": "snow",
        "windows": 0,
        "hours": 0.0,
        "sources": {"nuscenes": {"windows": 0, "hours": 0.0}, "own": {"windows": 0, "hours": 0.0}},
    }
    assert [v["value"] for v in _field(doc, "tag_weather")["values"]][:3] == ["clear", "overcast", "rain"]
    assert (
        _value(doc, "tag_has_pedestrians", "true")["windows"],
        _value(doc, "tag_has_pedestrians", "false")["windows"],
    ) == (1, 1)
    time = _field(doc, "tag_time_of_day")["unknown"]
    assert (time["windows"], time["share"], time["sources"]["nuscenes"]["share"], time["sources"]["own"]["share"]) == (
        1,
        0.5,
        1.0,
        0.0,
    )
    assert _value(doc, "tag_events", "stopping")["windows"] == _value(doc, "tag_interactions", "cut_in")["windows"] == 1
    assert (
        _value(doc, "tag_scene_complexity", "4")["windows"] == 1
        and _field(doc, "tag_scene_complexity")["kind"] == "integer"
    )
    assert not {f["field"] for f in doc["fields"]} & {"tag_description_one_line", "tag_edge_case_reason"}
    assert _field(doc, "tag_weather")["group"] == "environment"
    text, _ = _run(monkeypatch)
    assert text.exit_code == 0, text.output
    assert text.output.startswith(f"basis: {lib_coverage.TAGS} ({INDEX}), as of the last search embed")


def test_coverage_keeps_the_clips_of_the_filters_and_refuses_a_bad_value(monkeypatch):
    """A rig ID matches its revisions."""
    r, _ = _run(monkeypatch, "--json", "--source", "own", "--rig", "kit")
    assert r.exit_code == 0, r.output
    doc = json.loads(r.output)
    assert [s["source"] for s in doc["sources"]] == ["own"] and doc["total"]["windows"] == 1
    assert doc["filters"] == {"source": ["own"], "vehicle": [], "rig": ["kit"]}
    r, _ = _run(monkeypatch, "--json", "--vehicle", "van-02")
    assert json.loads(r.output)["total"]["windows"] == 0
    r, _ = _run(monkeypatch, "--source", "Own Data")
    assert r.exit_code == 1 and "--source: 'Own Data' is not a source ID" in r.output


def test_a_target_odd_gives_each_requirement_with_its_gap_and_exit_1_when_one_is_short(monkeypatch, tmp_path):
    """The gap is in the requirement's own unit. Exit 1 comes after the output."""
    odd = tmp_path / "odd.yaml"
    odd.write_text(
        "odd:\n  name: wet-own\n  match: {source: [own]}\nrequire:\n"
        "  tag_weather: {rain: 1m, overcast: 1 window}\n  tag_has_pedestrians: {true: 1m}\n"
    )
    r, _ = _run(monkeypatch, "--json", "--odd", str(odd))
    assert r.exit_code == 1, r.output
    o = json.loads(r.output)["odd"]
    assert (o["name"], o["match"], o["windows"], o["tagged_windows"]) == ("wet-own", {"source": ["own"]}, 2, 1)
    assert o["met"] is False
    got = {(q["field"], q["value"]): (q["holds"]["windows"], q["met"], q["short"]) for q in o["requirements"]}
    assert got == {
        ("tag_weather", "rain"): (1, False, 0.0156),  # 1 min less one 4 s window: 56 s
        ("tag_weather", "overcast"): (1, True, 0),
        ("tag_has_pedestrians", "true"): (1, False, 0.0156),
    }
    assert [q["need"] for q in o["requirements"]][:2] == [
        {"text": "1m", "amount": 0.0167, "unit": "hours"},
        {"text": "1 window", "amount": 1, "unit": "windows"},
    ]
    text, _ = _run(monkeypatch, "--odd", str(odd))
    assert text.exit_code == 1
    assert "tag_weather=overcast" in text.output and "1 of 3 requirements met" in text.output
    assert "short by 56s" in text.output


@pytest.mark.parametrize(
    ("body", "error"),
    [
        (
            "name: x\nrequire:\n  tag_weather: {rain: 1h}\n",
            "line 1: name: the file holds odd: (name, match) and require: only",
        ),
        ("odd:\n  name: x\nrequire:\n  tag_rain: {yes: 1h}\n", "line 4: require: tag_rain: not a field"),
        ("odd:\n  name: x\nrequire:\n  tag_weather: {drizzle: 1h}\n", "line 4: tag_weather: 'drizzle' is not a value"),
        ("odd:\n  name: x\nrequire:\n  tag_weather: {unknown: 1h}\n", "line 4: tag_weather: 'unknown' is not a value"),
        (
            "odd:\n  name: x\nrequire:\n  tag_weather: {rain: 2 hours}\n",
            "line 4: tag_weather: rain: '2 hours' is not an amount",
        ),
        (
            "odd:\n  name: x\n  match: {source: [Own]}\nrequire:\n  tag_weather: {rain: 1h}\n",
            "line 3: match: source: 'Own'",
        ),
        # an empty list would judge the ODD on every clip
        (
            "odd:\n  name: x\n  match: {source: []}\nrequire:\n  tag_weather: {rain: 1h}\n",
            "line 3: match: source: a value or a list of at least one value",
        ),
    ],
)
def test_a_target_odd_file_is_refused_with_its_line(tmp_path, body, error):
    """Amounts are <n>h, <n>m or <n> windows."""
    odd = tmp_path / "odd.yaml"
    odd.write_text(body)
    ts, schema = lib_sources._tag_schema([])
    with pytest.raises(BadKey) as got:
        lib_coverage.read_odd(str(odd), ts, schema)
    assert str(got.value).startswith(f"{odd}: {error}"), got.value


def test_a_target_odd_that_does_not_parse_is_refused_with_its_line_and_not_its_text(tmp_path):
    """pai ui's picker reads any .yaml under the home folder, and PyYAML's error holds the line's text."""
    odd = tmp_path / "odd.yaml"
    odd.write_text('odd:\n  name: x\n  match: {source: "made-up-secret\\x"}\nrequire:\n  tag_weather: {rain: 1h}\n')
    ts, schema = lib_sources._tag_schema([])
    with pytest.raises(BadKey) as got:
        lib_coverage.read_odd(str(odd), ts, schema)
    said = str(got.value)
    assert said.startswith(f"{odd}: not YAML that this reader takes (line 3") and "made-up-secret" not in said


def test_the_example_odd_reads_the_same_with_and_without_pyyaml():
    """The subset reader serves a CLI without PyYAML."""
    my = repo.load("scripts/flywheel/mini_yaml.py")
    text = EXAMPLE.read_text()
    assert my.mini_yaml(text) == yaml.safe_load(text)
    ts, schema = lib_sources._tag_schema([])
    got = lib_coverage.read_odd(str(EXAMPLE), ts, schema)
    assert got["name"] == "urban-day" and got["match"] == {"source": ["own", "nuscenes"]} and len(got["require"]) == 4


def test_as_of_is_the_newest_succeeded_embed_run_of_the_live_index(monkeypatch):
    """A labelled index's run (INDEX_VERSION in its register record) is newer but not the basis."""
    reader = reader_mod.Reader(_fake())
    rows = [
        {"run_id": "live-old", "status": "SUCCEEDED", "finished": "2026-10-01T10:00:00Z"},
        {"run_id": "labelled", "status": "SUCCEEDED", "finished": "2026-10-03T10:00:00Z"},
        {"run_id": "failed", "status": "FAILED", "finished": "2026-10-04T10:00:00Z"},
    ]
    # the live index's embed writes no params (bin/lake_machine.py embed)
    records = {"live-old": {"stage": "search"}, "labelled": {"stage": "search", "params": {"INDEX_VERSION": "v2"}}}
    monkeypatch.setattr(reader, "catalogue_runs", lambda d: rows if d == "search" else [])
    monkeypatch.setattr(reader, "run_register", lambda d, rid: {"record": records[rid]})
    assert lib_coverage.as_of(reader, []) == {"run_id": "live-old", "ended": "2026-10-01T10:00:00Z"}
