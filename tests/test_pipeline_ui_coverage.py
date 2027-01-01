"""ODD coverage in pai ui: /api/data/coverage reads what `pai data coverage --json` reads. The index is the fake S3
Vectors listing of tests/test_data_coverage.py."""

from __future__ import annotations

import json
import urllib.parse

from test_data_coverage import EXAMPLE, PARAMS, VECTORS, FakeVectors, key, tags
from ui_fixtures import cli, request

ODD = "odd:\n  name: rainy\nrequire:\n  tag_weather: {rain: 1 windows}\n"


def _index(fake, vectors=VECTORS) -> FakeVectors:
    fake.ssm.params.update(PARAMS)
    fake.others["s3vectors"] = FakeVectors(vectors)
    return fake.others["s3vectors"]


def _get(server, **q) -> dict:
    r, body = request(server, "GET", "/api/data/coverage" + (f"?{urllib.parse.urlencode(q)}" if q else ""))
    assert r.status == 200, body
    return json.loads(body)


def test_the_coverage_page_judges_the_odd_of_the_setting_and_keeps_one_listing(server, fake, monkeypatch):
    """Without odd the page judges pai.toml [ui] odd_file, and odd= judges none. Home and the page read the index
    once."""
    vectors = _index(fake)
    monkeypatch.setenv("PAI_CONTEXT_JSON", json.dumps({"oddFile": "docs/examples/odd-urban-day.yaml"}))
    d = _get(server)
    assert d["odd_setting"] == "docs/examples/odd-urban-day.yaml" and d["odd_path"] == str(EXAMPLE.resolve())
    assert d["odd"]["name"] == "urban-day" and d["odd"]["match"] == {"source": ["own", "nuscenes"]}
    assert d["odd_error"] is None and d["confidential"] is False and d["confidential_sources"] == []
    # the plan line keeps the real path, which runs from any folder
    assert d["odd_label"] == d["odd_setting_label"] == "docs/examples/odd-urban-day.yaml"
    assert d["commands"] == [" ".join(cli("data", "coverage", "--odd", str(EXAMPLE.resolve())))]
    assert {"path": "docs/examples/odd-urban-day.yaml", "name": "odd-urban-day"} in d["odd_files"]
    assert d["caption_windows"] == 8  # [stages.captions] windows: the schema's default
    assert [s["source"] for s in d["sources"]] == ["nuscenes", "own"] and d["total"]["windows"] == 3
    pages = len(vectors.calls)
    none_ = _get(server, odd="")
    assert (
        none_["odd"] is None and none_["odd_path"] is None and none_["commands"] == [" ".join(cli("data", "coverage"))]
    )
    _get(server)
    _get(server, odd="")
    assert len(vectors.calls) == 2 * pages  # with and without the ODD: each kept


def test_only_a_field_that_search_can_filter_on_links_its_values(server, fake):
    """tag_events is a relation without an index, so its values stay words."""
    _index(fake)
    can = {f["field"]: f["filterable"] for f in _get(server, odd="")["fields"]}
    assert can["tag_weather"] is can["tag_interactions"] is can["tag_has_pedestrians"] is True
    assert can["tag_events"] is False


def test_the_page_opens_only_a_yaml_file_under_the_home_folder_or_the_checkout(server, fake, monkeypatch, tmp_path):
    """The real path counts. A refused file leaves the coverage without an ODD, with why."""
    _index(fake)
    home, elsewhere = tmp_path / "home", tmp_path / "elsewhere"
    home.mkdir()
    elsewhere.mkdir()
    monkeypatch.setenv("HOME", str(home))
    (home / "odd.yaml").write_text(ODD)
    (elsewhere / "odd.yaml").write_text(ODD)
    (home / "link.yaml").symlink_to(elsewhere / "odd.yaml")
    (home / "odd.txt").write_text(ODD)
    (home / "bad.yaml").write_text("odd:\n  name: rainy\nrequire:\n  tag_weather: {hail: 1h}\n")
    # a link loop and a nest that stops the parser (RecursionError) are refusals, not a server error
    (home / "loop.yaml").symlink_to(home / "loop.yaml")
    (home / "deep.yaml").write_text("odd: " + "[" * 3000 + "]" * 3000 + "\n")
    d = _get(server, odd=str(home / "odd.yaml"))
    assert (
        d["odd"]["name"] == "rainy" and d["odd"]["requirements"][0]["holds"]["windows"] == 2 and d["odd_error"] is None
    )
    assert d["odd_label"] == "~/odd.yaml"  # no user name in the panel
    for given, why in (
        (str(elsewhere / "odd.yaml"), "outside your home folder"),
        (str(home / "link.yaml"), "outside your home folder"),
        (str(home / "odd.txt"), "is not a .yaml or .yml file"),
        (str(home / "none.yaml"), "no such file"),
        (str(home / "bad.yaml"), "'hail' is not a value of it"),
        (str(home / "loop.yaml"), "': "),  # no such file (Python 3.13 on), or the error of resolve (3.12)
        (str(home / "deep.yaml"), "not YAML that this reader takes"),
    ):
        got = _get(server, odd=given)
        assert got["odd"] is None and got["odd_path"] is None and why in got["odd_error"], (given, got["odd_error"])
        assert got["total"]["windows"] == 3
    # the kept listing keys on the file's content
    (home / "odd.yaml").write_text(ODD.replace("1 windows", "9 windows"))
    assert _get(server, odd=str(home / "odd.yaml"))["odd"]["met"] is False


def test_a_physicalai_av_source_makes_the_coverage_confidential(server, fake):
    _index(
        fake, [*VECTORS, {"key": key("physicalai-av", "clip-0001", 0, "camera_front_wide_120fov"), "metadata": tags()}]
    )
    d = _get(server, odd="")
    # a source page tags only its own row: own and nuscenes are not confidential
    assert d["confidential"] is True and d["confidential_sources"] == ["physicalai-av"]


def test_coverage_without_the_search_stack_is_a_state_of_the_read(server, fake):
    """Home and every source page read the coverage on each visit: never a failed request."""
    d = _get(server)
    assert d["absent"] is True and d["error"].startswith("PhysicalAiAutoSearch is not deployed in ")
