"""The shared agreement scorer (scripts/flywheel/agreement.py) on made-up rows."""

import pytest

from helpers import ROOT, load_module

A = load_module("fw_agreement_test", ROOT / "scripts/flywheel/agreement.py")
KINDS = {
    "tag_weather": "enum",
    "tag_critical_objects": "multi",
    "tag_has_pedestrians": "bool",
    "tag_scene_complexity": "int",
}


def _v(value):
    return {"state": "value", "value": value}


def test_each_judged_field_gets_one_word_and_skip_is_out_of_n():
    rows = [
        {
            "row": "r1",
            "labels": {
                "tag_weather": _v("clear"),
                "tag_critical_objects": _v(["truck", "bus"]),
                "tag_has_pedestrians": _v(False),
                "tag_scene_complexity": _v(4),
            },
        },
        {
            "row": "r2",
            "labels": {
                "tag_weather": _v("rain"),
                "tag_critical_objects": _v([]),
                "tag_has_pedestrians": _v(True),
                "tag_scene_complexity": _v(5),
            },
        },
        {
            "row": "r3",
            "labels": {
                "tag_weather": _v("unknown"),
                "tag_critical_objects": _v(["truck"]),
                "tag_scene_complexity": _v(9),
            },
        },
        {"row": "r4", "labels": {"tag_weather": {"state": "unsure"}, "tag_has_pedestrians": {"state": "skip"}}},
        {"row": "r5", "labels": {"tag_weather": _v("clear")}},
    ]
    machine = {
        "r1": {
            "tag_weather": "clear",
            "tag_critical_objects": ["bus", "truck"],
            "tag_has_pedestrians": False,
            "tag_scene_complexity": 5,
        },
        # The machine's unknown against a person's value, and a missing field, are disagreements
        "r2": {"tag_weather": "unknown", "tag_critical_objects": [], "tag_scene_complexity": 7},
        "r3": {"tag_weather": "overcast", "tag_critical_objects": ["truck", "pedestrian"], "tag_scene_complexity": 9},
        "r4": {"tag_weather": "clear"},
        "r5": None,  # no tags.json, or an error entry
    }
    out = A.score(rows, machine, list(KINDS), KINDS, min_n=3, tolerances={"tag_scene_complexity": 1})
    word = {(r["row"], r["field"]): r["verdict"] for r in out["rows"]}
    assert [word[r, "tag_weather"] for r in ("r1", "r2", "r3", "r4", "r5")] == [
        "agreement",
        "disagreement",
        "disagreement",
        "inconclusive",
        "inconclusive",
    ]
    assert [word[r, "tag_has_pedestrians"] for r in ("r1", "r2", "r4")] == ["agreement", "disagreement", "skip"]
    assert word["r2", "tag_scene_complexity"] == "disagreement" and word["r1", "tag_scene_complexity"] == "agreement"

    w = out["fields"]["tag_weather"]
    assert (w["n"], w["agree"], w["disagree"], w["inconclusive"], w["skipped"]) == (3, 1, 2, 2, 0)
    assert w["indicative"] is False and w["rate"] == pytest.approx(1 / 3)
    assert w["baseline"] == {"value": "clear", "rate": pytest.approx(1 / 3)}
    assert A.no_better(w) == "no better than always clear"
    objects = out["fields"]["tag_critical_objects"]
    assert (objects["n"], objects["agree"], objects["skipped"]) == (3, 2, 2)
    assert objects["values"] == {
        "bus": {"tp": 1, "fp": 0, "fn": 0},
        "pedestrian": {"tp": 0, "fp": 1, "fn": 0},
        "truck": {"tp": 2, "fp": 0, "fn": 0},
    }
    pedestrians = out["fields"]["tag_has_pedestrians"]
    assert (pedestrians["n"], pedestrians["skipped"], pedestrians["indicative"]) == (2, 3, True)
    # Always 4 is within 1 of the people's 4 and 5 (of 4, 5, 9): the baseline counts the tolerance too
    assert out["fields"]["tag_scene_complexity"]["baseline"] == {"value": 4, "rate": pytest.approx(2 / 3)}
    with pytest.raises(ValueError, match="state"):
        A.score([{"row": "r1", "labels": {"tag_weather": {"state": "maybe"}}}], {}, ["tag_weather"], KINDS, 3)


def test_45_of_50_has_its_wilson_interval_and_indicative_follows_min_n():
    rows = [{"row": f"r{i}", "labels": {"tag_weather": _v("clear" if i < 40 else "rain")}} for i in range(50)]
    machine = {f"r{i}": {"tag_weather": "clear" if i < 40 else "rain" if i < 45 else "fog"} for i in range(50)}
    f = A.score(rows, machine, ["tag_weather"], KINDS, min_n=30)["fields"]["tag_weather"]
    assert (f["n"], f["agree"], f["rate"]) == (50, 45, 0.9)
    assert [round(x, 3) for x in f["wilson"]] == [0.786, 0.957] and f["indicative"] is False
    assert f["baseline"] == {"value": "clear", "rate": 0.8} and A.no_better(f) is None
    assert A.score(rows, machine, ["tag_weather"], KINDS, min_n=60)["fields"]["tag_weather"]["indicative"] is True
