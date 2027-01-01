"""Offline tests of the Alpamayo 2 Edge SFT split manifest, scripts/alpamayo2edge/recipe_split.py
(docs/design/alpamayo2-edge.md D14)."""

import json

import pytest

from helpers import ROOT, load_module

RS = load_module("recipe_split", ROOT / "scripts/alpamayo2edge/recipe_split.py")
DAY = 86_400_000_000
T0 = 1_694_500_000_000_000  # a made-up Unix time (µs)


def _recipe(tmp_path, rec: str, start: int, seconds: int = 400) -> str:
    p = tmp_path / f"{rec}.json"
    doc = {"format": RS.FORMAT, "recording": rec, "start_time_us": start, "end_time_us": start + seconds * 1_000_000}
    p.write_text(json.dumps(doc))
    return str(p)


def test_the_manifest_has_the_recipes_form_and_puts_whole_recordings_in_one_split(tmp_path):
    """The form of the recipe's README. The script reads the format of ncore_samples.build_recipe."""
    sm = load_module("ncore_samples_rs", ROOT / "containers/recording/ncore_samples.py")
    assert (RS.FORMAT, RS.RECORDING.pattern) == (sm.RECIPE_FORMAT, sm.RECORDING_ID.pattern)
    files = [_recipe(tmp_path, "tartan-a", T0), _recipe(tmp_path, "tartan-b", T0 + 2 * DAY)]
    out = tmp_path / "split.json"
    assert RS.main([str(out), "--val", "tartan-b", *files]) == 0
    doc = json.loads(out.read_text())
    assert (doc["dataset"], doc["train"], doc["val"]) == ("tartan", ["tartan-a"], ["tartan-b"])
    assert doc["recordings"]["tartan-b"] == {
        "source_partition": "val",
        "start_time_us": T0 + 2 * DAY,
        "end_time_us": T0 + 2 * DAY + 400_000_000,
        "time_reference": "unix",
    }


@pytest.mark.parametrize(
    "case, why",
    [
        ("same day", "less than 86400 s"),
        ("unknown val", "no recipe.json names it"),
        ("all val", "each split needs one or more"),
        ("twice", "named by two recipe.json files"),
    ],
)
def test_a_split_that_the_recipes_audit_would_refuse_is_refused_before_a_gpu_starts(tmp_path, capsys, case, why):
    a = _recipe(tmp_path, "tartan-a", T0)
    b = _recipe(tmp_path, "tartan-b", T0 + (3_600_000_000 if case == "same day" else 2 * DAY))
    files, val = [a, b], {"unknown val": "tartan-c", "all val": "tartan-a,tartan-b"}.get(case, "tartan-b")
    if case == "twice":
        files.append(_recipe(tmp_path / "..", "tartan-a", T0 + 5 * DAY))
    out = tmp_path / "split.json"
    assert RS.main([str(out), "--val", val, *files]) == 2 and not out.exists()
    assert why in capsys.readouterr().err


def test_val_days_take_the_recordings_that_start_on_those_utc_days(tmp_path, capsys):
    """--val-day is the launch's AlpamayoRecipeVal. A bad day is refused, so a typo cannot move all to train."""
    files = [
        _recipe(tmp_path, "tartan-a", T0),
        _recipe(tmp_path, "tartan-b", T0 + 2 * DAY),
        _recipe(tmp_path, "tartan-c", T0 + 2 * DAY + 3_600_000_000),
    ]
    out = tmp_path / "split.json"
    day = RS.day_of(T0 + 2 * DAY)
    assert RS.main([str(out), "--val-day", day, *files]) == 0
    doc = json.loads(out.read_text())
    assert (doc["train"], doc["val"]) == (["tartan-a"], ["tartan-b", "tartan-c"])
    for bad, why in ((RS.day_of(T0 + 9 * DAY), "no recording starts on that UTC day"), ("14-11-2023", "YYYY-MM-DD")):
        out.unlink(missing_ok=True)
        assert RS.main([str(out), "--val-day", bad, *files]) == 2 and not out.exists()
        assert why in capsys.readouterr().err
    with pytest.raises(SystemExit):  # one of --val and --val-day
        RS.main([str(out), "--val", "tartan-a", "--val-day", day, *files])


def test_files_names_only_the_three_files_of_the_recordings_own_folder(tmp_path, capsys):
    """The runner downloads only what this prints and checks it with sha256sum -c, so a recipe.json that names
    another path or no sha256 is refused."""
    rec, sha = "tartan-a", "ab" * 32
    good = {f"{rec}/{f}": sha for f in RS.RECORDING_FILES}
    for files, ok in (
        (good, True),
        ({**good, f"{rec}/../../x": sha}, False),
        ({**{k: v for k, v in good.items() if "odometry" not in k}, "tartan-b/super_odom/odometry.npy": sha}, False),
        ({**good, f"{rec}/image_left_color.tar": "x"}, False),
        (None, False),
    ):
        p = tmp_path / "recipe.json"
        doc = {"format": RS.FORMAT, "recording": rec, "start_time_us": T0, "end_time_us": T0 + 1, "files": files}
        p.write_text(json.dumps(doc))
        assert RS.main(["files", str(p)]) == (0 if ok else 2)
        got = capsys.readouterr()
        if ok:
            assert got.out == "".join(f"{sha}  {rec}/{f}\n" for f in sorted(RS.RECORDING_FILES))
        else:
            assert got.out == "" and "refused" in got.err
