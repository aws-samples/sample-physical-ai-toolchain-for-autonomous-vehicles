"""bin/run-gpu.sh compares the deployed pins.env with the checkout's pins/ before every launch (pins D4)."""

from helpers import pins_env_text
from pipeline_cli.core import repo
from stacks import pins
from test_orchestration_backends import _direct_launch


def test_a_launch_stops_when_the_deployed_pins_env_is_not_the_checkouts(tmp_path):
    """A copy that differs only in the desktop's pins launches with a note, unless a file beside it is older."""
    stop = (
        f"the pins changed since PhysicalAiAutoBase was deployed: run `{repo.cli_name()} infra deploy PhysicalAiAutoBase` "
        "(s3://gpu-bucket/code/scripts/pins.env {what};"
    )
    other = tmp_path / "other.env"
    other.write_text(pins_env_text().replace(pins.source_sha256(), "0" * 64))
    desktop = tmp_path / "desktop.env"  # the FlashDreams commit of the desktop's sim-auto-drive moved
    ref = f"PIN_FLASHDREAMS_REF='{pins.value('FLASHDREAMS_REF')}'"
    desktop.write_text(other.read_text().replace(ref, "PIN_FLASHDREAMS_REF='" + "1" * 40 + "'"))
    renders, older = tmp_path / "renders", tmp_path / "older"  # the deployed code/scripts/ next to pins.env
    for d in (renders, older):
        d.mkdir()
        for f in pins.BESIDE["code/scripts/pins.env"]:
            (d / f).write_text(pins.GENERATED[f]())
    (older / "cache_manifest.json").write_text("{}\n")
    cases = {
        "same": {},
        "other": {"FAKE_PINS_ENV": str(other)},
        "none": {"FAKE_PINS_ENV": str(tmp_path / "none")},
        "allowed": {"FAKE_PINS_ENV": str(other), "ALLOW_STALE_SCRIPTS": "1"},
        "unused": {"FAKE_PINS_ENV": str(desktop), "FAKE_DEPLOYED": str(renders)},
        "cache": {"FAKE_PINS_ENV": str(desktop), "FAKE_DEPLOYED": str(older)},
    }
    for name, extra in cases.items():
        (tmp_path / name).mkdir()
        r, runner = _direct_launch(tmp_path / name, "alpasim", **extra)
        if name in ("same", "allowed", "unused"):
            assert r.returncode == 0 and "DRY_RUN ok" in r.stdout and runner is not None, r.stdout + r.stderr
            warned = "WARN: s3://gpu-bucket/code/scripts/pins.env is not the checkout's pins/" in r.stderr
            assert warned == (name == "allowed"), r.stderr
            noted = "NOTE: s3://gpu-bucket/code/scripts/pins.env differs only in pins" in r.stderr
            assert noted == (name == "unused") and (not noted or "PIN_FLASHDREAMS_REF" in r.stderr), r.stderr
        else:
            what = "is missing" if name == "none" else "holds other pins"
            assert r.returncode == 1 and runner is None and stop.format(what=what) in r.stderr, r.stderr
            assert ("its readers use cache_manifest.json;" in r.stderr) == (name == "cache"), r.stderr
