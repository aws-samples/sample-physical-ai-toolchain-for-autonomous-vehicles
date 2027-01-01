"""Preset files of `launch transfer --preset-file` (single-view Cosmos (Transfer 2.5)), offline, with a fake S3.
The other halves: test_orchestration_backends.py, test_cli_launch.py and test_transfer_ncore.py."""

from __future__ import annotations

import hashlib
import json
import stat
import sys
from pathlib import Path

import pytest

import cfn
from helpers import fake_aws_cli, load_module, run_bash, run_python
from stacks import layout as L
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
TS = load_module("transfer_spec_preset_files", ROOT / "scripts/transfer_spec.py")
PRESET = {"prompt": "Night, wet road, street lights.", "edge": {"control_weight": 1.0}}
CLIPS = "s3://b/clips/a.mp4"


def _file(folder: Path, name: str, doc=PRESET) -> Path:
    """A preset file <name>.json in folder (doc: a dict as JSON, or bytes as they are)."""
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"{name}.json"
    p.write_bytes(doc if isinstance(doc, bytes) else json.dumps(doc).encode())
    return p


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------------------
# transfer_spec.py: the checks of a preset file, the launchers' helper
# ---------------------------------------------------------------------------------------------------------
def test_a_preset_file_is_one_valid_preset_named_by_its_file(tmp_path):
    """The name is the file stem, not a folder name of the runner. The bytes are read once, at most
    PRESET_FILE_MAX_BYTES. An own name must be the stem."""
    p = _file(tmp_path, "my_night")
    assert TS.read_preset_file(str(p)) == ("my_night", _sha(p), p.read_bytes())
    # null where InferenceArguments has the default None
    defaults = _file(tmp_path / "null", "my_night", {**PRESET, "sigma_max": None, "max_frames": None})
    assert TS.read_preset_file(str(defaults))[0] == "my_night"
    big = {**PRESET, "description": "x" * TS.PRESET_FILE_MAX_BYTES}
    for name, doc, msg in (
        ("My_Night", PRESET, "a preset file is <name>.json"),
        ("presets", PRESET, "a preset file is <name>.json"),
        ("mv", PRESET, "a preset file is <name>.json"),
        ("a" * 65, PRESET, "a preset file is <name>.json"),
        ("night", big, f"larger than {TS.PRESET_FILE_MAX_BYTES} bytes"),
        ("night", b"{not json", "Expecting property name"),
        ("night", b'{"prompt": "\xff"}', "codec can't decode"),
        ("night", {"edge": {}}, "prompt is required"),
        ("night", {**PRESET, "name": "other"}, "does not match file name"),
        ("night", {**PRESET, "edge": {"control_path": "/x.mp4"}}, "unsupported keys"),
        ("night", {**PRESET, "odd": ["weather=hail_storm"]}, "odd"),
        # values that upstream's pydantic would refuse only on the GPU host
        ("night", {**PRESET, "edge": {"preset_edge_threshold": "extreme"}}, "edge.preset_edge_threshold"),
        ("night", {**PRESET, "vis": {"preset_blur_strength": "none"}}, "vis.preset_blur_strength"),
        ("night", {**PRESET, "seg": {"control_prompt": ["car"]}}, "seg.control_prompt must be a non-empty string"),
        ("night", {**PRESET, "seg": {"control_prompt": " "}}, "seg.control_prompt must be a non-empty string"),
        # stricter than pydantic's lax mode: no number written as a string
        ("night", {**PRESET, "sigma_max": 70}, "sigma_max must be a non-empty string"),
        ("night", {**PRESET, "resolution": 720}, "resolution must be a non-empty string"),
        ("night", {**PRESET, "max_frames": 0}, "max_frames=0 out of range"),
        ("night", {**PRESET, "num_video_frames_per_chunk": "93"}, "num_video_frames_per_chunk must be an integer"),
        ("night", {**PRESET, "num_conditional_frames": 3}, "num_conditional_frames=3 out of range"),
        # a refusal, never a traceback (a list where odd_values takes words)
        (
            "night",
            {
                **PRESET,
                "odd": ["weather=clear"],
                "attribute": {
                    "question": "What is the weather?",
                    "options": ["clear", "rain"],
                    "expected": "clear",
                    "odd_key": "weather",
                    "odd_values": {"clear": [["clear"]], "rain": ["rain"]},
                },
            },
            "odd_values must map each option",
        ),
        ("night", {**PRESET, "odd": [["weather=clear"]]}, "odd"),
    ):
        with pytest.raises(TS.PresetError, match=msg):
            TS.read_preset_file(str(_file(tmp_path / name[:8], name, doc)), TS.odd_vocabulary())
    for path in (tmp_path / "night.txt", tmp_path / "a b" / "night.json"):
        with pytest.raises(TS.PresetError, match="a preset file is <name>.json"):
            TS.read_preset_file(str(path))


def test_preset_files_never_take_the_name_of_another_preset(tmp_path):
    """1 to MAX_PRESET_FILES files, each name once. A file never runs in place of a deployed preset."""
    a, b = _file(tmp_path / "1", "mine"), _file(tmp_path / "2", "mine")
    shared = str(ROOT / "scripts/transfer_presets")
    assert [n for n, _, _ in TS.check_preset_files([str(a)], ["real2real_snow"], shared)] == ["mine"]
    many = [str(_file(tmp_path, f"p{i}")) for i in range(TS.MAX_PRESET_FILES + 1)]
    for paths, presets, msg in (
        ([], [], "1 to 4 preset files"),
        (many, [], "1 to 4 preset files"),
        ([str(a), str(b)], [], "a second preset file named mine"),
        ([str(a)], ["real2real_snow", "mine"], "mine is also a --preset name"),
        ([str(_file(tmp_path, "real2real_snow"))], [], "the name of a shared preset"),
    ):
        with pytest.raises(TS.PresetError, match=msg):
            TS.check_preset_files(paths, presets, shared)


def test_the_helper_prints_each_file_and_copies_the_checked_bytes(tmp_path):
    """<name> TAB <sha256> TAB <path> per file. --copy-to makes a private copy, so the upload sends what was hashed.
    A refused file prints no line and exits 1."""
    a, b = _file(tmp_path / "in", "night"), _file(tmp_path / "in", "fog", {**PRESET, "seed": 7})
    spec = ROOT / "scripts/transfer_spec.py"
    r = run_python("-I", spec, "preset-files", a, b, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == [f"night\t{_sha(a)}\t{a}", f"fog\t{_sha(b)}\t{b}"]
    out = tmp_path / "copy"
    out.mkdir()
    r = run_python(
        "-I",
        spec,
        "preset-files",
        "--preset",
        "real2real_snow",
        "--presets-dir",
        ROOT / "scripts/transfer_presets",
        "--copy-to",
        out,
        a,
        capture_output=True,
        text=True,
        timeout=30,
    )
    copy = out / "night.json"
    assert r.returncode == 0 and r.stdout.splitlines() == [f"night\t{_sha(a)}\t{copy}"], r.stderr
    assert copy.read_bytes() == a.read_bytes() and stat.S_IMODE(copy.stat().st_mode) == 0o600
    r = run_python("-I", spec, "preset-files", "--preset", "night", a, capture_output=True, text=True, timeout=30)
    assert r.returncode == 1 and r.stdout == "" and "ERROR:" in r.stderr and "--preset name" in r.stderr


# ---------------------------------------------------------------------------------------------------------
# stages.py: PRESET_FILES, the launcher's key
# ---------------------------------------------------------------------------------------------------------
def test_preset_files_name_presets_of_the_request_with_their_sha256():
    """PRESET_FILES=<name>=<sha256>[,…] (1 to 4), single view on EC2 and Batch. The rules of transfer_spec.py."""
    h = "a" * 64
    ok = S.validate_params("transfer", {"CLIPS": CLIPS, "PRESET": "mine, real2real_snow", "PRESET_FILES": f"mine={h}"})
    assert ok["PRESET"] == "mine,real2real_snow" and S.preset_files(ok["PRESET_FILES"]) == {"mine": h}
    four = ",".join(f"p{i}={h}" for i in range(4))
    assert S.validate_params("transfer", {"CLIPS": CLIPS, "PRESET": "p0,p1,p2,p3", "PRESET_FILES": four})
    batch = S.validate_for("transfer", "batch", {"CLIPS": CLIPS, "PRESET": "mine", "PRESET_FILES": f"mine={h}"})
    assert batch["batch"]["PRESET_FILES"] == f"mine={h}" and f"mine={h}" in batch["batch"][S.REQUEST_ENV]
    for stage, params, msg in (
        ("transfer", {"PRESET": "mine", "PRESET_FILES": f"mine={h[:63]}"}, "expected"),
        ("transfer", {"PRESET": "mine", "PRESET_FILES": f"Mine={h}"}, "expected"),
        ("transfer", {"PRESET": "p0,p1,p2,p3,p4", "PRESET_FILES": f"{four},p4={h}"}, "expected"),
        ("transfer", {"PRESET_FILES": f"mine={h}"}, r"\['mine'\] not in PRESET"),  # PRESET is real2real_snow
        ("transfer", {"PRESET": "mine", "PRESET_FILES": f"mine={h},mine={'b' * 64}"}, "each preset file once"),
        ("transfer", {"PRESET": "presets", "PRESET_FILES": f"presets={h}"}, "a folder name of the runner"),
        ("transfer-mv", {"CLIP_ID": "01d3588e-bca7-4a18-8e74-c6cfe9e996db", "PRESET_FILES": f"mine={h}"}, "unknown"),
    ):
        with pytest.raises(S.InvalidInput, match=msg):
            S.validate_params(stage, {**({"CLIPS": CLIPS} if stage == "transfer" else {}), **params})
    for key in ("PRESET_FILE", "PRESET_FILES"):
        with pytest.raises(S.InvalidInput, match=rf"does not take the options of Cosmos \(Transfer 2\.5\): {key} "):
            S.transfer_model_stage("transfer", {"TRANSFER_MODEL": "cosmos3", key: "x"})
    assert (S.PRESET_FILE_NAME.pattern, S.PRESET_FILE_RESERVED, S.MAX_PRESET_FILES, S.PRESET_FILE_MAX_BYTES) == (
        TS.PRESET_FILE_NAME.pattern,
        TS.PRESET_FILE_RESERVED,
        TS.MAX_PRESET_FILES,
        TS.PRESET_FILE_MAX_BYTES,
    )


# ---------------------------------------------------------------------------------------------------------
# run_transfer.sh: the fetch of the presets, with a fake S3
# ---------------------------------------------------------------------------------------------------------
RID = L.new_run_id(ms=1_800_000_000_000, rnd=4)
FOLDER = L.run_prefix("transfer", RID, "artifacts")


def _fetch(tmp_path: Path, presets: str, files: str, s3_files: dict[str, bytes]):
    """run_transfer.sh's preset fetch alone, with `s3_files` ({name: bytes}) in a fake S3 (bucket b).
    Returns (result, records, spec dir)."""
    tmp_path.mkdir(parents=True)
    env, s3, _ = fake_aws_cli(tmp_path)
    for p in (ROOT / "scripts/transfer_presets").glob("*.json"):
        _file(s3 / "b/code/scripts/transfer_presets", p.stem, p.read_bytes())
    for name, body in s3_files.items():
        _file(s3 / "b" / FOLDER / "presets", name, body)
    text = (ROOT / "scripts/run_transfer.sh").read_text()
    block = text[text.index('phase "fetch presets: $PRESETS"\n') : text.index('if [ -n "$KEEP_CLASSES" ]; then')]
    script = 'set -uo pipefail\nphase() { echo "$1"; }\nrun_record() { echo "$*" >> "$T_REC"; }\n' + block
    spec, rec = tmp_path / "spec", tmp_path / "records"
    (spec / "presets").mkdir(parents=True)
    rec.write_text("")
    run_env = {
        **env,
        "PATH": f"{env['PATH'].split(':', 1)[0]}:{Path(sys.executable).parent}:/usr/bin:/bin:/sbin",  # sha256sum
        "BUCKET": "b",
        "S3": f"s3://b/{FOLDER.rstrip('/')}",
        "SPEC_PY": str(ROOT / "scripts/transfer_spec.py"),
        "SPEC_DIR": str(spec),
        "PRESETS": presets,
        "PRESET_FILES": files,
        "T_REC": str(rec),
    }
    r = run_bash(script, env=run_env, capture_output=True, text=True, timeout=60)
    return r, rec.read_text().splitlines(), spec


def test_the_runner_takes_a_preset_file_only_with_the_sha256_of_its_request(tmp_path):
    """It must also be a valid preset: the shared GPU role can write the run's folder. run.json records each
    preset's source and sha256, and the file as an input."""
    body = json.dumps(PRESET).encode()
    sha = hashlib.sha256(body).hexdigest()
    snow = hashlib.sha256((ROOT / "scripts/transfer_presets/real2real_snow.json").read_bytes()).hexdigest()
    r, records, spec = _fetch(tmp_path / "ok", "real2real_snow,mine", f"mine={sha}", {"mine": body})
    assert r.returncode == 0, r.stdout + r.stderr
    assert (spec / "presets/mine.json").read_bytes() == body
    assert f"input s3://b/{FOLDER}presets/mine.json preset:mine sha256:{sha}" in records
    assert "param preset_source real2real_snow=deployed,mine=preset-file" in records
    assert f"param preset_sha256 real2real_snow={snow},mine={sha}" in records
    r, records, _ = _fetch(tmp_path / "deployed", "real2real_snow", "", {})
    assert r.returncode == 0 and records == [
        "param preset_source real2real_snow=deployed",
        f"param preset_sha256 real2real_snow={snow}",
    ], r.stdout + r.stderr
    bad = json.dumps({"edge": {}}).encode()
    for case, presets, files, put, msg in (
        ("other", "mine", f"mine={sha}", {"mine": body + b"\n"}, "is not the file of this launch"),
        ("gone", "mine", f"mine={sha}", {}, "preset file mine not found"),
        ("invalid", "mine", f"mine={hashlib.sha256(bad).hexdigest()}", {"mine": bad}, "invalid preset file mine"),
        ("unnamed", "real2real_snow", f"mine={sha}", {"mine": body}, "preset file mine is not in PRESET"),
    ):
        r, records, _ = _fetch(tmp_path / case, presets, files, put)
        assert r.returncode == 1 and "FAIL: " in r.stdout and msg in r.stdout, (case, r.stdout + r.stderr)
        assert not any(x.startswith("param preset_source") for x in records), case
