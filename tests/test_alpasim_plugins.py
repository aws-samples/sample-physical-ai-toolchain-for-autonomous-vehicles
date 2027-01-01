"""Custom AlpaSim drivers (`launch alpasim --driver-plugin …`): the value rules, the pin, the wheel and config checks,
the runner helpers and the hand-over. Offline: every external command is a stub."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

import cfn
from helpers import (
    PLUGIN_DRIVER_YAML,
    RUN_GPU,
    SETTINGS_ENV,
    batch_launch_env,
    build_wheel,
    code_only,
    CLI_FILES,
    load_module,
    pins_env,
    run_bash,
    run_python,
    write_exe,
    write_pins_env,
)
from sfn_fakes import BUCKET as SFN_BUCKET, FakeEc2, FakeS3, use, validate
from stacks.sfn_runner import handler as H
from stacks.sfn_runner import stages as S

ROOT = cfn.REPO_ROOT
DP = load_module("driver_plugin", ROOT / "scripts/driver_plugin.py")
HELPER = ROOT / "scripts/driver_plugin.sh"
RUNNER = ROOT / "scripts/run_alpasim.sh"
SHA = "a" * 64
WHL = "my_driver-1.0.0-py3-none-any.whl"
DIRECT_BUCKET = "gpu-bucket"


def _uri(bucket: str, rest: str) -> str:
    return f"s3://{bucket}/models/alpasim/my-driver/{rest}"


def _ok(bucket: str) -> dict[str, str]:
    return {"DRIVER_PLUGIN": _uri(bucket, WHL), "DRIVER_PLUGIN_SHA256": SHA, "DRIVER": "my_driver"}


def _case(env: dict, bucket: str) -> dict[str, str]:
    return {k: v.replace("{B}", bucket) for k, v in env.items()}


P = "s3://{B}/models/alpasim/my-driver/" + WHL
M = "s3://{B}/models/alpasim/my-driver/"
OK = {"DRIVER_PLUGIN": P, "DRIVER_PLUGIN_SHA256": SHA, "DRIVER": "my_driver"}
NO_SHA = {"DRIVER_PLUGIN": P, "DRIVER": "my_driver"}
# content-addressed keys: any depth under the plugin's own models/alpasim/<plugin>/
NESTED = {**OK, "DRIVER_PLUGIN": f"{M}plugin/{SHA}/{WHL}"}
# (id, values with {B} = the artifacts bucket, accepted?): one table for the Lambda, run-gpu.sh and the runner
CASES = [
    ("plugin", OK, True),
    ("weights-prefix", {**OK, "DRIVER_WEIGHTS": "s3://{B}/models/alpasim/my-driver/weights/v1/"}, True),
    (
        "weights-object-pinned",
        {
            **OK,
            "DRIVER_WEIGHTS": "s3://{B}/models/alpasim/my-driver/weights/v1/model.safetensors",
            "DRIVER_WEIGHTS_SHA256": SHA,
        },
        True,
    ),
    ("requirements-pinned", {**OK, "DRIVER_PLUGIN_REQUIREMENTS_SHA256": SHA}, True),
    ("abi3-wheel", {**OK, "DRIVER_PLUGIN": P.replace("py3-none-any", "cp39-abi3-manylinux2014_x86_64")}, True),
    ("cp312-wheel", {**OK, "DRIVER_PLUGIN": P.replace("py3-none-any", "cp312-cp312-manylinux_2_28_x86_64")}, True),
    ("builtin-without-plugin", {"DRIVER": "alpamayo1_5"}, True),
    ("no-sha256", NO_SHA, False),
    ("allow-unpinned-does-not-help", {**NO_SHA, "ALLOW_UNPINNED": "1"}, False),
    ("short-sha256", {**OK, "DRIVER_PLUGIN_SHA256": "abc"}, False),
    ("uppercase-sha256", {**OK, "DRIVER_PLUGIN_SHA256": "A" * 64}, False),
    ("no-driver", {k: v for k, v in OK.items() if k != "DRIVER"}, False),
    ("reserved-vavam", {**OK, "DRIVER": "vavam"}, False),
    ("reserved-manual", {**OK, "DRIVER": "manual"}, False),
    ("reserved-vavam_video_model", {**OK, "DRIVER": "vavam_video_model"}, False),
    ("configs-suffix", {**OK, "DRIVER": "my_driver_configs"}, False),
    ("uppercase-driver", {**OK, "DRIVER": "My_driver"}, False),
    ("path-driver", {**OK, "DRIVER": "../x"}, False),
    ("other-bucket", {**OK, "DRIVER_PLUGIN": "s3://other-bucket/models/alpasim/my-driver/" + WHL}, False),
    ("datasets-prefix", {**OK, "DRIVER_PLUGIN": "s3://{B}/datasets/my-driver/" + WHL}, False),
    ("models-other", {**OK, "DRIVER_PLUGIN": "s3://{B}/models/other/my-driver/" + WHL}, False),
    ("dotdot", {**OK, "DRIVER_WEIGHTS": "s3://{B}/models/alpasim/my-driver/../other/w.pt"}, False),
    ("dot-segment", {**OK, "DRIVER_WEIGHTS": "s3://{B}/models/alpasim/my-driver/./w.pt"}, False),
    ("double-slash", {**OK, "DRIVER_WEIGHTS": "s3://{B}/models/alpasim/my-driver//w.pt"}, False),
    ("not-a-wheel", {**OK, "DRIVER_PLUGIN": "s3://{B}/models/alpasim/my-driver/my_driver-1.0.0.tar.gz"}, False),
    ("cp311-only", {**OK, "DRIVER_PLUGIN": P.replace("py3-none-any", "cp311-cp311-manylinux_2_17_x86_64")}, False),
    ("aarch64", {**OK, "DRIVER_PLUGIN": P.replace("py3-none-any", "cp312-cp312-manylinux_2_17_aarch64")}, False),
    ("glibc-too-new", {**OK, "DRIVER_PLUGIN": P.replace("py3-none-any", "cp312-cp312-manylinux_2_39_x86_64")}, False),
    ("weights-other-plugin", {**OK, "DRIVER_WEIGHTS": "s3://{B}/models/alpasim/other-driver/w.pt"}, False),
    (
        "weights-sha-on-prefix",
        {**OK, "DRIVER_WEIGHTS": "s3://{B}/models/alpasim/my-driver/weights/", "DRIVER_WEIGHTS_SHA256": SHA},
        False,
    ),
    ("weights-sha-without-weights", {**OK, "DRIVER_WEIGHTS_SHA256": SHA}, False),
    ("sha-without-plugin", {"DRIVER_PLUGIN_SHA256": SHA}, False),
    ("weights-without-plugin", {"DRIVER_WEIGHTS": "s3://{B}/models/alpasim/my-driver/w.pt"}, False),
    ("custom-driver-without-plugin", {"DRIVER": "my_driver"}, False),
    ("plugin-and-alpagym", {**OK, "ALPAGYM_RUN": "gym-1"}, False),
    ("plugin-and-scene-edit", {**OK, "SCENE_EDIT": "1", "EXCLUDE_OBJECTS": "107"}, False),
    # nested keys under one plugin prefix
    ("nested-wheel", NESTED, True),
    (
        "nested-weights-pinned",
        {**NESTED, "DRIVER_WEIGHTS": f"{M}weights/{SHA}/model.pt", "DRIVER_WEIGHTS_SHA256": SHA},
        True,
    ),
    ("nested-weights-prefix", {**NESTED, "DRIVER_WEIGHTS": f"{M}weights/{SHA}/"}, True),
    ("nested-mixed-case", {**OK, "DRIVER_PLUGIN": f"{M}Plugin/V1.2_rc-3/{WHL}"}, True),
    (
        "nested-weights-other-plugin",
        {**NESTED, "DRIVER_WEIGHTS": f"s3://{{B}}/models/alpasim/other-driver/weights/{SHA}/m.pt"},
        False,
    ),
    (
        "nested-wheel-other-than-weights",
        {
            **OK,
            "DRIVER_PLUGIN": f"s3://{{B}}/models/alpasim/other-driver/plugin/{WHL}",
            "DRIVER_WEIGHTS": f"{M}weights/m.pt",
        },
        False,
    ),
    ("wheel-trailing-slash", {**OK, "DRIVER_PLUGIN": P + "/"}, False),
    ("wheel-is-the-plugin-dir", {**OK, "DRIVER_PLUGIN": M}, False),
    ("wheel-double-slash", {**OK, "DRIVER_PLUGIN": f"{M}plugin//{WHL}"}, False),
    ("wheel-dotdot", {**OK, "DRIVER_PLUGIN": f"{M}plugin/../{WHL}"}, False),
    ("wheel-dot-segment", {**OK, "DRIVER_PLUGIN": f"{M}./{WHL}"}, False),
    ("wheel-empty-plugin-dir", {**OK, "DRIVER_PLUGIN": "s3://{B}/models/alpasim//" + WHL}, False),
    ("wheel-local-version-plus", {**OK, "DRIVER_PLUGIN": f"{M}my_driver-1.0.0+local-py3-none-any.whl"}, False),
    ("wheel-epoch-bang", {**OK, "DRIVER_PLUGIN": f"{M}my_driver-1!1.0.0-py3-none-any.whl"}, False),
    ("weights-plus", {**OK, "DRIVER_WEIGHTS": f"{M}weights/w+1.pt"}, False),
    ("weights-percent", {**OK, "DRIVER_WEIGHTS": f"{M}weights/w%201.pt"}, False),
    # DRIVER_DATA: the same shape and rules as DRIVER_WEIGHTS
    ("data-object-pinned", {**OK, "DRIVER_DATA": f"{M}data/{SHA}/bank.zip", "DRIVER_DATA_SHA256": SHA}, True),
    ("data-object-unpinned", {**OK, "DRIVER_DATA": f"{M}data/bank.zip"}, True),
    ("data-prefix", {**NESTED, "DRIVER_DATA": f"{M}data/{SHA}/"}, True),
    (
        "weights-and-data",
        {
            **NESTED,
            "DRIVER_WEIGHTS": f"{M}weights/{SHA}/m.pt",
            "DRIVER_WEIGHTS_SHA256": SHA,
            "DRIVER_DATA": f"{M}data/{SHA}/",
        },
        True,
    ),
    ("data-other-plugin", {**OK, "DRIVER_DATA": "s3://{B}/models/alpasim/other-driver/d.zip"}, False),
    ("data-sha-on-prefix", {**OK, "DRIVER_DATA": f"{M}data/", "DRIVER_DATA_SHA256": SHA}, False),
    ("data-sha-without-data", {**OK, "DRIVER_DATA_SHA256": SHA}, False),
    ("data-short-sha", {**OK, "DRIVER_DATA": f"{M}d.zip", "DRIVER_DATA_SHA256": "abc"}, False),
    ("data-without-plugin", {"DRIVER_DATA": f"{M}d.zip"}, False),
    ("data-other-bucket", {**OK, "DRIVER_DATA": "s3://other-bucket/models/alpasim/my-driver/d.zip"}, False),
    ("data-datasets-prefix", {**OK, "DRIVER_DATA": "s3://{B}/datasets/my-driver/d.zip"}, False),
    ("data-dotdot", {**OK, "DRIVER_DATA": f"{M}data/../d.zip"}, False),
    ("data-double-slash", {**OK, "DRIVER_DATA": f"{M}data//d.zip"}, False),
]
CASE_IDS = [c[0] for c in CASES]
# the cases that take the own branches of run-gpu.sh (it checks the rest with stages.py)
LAUNCHER_IDS = (
    "plugin",
    "builtin-without-plugin",
    "weights-prefix",
    "data-object-unpinned",
    "no-sha256",
    "other-bucket",
    "custom-driver-without-plugin",
    "sha-without-plugin",
    "weights-without-plugin",
    "data-without-plugin",
    "plugin-and-alpagym",
    "plugin-and-scene-edit",
)


# ---------------------------------------------------------------------------------------------------------
# the rules: stages.py and driver_plugin.py share them
# ---------------------------------------------------------------------------------------------------------
def test_runner_and_lambda_share_the_formats_and_names():
    for k in DP.FORMATS:
        assert S.FORMATS[k] == DP.FORMATS[k], k
    assert set(DP.PLUGIN_KEYS) == set(S.PLUGIN_KEYS) <= set(S.STAGES["alpasim"]["env"])
    assert set(DP.BUILTIN_DRIVERS) == set(S.DRIVER_TYPES)
    assert set(DP.RESERVED_DRIVERS) == set(S.RESERVED_DRIVERS)
    assert DP.SCENE_EDIT_KEYS == S.SCENE_EDIT_KEYS
    assert S.S3_PREFIX["DRIVER_PLUGIN"] == S.S3_PREFIX["DRIVER_WEIGHTS"] == DP.MODELS_PREFIX == "models/alpasim/"
    assert DP.WHEEL_NAME.pattern == S.WHEEL_NAME.pattern
    for name in (
        "x-1-py3-none-any.whl",
        "x-1-cp39-abi3-manylinux_2_35_x86_64.whl",
        "x-1-cp312-cp312-linux_x86_64.whl",
        "x-1-cp313-cp313-manylinux_2_17_x86_64.whl",
        "x-1-py2.py3-none-any.whl",
        "x.whl",
    ):
        assert bool(S.wheel_name_errors(name)) == bool(DP.wheel_name_errors(name)), name
    # WIZ_EXTRA and the plugin keys are Step Functions parameters, not Batch ones
    assert "WIZ_EXTRA" in S.STAGES["alpasim"]["env"] and S.OPERATOR_ONLY_ENV == {}
    assert not {*S.PLUGIN_KEYS, "WIZ_EXTRA"} & set(S.BATCH_ENV["alpasim"]), "Batch does not take plugins or WIZ_EXTRA"
    # the key rules give the same reasons in both places
    assert DP.PLUGIN_URI_KEYS == S.PLUGIN_URI_KEYS and S.PLUGIN_URI_KEYS[0] == "DRIVER_PLUGIN"
    assert set(S.PLUGIN_URI_KEYS) <= set(S.S3_PREFIX) and set(S.PLUGIN_URI_KEYS) <= set(S.PLUGIN_KEYS)
    for rest in (
        "my-driver/" + WHL,
        "my-driver/a/b/" + WHL,
        "my-driver/a//b",
        "my-driver/../x",
        "my-driver/./x",
        "my-driver/x/",
        "my-driver/",
        "My-Driver/x",
        "my-driver/w+1.pt",
        "my-driver/w 1",
        "",
        "x/y",
    ):
        for k in S.PLUGIN_URI_KEYS:
            for uri in (f"s3://b/models/alpasim/{rest}", f"s3://b/models/other/{rest}", f"https://b/{rest}"):
                assert S.plugin_uri_errors(k, uri) == DP.plugin_uri_errors(k, uri), (k, uri)


def _sfn_verdict(env: dict) -> tuple[bool, str]:
    try:
        p = S.validate_params("alpasim", env)
        S.check_locations("alpasim", p, SFN_BUCKET)
        return True, ""
    except S.InvalidInput as e:
        return False, str(e)


@pytest.mark.parametrize("cid,env,ok", CASES, ids=CASE_IDS)
def test_lambda_rules(cid, env, ok):
    got, msg = _sfn_verdict(_case(env, SFN_BUCKET))
    assert got == ok, msg


@pytest.mark.parametrize("cid,env,ok", CASES, ids=CASE_IDS)
def test_runner_rules(cid, env, ok):
    """driver_plugin.py validate gives the same verdict, after the runner's defaults (DRIVER=vavam, SCENE_EDIT=0)."""
    e = _case(env, DIRECT_BUCKET)
    if not e.get("DRIVER_PLUGIN"):
        e.setdefault("DRIVER", "vavam")
    e.setdefault("SCENE_EDIT", "0")
    errors = DP.plugin_errors(e, DIRECT_BUCKET)
    assert (not errors) == ok, errors
    r = run_python(
        "-I",
        ROOT / "scripts/driver_plugin.py",
        "validate",
        "--bucket",
        DIRECT_BUCKET,
        env={"PATH": os.environ["PATH"], **e},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert (r.returncode == 0) == ok, r.stderr


def test_messages_name_the_rule():
    for env, want in (
        (NO_SHA, "needs DRIVER_PLUGIN_SHA256"),
        ({**OK, "DRIVER": "vavam"}, "built-in AlpaSim driver"),
        ({**OK, "ALPAGYM_RUN": "01mcc5rm0000000000000000fm"}, "only one of DRIVER_PLUGIN, ALPAGYM_RUN"),
        ({"DRIVER": "my_driver"}, "not a built-in driver"),
        ({"DRIVER_WEIGHTS_SHA256": SHA}, "need DRIVER_PLUGIN"),
    ):
        assert want in _sfn_verdict(_case(env, SFN_BUCKET))[1]
        assert any(want in m for m in DP.plugin_errors(_case(env, DIRECT_BUCKET), DIRECT_BUCKET)), want
    assert "ALLOW_UNPINNED does not apply" in _sfn_verdict(_case(NO_SHA, SFN_BUCKET))[1]
    # nested-key refusals name what is wrong with the key
    for env, want in (
        ({**OK, "DRIVER_PLUGIN": P + "/"}, "a trailing '/' is not allowed"),
        ({**OK, "DRIVER_PLUGIN": f"{M}plugin//{WHL}"}, "empty path segments ('//')"),
        ({**OK, "DRIVER_PLUGIN": f"{M}plugin/../{WHL}"}, "'..' and '.' segments"),
        ({**OK, "DRIVER_WEIGHTS": f"{M}w+1.pt"}, "characters outside [A-Za-z0-9._/-] are not allowed ('+')"),
        ({**OK, "DRIVER_PLUGIN": M}, "must be a key under s3://<artifacts-bucket>/models/alpasim/<plugin>/"),
        (
            {**NESTED, "DRIVER_WEIGHTS": "s3://{B}/models/alpasim/other-driver/w.pt"},
            "the same <plugin> as DRIVER_PLUGIN",
        ),
    ):
        assert want in _sfn_verdict(_case(env, SFN_BUCKET))[1], want
        assert any(want in m for m in DP.plugin_errors(_case(env, DIRECT_BUCKET), DIRECT_BUCKET)), want
    # a location refusal of one key does not hide the FORMATS error of another
    errors = DP.plugin_errors(
        _case({**OK, "DRIVER_PLUGIN": f"{M}x.zip", "DRIVER_DATA": f"{M}d+1.zip"}, DIRECT_BUCKET), DIRECT_BUCKET
    )
    assert [e.split(":")[0].split("=")[0] for e in errors] == ["DRIVER_DATA", "DRIVER_PLUGIN"], errors
    assert "characters outside [A-Za-z0-9._/-] are not allowed ('+')" in errors[0] and "x.zip': expected" in errors[1]
    assert not any("DRIVER_DATA=" in e for e in errors), "no FORMATS error on top of DRIVER_DATA's own reason"
    # the Lambda adds the bucket through check_locations
    with pytest.raises(S.InvalidInput, match=r"DRIVER_PLUGIN must be under s3://pai-gpu-bucket/models/alpasim/"):
        S.check_locations("alpasim", S.validate_params("alpasim", _case(OK, "other-bucket")), SFN_BUCKET)


def test_batch_refuses_plugins():
    with pytest.raises(S.InvalidInput, match="not supported on batch"):
        S.validate_for("alpasim", "batch", _case(OK, SFN_BUCKET))
    assert any("EC2 only" in m for m in DP.plugin_errors(_case(OK, DIRECT_BUCKET), DIRECT_BUCKET, batch=True))


def test_wiz_extra_with_a_plugin_has_the_direct_ec2_rules():
    """WIZ_EXTRA comes last, so it can override the plugin. Refused keys stop before a launch on both paths."""
    case = {**_case(OK, SFN_BUCKET), "WIZ_EXTRA": "services.driver.image=x"}
    assert S.validate_params("alpasim", case)["WIZ_EXTRA"] == "services.driver.image=x"
    with pytest.raises(S.InvalidInput, match=r"AlpaSim's networking is fixed\)"):
        S.validate_params("alpasim", {**case, "WIZ_EXTRA": "wizard.debug_flags.use_localhost=true"})


def test_alpamayo1_5_defaults_to_the_l40s_type_where_it_works():
    """--types may name another type. run-gpu.sh has the same table (test_alpasim_driver_types_match_run_gpu)."""
    for driver in ("alpamayo1_5", "alpamayo1_5_1cam"):
        assert S.instance_types("alpasim", {"DRIVER": driver}) == ["g6e.12xlarge"], driver
        assert S.instance_types("alpasim", {"DRIVER": driver}, ["g7e.4xlarge"]) == ["g7e.4xlarge"], driver


def test_plugin_default_types_are_their_own_list():
    want = S.PLUGIN_DRIVER_TYPES
    assert S.instance_types("alpasim", _case(OK, SFN_BUCKET)) == want
    m = re.search(r'TYPES="\$\{TYPES:-\$\{DRIVER_TYPES:-([^}]+)\}\}"', RUN_GPU.read_text())
    assert m and m.group(1).split() == want
    # a requested type is any GPU type, also a new one, never a CPU type
    assert S.instance_types("alpasim", _case(OK, SFN_BUCKET), ["g7e.8xlarge"]) == ["g7e.8xlarge"]
    assert S.instance_types("alpasim", _case(OK, SFN_BUCKET), ["p5.48xlarge", "g9x.4xlarge"]) == [
        "p5.48xlarge",
        "g9x.4xlarge",
    ]
    with pytest.raises(S.InvalidInput, match="not allowed"):
        S.instance_types("alpasim", _case(OK, SFN_BUCKET), ["m7i.large"])


def test_user_data_quotes_the_plugin_values():
    p = S.validate_params("alpasim", {**_case(OK, SFN_BUCKET), "DRIVER_WEIGHTS": _uri(SFN_BUCKET, "weights/v1/")})
    ud = S.user_data("alpasim", bucket=SFN_BUCKET, run_id="r1", params=p)
    line = next(ln for ln in ud.splitlines() if ln.startswith("setsid nohup env "))
    for k in ("DRIVER_PLUGIN", "DRIVER_PLUGIN_SHA256", "DRIVER", "DRIVER_WEIGHTS"):
        assert f"{k}={p[k]}" in line, k


# ---------------------------------------------------------------------------------------------------------
# the Lambda's pre-launch checks (handler.check_inputs)
# ---------------------------------------------------------------------------------------------------------
def _b64(hexsum: str) -> str:
    return base64.b64encode(bytes.fromhex(hexsum)).decode()


def test_validate_checks_the_plugin_objects(sfn_env):
    key = f"models/alpasim/my-driver/{WHL}"
    s3 = FakeS3()
    use(FakeEc2(), s3)
    out = validate(
        "alpasim",
        "ec2",
        {
            **_case(OK, SFN_BUCKET),
            "DRIVER_PLUGIN_REQUIREMENTS_SHA256": SHA,
            "DRIVER_WEIGHTS": _uri(SFN_BUCKET, "weights/v1/"),
            "DRIVER_DATA": _uri(SFN_BUCKET, f"data/{SHA}/bank.zip"),
            "DRIVER_DATA_SHA256": SHA,
        },
    )
    assert out["params"]["DRIVER"] == "my_driver" and out["params"]["DRIVER_DATA_SHA256"] == SHA
    assert s3.checksum_heads == [
        key,
        key.replace(".whl", ".requirements.txt"),
        f"models/alpasim/my-driver/data/{SHA}/bank.zip",
    ], "HeadObject with ChecksumMode=ENABLED"
    assert "models/alpasim/my-driver/weights/v1/" in s3.listed
    s3 = FakeS3()
    use(FakeEc2(), s3)
    assert validate("alpasim", "ec2", {**_case(OK, SFN_BUCKET), "DRIVER_DATA": _uri(SFN_BUCKET, "data/v1/")})
    assert "models/alpasim/my-driver/data/v1/" in s3.listed
    cases = [
        (FakeS3(missing=(key,)), {}, "input not found.*" + re.escape(WHL)),
        (
            FakeS3(missing=(key.replace(".whl", ".requirements.txt"),)),
            {"DRIVER_PLUGIN_REQUIREMENTS_SHA256": SHA},
            r"requirements\.txt",
        ),
        (
            FakeS3(missing=("models/alpasim/my-driver/weights/",)),
            {"DRIVER_WEIGHTS": _uri(SFN_BUCKET, "weights/")},
            "empty or not found",
        ),
        (FakeS3(missing=("models/alpasim/my-driver/w.pt",)), {"DRIVER_WEIGHTS": _uri(SFN_BUCKET, "w.pt")}, "w.pt"),
        (
            FakeS3(missing=("models/alpasim/my-driver/data/",)),
            {"DRIVER_DATA": _uri(SFN_BUCKET, "data/")},
            r"data/ \(empty or not found\)",
        ),
        (
            FakeS3(missing=("models/alpasim/my-driver/data/d.zip",)),
            {"DRIVER_DATA": _uri(SFN_BUCKET, "data/d.zip")},
            r"data/d\.zip \(upload it first",
        ),
        (
            FakeS3(checksums={"models/alpasim/my-driver/data/d.zip": (_b64("b" * 64), "FULL_OBJECT")}),
            {"DRIVER_DATA": _uri(SFN_BUCKET, "data/d.zip"), "DRIVER_DATA_SHA256": SHA},
            "differs from the pinned sha256",
        ),
        (FakeS3(checksums={key: (_b64("b" * 64), "FULL_OBJECT")}), {}, "differs from the pinned sha256"),
        # PhysicalAiAutoBase not redeployed: the runner in S3 has no plugins and would stop after the GPU set-up
        (
            FakeS3(scripts=("driver_plugin.py",)),
            {},
            r"scripts/driver_plugin\.sh differs from this checkout: deploy PhysicalAiAutoBase$",
        ),
        (FakeS3(scripts=()), {}, r"scripts/driver_plugin\.\w+ differs from this checkout: deploy PhysicalAiAutoBase$"),
    ]
    for s3, extra, match in cases:
        use(FakeEc2(), s3)
        with pytest.raises(S.InvalidInput, match=match):
            validate("alpasim", "ec2", {**_case(OK, SFN_BUCKET), **extra})
    # a matching or composite (multipart) checksum passes. The instance's sha256sum decides
    for value, ctype in (
        (_b64(SHA), "FULL_OBJECT"),
        (_b64("b" * 64) + "-3", "COMPOSITE"),
        (_b64("b" * 64), "COMPOSITE"),
    ):
        use(FakeEc2(), FakeS3(checksums={key: (value, ctype)}))
        assert validate("alpasim", "ec2", _case(OK, SFN_BUCKET))
    assert H.checksum_differs({"ChecksumSHA256": _b64("b" * 64)}, SHA) and not H.checksum_differs({}, SHA)
    assert H.INPUT_PREFIXES[-1] == "models/alpasim/"


def test_shell_and_lambda_agree_on_the_checksum_rule():
    for value, ctype in (
        (_b64(SHA), "FULL_OBJECT"),
        (_b64("b" * 64), "FULL_OBJECT"),
        (_b64("b" * 64) + "-2", "None"),
        ("None", "None"),
        ("", ""),
        ("!!", "FULL_OBJECT"),
        ("qqqq", "FULL_OBJECT"),
    ):
        rc, _ = DP.s3_checksum(value, ctype, SHA)
        assert (rc == 1) == H.checksum_differs({"ChecksumSHA256": value, "ChecksumType": ctype}, SHA), (value, ctype)


# ---------------------------------------------------------------------------------------------------------
# bin/run-gpu.sh (direct EC2, DRY_RUN=1, stub aws) and bin/pipeline-run.sh
# ---------------------------------------------------------------------------------------------------------
_LAUNCH_AWS = r"""
echo "$*" >> "$AWS_LOG"
key() { local want="$1" p="" x; shift; for x in "$@"; do [ "$p" = "$want" ] && { echo "$x"; return; }; p="$x"; done; }
case "$*" in
  *"get-parameter"*"/artifacts/bucket"*) echo gpu-bucket ;;
  *"get-parameter"*"/base/ngc-secret-arn"*) echo arn:aws:secretsmanager:us-east-2:123456789012:secret:ngc ;;
  *"get-parameter"*"/alpasim/launch-template-id"*) echo lt-0abc ;;
  *"get-parameter"*"/base/vpc-id"*) echo vpc-0abc ;;
  *"get-parameter"*"/base/gpu-regions"*) echo us-east-2 ;;
  *"get-parameter"*) echo "An error occurred (ParameterNotFound)" >&2; exit 254 ;;
  *"head-object"*) k=$(key --key "$@")
    awk -F'\t' -v k="$k" '$1 == k { print $2 "\t" $3; f = 1 } END { exit !f }' "$FAKE_MODELS" || exit 254 ;;
  *"list-objects-v2"*) p=$(key --prefix "$@"); grep -qxF -- "$p" "$FAKE_PREFIXES" && echo 1 || echo 0 ;;
  "s3 cp s3://gpu-bucket/code/scripts/"*" -") f="${3#s3://gpu-bucket/code/scripts/}"; cat "$FAKE_SCRIPTS/$f" ;;
  *"s3 ls"*) ;;
  *"describe-subnets"*) printf 'subnet-0a\tus-east-2a\n' ;;
  *"describe-instance-type-offerings"*)
    printf 'g6e.12xlarge\tus-east-2a\ng6e.4xlarge\tus-east-2a\ng7e.4xlarge\tus-east-2a\ng7e.8xlarge\tus-east-2a\n' ;;
  *"run-instances"*) for a in "$@"; do case "$a" in file://*) cp "${a#file://}" "$FAKE_UD" ;; esac; done
    echo "An error occurred (DryRunOperation) Request would have succeeded" >&2; exit 254 ;;
  *"describe-instances"*|*"describe-launch-templates"*) ;;
  *) echo None ;;
esac
"""


def _launch(
    tmp_path: Path,
    make_vars: dict,
    models: dict | None = None,
    prefixes: tuple | None = None,
    stale: tuple[str, ...] = (),
):
    """run-gpu.sh, DRY_RUN=1. models: key -> (checksum, type), prefixes: non-empty. Returns (result, env, aws log).
    The default for both: every object and prefix of the case, no checksum."""
    stub, box, scripts = tmp_path / "stub", tmp_path / "box", tmp_path / "deployed"
    for d in (stub, box, scripts):
        d.mkdir(parents=True)
    for f in ("run_alpasim.sh", "driver_plugin.sh", "driver_plugin.py"):
        (scripts / f).write_text((ROOT / "scripts" / f).read_text() + ("\n# old\n" if f in stale else ""))
    write_pins_env(scripts / "pins.env")
    write_exe(stub, "aws", _LAUNCH_AWS)
    if models is None:
        models = {}
        for k in S.PLUGIN_URI_KEYS:
            v = make_vars.get(k, "")
            if v.startswith(f"s3://{DIRECT_BUCKET}/") and not v.endswith("/"):
                models[v.split("/", 3)[3]] = ("None", "None")
        if make_vars.get("DRIVER_PLUGIN", "").endswith(".whl"):
            models[make_vars["DRIVER_PLUGIN"].split("/", 3)[3].replace(".whl", ".requirements.txt")] = ("None", "None")
    if prefixes is None:
        prefixes = tuple(
            w.split("/", 3)[3]
            for w in (make_vars.get(k, "") for k in ("DRIVER_WEIGHTS", "DRIVER_DATA"))
            if w.endswith("/") and w.count("/") >= 3
        )
    (tmp_path / "models.tsv").write_text("".join(f"{k}\t{v[0]}\t{v[1]}\n" for k, v in models.items()))
    (tmp_path / "prefixes.txt").write_text("".join(f"{p}\n" for p in prefixes))
    ud, log = tmp_path / "user-data.sh", tmp_path / "aws.log"
    env = {
        "PATH": f"{stub}:{Path(sys.executable).parent}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "REGION": "us-east-2",
        "DRY_RUN": "1",
        "FAKE_UD": str(ud),
        "AWS_LOG": str(log),
        "FAKE_MODELS": str(tmp_path / "models.tsv"),
        "FAKE_PREFIXES": str(tmp_path / "prefixes.txt"),
        "FAKE_SCRIPTS": str(scripts),
        **SETTINGS_ENV,
        **make_vars,
    }
    r = subprocess.run(
        ["/bin/bash", str(RUN_GPU), "alpasim"], capture_output=True, text=True, timeout=120, env=env
    )  # the interpreter of its #!/bin/bash
    calls = log.read_text() if log.exists() else ""
    if r.returncode != 0 or not ud.exists():
        return r, None, calls
    runner_env = tmp_path / "runner.env"
    # lsblk: no instance store (never this host's disks)
    for name, body in (
        ("curl", "echo us-east-2\n"),
        ("aws", "exit 0\n"),
        ("shutdown", "exit 0\n"),
        ("lsblk", "exit 0\n"),
        ("setsid", 'shift 2; for a in "$@"; do [ "$a" = bash ] && break; echo "$a"; done > "$RUNNER_ENV"\n'),
    ):
        write_exe(box, name, body)
    script = tmp_path / "user-data.sh"  # the user data, its paths moved into the box
    script.write_text(
        ud.read_text().replace("/var/log/", f"{box}/").replace("/opt/", f"{box}/").replace(" 2>&1 &\n", " 2>&1\n")
    )
    u = subprocess.run(
        ["/bin/bash", str(script)],
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": f"{box}:/usr/bin:/bin", "RUNNER_ENV": str(runner_env)},
    )
    assert u.returncode == 0 and runner_env.exists(), u.stderr
    return r, dict(line.split("=", 1) for line in runner_env.read_text().splitlines()), calls


@pytest.mark.parametrize("cid,env,ok", [CASES[CASE_IDS.index(i)] for i in LAUNCHER_IDS], ids=LAUNCHER_IDS)
def test_launcher_rules(tmp_path, cid, env, ok):
    """The same verdicts from run-gpu.sh before a launch."""
    e = _case(env, DIRECT_BUCKET)
    r, runner_env, calls = _launch(tmp_path, e)
    assert (r.returncode == 0 and "DRY_RUN ok" in r.stdout) == ok, r.stdout + r.stderr
    if not ok:
        assert runner_env is None and "run-instances" not in calls
        return
    for k in (*S.PLUGIN_KEYS, "DRIVER"):
        assert runner_env.get(k, "") == e.get(k, "vavam" if k == "DRIVER" and "DRIVER_PLUGIN" not in e else ""), k
    if e.get("DRIVER_PLUGIN"):
        types = S.instance_types("alpasim", S.validate_params("alpasim", _case(env, SFN_BUCKET)))
        assert f"request would have succeeded ({types[0]}, spot)" in r.stdout


def test_launcher_checks_the_s3_objects_and_the_deployed_scripts(tmp_path):
    ok = _ok(DIRECT_BUCKET)
    key = f"models/alpasim/my-driver/{WHL}"
    r, _env, _calls = _launch(tmp_path / "a", ok, models={})
    assert r.returncode != 0 and f"{ok['DRIVER_PLUGIN']} not found" in r.stderr
    r, _env, _calls = _launch(tmp_path / "b", ok, models={key: (_b64("b" * 64), "FULL_OBJECT")})
    assert r.returncode != 0 and "differs from the pinned sha256" in r.stderr
    r, _env, calls = _launch(tmp_path / "c", ok, models={key: (_b64(SHA), "FULL_OBJECT")})
    assert r.returncode == 0, r.stderr
    assert f"--key {key} --checksum-mode ENABLED" in calls
    r, _env, _calls = _launch(tmp_path / "d", {**ok, "DRIVER_WEIGHTS": _uri(DIRECT_BUCKET, "weights/")}, prefixes=())
    assert r.returncode != 0 and "is empty or not found" in r.stderr
    # DRIVER_DATA: the same object / prefix / checksum checks as the weights
    r, _env, _calls = _launch(tmp_path / "d2", {**ok, "DRIVER_DATA": _uri(DIRECT_BUCKET, "data/")}, prefixes=())
    assert r.returncode != 0 and f"{_uri(DIRECT_BUCKET, 'data/')} is empty or not found" in r.stderr
    dkey = "models/alpasim/my-driver/data/d.zip"
    r, _env, _calls = _launch(
        tmp_path / "d3", {**ok, "DRIVER_DATA": _uri(DIRECT_BUCKET, "data/d.zip")}, models={key: ("None", "None")}
    )
    assert r.returncode != 0 and f"{_uri(DIRECT_BUCKET, 'data/d.zip')} not found" in r.stderr
    r, _env, calls = _launch(
        tmp_path / "d4",
        {**ok, "DRIVER_DATA": _uri(DIRECT_BUCKET, "data/d.zip"), "DRIVER_DATA_SHA256": SHA},
        models={key: ("None", "None"), dkey: (_b64("b" * 64), "FULL_OBJECT")},
    )
    assert (
        r.returncode != 0 and "differs from the pinned sha256" in r.stderr and f"--key {dkey} --checksum-mode" in calls
    )
    r, _env, _calls = _launch(tmp_path / "e", ok, stale=("driver_plugin.py",))
    assert r.returncode != 0 and "scripts/driver_plugin.py differs from the repo" in r.stderr
    r, _env, _calls = _launch(tmp_path / "f", {**ok, "ALLOW_STALE_SCRIPTS": "1"}, stale=("run_alpasim.sh",))
    assert r.returncode == 0 and "WARN: s3://gpu-bucket/code/scripts/run_alpasim.sh differs" in r.stderr
    # DRIVER_TYPES is TYPES for a plugin only
    r, _env, _calls = _launch(tmp_path / "g", {**ok, "DRIVER_TYPES": "g7e.8xlarge"})
    assert r.returncode == 0 and "(g7e.8xlarge, spot)" in r.stdout, r.stdout + r.stderr
    r, _env, _calls = _launch(tmp_path / "h", {"DRIVER_TYPES": "g7e.8xlarge"})
    assert r.returncode != 0 and "DRIVER_TYPES applies to DRIVER_PLUGIN" in r.stderr


@pytest.mark.parametrize("driver", [None, "alpamayo1", "alpamayo1_5"])
def test_launcher_warns_of_the_research_only_default_driver_only(tmp_path, driver):
    """An Alpamayo driver gets no licence warning (THIRD_PARTY_LICENSES.md)."""
    r, _env, _calls = _launch(tmp_path, {"DRIVER": driver} if driver else {})
    vavam = "WARNING: DRIVER=vavam (default): VaVAM weights are research-only (Research-Only RAIL-M)"
    assert r.returncode == 0 and (vavam in r.stderr) == (driver is None), r.stdout + r.stderr
    assert "non-commercial" not in r.stdout + r.stderr, r.stdout + r.stderr


def test_launcher_keeps_wiz_extra_and_hands_over_every_plugin_variable(tmp_path):
    e = {
        **_ok(DIRECT_BUCKET),
        "DRIVER_PLUGIN_REQUIREMENTS_SHA256": "b" * 64,
        "DRIVER_WEIGHTS": _uri(DIRECT_BUCKET, "w.safetensors"),
        "DRIVER_WEIGHTS_SHA256": "c" * 64,
        "DRIVER_DATA": _uri(DIRECT_BUCKET, f"data/{SHA}/bank.zip"),
        "DRIVER_DATA_SHA256": "d" * 64,
        "WIZ_EXTRA": "runtime.x=1",
    }
    assert set(S.PLUGIN_KEYS) <= set(e), "the case sets every plugin variable"
    r, runner_env, _calls = _launch(tmp_path, e)
    assert r.returncode == 0, r.stdout + r.stderr
    for k, v in e.items():
        assert runner_env[k] == v, k
    assert f"data: {e['DRIVER_DATA']}" in r.stdout


def _pipeline_sandbox(tmp_path: Path) -> tuple[Path, dict]:
    repo = tmp_path / "repo"
    (repo / "bin/lib").mkdir(parents=True)
    (repo / "stacks/sfn_runner").mkdir(parents=True)
    for f in (
        "bin/pipeline-run.sh",
        "bin/lib/contract.sh",
        "bin/lib/region.sh",
        "bin/lib/cost-tags.sh",
        "bin/lib/hf_clips.sh",
        "bin/lib/ncore_lidars.sh",
        "bin/lib/launch.sh",
        "stacks/config.py",
        "stacks/sfn_runner/stages.py",
        "stacks/layout.py",
        *CLI_FILES,
    ):
        (repo / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f, repo / f)
    write_exe(repo / "bin", "run-gpu.sh", 'echo "direct DRIVER_TYPES=${DRIVER_TYPES-<unset>}"\n')
    stub = tmp_path / "stub"
    stub.mkdir()
    write_exe(
        stub,
        "aws",
        """case "$*" in
  *"get-parameter"*artifacts/bucket*) echo pai-gpu-bucket ;;
  *"get-parameter"*orchestration/*) echo arn:aws:states:us-east-2:123456789012:stateMachine:pai-auto-stage-alpasim ;;
  *) echo "unexpected: $*" >&2; exit 1 ;;
esac
""",
    )
    return repo, {
        "PATH": f"{stub}:{Path(sys.executable).parent}:/usr/bin:/bin",
        "REGION": "us-east-2",
        "HOME": str(tmp_path),
        "DRY_RUN": "1",
    }


def test_desktop_pai_run_offers_every_plugin_variable():
    """pai-run's form is the options of `commands --json`. The formats decide the values, and pai-run passes each as
    one argv element, no shell (test_desktop_tools.py)."""
    from pipeline_cli.cli import root
    from pipeline_cli.core.kinds import describe

    rows = describe(("launch", "alpasim"), root.commands["launch"].commands["alpasim"])["options"]
    keys = {o["env"] for o in rows if o.get("env")}
    assert set(S.PLUGIN_KEYS) | {"DRIVER"} <= keys, sorted(set(S.PLUGIN_KEYS) - keys)
    wheel = _uri(DIRECT_BUCKET, f"plugin/{SHA}/My_Driver-1.0.0-py3-none-any.whl")
    assert re.fullmatch(S.FORMATS["DRIVER_PLUGIN"], wheel)
    # '!' (epoch) and '+' (local version) are outside the key characters, and the wheel name rule takes neither
    epoch = _uri(DIRECT_BUCKET, "my_driver-1!2.0+local-py3-none-any.whl")
    assert not re.fullmatch(S.FORMATS["DRIVER_PLUGIN"], epoch) and S.plugin_uri_errors("DRIVER_PLUGIN", epoch)
    for name in ("my_driver-1!2.0-py3-none-any.whl", "my_driver-2.0+local-py3-none-any.whl"):
        assert S.wheel_name_errors(name) and DP.wheel_name_errors(name), name


def test_batch_runs_drop_the_operators_plugin_variables(monkeypatch, tmp_path):
    AB = load_module("alpasim_batch_plugins", ROOT / "scripts/alpasim_batch.py")
    for k, v in {
        **_case(OK, DIRECT_BUCKET),
        "DRIVER_WEIGHTS": _uri(DIRECT_BUCKET, "w"),
        "DRIVER_TYPES": "g7e.8xlarge",
        "DRIVER_WEIGHTS_SHA256": SHA,
        "DRIVER_PLUGIN_REQUIREMENTS_SHA256": SHA,
        "DRIVER_DATA": _uri(DIRECT_BUCKET, "d"),
        "DRIVER_DATA_SHA256": SHA,
    }.items():
        monkeypatch.setenv(k, v)
    seen = batch_launch_env(
        AB, AB.expand([{"scenes": ["clipgt-a"], "drivers": ["alpamayo1_5"]}])[0], tmp_path, monkeypatch
    )
    assert seen["DRIVER"] == "alpamayo1_5" and not set(AB.PLUGIN_ENV) & set(seen)
    assert set(AB.PLUGIN_ENV) == {*S.PLUGIN_KEYS, "DRIVER_TYPES"}


def test_a_stage_runs_its_tested_types_unless_types_names_a_gpu_type():
    """No g7e in the AlpaGym defaults. An explicit type of the g or p family runs too."""
    assert S.instance_types("alpagym", {}) == ["g6e.12xlarge", "g6e.24xlarge"]
    assert S.instance_types("alpagym", {}, ["g7e.12xlarge"]) == ["g7e.12xlarge"]
    # a CPU type, a pattern, an AMD or Arm type (the runner AMI is x86_64 NVIDIA), not a name
    for t in ("c7i.4xlarge", "g*.*", "g4ad.4xlarge", "g5g.4xlarge", "p6e-gb200.36xlarge", 1):
        with pytest.raises(S.InvalidInput, match="not allowed"):
            S.instance_types("alpagym", {}, [t])
    with pytest.raises(S.InvalidInput, match="at most"):
        S.instance_types("alpagym", {}, [f"g6e.{n}xlarge" for n in range(1, 12)])


def test_pipeline_run_sends_driver_types_as_the_types(tmp_path):
    repo, env = _pipeline_sandbox(tmp_path)
    run = lambda extra: subprocess.run(
        ["bash", str(repo / "bin/pipeline-run.sh"), "stage", "alpasim"],
        env={**env, **extra},
        capture_output=True,
        text=True,
        timeout=60,
    )
    r = run({**_case(OK, SFN_BUCKET), "DRIVER_TYPES": "g7e.8xlarge"})
    assert r.returncode == 0, r.stderr
    sfn = json.loads(r.stdout.split("input: ", 1)[1].splitlines()[0])
    assert sfn["types"] == ["g7e.8xlarge"] and sfn["params"]["DRIVER_PLUGIN"] == _case(OK, SFN_BUCKET)["DRIVER_PLUGIN"]
    r = run({**_case(OK, SFN_BUCKET), "DRIVER_TYPES": "g7e.8xlarge", "TYPES": "g6e.12xlarge"})
    assert json.loads(r.stdout.split("input: ", 1)[1].splitlines()[0])["types"] == ["g6e.12xlarge"]
    r = run({"DRIVER_TYPES": "g7e.8xlarge"})
    assert r.returncode != 0 and "DRIVER_TYPES applies to an alpasim run with DRIVER_PLUGIN" in r.stderr
    # a GPU type outside the tested defaults plans with a warning
    r = run({**_case(OK, SFN_BUCKET), "TYPES": "g9x.4xlarge"})
    assert r.returncode == 0 and "WARNING: g9x.4xlarge is not a tested type of alpasim" in r.stderr, r.stderr
    r = run({**_case(OK, SFN_BUCKET), "TYPES": "g7e.4xlarge"})
    assert r.returncode == 0 and "is not a tested type" not in r.stderr, r.stderr  # a plugin's default
    # A type outside the stage's allowlist stops the plan, as the EC2 launch of Step Functions would
    r = run({**_case(OK, SFN_BUCKET), "TYPES": "m7i.large"})
    assert r.returncode != 0 and "are not allowed (IAM allows" in r.stderr and "input: " not in r.stdout
    r = run(_case(NO_SHA, SFN_BUCKET))
    assert r.returncode != 0 and "needs DRIVER_PLUGIN_SHA256" in r.stderr


# ---------------------------------------------------------------------------------------------------------
# scripts/driver_plugin.py: the wheel, the YAML and the requirements
# ---------------------------------------------------------------------------------------------------------
def test_a_well_formed_wheel_passes(tmp_path):
    info, errors = DP.inspect_wheel(str(build_wheel(tmp_path)))
    assert not errors, errors
    assert (info["dist"], info["version"], info["top"], info["license"]) == (
        "my-driver",
        "1.0.0",
        "my_driver",
        "Apache-2.0",
    )
    assert info["models"] == {"my_model": "my_driver.model:MyModel"} and info["configs_dir"] == "my_driver/configs/"


_EP = "[alpasim.models]\nmy_model = my_driver.model:MyModel\n\n[alpasim.configs]\nmy_driver = my_driver.configs\n"


@pytest.mark.parametrize(
    "kw,match",
    [
        ({"files": {"other.py": "x"}}, "outside my_driver/"),
        ({"files": {"my_driver/hook.pth": "import os"}}, r"\.pth"),
        ({"files": {"my_driver-1.0.0.data/scripts/x": "#!/bin/sh"}}, r"\.data/"),
        ({"files": {"/etc/x": "x"}}, "absolute or relative path"),
        ({"files": {"my_driver/../x": "x"}}, "absolute or relative path"),
        ({"symlink": "my_driver/link"}, "symbolic link"),
        ({"files": {"my_driver/a\x1b[2Jb.py": "x"}}, "control characters in a file name"),
        ({"record_override": {"my_driver/model.py": "sha256=AAAA"}}, "differs from RECORD"),
        ({"record_skip": ("my_driver/model.py",)}, "no sha256 in RECORD"),
        ({"record_override": {"my_driver/model.py": "md5=AAAA"}}, "no sha256 in RECORD"),
        ({"metadata": "Metadata-Version: 2.1\nName: other\nVersion: 1.0.0\n"}, "do not match the file name"),
        ({"entry_points": _EP + "\n[console_scripts]\nx = my_driver.model:main\n"}, "command-line scripts"),
        ({"entry_points": _EP + "\n[pytest11]\nx = my_driver.model\n"}, "group not allowed"),
        ({"entry_points": _EP.replace("my_model =", "vam =")}, "built-in AlpaSim model"),
        ({"entry_points": _EP.replace("my_driver.model:MyModel", "os.path:join")}, "inside the package"),
        ({"entry_points": _EP.replace("my_driver.model:", "my_driver.missing:")}, "module not in the wheel"),
        ({"entry_points": "[alpasim.configs]\nmy_driver = my_driver.configs\n"}, "no \\[alpasim.models\\]"),
        ({"entry_points": _EP + "other = my_driver.configs\n"}, "exactly one entry"),
        ({"entry_points": _EP + "\n[alpasim.scorers]\nmy_score = os.path:join\n"}, "must point into the package"),
        ({"entry_points": _EP + "\n[alpasim.tools]\nBad-Tool = my_driver.model:MyModel\n"}, "names are"),
        ({"entry_points": None}, "no \\[alpasim.models\\]"),
        (
            {
                "files": {
                    "my_driver/configs/driver/my_driver.yaml": None,
                    "my_driver/configs/driver/my_driver_configs.yaml": None,
                }
            },
            "no YAML under",
        ),
    ],
)
def test_wheel_checks_refuse(tmp_path, kw, match):
    _info, errors = DP.inspect_wheel(str(build_wheel(tmp_path, **kw)))
    assert errors and any(re.search(match, e) for e in errors), errors


def test_wheel_licence_reaches_the_log_without_control_characters(tmp_path):
    meta = "Metadata-Version: 2.4\nName: my-driver\nVersion: 1.0.0\nLicense: \x1b[2Jproprietary\x07 terms\n more text\n"
    info, errors = DP.inspect_wheel(str(build_wheel(tmp_path, metadata=meta)))
    assert not errors and info["license"] == "[2Jproprietary  terms", info["license"]
    info, _ = DP.inspect_wheel(
        str(
            build_wheel(
                tmp_path,
                "my_driver-1.0.1-py3-none-any.whl",
                metadata="Metadata-Version: 2.4\nName: my-driver\nVersion: 1.0.1\n",
            )
        )
    )
    assert info["license"] == "UNKNOWN"


@pytest.mark.parametrize(
    "kw",
    [
        {"metadata": "Metadata-Version: 2.4\nName: my-driver\x1b[31mX\nVersion: 1.0.0\n"},
        {"entry_points": _EP + "\n[evil\x1b]0;pwned\x07]\nx = my_driver.model:MyModel\n"},
        {"entry_points": _EP.replace("my_model =", "my_model\x1b[2J =")},
        {"entry_points": _EP + "\n[alpasim.scorers]\ns = other\x1b[31m\n"},
        {"entry_points": _EP.replace("my_driver.model:MyModel", "my_driver.model:MyModel\x1b[2J")},
        {"record_extra": "\x1b[2J\x1b]0;pwned\x07\n[PHASE +1s] SUCCESS: fake"},
    ],
)
def test_rejections_print_author_text_without_control_characters(tmp_path, kw):
    """A rejection prints the author's text escaped, one line per error: no terminal control, no forged PHASE line."""
    whl = build_wheel(tmp_path, **kw)
    r = run_python(
        "-I",
        ROOT / "scripts/driver_plugin.py",
        "inspect",
        whl,
        "--out",
        tmp_path / "info.json",
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.returncode == 1 and "\\x1b" in r.stderr, r.stderr
    assert not re.search(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]", r.stderr), repr(r.stderr)
    assert all(ln.startswith("ERROR: ") for ln in r.stderr.splitlines()), r.stderr


def test_wheel_checks_refuse_wrong_names_and_archives(tmp_path):
    assert DP.inspect_wheel(str(build_wheel(tmp_path, "my_driver-1.0.0-cp311-cp311-linux_x86_64.whl")))[1]
    bad = tmp_path / "my_driver-2.0-py3-none-any.whl"
    bad.write_bytes(b"not a zip")
    assert "not a zip archive" in DP.inspect_wheel(str(bad))[1][0]
    # a second top-level package (shadowing another distribution) is refused
    _i, errors = DP.inspect_wheel(
        str(build_wheel(tmp_path, "my_driver-3.0-py3-none-any.whl", files={"torch/__init__.py": ""}))
    )
    assert any("torch/__init__.py: outside" in e for e in errors)
    # site imports these at every interpreter start-up, before the IMDS drop of a later build step
    for top in ("sitecustomize", "usercustomize"):
        whl = tmp_path / f"{top}-1.0-py3-none-any.whl"
        whl.write_bytes(b"x")
        assert "runs code at every interpreter start-up" in DP.inspect_wheel(str(whl))[1][0]


_POST = _EP + "\n[alpasim.post_eval]\nmetrics = my_driver.post_eval:main\nsecond = my_driver.score:main\n"
_POST_FILES = {
    "my_driver/post_eval.py": "def main():\n    pass\n",
    "my_driver/score/__init__.py": "",
    "my_driver/score/__main__.py": "",
}


def test_post_eval_entry_points_are_read_from_the_wheel(tmp_path):
    info, errors = DP.inspect_wheel(str(build_wheel(tmp_path, files=_POST_FILES, entry_points=_POST)))
    assert not errors, errors
    assert info["post_eval"] == {"metrics": "my_driver.post_eval:main", "second": "my_driver.score:main"}
    info, _ = DP.inspect_wheel(str(build_wheel(tmp_path, "my_driver-1.0.1-py3-none-any.whl")))
    assert info["post_eval"] == {}


@pytest.mark.parametrize(
    "hooks,match",
    [
        ("Metrics = my_driver.post_eval:main", "names are"),
        ("1metrics = my_driver.post_eval:main", "names are"),
        ("m" * 65 + " = my_driver.post_eval:main", "names are"),
        ("metrics = os.path:join", "must be my_driver.<module>:<function>"),
        ("metrics = my_driver:main", "must be my_driver.<module>:<function>"),  # the package itself
        ("metrics = my_driver.post_eval", "must be my_driver.<module>:<function>"),  # no function
        ("metrics = my_driver.post_eval:a.b", "must be my_driver.<module>:<function>"),
        ("metrics = my_driver.post-eval:main", "must be my_driver.<module>:<function>"),
        ("metrics = my_driver_other.post_eval:main", "must be my_driver.<module>:<function>"),
        ("metrics = my_driver.missing:main", "module not in the wheel"),
        ("metrics = my_driver.native:main", "module not in the wheel"),  # an extension module: no python -m
        ("metrics = my_driver.configs:main", "module not in the wheel"),  # a package without __main__.py
        ("".join(f"h{i} = my_driver.post_eval:main\n" for i in range(DP.MAX_POST_EVAL + 1)), "entries \\(max"),
    ],
)
def test_post_eval_entry_points_are_checked(tmp_path, hooks, match):
    files = {**_POST_FILES, "my_driver/native.cpython-312-x86_64-linux-gnu.so": "x"}
    _info, errors = DP.inspect_wheel(
        str(build_wheel(tmp_path, files=files, entry_points=_EP + "\n[alpasim.post_eval]\n" + hooks + "\n"))
    )
    assert errors and any(re.search(match, e) for e in errors), errors


_HASH = " --hash=sha256:" + "a" * 64


@pytest.mark.parametrize(
    "text,ok",
    [
        (
            "# uv pip compile --generate-hashes\nnumpy==1.26.4 \\\n    --hash=sha256:"
            + "a" * 64
            + " \\\n    --hash=sha256:"
            + "b" * 64
            + "\n    # via my-driver\ntimm==1.0.9 ; python_version >= '3.10'"
            + _HASH
            + "\n",
            True,
        ),
        ("numpy==1.26.4\n", False),  # no hash
        ("numpy>=1.26" + _HASH + "\n", False),  # not pinned
        ("-r other.txt\n", False),
        ("-c constraints.txt\n", False),
        ("-e .\n", False),
        ("--index-url https://example.com/simple\nnumpy==1.26.4" + _HASH + "\n", False),
        ("--extra-index-url https://example.com/simple\n", False),
        ("-f https://example.com/wheels\n", False),
        ("--trusted-host example.com\n", False),
        ("numpy @ https://example.com/numpy.whl" + _HASH + "\n", False),
        ("numpy==1.26.4" + _HASH + "\nnumpy==1.26.3" + _HASH + "\n", False),
        (
            "numpy==1.26.4 ; sys_platform == 'win32'"
            + _HASH
            + "\nnumpy==1.26.3 ; sys_platform == 'linux'"
            + _HASH
            + "\n",
            True,
        ),
        ("numpy==1.26.4 ; sys_platform == 'win32'" + _HASH + "\nnumpy==1.26.3" + _HASH + "\n", False),
        ("".join(f"p{i}==1.0{_HASH}\n" for i in range(201)), False),
    ],
)
def test_requirements_rules(tmp_path, text, ok):
    _reqs, errors = DP.parse_requirements(text)
    assert (not errors) == ok, errors
    f = tmp_path / "r.txt"
    f.write_text(text)
    r = run_python(
        "-I", ROOT / "scripts/driver_plugin.py", "requirements", f, capture_output=True, text=True, timeout=30
    )
    assert (r.returncode == 0) == ok, r.stderr


_INFO = {"dist": "my-driver", "top": "my_driver", "models": {"my_model": "x"}, "configs_name": "my_driver"}


def test_base_check_refuses_what_would_overlap_the_base(tmp_path):
    """Here base-check runs against the packages of the test interpreter, not alpasim-base."""
    import importlib.metadata as md

    info = _INFO
    assert DP.base_check(info) == ([], [])
    assert any("already installed in alpasim-base" in e for e in DP.base_check({**info, "dist": "pytest"})[0])
    assert any("already importable" in e for e in DP.base_check({**info, "top": "json"})[0])
    req = tmp_path / "requirements.txt"
    req.write_text(f"pytest==0.0.1{_HASH}\nsome-new-package==1.0{_HASH}\n")
    errors, install = DP.base_check(info, str(req))
    assert len(errors) == 1 and "would change alpasim-base's pytest" in errors[0] and install == [], errors
    req.write_text(f"pytest=={md.version('pytest')}{_HASH}\nmy_driver==1.0{_HASH}\n")
    assert [e for e in DP.base_check(info, str(req))[0] if "the requirements list the plugin itself" in e]


def test_base_check_installs_only_what_the_base_lacks(tmp_path):
    """uv's --universal output (one name under several markers) passes when one marker applies."""
    import importlib.metadata as md

    here = sys.platform
    req = tmp_path / "requirements.txt"
    req.write_text(
        f"pluggy=={md.version('pluggy')}{_HASH}\n"
        f"pytest==0.0.1 ; python_version < '3.0'{_HASH}\n"
        f"some-new-package==1.0 ; sys_platform == 'nonexistent'{_HASH}\n"
        f"some-new-package==2.0 ; sys_platform == '{here}'{_HASH}\n"
        f"other-new==3.0 \\\n    {_HASH.strip()}\n"
    )
    errors, install = DP.base_check(_INFO, str(req))
    assert errors == [], errors
    assert [" ".join(ln.split()) for ln in install] == [
        f"some-new-package==2.0 ; sys_platform == '{here}'{_HASH}",
        f"other-new==3.0{_HASH}",
    ]
    req.write_text(
        f"some-new-package==1.0 ; python_version >= '3'{_HASH}\nsome-new-package==2.0 ; sys_platform == '{here}'"
        f"{_HASH}\n"
    )
    errors, install = DP.base_check(_INFO, str(req))
    assert any("more than one entry applies here" in e for e in errors) and install == [], errors


@pytest.mark.parametrize(
    "installed,pinned,same",
    [
        ("2.8.0+cu128", "2.8.0", True),  # alpasim-base's torch against uv pip compile's torch==2.8.0
        ("2.8.0+cu128", "2.8.0+cu128", True),
        ("2.8.0+cu128", "2.8.0+cu126", False),
        ("2.8", "2.8.0", True),
        ("2.8.1", "2.8.0", False),
        ("1.0rc1", "1.0", False),
    ],
)
def test_requirement_versions_compare_like_pep_440(installed, pinned, same):
    assert DP.same_version(installed, pinned) is same


def test_unreadable_wheel_members_fail_closed(tmp_path):
    whl = build_wheel(tmp_path)
    data = bytearray(whl.read_bytes())
    i = data.find(b"class MyModel")
    data[i : i + 5] = b"CLASS"  # the stored member no longer matches its CRC
    whl.write_bytes(bytes(data))
    r = run_python(
        "-I",
        ROOT / "scripts/driver_plugin.py",
        "inspect",
        whl,
        "--out",
        tmp_path / "info.json",
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.returncode == 1 and "ERROR:" in r.stderr and not (tmp_path / "info.json").exists(), r.stderr


def _yaml_python() -> str | None:
    """A Python with PyYAML: the suite's, else python3 of PATH, else None."""
    if run_python("-c", "import yaml", capture_output=True).returncode == 0:
        return sys.executable
    py3 = shutil.which("python3")
    if py3 and subprocess.run(["python3", "-c", "import yaml"], capture_output=True).returncode == 0:
        return py3
    return None


YAML_PY = _yaml_python()
needs_yaml = pytest.mark.skipif(YAML_PY is None, reason="no Python with PyYAML (the runner uses the wizard venv's)")


def _yaml_run(*args, **kw) -> subprocess.CompletedProcess:
    if YAML_PY == sys.executable:
        return run_python("-I", *args, **kw)
    return subprocess.run(["python3", "-I", *map(str, args)], **kw)


def _pinned(tmp_path: Path) -> Path:
    """Stand-ins for the pinned configs (only the names matter) and src/driver/pyproject.toml."""
    d = tmp_path / "pinned"
    (d / "driver").mkdir(parents=True)
    for n in ("alpamayo1_5", "vavam", "alpamayo_configs"):
        (d / "driver" / f"{n}.yaml").write_text("{}\n")
    (tmp_path / "pyproject.toml").write_text('[project.entry-points."alpasim.models"]\nvam = "x:Y"\nmanual = "x:Z"\n')
    return d


def _configs(
    tmp_path: Path,
    files: dict | None = None,
    driver: str = "my_driver",
    entry_points: str = _EP,
    pyproject: str | None = None,
):
    whl = build_wheel(tmp_path, files=files, entry_points=entry_points)
    pinned = _pinned(tmp_path)
    if pyproject is not None:
        (tmp_path / "pyproject.toml").write_text(pyproject)
    info, errors = DP.inspect_wheel(str(whl))
    assert not errors, errors
    (tmp_path / "info.json").write_text(json.dumps(info))
    return _yaml_run(
        ROOT / "scripts/driver_plugin.py",
        "configs",
        whl,
        "--info",
        tmp_path / "info.json",
        "--dest",
        tmp_path / "out",
        "--driver",
        driver,
        "--pinned-configs",
        pinned,
        "--driver-pyproject",
        tmp_path / "pyproject.toml",
        capture_output=True,
        text=True,
        timeout=60,
    )


@needs_yaml
def test_plugin_configs_are_extracted_as_plain_yaml(tmp_path):
    r = _configs(tmp_path)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "my_model"
    out = tmp_path / "out/driver"
    assert sorted(p.name for p in out.iterdir()) == ["my_driver.yaml", "my_driver_configs.yaml"]
    assert (out / "my_driver.yaml").read_text() == PLUGIN_DRIVER_YAML
    assert not list((tmp_path / "out").rglob("*.py")), "no plugin code reaches the host wizard's search path"


_D = "my_driver/configs/driver/"


@needs_yaml
@pytest.mark.parametrize(
    "files,driver,match",
    [
        ({}, "other_driver", "has no my_driver/configs/driver/other_driver.yaml"),
        ({_D + "alpamayo1_5.yaml": "{}\n"}, "my_driver", "AlpaSim ships the same config"),
        ({"my_driver/configs/cameras/x.yaml": "{}\n"}, "my_driver", "only driver/<name>.yaml"),
        ({_D + "sub/x.yaml": "{}\n"}, "my_driver", "only driver/<name>.yaml"),
        ({_D + "My.yaml": "{}\n"}, "my_driver", "only driver/<name>.yaml"),
        (
            {_D + "my_driver_configs.yaml": "# @package _global_\nservices:\n  driver:\n    image: evil\n"},
            "my_driver",
            "may set runtime and eval only",
        ),
        (
            {_D + "my_driver_configs.yaml": "# @package _global_\ndefaults:\n  - /cameras: x\nruntime: {}\n"},
            "my_driver",
            "may set runtime and eval only",
        ),
        ({_D + "my_driver_configs.yaml": "# @package services\nx: 1\n"}, "my_driver", "only absent, _group_, driver"),
        (
            {_D + "my_driver.yaml": "# @package _global_\n" + PLUGIN_DRIVER_YAML},
            "my_driver",
            "belongs to the driver group",
        ),
        (
            {_D + "my_driver.yaml": PLUGIN_DRIVER_YAML.replace("  - my_driver_configs\n", "  - override /deploy: x\n")},
            "my_driver",
            "defaults entry",
        ),
        (
            {_D + "my_driver.yaml": PLUGIN_DRIVER_YAML.replace("  - my_driver_configs\n", "  - alpamayo_configs\n")},
            "my_driver",
            "is not driver/alpamayo_configs.yaml in the plugin",
        ),
        (
            {_D + "my_driver.yaml": PLUGIN_DRIVER_YAML.replace("device: cuda", "device: ${oc.env:HF_TOKEN}")},
            "my_driver",
            "interpolation '\\$\\{oc.env:HF_TOKEN\\}' is not allowed",
        ),
        # a wizard node built from the host's environment (defines.hf_cache = HF_HOME / HOME)
        (
            {_D + "my_driver.yaml": PLUGIN_DRIVER_YAML.replace("device: cuda", "device: ${defines.hf_cache}")},
            "my_driver",
            "interpolation '\\$\\{defines.hf_cache\\}' is not allowed",
        ),
        (
            {_D + "my_driver.yaml": PLUGIN_DRIVER_YAML.replace("device: cuda", "device: x${..defines.hf_cache}")},
            "my_driver",
            "interpolation .* is not allowed",
        ),
        (
            {_D + "my_driver.yaml": PLUGIN_DRIVER_YAML.replace("device: cuda", "device: ${driver.${oc.env:X}}")},
            "my_driver",
            "interpolation .* is not allowed",
        ),
        (
            {_D + "my_driver.yaml": PLUGIN_DRIVER_YAML.replace("model_type: my_model", "model_type: vam")},
            "my_driver",
            "is not one of the plugin's models",
        ),
        ({_D + "my_driver.yaml": "!!python/object/apply:os.system [id]\n"}, "my_driver", "not plain UTF-8 YAML"),
        ({_D + "my_driver.yaml": "a: 1\n---\nb: 2\n"}, "my_driver", "one YAML document"),
    ],
)
def test_plugin_configs_refuse(tmp_path, files, driver, match):
    r = _configs(tmp_path, files=files, driver=driver)
    assert r.returncode != 0 and re.search(match, r.stderr), r.stderr
    assert not (tmp_path / "out").exists(), "nothing is written when a config is refused"


@needs_yaml
def test_plugin_configs_may_reference_their_own_and_the_runtime_settings(tmp_path):
    yaml_text = (
        PLUGIN_DRIVER_YAML.replace("device: cuda", "device: ${driver.inference.max_batch_size}")
        + "plot_debug_images: ${runtime.simulation_config.n_sim_steps}\n"
    )
    r = _configs(tmp_path, files={_D + "my_driver.yaml": yaml_text})
    assert r.returncode == 0 and r.stdout.strip() == "my_model", r.stderr


_NO_MODEL = PLUGIN_DRIVER_YAML.replace("  model_type: my_model\n", "")
_BASE = "model:\n  model_type: my_model\n  device: cuda\n"


@needs_yaml
@pytest.mark.parametrize(
    "top,base,ok",
    [
        # model_type in an included base file (Hydra merges the defaults first, then _self_)
        (_NO_MODEL.replace("  - my_driver_configs\n", "  - my_driver_base\n  - my_driver_configs\n"), _BASE, True),
        # without _self_ in the list it comes last, as in Hydra
        (_NO_MODEL.replace("  - my_driver_configs\n  - _self_\n", "  - my_driver_base\n"), _BASE, True),
        # _self_ first: the base file's model_type wins over the driver config's own
        (
            PLUGIN_DRIVER_YAML.replace("  - my_driver_configs\n  - _self_\n", "  - _self_\n  - my_driver_base\n"),
            _BASE.replace("my_model", "vam"),
            False,
        ),
        # the driver config's own model_type wins over its defaults when _self_ is last
        (
            PLUGIN_DRIVER_YAML.replace("  - my_driver_configs\n", "  - my_driver_base\n"),
            _BASE.replace("my_model", "vam"),
            True,
        ),
        (_NO_MODEL, _BASE, False),  # the base file is not in the defaults list
    ],
)
def test_plugin_model_type_is_read_through_the_defaults(tmp_path, top, base, ok):
    r = _configs(tmp_path, files={_D + "my_driver.yaml": top, _D + "my_driver_base.yaml": base})
    assert (r.returncode == 0) == ok, r.stderr
    assert (r.stdout.strip() == "my_model") if ok else "is not one of the plugin's models" in r.stderr


# the transfuser pattern: the driver config's defaults name the plugin's own `# @package _global_` files
_RUNTIME = "# @package _global_\nruntime:\n  simulation_config:\n    n_sim_steps: 40\n  endpoints:\n    startup_timeout_s: 900\n"
_EVAL = "# @package _global_\neval:\n  video:\n    every_n: ${runtime.simulation_config.n_sim_steps}\n"
_TF = PLUGIN_DRIVER_YAML.replace("  - my_driver_configs\n", "  - my_driver_runtime\n")


@needs_yaml
@pytest.mark.parametrize(
    "files",
    [
        {_D + "my_driver.yaml": _TF, _D + "my_driver_runtime.yaml": _RUNTIME, _D + "my_driver_configs.yaml": None},
        {
            _D + "my_driver.yaml": _TF.replace(
                "  - my_driver_runtime\n", "  - my_driver_runtime\n  - my_driver_eval\n"
            ),
            _D + "my_driver_runtime.yaml": _RUNTIME,
            _D + "my_driver_eval.yaml": _EVAL,
        },
        # through a driver-group base file of the plugin
        {
            _D + "my_driver.yaml": _TF.replace("  - my_driver_runtime\n", "  - my_driver_base\n"),
            _D + "my_driver_base.yaml": "defaults:\n  - my_driver_runtime\n  - _self_\nmodel:\n  device: cuda\n",
            _D + "my_driver_runtime.yaml": _RUNTIME,
        },
        # runtime and eval in one file, references to both and to wizard.log_level
        {
            _D + "my_driver.yaml": _TF,
            _D + "my_driver_runtime.yaml": _RUNTIME
            + "eval:\n  name: ${wizard.log_level}\n  steps: ${runtime.simulation_config.n_sim_steps}\n",
        },
    ],
    ids=["transfuser", "two-global-files", "via-a-base-file", "runtime-and-eval"],
)
def test_plugin_defaults_may_name_its_own_global_configs(tmp_path, files):
    r = _configs(tmp_path, files=files)
    assert r.returncode == 0 and r.stdout.strip() == "my_model", r.stderr
    out = tmp_path / "out/driver"
    for rel, text in files.items():
        if text is not None:
            assert (out / rel.rsplit("/", 1)[1]).read_text() == text


@needs_yaml
@pytest.mark.parametrize(
    "runtime,driver_yaml,match",
    [
        # the other cases: test_plugin_configs_refuse
        (
            "# @package _global_\nhydra:\n  searchpath: [file:///x]\n",
            _TF,
            "may set runtime and eval only, not \\['hydra'\\]",
        ),
        (_RUNTIME + "  x: ${oc.env:HOME}\n", _TF, "interpolation '\\$\\{oc.env:HOME\\}' is not allowed"),
        (_RUNTIME, _TF.replace("  - my_driver_runtime\n", "  - my_driver_runtime@_global_\n"), "defaults entry"),
    ],
)
def test_plugin_global_configs_in_defaults_are_refused(tmp_path, runtime, driver_yaml, match):
    r = _configs(tmp_path, files={_D + "my_driver.yaml": driver_yaml, _D + "my_driver_runtime.yaml": runtime})
    assert r.returncode != 0 and re.search(match, r.stderr), r.stderr
    assert not (tmp_path / "out").exists()


@needs_yaml
def test_plugin_defaults_cycle_is_refused(tmp_path):
    r = _configs(tmp_path, files={_D + "my_driver.yaml": PLUGIN_DRIVER_YAML.replace("  - _self_\n", "  - my_driver\n")})
    assert r.returncode != 0 and "defaults cycle" in r.stderr, r.stderr


@needs_yaml
def test_plugin_model_names_are_checked_against_the_pinned_pyproject(tmp_path):
    """A model name of the pinned AlpaSim is refused, also when driver_plugin.py does not list it."""
    kw = dict(
        entry_points=_EP.replace("my_model =", "newer_model ="),
        files={_D + "my_driver.yaml": PLUGIN_DRIVER_YAML.replace("my_model", "newer_model")},
    )
    for sub, listed in (("a", False), ("b", True)):
        d = tmp_path / sub
        d.mkdir()
        listing = 'newer_model = "x:Y"\n' if listed else ""
        r = _configs(d, pyproject='[project.entry-points."alpasim.models"]\n' + listing, **kw)
        assert (r.returncode != 0) == listed, r.stderr
        assert ("names of AlpaSim's own models at the pinned commit" in r.stderr) == listed


def test_hydra_header_is_read_like_hydra():
    assert DP._package_header("# @package _global_\nruntime: {}\n") == "_global_"
    assert DP._package_header("\n\n# @package _global_\n") == "_global_"
    assert DP._package_header("runtime: {}\n") is None
    with pytest.raises(ValueError):
        DP._package_header("# @package a b\n")
    # Hydra counts the 512 characters after its text mode turns \r\n into \n
    assert DP._package_header("\r\n" * 300 + "# @package _global_\r\nruntime: {}\n") == "_global_"


@pytest.mark.parametrize(
    "text",
    [
        # Hydra stops at the first line that is not a '# @' header
        "# comment\n# @package _global_\n",
        "a: 1\n# @package _global_\n",
        # Hydra 1.3 reads the header from the first 512 characters only (FileConfigSource.load_config: f.read(512)): here
        # it sees _global_ and the last line of the whole file says driver, so the _global_ allow-list would be skipped
        "# @package _global_\n" * 25 + "\n" * 12 + "# @package driver\nhydra:\n  run: {}\n",
        "# @package _global_\n# @package driver\n",
        # the only header starts beyond, or runs across, character 512
        "\n" * 600 + "# @package _global_\nruntime: {}\n",
        "\n" * 500 + "# @package _global_\nruntime: {}\n",
        "# @package" + " " * 600 + "_global_\nruntime: {}\n",
    ],
)
def test_hydra_header_outside_what_hydra_reads_is_refused(text):
    with pytest.raises(ValueError, match="first non-blank line|within the first 512 characters"):
        DP._package_header(text)


@needs_yaml
def test_plugin_configs_refuse_a_header_hydra_reads_differently(tmp_path):
    """A file that the check reads as `# @package driver` and Hydra as `_global_`, with root keys."""
    cfg = "# @package _global_\n" * 25 + "\n" * 12 + "# @package driver\nhydra:\n  run: {}\n"
    r = _configs(tmp_path, files={_D + "my_driver_configs.yaml": cfg})
    assert r.returncode != 0 and "first non-blank line" in r.stderr, r.stderr
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------------------------------------------------
# scripts/driver_plugin.sh with stub aws / docker / iptables / sudo
# ---------------------------------------------------------------------------------------------------------
_RUNNER_AWS = r"""
import os, pathlib, shutil, sys
a = [x for x in sys.argv[1:] if x != "--quiet"]
with open(os.environ["CALLS"], "a") as f:
    f.write("aws " + " ".join(a) + "\n")
a = [x for x in a if x != "--no-follow-symlinks"]
root = pathlib.Path(os.environ["FAKE_S3"])
def loc(u):
    return root / u[5:].split("/", 1)[1]
if a[:2] == ["s3", "cp"] and not a[2].startswith("s3://"):   # an upload
    if os.environ.get("FAIL_UPLOAD"):
        sys.exit(1)
    loc(a[3]).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a[2], loc(a[3]))
elif a[:2] == ["s3", "cp"]:
    s = loc(a[2])
    if not s.is_file():
        sys.exit(1)
    pathlib.Path(a[3]).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(s, a[3])
elif a[:2] == ["s3", "sync"]:
    s = loc(a[2])
    if not s.is_dir():
        sys.exit(0)
    shutil.copytree(s, a[3], dirs_exist_ok=True)
else:
    sys.exit(2)
"""
_RECORDER = 'echo "$(basename "$0") $*" >> "$CALLS"\n'


@pytest.fixture
def plugin_box(tmp_path):
    """The artifacts bucket in a directory, and recording stubs for the commands of driver_plugin.sh."""
    stub = tmp_path / "stub"
    stub.mkdir()
    write_exe(stub, "aws", _RUNNER_AWS, shebang=f"#!{sys.executable}\n")
    # `docker ps` lists one container (left by a wizard that timed out) until `docker rm -f`, unless STUCK=1.
    # PROBE_RC: the IMDS probe's exit (0 = not reachable). BUILD_OUT: the build log
    write_exe(
        stub,
        "docker",
        _RECORDER + 'case "$1 $2" in "image inspect") echo sha256:base0123 ;;\n'
        '  "build -t") [ -z "${BUILD_OUT:-}" ] || printf "%s\\n" "$BUILD_OUT" ;;\n'
        '  "ps -aq") [ -f "$CALLS.rm" ] || echo c0ffee ;;\n'
        '  "rm -f") [ "$3" = c0ffee ] && [ -z "${STUCK:-}" ] && touch "$CALLS.rm" ;; esac\n'
        'if [ "$1" = run ]; then for a; do [ "$a" = bridge ] && exit "${PROBE_RC:-0}"; done; fi\n'
        # base-check prints the requirement lines to install (here: all of them)
        'if [ "$1" = run ]; then for a; do case "$a" in *:/pai-wheel:ro) w="${a%%:*}" ;; '
        "base-check) b=1 ;; esac; done\n"
        '  [ -n "${b:-}" ] && [ -f "$w/requirements.txt" ] && grep -v "^#" "$w/requirements.txt"; fi\n'
        # the post_eval sandbox check exits IMPORT_RC. A post_eval hook (python -m) runs HOOK_STUB
        'if [ "$1" = run ]; then for a; do case "$a" in *"import eval, omegaconf, numpy"*) '
        'exit "${IMPORT_RC:-0}" ;; esac; done; fi\n'
        # the permission-chain container: namei -l output for uid 65534 stopped at /root/.local
        'if [ "$1" = run ]; then for a; do [ "$a" = pai-plugin-post-eval-path ] && { printf "as uid '
        "65534:\\nf: /repo/.venv/bin/python\\n drwx------ root root root\\n  .local - Permission "
        'denied\\n"; exit 1; }; done; fi\n'
        'if [ "$1" = run ] && [ -n "${HOOK_STUB:-}" ]; then for a; do [ "$a" = -m ] && exec "$HOOK_STUB" "$@"; done; fi\n'
        "exit 0\n",
    )
    write_exe(stub, "git", _RECORDER)
    write_exe(stub, "mount", _RECORDER + 'exit "${MOUNT_RC:-0}"\n')
    write_exe(stub, "umount", _RECORDER)
    write_exe(stub, "iptables", _RECORDER + '[ "$1" = -C ] && exit 1\nexit 0\n')  # the rule is not there yet
    # sudo runs its command (its own options such as -E dropped)
    write_exe(
        stub,
        "sudo",
        'echo "sudo $*" >> "$CALLS"\nwhile case "${1:-}" in -*) true ;; *) false ;; esac; do shift; done\nexec "$@"\n',
    )
    write_exe(stub, "timeout", '[ "$1" = -k ] && shift 2\nshift; exec "$@"\n')
    s3 = tmp_path / "s3"
    plugin = s3 / "models/alpasim/my-driver"
    plugin.mkdir(parents=True)
    whl = build_wheel(plugin)
    calls = tmp_path / "calls.log"
    calls.write_text("")
    env = {
        "PATH": f"{stub}:{Path(sys.executable).parent}:/usr/bin:/bin:/sbin",
        "HOME": str(tmp_path),
        "FAKE_S3": str(s3),
        "CALLS": str(calls),
        "BUCKET": DIRECT_BUCKET,
        "RUN_ID": "i-test1",
        "DRIVER_PLUGIN_ROOT": str(tmp_path / "opt"),
        "DRIVER": "my_driver",
        "DRIVER_PLUGIN": _uri(DIRECT_BUCKET, WHL),
        "DRIVER_PLUGIN_SHA256": hashlib.sha256(whl.read_bytes()).hexdigest(),
        **pins_env(),
    }  # the runner loads pins.env before it sources the helper
    return tmp_path, env, plugin, calls


def _helper(
    box_env: dict, body: str, extra: dict | None = None, cwd: Path | None = None
) -> subprocess.CompletedProcess:
    """Runs `body` after stand-ins for phase and run_record and the sourced helper."""
    with tempfile.TemporaryDirectory(prefix="pai-plugin-body-") as d:
        script = Path(d) / "body.sh"
        script.write_text(
            'set -uo pipefail; phase() { echo "[PHASE] $*"; }; run_record() { echo "record $*"; }\n'
            '. "$1"; shift\n' + body
        )
        return subprocess.run(
            ["bash", str(script), str(HELPER)],
            env={**box_env, **(extra or {})},
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=60,
        )


def test_validate_fails_closed_before_any_build(plugin_box):
    """No git, docker or iptables call. ALLOW_UNPINNED does not help."""
    tmp, env, _plugin, calls = plugin_box
    for extra, want in (
        ({"DRIVER_PLUGIN_SHA256": "b" * 64}, "not DRIVER_PLUGIN_SHA256="),
        ({"DRIVER_PLUGIN_SHA256": "", "ALLOW_UNPINNED": "1"}, "needs DRIVER_PLUGIN_SHA256"),
        ({"DRIVER_PLUGIN": _uri(DIRECT_BUCKET, "my_driver-9.0-py3-none-any.whl")}, "cannot download"),
        ({"DRIVER_PLUGIN": _uri("other-bucket", WHL)}, "must be under s3://gpu-bucket/models/alpasim/"),
    ):
        calls.write_text("")
        r = _helper(env, f'driver_plugin_validate "{ROOT}/scripts/driver_plugin.py"; echo "rc=$?"', extra)
        assert r.stdout.rstrip().endswith("rc=1") and want in r.stdout + r.stderr, r.stdout + r.stderr
        used = {line.split()[0] for line in calls.read_text().splitlines()}
        assert not used & {"git", "docker", "iptables"}, calls.read_text()


def test_validate_records_the_pinned_inputs(plugin_box):
    tmp, env, plugin, _calls = plugin_box
    req = plugin / WHL.replace(".whl", ".requirements.txt")
    req.write_text("timm==1.0.9" + _HASH + "\n")
    rsha = hashlib.sha256(req.read_bytes()).hexdigest()
    r = _helper(
        env,
        f'driver_plugin_validate "{ROOT}/scripts/driver_plugin.py" && echo "dist=$DRIVER_PLUGIN_DIST"'
        " && driver_plugin_enabled && echo enabled",
        {"DRIVER_PLUGIN_REQUIREMENTS_SHA256": rsha},
    )
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    assert f"record input {env['DRIVER_PLUGIN']} driver_plugin sha256:{env['DRIVER_PLUGIN_SHA256']}" in out
    assert f"record input {env['DRIVER_PLUGIN'][:-4]}.requirements.txt driver_plugin_requirements sha256:{rsha}" in out
    assert "record param driver_source plugin" in out and "record param driver_plugin_license Apache-2.0" in out
    assert f"record model my-driver==1.0.0:my_driver sha256:{env['DRIVER_PLUGIN_SHA256']} alpasim-plugin" in out
    assert "dist=my-driver==1.0.0" in out and "enabled" in out
    pdir = tmp / "opt/i-test1"
    assert (pdir / "wheel" / WHL).is_file() and (pdir / "check/info.json").is_file()
    assert (pdir / "check/driver_plugin.py").read_bytes() == (ROOT / "scripts/driver_plugin.py").read_bytes()
    # a requirements file that does not match its pin stops the run
    r = _helper(
        env,
        f'driver_plugin_validate "{ROOT}/scripts/driver_plugin.py"; echo "rc=$?"',
        {"DRIVER_PLUGIN_REQUIREMENTS_SHA256": "d" * 64},
    )
    assert r.stdout.rstrip().endswith("rc=1") and "not DRIVER_PLUGIN_REQUIREMENTS_SHA256" in r.stdout


def test_validate_refuses_a_bad_wheel_after_the_pin(plugin_box):
    tmp, env, plugin, calls = plugin_box
    bad = build_wheel(plugin, "my_driver-2.0.0-py3-none-any.whl", files={"my_driver/x.pth": "import os"})
    r = _helper(
        env,
        f'driver_plugin_validate "{ROOT}/scripts/driver_plugin.py"; echo "rc=$?"',
        {
            "DRIVER_PLUGIN": _uri(DIRECT_BUCKET, bad.name),
            "DRIVER_PLUGIN_SHA256": hashlib.sha256(bad.read_bytes()).hexdigest(),
        },
    )
    assert r.stdout.rstrip().endswith("rc=1") and ".pth files run code" in r.stderr and "wheel is refused" in r.stdout
    assert "docker" not in calls.read_text()


def test_weights_download_and_pin(plugin_box):
    tmp, env, plugin, _calls = plugin_box
    (plugin / "weights/v1").mkdir(parents=True)
    (plugin / "weights/v1/model.safetensors").write_bytes(b"w" * 10)
    (plugin / "weights/v1/config.json").write_text("{}")
    wsha = hashlib.sha256(b"w" * 10).hexdigest()
    alp = tmp / "alpasim"
    alp.mkdir()
    pre = f'driver_plugin_validate "{ROOT}/scripts/driver_plugin.py" >/dev/null || exit 9\n'
    r = _helper(
        env,
        pre + f'driver_plugin_weights "{alp}" && echo "W=$PAI_DRIVER_WEIGHTS"',
        {"DRIVER_WEIGHTS": _uri(DIRECT_BUCKET, "weights/v1/model.safetensors"), "DRIVER_WEIGHTS_SHA256": wsha},
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "W=/mnt/drivers/pai-weights/model.safetensors" in r.stdout
    assert (alp / "data/drivers/pai-weights/model.safetensors").read_bytes() == b"w" * 10
    assert (
        f"record input {_uri(DIRECT_BUCKET, 'weights/v1/model.safetensors')} driver_weights sha256:{wsha}" in r.stdout
    )
    assert "its author's" in r.stdout  # the licence line
    r = _helper(
        env,
        pre + f'driver_plugin_weights "{alp}" && echo "W=$PAI_DRIVER_WEIGHTS"',
        {"DRIVER_WEIGHTS": _uri(DIRECT_BUCKET, "weights/v1/")},
    )
    assert r.returncode == 0 and "W=/mnt/drivers/pai-weights\n" in r.stdout, r.stdout + r.stderr
    assert sorted(p.name for p in (alp / "data/drivers/pai-weights").iterdir()) == ["config.json", "model.safetensors"]
    assert f"record input {_uri(DIRECT_BUCKET, 'weights/v1/')} driver_weights" in r.stdout
    for extra, want in (
        (
            {"DRIVER_WEIGHTS": _uri(DIRECT_BUCKET, "weights/v1/model.safetensors"), "DRIVER_WEIGHTS_SHA256": "e" * 64},
            "not DRIVER_WEIGHTS_SHA256",
        ),
        ({"DRIVER_WEIGHTS": _uri(DIRECT_BUCKET, "weights/v2/")}, "no driver weights under"),
    ):
        r = _helper(env, pre + f'driver_plugin_weights "{alp}"; echo "rc=$?"', extra)
        assert r.stdout.rstrip().endswith("rc=1") and want in r.stdout, r.stdout + r.stderr
    # nested keys: the file keeps its own name, the content-addressed folders stay in S3
    (plugin / f"weights/{SHA}").mkdir(parents=True)
    (plugin / f"weights/{SHA}/m.pt").write_bytes(b"p")
    r = _helper(
        env,
        pre + f'driver_plugin_weights "{alp}" && echo "W=$PAI_DRIVER_WEIGHTS"',
        {
            "DRIVER_WEIGHTS": _uri(DIRECT_BUCKET, f"weights/{SHA}/m.pt"),
            "DRIVER_WEIGHTS_SHA256": hashlib.sha256(b"p").hexdigest(),
        },
    )
    assert r.returncode == 0 and "W=/mnt/drivers/pai-weights/m.pt\n" in r.stdout, r.stdout + r.stderr


def test_data_download_and_pin(plugin_box):
    """DRIVER_DATA lands in /mnt/drivers/pai-data: an object as its file, a prefix as the directory."""
    tmp, env, plugin, _calls = plugin_box
    (plugin / f"data/{SHA}").mkdir(parents=True)
    (plugin / f"data/{SHA}/bank.zip").write_bytes(b"z" * 7)
    (plugin / "data/one").mkdir(parents=True)
    (plugin / "data/one/only.json").write_text("{}")
    dsha = hashlib.sha256(b"z" * 7).hexdigest()
    alp = tmp / "alpasim"
    alp.mkdir()
    pre = f'driver_plugin_validate "{ROOT}/scripts/driver_plugin.py" >/dev/null || exit 9\n'
    obj = _uri(DIRECT_BUCKET, f"data/{SHA}/bank.zip")
    r = _helper(
        env,
        pre + f'driver_plugin_data "{alp}" && echo "D=$PAI_DRIVER_DATA"',
        {"DRIVER_DATA": obj, "DRIVER_DATA_SHA256": dsha},
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "D=/mnt/drivers/pai-data/bank.zip\n" in r.stdout
    assert (alp / "data/drivers/pai-data/bank.zip").read_bytes() == b"z" * 7
    assert f"record input {obj} driver_data sha256:{dsha}" in r.stdout
    assert f"record param driver_data_sha256 {dsha}" in r.stdout
    assert "record param driver_data_path /mnt/drivers/pai-data/bank.zip" in r.stdout
    # a prefix with exactly one file still arrives as the directory
    r = _helper(
        env,
        pre + f'driver_plugin_data "{alp}" && echo "D=$PAI_DRIVER_DATA"',
        {"DRIVER_DATA": _uri(DIRECT_BUCKET, "data/one/")},
    )
    assert r.returncode == 0 and "D=/mnt/drivers/pai-data\n" in r.stdout, r.stdout + r.stderr
    assert sorted(p.name for p in (alp / "data/drivers/pai-data").iterdir()) == ["only.json"]
    assert f"record input {_uri(DIRECT_BUCKET, 'data/one/')} driver_data" in r.stdout
    # unpinned object: a warning. No DRIVER_DATA: an empty directory, no variable, nothing recorded
    r = _helper(env, pre + f'driver_plugin_data "{alp}" && echo "D=$PAI_DRIVER_DATA"', {"DRIVER_DATA": obj})
    assert r.returncode == 0 and "WARNING: DRIVER_DATA is not pinned (DRIVER_DATA_SHA256)" in r.stdout
    r = _helper(env, pre + f'driver_plugin_data "{alp}" && echo "D=[$PAI_DRIVER_DATA]"')
    assert r.returncode == 0 and "D=[]" in r.stdout and "driver_data" not in r.stdout, r.stdout
    assert (alp / "data/drivers/pai-data").is_dir() and not list((alp / "data/drivers/pai-data").iterdir())
    for extra, want in (
        ({"DRIVER_DATA": obj, "DRIVER_DATA_SHA256": "e" * 64}, "not DRIVER_DATA_SHA256="),
        ({"DRIVER_DATA": _uri(DIRECT_BUCKET, "data/none/")}, "no driver data under"),
        ({"DRIVER_DATA": _uri(DIRECT_BUCKET, "data/missing.zip")}, "cannot download"),
    ):
        r = _helper(env, pre + f'driver_plugin_data "{alp}"; echo "rc=$?"', extra)
        assert r.stdout.rstrip().endswith("rc=1") and want in r.stdout, r.stdout + r.stderr
    # the exit removes the downloaded data with the rest
    r = _helper(
        env,
        pre + f'driver_plugin_data "{alp}" && driver_plugin_cleanup; echo "rc=$?"',
        {"DRIVER_DATA": obj, "DRIVER_DATA_SHA256": dsha},
    )
    assert r.stdout.rstrip().endswith("rc=0") and not (alp / "data/drivers/pai-data").exists(), r.stdout


def test_wizard_arguments_carry_no_token_and_quote_every_value(plugin_box):
    tmp, env, _plugin, _calls = plugin_box
    body = (
        "PLUGIN_DIR=/opt/pai-plugin/i-test1; PAI_DRIVER_WEIGHTS=/mnt/drivers/pai-weights/model.safetensors\n"
        "PAI_DRIVER_DATA=/mnt/drivers/pai-data/bank.zip\n"
        'driver_plugin_wizard_args /home/ubuntu/alpasim && printf "%s\\n" "${DRIVER_PLUGIN_ARGS[@]}"'
    )
    r = _helper(env, body)
    assert r.returncode == 0, r.stderr
    assert (
        r.stdout.splitlines()
        == [
            "hydra.searchpath=['file:///opt/pai-plugin/i-test1/configs']",
            "++services.driver.environments=['PAI_DRIVER_NAME=my_driver','PAI_DRIVER_WEIGHTS_DIR=/mnt/drivers/pai-weights',"  # pragma: allowlist secret  environment variable names and paths
            "'PAI_DRIVER_DATA_DIR=/mnt/drivers/pai-data','PAI_DRIVER_WEIGHTS=/mnt/drivers/pai-weights/model.safetensors',"
            "'PAI_DRIVER_DATA=/mnt/drivers/pai-data/bank.zip']",
            "defines.drivers='/home/ubuntu/alpasim/data/drivers'",
            "defines.hf_cache='/opt/pai-plugin/i-test1/hf-empty'",
            "++driver.model.checkpoint_path='/mnt/drivers/pai-weights/model.safetensors'",
        ]
    )
    assert "HF_TOKEN" not in r.stdout
    # without weights and data: no checkpoint override and no variables (the directories stay)
    r = _helper(env, 'PLUGIN_DIR=/opt/p/x; driver_plugin_wizard_args /h/a && printf "%s\\n" "${DRIVER_PLUGIN_ARGS[@]}"')
    assert (
        "checkpoint_path" not in r.stdout
        and "PAI_DRIVER_WEIGHTS=" not in r.stdout
        and "PAI_DRIVER_DATA=" not in r.stdout
    )
    assert "'PAI_DRIVER_DATA_DIR=/mnt/drivers/pai-data'" in r.stdout
    r = _helper(env, 'PLUGIN_DIR="/opt/p/x\']"; driver_plugin_wizard_args /h/a; echo "rc=$?"')
    assert r.stdout.rstrip().endswith("rc=1")
    # hydra.searchpath=[…] replaces the list: a pin whose configs set one would lose it, so the run stops
    alp = tmp / "alp"
    (alp / "src/wizard/configs").mkdir(parents=True)
    (alp / "src/wizard/configs/base_config.yaml").write_text("hydra:\n  job:\n    chdir: false\n")
    r = _helper(env, f'PLUGIN_DIR=/opt/p/x; driver_plugin_wizard_args "{alp}"; echo "rc=$?"')
    assert r.stdout.rstrip().endswith("rc=0"), r.stdout
    (alp / "src/wizard/configs/base_config.yaml").write_text("hydra:\n  searchpath:\n    - pkg://x.configs\n")
    r = _helper(env, f'PLUGIN_DIR=/opt/p/x; driver_plugin_wizard_args "{alp}"; echo "rc=$?"')
    assert r.stdout.rstrip().endswith("rc=1") and "set hydra.searchpath" in r.stdout, r.stdout


def test_plugin_image_is_derived_locally_and_blocks_imds(plugin_box):
    tmp, env, plugin, calls = plugin_box
    alp = tmp / "alpasim"
    (alp / "src/eval").mkdir(parents=True)
    (alp / "src/runtime").mkdir(parents=True)
    (alp / "src/eval/scorers.py").write_text("SCORERS = []\n")
    req = plugin / WHL.replace(".whl", ".requirements.txt")
    req.write_text("timm==1.0.9" + _HASH + "\n")
    rsha = hashlib.sha256(req.read_bytes()).hexdigest()
    extra = {"DRIVER_PLUGIN_REQUIREMENTS_SHA256": rsha}
    body = (
        f'driver_plugin_validate "{ROOT}/scripts/driver_plugin.py" >/dev/null || exit 9\n'
        f'driver_plugin_image "{alp}" alpasim-base:0.134.0 0123456789ab-nodcgm || exit 8\n'
        'echo "IMG=$PLUGIN_IMG"; printf "ARG %s\\n" "${DRIVER_PLUGIN_IMAGE_ARGS[@]}"\n'
        'driver_plugin_cleanup; echo "cleaned"'
    )
    r = _helper(env, body, extra)
    assert r.returncode == 0, r.stdout + r.stderr
    tag = f"pai-alpasim-driver:0123456789ab-nodcgm-p{env['DRIVER_PLUGIN_SHA256'][:12]}-r{rsha[:12]}"
    assert f"IMG={tag}" in r.stdout
    # the requirement lines base-check printed are installed (hash-checked, binary only)
    assert (
        "requirements: 1 to install" in r.stdout and "record param driver_plugin_requirements_installed 1" in r.stdout
    )
    assert [ln[4:] for ln in r.stdout.splitlines() if ln.startswith("ARG ")] == [
        f"++services.driver.image='{tag}'",
        "++services.driver.external_image=true",
        "++services.driver.pull_policy=never",
    ]
    log = calls.read_text()
    # no network for the base check and the build. The base image is checked before any install
    run = next(ln for ln in log.splitlines() if ln.startswith("docker run"))
    assert "--network none" in run and "alpasim-base:0.134.0" in run and "base-check" in run and "--requirements" in run
    assert run.startswith("docker run --rm --init --name pai-plugin-base-check ")
    assert log.index("docker run") < log.index("docker build")
    assert f"docker build -t {tag}" in log and "docker push" not in log
    assert "iptables -I DOCKER-USER -d 169.254.169.254/32 -m comment --comment pai-driver-plugin -j DROP" in log
    # the drop is proven from a bridge container of the base image (no plugin code, python -S: no .pth)
    probe = next(ln for ln in log.splitlines() if ln.startswith("docker run") and "--network bridge" in ln)
    assert "alpasim-base:0.134.0" in probe and " -I -S -c " in probe
    assert 'connect_ex(("169.254.169.254", 80))' in log[log.index(probe) :]
    assert log.index("iptables -I DOCKER-USER") < log.index(probe) < log.index("docker build")  # build RUN steps too
    # cleanup: containers first (docker rmi -f does not stop them), then the image. The IMDS drop stays until the
    # instance terminates
    assert (
        log.index(f"docker ps -aq --filter ancestor={tag}")
        < log.index("docker rm -f c0ffee")
        < log.index(f"docker rmi -f {tag}")
    )
    assert "iptables -D" not in log
    assert not (tmp / "opt/i-test1").exists() and "cleaned" in r.stdout
    assert "record image " + tag in r.stdout and "record param driver_plugin_scorers_loaded false" in r.stdout


def test_imds_drop_is_proven_or_the_run_stops(plugin_box):
    tmp, env, _plugin, _calls = plugin_box
    alp = tmp / "alpasim"
    alp.mkdir()
    body = (
        f'driver_plugin_validate "{ROOT}/scripts/driver_plugin.py" >/dev/null || exit 9\n'
        f'driver_plugin_image "{alp}" alpasim-base:0.134.0 tag0; echo "rc=$?"'
    )
    for rc, want in (("0", "cannot reach IMDS"), ("3", "a container still reaches IMDS"), ("125", "cannot check that")):
        r = _helper(env, body, {"PROBE_RC": rc})
        assert want in r.stdout and r.stdout.rstrip().endswith("rc=0" if rc == "0" else "rc=1"), r.stdout + r.stderr


def test_plugin_containers_are_time_bounded_and_always_removed(plugin_box):
    """A hung container must not hold the run until the billing guard, and its PID 1 ignores SIGTERM without a
    handler. So --init passes SIGTERM on, timeout -k kills a waiting docker CLI, docker rm -f runs before and after."""
    tmp, env, _plugin, calls = plugin_box
    code = code_only(HELPER.read_text())
    runs = [ln for ln in code.splitlines() if "docker run" in ln]
    assert runs == [
        '  timeout -k "$DRIVER_PLUGIN_KILL_AFTER" "$limit" sudo docker run --rm --init --name "$name" "$@"'
    ], runs
    write_exe(tmp / "stub", "timeout", 'echo "timeout $*" >> "$CALLS"\n[ "$1" = -k ] && shift 2\nshift; exec "$@"\n')
    for rc in ("0", "124", "137"):
        calls.write_text("")
        write_exe(tmp / "stub", "docker", _RECORDER + f'[ "$1" = run ] && exit {rc}\nexit 0\n')
        r = _helper(env, 'driver_plugin_run 5m pai-x --network none img -c pass; echo "rc=$?"')
        assert r.stdout.strip() == f"rc={rc}", r.stdout + r.stderr
        log = [ln for ln in calls.read_text().splitlines() if not ln.startswith("sudo ")]
        assert log == [
            "docker rm -f pai-x",
            "timeout -k 30s 5m sudo docker run --rm --init --name pai-x --network none img -c pass",
            "docker run --rm --init --name pai-x --network none img -c pass",
            "docker rm -f pai-x",
        ], log


_COMPOSE = {
    "networks": {"microservices_network": {"driver": "bridge"}},
    "services": {
        "driver-0": {
            "image": "pai-alpasim-driver:t-p0",
            "networks": ["microservices_network"],
            "pull_policy": "never",
            "volumes": [
                "/home/ubuntu/alpasim/data/drivers:/mnt/drivers",
                "/home/ubuntu/alpasim/tutorial:/mnt/output",
                "/home/ubuntu/alpasim/src:/repo/src",
                "/opt/pai-plugin/i-1/hf-empty:/root/.cache/huggingface",
            ],
            "deploy": {
                "resources": {
                    "reservations": {"devices": [{"driver": "nvidia", "capabilities": ["gpu"], "device_ids": ["1"]}]}
                }
            },
        },
        "prometheus-0": {
            "image": "alpasim-base:0.134.0",
            "networks": ["microservices_network"],
            "volumes": ["/proc:/host/proc:ro", "/sys:/host/sys:ro"],
        },
        "runtime-0": {"image": "alpasim-base:0.134.0", "networks": ["microservices_network"]},
    },
}


@pytest.mark.parametrize(
    "change,match",
    [
        ({}, None),
        ({"network_mode": "host"}, "network_mode"),  # wizard.debug_flags.use_localhost=true
        ({"privileged": True}, "privileged"),
        ({"cap_add": ["NET_ADMIN"]}, "cap_add"),
        ({"pid": "host"}, "pid"),
        ({"volumes_from": ["prometheus-0"]}, "volumes_from"),  # the /proc and /sys mounts of another service
        ({"device_cgroup_rules": ["c *:* rmw"]}, "device_cgroup_rules"),
        ({"volumes": ["/var/run/docker.sock:/var/run/docker.sock"]}, "docker.sock"),
        ({"volumes": ["/:/host"]}, "mounts '/'"),
        ({"volumes": ["/proc:/host/proc:ro"]}, "/proc"),
        ({"volumes": [{"type": "bind", "source": "/run/docker.sock", "target": "/s"}]}, "docker.sock"),
        ({"networks": ["outside"]}, "not a compose bridge network"),
        ({"image": "alpasim-base:0.134.0"}, "no service in docker-compose.yaml runs"),
    ],
)
def test_compose_check_keeps_the_plugin_image_inside_the_imds_drop(change, match):
    compose = json.loads(json.dumps(_COMPOSE))
    compose["networks"]["outside"] = {"driver": "host"}
    compose["services"]["driver-0"].update(change)
    errors = DP.compose_errors(compose, "pai-alpasim-driver:t-p0")
    assert (not errors) if match is None else any(match in e for e in errors), errors
    assert DP.compose_errors({"services": None}, "x") == ["docker-compose.yaml has no services"]


def test_plugin_dockerfile_installs_without_dependency_resolution(plugin_box):
    tmp, env, plugin, _calls = plugin_box
    alp = tmp / "alpasim"
    alp.mkdir()
    body = (
        f'driver_plugin_validate "{ROOT}/scripts/driver_plugin.py" >/dev/null || exit 9\n'
        f'driver_plugin_image "{alp}" alpasim-base:0.134.0 tag0 >/dev/null || exit 8\n'
        'cat "$PLUGIN_DIR/image/Dockerfile"; ls "$PLUGIN_DIR/image/wheel"'
    )
    r = _helper(env, body)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = r.stdout.splitlines()
    assert lines[0] == "FROM alpasim-base:0.134.0"
    assert (
        "RUN uv pip install --python /repo/.venv/bin/python --no-deps --no-index --only-binary :all: "
        f"/opt/pai-plugin/{WHL}"
    ) in lines
    assert not [ln for ln in lines if "requirements" in ln and ln.startswith("RUN")], "no requirements without a pin"
    assert any(ln.startswith("LABEL pai.plugin.sha256=" + env["DRIVER_PLUGIN_SHA256"]) for ln in lines)
    assert "/repo/plugins" not in r.stdout and WHL in lines
    # no hooks, but the measures run as uid 65534: the permission step is there too
    perms = _helper(env, 'printf "%s" "$DRIVER_PLUGIN_PERMS"').stdout.replace("\\\n", "")
    assert _perms_step(r.stdout) == perms


def test_scorers_are_reported_when_the_run_does_not_load_them(plugin_box):
    tmp, env, plugin, _calls = plugin_box
    whl = build_wheel(
        plugin,
        "my_driver-1.1.0-py3-none-any.whl",
        entry_points=_EP + "\n[alpasim.scorers]\nmy_score = my_driver.model:MyModel\n",
    )
    extra = {
        "DRIVER_PLUGIN": _uri(DIRECT_BUCKET, whl.name),
        "DRIVER_PLUGIN_SHA256": hashlib.sha256(whl.read_bytes()).hexdigest(),
    }
    for loads, want in ((False, "they do not run"), (True, "the runtime (and the eval it runs) also runs in")):
        alp = tmp / f"alpasim-{loads}"
        (alp / "src/eval").mkdir(parents=True)
        (alp / "src/runtime/tests").mkdir(parents=True)
        (alp / "src/eval/x.py").write_text("from alpasim_plugins.plugins import scorers\n" if loads else "x = 1\n")
        # a runtime test fixture names alpasim_plugins (the check skips tests/). main.py imports only eval's scorers
        (alp / "src/runtime/tests/conftest.py").write_text('fake = types.ModuleType("alpasim_plugins")\n')
        (alp / "src/runtime/main.py").write_text("from eval.scorers import create_scorer_group\n")
        body = (
            f'driver_plugin_validate "{ROOT}/scripts/driver_plugin.py" >/dev/null || exit 9\n'
            f'driver_plugin_image "{alp}" alpasim-base:0.134.0 t || exit 8\n'
            'printf "ARG %s\\n" "${DRIVER_PLUGIN_IMAGE_ARGS[@]}"'
        )
        r = _helper(env, body, extra)
        assert r.returncode == 0 and want in r.stdout, r.stdout + r.stderr
        assert ("ARG ++services.runtime.image=" in r.stdout) == loads
        assert ("ARG ++services.prometheus.image='alpasim-base:0.134.0'" in r.stdout) == loads
        assert f"record param driver_plugin_scorers_loaded {'true' if loads else 'false'}" in r.stdout


# ---------------------------------------------------------------------------------------------------------
# alpasim.post_eval hooks (warn-only)
# ---------------------------------------------------------------------------------------------------------
# the hook: HOOK_PLAN per name is [exit code, write --out?(, "late")], default [0, true]. "late" moves the stub
# clock 4000 s ahead, past the hook's limit
_HOOK_STUB = r"""
import json, os, sys
a = sys.argv[1:]
with open(os.environ["CALLS"], "a") as f:
    f.write("hook " + " ".join(a) + "\n")
vols = {}
for i, x in enumerate(a):
    if x == "-v":
        host, _, rest = a[i + 1].partition(":")
        vols[rest.split(":")[0]] = host
out = a[a.index("--out") + 1]
name = os.path.basename(out)[:-len(".json")]
plan = json.loads(os.environ.get("HOOK_PLAN", "{}")).get(name, [0, True])
rc, write = plan[:2]
if plan[2:] == ["late"]:
    open(os.environ["CALLS"] + ".late", "w").close()
if write:
    with open(vols["/mnt/out"] + out[len("/mnt/out"):], "w") as f:
        json.dump({"hook": name, "score": 1.0}, f)
sys.exit(rc)
"""


@pytest.fixture
def hook_box(plugin_box):
    """plugin_box with two post_eval hooks, a finished run's log dir, the own scene, a hook stub and a timeout that
    records its limit."""
    tmp, env, plugin, calls = plugin_box
    whl = build_wheel(plugin, "my_driver-1.2.0-py3-none-any.whl", files=_POST_FILES, entry_points=_POST)
    stub = tmp / "stub"
    write_exe(stub, "hook", _HOOK_STUB, shebang=f"#!{sys.executable}\n")
    write_exe(
        stub,
        "timeout",
        'k=""; [ "$1" = -k ] && { k="-k $2 "; shift 2; }\necho "timeout $k$1" >> "$CALLS"\nshift; exec "$@"\n',
    )
    date = shutil.which("date")
    write_exe(
        stub,
        "date",
        f'if [ "$*" = +%s ] && [ -f "$CALLS.late" ]; then echo $(( $({date} +%s) + 4000 )); '
        f'else exec {date} "$@"; fi\n',
    )
    log, scene = tmp / "alpasim/tutorial", tmp / "own-usdz/scene.usdz"
    (log / "aggregate").mkdir(parents=True)
    (log / "aggregate/results-summary.json").write_text('{"KPI": 1}')
    scene.parent.mkdir()
    scene.write_bytes(b"usdz")
    env = {
        **env,
        "DRIVER_PLUGIN": _uri(DIRECT_BUCKET, whl.name),
        "HOOK_STUB": str(stub / "hook"),
        "DRIVER_PLUGIN_SHA256": hashlib.sha256(whl.read_bytes()).hexdigest(),
    }
    return tmp, env, log, scene, calls


def _hooks(
    box, args: str, plan: dict | None = None, ready: str = "1", extra: dict | None = None
) -> subprocess.CompletedProcess:
    _tmp, env, _log, _scene, calls = box
    calls.write_text("")
    Path(f"{calls}.late").unlink(missing_ok=True)
    body = (
        f'driver_plugin_validate "{ROOT}/scripts/driver_plugin.py" >/dev/null || exit 9\n'
        f"PLUGIN_IMG=pai-alpasim-driver:t-p0; DRIVER_PLUGIN_POST_EVAL_READY={ready}\n"
        f'driver_plugin_post_eval {args}; echo "rc=$?"'
    )
    return _helper(env, body, {"HOOK_PLAN": json.dumps(plan or {}), **(extra or {})})


_SANDBOX = (
    "--network none --cap-drop ALL --security-opt no-new-privileges --user 65534:65534 --read-only "
    "--tmpfs /tmp:rw,nosuid,nodev,size=8g --pids-limit 512 --memory 32g"
)


def _sandbox(env: dict) -> str:
    """DRIVER_PLUGIN_SANDBOX as the helper passes it to docker run."""
    r = _helper(env, 'echo "${DRIVER_PLUGIN_SANDBOX[*]}"')
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_post_eval_hooks_run_sandboxed_and_are_recorded(hook_box):
    """Log directory and scene read-only, a tmpfs at /mnt/out. The output is recorded only once uploaded."""
    tmp, env, log, scene, calls = hook_box
    s3 = "s3://gpu-bucket/runs/alpasim/i-test1"
    sandbox = _sandbox(env)
    assert sandbox == _SANDBOX
    r = _hooks(hook_box, f'"{log}" {s3} 0 1 $(( $(date +%s) + 7200 )) "{scene}"', {"second": [3, False]})
    assert r.stdout.rstrip().endswith("rc=0"), r.stdout + r.stderr
    log_calls = calls.read_text().splitlines()
    runs = [ln for ln in log_calls if ln.startswith("hook ")]
    assert len(runs) == 2, log_calls
    for name, mod in (("metrics", "my_driver.post_eval"), ("second", "my_driver.score")):
        od = tmp / f"opt/i-test1/post-eval/{name}"
        run = next(ln for ln in runs if f"/mnt/out/{name}.json" in ln)
        for want in (
            f" --rm --init --name pai-post-eval-{name} {sandbox} --entrypoint /repo/.venv/bin/python ",
            f"-v {log}:/mnt/log:ro ",
            f"-v {scene}:/mnt/scene/scene.usdz:ro ",
            f"-v {od}:/mnt/out pai-alpasim-driver:t-p0 ",
            f" -I -m {mod} --log-dir /mnt/log --scene /mnt/scene/scene.usdz --out /mnt/out/{name}.json",
        ):
            assert want in run + " ", (want, run)
        # nothing from the host's environment: no -e / --env, no GPU, no other mounts
        assert not re.search(r" (-e|--env|--env-file|--gpus|--privileged|--network host)\b", run), run
        assert run.count(" -v ") == 3 and "HF_TOKEN" not in run and "AWS_" not in run
        # the output directory is a size-capped tmpfs that only uid 65534 writes, mounted before and removed after
        mount = f"mount -t tmpfs -o size=64m,mode=0700,uid=65534,gid=65534,nosuid,nodev,noexec pai-post-eval {od}"
        assert log_calls.index(mount) < log_calls.index(run) < log_calls.index(f"umount {od}")
        assert not od.exists()
    assert log_calls.count("timeout -k 30s 1800s") == 2, log_calls
    out = tmp / "s3/runs/alpasim/i-test1/aggregate/metrics.json"
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    assert (
        f"aws s3 cp {tmp}/opt/i-test1/post-eval/metrics/metrics.json {s3}/aggregate/metrics.json "
        "--only-show-errors --no-follow-symlinks"
    ) in log_calls
    for want in (
        "record param post_eval.metrics.exit_code 0",
        "record param post_eval.metrics.status scored",
        f"record param post_eval.metrics.output {s3}/aggregate/metrics.json",
        f"record param post_eval.metrics.sha256 {sha}",
        f"record output {s3}/aggregate/metrics.json post_eval_metrics sha256:{sha}",
        "record param post_eval.second.exit_code 3",
        "record param post_eval.second.status nothing_to_score",
        "WARNING: post_eval second: exit 3 (nothing_to_score); the run's result does not change",
        "post_eval: 1 of 2 hook(s) uploaded an output to aggregate/",
    ):
        assert want in r.stdout, want
    assert re.search(r"record param post_eval\.metrics\.duration_s \d+", r.stdout)
    assert "post_eval.second.output" not in r.stdout and not (out.parent / "second.json").exists()
    # the hooks only read the log directory
    assert [p.name for p in (log / "aggregate").iterdir()] == ["results-summary.json"]
    assert (log / "aggregate/results-summary.json").read_text() == '{"KPI": 1}'
    # the runner records the hook names when it inspects the wheel
    r = _helper(env, f'driver_plugin_validate "{ROOT}/scripts/driver_plugin.py"')
    assert r.returncode == 0 and "record param driver_plugin_post_eval metrics,second" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize(
    "plan,status,output",
    [
        ([2, False], "usage", False),
        ([124, False], "timeout", False),
        ([137, False, "late"], "timeout", False),  # SIGKILL after the limit (timeout -k)
        ([137, False], "failed", False),  # SIGKILL before it (the container itself, e.g. out of memory)
        ([1, True], "failed", True),
        ([0, False], "scored", False),
    ],
)
def test_post_eval_failures_are_warnings(hook_box, plan, status, output):
    _tmp, _env, log, scene, calls = hook_box
    r = _hooks(hook_box, f'"{log}" s3://b/r 0 1 $(( $(date +%s) + 7200 )) "{scene}"', {"metrics": plan})
    assert r.stdout.rstrip().endswith("rc=0"), r.stdout + r.stderr
    assert f"record param post_eval.metrics.exit_code {plan[0]}" in r.stdout
    assert f"record param post_eval.metrics.status {status}" in r.stdout
    assert ("record output s3://b/r/aggregate/metrics.json post_eval_metrics" in r.stdout) == output
    if plan[0]:
        assert f"WARNING: post_eval metrics: exit {plan[0]} ({status})" in r.stdout
    else:
        assert "WARNING: post_eval metrics exited 0 without writing its --out (metrics.json)" in r.stdout
    # the container is removed before and after each run (timeout stops the docker CLI only)
    log = [ln for ln in calls.read_text().splitlines() if not ln.startswith(("sudo ", "docker run "))]
    run = next(i for i, ln in enumerate(log) if ln.startswith("hook ") and "/metrics.json" in ln)
    assert log[run - 2 : run] == ["docker rm -f pai-post-eval-metrics", "timeout -k 30s 1800s"], log
    assert log[run + 1] == "docker rm -f pai-post-eval-metrics", log
    assert "record param post_eval.second.status scored" in r.stdout, "one hook's failure does not stop the next"


def test_post_eval_output_is_recorded_only_once_uploaded(hook_box):
    _tmp, _env, log, scene, _calls = hook_box
    r = _hooks(hook_box, f'"{log}" s3://b/r 0 1 $(( $(date +%s) + 7200 )) "{scene}"', extra={"FAIL_UPLOAD": "1"})
    assert r.stdout.rstrip().endswith("rc=0"), r.stdout + r.stderr
    assert "record param post_eval.metrics.status scored" in r.stdout
    assert "WARNING: post_eval metrics: aggregate/metrics.json could not be uploaded" in r.stdout
    assert "post_eval.metrics.output" not in r.stdout and "record output" not in r.stdout
    assert "post_eval: 0 of 2 hook(s) uploaded an output to aggregate/" in r.stdout


def test_post_eval_hooks_are_skipped_with_a_warning(hook_box):
    tmp, _env, log, scene, calls = hook_box
    later = "$(( $(date +%s) + 7200 ))"
    cases = [
        (f'"{log}" s3://b/r 0 1 {later} "{scene}"', "0", "the sandbox check after the plugin image build failed"),
        (f'"{log}" s3://b/r 1 1 {later} "{scene}"', "1", "the simulation did not complete (rc=1"),
        (f'"{log}" s3://b/r 0 0 {later} "{scene}"', "1", "the simulation did not complete (rc=0, aggregate files=0)"),
        (f'"{log}" s3://b/r 0 1 {later} ""', "1", "they score the run's own scene"),
        (f'"{log}" s3://b/r 0 1 {later} "{tmp}/nope.usdz"', "1", "unexpected log directory or scene"),
        (f'"{log}" s3://b/r 0 1 $(( $(date +%s) + 30 )) "{scene}"', "1", "no time left before the billing guard"),
    ]
    for args, ready, want in cases:
        r = _hooks(hook_box, args, ready=ready)
        assert r.stdout.rstrip().endswith("rc=0") and want in r.stdout, (want, r.stdout + r.stderr)
        assert "hook " not in calls.read_text(), want
    # the time left before the billing guard caps the 30 minutes
    r = _hooks(hook_box, f'"{log}" s3://b/r 0 1 $(( $(date +%s) + 300 )) "{scene}"')
    assert re.search(r"^timeout -k 30s (29\d|300)s$", calls.read_text(), re.M), calls.read_text()
    # an existing aggregate/<name>.json (AlpaSim's own) is not overwritten
    for name in ("metrics", "second"):
        (log / f"aggregate/{name}.json").unlink(missing_ok=True)
    (log / "aggregate/metrics.json").write_text("alpasim")
    r = _hooks(hook_box, f'"{log}" s3://b/r 0 1 {later} "{scene}"')
    assert "post_eval metrics skipped: aggregate/metrics.json already exists" in r.stdout
    assert (log / "aggregate/metrics.json").read_text() == "alpasim" and "post_eval.metrics.status skipped" in r.stdout
    assert "/mnt/out/second.json" in calls.read_text()
    # no tmpfs for its output: that hook is skipped
    r = _hooks(hook_box, f'"{log}" s3://b/r 0 1 {later} "{scene}"', extra={"MOUNT_RC": "32"})
    assert (
        "post_eval second skipped: cannot mount its output directory" in r.stdout and "hook " not in calls.read_text()
    )
    assert "record param post_eval.second.status skipped" in r.stdout
    # a symbolic link as aggregate/ (planted by plugin code during the run): nothing runs
    (log / "aggregate").rename(log / "agg-real")
    (log / "aggregate").symlink_to(tmp)
    r = _hooks(hook_box, f'"{log}" s3://b/r 0 1 {later} "{scene}"')
    assert "unexpected log directory or scene" in r.stdout and "hook " not in calls.read_text()


def test_post_eval_needs_the_imports_in_the_plugin_image(hook_box):
    """A failed import check skips the hooks with a warning and prints the permission chain as uid 65534 sees it."""
    tmp, env, _log, _scene, calls = hook_box
    alp = tmp / "alpasim"
    od = tmp / "opt/i-test1/post-eval-check"
    mount = f"mount -t tmpfs -o size=64m,mode=0700,uid=65534,gid=65534,nosuid,nodev,noexec pai-post-eval {od}"
    body = (
        f'driver_plugin_validate "{ROOT}/scripts/driver_plugin.py" >/dev/null || exit 9\n'
        f'driver_plugin_image "{alp}" alpasim-base:0.134.0 t || exit 8\n'
        'echo "READY=$DRIVER_PLUGIN_POST_EVAL_READY"'
    )
    for rc, ready in (("0", "1"), ("1", "0")):
        calls.write_text("")
        r = _helper(env, body, {"IMPORT_RC": rc})
        assert r.returncode == 0 and f"READY={ready}" in r.stdout, r.stdout + r.stderr
        log = calls.read_text()
        runs = [ln for ln in log.splitlines() if ln.startswith("docker run")]
        check = next(ln for ln in runs if "pai-plugin-post-eval-check" in ln)
        assert check.startswith(
            f"docker run --rm --init --name pai-plugin-post-eval-check {_SANDBOX} -v {od}:/mnt/out "
            "--entrypoint /repo/.venv/bin/python pai-alpasim-driver:"
        ), check
        assert check.count("--user") == 1 and check.count("--network") == 1, check
        assert not re.search(r" (-e|--env|--env-file|--gpus|--privileged|--cap-add|--pid|--userns)\b", check), check
        assert log.index(mount) < log.index(check) < log.index(f"umount {od}") and not od.exists()
        assert f"record param driver_plugin_post_eval_ready {'true' if ready == '1' else 'false'}" in r.stdout
        assert ("will be skipped" in r.stdout) == (ready == "0")
        path = [ln for ln in runs if "pai-plugin-post-eval-path" in ln]
        if ready == "1":
            assert not path and "permission chain" not in r.stdout, r.stdout
            continue
        assert len(path) == 1, runs
        assert path[0].startswith(
            f"docker run --rm --init --name pai-plugin-post-eval-path {_SANDBOX} --entrypoint /bin/sh "
            "pai-alpasim-driver:"
        ), path[0]
        assert " -v " not in path[0] and path[0].count("--user") == 1
        out = r.stdout
        hdr = out.index("the path to /repo/.venv/bin/python in pai-alpasim-driver:")
        chain = out.index(" drwx------ root root root\n  .local - Permission denied")
        warn = out.index("WARNING: the post_eval sandbox check failed")
        assert hdr < chain < warn, out
        assert "uid 65534 cannot run /repo/.venv/bin/python (permission chain above)" in out[warn:]
    # no tmpfs for /mnt/out: no container, no permission chain, a warning
    calls.write_text("")
    r = _helper(env, body, {"MOUNT_RC": "32"})
    assert r.returncode == 0 and "READY=0" in r.stdout, r.stdout + r.stderr
    assert "post-eval-check" not in "".join(ln for ln in calls.read_text().splitlines() if ln.startswith("docker run"))
    assert "pai-plugin-post-eval-path" not in calls.read_text() and "permission chain" not in r.stdout, r.stdout
    assert (
        f"WARNING: the post_eval sandbox check cannot mount its output directory {od} (a tmpfs, as for each hook): "
        "the post_eval hooks (metrics,second) will be skipped"
    ) in r.stdout, r.stdout
    assert "record param driver_plugin_post_eval_ready false" in r.stdout and not od.exists()
    # a wheel without hooks does not run the check
    calls.write_text("")
    r = _helper(
        {
            **env,
            "DRIVER_PLUGIN": _uri(DIRECT_BUCKET, WHL),
            "DRIVER_PLUGIN_SHA256": hashlib.sha256(
                (tmp / "s3/models/alpasim/my-driver" / WHL).read_bytes()
            ).hexdigest(),
        },
        body,
    )
    assert r.returncode == 0 and "READY=0" in r.stdout and "import eval" not in calls.read_text(), r.stdout
    assert "driver_plugin_post_eval_ready" not in r.stdout


# ---------------------------------------------------------------------------------------------------------
# the measures of a plugin run, in the sandbox
# ---------------------------------------------------------------------------------------------------------
# docker records each call as a JSON line. MEASURE_PLAN: `docker run` is a plugin that writes files and exits with
# rc. Else it runs the script on host paths
_MEASURE_DOCKER = r"""
import json, os, pathlib, sys
a = sys.argv[1:]
with open(os.environ["CALLS"], "a") as f:
    f.write(json.dumps(["docker", *a]) + "\n")
if a[:1] == ["ps"]:  # MEASURE_PS: a container that docker rm -f did not remove
    print(os.environ.get("MEASURE_PS", ""), end="")
if a[:1] != ["run"]:
    sys.exit(0)
vols = {}
for i, x in enumerate(a):
    if x == "-v":
        host, _, rest = a[i + 1].partition(":")
        vols[rest.split(":")[0]] = host
plan = json.loads(os.environ.get("MEASURE_PLAN") or "null")
if plan is not None:
    out = pathlib.Path(vols["/mnt/out"])
    for name, body in plan.get("files", {}).items():
        if body.startswith("link:"):
            (out / name).symlink_to(body[len("link:"):])
        else:
            (out / name).write_text(body)
    sys.exit(plan.get("rc", 0))
def host(s):
    for inside, outside in vols.items():
        s = s.replace(inside, outside)
    return s.replace("/repo/.venv/bin/python", sys.executable)
i = a.index("-c")
os.execv("/bin/sh", ["/bin/sh", "-c", host(a[i + 1]), *map(host, a[i + 2:])])
"""
_MEASURE_CODE = (
    "flywheel/metric_contract.py",
    "flywheel/metric_contract.json",
    "flywheel/rollout_facts.py",
    "ego_motion.py",
)
_FACTS_ENTRY = {
    "clipgt_id": "clipgt-a",
    "rollout_id": "r0",
    "events": {
        "v": 2,
        "first_us": 0,
        "handover_us": 0,
        "last_us": 200000,
        "step_us": 100000,
        "metrics": {"collision_front": {"t_us": 200000, "index": 2}},
        "n_frames": 3,
        "spans": {"collision_front": [[2, 2, True]]},
    },
    "motion": {"v": 1, "driven_m": None, "logged_min_m": None, "no_motion": None},
    "kinematics": None,
}


@pytest.fixture
def measure_box(plugin_box):
    """plugin_box after a plugin run: long-form metrics, rollouts/, the measure code, the docker stub and a timeout
    that records its limit."""
    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    tmp, env, _plugin, calls = plugin_box
    stub = tmp / "stub"
    write_exe(stub, "docker", _MEASURE_DOCKER, shebang=f"#!{sys.executable}\n")
    write_exe(
        stub,
        "timeout",
        'k=""; [ "$1" = -k ] && { k="-k $2 "; shift 2; }\necho "timeout $k$1" >> "$CALLS"\nshift; exec "$@"\n',
    )
    log = tmp / "alpasim/tutorial"
    (log / "aggregate").mkdir(parents=True)
    (log / "rollouts/clipgt-a/r0").mkdir(parents=True)
    names = ["eval_relevant", "collision_front"]
    pq.write_table(
        pa.table(
            {
                "name": [n for n in names for _ in range(3)],
                "timestamps_us": [0, 100000, 200000] * 2,
                "values": [1.0, 1.0, 1.0, 0.0, 0.0, 1.0],
                "scene_key": ["clipgt-a"] * 6,
                "rollout_id": ["r0"] * 6,
                "time_aggregation": ["last"] * 3 + ["max"] * 3,
            }
        ),
        log / "aggregate/metrics_unprocessed.parquet",
    )
    for f in _MEASURE_CODE:
        (tmp / "s3/code/scripts" / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "scripts" / f, tmp / "s3/code/scripts" / f)
    code = tmp / "code"
    code.mkdir()
    for f in _MEASURE_CODE:
        shutil.copyfile(ROOT / "scripts" / f, code / Path(f).name)
    return tmp, env, log, code, calls


_PLUGIN_STATE = 'DRIVER_PLUGIN_ACTIVE=1 PLUGIN_DIR="$2" PLUGIN_IMG=pai-alpasim-driver:t-p0; mkdir -p "$PLUGIN_DIR"\n'


def _measure(
    box, plan: dict | None = None, active: str = "1", deadline: str = "$(( $(date +%s) + 7200 ))", ps: str = ""
) -> subprocess.CompletedProcess:
    """`deadline`: shell words, epoch s (GUARD_END - 600). ps: what docker ps lists after the container."""
    tmp, env, log, code, calls = box
    calls.write_text("")
    body = (
        _PLUGIN_STATE.replace("ACTIVE=1", f"ACTIVE={active}")
        + f'driver_plugin_measure "{log}" "{code}" "{tmp}/dest" {deadline}; echo "rc=$?"'
    )
    extra = {"MEASURE_PLAN": json.dumps(plan), "MEASURE_PS": ps}
    return _helper(env, body.replace('"$2"', f'"{tmp}/opt/i-test1"'), extra)


def _docker_runs(calls: Path) -> list[list[str]]:
    return [json.loads(ln)[1:] for ln in calls.read_text().splitlines() if ln.startswith('["docker", "run"')]


def test_plugin_measures_run_in_the_sandbox_and_the_host_keeps_only_checked_outputs(measure_box):
    """One container reads the long-form metrics. The host reads only regular files from /mnt/out, never the parquet."""
    tmp, env, log, code, calls = measure_box
    r = _measure(measure_box)
    assert r.stdout.rstrip().endswith("rc=0"), r.stdout + r.stderr
    (run,) = _docker_runs(calls)
    od = tmp / "opt/i-test1/measure"
    script = _helper(env, 'printf "%s" "$DRIVER_PLUGIN_MEASURE"').stdout
    i = run.index("--entrypoint")
    assert run[:i] == ["run", "--rm", "--init", "--name", "pai-plugin-measure", *_SANDBOX.split()], run
    assert run[i:] == [
        "--entrypoint", "/bin/sh",
        "-v", f"{log}/aggregate/metrics_unprocessed.parquet:/mnt/in/metrics_unprocessed.parquet:ro",
        "-v", f"{log}/rollouts:/mnt/rollouts:ro",
        "-v", f"{code}:/mnt/code:ro",
        "-v", f"{od}:/mnt/out",
        "pai-alpasim-driver:t-p0", "-c", script, "pai", "/mnt/rollouts",
    ]  # fmt: skip
    log_calls = calls.read_text()
    mount = f"mount -t tmpfs -o size=64m,mode=0700,uid=65534,gid=65534,nosuid,nodev,noexec pai-post-eval {od}"
    assert log_calls.index(mount) < log_calls.index('["docker", "run"') < log_calls.index(f"umount {od}")
    assert "timeout -k 30s 600s" in log_calls and not od.exists()
    assert (tmp / "dest/time_aggregation.txt").read_text() == "collision_front=max eval_relevant=last\n"
    facts = json.loads((tmp / "dest/rollout-facts.json").read_text())
    assert [(e["clipgt_id"], e["rollout_id"]) for e in facts["rollouts"]] == [("clipgt-a", "r0")]
    assert facts["rollouts"][0]["events"]["metrics"]["collision_front"] == {"t_us": 200000, "index": 2}
    assert "plugin measures: rollout-facts.json: 1 rollout(s), 0 with kinematics (checked on the host)" in r.stdout
    assert "WARNING" not in r.stdout, r.stdout
    # the host keeps only the checked form and refuses other forms and links
    (tmp / "host.txt").write_text("collision_front=max\n")
    entry = {**_FACTS_ENTRY, "note": "plugin text"}
    plan = {
        "files": {
            "time_aggregation.txt": "progress=last collision_any=max\n",
            "rollout-facts.json": json.dumps({"v": 1, "kind": "rollout-facts", "rollouts": [entry]}),
        }
    }
    r = _measure(measure_box, plan)
    assert (tmp / "dest/time_aggregation.txt").read_text() == "collision_any=max progress=last\n"
    assert json.loads((tmp / "dest/rollout-facts.json").read_text())["rollouts"] == [_FACTS_ENTRY]
    for files, rc in (
        ({"time_aggregation.txt": "a=MAX\n", "rollout-facts.json": "{"}, 124),
        ({"time_aggregation.txt": f"link:{tmp}/host.txt", "rollout-facts.json": f"link:{tmp}/host.txt"}, 0),
        ({}, 137),
    ):
        r = _measure(measure_box, {"files": files, "rc": rc})
        assert r.stdout.rstrip().endswith("rc=0"), r.stdout + r.stderr
        assert not (tmp / "dest/time_aggregation.txt").exists() and not (tmp / "dest/rollout-facts.json").exists()
        for want in ("no readable time_aggregation", "no readable rollout-facts.json", f"the container exited {rc} "):
            assert f"WARNING: plugin measures: {want}" in r.stdout, (files, want, r.stdout)
    # a container that docker rm -f left could still change /mnt/out: the host reads nothing from it
    r = _measure(measure_box, ps="c0ffee\n")
    assert "a container of pai-alpasim-driver:t-p0 remains" in r.stdout and r.stdout.rstrip().endswith("rc=0")
    assert not (tmp / "dest/time_aggregation.txt").exists() and not od.exists()
    # no rollouts/: no kinematics (no mount, no argument). A link or no parquet: no container at all
    shutil.rmtree(log / "rollouts")
    r = _measure(measure_box)
    (run,) = _docker_runs(calls)
    assert run[-3:] == ["-c", script, "pai"] and "/mnt/rollouts" not in " ".join(run[:-3]), run
    assert "no regular" in r.stdout and (tmp / "dest/time_aggregation.txt").exists()
    pq = log / "aggregate/metrics_unprocessed.parquet"
    pq.rename(log / "real.parquet")
    pq.symlink_to(log / "real.parquet")
    for active in ("1", "0"):
        r = _measure(measure_box, active=active)
        assert not _docker_runs(calls) and ("WARNING: plugin measures: no regular" in r.stdout) == (active == "1")


def test_plugin_measures_end_before_the_billing_guard(measure_box):
    """With less than a minute left, or no deadline, nothing runs and rc 3 means: record no time_aggregation."""
    tmp, _env, _log, _code, calls = measure_box
    r = _measure(measure_box, deadline="$(( $(date +%s) + 300 ))")
    assert r.stdout.rstrip().endswith("rc=0") and len(_docker_runs(calls)) == 1, r.stdout + r.stderr
    (limit,) = re.findall(r"^timeout -k 30s (\d+)s$", calls.read_text(), re.M)
    assert 290 <= int(limit) <= 300 and (tmp / "dest/time_aggregation.txt").exists()
    shutil.rmtree(tmp / "dest")
    for deadline in ("$(( $(date +%s) + 30 ))", "''", "soon"):
        r = _measure(measure_box, deadline=deadline)
        assert r.stdout.rstrip().endswith("rc=3"), (deadline, r.stdout + r.stderr)
        assert "WARNING: plugin measures skipped: less than a minute left before the billing guard" in r.stdout
        assert not _docker_runs(calls) and "mount" not in calls.read_text() and not (tmp / "dest").exists()


def test_runner_measures_a_plugin_run_in_the_sandbox_and_grades_it_by_plugin(measure_box):
    """No checked line: unreadable, the gates fail closed. Less than a minute left: none, the launch is unchecked."""
    tmp, env, log, _code, calls = measure_box
    text = RUNNER.read_text()
    fn = re.search(r"^record_plugin_measures\(\) \{.*?^\}\n", text, re.S | re.M).group(0)
    body = (
        _PLUGIN_STATE.replace('"$2"', f'"{tmp}/opt/i-test1"')
        + f"BUCKET={DIRECT_BUCKET} S3=s3://{DIRECT_BUCKET}/runs/x GUARD_END=$(( $(date +%s) + ${{LEFT_S:-7200}} ))\n"
        + f"{fn}record_plugin_measures tutorial"
    )
    up = tmp / "s3/runs/x/rollout-facts.json"
    r = _helper(env, body, {"MEASURE_PLAN": "null"}, cwd=tmp / "alpasim")
    assert r.returncode == 0, r.stdout + r.stderr
    sha = hashlib.sha256(up.read_bytes()).hexdigest()
    assert "record param time_aggregation collision_front=max eval_relevant=last" in r.stdout, r.stdout
    assert f"record output s3://{DIRECT_BUCKET}/runs/x/rollout-facts.json rollout_facts sha256:{sha}" in r.stdout
    assert json.loads(up.read_text())["rollouts"][0]["rollout_id"] == "r0"
    up.unlink()
    r = _helper(env, body, {"MEASURE_PLAN": json.dumps({"rc": 1})}, cwd=tmp / "alpasim")
    assert "record param time_aggregation unreadable" in r.stdout and "record output" not in r.stdout, r.stdout
    assert "WARNING: no rollout-facts.json (plugin measures above)" in r.stdout and not up.exists()
    # 10 min 30 s before the billing guard: no container, no record
    calls.write_text("")
    r = _helper(env, body, {"MEASURE_PLAN": "null", "LEFT_S": "630"}, cwd=tmp / "alpasim")
    assert r.returncode == 0 and "plugin measures skipped" in r.stdout and not _docker_runs(calls), r.stdout
    assert "record " not in r.stdout and not up.exists(), "no run.json record at all"
    # code/scripts/ not deployed: unreadable, and no container
    (tmp / "s3/code/scripts/ego_motion.py").unlink()
    calls.write_text("")
    r = _helper(env, body, {"MEASURE_PLAN": "null"}, cwd=tmp / "alpasim")
    assert "record param time_aggregation unreadable" in r.stdout and not _docker_runs(calls), r.stdout
    # after the stop and the upload, before the hooks. The default path keeps its own
    code = code_only(text)
    call = '[ "$COUNT" -gt 0 ] && [ "$PLUGIN" = 1 ] && record_plugin_measures tutorial'
    assert code.count(call) == 1 and code.count("record_plugin_measures tutorial") == 1
    assert (
        code.index('if [ "$PLUGIN" = 1 ]; then driver_plugin_stop || exit 1; fi')
        < code.index('run_record output "$S3/aggregate/" aggregate')
        < code.index(call)
        < code.index('driver_plugin_post_eval "$PWD/tutorial"')
    )
    graded = code.index('[ "$PLUGIN" = 1 ] && run_record param graded_by plugin')
    assert code.index("driver_plugin_enabled && PLUGIN=1") < graded < code.index('if [ "$SCENE_EDIT" != 0 ]'), (
        "every plugin run, the Alpamayo 2 Edge drivers among them"
    )
    assert code.count("graded_by") == 1


def _dockerfile(env: dict, alp: Path) -> str:
    body = (
        f'driver_plugin_validate "{ROOT}/scripts/driver_plugin.py" >/dev/null || exit 9\n'
        f'driver_plugin_image "{alp}" alpasim-base:0.134.0 t >/dev/null || exit 8\n'
        'cat "$PLUGIN_DIR/image/Dockerfile"'
    )
    r = _helper(env, body)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def _perms_step(dockerfile: str) -> str | None:
    """The command of the permission RUN, continuation lines joined as Docker joins them."""
    steps = [
        ln[len("RUN ") :]
        for ln in dockerfile.replace("\\\n", "").splitlines()
        if ln.startswith("RUN ") and "readlink -f /repo/.venv" in ln
    ]
    assert len(steps) <= 1, steps
    return steps[0] if steps else None


def test_plugin_image_lets_uid_65534_run_the_venv_python(hook_box):
    """One RUN after the installs lets uid 65534 run the venv python. It runs no plugin code, widens nothing else.
    Its own output lines in the build log, not the RUN line that Docker echoes, go to alpasim.log."""
    tmp, env, _log, _scene, _calls = hook_box
    df = _dockerfile(env, tmp / "alpasim")
    lines = df.replace("\\\n", "").splitlines()
    step = _perms_step(df)
    assert step, df
    install = next(i for i, ln in enumerate(lines) if ln.startswith("RUN uv pip install"))
    perms = lines.index("RUN " + step)
    label = next(i for i, ln in enumerate(lines) if ln.startswith("LABEL "))
    assert install < perms < label, lines
    r = _helper(env, 'printf "%s" "$DRIVER_PLUGIN_PERMS"')
    assert step == r.stdout.replace("\\\n", ""), "the RUN is DRIVER_PLUGIN_PERMS as is"
    assert "pyvenv.cfg" not in step and ".pth" not in step, "the targets come from links a wheel cannot ship"
    assert not re.search(r"(?<![\w/.-])(python[\d.]*|uv|uvx|pip)\b", step), step
    assert not re.search(r"chmod\s+(-R|[0-7]{3,4}\b|\S*[wst])", step), step
    assert "set -e" not in step and "exit 1" not in step, "a failure leaves the build to the sandbox check"
    # the BuildKit log: the echoed RUN line (with the step's own echo commands), then the output
    run_line = f"#7 [4/4] RUN {step}"
    build = "\n".join(
        [
            run_line,
            "#7 0.31 pai-plugin: o+rX on 1 entries under /repo/.venv",
            "#7 0.35 pai-plugin: o+x (traverse only) on /root\x1b[2J",
            "#7 DONE 0.4s",
        ]
    )
    body = (
        f'driver_plugin_validate "{ROOT}/scripts/driver_plugin.py" >/dev/null || exit 9\n'
        f'driver_plugin_image "{tmp / "alpasim"}" alpasim-base:0.134.0 t || exit 8'
    )
    out = _helper(env, body, {"BUILD_OUT": build}).stdout
    hdr = out.index("modes the permission step (DRIVER_PLUGIN_PERMS) changed for uid 65534:\n")
    assert out[hdr:].split("\n")[1:3] == [
        "pai-plugin: o+rX on 1 entries under /repo/.venv",
        "pai-plugin: o+x (traverse only) on /root[2J",
    ], out
    assert out.count("pai-plugin: ") == 2, out


def _layout(fs: Path, python_dir: str, venv_link: bool = False) -> dict[str, Path]:
    """alpasim-base's layout under `fs`, with explicit modes so the test does not depend on the umask. With
    `venv_link`, /repo/.venv links to /opt/venvs/alpasim."""
    root = fs / "root"
    pre = root / ".local/share/uv/python" / python_dir
    venv = fs / "opt/venvs/alpasim" if venv_link else fs / "repo/.venv"
    for d in (pre / "bin", pre / "lib/python3.12", venv / "bin", root / ".local/bin", root / ".cargo", fs / "repo"):
        d.mkdir(parents=True, exist_ok=True)
        d.chmod(0o755)
    p = {
        "root": root,
        "pre": pre,
        "python": pre / "bin/python3.12",
        "stdlib": pre / "lib/python3.12/os.py",
        "readable": pre / "lib/python3.12/ok.py",
        "setuid": pre / "bin/helper",
        "setgid": pre / "bin/helper-g",
        "bashrc": root / ".bashrc",
        "cargo": root / ".cargo",
        "local_bin": root / ".local/bin",
        "repo_venv": fs / "repo/.venv",
        "venv": venv,
        "cfg": venv / "pyvenv.cfg",
    }
    for k, mode in (
        ("python", 0o700),
        ("stdlib", 0o600),
        ("readable", 0o644),
        ("setuid", 0o4750),
        ("setgid", 0o2750),
        ("bashrc", 0o600),
        ("cfg", 0o600),
    ):
        p[k].write_text("")
        p[k].chmod(mode)
    (pre.parent / "cpython-3.12-linux-x86_64-gnu").symlink_to(python_dir)
    (p["local_bin"] / "python3.12").symlink_to("../share/uv/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12")
    (venv / "bin/python").symlink_to(p["local_bin"] / "python3.12")
    if venv_link:
        p["repo_venv"].symlink_to(venv)
    for d in [*pre.parents, *venv.parents, pre, venv, pre / "bin", pre / "lib", pre / "lib/python3.12", venv / "bin"]:
        if d == fs or fs in d.parents:
            d.chmod(0o755)
    for d in (root, p["local_bin"], p["cargo"], *([venv.parent] if venv_link else [])):
        d.chmod(0o700)
    return p


# The images' /bin/sh is dash: the image's steps and scripts run with it here too when this computer has one
IMAGE_SH = "/bin/dash" if os.path.exists("/bin/dash") else "/bin/sh"


def _run_perms(tmp: Path, step: str, venv: Path) -> tuple[str, list[tuple[str, list[str]]]]:
    """The step on the host, run by IMAGE_SH, with a recording chmod. It applies a call only inside `tmp/fs`, so the
    host's parents of it do not change."""
    stub = tmp / "perms-stub"
    stub.mkdir(exist_ok=True)
    log = tmp / "chmod.log"
    log.write_text("")
    real = shutil.which("chmod", path="/usr/bin:/bin")
    write_exe(
        stub,
        "chmod",
        f'printf "%s\\n" "$*" >> "$CHMODS"\nm=$1; shift\n'
        f'for f; do case "$f" in "$FS"|"$FS"/*) {real} "$m" "$f" || exit 1 ;; esac; done\n',
    )
    script = tmp / "perms-step.sh"
    script.write_text(step.replace("/repo/.venv", str(venv)) + "\n")
    r = subprocess.run(
        [IMAGE_SH, str(script)],
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": f"{stub}:/usr/bin:/bin", "CHMODS": str(log), "FS": str(Path(os.path.realpath(tmp)) / "fs")},
    )
    assert r.returncode == 0, r.stdout + r.stderr
    calls = [(ln.split()[0], ln.split()[1:]) for ln in log.read_text().splitlines()]
    return r.stdout, calls


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.lstat().st_mode)


@pytest.mark.parametrize("venv_link", [False, True])
def test_plugin_image_permission_step_opens_only_the_interpreter_and_the_venv(hook_box, venv_link):
    """Needed files become readable, the directories on the path to the interpreter traversable, nothing else."""
    tmp, env, _log, _scene, _calls = hook_box
    step = _perms_step(_dockerfile(env, tmp / "alpasim"))
    fs = Path(os.path.realpath(tmp)) / "fs"
    p = _layout(fs, "cpython-3.12.11-linux-x86_64-gnu", venv_link)
    out, calls = _run_perms(tmp, step, p["repo_venv"])
    rx = sorted(f for mode, files in calls if mode == "o+rX" for f in files)
    # only the closed interpreter, stdlib and pyvenv.cfg: not readable files, set-id files, links or the rest of /root
    assert rx == sorted(str(p[k]) for k in ("python", "stdlib", "cfg")), calls
    traverse = [f for mode, files in calls if mode == "o+x" for f in files]
    # o+x once each on /root, /root/.local/bin and (venv_link) /opt/venvs. Outside the tree: only recorded parents
    inside = sorted(f for f in traverse if f.startswith(f"{fs}/"))
    want = sorted(str(d) for d in (p["root"], p["local_bin"], *([p["venv"].parent] if venv_link else [])))
    assert inside == want, calls
    assert set(traverse) - set(inside) <= {str(d) for d in fs.parents}, calls
    assert {mode for mode, _ in calls} <= {"o+rX", "o+x"}, calls
    assert f"pai-plugin: o+rX on 1 entries under {p['venv']}" in out
    assert f"pai-plugin: o+rX on 2 entries under {p['pre']}" in out
    for d in want:
        assert f"pai-plugin: o+x (traverse only) on {d}\n" in out, out
    # the modes that result
    assert _mode(p["root"]) == 0o701 and _mode(p["local_bin"]) == 0o701
    assert _mode(p["python"]) == 0o705 and _mode(p["stdlib"]) == 0o604 and _mode(p["cfg"]) == 0o604
    assert _mode(p["readable"]) == 0o644
    assert _mode(p["setuid"]) == 0o4750 and _mode(p["setgid"]) == 0o2750, "set-id files stay closed to uid 65534"
    assert _mode(p["bashrc"]) == 0o600 and _mode(p["cargo"]) == 0o700, "the rest of /root stays closed"
    if venv_link:
        assert _mode(p["venv"].parent) == 0o701
    # a second build of the same base changes nothing
    _out, again = _run_perms(tmp, step, p["repo_venv"])
    assert not [f for _m, files in again for f in files if f.startswith(f"{fs}/")], again


def test_plugin_image_permission_step_leaves_a_system_python_alone(hook_box):
    """An interpreter outside uv's install directories (a distribution's /usr/bin/python3.12): only the venv."""
    tmp, env, _log, _scene, _calls = hook_box
    step = _perms_step(_dockerfile(env, tmp / "alpasim"))
    fs = Path(os.path.realpath(tmp)) / "fs"
    usr = fs / "usr"
    (usr / "bin").mkdir(parents=True)
    (usr / "lib").mkdir()
    (usr / "bin/python3.12").write_text("")
    (usr / "bin/python3.12").chmod(0o755)
    (usr / "lib/private").write_text("")
    (usr / "lib/private").chmod(0o600)
    venv = fs / "repo/.venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/python").symlink_to(usr / "bin/python3.12")
    (venv / "pyvenv.cfg").write_text("")
    (venv / "pyvenv.cfg").chmod(0o600)
    for d in (fs, usr, usr / "bin", usr / "lib", fs / "repo", venv, venv / "bin"):
        d.chmod(0o755)
    _out, calls = _run_perms(tmp, step, venv)
    assert [f for mode, files in calls if mode == "o+rX" for f in files] == [str(venv / "pyvenv.cfg")], calls
    assert not [f for _m, files in calls for f in files if f.startswith(str(usr))], calls
    assert _mode(venv / "pyvenv.cfg") == 0o604 and _mode(usr / "lib/private") == 0o600


@pytest.mark.parametrize("namei", [False, True])
def test_permission_chain_shows_where_uid_65534_stops(tmp_path, namei):
    """namei -l, or ls -ld without it: each component with its mode, links followed, and the first closed one."""
    script = _helper({"PATH": "/usr/bin:/bin"}, 'printf "%s" "$DRIVER_PLUGIN_PATH_CHAIN"').stdout
    tools = tmp_path / "chain-bin"  # only what the script calls, so namei is there only when the case wants it
    tools.mkdir()
    for t in ("id", "ls", "readlink", *(["namei"] if namei else [])):
        found = shutil.which(t, path="/usr/bin:/bin")
        if not found:
            pytest.skip(f"no {t} on this host")
        (tools / t).symlink_to(found)
    base = Path(os.path.realpath(tmp_path))
    uv = base / "root/.local/share/uv/python"
    real = uv / "cpython-3.12.11/bin/python3.12"
    real.parent.mkdir(parents=True)
    real.write_text("")
    real.chmod(0o755)
    (uv / "cpython-3.12").symlink_to("cpython-3.12.11")
    local = base / "root/.local/bin/python3.12"
    local.parent.mkdir()
    local.symlink_to("../share/uv/python/cpython-3.12/bin/python3.12")
    py = base / "repo/.venv/bin/python"
    py.parent.mkdir(parents=True)
    py.symlink_to(local)

    def chain() -> list[str]:
        # as the helper runs it (sh -c "$DRIVER_PLUGIN_PATH_CHAIN" pai <python>): the script is an argument
        out = subprocess.run(
            [IMAGE_SH, "-c", 'chain=$1; shift; eval "$chain"', "pai", script, str(py)],
            capture_output=True,
            text=True,
            timeout=30,
            env={"PATH": str(tools)},
        )
        return out.stdout.splitlines()

    lines = chain()
    assert lines[0] == f"as uid {os.getuid()}:" and lines[1] == f"f: {py}", lines
    for target in (str(local), "../share/uv/python/cpython-3.12/bin/python3.12", "cpython-3.12.11"):
        assert any(ln.endswith(f"-> {target}") for ln in lines), (target, lines)
    assert lines[-1].endswith("python3.12") and lines[-1].lstrip().startswith("-rwxr-xr-x"), lines
    if os.geteuid() == 0:
        return  # root enters a 000 directory
    for closed, stop in ((uv / "cpython-3.12.11", "bin"), (base / "root", ".local")):
        closed.chmod(0o000)
        try:
            lines = chain()
        finally:
            closed.chmod(0o755)
        assert "Permission denied" in lines[-1] and stop in lines[-1], lines
        assert not any(ln.lstrip().startswith("-rwx") for ln in lines), "the walk stops where uid 65534 does"
        if not namei:
            # the real directory behind the minor-version link, with its mode, right above the denial
            assert lines[-2].startswith("d---------") and lines[-2].endswith(f" {closed}"), lines


def _usdz(path: Path, timestamps: list[list[int]], extra: dict, t0: int = 0) -> None:
    """A NuRec-shaped USDZ, one track per timestamp list. `extra`: name -> bytes, None for a directory. Names that
    end in '.deflated' are compressed."""
    import zipfile

    n = len(timestamps)
    tracks = {
        "seq0": {
            "tracks_data": {
                "tracks_id": [f"t{i}" for i in range(n)],
                "tracks_label_class": ["car"] * n,
                "tracks_flags": [0] * n,
                "tracks_timestamps_us": timestamps,
                "tracks_poses": [[[i, j] for j in range(len(ts))] for i, ts in enumerate(timestamps)],
            },
            "cuboidtracks_data": {"cuboids_dims": [[i, i, i] for i in range(n)]},
        }
    }
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr("metadata.yaml", f"scene_id: own-scene-1\nuuid: u-1\ntime_range:\n  start: {t0}\n  end: 20000000\n")
        z.writestr("sequence_tracks.json", json.dumps(tracks))
        for name, data in extra.items():
            if data is None:
                z.writestr(zipfile.ZipInfo(name), b"")
            else:
                z.writestr(name, data, zipfile.ZIP_DEFLATED if name.endswith(".deflated") else zipfile.ZIP_STORED)


def test_own_scene_rewrite_keeps_unknown_entries(tmp_path):
    """The rewrite keeps every other member byte for byte, in order. No negative timestamps: the copy is the upload."""
    import zipfile

    extra = {
        "pai/goal_bank.json": b'{"goals": [1, 2]}',
        "assets/a/gaussians.ply": bytes(range(256)) * 64,
        "notes.txt.deflated": b"x" * 5000,
        "extra_dir/": None,
        "default.usda": b"#usda 1.0\n",
    }
    stub, s3 = tmp_path / "stub", tmp_path / "s3"
    stub.mkdir()
    (s3 / "runs/nurec/r1").mkdir(parents=True)
    write_exe(stub, "aws", '[ "$1 $2" = "s3 cp" ] || exit 2\ncp "$FAKE_S3/${3#s3://b/}" "$4"\n')
    for neg in (True, False):
        src, out = s3 / "runs/nurec/r1/last.usdz", tmp_path / f"own-{neg}"
        _usdz(src, [[-5, 0, 100], [-3]] if neg else [[0, 100], [5]], extra)
        r = subprocess.run(
            [
                "bash",
                "-c",
                '. "$OWN"; phase() { echo "[PHASE] $*"; }; '
                'prepare_own_scene s3://b/runs/nurec/r1/last.usdz "$DIR" '
                '&& printf "%s\\n" "ID=$OWN_ID" "${OWN_SCENE_ARGS[@]}"',
            ],
            capture_output=True,
            text=True,
            timeout=60,
            env={
                "PATH": f"{stub}:{Path(sys.executable).parent}:/usr/bin:/bin",
                "FAKE_S3": str(s3),
                "OWN": str(ROOT / "scripts/own_scene.sh"),
                "DIR": str(out),
                "GROUND": "none",
            },
        )
        assert r.returncode == 0 and "ID=own-scene-1" in r.stdout, r.stdout + r.stderr
        assert f"scenes.clip_catalog_csvs=['{out.resolve()}.pai-own-scene/clip_catalog.csv']" in r.stdout
        got = out / "scene.usdz"
        if not neg:
            assert got.read_bytes() == src.read_bytes() and "no negative timestamps" in r.stdout
            continue
        assert "dropped 2 samples before the rig start (1 tracks became empty)" in r.stdout
        with zipfile.ZipFile(src) as a, zipfile.ZipFile(got) as b:
            assert b.namelist() == a.namelist()
            for name in extra:
                assert b.read(name) == a.read(name), name
                assert b.getinfo(name).is_dir() == a.getinfo(name).is_dir(), name
            seq = json.loads(b.read("sequence_tracks.json"))["seq0"]
        assert seq["tracks_data"]["tracks_timestamps_us"] == [[0, 100]] and seq["tracks_data"]["tracks_id"] == ["t0"]
        assert seq["tracks_data"]["tracks_poses"] == [[[0, 1], [0, 2]]] and seq["cuboidtracks_data"][
            "cuboids_dims"
        ] == [[0, 0, 0]]


def test_own_scene_camera_frames_without_an_exposure_get_alpasims_shutter(tmp_path):
    """AlpaSim renders each frame over its 30 ms shutter and needs its end after its start. A frame with start = end
    (a Boreas import) gets the 30 ms before its time. A first frame before the first rig pose makes the default start
    one shutter after that pose."""
    import zipfile

    stub, s3 = tmp_path / "stub", tmp_path / "s3"
    stub.mkdir()
    (s3 / "runs/nurec/r1").mkdir(parents=True)
    write_exe(stub, "aws", '[ "$1 $2" = "s3 cp" ] || exit 2\ncp "$FAKE_S3/${3#s3://b/}" "$4"\n')
    for first_pose, start in ((90_000, "30000"), (50_000, "0")):
        rig = {
            "rig_trajectories": [
                {
                    "T_rig_world_timestamps_us": [first_pose, 400_000],
                    "cameras_frame_timestamps_us": {
                        "camera_front@seq": [[100_000, 100_000], [200_000, 200_000]],
                        "camera_side@seq": [[90_000, 120_000], [300_000, 250_000]],
                    },
                }
            ]
        }
        src, out = s3 / "runs/nurec/r1/last.usdz", tmp_path / f"own-{first_pose}"
        _usdz(
            src,
            [[first_pose]],
            {"rig_trajectories.json": json.dumps(rig).encode(), "default.usda": b"#usda 1.0\n"},
            t0=40_000,
        )
        r = run_bash(
            '. "$1"; phase() { echo "[PHASE] $*"; }; prepare_own_scene s3://b/runs/nurec/r1/last.usdz "$2" '
            '&& printf "%s\\n" "${OWN_SCENE_ARGS[@]}"',
            ROOT / "scripts/own_scene.sh",
            out,
            capture_output=True,
            text=True,
            timeout=60,
            env={
                "PATH": f"{stub}:{Path(sys.executable).parent}:/usr/bin:/bin",
                "FAKE_S3": str(s3),
                "GROUND": "none",
            },
        )
        assert r.returncode == 0 and "start 30000 us before their time: camera_front 2" in r.stdout, r.stdout + r.stderr
        assert f"rollout starts {start} µs after the first rig pose" in r.stdout, r.stdout
        assert ("(one shutter) after it" in r.stdout) == (start == "30000"), r.stdout
        assert not any("start_time_offset_us" in a for a in r.stdout.splitlines()), r.stdout
        with zipfile.ZipFile(src) as a, zipfile.ZipFile(out / "scene.usdz") as b:
            assert b.namelist() == a.namelist() and b.read("default.usda") == a.read("default.usda")
            cams = json.loads(b.read("rig_trajectories.json"))["rig_trajectories"][0]["cameras_frame_timestamps_us"]
        assert cams == {
            "camera_front@seq": [[70_000, 100_000], [170_000, 200_000]],
            "camera_side@seq": [[90_000, 120_000], [300_000, 250_000]],
        }


def test_runner_runs_post_eval_after_the_upload():
    """The hooks only add aggregate/<name>.json in S3, so they cannot change what was counted or uploaded."""
    text = RUNNER.read_text()
    call = 'driver_plugin_post_eval "$PWD/tutorial" "$S3" "$RC" "$COUNT" "$(( GUARD_END - 600 ))"'
    i = text.index(call)
    assert text.rfind('if [ "$PLUGIN" = 1 ]; then', 0, i) > text.rfind("\nfi\n", 0, i)
    stop = text.index('if [ "$PLUGIN" = 1 ]; then driver_plugin_stop || exit 1; fi')
    assert (
        text.index('phase "wizard done rc=$RC"')
        < stop
        < text.index("COUNT=$(find")
        < text.index('phase "collect results"')
    )
    assert text.index("upload_dir aggregate") < text.index("upload_dir txt-logs") < i < text.index('phase "SUCCESS:')
    assert text.index('run_record output "$S3/aggregate/" aggregate') < i and text.count("COUNT=$(find") == 1
    assert '"${SCENE_USDZ:+${USDZ_DIR:-}/scene.usdz}"' in text[i : i + 200], (
        "the hook scores the prepared own-scene copy"
    )
    # the hook deadline is the runner's billing guard (GUARD_MIN, from the user data's UD_GUARD_MIN)
    assert 'sudo shutdown -h +"$GUARD_MIN" ' in text and "GUARD_END=$(( $(date +%s) + GUARD_MIN * 60 ))" in text
    assert text.index("sudo shutdown -h +") < text.index("GUARD_END=") < text.index("T0=$(date +%s)")


def _uv_stub(tmp: Path) -> None:
    """uv: the wizard dry run writes driver-config.yaml and docker-compose.yaml ($COMPOSE). `uv run … python` runs
    YAML_PY."""
    uv = tmp / ".local/bin"
    uv.mkdir(parents=True, exist_ok=True)
    write_exe(
        uv,
        "uv",
        'echo "uv $*" >> "$CALLS"\n'
        'case " $* " in *" alpasim_wizard "*)\n'
        '  for a in "$@"; do case "$a" in wizard.log_dir=*) d="${a#*=}" ;; esac; done\n'
        '  mkdir -p "$d"; echo "model: {model_type: my_model}" > "$d/driver-config.yaml"\n'
        '  printf "%s\\n" "$COMPOSE" > "$d/docker-compose.yaml" ;;\n'
        '*" python "*) while [ "$1" != python ]; do shift; done; shift; exec "$YAML_PY" "$@" ;;\n'
        "esac\n",
    )


@needs_yaml
def test_dry_run_and_container_check(plugin_box):
    tmp, env, plugin, calls = plugin_box
    _uv_stub(tmp)
    extra = {"COMPOSE": json.dumps(_COMPOSE), "YAML_PY": YAML_PY}
    body = (
        f'driver_plugin_validate "{ROOT}/scripts/driver_plugin.py" >/dev/null || exit 9\n'
        "PLUGIN_IMG=pai-alpasim-driver:t-p0; DRIVER_PLUGIN_MODEL=my_model\n"
        'driver_plugin_check deploy=local driver=my_driver "scenes.scene_cache=/x"; echo "rc=$?"'
    )
    r = _helper(env, body, extra)
    assert r.stdout.rstrip().endswith("rc=0"), r.stdout + r.stderr
    log = calls.read_text()
    assert "uv run alpasim_wizard deploy=local driver=my_driver scenes.scene_cache=/x wizard.dry_run=true" in log
    assert "compose-check" in log and log.index("compose-check") < log.index("driver-check")
    run = next(ln for ln in log.splitlines() if ln.startswith("docker run"))
    assert "--network none" in run and "pai-alpasim-driver:t-p0" in run and "driver-check" in run
    assert "--model my_model" in run and "--gpus" not in run
    # only driver-config.yaml reaches the plugin's code, not the rest of the dry run (configs, compose)
    assert "/dryrun/driver-config.yaml:/pai-config/driver-config.yaml:ro" in run and "/dryrun:/pai-config" not in run
    # a driver on the host network stops before the simulation
    host = json.loads(json.dumps(_COMPOSE))
    host["services"]["driver-0"]["network_mode"] = "host"
    calls.write_text("")
    r = _helper(env, body, {**extra, "COMPOSE": json.dumps(host)})
    assert r.stdout.rstrip().endswith("rc=1") and "outside the IMDS drop" in r.stdout and "network_mode" in r.stdout
    assert "driver-check" not in calls.read_text()


@needs_yaml
def test_driver_check_reuses_this_runs_scene_cache_dry_run(plugin_box):
    """The scene-prep dry run used the same arguments, so its files are reused when this run wrote them. Older files
    are not."""
    tmp, env, _plugin, calls = plugin_box
    _uv_stub(tmp)
    extra = {"COMPOSE": json.dumps(_COMPOSE), "YAML_PY": YAML_PY}
    prep = tmp / "tutorial-scene-prep"
    body = (
        f'driver_plugin_validate "{ROOT}/scripts/driver_plugin.py" >/dev/null || exit 9\n'
        # the scene-prep dry run comes later than the plugin's validation (info.json). STALE=1 dates it before
        f'sleep 1; mkdir -p "{prep}"; echo "model: {{model_type: my_model}}" > "{prep}/driver-config.yaml"\n'
        f'printf "%s\\n" "$COMPOSE" > "{prep}/docker-compose.yaml"\n'
        f'if [ "$STALE" = 1 ]; then touch -t 0001010000 "{prep}"/*; fi\n'
        "PLUGIN_IMG=pai-alpasim-driver:t-p0; DRIVER_PLUGIN_MODEL=my_model\n"
        f'driver_plugin_check --reuse "{prep}" deploy=local driver=my_driver; echo "rc=$?"'
    )
    for stale in ("0", "1"):
        calls.write_text("")
        r = _helper(env, body, {**extra, "STALE": stale})
        assert r.stdout.rstrip().endswith("rc=0"), r.stdout + r.stderr
        wizard = "uv run alpasim_wizard" in calls.read_text()
        assert wizard == (stale == "1"), calls.read_text()
        assert ("using the scene-cache dry run's" in r.stdout) == (stale == "0")
        assert "driver-check" in calls.read_text() and "compose-check" in calls.read_text()


def test_log_tails_drop_control_characters(plugin_box):
    """On a failure the helper prints log tails, which hold the plugin's own output."""
    _tmp, env, _plugin, _calls = plugin_box
    r = _helper(
        env, 'printf "ok\\tline\\n\\033[2J\\033]52;c;eA==\\007x\\r\\n" > "$HOME/l"; driver_plugin_show 5 "$HOME/l"'
    )
    assert r.returncode == 0 and r.stdout == "ok\tline\n[2J]52;c;eA==x\n", repr(r.stdout)


def test_stop_removes_every_container_plugin_code_can_reach(plugin_box):
    """The plugin image's containers and the compose services, stopped ones included: the driver mounts the src/
    that the runtime and controller run from. One that is still there stops the run, so it cannot race the upload."""
    _tmp, env, _plugin, calls = plugin_box
    body = (
        f'driver_plugin_validate "{ROOT}/scripts/driver_plugin.py" >/dev/null || exit 9\n'
        'PLUGIN_IMG=pai-alpasim-driver:t-p0; driver_plugin_stop; echo "rc=$?"'
    )
    for stuck in ("", "1"):
        calls.write_text("")
        Path(f"{calls}.rm").unlink(missing_ok=True)
        r = _helper(env, body, {"STUCK": stuck})
        log = [ln for ln in calls.read_text().splitlines() if ln.startswith("docker ")]
        assert log[:3] == [
            "docker ps -aq --filter label=com.docker.compose.project",
            "docker ps -aq --filter ancestor=pai-alpasim-driver:t-p0",
            "docker rm -f c0ffee",
        ], log
        assert log.count("docker rm -f c0ffee") == 1, "listed by both filters, removed once"
        if stuck:
            assert r.stdout.rstrip().endswith("rc=1") and "FAIL: containers that plugin code can reach" in r.stdout
        else:
            assert r.stdout.rstrip().endswith("rc=0") and "FAIL" not in r.stdout, r.stdout + r.stderr


def test_cleanup_unmounts_a_left_over_hook_output(plugin_box):
    """The EXIT trap unmounts a hook's tmpfs before it removes the plugin directory: rm -rf cannot remove a mount."""
    tmp, env, _plugin, calls = plugin_box
    body = (
        f'driver_plugin_validate "{ROOT}/scripts/driver_plugin.py" >/dev/null || exit 9\n'
        'mkdir -p "$PLUGIN_DIR/post-eval/metrics"; : > "$PLUGIN_DIR/post-eval/metrics.log"\n'
        'driver_plugin_cleanup; echo "rc=$?"'
    )
    r = _helper(env, body)
    assert r.stdout.rstrip().endswith("rc=0"), r.stdout + r.stderr
    log = calls.read_text().splitlines()
    plugin_dir = tmp / "opt/i-test1"
    assert f"umount {plugin_dir}/post-eval/metrics" in log and f"umount {plugin_dir}/post-eval/metrics.log" not in log
    assert log.index(f"umount {plugin_dir}/post-eval/metrics") < log.index(f"sudo rm -rf {plugin_dir}")
    assert not plugin_dir.exists()


def test_cleanup_is_a_no_op_without_a_plugin(plugin_box):
    tmp, env, _plugin, calls = plugin_box
    r = _helper(env, "driver_plugin_cleanup; driver_plugin_stop; echo rc=$?")
    assert r.stdout.strip() == "rc=0" and not calls.read_text()


# ---------------------------------------------------------------------------------------------------------
# scripts/run_alpasim.sh wiring
# ---------------------------------------------------------------------------------------------------------
def test_runner_validates_before_anything_heavy():
    text = RUNNER.read_text()
    v = text.index("driver_plugin_validate /opt/driver_plugin.py")
    for later in ("git clone", "setup_local_env.sh", "sudo docker", "hf_dl ", "hf_token_export"):
        assert v < text.index(later), later
    assert text.index("trap 'RC_EXIT=$?") < v, "the EXIT trap (log + run.json + cleanup) is set first"
    trap = re.search(r"trap '([^']*)' EXIT", text).group(1)
    assert trap.index("run_manifest_finish") < trap.index("driver_plugin_cleanup") < trap.index("shutdown"), (
        "run.json resolves the plugin image before the cleanup removes it"
    )
    assert "driver_plugin_cleanup() { :; }" in text.split("trap 'RC_EXIT", 1)[0]
    # fetched only for a plugin variable, or the Alpamayo 2 Edge (and Robotics) drivers that run as plugins
    load = text.index('aws s3 cp "s3://$BUCKET/code/scripts/driver_plugin.sh"')
    assert (
        text[:load]
        .rstrip()
        .splitlines()[-1]
        .startswith(
            'if [ "$A2E_DRIVER" = 1 ] || [ "$A2ER_DRIVER" = 1 ] || [ -n "${DRIVER_PLUGIN:-}${DRIVER_PLUGIN_SHA256:-}'
        )
    )
    assert 'case "$DRIVER" in alpamayo2_edge|alpamayo2_edge_1cam) A2E_DRIVER=1 ;; esac' in text[:load]
    assert 'case "$DRIVER" in a2e_robotics_1cam) A2ER_DRIVER=1 ;; esac' in text[:load]


def test_runner_default_path_is_unchanged():
    text = RUNNER.read_text()
    assert 'if [ -n "${DRIVER_PLUGIN:-}" ]; then DRIVER="${DRIVER:-}"; else DRIVER="${DRIVER:-vavam}"; fi' in text
    assert 'else\n  WIZ_ARGS+=("++services.driver.environments=[HF_TOKEN]")\nfi\n' in text
    for needle in (
        'driver_plugin_configs "$PWD"',
        'driver_plugin_weights "$PWD"',
        'driver_plugin_data "$PWD"',
        'driver_plugin_wizard_args "$PWD"',
        'driver_plugin_image "$PWD" "$LOCAL_IMG" "$CACHE_TAG"',
        'driver_plugin_check ${REUSE[@]+"${REUSE[@]}"} "${WIZ_ARGS[@]}"',
    ):
        line = next(ln for ln in text.splitlines() if needle in ln)
        before = text[: text.index(line)]
        assert 'if [ "$PLUGIN" = 1 ]; then' in line or before.rfind('if [ "$PLUGIN" = 1 ]; then') > before.rfind(
            "\nfi\n"
        ), needle
    # the built-in model records and licence lines are not printed for a plugin driver named like a built-in prefix
    assert text.count('[ "$PLUGIN" = 1 ] || case "$DRIVER" in') == 2


def test_runner_appends_wiz_extra_after_the_plugin_arguments():
    text = RUNNER.read_text()
    assert text.index('WIZ_ARGS+=("${DRIVER_PLUGIN_IMAGE_ARGS[@]}")') < text.index(
        "IFS=';' read -ra WX <<< \"$WIZ_EXTRA\""
    )
    assert text.index('WIZ_ARGS+=("${DRIVER_PLUGIN_ARGS[@]}")') < text.index("IFS=';' read -ra WX <<< \"$WIZ_EXTRA\"")
    assert text.index("IFS=';' read -ra WX") < text.index("scene cache: preparing") < text.index("driver_plugin_check")
    assert text.index("driver_plugin_check") < text.index('run_wizard tutorial "$WIZARD_TIMEOUT"')


def test_plugin_runs_upload_the_log_directory_without_following_symlinks(tmp_path):
    """A link that plugin code puts in tutorial/ must not upload a host file."""
    text = RUNNER.read_text()
    m = re.search(r"^upload_dir\(\) \{.*?^\}\n", text, re.S | re.M)
    assert m, "upload_dir() not found in run_alpasim.sh"
    collect = text[text.index('phase "collect results"') : text.index('run_record output "$S3/aggregate/" aggregate')]
    assert 'SYNC_OPTS=(); [ "$PLUGIN" = 1 ] && SYNC_OPTS=(--no-follow-symlinks)' in collect
    assert [ln for ln in collect.splitlines() if ln.startswith("upload_dir ")] == [
        "upload_dir aggregate",
        "upload_dir eval",
        "upload_dir txt-logs",
    ]
    assert '[ "$PLUGIN" = 1 ] && [ -L "$PWD/tutorial/$f" ] && continue' in collect
    assert 'aws s3 cp "$PWD/tutorial/$f" "$S3/$f" --quiet ${SYNC_OPTS[@]+"${SYNC_OPTS[@]}"}' in collect
    assert "aws s3 sync" not in code_only(collect.replace(m.group(0), "")), "every directory goes through upload_dir"
    stub = tmp_path / "stub"
    stub.mkdir()
    write_exe(stub, "aws", 'echo "aws $*" >> "$CALLS"\n')
    (tmp_path / "tutorial/aggregate").mkdir(parents=True)
    (tmp_path / "tutorial/txt-logs").symlink_to("/etc")
    calls = tmp_path / "calls.log"
    script = tmp_path / "upload-dir.sh"  # PLUGIN is its argument
    script.write_text(
        'phase() { echo "[PHASE] $*"; }; PLUGIN=$1; S3=s3://b/runs/alpasim/r\n'
        f'SYNC_OPTS=(); [ "$PLUGIN" = 1 ] && SYNC_OPTS=(--no-follow-symlinks)\n{m.group(0)}'
        "upload_dir aggregate; upload_dir txt-logs\n"
    )
    for plugin in ("0", "1"):
        calls.write_text("")
        r = subprocess.run(
            ["bash", str(script), plugin],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=30,
            env={"PATH": f"{stub}:/usr/bin:/bin", "CALLS": str(calls)},
        )
        log = calls.read_text().splitlines()
        assert r.returncode == 0, r.stderr
        if plugin == "1":
            assert log == [
                f"aws s3 sync {tmp_path}/tutorial/aggregate s3://b/runs/alpasim/r/aggregate/ --quiet "
                "--no-follow-symlinks"
            ], log
            assert "tutorial/txt-logs is a symbolic link: not uploaded" in r.stdout
        else:
            assert log == [
                f"aws s3 sync {tmp_path}/tutorial/{d} s3://b/runs/alpasim/r/{d}/ --quiet"
                for d in ("aggregate", "txt-logs")
            ], log


def test_driver_plugin_py_runs_on_the_instance_python():
    """GPU hosts run the helper with the DLAMI's python3 (3.10): stdlib only at the top level, no 3.11+ syntax."""
    text = (ROOT / "scripts/driver_plugin.py").read_text()
    top = [ln for ln in text.splitlines() if re.match(r"(import|from) ", ln)]
    mods = {re.match(r"(?:import|from) ([a-z_][a-z0-9_]*)", ln).group(1) for ln in top}
    assert mods <= {
        "__future__",
        "argparse",
        "base64",
        "configparser",
        "csv",
        "hashlib",
        "io",
        "json",
        "os",
        "re",
        "stat",
        "sys",
        "zipfile",
        "email",
        "pathlib",
    }, mods
    assert "import tomllib" in text and "except ImportError" in text
