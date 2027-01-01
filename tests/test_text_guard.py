"""The Cosmos text guardrail on Cosmos Reason's texts before they are stored (scripts/cosmos3/text_guard.*), offline:
a stand-in presets module and stubs of git, uv and the driver."""

from __future__ import annotations

import json
import os
import secrets
import shlex
import shutil
import stat
import subprocess

import pytest

from helpers import CLI, ROOT, SETTINGS_ENV, bash_script, load_module, pins_env, run_bash, run_python, write_exe

TG_PY = ROOT / "scripts/cosmos3/text_guard.py"
TG_SH = ROOT / "scripts/cosmos3/text_guard.sh"
TG = load_module("text_guard_tests", TG_PY)
PINS = pins_env()
TOKEN = "hf_" + "t" * 34  # token-shaped, built at run time (tests/test_repo_hygiene.py)

STAND_IN = """
import json, os
print("a framework line at import")
FAIL = {fail!r}
def create_text_guardrail_runner(offload_model_to_cpu=False, raise_on_error=False):
    if os.environ.get("CALLS"):
        with open(os.environ["CALLS"], "a") as f:
            f.write(json.dumps({{"offload_model_to_cpu": offload_model_to_cpu, "raise_on_error": raise_on_error}}) + "\\n")
    if FAIL == "runner":
        raise RuntimeError("cannot load Qwen3Guard")
    if FAIL == "wordlist":  # a FAIL_LINES line in the framework's log while the runner loads
        print("Error reading file custom.txt: 'utf-8' codec can't decode byte 0xff")
    return "runner"
def run_text_guardrail(text, runner):
    assert runner == "runner"
    print("checking:", text)  # a framework log line that names the text
    if "boom" in text:
        raise ValueError("model error")
    if "mute" in text:  # a FAIL_LINES line while a text is checked
        print("Unexpected error occurred when running Qwen3Guard guardrail: CUDA error")
        return True
    return {{"odd": "safe"}}.get(text, "unsafe" not in text)
"""


def _stand_in(tmp_path, fail: str = ""):
    path = tmp_path / f"presets_{fail or 'ok'}.py"
    path.write_text(STAND_IN.format(fail=fail))
    return path


def test_the_check_is_the_framework_text_check_of_the_pin_step():
    iface = json.loads((ROOT / "scripts/cosmos3/framework-interface.json").read_text())
    assert TG.TEXT_CHECK == iface["text_check"]
    assert TG.PRESETS_MODULE == "cosmos_framework.auxiliary.guardrail.common.presets"


def test_check_passes_only_an_explicit_true_and_writes_no_text(tmp_path):
    """An exception is error. A runner that cannot be made gives every key error (exit 2)."""
    texts = {"a": "a wet road at dusk", "b": "an unsafe text", "c": "odd", "d": "boom here"}
    (tmp_path / "texts.json").write_text(json.dumps(texts))
    out, calls = tmp_path / "verdicts.json", tmp_path / "calls.jsonl"

    def check(fail="", texts_file="texts.json"):
        return run_python(
            "-I",
            TG_PY,
            "check",
            "--texts",
            tmp_path / texts_file,
            "--out",
            out,
            "--offload",
            "1",
            "--presets-module",
            _stand_in(tmp_path, fail),
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, **SETTINGS_ENV, "CALLS": str(calls)},
        )

    r = check()
    assert r.returncode == 0, r.stderr
    assert json.loads(out.read_text()) == {"a": "pass", "b": "blocked", "c": "blocked", "d": "error"}
    assert json.loads(calls.read_text().splitlines()[0]) == {"offload_model_to_cpu": True, "raise_on_error": True}
    # the stand-in's own log line names the text; text_guard.py's own lines never do
    own = [line for line in (r.stdout + r.stderr).splitlines() if not line.startswith("checking:")]
    assert not [t for t in texts.values() if any(t in line for line in own)], own
    r = check(fail="runner")
    assert r.returncode == 2 and json.loads(out.read_text()) == dict.fromkeys("abcd", "error")
    (tmp_path / "bad.json").write_text(json.dumps({"a": 1}))
    assert check(texts_file="bad.json").returncode == 1


def test_guardrail_pass_runs_the_same_text_check(tmp_path):
    """guardrail_pass.py --texts uses text_guard.py's functions: the same verdicts and exit codes."""
    gp = load_module("guardrail_pass_shared_check", ROOT / "scripts/cosmos3/guardrail_pass.py")
    assert gp.load_presets.__code__.co_filename == str(TG_PY)
    assert gp.make_runner.__code__.co_filename == str(TG_PY)
    texts = {"a": "a wet road at dusk", "b": "an unsafe text", "c": "odd", "d": "boom here"}
    for fail, want in (
        ("", ({"a": "pass", "b": "blocked", "c": "blocked", "d": "error"}, 0)),
        ("runner", (dict.fromkeys("abcd", "error"), 2)),
    ):
        presets = TG.load_presets(str(_stand_in(tmp_path, fail)))
        assert gp.check_texts(presets, TG.TEXT_CHECK, texts, True) == want
        assert TG.check_texts(presets, TG.TEXT_CHECK, texts, True) == want


@pytest.mark.parametrize("fail, text", [("wordlist", "a quiet street"), ("", "mute this")])
def test_a_check_that_does_not_run_in_full_passes_nothing(tmp_path, fail, text):
    """A FAIL_LINES line in the framework's log gives every key error (exit 2)."""
    (tmp_path / "texts.json").write_text(json.dumps({"a": "a wet road at dusk", "b": text}))
    out = tmp_path / "verdicts.json"
    r = run_python(
        "-I",
        TG_PY,
        "check",
        "--texts",
        tmp_path / "texts.json",
        "--out",
        out,
        "--presets-module",
        _stand_in(tmp_path, fail),
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, **SETTINGS_ENV},
    )
    assert r.returncode == 2 and json.loads(out.read_text()) == {"a": "error", "b": "error"}, r.stderr


# --- text_guard.sh ---------------------------------------------------------------------------------------------------
SETUP = """set -uo pipefail
install_uv() { :; }
run_record() { echo "$*" >> "$RECORDS"; }
. "$1"
text_guard_setup "$2"
rc=$?
[ "$rc" != 0 ] || text_guard_record "$2"
exit "$rc"
"""


def _stubs(tmp_path):
    """uv and uvx are plain files: text_guard_env copies them into <dir>/bin."""
    stubs = tmp_path / "stubs"
    stubs.mkdir(parents=True, exist_ok=True)
    write_exe(stubs, "nvidia-smi", 'echo "$DRIVER"\n')
    write_exe(stubs, "timeout", 'shift; exec "$@"\n')
    write_exe(stubs, "curl", "exit 1\n")
    write_exe(
        stubs,
        "git",
        'echo "$*" >> "$LOGS/git"\n'
        'if [ "$1" = init ]; then mkdir -p "$3"; exit 0; fi\n'
        "d=$2; shift 2\n"
        'case "$1" in\n'
        '  -c) g="$d/cosmos_framework/auxiliary/guardrail/common"; mkdir -p "$g"\n'
        '      echo "GUARDRAIL1_CHECKPOINT = \'$FAKE_G1\'" > "$g/core.py" ;;\n'
        '  rev-parse) echo "${FAKE_HEAD:-$PIN_COSMOS_FRAMEWORK_REF}" ;;\n'
        "esac\n",
    )
    write_exe(
        stubs,
        "uv",
        '[ "$1" != --version ] || { echo "uv $FAKE_UV_VERSION"; exit 0; }\n'
        'echo "$*" >> "$LOGS/uv"; echo "${UV_PYTHON_INSTALL_DIR:-none}" >> "$LOGS/uv.python-dir"\n'
        'case " $* " in\n'
        '  *" --project "*) mkdir -p "$UV_PROJECT_ENVIRONMENT" "$UV_CACHE_DIR" ;;\n'
        '  *" sync "*) mkdir -p .venv/bin && printf \'#!/bin/bash\\nenv\\necho "ARGS $*"\\n\' > .venv/bin/python\n'
        "     chmod +x .venv/bin/python ;;\n"
        "esac\n",
        plain=True,
    )
    # argv: --with <spec> python -I -c <code> <repo> <revision> <hub>
    write_exe(
        stubs,
        "uvx",
        'echo "$*" >> "$LOGS/uvx.argv"; env >> "$LOGS/uvx.env"\n'
        'shift 6; repo=$1 rev=$2 hub=$3; echo "$repo" >> "$LOGS/uvx.calls"\n'
        'cat > "$LOGS/uvx.stdin.${repo##*/}"\n'
        'snap="$hub/models--${repo//\\//--}/snapshots/$rev"\n'
        'mkdir -p "$snap" && echo "$snap"\n',
        plain=True,
    )
    return stubs


WORD_LISTS = ("custom", "exact_match", "whitelist", "nltk_data")


def _snapshot(path, lists=WORD_LISTS):
    """A copy of blocklist/ of Cosmos-Guardrail1 (the cache fill's) with one file in each named folder."""
    for name in lists:
        (path / "blocklist" / name).mkdir(parents=True)
        (path / "blocklist" / name / "list").write_text("word\n")
    return path


def _environ(tmp_path, logs, driver, env):
    stubs = _stubs(tmp_path)
    logs.mkdir(exist_ok=True)
    return {
        **SETTINGS_ENV,
        **PINS,
        "PATH": f"{stubs}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "LOGS": str(logs),
        "RECORDS": str(tmp_path / "records"),
        "DRIVER": driver,
        "FAKE_G1": PINS["PIN_GUARDRAIL1_REV"],
        "FAKE_UV_VERSION": PINS["PIN_UV_VERSION"],
        "HF_TOKEN": TOKEN,  # in the caller's environment: never in a child's
        "AWS_SECRET_ACCESS_KEY": secrets.token_hex(8),  # a fake key: the launcher passes no AWS variable on
        **env,
    }


def _setup(tmp_path, *, driver="595.45.04", **env):
    """text_guard.sh with stubs. TG_GUARDRAIL1_SNAPSHOT is a full copy of the word lists unless env sets it."""
    logs = tmp_path / "logs"
    full = _environ(tmp_path, logs, driver, {"TG_GUARDRAIL1_SNAPSHOT": str(_snapshot(tmp_path / "copy")), **env})
    d = tmp_path / "tg"
    r = run_bash(SETUP, TG_SH, d, capture_output=True, text=True, timeout=60, env=full)
    return r, d, logs


def test_setup_writes_an_offline_launcher_without_the_token_and_the_record(tmp_path):
    """A driver of 580 or later takes cu130. Cosmos-Guardrail1 is gated: its word lists link to the cache fill's copy.
    The 0700 launcher runs under env -i: offline, no token, no AWS variable."""
    r, d, logs = _setup(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    sync = next(line for line in (logs / "uv").read_text().splitlines() if "--project" not in line)
    assert "--locked" in sync and "--group cu130" in sync and "--extra guardrail" in sync and "train" not in sync
    link = d / f"hf/hub/models--nvidia--Cosmos-Guardrail1/snapshots/{PINS['PIN_GUARDRAIL1_REV']}"
    assert link.is_symlink() and os.path.realpath(link) == os.path.realpath(tmp_path / "copy")
    qwen = d / "hf/hub/models--Qwen--Qwen3Guard-Gen-0.6B"
    assert (qwen / "refs/main").read_text() == PINS["PIN_QWEN3GUARD_REV"]
    assert (logs / "uvx.calls").read_text().split() == ["Qwen/Qwen3Guard-Gen-0.6B"]
    assert (logs / "uvx.stdin.Qwen3Guard-Gen-0.6B").read_text() == ""
    assert TOKEN not in (logs / "uvx.argv").read_text() + (logs / "uvx.env").read_text()
    launcher = d / "text-guard"
    assert stat.S_IMODE(launcher.stat().st_mode) == 0o700 and (d / "text_guard.py").read_bytes() == TG_PY.read_bytes()
    env = {**SETTINGS_ENV, "PATH": "/usr/bin:/bin", "HF_TOKEN": TOKEN, "AWS_ACCESS_KEY_ID": "x"}
    out = run_bash('exec "$1" check', launcher, capture_output=True, text=True, timeout=30, env=env).stdout
    seen = dict(line.split("=", 1) for line in out.splitlines() if "=" in line and not line.startswith("ARGS"))
    assert seen["HF_HUB_OFFLINE"] == "1" and seen["UV_OFFLINE"] == "1" and seen["HF_HUB_CACHE"] == str(d / "hf/hub")
    assert not {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"} & set(seen) and not [k for k in seen if k.startswith("AWS_")]
    assert out.splitlines()[-1] == f"ARGS -I {d / 'text_guard.py'} check"
    records = (tmp_path / "records").read_text().splitlines()
    assert f"model nvidia/Cosmos-Guardrail1 {PINS['PIN_GUARDRAIL1_REV']} hf" in records
    assert "param text_guardrail_uv_group cu130" in records and "param text_guardrail blocklist+qwen3guard" in records


@pytest.mark.parametrize(
    "env, said",
    [
        ({"DRIVER": "570.86.15"}, None),  # the floor itself
        ({"DRIVER": "560.35.03"}, "570 or later"),
        ({"PIN_GUARDRAIL1_REV": "main", "ALLOW_UNPINNED": "1"}, "PIN_GUARDRAIL1_REV is not a 40-hex commit"),
        ({"FAKE_G1": "0" * 40}, "does not name PIN_GUARDRAIL1_REV"),
        ({"FAKE_HEAD": "f" * 40}, "cannot check out"),
    ],
)
def test_setup_refuses_what_it_cannot_pin_and_writes_no_launcher(tmp_path, env, said):
    """A driver of 570 to 579 takes cu128. A pin that is not a commit stops it even with ALLOW_UNPINNED=1."""
    r, d, logs = _setup(tmp_path, **env)
    if said is None:
        assert r.returncode == 0 and "--group cu128" in (logs / "uv").read_text(), r.stderr
        return
    assert r.returncode == 1 and said in r.stderr, r.stderr
    assert not (d / "text-guard").exists()


@pytest.mark.parametrize("copy", ["unset", "missing", "three lists"])
def test_setup_needs_the_copy_of_every_word_list_and_downloads_none(tmp_path, copy):
    """Cosmos-Guardrail1 is gated and the setup has no token: it names the fill and stops before the checkout."""
    if copy == "three lists":
        snap = str(_snapshot(tmp_path / "c3", WORD_LISTS[:3]))
    else:
        snap = "" if copy == "unset" else str(tmp_path / "nothing")
    r, d, logs = _setup(tmp_path, TG_GUARDRAIL1_SNAPSHOT=snap)
    fill = f"{CLI} cache fill --models cosmos_guardrail1 --fill models"  # the model only, no image build
    said = "no blocklist/nltk_data" if copy == "three lists" else fill
    assert r.returncode == 1 and said in r.stderr, r.stderr
    assert not (d / "text-guard").exists() and not (logs / "git").exists() and not (logs / "uvx.calls").exists()


def test_the_word_lists_fail_line_names_the_fill_of_the_caller(tmp_path):
    """The caption job names its own fill."""
    hint = f"{CLI} cache fill --models cosmos_guardrail1_lists"
    r, d, logs = _setup(tmp_path, TG_GUARDRAIL1_SNAPSHOT="", TG_FILL_HINT=hint)
    assert r.returncode == 1 and f"in TG_GUARDRAIL1_SNAPSHOT ({hint})" in r.stderr, r.stderr
    assert "--fill models" not in r.stderr and not (d / "text-guard").exists() and not (logs / "git").exists()


# --- text_guard_env and TG_PREBUILT: an image build's environment and its use in a job --------------------------------
ENV = """set -uo pipefail
if [ -z "${NO_INSTALL_UV:-}" ]; then install_uv() { :; }; fi
. "$1"
text_guard_env "$2" "$3"
"""


def _build(tmp_path, group="cu128", **env):
    """text_guard_env with no NVIDIA driver, as an image build runs it."""
    logs, d = tmp_path / "build-logs", tmp_path / "image"
    full = _environ(tmp_path, logs, "", env)
    return run_bash(ENV, TG_SH, d, group, capture_output=True, text=True, timeout=60, env=full), d, logs


def test_env_makes_the_framework_environment_and_nothing_of_a_run(tmp_path):
    """It needs no driver. An image holds no model: no hub, word lists, Qwen3Guard or launcher."""
    r, d, logs = _build(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"fetch -q --depth 1 origin {PINS['PIN_COSMOS_FRAMEWORK_REF']}" in (logs / "git").read_text()
    sync, hf_cli = (logs / "uv").read_text().splitlines()
    assert "--locked" in sync and "--group cu128" in sync and "--extra guardrail" in sync and "train" not in sync
    assert "--locked" in hf_cli and "--project cosmos_framework/utils/hf_cli" in hf_cli
    assert (logs / "uv.python-dir").read_text().split() == [str(d / "python")] * 2
    assert all(os.access(d / p, os.X_OK) for p in ("bin/uv", "bin/uvx", "cosmos-framework/.venv/bin/python"))
    assert (d / "hf-cli-env").is_dir() and stat.S_IMODE(d.stat().st_mode) == 0o700
    assert (d / "framework_ref").read_text() == PINS["PIN_COSMOS_FRAMEWORK_REF"] + "\n"
    assert (d / "group").read_text() == "cu128\n"
    assert not (d / "hf").exists() and not (d / "text-guard").exists() and not (logs / "uvx.calls").exists()
    assert not [p for p in d.rglob("*") if "Guardrail1" in p.name or "Qwen3Guard" in p.name]


@pytest.mark.parametrize(
    "group, env, said",
    [
        ("cu124", {}, "CUDA group 'cu124': cu128 or cu130"),
        ("", {}, "CUDA group '': cu128 or cu130"),
        (
            "cu128",
            {"PIN_COSMOS_FRAMEWORK_REF": "main", "ALLOW_UNPINNED": "1"},
            "PIN_COSMOS_FRAMEWORK_REF is not a 40-hex commit",
        ),
        ("cu128", {"PIN_GUARDRAIL1_REV": "0" * 39}, "PIN_GUARDRAIL1_REV is not a 40-hex commit"),
        ("cu128", {"NO_INSTALL_UV": "1", "FAKE_UV_VERSION": "0.0.1"}, "the pinned uv"),
    ],
)
def test_env_refuses_another_group_a_pin_that_is_not_a_commit_and_another_uv(tmp_path, group, env, said):
    """A pin that is not a commit is refused also with ALLOW_UNPINNED=1. A refusal makes no checkout and no group
    file."""
    r, d, logs = _build(tmp_path, group, **env)
    assert r.returncode == 1 and said in r.stderr, r.stderr
    assert not (logs / "git").exists() and not (d / "group").exists()


def test_env_without_install_uv_takes_the_uv_on_path_at_the_pin(tmp_path):
    """A build that installs the pinned uv itself (no fetch_verified.sh) gets the same environment."""
    r, d, _ = _build(tmp_path, "cu130", NO_INSTALL_UV="1")
    assert r.returncode == 0 and (d / "group").read_text() == "cu130\n", r.stderr
    assert os.access(d / "bin/uv", os.X_OK) and os.access(d / "bin/uvx", os.X_OK)


@pytest.mark.parametrize(
    "group, driver, said",
    [
        ("cu128", "575.51.03", None),
        ("cu128", "560.35.03", "the CUDA group cu128 of TG_PREBUILT needs 570 or later"),
        ("cu130", "575.51.03", "the CUDA group cu130 of TG_PREBUILT needs 580 or later"),
    ],
)
def test_setup_with_a_prebuilt_env_runs_no_git_and_no_sync(tmp_path, group, driver, said):
    """TG_PREBUILT (the caption image): a driver too old for its group stops the setup. Else it does a host setup with
    the env's python and hf CLI environment."""
    built, image, _ = _build(tmp_path, group)
    assert built.returncode == 0, built.stderr
    r, d, logs = _setup(tmp_path, driver=driver, TG_PREBUILT=str(image))
    assert not (logs / "git").exists() and not (logs / "uv").exists()
    if said:
        assert r.returncode == 1 and said in r.stderr, r.stderr
        assert not (d / "text-guard").exists() and not (logs / "uvx.calls").exists()
        return
    assert r.returncode == 0, r.stdout + r.stderr
    link = d / f"hf/hub/models--nvidia--Cosmos-Guardrail1/snapshots/{PINS['PIN_GUARDRAIL1_REV']}"
    assert link.is_symlink() and os.path.realpath(link) == os.path.realpath(tmp_path / "copy")
    assert (d / "hf/hub/models--Qwen--Qwen3Guard-Gen-0.6B/refs/main").read_text() == PINS["PIN_QWEN3GUARD_REV"]
    assert (logs / "uvx.calls").read_text().split() == ["Qwen/Qwen3Guard-Gen-0.6B"]
    assert (logs / "uvx.stdin.Qwen3Guard-Gen-0.6B").read_text() == ""
    assert TOKEN not in (logs / "uvx.argv").read_text() + (logs / "uvx.env").read_text()
    words = shlex.split((d / "text-guard").read_text().splitlines()[-1])
    py = str(image / "cosmos-framework/.venv/bin/python")
    assert words[:3] == ["exec", "env", "-i"] and words[-4:] == [py, "-I", str(d / "text_guard.py"), "$@"]
    assert f"IMAGINAIRE_HF_CLI_ENVIRONMENT={image / 'hf-cli-env'}" in words
    assert f"UV_CACHE_DIR={image / 'uv-cache-hf'}" in words and f"UV_PYTHON_INSTALL_DIR={image / 'python'}" in words
    assert f"UV_PYTHON_INSTALL_DIR={image / 'python'}" in (logs / "uvx.env").read_text().splitlines()
    env = {**SETTINGS_ENV, "PATH": "/usr/bin:/bin", "HF_TOKEN": TOKEN, "AWS_ACCESS_KEY_ID": "x"}
    out = run_bash('exec "$1" check', d / "text-guard", capture_output=True, text=True, timeout=30, env=env).stdout
    seen = dict(line.split("=", 1) for line in out.splitlines() if "=" in line and not line.startswith("ARGS"))
    assert seen["PATH"].split(":")[0] == str(image / "bin") and seen["HF_HUB_OFFLINE"] == "1"
    assert not {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"} & set(seen) and not [k for k in seen if k.startswith("AWS_")]
    assert out.splitlines()[-1] == f"ARGS -I {d / 'text_guard.py'} check"
    assert "param text_guardrail_uv_group cu128" in (tmp_path / "records").read_text().splitlines()


@pytest.mark.parametrize("case", ["empty", "no group file", "no uv-cache-hf", "other framework", "other guardrail"])
def test_setup_refuses_a_prebuilt_env_that_is_not_finished_or_not_at_the_pins(tmp_path, case):
    """text_guard_env writes the group file last. The hf CLI reads uv-cache-hf offline."""
    built, image, _ = _build(tmp_path)
    assert built.returncode == 0, built.stderr
    env = {"TG_PREBUILT": str(image)}
    if case == "empty":
        env["TG_PREBUILT"] = str(tmp_path / "empty")
        (tmp_path / "empty").mkdir()
    elif case == "no group file":
        (image / "group").unlink()
    elif case == "no uv-cache-hf":
        (image / "uv-cache-hf").rmdir()
    elif case == "other framework":
        env["PIN_COSMOS_FRAMEWORK_REF"] = "a" * 40
    else:
        env["PIN_GUARDRAIL1_REV"] = "b" * 40
    r, d, logs = _setup(tmp_path, **env)
    unfinished = ("empty", "no group file", "no uv-cache-hf")
    said = "not an environment of text_guard_env" if case in unfinished else "not cosmos-framework at"
    assert r.returncode == 1 and said in r.stderr, r.stderr
    assert not (d / "text-guard").exists() and not (logs / "uvx.calls").exists() and not (logs / "git").exists()


@pytest.mark.parametrize("where", ["the env with a slash", "a folder in the env", "the folder above the env"])
def test_setup_never_empties_the_prebuilt_env(tmp_path, where):
    """A <dir> in or above TG_PREBUILT stops the setup before it empties <dir>."""
    built, image, _ = _build(tmp_path)
    assert built.returncode == 0, built.stderr
    d = {"the env with a slash": f"{image}/", "a folder in the env": image / "bin"}.get(where, tmp_path)
    env = {"TG_GUARDRAIL1_SNAPSHOT": str(_snapshot(tmp_path / "copy")), "TG_PREBUILT": str(image)}
    full = _environ(tmp_path, tmp_path / "logs", "595.45.04", env)
    r = run_bash(SETUP, TG_SH, d, capture_output=True, text=True, timeout=60, env=full)
    assert r.returncode == 1 and "not in or above TG_PREBUILT" in r.stderr, r.stderr
    assert os.access(image / "bin/uv", os.X_OK) and (image / "group").read_text() == "cu128\n"
    assert not (tmp_path / "logs/uvx.calls").exists()


def test_setup_on_a_host_keeps_the_framework_environment_in_its_folder(tmp_path):
    """On a host (the rollout judge): uv's CPython in <dir>/python, and the pinned uv of <dir>/bin first on the
    launcher's PATH."""
    r, d, logs = _setup(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (logs / "uv.python-dir").read_text().split() == [str(d / "python")] * 2
    assert f"UV_PYTHON_INSTALL_DIR={d / 'python'}" in (logs / "uvx.env").read_text().splitlines()
    words = shlex.split((d / "text-guard").read_text().splitlines()[-1])
    assert f"PATH={d / 'bin'}:/usr/bin:/bin" in words and f"UV_PYTHON_INSTALL_DIR={d / 'python'}" in words
    assert os.access(d / "bin/uv", os.X_OK) and os.access(d / "bin/uvx", os.X_OK)


NO_PINS = """set -uo pipefail
. "$1"
echo "sourced: $?"
text_guard_setup "$2"; echo "setup: $?"
text_guard_env "$2" cu128; echo "env: $?"
text_guard_record "$2"; echo "record: $?"
"""
# Each bash of this computer: /bin/bash of macOS is bash 3.2
BASHES = sorted({os.path.realpath(b) for b in ("/bin/bash", shutil.which("bash")) if b and os.path.exists(b)})


@pytest.mark.parametrize("bash", BASHES)
def test_sourcing_without_pins_returns_to_the_caller(tmp_path, bash):
    """A caller with set -u goes on. Each function then returns 1 with the pins line and makes no folder."""
    env = {**SETTINGS_ENV, "PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    args = [bash, bash_script(NO_PINS), str(TG_SH), str(tmp_path / "tg")]
    # nosemgrep: dangerous-subprocess-use-audit - a bash of this computer, the test's own script and paths, no shell
    r = subprocess.run(args, capture_output=True, text=True, timeout=30, env=env)
    assert r.stdout.splitlines() == ["sourced: 0", "setup: 1", "env: 1", "record: 1"], r.stdout + r.stderr
    assert r.stderr.count("PIN_COSMOS_FRAMEWORK_REF is not set: pins.env not loaded") == 2, r.stderr
    assert not (tmp_path / "tg").exists()
