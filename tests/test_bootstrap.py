"""tools/bootstrap.py (`make prerequisites`, `make bootstrap`), offline with fake tools and mocked install steps."""

import ast
import hashlib
import io
import json
import re
import shutil
import sys
import tarfile
from pathlib import Path

from helpers import ROOT, load_module, run_python, write_exe
from pipeline_cli.core import repo
from stacks import pins

SCRIPT = ROOT / "tools/bootstrap.py"
bs = load_module("bootstrap", SCRIPT)
PINS = bs.read_pins()


def test_it_parses_as_python_3_8_and_uses_the_standard_library_only():
    tree = ast.parse(SCRIPT.read_text(), feature_version=(3, 8))
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert imported <= set(sys.stdlib_module_names), imported


def test_it_reads_the_pins_of_stacks_pins_and_the_makefile_runs_it():
    names = [
        "UV_VERSION",
        "CDK_CLI_NODE_FLOOR",
        "PYTHON_VERSION",
        "CDK_CLI_VERSION",
        *(pin[len("PIN_") :] for _, pin in bs.UV_SHA256_TARGETS.values()),
    ]
    assert {n: PINS["PIN_" + n] for n in names} == {n: pins.value(n) for n in names}
    assert all(re.fullmatch(r"[0-9a-f]{64}", PINS[pin]) for _, pin in bs.UV_SHA256_TARGETS.values())
    assert bs.cli_name() == repo.cli_name()
    recipes = dict(re.findall(r"^([a-z]+):\n\t(.+)$", (ROOT / "Makefile").read_text(), re.M))
    assert (recipes["prerequisites"], recipes["bootstrap"]) == (
        "python3 tools/bootstrap.py check",
        "python3 tools/bootstrap.py install",
    )


def _checkout(tmp_path):
    """The files that the check reads, in a temporary checkout."""
    root = tmp_path / "repo"
    for rel in ("tools/bootstrap.py", "pins/pins.toml", "pins/ci.toml", "pins/npm/package.json", "pyproject.toml"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, root / rel)
    return root


def _check(root, fake, tmp_path):
    r = run_python(
        "-I",
        root / "tools/bootstrap.py",
        "check",
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": str(fake), "HOME": str(tmp_path / "home")},
    )
    return r.returncode, r.stdout


def test_check_gives_pass_fail_warn_and_info_with_fake_tools(tmp_path):
    root, fake = _checkout(tmp_path), tmp_path / "bin"
    fake.mkdir()
    uv, node = PINS["PIN_UV_VERSION"], PINS["PIN_CDK_CLI_NODE_FLOOR"]  # the CDK CLI's floor, not the desktop's
    write_exe(fake, "uv", f"echo 'uv {uv} (0000000 2026-01-01 x86_64-unknown-linux-gnu)'\n")
    write_exe(fake, "node", f"echo v{node}.0.0\n")  # the floor itself passes
    write_exe(fake, "npm", "echo 10.9.0\n")
    write_exe(fake, "git", "echo git version 2.45.0\n")
    write_exe(fake, "aws", "echo aws-cli/2.17.0 Python/3.12.6 Linux/6.8 exe/x86_64\n")
    (root / ".env").write_text("AWS_PROFILE=ops\nexport AWS_REGION='us-east-2'\nHF_TOKEN=hf_secret\n")
    (root / ".venv/bin").mkdir(parents=True)
    write_exe(root / ".venv/bin", "python", "echo 3.12.9\n")
    code, out = _check(root, fake, tmp_path)
    assert code == 0, out
    for line in (
        f"PASS  uv {uv} ({fake / 'uv'})",
        f"PASS  node v{node}.0.0 ({node} or newer)",
        "PASS  npm 10.9.0",
        "PASS  git version 2.45.0",
        "PASS  aws aws-cli/2.17.0",
        "WARN  direnv: not found (optional)",
        "WARN  docker: not found (optional)",
        f"INFO  python{PINS['PIN_PYTHON_VERSION'].rsplit('.', 1)[0]} is not on the PATH: make bootstrap uses",
        "INFO  .env names AWS_PROFILE=ops, AWS_REGION=us-east-2 (",
        f"INFO  .venv: Python 3.12.9, not the pinned {PINS['PIN_PYTHON_VERSION']}",
    ):
        assert "\n" + line in "\n" + out, (line, out)
    assert "hf_secret" not in out and "HF_TOKEN" not in out
    # a Node.js under the installed CDK CLI's engines field fails too
    pkg = root / "node_modules/aws-cdk/package.json"
    pkg.parent.mkdir(parents=True)
    pkg.write_text(json.dumps({"version": PINS["PIN_CDK_CLI_VERSION"], "engines": {"node": f">= {int(node) + 4}.0.0"}}))
    code, out = _check(root, fake, tmp_path)
    assert code == 1 and f"\nFAIL  node v{node}.0.0: older than Node.js {int(node) + 4}\n" in out, out
    # a lower engines field does not lower the floor: jsii and the AWS SDK do not support the older Node.js
    pkg.write_text(json.dumps({"version": PINS["PIN_CDK_CLI_VERSION"], "engines": {"node": ">= 18.0.0"}}))
    write_exe(fake, "node", f"echo v{int(node) - 2}.1.0\n")
    code, out = _check(root, fake, tmp_path)
    assert code == 1 and f"\nFAIL  node v{int(node) - 2}.1.0: older than Node.js {node}\n" in out, out
    pkg.unlink()
    # uv fails only where pins/ has no archive for this platform
    write_exe(fake, "aws", "echo aws-cli/1.33.0 Python/3.9 Linux/6.8 botocore/1.34\n")
    (fake / "git").unlink()
    (fake / "uv").unlink()
    for tool in ("direnv", "docker"):
        write_exe(fake, tool, "exit 0\n")
    code, out = _check(root, fake, tmp_path)
    assert code == 1, out
    for line in (
        f"FAIL  node v{int(node) - 2}.1.0: older than Node.js {node}",
        "FAIL  aws: aws-cli/1.33.0 is not AWS CLI v2",
        "FAIL  git: not found",
        f"PASS  direnv (optional): {fake / 'direnv'}",
        f"{'INFO' if bs.uv_target(PINS)[0] else 'FAIL'}  uv {uv}: no uv on the PATH",
    ):
        assert "\n" + line in "\n" + out, (line, out)


def test_the_venv_python_is_the_pin_unless_python_forces_another():
    pin, floor = PINS["PIN_PYTHON_VERSION"], bs.python_floor()
    assert floor == (3, 12) and re.fullmatch(r"3\.\d+\.\d+", pin), pin  # an exact release that the pinned uv installs
    assert bs.pick_python(None, pin, floor) == bs.pick_python(pin, pin, floor) == (pin, "")
    version, warn = bs.pick_python("3.12", pin, floor)
    assert version == "3.12" and f"not the pinned {pin}" in warn
    assert bs.pick_python("3.12.1", pin, floor)[0] == "3.12.1"
    assert all(bs.pick_python(v, pin, floor)[0] is None for v in ("3.11", "3.12.1.1", "latest"))
    make = ["uv", "venv", "--managed-python", "--python", pin]
    assert bs.venv_command("uv", pin, False, False) == make + [".venv"]
    release = tuple(int(x) for x in pin.split("."))
    assert bs.venv_command("uv", pin, release, True) is None  # kept
    assert bs.venv_command("uv", pin, release[:2] + (release[2] + 1,), True) == make + ["--clear", ".venv"]  # patch
    assert bs.venv_command("uv", "3.12", (3, 12, 9), True) is None  # --python X.Y: any patch
    assert bs.venv_command("uv", pin, None, True) == make + ["--clear", ".venv"]  # does not start


def _uv_archive(target: str, runs: bool = True) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:  # the release layout: uv-<target>/uv and uvx
        for name in ("uv", "uvx"):
            body = f"echo '{name} {PINS['PIN_UV_VERSION']} (test)'" if runs else "exit 126"
            data = f"#!/bin/sh\n{body}\n".encode()
            info = tarfile.TarInfo(f"uv-{target}/{name}")
            info.size, info.mode = len(data), 0o755
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_install_checks_the_uv_sha256_then_runs_the_steps(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bs.platform, "system", lambda: "Linux")  # the archive of the runners' pin, on any host
    monkeypatch.setattr(bs.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(bs, "is_musl", lambda: False)
    target, pin = "x86_64-unknown-linux-gnu", "PIN_UV_SHA256"
    archive, urls, calls = _uv_archive(target), [], []
    fake, home = tmp_path / "bin", tmp_path / "home"
    fake.mkdir()
    for name, out in (("node", "v" + PINS["PIN_NODE_VERSION"]), ("npm", "10.9.0"), ("git", "git version 2.45.0")):
        write_exe(fake, name, f"echo {out}\n")
    # the operator's own uv: bootstrap never changes it
    (home / ".local/bin").mkdir(parents=True)
    theirs = write_exe(home / ".local/bin", "uv", "echo 'uv 0.0.1 (theirs)'\n", plain=True)
    monkeypatch.setenv("PATH", f"{fake}:{home / '.local/bin'}")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(bs, "ROOT", tmp_path)  # no node_modules/.bin/cdk there
    monkeypatch.setattr(bs, "VENV", tmp_path / ".venv")
    monkeypatch.setattr(bs, "venv_version", lambda: False)
    monkeypatch.setattr(bs, "hooks_path", lambda: "")
    monkeypatch.setattr(bs, "download", lambda url: urls.append(url) or archive)
    monkeypatch.setattr(bs, "run", lambda cmd, cwd=None: calls.append([str(c) for c in cmd]))
    tools = tmp_path / ".venv-tools"
    # the real pin is not this archive's sha256
    assert bs.install() == 1
    assert "sha256 mismatch" in capsys.readouterr().out and calls == [] and not tools.exists()
    # an archive at the pin that does not run here (a musl host that pins/ does not know)
    broken = _uv_archive(target, runs=False)
    monkeypatch.setattr(bs, "download", lambda url: broken)
    monkeypatch.setattr(bs, "read_pins", lambda: {**PINS, pin: hashlib.sha256(broken).hexdigest()})
    assert bs.install() == 1 and "does not run on this computer" in capsys.readouterr().out
    assert calls == [] and list(tools.iterdir()) == []
    # musl Linux is refused before any download
    monkeypatch.setattr(bs, "is_musl", lambda: True)
    assert bs.install() == 1 and "musl" in capsys.readouterr().out and calls == []
    monkeypatch.setattr(bs, "is_musl", lambda: False)
    monkeypatch.setattr(bs, "download", lambda url: urls.append(url) or archive)
    monkeypatch.setattr(bs, "read_pins", lambda: {**PINS, pin: hashlib.sha256(archive).hexdigest()})
    assert bs.install() == 0
    out = capsys.readouterr().out
    uv = str(tools / f"uv-{PINS['PIN_UV_VERSION']}/uv")
    release = f"https://github.com/astral-sh/uv/releases/download/{PINS['PIN_UV_VERSION']}"
    assert urls == [f"{release}/uv-{target}.tar.gz"] * 2
    assert sorted(p.name for p in tools.iterdir()) == [f"uv-{PINS['PIN_UV_VERSION']}"]
    assert sorted(p.name for p in Path(uv).parent.iterdir()) == ["uv", "uvx"]
    assert "0.0.1 (theirs)" in theirs.read_text() and list(theirs.parent.iterdir()) == [theirs]
    assert calls == [
        [uv, "venv", "--managed-python", "--python", PINS["PIN_PYTHON_VERSION"], ".venv"],
        [uv, "pip", "install", "--python", ".venv/bin/python", "-r", "requirements-dev.txt", "-e", "."],
        [
            "npm",
            "install",
            "--prefix",
            ".",
            "--no-save",
            "--no-package-lock",
            "--ignore-scripts",
            "--no-fund",
            "--no-audit",
            "aws-cdk@" + PINS["PIN_CDK_CLI_VERSION"],
        ],
        [".venv/bin/pre-commit", "install"],
    ]
    cli = repo.cli_name()
    # no direnv: the next step activates .venv without it
    assert ". .venv/bin/activate" in out and "direnv allow" not in out
    assert f"{cli} setup" in out and f"{cli} preflight" in out
    # uv at the pin: no download. core.hooksPath set: no pre-commit install
    calls.clear()
    monkeypatch.setattr(bs, "hooks_path", lambda: "/etc/git-hooks")
    write_exe(fake, "direnv", "exit 0\n")
    assert bs.install() == 0 and len(urls) == 2 and len(calls) == 3 and [".venv/bin/pre-commit", "install"] not in calls
    out = capsys.readouterr().out
    assert "direnv allow" in out
    assert "WARN  pre-commit install skipped: git's core.hooksPath is /etc/git-hooks" in out
    assert "pre-commit run --all-files" in out
    assert f"{cli} preflight" in out
    # without Node.js nothing starts
    (fake / "node").unlink()
    calls.clear()
    assert bs.install() == 1 and calls == [] and "FAIL  node: not found" in capsys.readouterr().out


def test_the_cdk_cli_at_the_pin_stays_whatever_it_prints_on_stderr(tmp_path, monkeypatch):
    version, calls = PINS["PIN_CDK_CLI_VERSION"], []
    monkeypatch.setattr(bs, "ROOT", tmp_path)
    monkeypatch.setattr(bs, "run", lambda cmd, cwd=None: calls.append(cmd))
    (tmp_path / "node_modules/.bin").mkdir(parents=True)
    write_exe(tmp_path / "node_modules/.bin", "cdk", f"echo 'NOTICES: a newer CLI' >&2\necho '{version} (build 0)'\n")
    bs.ensure_cdk(version)
    assert calls == []
    write_exe(tmp_path / "node_modules/.bin", "cdk", "echo '2.0.0 (build 0)'\n")
    bs.ensure_cdk(version)
    assert [c[-1] for c in calls] == [f"aws-cdk@{version}"]
