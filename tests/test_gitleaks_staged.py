"""The gitleaks hook of .pre-commit-config.yaml: a missing gitleaks never stops a commit. Offline."""

from helpers import ROOT, run_python, write_exe

TOOL = ROOT / "tools/gitleaks_staged.py"


def _run(path, cwd, **env):
    return run_python("-I", TOOL, cwd=cwd, env={"PATH": str(path), **env}, capture_output=True, text=True, timeout=60)


def test_without_gitleaks_it_prints_one_note_and_passes(tmp_path):
    r = _run(tmp_path / "empty", tmp_path)
    assert r.returncode == 0 and r.stdout.startswith("gitleaks is not installed"), (r.stdout, r.stderr)
    assert len(r.stdout.splitlines()) == 1 and r.stderr == ""


def test_with_gitleaks_it_runs_the_staged_scan_and_passes_its_exit_code(tmp_path):
    fake = tmp_path / "bin"
    fake.mkdir()
    write_exe(fake, "gitleaks", 'printf "%s\\n" "$@" > "$ARGV_OUT"\nexit "$CODE"\n', shebang="#!/bin/sh\n", plain=True)
    argv = tmp_path / "argv"
    for code in (0, 1):  # no leak, a leak
        r = _run(fake, tmp_path, ARGV_OUT=str(argv), CODE=str(code))
        assert r.returncode == code, (code, r.stdout, r.stderr)
        assert (
            argv.read_text().split() == "git --pre-commit --redact --staged --verbose --config .gitleaks.toml".split()
        )
