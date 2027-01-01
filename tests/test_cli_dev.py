"""`dev test` and the test files that `--changed` selects. Offline."""

import re

import pytest
from click.testing import CliRunner

from helpers import UI_LIB, git
from pipeline_cli import cli
from pipeline_cli.commands import dev
from pipeline_cli.core import repo
from pipeline_cli.core.errors import BadKey
from pipeline_cli.lib import changed_tests as ct


def test_dev_test_and_make_test_run_the_same_parallel_pytest(cli_calls):
    r = CliRunner().invoke(cli.root, ["dev", "test", "-k", "orchestration"])
    assert r.exit_code == 0, r.output
    [call] = cli_calls
    assert call["argv"][1:] == ["-m", "pytest", *dev.PARALLEL, "-k", "orchestration"]
    recipe = re.search(r"^test:\n\t(.+)$", (repo.ROOT / "Makefile").read_text(), re.M)[1]
    assert recipe == f"$(PYTHON) -m pytest {' '.join(dev.PARALLEL)} $(PYTEST_ARGS)"
    # --changed: one process for one test file, else at most one worker per file and the suite's most
    assert ct.parallel(1) == () and ct.workers(3) == 3 and ct.parallel(40) == dev.PARALLEL


def test_the_dev_commands_test_the_checkout_of_the_current_directory(tmp_path, monkeypatch):
    """A worktree is tested, not the `pip install -e .` checkout; any other directory falls back to that one."""
    tree = tmp_path / "tree"
    (tree / "pipeline_cli" / "commands").mkdir(parents=True)
    (tree / "pipeline_cli" / "commands" / "dev.py").write_text("")
    git("init", "-q", cwd=tree)
    monkeypatch.chdir(tree / "pipeline_cli")
    assert dev.checkout() == tree.resolve()
    monkeypatch.chdir(tmp_path)
    assert dev.checkout() == repo.ROOT


def _picked(*paths: str) -> set[str]:
    return set(ct.select(repo.ROOT, paths).tests)


def test_the_changed_paths_select_their_test_files():
    safety = set(ct.SAFETY)
    assert _picked() == set()
    assert {"tests/test_cli_core.py", *safety} <= _picked("tests/test_cli_core.py")
    assert len(_picked("tests/conftest.py")) == len(list((repo.ROOT / "tests").glob("test_*.py")))
    # a test file that names the stack's path, and the checks over every stack
    assert {"tests/test_desktop_auth.py", *ct.SYNTH} <= _picked("stacks/desktop_stack.py")
    # a changed test file, and the test files that import its fixtures
    assert {"tests/test_desktop_auth.py", "tests/test_desktop_app.py"} <= _picked("tests/test_desktop_session.py")
    # the UI's area: every UI test file, also those that do not name the file
    ui_tests = {f"tests/{p.name}" for p in (repo.ROOT / "tests").glob("test_pipeline_ui*.py")}
    assert {"tests/test_pipeline_ui.py", "tests/test_pipeline_ui_checks.py"} < ui_tests
    assert ui_tests <= _picked("pipeline_cli/ui/app.py") and ui_tests <= _picked("bin/pipeline-ui/app.css")
    # and the library that the UI tests read through their `ui` namespace
    assert ct.UI_LIB == tuple(f"pipeline_cli/{m.replace('.', '/')}.py" for m in UI_LIB)
    assert ui_tests <= _picked("pipeline_cli/lib/store.py") and ui_tests <= _picked("pipeline_cli/lib/reader.py")
    # no test file names this runner, but the checks that read the runner table run
    assert set(ct.SCRIPTS) <= _picked("scripts/run_rollout_judge.sh")
    # the module (from pipeline_cli.lib import pins), and the CLI checks without the synth checks
    picked = _picked("pipeline_cli/lib/pins.py")
    assert {"tests/test_cli_pins.py", *ct.CLI} <= picked and not picked & set(ct.SYNTH)
    picked = _picked("docs/writing-style.md")
    assert {"tests/test_diagram_stacks.py", *safety} <= picked and not picked & set(ct.SYNTH)
    # split so this file does not name it; its file name is not unique, so no test matches by name
    nobody = "notes/" + "requirements.txt"
    sel = ct.select(repo.ROOT, [nobody])
    assert set(sel.tests) == safety and sel.uncovered == [nobody]


def test_the_changed_paths_are_the_uncommitted_untracked_and_branch_files(tmp_path):
    git("init", "-q", "-b", "main", cwd=tmp_path)
    for rel, text in {"a.py": "a\n", "tests/test_x.py": 'GUARD = "gone.sh"\n', "scripts/gone.sh": "x\n"}.items():
        (tmp_path / rel).parent.mkdir(exist_ok=True)
        (tmp_path / rel).write_text(text)
    git("add", ".", cwd=tmp_path)
    git("commit", "-qm", "a", cwd=tmp_path)
    git("checkout", "-qb", "topic", cwd=tmp_path)
    (tmp_path / "b.py").write_text("b\n")
    git("add", "b.py", cwd=tmp_path)
    git("commit", "-qm", "b", cwd=tmp_path)
    (tmp_path / "a.py").write_text("a2\n")
    (tmp_path / "c.py").write_text("c\n")
    git("rm", "-q", "scripts/gone.sh", cwd=tmp_path)
    assert ct.changed_paths(tmp_path) == ["a.py", "c.py", "scripts/gone.sh"]
    assert ct.changed_paths(tmp_path, "main") == ["a.py", "b.py", "c.py", "scripts/gone.sh"]
    # a deleted file still selects the test that names its unique file name
    assert "tests/test_x.py" in ct.select(tmp_path, ["scripts/gone.sh"]).tests
    for bad in ("--output=x", "no-such-branch"):
        with pytest.raises(BadKey):
            ct.changed_paths(tmp_path, bad)


def test_dev_test_changed_runs_the_selection_or_nothing(cli_calls, monkeypatch):
    monkeypatch.setattr(ct, "changed_paths", lambda root, base=None: [])
    r = CliRunner().invoke(cli.root, ["dev", "test", "--changed"])
    assert r.exit_code == 0 and "no tests to run" in r.output and cli_calls == []
    monkeypatch.setattr(ct, "changed_paths", lambda root, base=None: ["tests/test_cli_core.py"])
    r = CliRunner().invoke(cli.root, ["dev", "test", "--changed", "-x"])
    assert r.exit_code == 0, r.output
    files = list(ct.select(repo.ROOT, ["tests/test_cli_core.py"]).tests)
    assert cli_calls[0]["argv"][1:] == ["-m", "pytest", *ct.parallel(len(files)), *files, "-x"]
