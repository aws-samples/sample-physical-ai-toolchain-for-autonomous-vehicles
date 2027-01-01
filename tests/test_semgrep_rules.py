"""The pinned rules of the pre-commit Semgrep hook (tools/semgrep_rules.py): one commit pin, fetched when it moves."""

import re
import subprocess

import pytest
import yaml
from helpers import ROOT, load_module, source_tree_args

rules = load_module("semgrep_rules", ROOT / "tools/semgrep_rules.py")


def _hooks():
    cfg = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
    return [h for repo in cfg["repos"] for h in repo["hooks"]]


def test_the_rules_are_one_commit_pin_that_the_semgrep_hook_reads():
    commit, _ = rules.pin(ROOT)
    assert re.fullmatch(r"[0-9a-f]{40}", commit), "SEMGREP_RULES_REF is a full commit, not a tag or a branch"
    ids = [h["id"] for h in _hooks()]
    assert ids.index("semgrep-rules") < ids.index("semgrep"), "the fetch hook runs before the scan"
    args = next(h for h in _hooks() if h["id"] == "semgrep")["args"]
    configs = [args[i + 1] for i, a in enumerate(args) if a == "--config"]
    assert configs == [f"{rules.DIR}/{rules.SUBDIR}"], "Semgrep reads only the pinned folder, not the registry"


def test_the_fetched_rules_are_git_ignored():
    """The Semgrep Rules License is not an OSI licence: the fetched rules never go into the repository."""
    r = subprocess.run(
        ["git", *source_tree_args(), "check-ignore", "-q", f"{rules.DIR}/{rules.SUBDIR}/rule.yaml"], cwd=ROOT
    )
    assert r.returncode == 0, f"{rules.DIR}/ is not git-ignored"


def _root(tmp_path, commit="a" * 40):
    (tmp_path / "pins").mkdir()
    (tmp_path / "pins/ci.toml").write_text(
        f'[git]\nSEMGREP_RULES_REF = {{ value = "{commit}", repo = "https://example.invalid/r.git" }}\n'
    )
    return tmp_path


def _fake_git(calls, head):
    def git(*args, cwd):
        calls.append(args)
        if args[0] == "checkout":
            (cwd / rules.SUBDIR).mkdir(parents=True)
        return head if args[0] == "rev-parse" else ""

    return git


def test_a_checkout_at_the_pin_runs_no_git_and_a_moved_pin_fetches_that_commit(tmp_path):
    root, calls = _root(tmp_path), []
    assert rules.ensure(root, git=_fake_git(calls, "a" * 40)) == root / rules.DIR / rules.SUBDIR
    assert [c[-3:] for c in calls if c[0] == "fetch"] == [("--", "https://example.invalid/r.git", "a" * 40)]
    assert (root / rules.DIR / rules.MARKER).read_text().strip() == "a" * 40
    calls.clear()
    rules.ensure(root, git=_fake_git(calls, "a" * 40))
    assert [c[0] for c in calls] == ["ls-files"]  # offline: the marker names the pin
    (root / "pins/ci.toml").write_text((root / "pins/ci.toml").read_text().replace("a" * 40, "b" * 40))
    rules.ensure(root, git=_fake_git(calls, "b" * 40))
    assert calls and (root / rules.DIR / rules.MARKER).read_text().strip() == "b" * 40


def test_a_remote_that_answers_with_another_commit_is_refused(tmp_path):
    root = _root(tmp_path)
    with pytest.raises(RuntimeError, match="other than"):
        rules.ensure(root, git=_fake_git([], "c" * 40))
    assert not (root / rules.DIR).exists()


@pytest.mark.parametrize(
    ("commit", "repo"),
    [
        ("--upload-pack=touch x", "https://example.invalid/r.git"),
        ("main", "https://example.invalid/r.git"),
        ("a" * 40, "--upload-pack=touch x"),
        ("a" * 40, "ext::sh -c touch x"),
    ],
)
def test_a_pin_that_git_could_read_as_an_option_or_a_transport_is_refused(tmp_path, commit, repo):
    (tmp_path / "pins").mkdir()
    (tmp_path / "pins/ci.toml").write_text(f'[git]\nSEMGREP_RULES_REF = {{ value = "{commit}", repo = "{repo}" }}\n')
    calls = []
    with pytest.raises(RuntimeError, match="must be"):
        rules.ensure(tmp_path, git=_fake_git(calls, "a" * 40))
    assert calls == []


def test_a_tracked_rules_folder_is_refused(tmp_path):
    """A tracked .semgrep-rules/ marker that names the pin would take the place of the pinned rules."""
    root = _root(tmp_path)

    def git(*args, cwd):
        return f"{rules.DIR}/{rules.MARKER}" if args[0] == "ls-files" else ""

    with pytest.raises(RuntimeError, match="tracked"):
        rules.ensure(root, git=git)
