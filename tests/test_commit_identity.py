"""tools/commit_identity.py, the commit identity check (GitHub noreply addresses only), on a throwaway repository."""

import ast
import os
import shlex
import subprocess
import sys
import tomllib

import pytest
import yaml

from helpers import GIT_ENV, ROOT, git, load_module, run_python, write_exe

TOOL = ROOT / "tools/commit_identity.py"
ci = load_module("commit_identity", TOOL)
UP = ci.UPSTREAM
UPSTREAM_URL = "https://github.com/" + UP
GOOD = "1234567+octocat@users.noreply.github.com"
BAD = "someone@example.com"
ZEROS = "0" * 40


def _env(cwd, **env):
    """No global or system git config, no CI or GitHub Actions variable of the test run."""
    return {
        "PATH": os.environ["PATH"],
        "HOME": str(cwd),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        **env,
    }


def _run(cwd, *args, **env):
    """The tool as pre-commit and the workflow start it (python3 -I)."""
    return run_python("-I", TOOL, *args, cwd=cwd, env=_env(cwd, **env), capture_output=True, text=True, timeout=60)


def _quiet(r):
    return r.returncode, r.stdout


@pytest.fixture
def repo(tmp_path):
    path = tmp_path / "repo"
    path.mkdir()
    git("init", "-q", "-b", "main", cwd=path)
    return path


def _commit(repo, monkeypatch, message, email=GOOD):
    """A real commit by `email`. Returns its sha."""
    monkeypatch.setitem(GIT_ENV, "GIT_AUTHOR_EMAIL", email)
    monkeypatch.setitem(GIT_ENV, "GIT_COMMITTER_EMAIL", email)
    git("commit", "-q", "--allow-empty", "-m", message, cwd=repo)
    return git("rev-parse", "HEAD", cwd=repo)


def _tag(repo, monkeypatch, name, *target, tagger=GOOD):
    """A real unsigned annotated tag. Returns the sha of the tag object."""
    monkeypatch.setitem(GIT_ENV, "GIT_COMMITTER_EMAIL", tagger)  # git takes the tagger from the committer
    git("-c", "tag.gpgSign=false", "tag", "-a", "-m", name, name, *target, cwd=repo)
    return git("rev-parse", name, cwd=repo)


@pytest.mark.parametrize(
    "field,address,ok",
    [
        ("author", GOOD, True),
        ("author", "OctoCat@users.noreply.github.com", True),  # the older form, without the ID
        ("committer", "41898282+github-actions[bot]@users.noreply.github.com", True),
        ("committer", "noreply@github.com", True),  # a merge on the GitHub web page
        ("tagger", "noreply@github.com", True),
        ("tagger", BAD, False),
        ("author", "noreply@github.com", False),
        ("Co-authored-by", "noreply@github.com", False),
        ("committer", "Noreply@GitHub.com", False),
        ("author", "1234567+octocat@USERS.NOREPLY.GITHUB.COM", False),  # the domain as the patterns write it
        ("author", "dependabot[bot]@users.noreply.github.com", False),  # a bot needs its ID
        ("author", "1234567+octo_cat@users.noreply.github.com", False),
        ("author", "octocat@users.noreply.github.com.example.com", False),
        ("author", "", False),
        ("Co-authored-by", None, False),  # a trailer without an <address>
    ],
)
def test_the_rule_accepts_github_noreply_addresses_only(field, address, ok):
    assert ci.allowed(field, address) is ok


def test_a_message_file_counts_its_trailers_but_not_its_comments():
    text = (
        "Fix a thing\n\nA body line that names Co-authored-by: in prose.\n"
        f"co-authored-by: Ann <{GOOD}>\nCo-Authored-By: Bob <{BAD}>, Ann <{GOOD}>\nSigned-off-by: Carol\n"
        f"# Co-authored-by: Dan <{BAD}>\n# ------------------------ >8 ------------------------\n"
        f"Co-authored-by: Eve <{BAD}>\n"
    )
    assert ci.trailers(text, comments=True) == [
        ("Co-authored-by", GOOD),
        ("Co-authored-by", BAD),
        ("Co-authored-by", GOOD),
        ("Signed-off-by", None),
    ]


@pytest.mark.parametrize(
    "url,strict",
    [
        (UPSTREAM_URL, True),
        (UPSTREAM_URL + ".git", True),
        (UPSTREAM_URL + "/", True),
        (f"git@github.com:{UP}.git", True),
        (f"ssh://git@github.com/{UP}", True),
        (UPSTREAM_URL.upper(), True),
        ("https://github.com/someone/" + UP.split("/")[1], False),  # a fork
        (UPSTREAM_URL + "-copy", False),
        ("https://git.example.com/" + UP, False),
        (None, False),
    ],
)
def test_a_push_is_strict_only_to_the_upstream_repository(url, strict):
    assert ci.level("pre-push", None, url, "") == ("strict" if strict else "warn")


def test_the_setting_and_the_flags_set_the_level():
    assert ci.level("range", None, UPSTREAM_URL, "") == "warn"  # the URL counts for a push only
    assert ci.level("ident", None, None, "strict") == "strict"
    assert ci.level("message", None, None, "off") == "off"
    assert ci.level("pre-push", None, UPSTREAM_URL, "off") == "strict"  # off never turns strict off
    assert ci.level("range", "--strict", None, "off") == "strict"
    assert ci.level("pre-push", "--warn", UPSTREAM_URL, "strict") == "warn"
    assert ci.level("pre-push", "--warn", UPSTREAM_URL, "off") == "off"


def test_the_message_mode_warns_or_refuses_with_masked_addresses(repo, tmp_path):
    msg, clean = tmp_path / "MSG", tmp_path / "CLEAN"
    msg.write_text(f"Fix\n\nCo-authored-by: Bob <{BAD}>\nSigned-off-by: Carol\n")
    clean.write_text(f"Fix\n\nCo-authored-by: Ann <{GOOD}>\n# Co-authored-by: Bob <{BAD}>\n")
    assert _quiet(_run(repo, "message", clean)) == (0, "")
    r = _run(repo, "message", msg)
    assert r.returncode == 0 and "s***@example.com" in r.stdout and BAD not in r.stdout, r.stdout
    assert "Signed-off-by: no <address>" in r.stdout
    assert _run(repo, "--strict", "message", msg).returncode == 1
    git("config", "pai.identity", "strict", cwd=repo)
    assert _run(repo, "message", msg).returncode == 1
    assert _run(repo, "message", msg, "--warn").returncode == 0
    git("config", "pai.identity", "off", cwd=repo)
    assert _quiet(_run(repo, "message", msg)) == (0, "")
    assert _run(repo, "--strict", "message", msg).returncode == 1
    for args in [
        (),
        ("nope",),
        ("--strict", "--warn", "message", msg),
        ("message",),
        ("range",),
        ("ident", "x"),
        ("message", tmp_path / "missing"),
        ("tags",),
        ("tags", "--all"),
    ]:
        assert _run(repo, *args).returncode == 2, args


def test_under_github_actions_each_problem_is_a_workflow_command_and_the_summary_masks(repo, tmp_path):
    msg, summary = tmp_path / "MSG", tmp_path / "summary.md"
    msg.write_text(f"Fix\n\nCo-authored-by: Bob <{BAD}>\nSigned-off-by: Carol\n")
    r = _run(repo, "message", msg, GITHUB_ACTIONS="true", GITHUB_STEP_SUMMARY=str(summary))
    lines = r.stdout.splitlines()
    assert r.returncode == 0 and len([x for x in lines if x.startswith("::warning title=Commit identity::")]) == 2
    assert "s***@example.com" in summary.read_text() and BAD not in summary.read_text()
    r = _run(repo, "--strict", "message", msg, GITHUB_ACTIONS="true")
    assert r.returncode == 1 and len([x for x in r.stdout.splitlines() if x.startswith("::error ")]) == 2


def test_the_ident_mode_checks_the_commit_being_made_and_skips_ci(repo):
    def ident(email, *flags, **env):
        who = (
            {"GIT_AUTHOR_NAME": "a", "GIT_COMMITTER_NAME": "c", "GIT_AUTHOR_EMAIL": email, "GIT_COMMITTER_EMAIL": email}
            if email
            else {}
        )
        return _run(repo, *flags, "ident", **who, **env)

    r = ident(BAD)
    assert r.returncode == 0 and "the commit being made author: s***@example.com" in r.stdout, r.stdout
    assert "the commit being made committer" in r.stdout
    assert ident(BAD, "--strict").returncode == 1
    assert _quiet(ident(GOOD, "--strict")) == (0, "")
    assert _quiet(ident(BAD, "--strict", CI="true")) == (0, "")
    # git gives no identity: no address and user.useConfigOnly
    assert _quiet(
        ident(None, "--strict", GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="user.useConfigOnly", GIT_CONFIG_VALUE_0="true")
    ) == (0, "")


def test_the_range_mode_checks_every_commit_merge_commits_included(repo, monkeypatch):
    base = _commit(repo, monkeypatch, "base")
    git("checkout", "-q", "-b", "feature", cwd=repo)
    side = _commit(repo, monkeypatch, "side")
    git("checkout", "-q", "main", cwd=repo)
    _commit(repo, monkeypatch, "main", email=BAD)
    monkeypatch.setitem(GIT_ENV, "GIT_COMMITTER_EMAIL", GOOD)  # a merge with a bad author only
    git("merge", "-q", "--no-ff", "-m", "merge", "feature", cwd=repo)
    merge = git("rev-parse", "HEAD", cwd=repo)
    r = _run(repo, "--strict", "range", f"{base}..main")
    assert r.returncode == 1 and f"{merge[:7]} author" in r.stdout and f"{merge[:7]} committer" not in r.stdout
    assert side[:7] not in r.stdout and base[:7] not in r.stdout
    assert _run(repo, "--strict", "range", f"{base}..feature").returncode == 0
    # an unknown revision: a usage error when strict, a note when it warns
    assert _run(repo, "--strict", "range", "nope..main").returncode == 2
    assert _run(repo, "range", "nope..main").returncode == 0


def test_a_dependabot_commit_passes_with_its_sign_off_and_no_other_support_address(repo, monkeypatch):
    monkeypatch.setitem(GIT_ENV, "GIT_AUTHOR_EMAIL", "49699333+dependabot[bot]@users.noreply.github.com")
    monkeypatch.setitem(GIT_ENV, "GIT_COMMITTER_EMAIL", "noreply@github.com")
    git(
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "Bump example in /pins/pip/dev\n\nBumps example.\n\n---\n"
        "updated-dependencies:\n- dependency-name: example\n  dependency-type: direct:development\n...\n\n"
        "Signed-off-by: dependabot[bot] <support@github.com>\n",
        cwd=repo,
    )
    assert _quiet(_run(repo, "--strict", "range", "HEAD")) == (0, "")
    git("commit", "-q", "--allow-empty", "-m", "Fix\n\nSigned-off-by: Someone <support@github.com>", cwd=repo)
    r = _run(repo, "--strict", "range", "HEAD~1..HEAD")
    assert r.returncode == 1 and "Signed-off-by: s***@github.com" in r.stdout, r.stdout


def test_a_push_checks_only_the_commits_that_the_remote_does_not_have(repo, monkeypatch, tmp_path):
    old = _commit(repo, monkeypatch, "on the remote", email=BAD)
    git("update-ref", "refs/remotes/origin/main", old, cwd=repo)
    git("checkout", "-q", "-b", "feature", cwd=repo)
    _commit(repo, monkeypatch, "good")
    new = _commit(repo, monkeypatch, "bad", email=BAD)

    def push(url, name="origin", src=old, dst=new, **env):
        return _run(
            repo,
            "pre-push",
            PRE_COMMIT_REMOTE_NAME=name,
            PRE_COMMIT_REMOTE_URL=url,
            PRE_COMMIT_FROM_REF=src,
            PRE_COMMIT_TO_REF=dst,
            **env,
        )

    r = push(UPSTREAM_URL)  # a new branch: the from ref is the parent of its first commit
    assert r.returncode == 1 and f"{new[:7]} author" in r.stdout and old[:7] not in r.stdout, r.stdout
    assert "no remote-tracking branch" not in r.stdout
    r = push(UPSTREAM_URL, src=ZEROS)
    assert r.returncode == 1 and old[:7] not in r.stdout
    r = push(UPSTREAM_URL, name=UPSTREAM_URL)  # a push to a URL: the from ref counts
    assert r.returncode == 1 and old[:7] not in r.stdout
    # a new branch to a remote never fetched: pre-commit gives no refs, so the whole branch counts
    r = _run(
        repo,
        "pre-push",
        PRE_COMMIT_REMOTE_NAME=UPSTREAM_URL,
        PRE_COMMIT_REMOTE_URL=UPSTREAM_URL,
        PRE_COMMIT_LOCAL_BRANCH="refs/heads/feature",
    )
    assert r.returncode == 1 and f"{old[:7]} author" in r.stdout and "no remote-tracking branch" in r.stdout
    r = push("https://github.com/someone/fork.git")
    assert r.returncode == 0 and f"{new[:7]} author" in r.stdout
    # an SSH host alias of github.com (ssh -G resolves it) is the upstream too
    bindir = tmp_path / "bin"
    bindir.mkdir()
    write_exe(bindir, "ssh", '[ "$2" = github-work ] && echo "hostname github.com" || echo "hostname $2"\n', plain=True)
    path = f"{bindir}{os.pathsep}{os.environ['PATH']}"
    assert push(f"git@github-work:{UP}.git", PATH=path).returncode == 1
    assert push(f"ssh://git@github-work/{UP}", PATH=path).returncode == 1
    assert push(f"git@gitlab-work:{UP}.git", PATH=path).returncode == 0
    assert _quiet(push(UPSTREAM_URL, dst=ZEROS)) == (0, "")  # a branch deletion
    git("update-ref", "refs/remotes/origin/feature", new, cwd=repo)
    assert push(UPSTREAM_URL, src=new).returncode == 0  # nothing new


def test_the_tags_mode_checks_the_tagger_of_each_annotated_tag(repo, monkeypatch):
    _commit(repo, monkeypatch, "tagged")
    git("-c", "tag.gpgSign=false", "tag", "light", cwd=repo)  # a lightweight tag: no tagger
    _tag(repo, monkeypatch, "good")
    _tag(repo, monkeypatch, "bad", tagger=BAD)
    assert _quiet(_run(repo, "--strict", "tags", "light", "refs/tags/good")) == (0, "")
    r = _run(repo, "--strict", "tags", "good", "bad")
    assert r.returncode == 1 and "tag bad tagger: s***@example.com" in r.stdout and "tag good" not in r.stdout, r.stdout
    r = _run(repo, "tags", "bad")
    assert r.returncode == 0 and "tag bad tagger: s***@example.com" in r.stdout, r.stdout
    _tag(repo, monkeypatch, "outer", "bad")  # its push publishes the inner tag too
    r = _run(repo, "--strict", "tags", "outer")
    assert r.returncode == 1 and "tag bad tagger" in r.stdout and "tag outer" not in r.stdout, r.stdout
    assert _run(repo, "--strict", "tags", "nope").returncode == 2


def test_a_push_of_an_annotated_tag_checks_its_tagger_too(repo, monkeypatch):
    old = _commit(repo, monkeypatch, "on the remote")
    git("update-ref", "refs/remotes/origin/main", old, cwd=repo)
    new = _commit(repo, monkeypatch, "tagged")
    # pre-commit gives a tag push the tag object as the to ref
    env = {
        "PRE_COMMIT_REMOTE_NAME": "origin",
        "PRE_COMMIT_FROM_REF": old,
        "PRE_COMMIT_TO_REF": _tag(repo, monkeypatch, "v1", tagger=BAD),
    }
    r = _run(repo, "pre-push", PRE_COMMIT_REMOTE_URL=UPSTREAM_URL, **env)
    assert r.returncode == 1 and "tag v1 tagger: s***@example.com" in r.stdout and new[:7] not in r.stdout, r.stdout
    r = _run(repo, "pre-push", PRE_COMMIT_REMOTE_URL="https://github.com/someone/fork.git", **env)
    assert r.returncode == 0 and "tag v1 tagger" in r.stdout, r.stdout
    env["PRE_COMMIT_TO_REF"] = _tag(repo, monkeypatch, "v2")
    assert _quiet(_run(repo, "pre-push", PRE_COMMIT_REMOTE_URL=UPSTREAM_URL, **env)) == (0, "")


def test_the_pre_commit_hooks_run_each_mode_at_its_stage(tmp_path):
    cfg = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
    assert cfg["default_install_hook_types"] == ["pre-commit", "commit-msg", "pre-push"]
    assert cfg["default_stages"] == ["pre-commit"]
    hooks = {h["id"]: h for r in cfg["repos"] for h in r["hooks"]}
    want = {
        "commit-identity": ("pre-commit", "ident"),
        "commit-identity-message": ("commit-msg", "message"),
        "commit-identity-push": ("pre-push", "pre-push"),
    }
    msg = tmp_path / "MSG"
    msg.write_text("Fix\n")
    for hid, (stage, mode) in want.items():
        h = hooks.pop(hid)
        words = shlex.split(h["entry"])
        assert words == ["python3", "-I", "tools/commit_identity.py", mode] and h["stages"] == [stage], h
        assert h["always_run"] is True and h.get("pass_filenames", True) is (mode == "message"), h
        # as pre-commit runs it from the repository root
        r = run_python(
            *words[1:],
            *([msg] if mode == "message" else []),
            cwd=ROOT,
            capture_output=True,
            text=True,
            env=_env(tmp_path, CI="true", PRE_COMMIT_TO_REF=ZEROS),
            timeout=60,
        )
        assert _quiet(r) == (0, ""), (hid, r.stdout, r.stderr)
    # every other hook runs at pre-commit only. These three pre-commit-hooks name pre-push in their own manifest
    assert all(h.get("stages", ["pre-commit"]) == ["pre-commit"] for h in hooks.values())
    assert all("stages" in hooks[h] for h in ("trailing-whitespace", "end-of-file-fixer", "check-added-large-files"))


def test_the_workflow_checks_the_new_commits_and_is_strict_for_the_upstream_branches_only(repo, monkeypatch, tmp_path):
    """The run step of commit-identity.yml as the runner runs it (bash -e, the event values in the environment)."""
    wf = yaml.safe_load((ROOT / ".github/workflows/commit-identity.yml").read_text())
    [job] = wf["jobs"].values()
    [step] = [s for s in job["steps"] if "run" in s]
    assert step["env"]["UPSTREAM"] == UP
    step_sh = tmp_path / "step.sh"
    step_sh.write_text(step["run"])
    (repo / "tools").mkdir()
    (repo / "tools/commit_identity.py").write_text(TOOL.read_text())
    bindir = tmp_path / "bin"
    bindir.mkdir()
    write_exe(bindir, "python3", f'exec "{sys.executable}" "$@"\n', plain=True)
    old = _commit(repo, monkeypatch, "on main", email=BAD)
    new = _commit(repo, monkeypatch, "pushed", email=BAD)
    git("update-ref", "refs/remotes/origin/main", old, cwd=repo)
    git("update-ref", "refs/remotes/origin/feature", new, cwd=repo)  # the clone of a push has the pushed head

    def step_run(**event):
        env = _env(tmp_path, PATH=f"{bindir}{os.pathsep}{os.environ['PATH']}", **{k: "" for k in step["env"]})
        env.update(
            {
                "UPSTREAM": step["env"]["UPSTREAM"],
                "EVENT": "push",
                "REPOSITORY": UP,
                "BEFORE": old,
                "AFTER": new,
                "DEFAULT_BRANCH": "main",
                "REF_NAME": "feature",
                **event,
            }
        )
        return subprocess.run(
            ["bash", "-e", str(step_sh)], cwd=repo, env=env, capture_output=True, text=True, timeout=60
        )

    def run(**event):
        r = step_run(**event)
        assert f"{new[:7]} author" in r.stdout and f"{old[:7]} author" not in r.stdout, (event, r.stdout, r.stderr)
        return r.returncode

    assert run() == 1
    assert run(BEFORE=ZEROS) == 1  # a new branch
    # a force push of the default branch: the old head is in no ref, origin/<default> is the new head
    assert run(BEFORE="1" * 40, DEFAULT_BRANCH="feature") == 1
    assert run(REPOSITORY="someone/fork") == 0
    pull = {"EVENT": "pull_request", "BEFORE": "", "AFTER": "", "BASE_SHA": old, "HEAD_SHA": new}
    assert run(**pull, HEAD_REPOSITORY=UP) == 1
    assert run(**pull, HEAD_REPOSITORY="someone/fork") == 0
    # a tag push: the tagger, then the tagged commits that the default branch does not have
    git("update-ref", "refs/remotes/origin/main", new, cwd=repo)
    _commit(repo, monkeypatch, "tagged")
    tag = {"REF_TYPE": "tag", "REF_NAME": "v1", "BEFORE": ZEROS, "AFTER": _tag(repo, monkeypatch, "v1", tagger=BAD)}
    r = step_run(**tag)  # the tagged commit is clean: the tagger alone fails the step, after both checks
    assert r.returncode == 1 and "tag v1 tagger" in r.stdout and "Checks the commits origin/main.." in r.stdout, r
    assert step_run(**tag, REPOSITORY="someone/fork").returncode == 0
    bad = _commit(repo, monkeypatch, "tagged too", email=BAD)
    r = step_run(**{**tag, "REF_NAME": "v2", "AFTER": _tag(repo, monkeypatch, "v2")})
    assert r.returncode == 1 and f"{bad[:7]} author" in r.stdout and "tagger" not in r.stdout, r.stdout


def test_the_upstream_is_the_repository_of_pyproject_and_the_tool_needs_python_3_8_only():
    urls = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["urls"]
    assert urls["Repository"] == UPSTREAM_URL and ci.is_upstream(urls["Repository"])
    tree = ast.parse(TOOL.read_text(), feature_version=(3, 8))
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert imported <= set(sys.stdlib_module_names), imported
