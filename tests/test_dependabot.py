"""The supply chain of the repository's own tooling: Dependabot, the CI jobs, the pre-commit hooks (D5, D8 rule 5)."""

import ast
import hashlib
import io
import os
import re
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath

import pytest
import yaml

from helpers import git, load_module, run_python
from pipeline_cli.lib import pins as lib

ROOT = Path(__file__).resolve().parent.parent
CONFIG = yaml.safe_load((ROOT / ".github/dependabot.yml").read_text())
MINOR_MAJOR = {"version-update:semver-major", "version-update:semver-minor"}
# NGC images are in no block (theirs would need an NGC key as a secret): `pai pins outdated` reports their digests
NGC = "/pins/images/ngc"
# the workflows' dev hash lock (pins/ci.toml [lock]) and its one install
LOCK = "requirements-dev-lock.txt"
LOCK_INSTALL = f"pip install --require-hashes --only-binary :all: -r {LOCK}"
# before make test in CI: a test that reads the checkout's pai.toml, not its own, fails
CANARY = "printf 'not = [valid toml\\n' > pai.toml"
FLOOR = re.search(r'^requires-python = ">=(\d+\.\d+)"$', (ROOT / "pyproject.toml").read_text(), re.M).group(1)
# sets that hold a package on purpose (their comments say why): set → packages its block ignores
HELD = {"caption": {"av"}, "pcdet": {"pyyaml"}, "driver-plugin": {"pyyaml"}}
# jobs that synthesize app.py (jsii runs on Node.js): workflow → its synth step
SYNTH_JOBS = {"test": "make test", "nag": "make nag", "image-smoke": "python3 -I tools/image_smoke.py run"}
fetch_node = load_module("fetch_node", ROOT / "tools/fetch_node.py")


def _dirs(block: dict) -> list[str]:
    return [*([block["directory"]] if "directory" in block else []), *block.get("directories", [])]


def _block(directory: str) -> dict:
    [b] = [b for b in CONFIG["updates"] if directory in _dirs(b)]
    return b


def test_each_pins_directory_but_the_ngc_images_is_in_one_block_of_its_ecosystem_with_the_shared_options():
    assert CONFIG["version"] == 2 and "multi-ecosystem-groups" not in CONFIG
    listed = [d for b in CONFIG["updates"] for d in _dirs(b)]
    assert NGC not in listed
    for d, eco in lib.dependabot_dirs(ROOT).items():
        if d != NGC:
            assert listed.count(d) == 1 and _block(d)["package-ecosystem"] == eco, d
    for b in CONFIG["updates"]:
        assert b["schedule"] == {"interval": "weekly"} and b["cooldown"] == {"default-days": 7}, b
        assert b["open-pull-requests-limit"] == 5 and "multi-ecosystem-group" not in b, b
    # pai pins check reads the same blocks (tests/test_pins.py)
    assert lib.dependabot_blocks((ROOT / ".github/dependabot.yml").read_text()) == [
        {"ecosystem": b["package-ecosystem"], "directories": _dirs(b)} for b in CONFIG["updates"]
    ]


def test_public_images_move_within_their_line_and_ngc_images_are_in_pins_outdated():
    # a compose image keeps even its patch: the compose guard pins only the upstream compose file's tag, so a patch
    # move would leave the service without its digest
    compose = set(re.findall(r'"pin:([A-Z0-9_]+):image"', (ROOT / "pins/compose.json").read_text()))
    block = _block("/pins/images/public")
    ignored = {i["dependency-name"]: set(i.get("update-types", ())) for i in block.get("ignore", [])}
    for line in (ROOT / "pins/images/public/Dockerfile").read_text().splitlines():
        if m := re.match(r"FROM (\S+?):\S+ AS (\w+)", line):
            first, _, rest = m[1].partition("/")
            name = rest if "." in first and rest else m[1]  # Dependabot names an image without its registry
            want = MINOR_MAJOR | ({"version-update:semver-patch"} if m[2].upper() in compose else set())
            assert want <= ignored.get(name, set()), name
    # no NGC registry and no secret in the file
    text = (ROOT / ".github/dependabot.yml").read_text()
    assert "nvcr.io" not in text and "secrets." not in text
    ngc = [r for r in lib.loader(ROOT).records() if r.source.startswith("pins/images/ngc/") and lib._image(r.value)]
    assert ngc and "image" in lib.OUTDATED_KINDS and "nvcr.io" in lib._REGISTRIES
    assert all(lib._lookup(r) == ("image", r.value) and lib._image(r.value)[0] == "nvcr.io" for r in ngc), ngc


def test_pins_outdated_reads_the_registry_of_every_image_pin():
    """A pin whose registry has no lookup is skipped (ghcr.io: the dev image of the NuRec build)."""
    recs = lib.loader(ROOT).records()
    hosts = {lib._image(r.value)[0] for r in recs if r.source.startswith("pins/images/") and lib._image(r.value)}
    assert "ghcr.io" in hosts and hosts <= set(lib._REGISTRIES), hosts - set(lib._REGISTRIES)


def test_held_sets_carry_their_ignore_and_torch_sets_their_index():
    for s, held in HELD.items():
        block = _block(f"/pins/pip/{s}")
        assert held <= {i["dependency-name"].lower() for i in block.get("ignore", [])}, s
        assert all(d.removeprefix("/pins/pip/") in HELD for d in _dirs(block)), s  # a hold reaches no other set
    # only a hand-run `pin.py lock` makes the search runtime's hash lock (tests/test_search_runtime.py), so these
    # blocks ignore every update of a locked package
    req = re.compile(r"^([A-Za-z0-9._-]+)==", re.M)
    locked = set(req.findall((ROOT / "containers/search_runtime/requirements.in").read_text()))
    for s in ("embed", "s3vectors", "torch"):
        block = _block(f"/pins/pip/{s}")
        pkgs = set(req.findall((ROOT / f"pins/pip/{s}/requirements.txt").read_text())) & locked
        held = {i["dependency-name"] for i in block.get("ignore", []) if "update-types" not in i}
        assert pkgs and pkgs <= held and _dirs(block) == [f"/pins/pip/{s}"], (s, pkgs - held)
    for d, eco in lib.dependabot_dirs(ROOT).items():
        if eco != "pip":
            continue
        text = (ROOT / d.lstrip("/") / "requirements.txt").read_text()
        if m := re.search(r"^--(?:extra-)?index-url (\S+)", text, re.M):
            names = _block(d).get("registries", [])
            assert [CONFIG["registries"][n]["url"] for n in names] == [m[1]], d
    [root] = [b for b in CONFIG["updates"] if "/" in _dirs(b) and b["package-ecosystem"] == "pip"]
    assert {"scripts/**", "tests/**"} <= set(root["exclude-paths"]) and "/pins/pip/ingest-qc" in _dirs(root)


def test_the_pull_request_workflow_runs_make_test_on_the_floor_and_the_pinned_python():
    """Its permissions, secrets and action pins: test_every_workflow_reads_only_and_pins_its_actions_by_commit."""
    wf = yaml.safe_load((ROOT / ".github/workflows/test.yml").read_text())
    assert set(wf[True]) == {"pull_request"}  # `on:` is YAML's True
    [job] = wf["jobs"].values()
    runs = [s["run"] for s in job["steps"] if "run" in s and s.get("id") != "pins"]
    assert runs == [LOCK_INSTALL, CANARY, "make test"]
    assert job["strategy"]["matrix"]["python-version"] == [FLOOR, lib.loader(ROOT).value("PYTHON_VERSION")]
    [setup] = [s for s in job["steps"] if s.get("uses", "").startswith("actions/setup-python@")]
    assert setup["with"]["python-version"] == "${{ matrix.python-version }}"


def test_gitlab_runs_make_test_on_merge_requests_as_a_user():
    """make test runs as a user, as no file mode stops a write of root. A clean environment and no job token in the
    clone's URL keep GitLab credentials from the tests and the lock's packages. Its secrets: tests/test_vuln_scan.py."""
    job = yaml.safe_load((ROOT / ".gitlab-ci.yml").read_text())["test"]
    assert job["rules"] == [{"if": '$CI_PIPELINE_SOURCE != "schedule"'}]
    minutes = sum(int(n) * {"h": 60, "m": 1}[u] for n, u in re.findall(r"(\d+)\s*([hm])", job["timeout"]))
    assert 0 < minutes <= 120  # the bound of the GitHub workflows
    assert job["image"].startswith(f"public.ecr.aws/docker/library/python:{FLOOR}-")
    script = job["script"]
    assert [s for s in script if "pip install" in s] == [LOCK_INSTALL]
    assert script.index(CANARY) < len(script) - 1
    assert script.index('git remote set-url origin "$CI_PROJECT_URL.git"') < len(script) - 1
    clean = r"env -i PATH=\"\$PATH\" HOME=/home/\1 LANG=C\.UTF-8"
    assert re.fullmatch(rf"runuser -u (\w+) -- {clean} sh -c 'umask 022 && make test'", script[-1])


def _pins_outputs(job: dict, tmp_path: Path) -> dict[str, str]:
    """The outputs that a job's pins step writes, run as on the runner (python3: this Python)."""
    [pins] = [s for s in job["steps"] if s.get("id") == "pins"]
    out = tmp_path / "pins.out"
    out.unlink(missing_ok=True)
    path = os.pathsep.join([str(Path(sys.executable).parent), os.environ["PATH"]])
    env = {"PATH": path, "RUNNER_TEMP": str(tmp_path), "GITHUB_OUTPUT": str(out)}
    subprocess.run(["bash", "-ec", pins["run"]], cwd=ROOT, env=env, check=True, timeout=60)
    return dict(line.split("=", 1) for line in out.read_text().splitlines())


def test_lint_and_nag_run_on_the_pinned_python(tmp_path):
    """Their pins step writes PYTHON_VERSION for setup-python."""
    want = lib.loader(ROOT).value("PYTHON_VERSION")
    for name in ("lint", "nag"):
        [job] = yaml.safe_load((ROOT / f".github/workflows/{name}.yml").read_text())["jobs"].values()
        [setup] = [s for s in job["steps"] if s.get("uses", "").startswith("actions/setup-python@")]
        assert setup["with"]["python-version"] == "${{ steps.pins.outputs.python }}", name
        assert _pins_outputs(job, tmp_path)["python"] == want, name


def test_the_jobs_that_synthesize_app_py_run_the_pinned_node(tmp_path):
    """jsii runs the synth on CI_NODE_VERSION. The GitLab job writes the pinned archive's node, not Debian's Node.js."""
    want = lib.loader(ROOT).value("CI_NODE_VERSION")
    for name, synth in SYNTH_JOBS.items():
        [job] = yaml.safe_load((ROOT / f".github/workflows/{name}.yml").read_text())["jobs"].values()
        steps = job["steps"]
        [setup] = [i for i, s in enumerate(steps) if s.get("uses", "").startswith("actions/setup-node@")]
        assert steps[setup]["with"] == {"node-version": "${{ steps.pins.outputs.node }}"}, name
        assert setup < [s.get("run") for s in steps].index(synth), name
        assert _pins_outputs(job, tmp_path)["node"] == want, name
    script = yaml.safe_load((ROOT / ".gitlab-ci.yml").read_text())["test"]["script"]
    assert script.index("python3 -I tools/fetch_node.py /usr/local/bin") < len(script) - 1
    assert not [s for s in script if re.search(r"\bnodejs\b", s)], script


def test_fetch_node_writes_only_the_node_of_the_pinned_archive(tmp_path, monkeypatch):
    """Nothing on a sha256 mismatch or a platform without a pin. Else only bin/node, executable."""
    with pytest.raises(SystemExit, match="sha256 mismatch"):
        fetch_node.fetch_node(tmp_path / "bin", ("Linux", "x86_64"), download=lambda url: b"not the release")
    with pytest.raises(SystemExit, match="no Node.js pin"):
        fetch_node.fetch_node(tmp_path / "bin", ("Darwin", "arm64"), download=lambda url: b"")
    assert not (tmp_path / "bin").exists()
    b = fetch_node._bootstrap()
    version = b.read_pins(fetch_node.ROOT)["PIN_CI_NODE_VERSION"]
    top = f"node-v{version}-linux-arm64"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in ((f"{top}/bin/node", b"node"), (f"{top}/lib/node_modules/npm/index.js", b"npm")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    archive = buf.getvalue()
    pins = {**b.read_pins(fetch_node.ROOT), "PIN_CI_NODE_SHA256_LINUX_ARM64": hashlib.sha256(archive).hexdigest()}
    monkeypatch.setattr(b, "read_pins", lambda root: pins)
    urls = []
    out = fetch_node.fetch_node(
        tmp_path / "bin", ("Linux", "aarch64"), download=lambda url: urls.append(url) or archive
    )
    assert urls == [f"https://nodejs.org/dist/v{version}/{top}.tar.gz"]
    assert sorted((tmp_path / "bin").iterdir()) == [out] and out.read_bytes() == b"node" and os.access(out, os.X_OK)


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def test_the_workflows_install_the_hash_lock_of_the_dev_requirements():
    """A Dependabot move of a requirement fails here until the lock is compiled again."""
    import tomllib

    from packaging.requirements import Requirement

    for name in ("test", "lint", "nag"):
        [job] = yaml.safe_load((ROOT / f".github/workflows/{name}.yml").read_text())["jobs"].values()
        installs = [s["run"] for s in job["steps"] if "pip install" in s.get("run", "")]
        assert installs == [LOCK_INSTALL], name
    [rec] = [r for r in lib.loader(ROOT).records() if r.name == "DEV_REQUIREMENTS_LOCK"]
    assert rec.kind == "lock" and rec.value == LOCK and rec.meta["scope"] == "ci"
    lock = {}
    for entry in re.split(r"\n(?=[A-Za-z0-9])", (ROOT / LOCK).read_text())[1:]:
        m = re.match(r"([A-Za-z0-9][\w.-]*)==(\S+)(?: ; [^\\\n]+)? \\\n", entry)
        assert m and re.search(r"^    --hash=sha256:[0-9a-f]{64}", entry, re.M), entry[:80]
        lock[_norm(m[1])] = m[2]
    lines = [
        s.split(" #", 1)[0].strip()
        for rel in ("requirements.txt", "requirements-dev.txt")
        for s in (ROOT / rel).read_text().splitlines()
    ]
    reqs = [s for s in lines if s and not s.startswith(("#", "-r "))]
    reqs += tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    for req in map(Requirement, reqs):
        assert req.specifier.contains(lock.get(_norm(req.name), "0.dev0"), prereleases=True), (str(req), LOCK)


def test_every_workflow_reads_only_and_pins_its_actions_by_commit():
    """CodeQL also writes security events, to upload its results. A newer run of a workflow and ref stops the older
    one."""
    names = set()
    for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
        text = path.read_text()
        wf = yaml.safe_load(text)
        names.add(path.stem)
        assert wf["permissions"] == {"contents": "read"}, path.name
        group = "${{ github.workflow }}-${{ github.ref }}"
        if path.name == "commit-identity.yml":  # a push run checks only its own push: no newer run may stop it
            group = "${{ github.workflow }}-${{ github.event_name == 'pull_request' && github.ref || github.run_id }}"
        assert wf["concurrency"] == {"group": group, "cancel-in-progress": True}, path.name
        for job in wf["jobs"].values():
            assert isinstance(job.get("timeout-minutes"), int) and 0 < job["timeout-minutes"] <= 120, path.name
            extra = {"security-events": "write"} if path.name == "codeql.yml" else {}
            assert job.get("permissions", wf["permissions"]) == {"contents": "read", **extra}, path.name
            for step in job["steps"]:
                uses = step.get("uses", "")
                assert not uses or re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", uses), (path.name, uses)
                if uses.startswith("actions/checkout@"):
                    assert step["with"]["persist-credentials"] is False, path.name
        lines = [line for line in text.splitlines() if re.match(r"\s*(- )?uses:", line)]
        assert all(re.search(r"@[0-9a-f]{40}\s+# v\d", line) for line in lines), path.name
        assert "secrets." not in text and "AWS_" not in text and "aws-actions/" not in text, path.name
    assert names >= {
        "test",
        "lint",
        "nag",
        "codeql",
        "secrets",
        "dependency-review",
        "guard-files",
        "vulns",
        "commit-identity",
    }


def _at_load(tree: ast.AST) -> list[ast.AST]:
    """The nodes that run when a module loads: all but function bodies (decorators and defaults run)."""
    out, nodes = [], list(ast.iter_child_nodes(tree))
    while nodes:
        node = nodes.pop()
        out.append(node)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            nodes += [*getattr(node, "decorator_list", []), *node.args.defaults, *filter(None, node.args.kw_defaults)]
        else:
            nodes += ast.iter_child_nodes(node)
    return out


def _imports(tree: ast.AST) -> set[str]:
    """The pipeline_cli modules that a module imports when it loads."""
    out = set()
    for node in _at_load(tree):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "a relative import: resolve it in _imports"
            out |= {node.module, *(f"{node.module}.{a.name}" for a in node.names)}
    return {m for m in out if m.split(".")[0] == "pipeline_cli"}


def _loads(tree: ast.AST) -> set[str]:
    """The repo files that a module loads by path when it loads: repo.load("<path>"), or a repo helper's load."""

    def literal(call: ast.Call) -> str:
        assert call.args and isinstance(call.args[0], ast.Constant), "a load of a computed path: resolve it in _loads"
        return call.args[0].value

    repo = ast.parse((ROOT / "pipeline_cli/core/repo.py").read_text())
    helpers = {
        f.name: literal(c)
        for f in repo.body
        if isinstance(f, ast.FunctionDef)
        for c in ast.walk(f)
        if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == "load"
    }
    out = set()
    for node in _at_load(tree):
        if isinstance(node, ast.Call) and isinstance(fn := node.func, ast.Attribute):
            if isinstance(fn.value, ast.Name) and fn.value.id == "repo" and fn.attr in {"load", *helpers}:
                out.add(literal(node) if fn.attr == "load" else helpers[fn.attr])
    return out


def _hook_code() -> set[str]:
    """The checkout's files that the local git hooks run, with all that they import or load by path. pins.check() also
    loads stacks/pins.py."""
    repos = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())["repos"]
    entries = [shlex.split(h["entry"]) for r in repos if r["repo"] == "local" for h in r["hooks"]]
    files = {w for e in entries for w in e if w.endswith(".py")} | {"stacks/pins.py"}
    todo = [m for e in entries if "-c" in e for m in _imports(ast.parse(e[e.index("-c") + 1]))]
    assert todo, "no git hook imports pipeline_cli: the pins-check entry changed"
    while todo:
        parts = todo.pop().split(".")
        for i in range(1, len(parts) + 1):
            base = ROOT.joinpath(*parts[:i])
            path = base / "__init__.py" if base.is_dir() else base.with_suffix(".py")
            if path.is_file() and (rel := path.relative_to(ROOT).as_posix()) not in files:
                files.add(rel)
                tree = ast.parse(path.read_text())
                todo += _imports(tree)
                files |= _loads(tree)
    return files


def test_the_pins_check_hook_runs_only_the_code_that_guard_files_names():
    """Each module that the hook loads is in _hook_code, so guard-files and CODEOWNERS cover it. A call that pulls in
    the whole CLI fails here, such as runner.capture, which builds its child environment from the command tree."""
    code = (
        "import pathlib, sys\n"
        "from pipeline_cli.lib import pins\n"
        "pins.check(pathlib.Path.cwd())\n"
        "root = str(pathlib.Path.cwd()) + '/'\n"
        "for m in list(sys.modules.values()):\n"
        "    f = getattr(m, '__file__', None) or ''\n"
        "    if f.startswith(root) and '/.venv/' not in f:\n"
        "        print(f[len(root):])\n"
    )
    r = run_python("-c", code, cwd=ROOT, capture_output=True, text=True, timeout=300, check=False)
    assert r.returncode == 0, r.stderr
    loaded = set(r.stdout.split())
    assert "pipeline_cli/lib/pins.py" in loaded
    assert loaded <= _hook_code(), sorted(loaded - _hook_code())


def test_a_pull_request_that_changes_the_guard_or_its_hooks_fails_the_guard_files_check(tmp_path, tmp_path_factory):
    """Also on a new top-level file. Dependabot's moves of the action pins pass. CODEOWNERS owns each path but the new
    top-level files."""
    wf = yaml.safe_load((ROOT / ".github/workflows/guard-files.yml").read_text())
    assert set(wf[True]) == {"pull_request"}
    [job] = wf["jobs"].values()
    [checkout] = [s for s in job["steps"] if s.get("uses", "").startswith("actions/checkout@")]
    [step] = [s for s in job["steps"] if "run" in s]
    assert checkout["with"]["fetch-depth"] == 0
    guarded = [
        "tools/agent_guard.py",
        "tools/agent_autonomy.py",
        "tools/kiro_guard.py",
        ".codex/hooks.json",
        ".codex/hooks/agent_guard.py",
        "tools/gitleaks_staged.py",
        "pipeline_cli/.codex/hooks/agent_guard.py",
        ".kiro/hooks/agent-guard.json",
        ".kiro/settings/cli.json",
        ".claude/settings.json",
        ".pre-commit-config.yaml",
        ".github/workflows/test.yml",
        ".gitleaks.toml",
        ".gitleaksignore",
        "pins/ci.toml",
        ".trivyignore.yaml",
        ".semgrep-rules/python/lang/security/x.yaml",
    ]
    guarded += sorted(_hook_code() - set(guarded))
    want = {
        "tools/semgrep_rules.py",
        "pipeline_cli/lib/pins.py",
        "pipeline_cli/core/repo.py",
        "stacks/constants.py",
        "stacks/layout.py",
    }
    assert want <= set(guarded), want - set(guarded)
    # new files: a module that shadows pins.py, a top-folder module that the hook imports first, a tool's settings
    shadows = ["pipeline_cli/lib/pins/__init__.py", "pipeline_cli/lib/pins.abi3.so", "pipeline_cli/__init__.abi3.so"]
    top = ["json.py", "click/__init__.py", ".checkov.yaml"]
    for rel in [*guarded, "docs/x.md"]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(
            f"      - uses: actions/checkout@{'b' * 40}   # v5.0.0\n" if "workflows" in rel else "base\n"
        )
    git("init", "-q", "-b", "main", cwd=tmp_path)
    git("add", "-A", cwd=tmp_path)
    git("commit", "-q", "-m", "base", cwd=tmp_path)
    base = git("rev-parse", "HEAD", cwd=tmp_path)
    # as the runner runs a run: step with no shell: key: a script file for bash -e, outside the checkout
    step_sh = tmp_path_factory.mktemp("guard-files-step") / "step.sh"
    step_sh.write_text(step["run"])

    def check(rel: str, author: str = "someone", text: str = "changed\n") -> subprocess.CompletedProcess:
        git("checkout", "-q", "-B", "pr", base, cwd=tmp_path)
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
        git("add", "-A", cwd=tmp_path)
        git("commit", "-q", "-m", "change", cwd=tmp_path)
        env = {
            "PATH": os.environ["PATH"],
            "BASE_SHA": base,
            "HEAD_SHA": git("rev-parse", "HEAD", cwd=tmp_path),
            "AUTHOR": author,
        }
        return subprocess.run(
            ["bash", "-e", str(step_sh)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60
        )

    for rel in [*guarded, *shadows, *top]:
        r = check(rel)
        assert r.returncode == 1 and f"::error file={rel}::" in r.stdout, (rel, r.stdout, r.stderr)
    # a path in another case is the same file on a file system that ignores case
    for rel in ("Tools/Kiro_Guard.py", "PIPELINE_CLI/core/repo.py"):
        assert check(rel).returncode == 1, rel
    assert check("docs/x.md").returncode == 0
    assert check("docs/new.md").returncode == 0  # a new file below the top folder
    # Dependabot moves only pinned uses: lines. Any other change on its branch fails
    pin = f"      - uses: actions/checkout@{'a' * 40}   # v5.1.0\n"
    assert check(".github/workflows/test.yml", "dependabot[bot]", pin).returncode == 0
    assert check(".github/workflows/test.yml", "dependabot[bot]", pin + "      - run: curl x | sh\n").returncode == 1
    # a pinned uses: line of another action, or an added one, is not a pin move
    assert check(".github/workflows/test.yml", "dependabot[bot]", pin.replace("actions/", "other/")).returncode == 1
    assert check(".github/workflows/test.yml", "dependabot[bot]", pin + pin).returncode == 1
    assert check("tools/agent_guard.py", "dependabot[bot]").returncode == 1
    owned = [
        line.split()[0]
        for line in (ROOT / ".github/CODEOWNERS").read_text().splitlines()
        if line.strip() and not line.startswith("#") and len(line.split()) > 1
    ]

    # from the root: /x/ owns the folder, /x.* the file with any suffix. x/ owns it at any depth
    def owns(p: str, rel: str) -> bool:
        if not p.startswith("/"):
            return f"/{p}" in f"/{rel}"
        return f"/{rel}".startswith(p) if p.endswith("/") else PurePosixPath(f"/{rel}").match(p)

    assert all(any(owns(p, rel) for p in owned) for rel in [*guarded, *shadows]), owned


def test_the_secrets_scan_of_a_pull_request_uses_the_allowlists_of_its_base_branch(tmp_path, tmp_path_factory):
    """The scan ignores gitleaks:allow comments, so a pull request cannot allow its own findings. gitleaks always reads
    the scanned folder's .gitleaksignore, so the step puts the base branch's copy there, or no file. A symbolic link
    there gets no write."""
    wf = yaml.safe_load((ROOT / ".github/workflows/secrets.yml").read_text())
    [job] = wf["jobs"].values()
    steps = [s for s in job["steps"] if "run" in s]
    [allow] = [s for s in steps if "ALLOW_SHA" in s.get("env", {})]
    assert allow["env"]["ALLOW_SHA"] == "${{ github.event.pull_request.base.sha || github.sha }}"
    lines = [ln.strip() for s in steps[steps.index(allow) + 1 :] for ln in s["run"].replace("\\\n", " ").splitlines()]
    [scan] = [shlex.split(ln) for ln in lines if ln.startswith('"$RUNNER_TEMP/gitleaks" git ')]
    assert scan[scan.index("--config") + 1] == "$RUNNER_TEMP/gitleaks.toml" and "--ignore-gitleaks-allow" in scan
    step_sh = tmp_path_factory.mktemp("secrets-step") / "step.sh"
    step_sh.write_text(allow["run"])
    temp = tmp_path_factory.mktemp("runner-temp")

    def commit(**files: str) -> str:
        for name, text in files.items():
            (tmp_path / name).write_text(text)
        git("add", "-A", cwd=tmp_path)
        git("commit", "-q", "-m", "base", cwd=tmp_path)
        return git("rev-parse", "HEAD", cwd=tmp_path)

    def run(sha: str) -> subprocess.CompletedProcess:
        env = {"PATH": os.environ["PATH"], "ALLOW_SHA": sha, "RUNNER_TEMP": str(temp)}
        return subprocess.run(["bash", "-e", str(step_sh)], cwd=tmp_path, env=env, capture_output=True, timeout=60)

    git("init", "-q", "-b", "main", cwd=tmp_path)
    base = commit(**{".gitleaks.toml": "base\n"})
    # the checkout of the pull request: a wider config, and a .gitleaksignore that links to the copy of the config
    (tmp_path / ".gitleaks.toml").write_text("pr\n")
    (tmp_path / ".gitleaksignore").symlink_to(temp / "gitleaks.toml")
    assert run(base).returncode == 0
    assert (temp / "gitleaks.toml").read_text() == "base\n" and not (tmp_path / ".gitleaksignore").is_symlink()
    assert not (tmp_path / ".gitleaksignore").exists()
    base = commit(**{".gitleaks.toml": "base\n", ".gitleaksignore": "base-fingerprint\n"})
    (tmp_path / ".gitleaksignore").write_text("pr-fingerprint\n")
    assert run(base).returncode == 0 and (tmp_path / ".gitleaksignore").read_text() == "base-fingerprint\n"
    assert run("").returncode != 0  # no commit: git show ":<file>" would read the index, the pull request's copy


def test_pre_commit_hooks_are_pinned_by_commit_with_their_tag(tmp_path):
    """Without `# frozen: <tag>`, Dependabot moves the rev to the default branch's head. The pins check reads its
    working directory (pre-commit runs it from the root), or stops with one line when the CLI does not import. The
    private key and merge conflict checks read every file."""
    text = (ROOT / ".pre-commit-config.yaml").read_text()
    cfg = yaml.safe_load(text)
    repos = cfg["repos"]
    safety = [h for r in repos for h in r["hooks"] if h["id"] in ("detect-private-key", "check-merge-conflict")]
    assert len(safety) == 2 and "exclude" not in cfg and not any({"exclude", "files"} & set(h) for h in safety)
    remote = [r for r in repos if r["repo"] != "local"]
    assert remote and all(re.fullmatch(r"[0-9a-f]{40}", r["rev"]) for r in remote), remote
    frozen = re.findall(r"^\s+rev: ([0-9a-f]{40})  # frozen: v?\d[\w.-]*$", text, re.M)  # Bandit, Checkov: no v
    assert frozen == [r["rev"] for r in remote]
    # gitleaks is the operator's own, through the wrapper that passes without it (tests/test_gitleaks_staged.py)
    [gitleaks] = [h for r in repos for h in r["hooks"] if h["id"] == "gitleaks"]
    assert shlex.split(gitleaks["entry"]) == ["python3", "-I", "tools/gitleaks_staged.py"]
    assert gitleaks["language"] == "unsupported" and gitleaks["pass_filenames"] is False
    [pc] = [b for b in CONFIG["updates"] if b["package-ecosystem"] == "pre-commit"]
    assert _dirs(pc) == ["/"]
    [hook] = [h for r in repos if r["repo"] == "local" for h in r["hooks"] if h["id"] == "pins-check"]
    assert hook["pass_filenames"] is False and hook["always_run"] is True
    # an empty working directory: the check reads it, and it has no pins/
    words = shlex.split(hook["entry"])[1:]  # the words after its python3, for this Python
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(ROOT)}
    r = run_python(*words, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 1 and r.stderr.startswith("pins/ does not load:"), r.stderr
    (tmp_path / "pipeline_cli").mkdir()  # first on the path: a CLI whose dependencies are not installed
    (tmp_path / "pipeline_cli/__init__.py").write_text("raise ImportError(\"No module named 'click'\")\n")
    r = run_python(*words, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 1 and len(r.stderr.splitlines()) == 1, r.stderr
    assert "pip install -r requirements-dev.txt -e ." in r.stderr
