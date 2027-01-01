"""Helpers shared by the offline tests."""

from __future__ import annotations

import atexit
import base64
import functools
import hashlib
import importlib.util
import ipaddress
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import cfn
from pipeline_cli.core import repo
from stacks import pins

ROOT = cfn.REPO_ROOT
CLI = repo.cli_name()  # the hints' command name (no test spells it)
RUN_GPU = ROOT / "bin/run-gpu.sh"
# conftest.py's empty settings, for an environment that a test builds from scratch. Without them a launcher reads the
# checkout's settings or a clip folder on huggingface.co
SETTINGS_ENV = {"PAI_CONFIG": os.devnull, "PAI_CDK_JSON": os.devnull, "DOTENV": os.devnull, "PAI_CLIP_CHECK": "0"}
JQ = shutil.which("jq")
needs_jq = pytest.mark.skipif(JQ is None, reason="needs jq on the PATH (scripts/desktop/ reads JSON with it)")


def link_jq(stubs: Path) -> None:
    """Link this computer's jq into the stubs folder, for a PATH of the stubs and /usr/bin:/bin."""
    if JQ:
        (stubs / "jq").symlink_to(JQ)


def cli_command(line: str, partial: bool = False) -> None:
    """Assert that a hint is a real command with its own options and no --yes.
    partial: a mention that may stop at a group or name a stage as <stage>."""
    import click
    from pipeline_cli.cli import root

    line = re.sub(r"^AWS_PROFILE=\S+ ", "", line)
    assert line.startswith(CLI + " "), line
    words = shlex.split(line[len(CLI) + 1 :])
    cmd = root
    while isinstance(cmd, click.Group) and words and not words[0].startswith("-"):
        name = words.pop(0)
        name = "nurec" if partial and name == "<stage>" and cmd.name == "launch" else name
        assert name in cmd.commands, line
        cmd = cmd.commands[name]
    assert partial or not isinstance(cmd, click.Group), line
    opts = {o for x in cmd.params if isinstance(x, click.Option) for o in (*x.opts, *x.secondary_opts)}
    flags = [w.split("=", 1)[0] for w in words if w.startswith("-")]
    assert set(flags) <= opts and "--yes" not in flags, line


def _python_argv(args, kwargs) -> list[str]:
    """[sys.executable, *args]: an absolute path (PATH never picks it), never a shell."""
    assert os.path.isabs(sys.executable) and not kwargs.get("shell"), (sys.executable, kwargs.get("shell"))
    return [sys.executable, *map(str, args)]


def run_python(*args, **kwargs) -> subprocess.CompletedProcess:
    """Run the suite's own interpreter with `args`: the one place where a test starts Python by path."""
    # A variable program on purpose: a script under test gets this Python and its packages, not PATH's python3
    # nosemgrep: dangerous-subprocess-use-audit - sys.executable, an absolute path (_python_argv), no shell
    return subprocess.run(_python_argv(args, kwargs), **kwargs)


def popen_python(*args, **kwargs) -> subprocess.Popen:
    """run_python for a child that a test talks to while it runs (a server, a pipe)."""
    # as in run_python
    # nosemgrep: dangerous-subprocess-use-audit - sys.executable, an absolute path (_python_argv), no shell
    return subprocess.Popen(_python_argv(args, kwargs), **kwargs)


# Outside every tmp_path, so that no test or script under test finds these files
_SCRIPTS: list[Path] = []


def bash_script(text: str) -> str:
    """A new script file with `text`, to run as ["bash", <file>, *values]. Values never go into a `bash -c` string."""
    if not _SCRIPTS:
        _SCRIPTS.append(Path(tempfile.mkdtemp(prefix="pai-test-scripts-")))
        atexit.register(shutil.rmtree, _SCRIPTS[0], True)
    fd, path = tempfile.mkstemp(prefix="script-", suffix=".sh", dir=_SCRIPTS[0])
    with os.fdopen(fd, "w") as f:
        f.write(text)
    return path


def run_bash(script: str, *args, **kwargs) -> subprocess.CompletedProcess:
    """Run `script` from a file (bash_script) with `args` as its "$@"."""
    return subprocess.run(["bash", bash_script(script), *map(str, args)], **kwargs)


# 0.0.0.0 (every interface), built at run time: the tests prove that no code binds it
UNSPECIFIED = str(ipaddress.IPv4Address(0))


def load_module(name: str, path: Path):
    """Import a source file under `name` (no sys.modules entry)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# The UI's modules (pipeline_cli/ui), lowest first: each imports only from the ones before it
UI_PY = (
    "common",
    "events",
    "results_words",
    "results_nurec",
    "results_data",
    "results_training",
    "results_cosmos",
    "results_alpasim",
    "results_flywheel",
    "results_agreement",
    "results_scenario",
    "results",
    "versions",
    "launches",
    "checks",
    "media",
    "app_common",
    "app_stations",
    "app_runs",
    "app_data",
    "app_launch",
    "app_flywheel",
    "app_desktop",
    "app_ops",
    "app_scenarios",
    "app",
    "server",
)
# The library under the UI, lowest first
UI_LIB = (
    "core.errors",
    "core.mask",
    "core.prefixes",
    "lib.store",
    "lib.sfn",
    "lib.runs",
    "lib.jobs",
    "lib.cache",
    "lib.desktop",
    "lib.reader",
)


class Modules:
    """Read-only attributes from the lowest module that has each name. Setting one raises, so a monkeypatch names the
    module whose global the code reads."""

    def __init__(self, *modules):
        object.__setattr__(self, "_modules", modules)

    def __getattr__(self, name):
        for m in self._modules:
            if name in vars(m):
                return vars(m)[name]
        raise AttributeError(name)

    def __setattr__(self, name, value=None):
        raise AttributeError(
            f"{name}: change it on the module whose code reads it (pipeline_cli.<ui|lib|core>.<module>)"
        )

    __delattr__ = __setattr__


def ui_namespace() -> Modules:
    """The UI's modules and their library as one read-only namespace (the tests' `ui`)."""
    return Modules(*(importlib.import_module(f"pipeline_cli.{m}") for m in (*UI_LIB, *(f"ui.{m}" for m in UI_PY))))


def ui_source() -> str:
    """The UI's Python source as one text, lowest module first."""
    paths = [
        *(f"pipeline_cli/{m.replace('.', '/')}.py" for m in UI_LIB),
        *(f"pipeline_cli/ui/{m}.py" for m in UI_PY),
        "pipeline_cli/ui/__init__.py",
    ]
    return "\n".join((ROOT / p).read_text() for p in paths)


def page_js(ui) -> str:
    """The page's JavaScript in UI_MODULES order, then app.js."""
    return "\n".join([*((ui.STATIC / "js" / n).read_text() for n in ui.UI_MODULES), (ui.STATIC / "app.js").read_text()])


def css_rules(text: str) -> dict:
    """The declarations of each app.css selector (a later rule wins). @media rules count as page rules."""
    out: dict = {}
    for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", re.sub(r"/\*.*?\*/", "", text, flags=re.S)):
        decls = dict(
            (k.strip(), v.strip()) for k, _, v in (d.partition(":") for d in body.split(";")) if k.strip() and v.strip()
        )
        for s in sel.split(","):
            out.setdefault(" ".join(s.split()), {}).update(decls)
    return out


# macOS endpoint protection checks each new executable at its first exec, which can outlast the scripts' waits. So a
# stub links to one launcher per shebang, run once per process. A bash stub's code is sourced, so $0 and "$@" stay the
# stub's. A copy of a stub finds no code (exit 127): a stub that a test reads, copies or sources is plain=True.
_LAUNCHERS: dict[str, Path] = {}
_CODE = '"${0%/*}/.stub/${0##*/}"'


def _launcher(shebang: str) -> Path:
    if shebang not in _LAUNCHERS:
        words = shebang[2:].split()
        if len(words) > 2 and words[0].endswith("/env") and words[1] == "-S":
            del words[1]  # env -S splits its one argument: these words are split already
        bash = words in (["/bin/bash"], ["/usr/bin/env", "bash"])
        run = f". {_CODE}" if bash else f'exec {shlex.join(words)} {_CODE} "$@"'
        d = Path(tempfile.mkdtemp(prefix="pai-stub-"))
        atexit.register(shutil.rmtree, d, True)
        path = d / "launcher"
        path.write_text(
            f'#!/bin/bash\n[ -f {_CODE} ] || {{ echo "test stub: no code in {_CODE[1:-1]}" >&2; exit 127; }}\n{run}\n'
        )
        path.chmod(0o555)  # a write through a stub's path fails, it never changes every stub
        # The slow first exec, here and not in a test's wait. The program is a path: the check runs only at an exec
        # of the file (bash <file> would not exec it)
        # nosemgrep: dangerous-subprocess-use-audit - the launcher that this function wrote, no argument, no shell
        subprocess.run([str(path)], capture_output=True)
        _LAUNCHERS[shebang] = path
    return _LAUNCHERS[shebang]


def stub_code(path: Path) -> Path:
    """The code file of the stub at `path`."""
    return path.parent / ".stub" / path.name


def write_exe(directory: Path, name: str, body: str, shebang: str = "#!/bin/bash\n", plain: bool = False) -> Path:
    """An executable stub of `shebang` and the dedented `body`: a launcher link, or a real file with plain."""
    path = directory / name
    path.unlink(missing_ok=True)
    if plain:
        path.write_text(shebang + textwrap.dedent(body))
        path.chmod(0o755)
        return path
    stub_code(path).parent.mkdir(exist_ok=True)
    stub_code(path).write_text(shebang + textwrap.dedent(body))
    path.symlink_to(_launcher(shebang.strip()))
    return path


# A launcher's PYTHON with no AWS: it fakes `run_catalog.py allocate` (logged to $HOME/allocate.log) and `clock`.
_CATALOG_PYTHON = r"""
import os, sys
a = sys.argv[1:]
if a[1:2] and a[1].endswith("run_catalog.py") and a[2:3] == ["allocate"]:
    with open(os.path.join(os.environ["HOME"], "allocate.log"), "a") as f:
        f.write(" ".join(a[3:]) + "\n")
    given = a[a.index("--run-id") + 1] if "--run-id" in a else os.environ.get("FAKE_RUN_ID")
    if given is None:
        os.execv(sys.executable, [sys.executable, *a[:2], "new"])
    print(given)
    sys.exit(0)
if a[1:2] and a[1].endswith("run_catalog.py") and a[2:3] == ["clock"]:
    print("PASS\tfake")
    sys.exit(0)
os.execv(sys.executable, [sys.executable, *a])
"""


def catalog_python(directory: Path) -> Path:
    """A fake PYTHON for the launchers' run register (_CATALOG_PYTHON)."""
    return write_exe(directory, "python", _CATALOG_PYTHON, shebang=f"#!{sys.executable}\n")


def claim_stub(scripts: Path) -> None:
    """A stand-in run_catalog.py for runner tests that are not about the status record. claim gives attempt 1
    (run_manifest.sh needs it), interrupt sees no stop (exit 4), and finish says "no catalogue" (exit 3), so run.json
    is copied."""
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / "run_catalog.py").write_text(
        textwrap.dedent("""\
            import sys
            cmd = sys.argv[1] if len(sys.argv) > 1 else ""
            if cmd == "claim":
                print(1)
                sys.exit(0)
            sys.exit(4 if cmd == "interrupt" else 3)
        """)
    )
    if not (scripts / "layout.py").exists():
        shutil.copy(ROOT / "stacks/layout.py", scripts / "layout.py")


def feature_flags_cdk_json(tmp_path: Path) -> str:
    """A cdk.json with only the `@` feature flags, for PAI_CDK_JSON: a bin/ script under test never reads a
    deployment's keys."""
    path = tmp_path / "cdk-flags.json"
    path.write_text(json.dumps({"app": "python3 app.py", "context": cfn.cdk_json_context()}))
    return str(path)


def fake_aws_env(tmp_path: Path, body: str) -> dict:
    """An environment with a fake bash `aws` first on PATH."""
    d = tmp_path / "bin"
    d.mkdir()
    write_exe(d, "aws", body)
    return {"PATH": f"{d}:{os.environ['PATH']}", "REGION": "us-east-2", "HOME": str(tmp_path), **SETTINGS_ENV}


# A fake aws CLI over $FAKE_S3/<bucket>/<key>, with the CLI's errors. $FAKE_LOG gets every call, and a call that
# names $FAKE_FAIL exits 1. --version is a v2 with conditional writes.
FAKE_AWS = r"""
import hashlib, json, os, pathlib, shutil, sys
root = pathlib.Path(os.environ["FAKE_S3"])
argv = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(" ".join(argv) + "\n")
if os.environ.get("FAKE_FAIL") and os.environ["FAKE_FAIL"] in " ".join(argv):
    sys.exit(1)
if argv == ["--version"]:
    print("aws-cli/2.30.0 Python/3.12.6 Linux/6.8 exe/x86_64.ubuntu.22")
    sys.exit(0)
args, opts, i = [], {}, 0
while i < len(argv):
    a = argv[i]
    if a in ("--quiet", "--only-show-errors"):
        i += 1; continue
    if a.startswith("--"):
        opts[a[2:]] = argv[i + 1]; i += 2; continue
    args.append(a); i += 1
def loc(u):
    b, _, k = u[5:].partition("/")
    return root / b / k
def etag(p):
    return '"%s"' % hashlib.md5(p.read_bytes()).hexdigest()
def fail(code, op, text="error"):
    print(f"An error occurred ({code}) when calling the {op} operation: {text}", file=sys.stderr)
    sys.exit(254)
if args[:2] == ["s3", "cp"] and args[2] == "-":
    d = loc(args[3])
    d.parent.mkdir(parents=True, exist_ok=True)
    d.write_bytes(sys.stdin.buffer.read())
elif args[:2] in (["s3", "cp"], ["s3", "mv"]):
    src, dst = args[2], args[3]
    s = loc(src) if src.startswith("s3://") else pathlib.Path(src)
    if not s.is_file():  # an S3 key that is not there: the CLI's 404 line
        if src.startswith("s3://"):
            k = src[5:].partition("/")[2]
            print(f'fatal error: An error occurred (404) when calling the HeadObject operation: Key "{k}" does not exist',
                  file=sys.stderr)
        sys.exit(1)
    if dst == "-":  # to stdout
        sys.stdout.buffer.write(s.read_bytes())
        sys.exit(0)
    d = loc(dst) if dst.startswith("s3://") else pathlib.Path(dst)
    d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(s, d)
    if args[1] == "mv":
        s.unlink()
elif args[:2] == ["s3", "sync"] and args[2].startswith("s3://"):  # a prefix down to a folder
    s = loc(args[2])
    if s.is_dir():
        shutil.copytree(s, args[3], dirs_exist_ok=True)
elif args[:2] == ["s3", "rm"]:
    loc(args[2]).unlink(missing_ok=True)
elif args[:2] == ["s3api", "get-object"]:
    p = root / opts["bucket"] / opts["key"]
    if not p.is_file():
        fail("NoSuchKey", "GetObject", "The specified key does not exist.")
    shutil.copyfile(p, args[2])
    print(json.dumps({"ETag": etag(p)}))
elif args[:2] == ["ec2", "describe-instances"]:   # the state of an instance is the text of $FAKE_S3/_ec2/<id>
    p = root / "_ec2" / opts["instance-ids"]
    if not p.is_file():
        fail("InvalidInstanceID.NotFound", "DescribeInstances", "The instance ID does not exist")
    print(json.dumps({"Reservations": [{"Instances": [{"State": {"Name": p.read_text().strip()}}]}]}))
elif args[:2] == ["s3api", "head-object"]:
    p = root / opts["bucket"] / opts["key"]
    if not p.is_file():
        print("An error occurred (404) when calling the HeadObject operation: Not Found", file=sys.stderr)
        sys.exit(254)
    print(json.dumps({"ETag": etag(p), "VersionId": "v-" + p.name, "ContentLength": p.stat().st_size,
                      "LastModified": "2026-10-16T00:00:00+00:00"}))
elif args[:2] == ["s3api", "list-objects-v2"]:
    b = root / opts["bucket"]
    keys = sorted(p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file()) if b.exists() else []
    keys = [k for k in keys if k.startswith(opts.get("prefix", ""))][: int(opts.get("max-items", 10 ** 9))]
    if opts.get("query") == "Contents[].Key" and opts.get("output") == "text":
        print("\t".join(keys) if keys else "None")
    else:
        print(json.dumps({"Contents": [{"Key": k, "ETag": etag(b / k), "Size": (b / k).stat().st_size,
                                        "LastModified": "2026-10-16T00:00:00+00:00"} for k in keys]} if keys else {}))
elif args[:2] == ["s3api", "put-object"]:
    p = root / opts["bucket"] / opts["key"]
    if (opts.get("if-none-match") == "*" and p.is_file()) or (
            "if-match" in opts and (not p.is_file() or etag(p) != opts["if-match"])):
        fail("PreconditionFailed", "PutObject", "At least one of the pre-conditions you specified did not hold")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(pathlib.Path(opts["body"]).read_bytes() if "body" in opts else b"")
    print(json.dumps({"ETag": etag(p)}))
elif args[:2] == ["s3", "ls"]:
    p = loc(args[2])
    if not p.is_dir():
        sys.exit(1)
    for c in sorted(p.iterdir()):
        print(f"{'PRE':>30} {c.name}/" if c.is_dir() else f"2026-10-16 00:00:00 {c.stat().st_size:>10} {c.name}")
else:
    sys.exit(2)
"""


def fake_aws_cli(tmp_path: Path) -> tuple[dict, Path, Path]:
    """FAKE_AWS first on PATH: (environment, S3 root, call log)."""
    bindir, s3, log = tmp_path / "fakebin", tmp_path / "s3", tmp_path / "aws.log"
    bindir.mkdir()
    s3.mkdir()
    log.write_text("")
    write_exe(bindir, "aws", FAKE_AWS, shebang=f"#!{sys.executable}\n")
    return {"PATH": f"{bindir}:/usr/bin:/bin", "FAKE_S3": str(s3), "FAKE_LOG": str(log), **SETTINGS_ENV}, s3, log


# The files that give a script's hints the CLI's name: a sandbox copies them
CLI_FILES = ("bin/lib/cli.sh", "pipeline_cli/core/repo.py", "pyproject.toml")
# stacks/config.py and what it loads by path: a sandbox that runs it copies them
CONFIG_FILES = ("stacks/config.py", "stacks/constants.py", "stacks/sfn_runner/stages.py", "stacks/layout.py")


def stage_sandbox(tmp_path: Path, aws_body: str, extra: tuple[str, ...] = ()) -> tuple[Path, dict]:
    """A sandbox of bin/pipeline-run.sh: a run-gpu.sh that prints its inputs, a fake aws (the data lake is lake-bucket
    unless the body answers datalake/bucket), and a PYTHON whose catalogue calls write no records and log to
    $HOME/catalog.log."""
    repo = tmp_path / "repo"
    for rel in (
        "bin/pipeline-run.sh",
        "bin/lib/contract.sh",
        "bin/lib/region.sh",
        "bin/lib/secrets.sh",
        "bin/lib/checklist.py",
        "bin/lib/cost-tags.sh",
        "bin/lib/alpagym.sh",
        "bin/lib/nurec_images.sh",
        "bin/lib/hf_clips.sh",
        "bin/lib/ncore_lidars.sh",
        "bin/lib/ncore_lidars.py",
        "bin/lib/launch.sh",
        *CLI_FILES,
        *CONFIG_FILES,
        "stacks/constants.py",
        "scripts/run_catalog.py",
        "scripts/alpasim_library.py",
        "scripts/flywheel",
        "scripts/ego_motion.py",
        "scripts/lineage/sources.py",
        "scripts/run_paths.sh",
        "scripts/run_alpagym.sh",  # bin/lib/alpagym.sh reads its default experiment
        "scripts/transfer_ncore/ncore_plan.py",  # the length term of a Transfer job's time limit (CLIPS_SECONDS)
        *extra,
    ):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        if (ROOT / rel).is_dir():  # an `extra` folder can hold a file of the list above
            shutil.copytree(ROOT / rel, repo / rel, dirs_exist_ok=True)
        else:
            shutil.copy(ROOT / rel, repo / rel)
    write_exe(
        repo / "bin",
        "run-gpu.sh",
        "for v in CLIPS CLIP_S3 CLIPS_PREFIX DRIVE PRESET CLIPS_BUCKET INPUT CLIP_ID; do "
        'echo "$v=${!v-<unset>}"; done\n',
    )
    if "datalake/bucket" not in aws_body:
        aws_body = 'case "$*" in *"ssm get-parameter"*datalake/bucket*) echo lake-bucket; exit 0 ;; esac\n' + aws_body
    env = fake_aws_env(tmp_path, aws_body)
    py = write_exe(
        tmp_path / "bin",
        "python",
        f'case "${{2:-}}" in *run_catalog.py) ;; *) exec "{sys.executable}" "$@" ;; esac\n'
        f'[ "${{3:-}}" = clock ] && {{ printf "PASS\\tfake\\n"; exit 0; }}\n'
        'case "${3:-}" in allocate|pipeline|pipeline-summary|cancel-unstarted) '
        'echo "${*:3}" >> "$HOME/catalog.log" ;; esac\n'
        f'[ "${{3:-}}" = allocate ] && exec "{sys.executable}" -I "$2" new\n'
        '[ "${3:-}" = pipeline-summary ] && { echo "{}"; exit 0; }\n'
        '[ "${3:-}" = cancel-unstarted ] && exit 0\n'
        f'[ "${{3:-}}" = pipeline ] && exec "{sys.executable}" "$@" --ids-only\n'
        f'exec "{sys.executable}" "$@"\n',
    )
    return repo, {**env, "PYTHON": str(py)}


def batch_launch_env(ab, run: dict, tmp_path: Path, monkeypatch, **args) -> dict:
    """The environment that alpasim_batch launch() gives run-gpu.sh for `run`, in a dry run with Popen stubbed."""
    seen: dict = {}

    class Popen:
        def __init__(self, cmd, env, **kw):
            seen.update(env)
            self.stdout = iter(())

        def wait(self):
            return 0

    monkeypatch.setattr(ab.subprocess, "Popen", Popen)
    ab.launch(run, SimpleNamespace(region=None, parallel=1, dry_run=True, **args), tmp_path, 1)
    return seen


def update_json(path: Path, **kv) -> dict:
    data = json.loads(path.read_text())
    data.update(kv)
    path.write_text(json.dumps(data))
    return data


# A fixed identity, and no system or global git config that can interfere
GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
}


def git(*args: str, cwd: Path) -> str:
    """Run git in `cwd` with GIT_ENV and unsigned commits, and return stdout."""
    return subprocess.run(
        ["git", "-c", "commit.gpgsign=false", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, **GIT_ENV},
    ).stdout.strip()


@functools.cache
def source_tree_args() -> tuple[str, ...]:
    """Git against this checkout, or an empty index that reads the source archive's own ignore rules."""
    if (ROOT / ".git").exists():
        return ()
    git_dir = tempfile.mkdtemp(prefix="pai-test-index-")
    atexit.register(shutil.rmtree, git_dir, True)
    subprocess.run(["git", "init", "--bare", "-q", git_dir], check=True)
    return ("-c", "core.excludesFile=/dev/null", f"--git-dir={git_dir}", f"--work-tree={ROOT}")


def _source_files(options: list[str], pattern: str | None) -> list[str]:
    pathspec = ["--", pattern] if pattern is not None else []
    result = subprocess.run(
        ["git", *source_tree_args(), "ls-files", "-z", *options, *pathspec], cwd=ROOT, check=True, capture_output=True
    )
    return [p for p in os.fsdecode(result.stdout).split("\0") if p]


def tracked_files(pattern: str | None = None) -> list[str]:
    """Paths from the index, or the files of a source archive that its ignore rules include."""
    options = [] if (ROOT / ".git").exists() else ["--others", "--exclude-standard"]
    return _source_files(options, pattern)


def checkout_files(folder: Path, recursive: bool = True) -> list[Path]:
    """The files Git tracks or would add under folder, including in a source archive."""
    paths = _source_files(["--cached", "--others", "--exclude-standard"], str(folder.relative_to(ROOT)))
    found = (ROOT / p for p in paths)
    return sorted({p for p in found if p.is_file() and (recursive or p.parent == folder)})


# --- AlpaSim driver plugin wheels (scripts/driver_plugin.py) ------------------------------------------------------
PLUGIN_DRIVER_YAML = """\
defaults:
  - my_driver_configs
  - _self_

log_level: ${wizard.log_level}
model:
  model_type: my_model
  checkpoint_path: /mnt/drivers/pai-weights/model.safetensors
  device: cuda
host: 0.0.0.0
port: ???
inference:
  use_cameras: [camera_front_wide_120fov]
  max_batch_size: 1
output_dir: /mnt/output/driver
"""
PLUGIN_CONFIGS_YAML = "# @package _global_\nruntime:\n  simulation_config:\n    n_sim_steps: 10\n"
PLUGIN_ENTRY_POINTS = (
    "[alpasim.models]\nmy_model = my_driver.model:MyModel\n\n[alpasim.configs]\nmy_driver = my_driver.configs\n"
)


def build_wheel(
    directory: Path,
    name: str = "my_driver-1.0.0-py3-none-any.whl",
    *,
    files: dict | None = None,
    entry_points: str | None = PLUGIN_ENTRY_POINTS,
    metadata: str | None = None,
    record_skip: tuple[str, ...] = (),
    record_override: dict | None = None,
    record_extra: str = "",
    symlink: str | None = None,
) -> Path:
    """A minimal AlpaSim driver plugin wheel, its RECORD correct unless record_* says otherwise. None in `files`
    removes a member."""
    dist, ver = name.split("-")[:2]
    info = f"{dist}-{ver}.dist-info"
    members = {
        "my_driver/__init__.py": "",
        "my_driver/model.py": "class MyModel:\n    pass\n",
        "my_driver/configs/__init__.py": "",
        "my_driver/configs/driver/my_driver.yaml": PLUGIN_DRIVER_YAML,
        "my_driver/configs/driver/my_driver_configs.yaml": PLUGIN_CONFIGS_YAML,
        f"{info}/METADATA": metadata
        if metadata is not None
        else f"Metadata-Version: 2.4\nName: {dist.replace('_', '-')}\nVersion: {ver}\nLicense-Expression: Apache-2.0\n",
        f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    if entry_points is not None:
        members[f"{info}/entry_points.txt"] = entry_points
    members.update(files or {})
    members = {k: v for k, v in members.items() if v is not None}
    rows = []
    for k, v in members.items():
        data = v.encode() if isinstance(v, str) else v
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        if k not in record_skip:
            rows.append(f"{k},{(record_override or {}).get(k, 'sha256=' + digest)},{len(data)}")
    rows.append(f"{info}/RECORD,,")
    if record_extra:  # a raw RECORD row for a file that is not in the wheel
        rows.append(f'"{record_extra}",sha256=AAAA,1')

    def member(arcname: str) -> zipfile.ZipInfo:
        # ZipInfo's fixed time, not the clock: a rebuilt wheel keeps its sha256
        zi = zipfile.ZipInfo(arcname)
        zi.external_attr = 0o600 << 16  # the file mode that writestr(<name>, …) gives
        return zi

    path = Path(directory) / name
    with zipfile.ZipFile(path, "w") as zf:
        for k, v in members.items():
            zf.writestr(member(k), v)
        zf.writestr(member(f"{info}/RECORD"), "\n".join(rows) + "\n")
        if symlink:
            zi = zipfile.ZipInfo(symlink)
            zi.external_attr = 0o120777 << 16
            zf.writestr(zi, "/etc/passwd")
    return path


# --- shell / source parsing -------------------------------------------------------------------------------------
def code_only(text: str) -> str:
    """`text` without its comment-only lines (comments may name what the code must not do)."""
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


def script_default(path: str | Path, var: str) -> str:
    """The default of a top-level `VAR="${VAR:-<default>}"` line in a repository file."""
    m = re.search(rf'^{var}="\$\{{{var}:-([^}}]+)\}}"', (ROOT / path).read_text(), re.M)
    assert m, f"{path}: {var} default not found"
    v = m.group(1)
    return pins_env()[v[1:]] if re.fullmatch(r"\$PIN_[A-Z0-9_]+", v) else v


def heredoc(text: str, var: str, tag: str) -> str:
    """Body of the `read -r -d '' <var> <<'<tag>'` heredoc in a shell script."""
    m = re.search(rf"^read -r -d '' {var} <<'{tag}'[^\n]*\n(.*?)\n{tag}\n", text, re.S | re.M)
    assert m, f"{var} heredoc not found"
    return m.group(1)


def run_gpu_types(job: str) -> list[str]:
    """Default TYPES of `job` in bin/run-gpu.sh."""
    m = re.search(rf'(?:if|elif) \[ "\$JOB" = {re.escape(job)} \]; then(.*?)\n(?:elif|else)', RUN_GPU.read_text(), re.S)
    assert m, f"bin/run-gpu.sh: no branch for {job}"
    t = re.search(r'TYPES="\$\{TYPES:-([^}]+)\}"', m.group(1))
    assert t, f"bin/run-gpu.sh: no TYPES default for {job}"
    return t.group(1).split()


# --- the desktop's dcv.conf (scripts/desktop/lib.sh desktop_dcv_conf) ---------------------------------------------
# dcv.conf before the setup (a key may be set already, as on a baked desktop AMI)
SAMPLE_DCV_CONF = """\
[license]
#license-file = ""

[log]
#level = "info"

[session-management]

[session-management/defaults]

[session-management/automatic-console-session]

[display]
#target-fps = 30

[connectivity]
#web-port=8443
#web-listen-endpoints = ['0.0.0.0:8443', '[::]:8443']
#enable-quic-frontend=true

[security]
#authentication="none"
#auth-token-verifier=""
authentication="none"
"""


def render_dcv_conf(tmp_path: Path, auth: str, times: int = 1, conf: str = SAMPLE_DCV_CONF) -> str:
    """dcv.conf after `times` runs of lib.sh desktop_dcv_conf on the same file."""
    f = tmp_path / f"dcv-{auth}.conf"
    f.write_text(conf)
    for _ in range(times):
        r = run_bash(
            '. "$1"; DCV_AUTH="$2" MAX_W=3840 MAX_H=2160 DCV_IDLE_TIMEOUT=120 desktop_dcv_conf "$3"',
            ROOT / "scripts/desktop/lib.sh",
            auth,
            f,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert r.returncode == 0, r.stderr
    return f.read_text()


def dcv_settings(text: str) -> dict[tuple[str, str], str]:
    """{(section, key): value} of the active (uncommented) dcv.conf lines. A key set twice fails."""
    out, section = {}, ""
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("[") and s.endswith("]"):
            section = s[1:-1]
            continue
        k, v = (x.strip() for x in s.split("=", 1))
        assert all(key != k for (_sec, key) in out), f"{k} is set twice:\n{text}"
        out[(section, k)] = v
    return out


def run_gpu_ud_block(job: str) -> str:
    """The user-data block of `job` in bin/run-gpu.sh."""
    m = re.search(
        rf'if \[ "\$JOB" = {re.escape(job)} \]; then\n  UD=\$\(mktemp\)(.*?)\nfi\n', RUN_GPU.read_text(), re.S
    )
    assert m, f"bin/run-gpu.sh: no user-data block for {job}"
    return m.group(1)


# --- synthetic NuRec scenes and maps (scripts/map_check.py, scripts/openscenario.py) ------------------------------
RIG_Z = 1.5  # rig height: xodr_road puts its lanes at it (lanes match in 3-D)


OWN_SCENE_UUID = "0a1b2c3d-0000-4000-8000-000000000001"  # nurec_scene's metadata.yaml uuid


def nurec_scene(
    path: Path,
    xs: list[float],
    *,
    extra: dict | None = None,
    twb=None,
    tracks: dict | None = None,
    rig: dict | None = None,
    scene_id: str = "own-scene-1",
    end_us: int = 20_000_000,
) -> Path:
    """A NuRec-shaped USDZ with 10 Hz rig poses along y = 0 at RIG_Z from time 0 (scripts/own_scene.sh starts the
    rollout 0.2 s in). `extra` adds members (None: a directory entry)."""
    traj = {
        "T_rig_world_timestamps_us": [i * 100_000 for i in range(len(xs))],
        "T_rig_worlds": [[[1, 0, 0, x], [0, 1, 0, 0], [0, 0, 1, RIG_Z], [0, 0, 0, 1]] for x in xs],
        **(rig or {}),
    }
    doc = {"rig_trajectories": [traj]}
    if twb is not None:
        doc["T_world_base"] = twb
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr(
            "metadata.yaml",
            f"scene_id: {scene_id}\nuuid: {OWN_SCENE_UUID}\ntime_range:\n  start: 0\n  end: {end_us}\n",
        )
        z.writestr("sequence_tracks.json", json.dumps(tracks or {}))
        z.writestr("rig_trajectories.json", json.dumps(doc))
        for name, data in (extra or {}).items():
            z.writestr(zipfile.ZipInfo(name) if data is None else name, data or b"")
    return path


def xodr_road(offset: float = 1.75, second: str = '<arc curvature="0.01"/>', header: str = "") -> str:
    """One road, 100 m <line> then 50 m `second`, with one 3.5 m lane at RIG_Z (centred at the default `offset`)."""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="6">{header}</header>
  <road id="1" length="150" junction="-1">
    <planView>
      <geometry s="0" x="0" y="0" hdg="0" length="100"><line/></geometry>
      <geometry s="100" x="100" y="0" hdg="0" length="50">{second}</geometry>
    </planView>
    <elevationProfile><elevation s="0" a="{RIG_Z}" b="0" c="0" d="0"/></elevationProfile>
    <lanes>
      <laneOffset s="0" a="{offset}" b="0" c="0" d="0"/>
      <laneSection s="0">
        <center><lane id="0" type="none"/></center>
        <right><lane id="-1" type="driving"><width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane></right>
      </laneSection>
    </lanes>
  </road>
</OpenDRIVE>
"""


ALPASIM_PIN = pins.value("ALPASIM_REF")  # the AlpaSim commit of the runners (pins/pins.toml)


def alpasim_clone() -> Path | None:
    """A local AlpaSim clone that has ALPASIM_PIN, or None. Nothing is fetched."""
    for c in filter(None, (os.environ.get("ALPASIM_CLONE"), "~/alpasim", "~/src/alpasim")):
        p = Path(c).expanduser()
        if (p / ".git").exists():
            has_pin = subprocess.run(
                ["git", "-C", str(p), "cat-file", "-e", f"{ALPASIM_PIN}^{{commit}}"], capture_output=True
            )
            if has_pin.returncode == 0:
                return p
    return None


def fake_hf_hub(ha, monkeypatch, token, payload=lambda url: 302, whoami=200, role="read"):
    """A fake Hub for scripts/hf_access.py. Returns the (url, first_byte) list of the calls."""
    seen = []

    def get(url, tok, first_byte=False):
        assert tok == token
        seen.append((url, first_byte))
        if url.endswith("/api/whoami-v2"):
            who = {"name": "pai-pipeline", "email": "ops@example.com", "auth": {"accessToken": {"role": role}}}
            return whoami, json.dumps(who).encode() if whoami == 200 else b""
        assert "/api/" not in url, url  # no listing: every entry names its payload
        return payload(url), b""

    monkeypatch.setattr(ha, "_get", get)
    return seen


def pins_env_text() -> str:
    """The pins.env text that the stacks upload."""
    return pins.env_file()


def write_pins_env(path: str | Path) -> Path:
    """Write pins.env for a runner test whose aws stub serves s3://…/pins.env from this file."""
    p = Path(path)
    p.write_text(pins_env_text())
    return p


def pins_env() -> dict[str, str]:
    """PIN_* as a runner sees them after `set -a; . pins.env`."""
    return pins.env()
