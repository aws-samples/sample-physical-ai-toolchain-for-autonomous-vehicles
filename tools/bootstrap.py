#!/usr/bin/env python3
"""The first set-up of a checkout, before the operator CLI exists: `make prerequisites` (check, read-only) and
`make bootstrap` (install). Outside the checkout, install writes only uv's managed Python and the uv and npm caches.

Standard library and Python 3.8 syntax only, so an old python3 can name what is missing (tests/test_bootstrap.py).
"""

import argparse
import glob
import hashlib
import io
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"
VENV_PYTHON = VENV / "bin" / "python"
UV_URL = "https://github.com/astral-sh/uv/releases/download/{version}/uv-{target}.tar.gz"
# The x86_64 Linux pin is the runners' (pins/pins.toml). The others are only for this script (pins/ci.toml)
UV_SHA256_TARGETS = {
    ("Linux", "x86_64"): ("x86_64-unknown-linux-gnu", "PIN_UV_SHA256"),
    ("Linux", "aarch64"): ("aarch64-unknown-linux-gnu", "PIN_UV_SHA256_AARCH64_UNKNOWN_LINUX_GNU"),
    ("Darwin", "x86_64"): ("x86_64-apple-darwin", "PIN_UV_SHA256_X86_64_APPLE_DARWIN"),
    ("Darwin", "aarch64"): ("aarch64-apple-darwin", "PIN_UV_SHA256_AARCH64_APPLE_DARWIN"),
}
MACHINES = {"arm64": "aarch64", "aarch64": "aarch64", "x86_64": "x86_64", "amd64": "x86_64"}
DOTENV_KEYS = ("AWS_PROFILE", "AWS_REGION", "AWS_DEFAULT_REGION", "REGION", "SRC_REGION")  # pipeline_cli/core/env.py
DRAWIO_APP = "/Applications/draw.io.app/Contents/MacOS/draw.io"
NODE_URL = "https://nodejs.org/en/download"
AWS_CLI_URL = "https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html"
UV_DOCS_URL = "https://docs.astral.sh/uv/getting-started/installation/"


class Failed(Exception):
    """A step of install that cannot go on."""


# --- the pins (pins/), the floor (pyproject.toml), the CLI's name -------------------------------------------------
def read_pins(root=ROOT):
    """PIN_<NAME> -> value of the `NAME = "value"` lines of pins/*.toml, plus PIN_CDK_CLI_VERSION. tomllib needs 3.11.
    stacks/pins.py reads the same values."""
    pins = {}
    for name in ("pins.toml", "ci.toml"):
        for line in (root / "pins" / name).read_text(encoding="utf-8").splitlines():
            m = re.match(r'([A-Z][A-Z0-9_]*)\s*=\s*"([^"]*)"\s*(?:#.*)?$', line)
            if m:
                pins["PIN_" + m.group(1)] = m.group(2)
    npm = json.loads((root / "pins/npm/package.json").read_text(encoding="utf-8"))
    pins["PIN_CDK_CLI_VERSION"] = npm["dependencies"]["aws-cdk"]
    return pins


def python_floor(root=ROOT):
    """(major, minor) of requires-python in pyproject.toml."""
    m = re.search(
        r'^requires-python\s*=\s*">=\s*(\d+)\.(\d+)', (root / "pyproject.toml").read_text(encoding="utf-8"), re.M
    )
    return (int(m.group(1)), int(m.group(2)))


def cli_name(root=ROOT):
    """The console script of pyproject.toml (the rule of pipeline_cli/core/repo.py cli_name, which needs 3.9)."""
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r"^\[project\.scripts\]\s*$(.*?)(?=^\[|\Z)", text, re.M | re.S)
    found = m and re.search(r"""^\s*["']?([A-Za-z0-9._-]+)["']?\s*=\s*["']pipeline_cli[.:]""", m.group(1), re.M)
    return found.group(1) if found else "python3 -m pipeline_cli"


# --- small helpers ------------------------------------------------------------------------------------------------
def words(cmd):
    """cmd as a non-empty argv list, never a shell line. Its program is a tool on the PATH or a path that this file
    builds."""
    if not isinstance(cmd, (list, tuple)) or not cmd:
        raise TypeError("not an argv list: %r" % (cmd,))
    return [str(c) for c in cmd]


def output(cmd, stderr=True):
    """The output of a short read-only command, or None if it is missing or fails.
    Version reads pass stderr=False: a notice on stderr must not hide the version."""
    cmd = words(cmd)
    try:
        # nosemgrep: dangerous-subprocess-use-audit - the set-up's read helper, argv checked by words()
        r = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT if stderr else subprocess.DEVNULL,
            universal_newlines=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def version_of(text):
    """The first X.Y[.Z] in text as a tuple of ints, or None."""
    m = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", text or "")
    return tuple(int(x) for x in m.groups() if x is not None) if m else None


def dotted(v):
    return ".".join(str(x) for x in v)


def same_python(have, version):
    """`have` (a tuple) is `version` to the precision that `version` gives."""
    want = version.split(".")
    return bool(have) and dotted(have[: len(want)]) == version


def uv_home(version):
    """The pinned uv's folder in the checkout (git-ignored), one per version."""
    return ROOT / ".venv-tools" / ("uv-" + version)


def is_musl():
    """A musl libc (Alpine): the pinned Linux archives are the glibc (gnu) builds."""
    return bool(glob.glob("/lib/ld-musl-*.so.1"))


def uv_target(pins):
    """(release target, sha256, "") of this platform's pinned uv archive, or (None, None, why there is none)."""
    key = (platform.system(), MACHINES.get(platform.machine().lower(), platform.machine()))
    if key not in UV_SHA256_TARGETS:
        return None, None, "pins/ has no uv archive for %s %s" % (platform.system(), platform.machine())
    if key[0] == "Linux" and is_musl():
        return None, None, "this Linux uses musl, and pins/ has the glibc (gnu) uv archives only"
    target, pin = UV_SHA256_TARGETS[key]
    return target, pins[pin], ""


def uv_version(path):
    m = re.search(r"^uv (\S+)", output([path, "--version"], stderr=False) or "", re.M)  # uv 0.11.29 (<commit> …)
    return m.group(1) if m else None


def find_uv(version):
    """The uv at `version`: the checkout's .venv-tools copy, else the PATH's, else None."""
    for path in (str(uv_home(version) / "uv"), shutil.which("uv")):
        if path and os.access(path, os.X_OK) and uv_version(path) == version:
            return path
    return None


def venv_version():
    """(major, minor, micro) of .venv's Python, None if it does not start, or False if there is no .venv/bin/python."""
    if not os.path.lexists(str(VENV_PYTHON)):
        return False
    return version_of(output([str(VENV_PYTHON), "-c", "import sys; print('%d.%d.%d' % sys.version_info[:3])"]))


# --- check --------------------------------------------------------------------------------------------------------
def check_python():
    return [("PASS", "python3 %s runs this check (%s)" % (dotted(sys.version_info[:3]), sys.executable), "")]


def check_pinned_python(pins):
    want = pins["PIN_PYTHON_VERSION"]
    minor = ".".join(want.split(".")[:2])
    if shutil.which("python" + minor):
        return []
    return [
        (
            "INFO",
            "python%s is not on the PATH: make bootstrap uses a uv-managed Python %s for .venv "
            "(PYTHON_VERSION, pins/ci.toml)" % (minor, want),
            "",
        )
    ]


def check_uv(pins):
    want = pins["PIN_UV_VERSION"]
    path = find_uv(want)
    if path:
        return [("PASS", "uv %s (%s)" % (want, path), "")]
    other = shutil.which("uv")
    have = "%s is uv %s" % (other, uv_version(other) or "?") if other else "no uv on the PATH"
    target, _sha, why = uv_target(pins)
    if target:
        return [
            (
                "INFO",
                "uv %s: %s; make bootstrap installs uv %s in %s (the release archive, its sha256 pinned)"
                % (want, have, want, uv_home(want).relative_to(ROOT)),
                "",
            )
        ]
    return [
        (
            "FAIL",
            "uv %s: %s, and %s" % (want, have, why),
            "install uv %s (%s), then run make bootstrap again; on Windows, use WSL2" % (want, UV_DOCS_URL),
        )
    ]


def node_floor(pins):
    """The oldest Node.js major: CDK_CLI_NODE_FLOOR, or the engines field of the installed pinned CDK CLI if higher."""
    floor = int(pins["PIN_CDK_CLI_NODE_FLOOR"])
    try:
        pkg = json.loads((ROOT / "node_modules/aws-cdk/package.json").read_text(encoding="utf-8"))
        m = re.search(r"\d+", pkg.get("engines", {}).get("node", ""))
        if pkg.get("version") == pins["PIN_CDK_CLI_VERSION"] and m:
            return max(floor, int(m.group(0)))
    except (OSError, ValueError, AttributeError):
        pass
    return floor


def check_node(pins):
    major = node_floor(pins)
    fix = "install Node.js %d or newer, an LTS release (%s): the CDK CLI runs on it" % (major, NODE_URL)
    out = output(["node", "--version"])
    v = version_of(out)
    if not v:
        return [("FAIL", "node: not found", fix)]
    if v[0] < major:
        return [("FAIL", "node %s: older than Node.js %d" % (out, major), fix)]
    return [("PASS", "node %s (%d or newer)" % (out, major), "")]


def check_npm():
    out = output(["npm", "--version"])
    if not version_of(out):
        return [("FAIL", "npm: not found", "npm comes with Node.js: install Node.js again (%s)" % NODE_URL)]
    return [("PASS", "npm %s" % out, "")]


def check_git():
    out = output(["git", "--version"])
    if not version_of(out):
        return [("FAIL", "git: not found", "install git (https://git-scm.com/downloads)")]
    return [("PASS", out, "")]


def check_aws():
    out = output(["aws", "--version"])  # aws-cli/2.x.y Python/… (no AWS call)
    fix = "install AWS CLI v2 (%s)" % AWS_CLI_URL
    if out is None:
        return [("FAIL", "aws: not found", fix)]
    word = out.split()[0] if out else ""
    if not word.startswith("aws-cli/2."):
        return [("FAIL", "aws: %s is not AWS CLI v2" % (word or "?"), fix)]
    return [("PASS", "aws %s" % word, "")]


def check_optional():
    app = DRAWIO_APP if os.access(DRAWIO_APP, os.X_OK) else None
    found = {
        "direnv": shutil.which("direnv"),
        "docker": shutil.which("docker"),
        "draw.io": shutil.which("drawio") or shutil.which("draw.io") or app,
    }
    why = {
        "direnv": "install direnv (https://direnv.net), then run `direnv allow` in the checkout: the shell then "
        "uses .venv in it (.envrc)",
        "docker": "install Docker only for the search runtime ([stages.search-runtime] enabled = true): cdk deploy "
        "builds its linux/arm64 image "
        "(docs/search-tools.md)",
        "draw.io": "install draw.io desktop (https://www.drawio.com) only to export docs/diagrams/architecture.drawio "
        "(docs/AGENTS.md)",
    }
    return [
        ("PASS", "%s (optional): %s" % (name, path), "")
        if path
        else ("WARN", "%s: not found (optional)" % name, why[name])
        for name, path in found.items()
    ]


def check_dotenv():
    path = ROOT / ".env"
    if not path.is_file():
        return []
    named = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\s*(?:export\s+)?([A-Z_]+)=(.*)$", line)
        if m and m.group(1) in DOTENV_KEYS:
            named.append("%s=%s" % (m.group(1), m.group(2).strip().strip("'\"")))
    what = ", ".join(named) if named else "no AWS profile or region"
    return [("INFO", ".env names %s (%s reads it; this check makes no AWS call)" % (what, cli_name()), "")]


def check_venv(pins):
    v = venv_version()
    if v is False:
        return []
    want, floor = pins["PIN_PYTHON_VERSION"], python_floor()
    if v is None:
        return [("WARN", ".venv: its Python does not start", "make bootstrap makes .venv again")]
    if same_python(v, want):
        return [("PASS", ".venv: Python %s" % dotted(v), "")]
    if v[:2] < floor:
        return [
            (
                "WARN",
                ".venv: Python %s is older than %s" % (dotted(v), dotted(floor)),
                "make bootstrap makes .venv again with Python %s" % want,
            )
        ]
    return [
        (
            "INFO",
            ".venv: Python %s, not the pinned %s; make bootstrap makes it again with %s "
            "(python3 tools/bootstrap.py install --python %s keeps it)" % (dotted(v), want, want, dotted(v)),
            "",
        )
    ]


def show(lines):
    for level, text, fix in lines:
        print("%-5s %s" % (level, text))
        if fix:
            print("      fix: %s" % fix)


def check():
    pins = read_pins()
    lines = (
        check_python()
        + check_pinned_python(pins)
        + check_uv(pins)
        + check_node(pins)
        + check_npm()
        + check_git()
        + check_aws()
        + check_optional()
        + check_dotenv()
        + check_venv(pins)
    )
    show(lines)
    if any(level == "FAIL" for level, _, _ in lines):
        print("A required tool is missing: install it (fix:), then run make prerequisites again.")
        return 1
    print("Every required tool passes. Next: make bootstrap")
    return 0


# --- install ------------------------------------------------------------------------------------------------------
def pick_python(forced, pin, floor):
    """(the Python version for .venv, a WARN text or ""), or (None, why) if `forced` is no X.Y[.Z] at the floor or
    newer."""
    if not forced:
        return pin, ""
    v = re.fullmatch(r"(\d+)\.(\d+)(?:\.\d+)?", forced)
    if not v or (int(v.group(1)), int(v.group(2))) < floor:
        return None, (
            "--python %s: give X.Y or X.Y.Z, %s or newer (requires-python of pyproject.toml)" % (forced, dotted(floor))
        )
    if forced == pin:
        return pin, ""
    return forced, (
        "Python %s is not the pinned %s (PYTHON_VERSION, pins/ci.toml): CI tests %s and %s"
        % (forced, pin, dotted(floor), pin)
    )


def venv_command(uv, version, have, exists):
    """The uv venv call for .venv at the uv-managed Python `version`, or None if .venv has it.
    An existing .venv needs --clear, which refuses a folder that is no virtual environment."""
    if same_python(have, version):
        return None
    return [uv, "venv", "--managed-python", "--python", version] + (["--clear"] if exists else []) + [".venv"]


def run(cmd, cwd=ROOT):
    cmd = words(cmd)
    print("+ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    # nosemgrep: dangerous-subprocess-use-audit - the set-up's step helper, argv checked by words()
    if subprocess.run(cmd, cwd=str(cwd)).returncode != 0:
        raise Failed("%s exited with an error" % " ".join(cmd[:3]))


class _HttpsOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith("https://"):
            raise urllib.error.URLError("refused a redirect to %s (https only)" % newurl)
        return urllib.request.HTTPRedirectHandler.redirect_request(self, req, fp, code, msg, headers, newurl)


def download(url):
    """The bytes at an https URL (redirects too: https only)."""
    if not url.startswith("https://"):
        raise Failed("refused %s (https only)" % url)
    try:
        with urllib.request.build_opener(_HttpsOnly).open(url, timeout=120) as r:  # noqa: S310 (https, checked)
            return r.read()
    except (urllib.error.URLError, OSError) as e:
        raise Failed("cannot download %s (%s)" % (url, getattr(e, "reason", e)))


def ensure_uv(pins):
    """Step 1: the path of uv at UV_VERSION, else the pinned archive installed in uv_home(). uv and uvx move in only
    after they run as that version. It never changes a uv outside the checkout."""
    want = pins["PIN_UV_VERSION"]
    path = find_uv(want)
    if path:
        print("OK    uv %s (%s)" % (want, path))
        return path
    target, sha, why = uv_target(pins)
    if not target:
        raise Failed("%s: install uv %s (%s), then run make bootstrap again" % (why, want, UV_DOCS_URL))
    url = UV_URL.format(version=want, target=target)
    print("+ download %s" % url, flush=True)
    data = download(url)
    got = hashlib.sha256(data).hexdigest()
    if got != sha:
        raise Failed("sha256 mismatch for %s: got %s, the pin is %s; nothing installed" % (url, got, sha))
    home = uv_home(want)
    home.parent.mkdir(parents=True, exist_ok=True)
    part = Path(tempfile.mkdtemp(prefix=home.name + ".part-", dir=str(home.parent)))
    try:
        try:
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
                for name in ("uv", "uvx"):  # only these two members, by their exact names
                    (part / name).write_bytes(tf.extractfile("uv-%s/%s" % (target, name)).read())
                    (part / name).chmod(0o755)
        except (tarfile.TarError, KeyError, AttributeError) as e:
            raise Failed("%s is not the uv archive that the pin names (%s); nothing installed" % (url, e))
        if uv_version(str(part / "uv")) != want:
            raise Failed(
                "the uv %s archive for %s does not run on this computer; nothing installed: install uv %s "
                "(%s), then run make bootstrap again" % (want, target, want, UV_DOCS_URL)
            )
        if home.exists():  # an earlier copy that does not run as the pin (find_uv did not take it)
            shutil.rmtree(str(home))
        os.replace(str(part), str(home))
    finally:
        shutil.rmtree(str(part), ignore_errors=True)
    print("OK    uv %s installed in %s" % (want, home.relative_to(ROOT)))
    return str(home / "uv")


def ensure_cdk(version):
    """Step 4: aws-cdk at the pin of pins/npm/package.json in the checkout's node_modules/."""
    cdk = ROOT / "node_modules" / ".bin" / "cdk"
    # `cdk --version`: 2.1145.0 (build …)
    m = re.search(r"^(\d+\.\d+\.\d+)\b", output([str(cdk), "--version"], stderr=False) or "", re.M)
    if m and m.group(1) == version:
        print("OK    CDK CLI %s (node_modules/.bin/cdk)" % version)
        return
    run(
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
            "aws-cdk@" + version,
        ]
    )


def hooks_path():
    """git's core.hooksPath of the checkout, or "": pre-commit install refuses to write a hook when it is set."""
    return output(["git", "-C", str(ROOT), "config", "--get", "core.hooksPath"]) or ""


def install(forced=None):
    pins = read_pins()
    version, note = pick_python(forced, pins["PIN_PYTHON_VERSION"], python_floor())
    if version is None:
        print("FAIL  " + note)
        return 2
    if note:
        print("WARN  " + note)
    missing = [line for line in check_git() + check_node(pins) + check_npm() if line[0] == "FAIL"]
    if missing:
        show(missing)
        print("make bootstrap changed nothing: install the tools above (fix:), then run it again.")
        return 1
    try:
        uv = ensure_uv(pins)
        cmd = venv_command(uv, version, venv_version(), os.path.lexists(str(VENV)))
        if cmd:
            run(cmd)
        else:
            print("OK    .venv has Python %s" % version)
        run([uv, "pip", "install", "--python", ".venv/bin/python", "-r", "requirements-dev.txt", "-e", "."])
        ensure_cdk(pins["PIN_CDK_CLI_VERSION"])
        old = [line for line in check_node(pins) if line[0] == "FAIL"]  # the installed CLI's own engines field
        if old:
            raise Failed("%s; %s" % (old[0][1], old[0][2]))
        hooks = hooks_path()
        if hooks:
            print(
                "WARN  pre-commit install skipped: git's core.hooksPath is %s, where pre-commit does not write its "
                "hook. Run `.venv/bin/pre-commit run --all-files` before each commit, or call it from the "
                "pre-commit hook in that folder (keep core.hooksPath: its hooks can be an organisation's checks)"
                % hooks
            )
        else:
            run([".venv/bin/pre-commit", "install"])
    except Failed as e:
        print("FAIL  %s" % e)
        return 1
    cli = cli_name()
    print(
        "\nDone: uv, .venv (Python %s, requirements-dev.txt, the CLI %s), the CDK CLI in node_modules/ and the "
        "pre-commit hook." % (version, cli)
    )
    activate = (
        "direnv allow             (or: . .venv/bin/activate)"
        if shutil.which("direnv")
        else ". .venv/bin/activate     (in each new shell; direnv, https://direnv.net, does it by itself)"
    )
    print("Next steps:\n  1. %s\n  2. %s setup\n  3. %s preflight" % (activate, cli, cli))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(
        description="The set-up before the operator CLI exists (make prerequisites / make bootstrap)."
    )
    sub = p.add_subparsers(dest="command")
    sub.add_parser("check", help="read-only: the tools and their fixes (make prerequisites)")
    inst = sub.add_parser("install", help="uv, .venv, the CLI, the CDK CLI and the git hook (make bootstrap)")
    inst.add_argument("--python", metavar="X.Y", help="the Python of .venv (default: PYTHON_VERSION of pins/ci.toml)")
    args = p.parse_args(argv)
    if os.name == "nt":
        print("FAIL  Windows: use WSL2, because the checkout needs symlinks and bash")
        return 1
    if args.command == "check":
        return check()
    if args.command == "install":
        return install(args.python)
    p.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
