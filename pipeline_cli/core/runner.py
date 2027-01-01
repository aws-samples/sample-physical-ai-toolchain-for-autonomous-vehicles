"""The one module that starts processes (D5): argv lists only, shell=False, cwd = the repo root.
The child's env drops the option keys, so an exported CONFIRM or DRY_RUN never reaches a launcher (R2). Output is
inherited, so RUN_ID=, started: and APP_URL= reach callers unchanged."""

from __future__ import annotations

import codecs
import functools
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import IO, NoReturn

import click

from pipeline_cli.core import hints, kinds, mask, prefixes, repo
from pipeline_cli.core.env import Env

# Keys that no option has but that a child must never inherit: former aliases, knobs without a flag, the start and
# plan switches, and the keys that an argument fills
LEGACY_KEYS = (
    "CLIP_S3",
    "VARIANT",
    "DRIVER_TYPES",
    "MIN_PER_SAMPLE",
    "MAX_SAMPLES",
    "FOLLOW_INTERVAL_S",
    "FOLLOW_MAX_ERRORS",
    "CONFIRM",
    "PLAN",
    "DRY_RUN",
    "FLAGS",
    "NO_APPROVAL",
    "STACKS",
    "DEPS",
    "PAI_REGION",
    "DESKTOP_PERSIST",
    "FWD_PORT",
    "CLIP",
    "SCENE",
    "QUERY",
    "RUN",
    "TRANSFER_RUN",
    "RUNS",
    "GUI_APP",
    "GUI_ARGS",
    "GUI_FOLLOW",
)
SHELL_STARTUP = ("BASH_ENV", "ENV")  # bash and sh source these files before the script
# Made for each child from pai.toml and cdk.json, never inherited: no script parses TOML and no stale value reaches one
SETTINGS_KEYS = ("PAI_CONTEXT_JSON", "PAI_CONFIG_ERROR")
# The aws CLI ranks these above AWS_PROFILE, the CLI's boto3 reads use the profile: with a profile they go, so a
# launcher writes to the account that the CLI read
STATIC_KEYS = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_SECURITY_TOKEN")
INTERRUPTED = 130
# A launcher that plans another way gets its own `dry`
DRY_RUN = MappingProxyType({"DRY_RUN": "1"})
TimeoutExpired = subprocess.TimeoutExpired
# What the UI's children inherit: credentials, proxy, locale
_PASS_ENV = re.compile(
    r"(PATH|HOME|USER|LOGNAME|SHELL|LANG|LC_[A-Z]+|TMPDIR|TERM|AWS_[A-Z0-9_]+|SSL_CERT_FILE|"
    r"SSL_CERT_DIR|REQUESTS_CA_BUNDLE|HTTPS?_PROXY|https?_proxy|NO_PROXY|no_proxy)"
)
# The last launcher ERROR line goes into the --json result
_ERROR_LINE = re.compile(r"\s*ERROR\b")
# A process that the child left running can hold its stderr open
_STDERR_WAIT_S = 5


@functools.cache
def option_keys() -> frozenset[str]:
    """The keys that a child never inherits."""
    from pipeline_cli.cli import root  # the CLI tree is built by the time a command runs

    stages = repo.stages()
    keys = {p.name for _, c in kinds.walk(root) for p in c.params if p.name and p.name.isupper()}
    keys |= {k for s in stages.STAGES.values() for k in s["env"]}
    keys |= {k.upper() for k in stages.IMPROVE_KEYS}
    return frozenset(keys | set(LEGACY_KEYS))


def pass_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment cut to the UI's allowlist."""
    environ = os.environ if environ is None else environ
    return {k: v for k, v in environ.items() if _PASS_ENV.fullmatch(k)}


def child_env(
    options: Mapping[str, str] | None = None,
    env: Env | None = None,
    base: Mapping[str, str] | None = None,
    drop: Iterable[str] = (),
) -> dict[str, str]:
    base = os.environ if base is None else base
    gone = (
        option_keys()
        | set(SHELL_STARTUP)
        | set(SETTINGS_KEYS)
        | set(drop)
        | (set(STATIC_KEYS) if env and env.profile else set())
    )
    out = {k: v for k, v in base.items() if k not in gone}
    out.update(env.child() if env else {})
    out.update(repo.config().passed())  # PAI_CONTEXT_JSON or PAI_CONFIG_ERROR
    out["PYTHON"] = sys.executable
    out["PIPELINE_CLI"] = hints.prog()
    out.update(options or {})
    return out


def words(argv: Sequence[str]) -> list[str]:
    """argv as the child's word list. A shell command line is a bug: TypeError before anything starts."""
    if (
        isinstance(argv, (str, bytes))
        or not isinstance(argv, Sequence)
        or not argv
        or not all(isinstance(w, (str, os.PathLike)) for w in argv)
    ):
        raise TypeError(f"runner: argv must be a non-empty list of words, not {argv!r:.200}")
    return [os.fspath(w) for w in argv]


def run(
    argv: Sequence[str],
    options: Mapping[str, str] | None = None,
    env: Env | None = None,
    *,
    base: Mapping[str, str] | None = None,
    drop: Iterable[str] = (),
    line: Callable[[str], None] | None = None,
    show: Callable[[str], str] | None = None,
    cwd: str | os.PathLike | None = None,
    terminal: bool = False,
    merge: bool = False,
) -> int:
    """Start argv in the repo root (or cwd), wait, and return its exit code, 130 after Ctrl-C (the child runs its own
    traps, the CLI never kills it). line, show: stdout through a pipe, each line echoed (as show(line)) and handed to
    line. terminal: stdout on the CLI's stderr terminal, as cdk deploy asks for IAM approval only on a terminal."""
    result = kinds.result()
    piped = {"stdout": subprocess.PIPE, "text": True, "errors": "replace", "bufsize": 1} if line or show else {}
    if result is not None:
        tty = _terminal_fd() if terminal and not (line or show) else None
        out = subprocess.PIPE if tty is None else tty
        piped = {"stdout": out, "stderr": subprocess.PIPE, "text": True, "errors": "replace", "bufsize": 1}
    if (line or show) and merge:  # an external CLI prints its start it: line on stderr
        piped["stderr"] = subprocess.STDOUT
    argv = words(argv)
    try:
        # nosemgrep: dangerous-subprocess-use-audit - the CLI's generic runner, argv checked by words()
        proc = subprocess.Popen(
            argv, cwd=cwd or repo.ROOT, env=child_env(options, env, base, drop), shell=False, **piped
        )
    except OSError as e:
        print(f"{argv[0]}: {e.strerror or e}", file=sys.stderr)
        return 127
    err = None
    if result is not None and proc.stderr is not None:  # merge: stderr comes through stdout's pipe
        err = threading.Thread(target=_copy_stderr, args=(proc.stderr, sys.stderr, result), daemon=True)
        err.start()
    interrupted = False
    while True:
        try:
            for text in proc.stdout or ():
                shown = show(text) if show else text
                sys.stdout.write(shown)
                sys.stdout.flush()
                if result is not None:
                    _keep_error(shown, result)
                if line:
                    line(text.rstrip("\n"))
            code = proc.wait()
            break
        except KeyboardInterrupt:
            interrupted = True
    if err:
        err.join(_STDERR_WAIT_S)
    return INTERRUPTED if interrupted else code


def _terminal_fd() -> int | None:
    try:
        fd = sys.stderr.fileno()
    except (AttributeError, OSError, ValueError):  # a stream without a file (io.UnsupportedOperation)
        return None
    return fd if os.isatty(fd) else None


def _keep_error(text: str, result: dict) -> None:
    for one in text.splitlines():
        if _ERROR_LINE.match(one):
            result["error"] = mask.one_line(one.strip())


def _copy_stderr(pipe: IO[str], out: IO[str], result: dict) -> None:
    """Copy as the bytes come, so a prompt without a line end shows (secrets set, infra teardown)."""
    decode, tail = codecs.getincrementaldecoder("utf-8")(errors="replace").decode, ""
    try:
        while chunk := os.read(pipe.fileno(), 65536):
            text = decode(chunk)
            out.write(text)
            out.flush()
            *done, tail = (tail + text).split("\n")
            _keep_error("\n".join(done), result)
        _keep_error(tail + decode(b"", final=True), result)
    except (OSError, ValueError):  # the CLI's own stderr closed
        pass


def spawn(
    argv: Sequence[str],
    options: Mapping[str, str] | None = None,
    env: Env | None = None,
    *,
    base: Mapping[str, str] | None = None,
    stdin: str | None = None,
) -> subprocess.Popen:
    """Start argv for the UI and return. stdout and stderr share one text pipe that the caller reads. Its own session:
    a stop signals the whole group, and the UI terminal's SIGHUP never reaches it. stdin: a value that must not go to a
    file, argv or the env, written by a thread so a late reader blocks no caller."""
    argv, child = words(argv), child_env(options, env, pass_env() if base is None else base)
    # nosemgrep: dangerous-subprocess-use-audit - the CLI's generic runner, argv checked by words()
    proc = subprocess.Popen(
        argv,
        cwd=repo.ROOT,
        env=child,
        shell=False,
        stdin=subprocess.DEVNULL if stdin is None else subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        errors="replace",
        start_new_session=True,
    )
    if stdin is not None:
        threading.Thread(target=_feed, args=(proc.stdin, stdin), daemon=True).start()
    return proc


def _feed(pipe: IO[str], text: str) -> None:
    try:
        with pipe:
            pipe.write(text)
    except (OSError, ValueError):  # the child closed its stdin early
        pass


# capture's timeout error, so lib/ and the UI name no subprocess
TimeoutExpired = subprocess.TimeoutExpired


def capture(
    argv: Sequence[str],
    options: Mapping[str, str] | None = None,
    env: Env | None = None,
    *,
    timeout: float,
    base: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess:
    """TimeoutExpired after `timeout` seconds kills the child."""
    argv, child = words(argv), child_env(options, env, pass_env() if base is None else base)
    # nosemgrep: dangerous-subprocess-use-audit - the CLI's generic runner, argv checked by words()
    return subprocess.run(
        argv,
        cwd=repo.ROOT,
        env=child,
        shell=False,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout,
    )


def git_read(args: Sequence[str], *, timeout: float) -> subprocess.CompletedProcess:
    """`git <args>` as capture(), with pass_env() only: child_env builds the CLI's command tree, and the pins-check
    hook lists its files with this and may load only the modules that tests/test_dependabot.py names."""
    # nosemgrep: dangerous-subprocess-use-audit - git with the caller's fixed read arguments, no shell
    return subprocess.run(
        ["git", *words(args)],
        cwd=repo.ROOT,
        env=pass_env(),
        shell=False,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout,
        check=False,
    )


def exec_(argv: Sequence[str], options: Mapping[str, str] | None = None, env: Env | None = None) -> NoReturn:
    """Replace the CLI with argv (interactive commands: the TTY, the signals and the process ID stay theirs)."""
    argv, child = words(argv), child_env(options, env)
    os.chdir(repo.ROOT)
    path = argv[0] if "/" in argv[0] else shutil.which(argv[0], path=child.get("PATH"))
    if not path:
        raise click.ClickException(f"{argv[0]}: not found on PATH")
    sys.stdout.flush()
    sys.stderr.flush()
    # The remote words of desktop ssh come after -- (lib/desktop.py ssh_argv)
    # nosemgrep: dangerous-os-exec-audit - the CLI's generic runner, argv checked by words()
    os.execve(path, argv, child)


def plan_line(argv: Sequence[str], sets: Mapping[str, str], env: Env | None = None) -> str:
    """`+ KEY=value … argv` with the values the CLI sets (never the inherited environment)."""
    pairs = {**(env.child() if env else {}), **sets}
    return "+ " + " ".join([*(f"{k}={shlex.quote(v)}" for k, v in pairs.items()), shlex.join(argv)])


def regions_first(args: list[str], ctx: click.Context) -> list[str]:
    """args with the plan's regions first after the command path: guard mode auto allows a start only in this form
    (agent-autonomy D6), and the start keeps the plan's regions. Unchanged when the words do not give the values that
    Click read."""
    path, c = [], ctx
    while c.parent:
        path.insert(0, c.info_name)
        c = c.parent
    regions = ctx.meta.get(kinds.REGIONS)
    if not regions or args[: len(path)] != path:
        return args
    rest, kept, found = args[len(path) :], [], dict.fromkeys(regions)
    while rest and rest[0] != "--":
        word = rest.pop(0)
        name, eq, value = word.partition("=")
        if name not in regions:
            kept.append(word)
        elif eq or rest:
            found[name] = value if eq else rest.pop(0)
    if any(found[flag] != given for flag, (given, _) in regions.items()):
        return args
    return [*path, *(w for flag, (_, used) in regions.items() for w in (flag, used)), *kept, *rest]


def again(add: Sequence[str] = ()) -> str | None:
    """The running command with its regions first and --yes, for the start it: line. add: words to put before --yes."""
    ctx = click.get_current_context(silent=True)
    args = ctx.meta.get(kinds.ARGS) if ctx else None
    if args is None:
        return None
    args = regions_first(list(args), ctx)
    cut = args.index("--") if "--" in args else len(args)
    add = [w for w in add if w not in args[:cut]]
    return " ".join([hints.prog(), shlex.join([*args[:cut], *add, "--yes", *args[cut:]])])


def launch(
    argv: Sequence[str],
    options: Mapping[str, str] | None = None,
    *,
    yes: bool,
    env: Env | None = None,
    dry: Mapping[str, str] = DRY_RUN,
    start: Mapping[str, str] | None = None,
    dry_args: Sequence[str] = (),
    start_args: Sequence[str] = (),
    line: Callable[[str], None] | None = None,
    show: Callable[[str], str] | None = None,
    plan_adds: Callable[[str], str | None] | None = None,
    notes: Sequence[str] = (),
    terminal: bool = False,
) -> int:
    """A run command's process: without --yes the plan, the dry mode and `start it: … --yes` when it passed, with --yes
    the start. The keys of both switches leave the inherited env, so neither can leak in. plan_adds: a word that it
    returns for a dry-mode line goes before --yes (infra deploy's --allow-standing-cost). terminal: for the start, and
    only for a launcher that declares no run, as --json then reads no start line."""
    dry, start = dict(dry), dict(start or {})
    full = [*argv, *(start_args if yes else dry_args)]
    sets = {**(options or {}), **(start if yes else dry)}
    result, seen = kinds.result(), {}
    if not yes:
        print(plan_line(full, sets, env), file=sys.stderr)
    add: list[str] = []

    def plan_read(text: str) -> None:
        if (word := plan_adds(text)) and word not in add:
            add.append(word)

    def start_read(text: str) -> None:
        prefixes.started(text, seen)
        if line:
            line(text)

    if yes:
        read = start_read if result is not None and not terminal else line
    else:
        read = plan_read if plan_adds else None
    code = run(full, sets, env, drop=set(dry) | set(start), line=read, show=show, terminal=terminal and yes)
    if not yes:
        for note in notes:
            print(note, file=sys.stderr)
        command = again(add) if code == 0 else None
        if command:
            print(f"start it: {command}", file=sys.stderr)
        if result is not None:
            result["start"] = command
    elif result is not None:
        ref = prefixes.started_ref(seen)
        result.update(
            # declared: it started, also when the run that it followed then failed
            started=code == 0 or bool(seen),
            ref=ref,
            run_id=seen.get("run_id") or (ref.split("/", 1)[1] if ref and "/" in ref else None),
            next=hints.cmd("runs watch", ref) if ref else None,
        )
    return code
