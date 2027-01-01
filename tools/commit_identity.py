#!/usr/bin/env python3
"""The commit identity check: a commit or tag of the public upstream repository names GitHub noreply addresses only.

The rule. The author and the committer e-mail address, and the tagger of an annotated tag, must match one of these
patterns:

  ^(\\d+\\+)?[A-Za-z0-9-]+@users\\.noreply\\.github\\.com$        a GitHub noreply address
  ^\\d+\\+[\\w-]+\\[bot\\]@users\\.noreply\\.github\\.com$       a GitHub App (bot) noreply address

The committer and the tagger can also be exactly noreply@github.com (GitHub's own address, as for a merge on the GitHub
web page). A lightweight tag has no tagger: nothing to check. Each Co-authored-by: and
Signed-off-by: trailer must give an <address> that matches one of the two patterns. A trailer without an <address>
is refused. The one exception is the sign-off that GitHub's Dependabot adds to each of its commits, exactly
"Signed-off-by: dependabot[bot] <support@github.com>": a GitHub service address, not a person's.

usage: python3 -I tools/commit_identity.py [--strict | --warn] <mode> [arguments]

  ident               The author and committer of the commit being made (git var). Exit 0 and print nothing when
                      the environment variable CI is set or git cannot give an identity.
  message <file>      The trailers of a commit message file. Comment lines (#) do not count, as in git.
  pre-push            The commits that the remote does not have yet, from the environment of pre-commit:
                      PRE_COMMIT_REMOTE_NAME, PRE_COMMIT_REMOTE_URL, PRE_COMMIT_FROM_REF, PRE_COMMIT_TO_REF.
                      When the pushed object is an annotated tag, also its tagger. A branch or tag deletion checks
                      nothing. pre-commit gives the hook the first pushed branch or tag only.
  range <rev-list arguments>...
                      Every commit that `git rev-list <rev-list arguments>` gives, merge commits included.
  tags <ref>...       The tagger of each annotated tag that a <ref> names, and of each tag that it points to.

Strict or warn. --strict and --warn set the level. Without them the check is strict only for a pre-push to the
upstream repository (any form of its URL, also through an SSH host alias of github.com) or when
`git config pai.identity` is `strict`. Otherwise it warns: it prints the problems and the fix and exits 0. `git config pai.identity off` stops the warnings; it never stops the
strict check. With GITHUB_ACTIONS=true, each problem is also a ::warning:: or ::error:: workflow command, and a short
Markdown summary goes to $GITHUB_STEP_SUMMARY.

Exit codes: 0 no problem, or warn; 1 a problem in strict mode; 2 a usage error (or a git error in strict mode).

Standard library only and no syntax newer than Python 3.8, so that the python3 of any contributor can run it.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

# The repository of the strict check (tests/test_commit_identity.py matches it to pyproject.toml)
UPSTREAM = "aws-samples/sample-physical-ai-toolchain-for-autonomous-vehicles"

# The patterns of the module docstring. re.ASCII: \d and \w match ASCII only
NOREPLY = re.compile(r"^(\d+\+)?[A-Za-z0-9-]+@users\.noreply\.github\.com$", re.ASCII)
BOT = re.compile(r"^\d+\+[\w-]+\[bot\]@users\.noreply\.github\.com$", re.ASCII)
WEB_MERGE = "noreply@github.com"  # the committer of a merge on the GitHub web page

IDENTITY_FIELDS = ("author", "committer")
TAGGER = "tagger"
TRAILER = re.compile(r"^\s*(co-authored-by|signed-off-by)\s*:(.*)$", re.IGNORECASE | re.ASCII)
TRAILER_FIELDS = {"co-authored-by": "Co-authored-by", "signed-off-by": "Signed-off-by"}
ADDRESS = re.compile(r"<([^<>]*)>")
# Dependabot's sign-off, the whole value
DEPENDABOT_SIGNOFF = "dependabot[bot] <support@github.com>"
# git removes the lines after this line of `git commit --verbose` (the diff) from the message
SCISSORS = re.compile(r"#\s*-+ >8 -+\s*")
# https (with or without .git or a trailing /), git@HOST:OWNER/REPO and ssh:// URLs
REPO_URL = re.compile(
    r"^(?:(?P<scheme>[a-z][a-z0-9+.-]*)://)?(?:[^@/]+@)?(?P<host>[^@/:]+)(?::\d+)?(?P<sep>[:/])/*"
    r"(?P<path>[^/]+/[^/]+?)(?:\.git)?/*$",
    re.IGNORECASE,
)
GITHUB_HOSTS = ("github.com", "www.github.com", "ssh.github.com")
SSH_SCHEMES = ("ssh", "git+ssh", "ssh+git")
ZEROS = re.compile(r"^0+$")
BEING_MADE = "the commit being made"
FLAGS = ("--strict", "--warn")

FIX_ADDRESS = (
    'Your noreply address: GitHub, Settings > Emails ("Keep my email addresses private"; also turn on '
    '"Block command line pushes that expose my email").',
    'git config user.email "<id>+<login>@users.noreply.github.com"',
)
FIX_COMMIT = (
    "The last commit: git commit --amend --no-edit --reset-author",
    'Every commit of the branch: git rebase -r <base> --exec "git commit --amend --no-edit --reset-author"',
)
# git tag -f -a shows the message of the tag that it replaces in the editor
FIX_TAG = "A tag: make it again on the same commit: git tag -f -a <tag> <tag>^{}"
FIX_TRAILER = (
    "A trailer: edit the message (git commit --amend) so that each Co-authored-by and Signed-off-by names "
    "a noreply address."
)
# The remote is not named on purpose: a URL can hold a token
NOT_FETCHED = (
    "This clone has no remote-tracking branch of the remote, so the list can hold commits that the remote "
    "has already. Fetch it, then push again: git fetch <remote> (for a URL, first: git remote add <name> "
    "<url>, then push to <name>)."
)


class GitError(Exception):
    """git failed: the message names the command and git's error."""


def allowed(field: str, address) -> bool:
    """True when `address` (None: a trailer without an <address>) follows the rule for `field`."""
    if address is None:
        return False
    if field in ("committer", TAGGER) and address == WEB_MERGE:
        return True
    return bool(NOREPLY.fullmatch(address) or BOT.fullmatch(address))


def trailers(message: str, comments: bool = False) -> list:
    """(field, address or None) for each Co-authored-by and Signed-off-by line of `message`, one pair for each
    <address> of the line. comments: a message file, where git removes the comment lines and the diff after the
    scissors line."""
    found = []
    for line in message.splitlines():
        if comments and SCISSORS.fullmatch(line):
            break
        if comments and line.startswith("#"):
            continue
        m = TRAILER.match(line)
        if m:
            field = TRAILER_FIELDS[m.group(1).lower()]
            if field == "Signed-off-by" and m.group(2).strip() == DEPENDABOT_SIGNOFF:
                continue
            found += [(field, a.strip()) for a in ADDRESS.findall(m.group(2))] or [(field, None)]
    return found


def ident_address(ident: str) -> str:
    """The e-mail address of a git identity line, "Name <address> <time> <zone>"."""
    found = ADDRESS.findall(ident)
    return found[-1].strip() if found else ""


def problems(where: str, fields: list) -> list:
    """(where, field, address) for each pair of `fields` that does not follow the rule."""
    return [(where, field, address) for field, address in fields if not allowed(field, address)]


def is_upstream(url) -> bool:
    """True when `url` is the upstream repository's URL on GitHub, in any form and any letter case. An SSH URL with
    another host counts when ssh's own config resolves that host to github.com (a `Host github.com-work` alias of a
    second GitHub account, also as the target of an insteadOf rewrite: git gives the hook the rewritten URL)."""
    m = REPO_URL.match((url or "").strip())
    if not m or m.group("path").lower() != UPSTREAM.lower():
        return False
    host, scheme = m.group("host").lower(), (m.group("scheme") or "").lower()
    if host not in GITHUB_HOSTS and (scheme in SSH_SCHEMES or (not scheme and m.group("sep") == ":")):
        host = ssh_hostname(host)
    return host in GITHUB_HOSTS


def level(mode: str, flag, remote_url, setting) -> str:
    """ "strict", "warn" or "off". flag: --strict or --warn (or None); setting: `git config pai.identity`."""
    if flag == "--strict":
        return "strict"
    if flag != "--warn" and (setting == "strict" or (mode == "pre-push" and is_upstream(remote_url))):
        return "strict"
    return "off" if setting == "off" else "warn"


def mask(address) -> str:
    """The address with its local part masked: a***@example.com."""
    if address is None:
        return "(no address)"
    if not address:
        return "(empty)"
    local, at, domain = address.rpartition("@")
    return (local[:1] + "***@" + domain) if at else (address[:1] + "***")


def describe(problem: tuple) -> str:
    where, field, address = problem
    if address is None:
        return "%s %s: no <address>" % (where, field)
    return "%s %s: %s is not a GitHub noreply address" % (where, field, mask(address))


# --- git ------------------------------------------------------------------------------------------------------------
def _git(*args: str, stdin: bytes = None) -> bytes:
    """git's stdout. The program is git and every argument is one argv word, never a shell."""
    try:
        r = subprocess.run(["git", *args], input=stdin, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        detail = getattr(e, "stderr", b"") or b""
        raise GitError("git %s: %s" % (args[0], detail.decode("utf-8", "replace").strip() or e)) from None
    return r.stdout


def ssh_hostname(host: str) -> str:
    """The HostName that ssh's own config gives `host`, in lower case (`ssh -G` prints the config and connects
    nowhere); `host` itself when ssh cannot tell."""
    if host.startswith("-"):
        return host
    try:
        out = subprocess.run(
            ["ssh", "-G", host], stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=10
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return host
    for line in out.decode("utf-8", "replace").splitlines():
        key, _, value = line.partition(" ")
        if key.lower() == "hostname" and value.strip():
            return value.strip().lower()
    return host


def setting() -> str:
    """`git config --get pai.identity` in lower case, or "" when it is not set."""
    try:
        return _git("config", "--get", "pai.identity").decode("utf-8", "replace").strip().lower()
    except GitError:
        return ""


def commit_fields(raw: bytes) -> list:
    """(field, address) of the author, the committer and the trailers of a raw commit object."""
    head, _, body = raw.partition(b"\n\n")
    fields = []
    for line in head.split(b"\n"):
        key, _, value = line.partition(b" ")
        name = key.decode("ascii", "replace")
        if name in IDENTITY_FIELDS:
            fields.append((name, ident_address(value.decode("utf-8", "replace"))))
    return fields + trailers(body.decode("utf-8", "replace"))


def commits(revs: list) -> list:
    """(sha, raw commit object) of each commit that `git rev-list <revs>` gives."""
    shas = [w.split()[0] for w in _git("rev-list", *revs).decode().splitlines() if w.strip()]
    if not shas:
        return []
    out = _git("cat-file", "--batch", stdin=("\n".join(shas) + "\n").encode())
    found, pos = [], 0
    for sha in shas:
        end = out.index(b"\n", pos)
        header = out[pos:end].split()
        if len(header) != 3:
            raise GitError("git cat-file: no object %s" % sha)
        size = int(header[2])
        if header[1] == b"commit":
            found.append((sha, out[end + 1 : end + 1 + size]))
        pos = end + 1 + size + 1
    return found


def range_problems(revs: list) -> list:
    found = []
    for sha, raw in commits(revs):
        found += problems(sha[:7], commit_fields(raw))
    return found


def tag_fields(raw: bytes) -> tuple:
    """(name, fields, object) of a raw tag object: its tag name, the (field, address) of its tagger (none when it has
    no tagger line) and the object that it points to."""
    head, _, _ = raw.partition(b"\n\n")
    name, fields, target = "", [], ""
    for line in head.split(b"\n"):
        key, _, value = line.partition(b" ")
        text = value.decode("utf-8", "replace")
        if key == b"tag":
            name = text
        elif key == b"object":
            target = text.strip()
        elif key == b"tagger":
            fields.append((TAGGER, ident_address(text)))
    return name, fields, target


def tag_problems(refs: list) -> list:
    """The problems of the tagger of each annotated tag that `refs` names, and of each tag that it points to: a push
    of a tag also publishes the tags inside it. A lightweight tag (a commit) has no tagger."""
    found = []
    for ref in refs:
        obj = ref
        while obj and _git("cat-file", "-t", obj).strip() == b"tag":
            name, fields, obj = tag_fields(_git("cat-file", "tag", obj))
            found += problems("tag " + name, fields)
    return found


def pre_push_revs(env) -> tuple:
    """(rev-list arguments, unknown) of a pre-push: the pushed commit without the commits that the remote has, and
    whether this clone knows none of the remote's commits (no remote-tracking branch and no old head: then every
    commit of the branch counts). No arguments for a branch deletion."""
    to = env.get("PRE_COMMIT_TO_REF") or env.get("PRE_COMMIT_LOCAL_BRANCH") or "HEAD"
    if ZEROS.match(to):
        return [], False
    remote = env.get("PRE_COMMIT_REMOTE_NAME", "")
    tracking = "--remotes=" + remote if remote else "--remotes"
    revs = [to, "--not", tracking]
    old = env.get("PRE_COMMIT_FROM_REF", "")
    # A push to a URL has no remote-tracking branch: the remote's old head, if this clone has it, bounds the list
    if old and not ZEROS.match(old) and not old.startswith("-"):
        try:
            _git("rev-parse", "--verify", "--quiet", old + "^{commit}")
            revs.append(old)
        except GitError:
            pass
    return revs, len(revs) == 3 and not _git("rev-parse", tracking).strip()


def ident_problems():
    """The problems of the commit being made, or None when git cannot give an identity."""
    fields = []
    for field, var in zip(IDENTITY_FIELDS, ("GIT_AUTHOR_IDENT", "GIT_COMMITTER_IDENT")):
        try:
            fields.append((field, ident_address(_git("var", var).decode("utf-8", "replace"))))
        except GitError:
            return None
    return problems(BEING_MADE, fields)


# --- report ---------------------------------------------------------------------------------------------------------
def _command_data(text: str) -> str:
    """Text as the data of a GitHub Actions workflow command."""
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def report(found: list, lvl: str, env, note: str = "") -> None:
    """Print the problems, the note and the fix; under GitHub Actions also the workflow commands and the step
    summary."""
    strict = lvl == "strict"
    actions = env.get("GITHUB_ACTIONS") == "true"
    if strict:
        print(
            "commit identity: refused. A commit or tag of github.com/%s must name GitHub noreply addresses only:"
            % UPSTREAM
        )
    else:
        print(
            "commit identity: warning. A commit or tag of github.com/%s must name GitHub noreply addresses only:"
            % UPSTREAM
        )
    for p in found:
        print("  " + describe(p))
    if note:
        print(note)
    fields = {p[1] for p in found}
    fix = list(FIX_ADDRESS) if fields & {*IDENTITY_FIELDS, TAGGER} else []
    fix += list(FIX_COMMIT) if fields & set(IDENTITY_FIELDS) else []
    fix += [FIX_TAG] if TAGGER in fields else []
    fix += [FIX_TRAILER] if fields - {*IDENTITY_FIELDS, TAGGER} else []
    print("The fix:")
    for n, step in enumerate(fix, 1):
        print("  %d. %s" % (n, step))
    if not strict:
        print("This warning stops nothing. To turn the warnings off: git config pai.identity off")
    if not actions:
        return
    for p in found:
        print("::%s title=Commit identity::%s" % ("error" if strict else "warning", _command_data(describe(p))))
    summary = env.get("GITHUB_STEP_SUMMARY")
    if summary:
        # a tag name can hold a |
        rows = ["| %s | %s | %s |" % (w.replace("|", "\\|"), f, mask(a).replace("|", "\\|")) for w, f, a in found]
        text = [
            "### Commit identity",
            "",
            ("Refused" if strict else "Warning") + ": a commit or tag of `%s` must name GitHub noreply addresses "
            "only." % UPSTREAM,
            "",
            "| Commit or tag | Field | Address |",
            "| --- | --- | --- |",
            *rows,
            "",
            "The fix:",
            "",
            *("%d. %s" % (n, step) for n, step in enumerate(fix, 1)),
            "",
        ]
        try:
            with open(summary, "a", encoding="utf-8") as f:
                f.write("\n".join(text) + "\n")
        except OSError as e:  # the summary is extra: the log has every problem
            print("commit identity: cannot write the step summary: %s" % (e.strerror or e), file=sys.stderr)


def usage(message: str) -> int:
    print(
        "commit identity: %s\nusage: python3 -I tools/commit_identity.py [--strict | --warn] "
        "ident | message <file> | pre-push | range <rev-list arguments>... | tags <ref>..." % message,
        file=sys.stderr,
    )
    return 2


def main(argv=None, env=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    env = os.environ if env is None else env
    flags = sorted({a for a in argv if a in FLAGS})
    words = [a for a in argv if a not in FLAGS]
    if words[:1] in (["-h"], ["--help"]):
        print(__doc__)
        return 0
    if len(flags) > 1:
        return usage("--strict and --warn exclude each other")
    flag = flags[0] if flags else None
    mode, args = (words[0], words[1:]) if words else ("", [])
    if mode in ("ident", "pre-push") and args:
        return usage("%s takes no arguments" % mode)
    if mode == "message" and len(args) != 1:
        return usage("message takes one commit message file")
    if mode == "range" and not args:
        return usage("range takes the arguments of git rev-list")
    if mode == "tags" and (not args or any(a.startswith("-") for a in args)):
        return usage("tags takes the tag refs to check")
    if mode not in ("ident", "message", "pre-push", "range", "tags"):
        return usage("no mode" if not mode else "unknown mode %s" % mode)
    if mode == "pre-push" and any(
        env.get(k, "").startswith("-") for k in ("PRE_COMMIT_TO_REF", "PRE_COMMIT_LOCAL_BRANCH")
    ):
        return usage("PRE_COMMIT_TO_REF is not a revision")
    if mode == "ident" and env.get("CI", "").lower() not in ("", "0", "false"):
        return 0  # the lint workflow runs the hooks with --all-files: no commit is being made
    lvl = level(mode, flag, env.get("PRE_COMMIT_REMOTE_URL"), setting())
    note = ""
    try:
        if mode == "ident":
            found = ident_problems()
            if found is None:
                return 0
        elif mode == "message":
            try:
                with open(args[0], encoding="utf-8", errors="replace") as f:
                    text = f.read()
            except OSError as e:
                return usage("cannot read %s: %s" % (args[0], e.strerror or e))
            found = problems(BEING_MADE, trailers(text, comments=True))
        elif mode == "pre-push":
            revs, unknown = pre_push_revs(env)
            # revs[0] is the pushed object: for an annotated tag, its tagger counts too
            found = tag_problems(revs[:1]) + range_problems(revs) if revs else []
            note = NOT_FETCHED if unknown else ""
        elif mode == "tags":
            found = tag_problems(args)
        else:
            found = range_problems(args)
    except GitError as e:
        if lvl == "off":
            return 0
        print("commit identity: %s" % e, file=sys.stderr)
        return 2 if lvl == "strict" else 0
    if not found or lvl == "off":
        return 0
    report(found, lvl, env, note)
    return 1 if lvl == "strict" else 0


if __name__ == "__main__":
    sys.exit(main())
