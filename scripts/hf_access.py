#!/usr/bin/env python3
"""hf_access.py: checks the owner of the HF token and the licence acceptance of each gated repository (read only).

Standard library only. The token comes on stdin only and is never shown or recorded. runner (hf_token.sh) warns on an
unknown name, a 404 or a move: an old pin must not stop a runner. Output: "<PASS|FAIL|WARN|ACCOUNT><TAB><message>"
lines. Exit codes: 0 = checked, 1 = usage error, 2 = the Hub refused the token, 3 = an acceptance is missing.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HUB = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")  # the same variable as huggingface_hub
TIMEOUT = 30
USAGE = (
    "usage: printf '%s' \"$HF_TOKEN\" | python3 -I scripts/hf_access.py check\n"
    "       printf '%s' \"$HF_TOKEN\" | python3 -I hf_access.py runner --gated hf_gated.json [<repo>…]"
)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Return a 3xx as the status: urllib would also send the token to the CDN of the redirect."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _get(url: str, token: str, first_byte: bool = False) -> tuple[int | None, bytes]:
    """(HTTP status | None = no answer, body). With first_byte, ask for the first byte only and drop the body."""
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    if first_byte:
        req.add_header("Range", "bytes=0-0")
    try:
        with _OPENER.open(req, timeout=TIMEOUT) as r:
            body = r.read(1) if first_byte else r.read()
            return r.status, b"" if first_byte else body
    except urllib.error.HTTPError as e:
        return e.code, b""
    except Exception:  # name resolution, timeout, a broken answer
        return None, b""


def _json(body: bytes) -> dict:
    try:
        v = json.loads(body)
    except ValueError:
        return {}
    return v if isinstance(v, dict) else {}


def _role(who: dict) -> str | None:
    """auth.accessToken.role of whoami-v2 (read, write or fineGrained), as huggingface_hub's login reads it."""
    auth = who.get("auth")
    tok = auth.get("accessToken") if isinstance(auth, dict) else None
    role = tok.get("role") if isinstance(tok, dict) else None
    return role if isinstance(role, str) else None


def _check_repo(e: dict, account: str, token: str, runner: bool) -> tuple[str, str, bool]:
    """(LEVEL, message, acceptance missing) from the first byte of a payload file at the pinned revision.

    The Hub can return README.md, .gitattributes, config.json or main without the acceptance. An LFS 302 means
    readable."""
    repo, rev, kind, payload = e["repo"], e["revision"], e["type"], e["payload"]
    page = f"{HUB}/{'datasets/' if kind == 'dataset' else ''}{repo}"
    st, _ = _get(f"{page}/resolve/{rev}/{urllib.parse.quote(payload)}", token, first_byte=True)
    if st in (200, 206, 302):
        return "PASS", f"HF licence accepted: {repo} ({payload} at {rev[:12]})", False
    if st in (401, 403):
        # A repository of one command must not stop the preflight of an operator who does not use it
        level = "WARN" if e.get("only") and not runner else "FAIL"
        only = f"; needed only for {e['only']}" if e.get("only") else ""
        return (
            level,
            (
                f"{account} has not accepted the {e['licence']} for {repo}: {page} "
                f"(or the fine-grained token lacks read access to public gated repositories){only}"
            ),
            True,
        )
    if st == 404:
        return (
            ("WARN" if runner else "FAIL"),
            (f"{repo}: {payload} not found at the pinned revision {rev[:12]}: update stacks/pins.py HF_GATED"),
            False,
        )
    if st in (301, 307, 308):
        return "WARN", f"{repo}: repository moved (HTTP {st}): update stacks/pins.py HF_GATED", False
    return "WARN", f"{repo}: could not check (HTTP {st or 'none'})", False


def check(token: str, entries: list[dict], runner: bool = False) -> tuple[int, list[tuple[str, str]]]:
    """(exit code, [(LEVEL, message)]). If the Hub refuses the token, return 2 and ask nothing more."""
    st, body = _get(f"{HUB}/api/whoami-v2", token)
    if st in (401, 403):
        return 2, [("FAIL", f"Hugging Face rejected the token (HTTP {st})")]
    who = _json(body) if st == 200 else {}
    name = who.get("name")
    if not isinstance(name, str) or not name:
        return 0, [("WARN", f"could not read the HF account from the Hub (HTTP {st or 'none'}): licences not checked")]
    out = [
        ("ACCOUNT", name)
        if runner
        else (
            "PASS",
            f"HF account: {name} (must be the pipeline account your organisation designated, README, Prerequisites)",
        )
    ]
    if _role(who) == "write":
        out.append(
            (
                "WARN",
                f"the token of {name} is a write token: third-party code on the GPU hosts and desktops "
                "sees it; use a Read token (README, Prerequisites)",
            )
        )
    results = [_check_repo(e, name, token, runner) for e in entries]
    return (3 if any(missing for *_, missing in results) else 0), out + [(lvl, msg) for lvl, msg, _ in results]


def _pinned() -> list[dict]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository root (-I does not add it)
    from stacks import pins

    return pins.HF_GATED


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    runner = len(argv) >= 3 and argv[:2] == ["runner", "--gated"]
    token = sys.stdin.readline().strip() if argv == ["check"] or runner else ""
    if not token:
        print(USAGE, file=sys.stderr)
        return 1
    extra = []
    if runner:
        try:
            table = {e["repo"]: e for e in json.loads(Path(argv[2]).read_text(encoding="utf-8"))}
        except (OSError, ValueError, KeyError, TypeError) as e:
            print(f"cannot read {argv[2]}: {e.__class__.__name__}", file=sys.stderr)
            return 1
        entries = [table[r] for r in argv[3:] if r in table]
        extra = [("WARN", f"{r}: not in {Path(argv[2]).name} (not checked)") for r in argv[3:] if r not in table]
    else:
        entries = _pinned()
    rc, lines = check(token, entries, runner)
    for level, msg in lines + extra:
        print(f"{level}\t{msg}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
