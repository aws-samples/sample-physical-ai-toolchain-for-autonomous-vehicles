#!/usr/bin/env python3
"""hf_clips.py — the plan check of PhysicalAI-AV clips: has nvidia/PhysicalAI-Autonomous-Vehicles-NCore the folder
clips/<uuid>/ at the revision? bin/lib/hf_clips.sh calls it in the plan and before the start. Standard library only.

  python3 -I bin/lib/hf_clips.py <cli> <revision> <flag> <clip UUID>…

<revision>: the caller's commit, or empty for HF_DATASET_REV of pins/ (with ALLOW_STALE_SCRIPTS=1 the runner can read
another pin from the deployed pins.env, so the line names the checkout's pin). <flag>: the option that sets it, or -.
One GET of the Hub tree API per clip, without a token (the gated dataset's tree lists without one). Only a confirmed
absence exits 1, with the line on stdout. Else exit 0 and a line on stderr: the runner checks each clip again. Clips
that are not UUIDs and revisions that are not 40 hex are left to the launcher's other checks.
"""

from __future__ import annotations

import http.client
import importlib.util
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HUB = "https://huggingface.co"
REPO = "nvidia/PhysicalAI-Autonomous-Vehicles-NCore"
PIN = "HF_DATASET_REV"
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
COMMIT = re.compile(r"[0-9a-f]{40}")
TIMEOUT = 15  # seconds of one request
BODY_MAX = 1 << 20  # bytes of one answer (a clip folder lists a few files)
SHOWN = 5  # missing clips that a refusal names


class NoRevision(Exception):
    """The Hub says that the dataset has no such commit."""


class Unknown(Exception):
    """An answer that says neither yes nor no."""


def https_opener():
    """urllib's handlers for https only, as dataset_origin.py."""
    opener = urllib.request.OpenerDirector()
    for h in (
        urllib.request.ProxyHandler(),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPSHandler(),
        urllib.request.HTTPRedirectHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
    ):
        opener.add_handler(h)
    return opener


def clips_page(revision: str) -> str:
    """The Hub page that lists the clips of the revision."""
    return f"{HUB}/datasets/{REPO}/tree/{revision}/clips"


def present(clip: str, revision: str, opener) -> bool:
    """Does the tree of clips/<clip> at the revision list files? Else NoRevision or Unknown."""
    url = f"{HUB}/api/datasets/{REPO}/tree/{revision}/clips/{clip}"
    try:
        with opener.open(urllib.request.Request(url), timeout=TIMEOUT) as r:
            body = r.read(BODY_MAX + 1)
    except urllib.error.HTTPError as e:
        why = str((e.headers or {}).get("X-Error-Code", ""))[:40]
        if e.code == 404 and why == "EntryNotFound":
            return False
        if e.code == 404 and why == "RevisionNotFound":
            raise NoRevision from None
        raise Unknown(f"HTTP {e.code}{' ' + why if why else ''}") from None
    if len(body) > BODY_MAX:
        raise Unknown(f"an answer of more than {BODY_MAX} bytes")
    page = json.loads(body)
    if not isinstance(page, list):
        raise Unknown("the tree API gave no list")
    if any(not (isinstance(e, dict) and str(e.get("path", "")).startswith(f"clips/{clip}/")) for e in page):
        raise Unknown("the tree lists an entry outside the clip's folder")
    return bool(page)


def pinned() -> str:
    """HF_DATASET_REV of pins/ (stacks/pins.py, loaded by path)."""
    spec = importlib.util.spec_from_file_location("pai_pins", ROOT / "stacks/pins.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return str(mod.value(PIN))


def check(cli: str, revision: str, flag: str, clips: list, opener=None) -> tuple[int, str]:
    """(1, the refusal) or (0, a note or WARNING)."""
    given = bool(revision)
    try:
        revision = revision or pinned()
    except Exception as e:  # noqa: BLE001  (a plan check only: the runner checks the clip again)
        return 0, f"WARNING: cannot read {PIN} of pins/ ({type(e).__name__}): the clips are not checked on the Hub"
    clips = list(dict.fromkeys(c for a in clips for c in re.split(r"[\s,]+", a) if UUID.fullmatch(c)))
    if not clips or not COMMIT.fullmatch(revision):
        return 0, ""
    at = f"{flag} {revision}" if given else f"the pinned revision {PIN}={revision}"
    stale = ""
    if not given and os.environ.get("ALLOW_STALE_SCRIPTS") == "1":
        stale = f" (the checkout's pin: with --allow-stale-scripts the runner can read another {PIN} from pins.env)"
        at += stale
    opener = opener or https_opener()
    missing, failed = [], ""
    for clip in clips:
        try:
            if not present(clip, revision, opener):
                missing.append(clip)
        except NoRevision:
            if given:
                return 1, (
                    f"{flag} {revision} is not a commit of {REPO} (huggingface.co): name a commit of the dataset "
                    f"(its history: {HUB}/datasets/{REPO}/commits/main): nothing launched"
                )
            return 1, f"{at} is not a commit of {REPO} (huggingface.co): check pins/pins.toml: nothing launched"
        except (Unknown, OSError, ValueError, http.client.HTTPException) as e:
            failed = str(e) if isinstance(e, Unknown) else type(e).__name__
            break
    if missing:
        names = ", ".join(missing[:SHOWN]) + (f" and {len(missing) - SHOWN} more" if len(missing) > SHOWN else "")
        what = f"clip {names} is" if len(missing) == 1 else f"clips {names} are"
        if given:
            then = f"or another commit of the dataset with {flag} <commit>"
        elif flag != "-":
            them = "it" if len(missing) == 1 else "them"
            then = f"or a newer commit that has {them} with {flag} <commit> (docs/pinned-dependencies.md)"
        else:
            then = (
                f"or plan one stage at a newer commit with `{cli} launch <stage> --clip-id <uuid> --hf-dataset-rev "
                "<commit>`, or move the pin (docs/pinned-dependencies.md)"
            )
        return 1, (
            f"{what} not in {REPO} at {at} (huggingface.co): pick a clip of that revision (its clips: "
            f"{clips_page(revision)}) {then}: nothing launched"
        )
    if failed:
        return 0, (
            f"WARNING: cannot read the tree of {REPO} on huggingface.co ({failed}): {len(clips)} clip(s) not checked "
            f"at {at}; the runner checks the clip before it reads it"
        )
    n = len(clips)
    return 0, f"clips: {n} of {n} in {REPO} at {revision[:12]}{stale} (the Hub's tree, read without a token)"


def main(argv: list) -> int:
    if len(argv) < 4:
        print("usage: hf_clips.py <cli> <revision> <flag> <clip UUID>…", file=sys.stderr)
        return 2
    try:
        code, line = check(argv[0], argv[1], argv[2], argv[3:])
    except Exception as e:  # noqa: BLE001  (only a confirmed absence stops a plan; the runner checks the clip again)
        code, line = 0, f"WARNING: the clip check failed ({type(e).__name__}): the clips are not checked on the Hub"
    if line:
        print(line, file=sys.stdout if code else sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
