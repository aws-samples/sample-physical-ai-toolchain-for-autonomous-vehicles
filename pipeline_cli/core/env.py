"""Region and profile: flag > shell > .env > the profile's region (D8).

.env is the repo root's, or DOTENV=<path> (/dev/null: none). It may set only DOTENV_KEYS: other lines are ignored.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

from pipeline_cli.core import repo

REGION_RE = re.compile(r"[a-z]{2}(-gov)?-[a-z]+-[0-9]")
PROFILE_RE = re.compile(r"[A-Za-z0-9._@+-]{1,64}")
DOTENV_KEYS = {
    "AWS_PROFILE": PROFILE_RE,
    "AWS_REGION": REGION_RE,
    "AWS_DEFAULT_REGION": REGION_RE,
    "REGION": REGION_RE,
    "SRC_REGION": REGION_RE,
}
REGION_KEYS = ("REGION", "AWS_REGION", "AWS_DEFAULT_REGION")  # the scripts read REGION first


class EnvError(ValueError):
    """A region or profile the CLI cannot use."""


@dataclass(frozen=True)
class Env:
    region: str | None
    src_region: str | None
    profile: str | None

    def child(self) -> dict[str, str]:
        """What a launcher gets: REGION, SRC_REGION and AWS_PROFILE when set."""
        pairs = {"REGION": self.region, "SRC_REGION": self.src_region, "AWS_PROFILE": self.profile}
        return {k: v for k, v in pairs.items() if v}

    def lake(self) -> Env:
        """The same with REGION set to the data-lake region."""
        return replace(self, region=self.src_region)


def parse_dotenv(text: str) -> tuple[dict[str, str], list[str]]:
    """KEY=VALUE lines → the kept keys and why each other line went."""
    out, bad = {}, []
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = re.fullmatch(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)", line)
        if not m:
            bad.append(f"line {n}: not KEY=VALUE")
            continue
        k, v = m.group(1), m.group(2).strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            v = v[1:-1]
        if k not in DOTENV_KEYS:
            bad.append(f"line {n}: {k} is not read (only {', '.join(DOTENV_KEYS)})")
        elif not DOTENV_KEYS[k].fullmatch(v):
            bad.append(f"line {n}: {k} is not a {'profile name' if k == 'AWS_PROFILE' else 'region name'}")
        else:
            out[k] = v
    return out, bad


def read_dotenv(environ: Mapping[str, str]) -> dict[str, str]:
    path = environ.get("DOTENV") or str(repo.ROOT / ".env")
    if path == os.devnull:
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return {}
    values, bad = parse_dotenv(text)
    for b in bad:
        print(f"{path}: {b}: ignored", file=sys.stderr)
    return values


def profile_region(profile: str | None) -> str | None:
    """The profile's region from the AWS config files (botocore; no API call)."""
    import botocore.session

    try:
        return botocore.session.Session(profile=profile).get_config_variable("region") or None
    except Exception as e:  # noqa: BLE001  a missing profile reads as no region; the error names it
        raise EnvError(f"AWS profile {profile!r}: {e}") from e


def _first(*maps_and_keys: tuple[Mapping[str, str], tuple[str, ...]]) -> str | None:
    for values, keys in maps_and_keys:
        for k in keys:
            if values.get(k):
                return values[k]
    return None


def resolve(
    region: str | None = None,
    src_region: str | None = None,
    profile: str | None = None,
    environ: Mapping[str, str] | None = None,
    lookup: Callable[[str | None], str | None] = profile_region,
) -> Env:
    """The flags (None = not given) over the shell (environ) over .env over the profile's region."""
    environ = os.environ if environ is None else environ
    dot = read_dotenv(environ)
    flags = {"REGION": region, "SRC_REGION": src_region, "AWS_PROFILE": profile}
    # A region of the flag or the shell drops all the .env's region keys, but not its SRC_REGION.
    prof = _first((flags, ("AWS_PROFILE",)), (environ, ("AWS_PROFILE",)), (dot, ("AWS_PROFILE",)))
    reg = _first((flags, REGION_KEYS), (environ, REGION_KEYS), (dot, REGION_KEYS)) or lookup(prof)
    src = _first((flags, ("SRC_REGION",)), (environ, ("SRC_REGION",)), (dot, ("SRC_REGION",))) or reg
    if not reg:
        raise EnvError("no region: pass --region")
    for name, value, pattern in (
        ("region", reg, REGION_RE),
        ("src region", src, REGION_RE),
        ("profile", prof, PROFILE_RE),
    ):
        if value and not pattern.fullmatch(value):
            raise EnvError(f"{name} {value!r} is not a {'profile' if pattern is PROFILE_RE else 'region'} name")
    return Env(region=reg, src_region=src, profile=prof)
