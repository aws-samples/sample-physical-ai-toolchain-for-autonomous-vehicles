"""pins/ for `pai pins`: the records, their users, deploys and upgrades, the one-source checks, the upstream's newest
(the internet, no AWS) and the deployed pins.env copies (read-only S3). No Click and no printing (docs/design/pins.md
D6)."""

from __future__ import annotations

import ast
import concurrent.futures
import datetime
import difflib
import fnmatch
import functools
import importlib.util
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from botocore.exceptions import BotoCoreError, ClientError

from pipeline_cli.core import contract, hints, mask, repo, runner
from pipeline_cli.core.aws import Aws, ReadOnlyError, code
from pipeline_cli.core.errors import BadKey, NotFound

KINDS = ("image", "pip", "git", "hf", "tool", "apt", "file", "lock", "other")
# What Dependabot cannot move, and the images (public ones before its pull request, NGC ones by hand)
OUTDATED_KINDS = ("git", "hf", "tool", "image")
DEPENDABOT = ".github/dependabot.yml"
# A Dependabot block for NGC would need an NGC key as a secret
NOT_DEPENDABOT = frozenset({"/pins/images/ngc"})
# Accepted findings of tools/vuln_scan.py; days before an entry's end that make it "expires soon"
TRIVYIGNORE, ACCEPT_SOON_DAYS = ".trivyignore.yaml", 60
# Dependabot reads these where they are ("/"): records() has them, they are no copy
ROOT_FILES = ("requirements.txt", "requirements-dev.txt", "pyproject.toml")
# If one exists, a block of that ecosystem lists "/". The actions and the pre-commit hooks stay pinned by commit in
# their own files
ROOT_READS = {"pip": ROOT_FILES, "github-actions": (".github/workflows",), "pre-commit": (".pre-commit-config.yaml",)}
# `show` looks for users here; `check` reads every file but ALLOWED
CODE = ("app.py", "Makefile", "stacks", "scripts", "bin", "containers", "pipeline_cli", "tools", ".github")
# D8 rule 2's allowlist: tests, docs (the READMEs too), the change log and licence records, pins/ itself (and every
# file a [lock] entry names)
ALLOWED = (
    "tests/",
    "docs/",
    "pins/",
    "CHANGELOG.md",
    "THIRD_PARTY_LICENSES.md",
    "README.md",
    # ported sources name the upstream commit they came from in their licence header (NOTICE)
    "scripts/alpamayo_export/pai_action_loop.cpp",
)
SKIP_DIRS = {
    ".git",
    ".venv",
    "node_modules",
    "cdk.out",
    "tmp",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}
RUNNER_DIRS = ("scripts/", "bin/", "containers/")  # D8 rule 3
# The pins.env copies: stack, where, (contract component, key), object (D2)
DEPLOYED = (
    ("PhysicalAiAutoBase", "gpu", ("artifacts", "bucket"), "code/scripts/pins.env"),
    ("PhysicalAiAutoIngest", "lake", ("datalake", "bucket"), "pipeline/ingest/pins.env"),
    ("PhysicalAiAutoSearch", "lake", ("datalake", "bucket"), "pipeline/search/pins.env"),
)
CARRIER = "PhysicalAiAutoBase"  # every launch compares its pins.env with the checkout (D4)
# A deploy is due only for the first (stacks/pins.py stale)
USES, UNUSED = "differs in pins it uses", "differs only in pins it does not use"
TIMEOUT = 15  # seconds per request
MAX_JSON = 1 << 20  # bytes of one API answer
MAX_TEXT = 2 << 20  # bytes: a larger file is not code
# The tools that publish GitHub releases (the vendor's page for the others)
RELEASES = {
    "UV_VERSION": "astral-sh/uv",
    "PIXI_VERSION": "prefix-dev/pixi",
    "YQ_VERSION": "mikefarah/yq",
    "LICHTBLICK_VERSION": "lichtblick-suite/lichtblick",
    "RUST_TOOLCHAIN": "rust-lang/rust",
    "GITLEAKS_VERSION": "gitleaks/gitleaks",
    "TRIVY_VERSION": "aquasecurity/trivy",
}
# Pins with an upgrade checklist of their own (the anchor in CHECKLIST_PAGE)
CHECKLIST_PAGE = "docs/pinned-dependencies.md"
CHECKLISTS = {
    **dict.fromkeys(
        (
            "ALPASIM_REF",
            "ALPASIM_PATCHES_BASE",
            "ALPASIM_PATCHES",
            "SCENE_EDIT_BASE",
            "ALPAGYM_REF",
            "ALPAGYM_ALPASIM_REF",
        ),
        "alpasim",
    ),
    **dict.fromkeys(("CURATOR_REF", "CURATOR_COMMIT", "CURATOR_CUDA_BASE"), "cosmos-curator"),
    **dict.fromkeys(("ESMINI_REF", "ESMINI_FMT_REF"), "esmini"),
    **dict.fromkeys(("COSMOS_FRAMEWORK_REF", "COSMOS3_WSM_LOCK"), "cosmos-framework"),
}
# Pins that move with another pin, so `status` recommends none of their own (fmt's newest release is not the gitlink
# that esmini records)
FOLLOWS = {"ESMINI_FMT_REF": "ESMINI_REF", "CURATOR_COMMIT": "CURATOR_REF", "CVAT_COMMIT": "CVAT_VERSION"}

_HEX = re.compile(r"(?<![0-9A-Za-z])(?:sha256:)?([0-9a-fA-F]{64}|[0-9a-fA-F]{40})(?![0-9A-Za-z])")
_REQ = re.compile(r"(?<![\w.-])([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]\s]*\])?==([A-Za-z0-9.+!_-]*[A-Za-z0-9])")
_ASSIGN = re.compile(r"\b([A-Z][A-Z0-9_]*)\s*=\s*['\"]?(?:\$\{([A-Z][A-Z0-9_]*):-)?([^\s'\"}]+)")
_PIN_WORD = re.compile(r"(?<![A-Za-z0-9_])PIN_[A-Z0-9_]*[A-Z0-9](?![A-Za-z0-9_])")
_PIN_KEY = re.compile(r"(?<=['\"])PIN_[A-Z0-9_]*[A-Z0-9](?=['\"])")
_PIN_USE = re.compile(r"\$\{?PIN_[A-Z0-9_]*[A-Z0-9]")
_TOLERANT = re.compile(r"\$\{PIN_[A-Z0-9_]*[A-Z0-9]:-\}")
_VERSION = re.compile(r"v?(\d+(?:\.\d+)+)")


class Offline(NotFound):
    """`outdated` reached no upstream."""


# --- the records --------------------------------------------------------------------------------------------------
def loader(root: Path = repo.ROOT):
    """stacks/pins.py of `root`, loaded by path. A pin file it cannot read is a BadKey, not a traceback."""
    try:
        if root == repo.ROOT:
            return repo.load("stacks/pins.py")
        spec = importlib.util.spec_from_file_location(
            f"pipeline_cli._pins_{abs(hash(str(root)))}", root / "stacks/pins.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except (ValueError, KeyError, OSError) as e:
        raise BadKey(f"pins/ does not load: {e}") from None


def _short(value) -> str:
    if isinstance(value, list):
        return " ".join(map(str, value))
    if isinstance(value, dict):
        return f"{len(value)} files: " + ", ".join(value)
    return str(value)


def row(rec, env: dict) -> dict:
    return {
        "name": rec.name,
        "kind": rec.kind,
        "value": rec.value,
        "source": rec.source,
        "dependabot": rec.ecosystem,
        "pin": f"PIN_{rec.name}" if f"PIN_{rec.name}" in env else None,
        "meta": rec.meta,
    }


def rows(mod, kind: str | None = None) -> list[dict]:
    """Every pin, or those of one kind. dependabot None: a person moves it, with `outdated`."""
    env = mod.env()
    return [row(r, env) for r in mod.records() if kind in (None, r.kind)]


def text_value(value, width: int = 0) -> str:
    s = _short(value)
    return s if not width or len(s) <= width else s[: width - 1] + "…"


def _first_sentence(text: str) -> str:
    """The first sentence of a comment (to a . or ; outside parentheses), without its asides unless it is only one."""
    depth, end = 0, len(text)
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")" and depth:
            depth -= 1
        elif ch in ".;" and not depth and text[i + 1 : i + 2] in ("", " "):
            end = i
            break
    first = text[:end].strip()
    short = first
    while (less := re.sub(r"\s*\([^()]*\)", "", short)) != short:
        short = less
    return short.strip(" ,:") or first


def _own_comment(said: list[str]) -> list[str]:
    """A pin's comment lines without the pins.toml '--- Title' group head above them. A comment that opens and closes
    with --- (a Dockerfile's) is the pin's own, and so is a head with nothing under it."""
    if not said or not said[0].startswith("---") or said[-1].endswith("---"):
        return said
    depth = 0
    for i, s in enumerate(said):
        depth += s.count("(") - s.count(")")
        if depth <= 0 and re.search(r"[.)]$|-{3,}$", s):
            return said[i + 1 :] or said
    return said


def notes(mod, names, root: Path = repo.ROOT) -> dict[str, dict]:
    """name → the comment above the pin in its pins/ file (say) and its first sentence (short). A comment above other
    pins too gives with, the pin directly under it, and no short: its first sentence names that pin."""
    files: dict[str, list[str]] = {}
    lines_of: dict[tuple[str, int], str] = {}
    want = []
    for r in mod.records():
        rel, _, at = r.source.rpartition(":")
        if at.isdigit():
            lines_of.setdefault((rel, int(at)), r.name)
            if r.name in names:
                want.append((r.name, rel, int(at)))
    out: dict[str, dict] = {}
    for name, rel, at in want:
        if rel not in files:
            files[rel] = (_text(root, rel) or "").splitlines()
        lines, said, under = files[rel], [], None
        for n in range(at - 1, 0, -1):
            s = lines[n - 1].strip()
            if not s or s.startswith("[") or (said and not s.startswith("#")):
                break
            if s.startswith("#"):
                said.append(s.lstrip("#").strip())
            else:
                under = lines_of.get((rel, n), under)  # the last one is directly under the comment
        said.reverse()
        if text := re.sub(r"^-{3,}\s*|\s*-{3,}$", "", " ".join(_own_comment(said))).strip():
            out[name] = {"say": text, "short": None if under else _first_sentence(text), "with": under}
    return out


def constants(mod) -> dict[str, list[str]]:
    """Each pin → the stacks/pins.py constants that read it."""
    out: dict[str, list[str]] = {}
    for const, pins in mod.constant_pins().items():
        for p in pins:
            out.setdefault(p, []).append(const)
    return out


def find(mod, name: str, root: Path = repo.ROOT):
    """The record of a pin's name (any case, PIN_ or not), a pip set's directory or a constant that reads one pin.
    NotFound with the closest names."""
    recs = {r.name: r for r in mod.records()}
    key = name.strip().upper().replace("-", "_").removeprefix("PIN_")
    for cand in (key, key + "_PIP"):
        if cand in recs:
            return recs[cand]
    by_const: dict[str, set[str]] = {}
    for pin, consts in constants(mod).items():
        for c in consts:
            by_const.setdefault(c, set()).add(pin)
    if len(by_const.get(key, ())) == 1:
        return recs[next(iter(by_const[key]))]
    close = difflib.get_close_matches(key, list(recs) + list(by_const), n=3)
    raise NotFound(
        f"no pin {name!r}"
        + (f" (did you mean {', '.join(close)}?)" if close else "")
        + f": {hints.cmd('pins list')} names them"
    )


# --- files --------------------------------------------------------------------------------------------------------
def files(root: Path, tops: tuple[str, ...] | None = None) -> list[str]:
    """The repository's files, not git-ignored (else every file but SKIP_DIRS), under `tops` when given."""
    out: list[str] = []
    if (root / ".git").exists():
        # not runner.capture: its child environment imports the whole CLI, and the pins-check git hook must run only
        # the files that the guard-files check names
        r = runner.git_read(
            ["-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"], timeout=60
        )
        if r.returncode == 0:
            out = sorted({p for p in r.stdout.split("\0") if p and (root / p).is_file()})
    if not out:
        for d, dirs, names in os.walk(root):
            dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and not x.startswith(".venv"))
            out += [Path(d, n).relative_to(root).as_posix() for n in names]
        out.sort()
    if tops:
        out = [p for p in out if any(p == t or p.startswith(t + "/") for t in tops)]
    return out


def _text(root: Path, rel: str) -> str | None:
    p = root / rel
    try:
        if p.is_symlink() or p.stat().st_size > MAX_TEXT:
            return None
        data = p.read_bytes()
    except OSError:
        return None
    if b"\0" in data[:8192]:
        return None
    return data.decode("utf-8", errors="replace")


def users(mod, rec, root: Path = repo.ROOT) -> list[tuple[str, list[int]]]:
    """The code files that read `rec`, with their lines. In a file that reads pins.env by the pins' own names
    (stacks/pins.py by_name), its quoted name counts too."""
    consts = constants(mod).get(rec.name, [])
    pats = [
        rf"(?<![A-Za-z0-9_])PIN_{rec.name}(?![A-Za-z0-9_])",
        rf"\bpin:{rec.name}\b",
        rf'"pin":\s*"{rec.name}"',
        rf"\$\{{{rec.name}\}}",
    ]
    if consts:
        pats.append(rf"\b(?:pins|stack_pins)\.(?:{'|'.join(consts)})\b")
    pat = re.compile("|".join(pats))
    named = re.compile("|".join([*pats, rf"[\"']{rec.name}[\"']"]))
    out = []
    for rel in files(root, (*CODE, "pins")):
        if rel == "stacks/pins.py" or (text := _text(root, rel)) is None:
            continue
        p = named if mod.by_name(rel) else pat
        if p.search(text):
            out.append((rel, [n for n, line in enumerate(text.splitlines(), 1) if p.search(line)]))
    return out


# --- what to deploy -----------------------------------------------------------------------------------------------
def _stack_ids(root: Path) -> dict[str, set[str]]:
    """stacks/<module>.py → the stack IDs that app.py makes from its classes."""
    tree = ast.parse((root / "app.py").read_text(encoding="utf-8"))
    classes = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("stacks."):
            for a in n.names:
                classes[a.asname or a.name] = n.module.removeprefix("stacks.").replace(".", "/") + ".py"

    def sid(a) -> str | None:
        if isinstance(a, ast.Constant) and isinstance(a.value, str):
            s = a.value
        elif isinstance(a, ast.JoinedStr) and a.values and isinstance(a.values[0], ast.Constant):
            s = str(a.values[0].value).rstrip("-")
        else:
            return None
        return s if re.fullmatch(r"[A-Z][A-Za-z0-9]+", s) else None

    out: dict[str, set[str]] = {}
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        seq = [n.func, *n.args]
        for i, a in enumerate(seq[:-1]):
            if isinstance(a, ast.Name) and a.id in classes:
                nxt = seq[i + 2] if i == 0 and len(seq) > 2 else seq[i + 1]
                if s := sid(nxt):
                    out.setdefault(classes[a.id], set()).add(s)
    return out


def stacks_for(mod, paths: list[str], root: Path = repo.ROOT) -> list[str]:
    """The stacks that ship or read these files. pins/cache.json and compose.json reach the runners and the desktop
    with PhysicalAiAutoBase."""
    ids = _stack_ids(root)
    texts = {f"stacks/{m}": (root / "stacks" / m).read_text(encoding="utf-8") for m in ids}
    shipped = {m: mod.SHIPPED.findall(t) for m, t in texts.items()}
    out: set[str] = set()
    for p in paths:
        if p in ("pins/cache.json", "pins/compose.json"):
            out.add(CARRIER)
        elif p.startswith("stacks/"):
            module = p.removeprefix("stacks/")
            if module in ids:
                out |= ids[module]
                continue
            dotted = "stacks." + module.removesuffix(".py").replace("/", ".")
            parent, _, leaf = dotted.rpartition(".")
            imp = re.compile(
                rf"\bfrom {re.escape(dotted)} import|\bimport {re.escape(dotted)}\b|"
                rf"\bfrom {re.escape(parent)} import [^\n]*\b{re.escape(leaf)}\b"
            )
            for m, t in texts.items():
                if imp.search(t):
                    out |= ids[m.removeprefix("stacks/")]
        else:
            for m, found in shipped.items():
                if any(p == d or p.startswith(d.rstrip("/") + "/") for pair in found for d in pair if d):
                    out |= ids[m.removeprefix("stacks/")]
    return [CARRIER, *sorted(out - {CARRIER})]


# --- show ---------------------------------------------------------------------------------------------------------
def _upstream(rec) -> str | None:
    m = rec.meta
    if rec.kind == "hf":
        return f"https://huggingface.co/{'datasets/' if m.get('type') == 'dataset' else ''}{m.get('repo')}"
    return m.get("repo") or m.get("url")


def steps(rec, gated: tuple | None = None) -> list[str]:
    """How to upgrade `rec`. gated: gated_by's (component, gate built), whose version is gated before the deploy."""
    m, src = rec.meta, rec.source.rsplit(":", 1)[0]
    up = _upstream(rec) or "its upstream"
    image = str(rec.value).split("@")[0]
    ngc = image.startswith("nvcr.io/")
    by_kind = {
        "image": [
            (
                f"`{hints.cmd('pins outdated', kind='image')}` reports a newer tag or a new digest of the tag. By "
                f"hand: `docker login nvcr.io`, then `docker buildx imagetools inspect {image}` (another tag: the "
                f"same with it), and put the index digest in its FROM line in {src} (keep the tag and the AS name)."
                if ngc
                else f"Dependabot (docker) opens the pull request: a new digest for the same tag, or a tag move "
                f"within its line ({DEPENDABOT}). By hand: `docker buildx imagetools inspect {image}` (another "
                f"tag: the same with it), and put the index digest in its FROM line in {src} (keep the tag and the "
                "AS name)."
            ),
            "Read the release notes"
            + (
                " and the licence on the image's NGC page: a new release can change it (THIRD_PARTY_LICENSES.md)."
                if ngc
                else "."
            ),
        ],
        "pip": [
            f"Dependabot (pip) bumps `<package>==<version>` in {src}, one pull request per package across the "
            f"sets. By hand: edit the line; keep the same package equal in the other sets "
            f"(`{hints.cmd('pins list', kind='pip')}`) unless a set holds it on purpose (its comment says why "
            f"and {DEPENDABOT} ignores it there).",
            "Read the release notes; a new dependency's licence goes into THIRD_PARTY_LICENSES.md.",
        ],
        "npm": [
            "Dependabot (npm) bumps pins/npm/package.json. By hand: edit the version there.",
            "Read the release notes.",
        ],
        "git": [
            f"Newest: `git ls-remote {up} HEAD 'refs/tags/*'` or `{hints.cmd('pins outdated', kind='git')}`.",
            "Read the upstream diff from the pinned commit to the new one: changed interfaces, the patches under "
            "scripts/patches/ that apply to this commit, the licence and NOTICE.",
            f"Put the full 40-hex commit in {src} (never a branch or a tag name; a tag stays in `tag =`).",
        ],
        "hf": [
            f"Newest: `{hints.cmd('pins outdated', kind='hf')}`, or the sha of https://huggingface.co/api/"
            f"{'datasets' if m.get('type') == 'dataset' else 'models'}/{m.get('repo')}/revision/main?expand=sha.",
            "Read what changed between the two commits on the Hub (Files and versions, History): the code a "
            "trust_remote_code load runs (modeling_*.py, configuration_*.py, the config's auto_map), the licence "
            "and the model card; a gated repository may ask for consent again, and its [[hf_gated]] payload must "
            "exist at the new commit.",
            f"Put the 40-hex commit in {src}.",
        ],
        "tool": [
            "A version and its sha256 change together: download the new release, read the vendor's checksum "
            f"file, `sha256sum` your download, and set both in {src} (the download stops on a mismatch).",
            "Read the release notes.",
        ],
        "apt": [
            "Read the exact version string from the repository's index (`apt-cache madison <package>` on the "
            "same OS image, or its Packages.gz) and set it in pins/pins.toml; a family (-dev, headers, the "
            "runtime) moves together."
        ],
        "file": [
            "Recompute the sha256 from the file at its pinned source (`sha256sum`; EMBED_TEXT_FILES: `python3 "
            "containers/search_runtime/pin.py files`). A file that is unpickled or run is checked before it is "
            "read: never drop the check."
        ],
        "lock": [
            f"Edit the input ({m.get('input') or 'the comments at the top of the lock'}) and regenerate: "
            f"`{m.get('command')}`"
            + (f" ({m['step']}: {', '.join(m.get('files', ()))})" if m.get("step") else "")
            + "; never edit the lock by hand. Read the lock's diff (new packages, their licences)."
        ],
        "other": ["Edit pins/pins.toml; the comment above the value says why it is that value."],
    }
    if rec.kind == "file" and m.get("index"):
        by_kind["file"] = [
            "A release index of pins/datasets/: write it again with the command that its _comment names (a read of "
            "the upstream), read its diff (a changed manifest is an upstream change), never edit it by hand."
        ]
    out = list(by_kind["npm" if rec.ecosystem == "npm" else rec.kind])
    if anchor := CHECKLISTS.get(rec.name):
        out.append(f"Checklist: {CHECKLIST_PAGE}#{anchor}.")
    if rec.meta.get("scope") == "ci":
        return out + [
            f"`{hints.cmd('dev test')}` and `{hints.cmd('pins check')}`; the pull request says that no "
            "stack needs a redeploy.",
            "No deploy: pins.env does not change, and the workflow runs of the pull request use the new value.",
        ]
    out.append(
        f"`{hints.cmd('dev test')}` and `{hints.cmd('pins check')}`; the pull request's Deploy section names the "
        "stacks to redeploy."
    )
    if gated:  # the deploy is the swap: a version canary first
        comp, gate = gated
        create, second = gate_commands(comp, gate)
        then = (
            f"`{second}` from the deployed commit"
            if gate
            else f"`{second}` and a batch of its scenes (the component has no gate)"
        )
        return out + [
            f"Candidate, gate, approve, then deploy: it is a pin of the component {comp} of your Flywheel "
            f"Spec. Commit it, then `{create}` and {then} (plans; the owner starts them), and deploy (below) "
            "only after the owner's `flywheel registry approve`."
        ]
    return out + ["Deploy (below), then run a stage that uses it once."]


def gate_commands(comp: str, built: bool) -> list[str]:
    """The plans of a version canary: the candidate, then its gate, or an AlpaSim launch without a gate."""
    return [
        hints.cmd(["flywheel", "candidate", "create"], comp),
        hints.cmd(["flywheel", "gate"], comp, candidate="RUN")
        if built
        else hints.cmd(["launch", "alpasim"], harness="RUN"),
    ]


def read_spec(mod) -> tuple[dict | None, str | None]:
    """(the settings' Flywheel Spec, why it does not read)."""
    fw = repo.load("scripts/flywheel/registry.py")
    try:
        path = fw.spec_path()
        return (fw.SPEC.load(path, mod) if path is not None else None), None
    except (ValueError, OSError) as e:  # SpecError is a ValueError
        return None, str(e)


def spec_component(mod, name: str, spec: dict | None = None) -> dict | None:
    """The Spec component whose pins hold this one (at most one), else None."""
    if spec is None:
        spec = read_spec(mod)[0]
    return next((c for c in (spec or {}).get("components", ()) if name in (c["pins"] or ())), None)


def gated_by(mod, name: str, spec: dict | None = None) -> tuple | None:
    """(component, gate built) when a run can override each of its pins (HARNESS_PINS) and it has no checkpoint. The
    gate is built for a component with a library whose pins are AlpaSim's."""
    table = repo.stages().HARNESS_PINS
    c = spec_component(mod, name, spec)
    if c and all(p in table for p in c["pins"]) and not c["checkpoint"]:
        return c["name"], bool(c["library"]) and {table[p][0] for p in c["pins"]} == {"alpasim"}
    return None


def cache_fill(rec, root: Path = repo.ROOT) -> tuple[str, list[str]]:
    """The fill after a change of a pins/cache.json pin, and the stacks whose grants name a tar key that it moves. The
    data-lake side fills in the data-lake region (docs/design/cache-fill.md D8). A pin of one image set gets that
    targeted fill: one build, no models."""
    data = json.loads((root / "pins/cache.json").read_text(encoding="utf-8"))
    lake = data.get("lake", {})

    def keys(side: dict) -> list[str]:
        return [k for k, m in side.get("models", {}).items() if isinstance(m, dict) and m.get("pin") == rec.name]

    def names(section) -> bool:
        return bool(re.search(rf'"pin:{re.escape(rec.name)}(?::[a-z_]+)?"', json.dumps(section)))

    for section, own in (("curator_images", "curator"), ("nurec_images", "nurec")):
        if names(data.get(section, {})):
            return hints.cmd(["cache", "fill"], fill=own), []
    built = [n for n, img in (data.get("images") or {}).items() if names(img)]
    if len(built) == 1 and not names({k: v for k, v in data.items() if k != "images"}):
        return hints.cmd(["cache", "fill"], fill=built[0]), []
    gpu, tars = keys(data), keys(lake)
    fill = hints.cmd(["cache", "fill"], models=",".join(gpu + tars) or None)
    if tars or names(lake):
        fill += " --src-region <data-lake-region>"
    if not tars:
        return fill, []
    ids = _stack_ids(root)
    calls = [m for m in ids if "lake_models(" in (root / "stacks" / m).read_text(encoding="utf-8")]
    return fill, sorted(s for m in calls for s in ids[m])


def built_images(mod, rec, root: Path = repo.ROOT) -> dict[str, list[str]]:
    """The pins/cache.json images that a change of `rec` builds again, each with the stacks that read its tag at
    synth time. An image takes its section's pins, the locks of `<NAME>_IMAGE_FILES` and their inputs' pip sets."""
    data = json.loads((root / "pins/cache.json").read_text(encoding="utf-8"))
    pip_set = f"pins/pip/{rec.meta.get('set')}/requirements.txt" if rec.kind == "pip" else None
    ids = _stack_ids(root)
    out = {}
    for name, img in (data.get("images") or {}).items():
        files = set(getattr(mod, f"{name.upper()}_IMAGE_FILES", {}).values())
        locks = [r for r in mod.records() if r.kind == "lock" and r.value in files]
        if (
            re.search(rf'"pin:{re.escape(rec.name)}(?::[a-z_]+)?"', json.dumps(img))
            or any(lk.name == rec.name for lk in locks)
            or (pip_set and any(pip_set in (_text(root, i) or "") for lk in locks if (i := lk.meta.get("input"))))
        ):
            mods = [m for m in ids if f"pins.{name}_image(" in (root / "stacks" / m).read_text(encoding="utf-8")]
            out[name] = sorted(s for m in mods for s in ids[m])
    return out


def show(mod, rec, root: Path = repo.ROOT) -> dict:
    """Everything `pins show` prints. A CI pin of pins/ci.toml has nothing to deploy or refresh."""
    env = mod.env()
    used = users(mod, rec, root)
    paths = [p for p, _ in used]
    same = [r.name for r in mod.records() if r.name != rec.name and r.value == rec.value]
    if rec.meta.get("scope") == "ci":
        deploy = {
            "stacks": [],
            "command": None,
            "deployed": None,
            "desktop": None,
            "desktop_reads": False,
            "cache": None,
            "copies": [],
        }
    else:
        copies = [stack for key, (stack, _) in mod.COPIES.items() if f"PIN_{rec.name}" in mod.uses(key, True)]
        fill, grants = cache_fill(rec, root) if "pins/cache.json" in paths else (None, [])
        images = built_images(mod, rec, root)
        if fill is None and len(images) == 1:  # a lock or pip set of one built image
            fill = hints.cmd(["cache", "fill"], fill=next(iter(images)))
        # The lake section of pins/cache.json reaches lake_cache_manifest.json of PhysicalAiAutoIngest
        moved = set(stacks_for(mod, paths, root)) | set(copies) | set(grants) | {s for v in images.values() for s in v}
        stacks = [CARRIER, *sorted(moved - {CARRIER})]
        desktop = [p for p in paths if p.startswith(mod.DESKTOP)]
        deploy = {
            "stacks": stacks,
            "command": hints.cmd(["infra", "deploy", *stacks]),
            "deployed": hints.cmd("pins deployed"),
            "desktop": hints.cmd("desktop refresh"),
            "desktop_reads": bool(desktop),
            "cache": fill,
            "copies": copies,
        }
    return {
        **row(rec, env),
        "upstream": _upstream(rec),
        "constants": constants(mod).get(rec.name, []),
        "same_value": same,
        "used_by": [{"path": p, "lines": lines} for p, lines in used],
        "deploy": deploy,
        "steps": steps(rec, gated_by(mod, rec.name) if rec.meta.get("scope") != "ci" else None),
    }


# --- check (D8 rules 2 and 3, the Dependabot blocks) --------------------------------------------------------------
def _locks(mod) -> set[str]:
    """Every file a [lock] entry names: the lock, its input and what its steps write."""
    return {
        p
        for r in mod.records()
        if r.kind == "lock"
        for p in (r.value, r.meta.get("input"), *r.meta.get("files", ()))
        if p
    }


def _allowed(rel: str, locks: set[str]) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return rel.startswith(ALLOWED) or rel in ALLOWED or rel in ROOT_FILES or rel in locks or name.startswith("NOTICE")


def _values(mod) -> tuple[dict, dict, dict]:
    """What rule 2 looks for: hex values and `<package>==<version>` anywhere, any other value only where it is set to
    its own name (NAME=value, NAME="${NAME:-value}")."""
    hexes: dict[str, set[str]] = {}
    reqs: dict[tuple[str, str], set[str]] = {}
    named: dict[tuple[str, str], str] = {}
    for r in mod.records():
        if r.kind == "lock" or r.source.rsplit(":", 1)[0] in ROOT_FILES:
            continue
        vals = (
            list(r.value.values()) if isinstance(r.value, dict) else r.value if isinstance(r.value, list) else [r.value]
        )
        for v in vals:
            if not isinstance(v, str):
                continue
            hx = [m.group(1).lower() for m in _HEX.finditer(v)]
            for h in hx:
                hexes.setdefault(h, set()).add(r.name)
            for m in _REQ.finditer(v):
                reqs.setdefault((_norm(m.group(1)), m.group(2)), set()).add(r.name)
            if not hx and not _REQ.fullmatch(v) and not isinstance(r.value, (list, dict)):
                named[(r.name, v)] = r.name
    # A release index is one record, but each scene's manifest sha256 in it is a pin too
    for fname, render in mod.DATASET_INDEXES.items():
        for scene, entry in json.loads(render())["scenes"].items():
            hexes.setdefault(entry["manifest_sha256"], set()).add(f"datasets/{fname} {scene}")
    return hexes, reqs, named


def _norm(pkg: str) -> str:
    return re.sub(r"[-_.]+", "-", pkg).lower()


def _code_lines(text: str):
    """(line number, line) of the lines that are not a comment on their own."""
    for n, line in enumerate(text.splitlines(), 1):
        s = line.lstrip()
        if s and not s.startswith(("#", "//")) or s.startswith("#!"):
            yield n, line


def dependabot_blocks(text: str) -> list[dict]:
    """The `updates` blocks of a dependabot.yml, read by the file's own shape so the CLI needs no YAML library.
    tests/test_dependabot.py compares it with PyYAML on the real file."""
    blocks: list[dict] = []
    in_dirs = None  # the indent of `directories:` while its items follow
    for raw in text.splitlines():
        line = re.sub(r"\s+#.*$", "", raw).rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if m := re.match(r"\s*-\s+package-ecosystem:\s*(.+)$", line):
            blocks.append({"ecosystem": _unquote(m.group(1)), "directories": [], "indent": line.index("package")})
            in_dirs = None
            continue
        if in_dirs is not None:
            if (m := re.match(r"\s*-\s+(.+)$", line)) and indent > in_dirs:
                blocks[-1]["directories"].append(_unquote(m.group(1)))
                continue
            in_dirs = None
        if not blocks or indent != blocks[-1]["indent"]:
            continue
        if m := re.match(r"\s*directory:\s*(.+)$", line):
            blocks[-1]["directories"].append(_unquote(m.group(1)))
        elif m := re.match(r"\s*directories:\s*(.*)$", line):
            if m.group(1).startswith("["):
                blocks[-1]["directories"] += [_unquote(x) for x in m.group(1).strip("[]").split(",") if x.strip()]
            else:
                in_dirs = indent
    return [{"ecosystem": b["ecosystem"], "directories": b["directories"]} for b in blocks]


def _unquote(s: str) -> str:
    s = s.strip()
    return s[1:-1] if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"" else s


def dependabot_dirs(root: Path) -> dict[str, str]:
    """pins/'s directories ("/pins/…") → the Dependabot ecosystem that reads them."""
    out = {}
    for d in sorted((root / "pins/images").glob("*/")):
        if f"/pins/images/{d.name}" in NOT_DEPENDABOT:
            continue
        if any("dockerfile" in p.name.lower() for p in d.iterdir()):
            out[f"/pins/images/{d.name}"] = "docker"
    for d in sorted((root / "pins/pip").glob("*/")):
        if (d / "requirements.txt").is_file():
            out[f"/pins/pip/{d.name}"] = "pip"
    if (root / "pins/npm/package.json").is_file():
        out["/pins/npm"] = "npm"
    return out


def check(root: Path = repo.ROOT) -> list[str]:
    """`pins check`'s findings, `path:line: what`: D8 rules 2 and 3, and the Dependabot blocks cover each directory of
    pins/ once and the root files (rule 5)."""
    try:
        mod = loader(root)
        mod.records()
        defined = set(mod.env()) | {"PIN_SOURCE_SHA256", "PIN__END"}
    except BadKey as e:
        return [str(e)]
    out: list[str] = []
    hexes, reqs, named = _values(mod)
    locks = _locks(mod)
    for rel in files(root):
        text = _text(root, rel)
        if text is None:
            continue
        if not _allowed(rel, locks):
            for n, line in enumerate(text.splitlines(), 1):
                for m in _HEX.finditer(line):
                    if (h := m.group(1).lower()) in hexes:
                        out.append(
                            f"{rel}:{n}: {m.group(1)[:12]}… is {_pins(hexes[h])}: read it from pins.env / "
                            "stacks/pins.py"
                        )
                for m in _REQ.finditer(line):
                    if (k := (_norm(m.group(1)), m.group(2))) in reqs:
                        out.append(f"{rel}:{n}: {m.group(0)} is in {_pins(reqs[k])}: install the set")
                for m in _ASSIGN.finditer(line):
                    if (m.group(2) in (None, m.group(1))) and (m.group(1), m.group(3)) in named:
                        out.append(f"{rel}:{n}: {m.group(1)}={m.group(3)} is pins/ {m.group(1)}: use $PIN_{m.group(1)}")
        if rel.startswith(RUNNER_DIRS):
            out += _rule3(rel, text, defined)
    out += _dependabot(root)
    return list(dict.fromkeys(out))


def _pins(names: set[str]) -> str:
    return "pins/ " + ", ".join(sorted(names))


def _rule3(rel: str, text: str, defined: set[str]) -> list[str]:
    """A shell file: every PIN_ word (comments too); a Python file: every quoted "PIN_…". Other files (the UI's
    JavaScript) have names of their own."""
    shell = rel.endswith(".sh") or text.startswith("#!") and "sh" in text.split("\n", 1)[0]
    words = _PIN_WORD if shell else _PIN_KEY if rel.endswith(".py") else None
    out = [
        f"{rel}:{n}: {w} is not a pin (pins.env has no such name)"
        for n, line in enumerate(text.splitlines(), 1)
        for w in (words.findall(line) if words else ())
        if w not in defined
    ]
    if shell:
        loaded = False
        for n, line in _code_lines(text):
            # A helper also sourced without pins.env defaults to an empty ${PIN_X:-} and checks the value before use
            loaded = loaded or "pins.env" in line or "desktop_pins_load" in line
            if (m := _PIN_USE.search(line)) and not loaded and not _TOLERANT.search(line):
                out.append(
                    f"{rel}:{n}: {m.group(0).lstrip('${')} is used before pins.env is loaded (load it first, "
                    'or `: "${PIN_X:?pins.env not loaded …}"` in a helper the runner sources)'
                )
                break
    return out


def _dependabot(root: Path) -> list[str]:
    path = root / DEPENDABOT
    if not path.is_file():
        return [f"{DEPENDABOT}: missing (every pins/ directory Dependabot reads needs its block)"]
    blocks = dependabot_blocks(path.read_text(encoding="utf-8"))
    out = []
    for d, eco in dependabot_dirs(root).items():
        hits = [b["ecosystem"] for b in blocks for p in b["directories"] if fnmatch.fnmatchcase(d, p.rstrip("/"))]
        if len(hits) != 1 or hits[0] != eco:
            out.append(
                f"{DEPENDABOT}: {d} is in {len(hits)} blocks ({', '.join(hits) or 'none'}), not in one {eco} block"
            )
    for b in blocks:
        for p in b["directories"]:
            if p.startswith("/pins") and not any(c in p for c in "*?[") and not (root / p.lstrip("/")).is_dir():
                out.append(f"{DEPENDABOT}: {p} ({b['ecosystem']}) is not a directory")
    for eco, paths in ROOT_READS.items():
        found = [p for p in paths if (root / p).exists()]
        if found and not any(b["ecosystem"] == eco and "/" in b["directories"] for b in blocks):
            out.append(f"{DEPENDABOT}: / is in no {eco} block (Dependabot reads {', '.join(found)} there)")
    return out


# --- outdated (the internet; no AWS) ------------------------------------------------------------------------------
def _https_opener() -> urllib.request.OpenerDirector:
    """urlopen's handlers for https only, so UnknownHandler refuses a URL or redirect of any other scheme."""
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


def _get_json(url: str):
    """One GET of a JSON object, else {'_http': code} or {'_error': why}; Offline when the host does not answer."""
    req = urllib.request.Request(url, headers={"User-Agent": "pai-pins-outdated", "Accept": "application/json"})
    try:
        with _https_opener().open(req, timeout=TIMEOUT) as r:
            body = r.read(MAX_JSON + 1)
    except urllib.error.HTTPError as e:
        return {"_http": e.code}
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise Offline(f"{url.split('/')[2]} did not answer ({getattr(e, 'reason', e)})") from None
    if len(body) > MAX_JSON:
        return {"_error": f"answer over {MAX_JSON >> 20} MiB"}
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return {"_error": "not JSON"}
    return data if isinstance(data, dict) else {"_error": "not a JSON object"}


def _host(url: str) -> str:
    return url.split("/")[2] if url.count("/") >= 2 else url


def _ls_remote(url: str) -> dict[str, str]:
    """ref → commit of HEAD and the tags (a tag's peeled ^{} commit)."""
    if not url.startswith("https://"):
        return {"_error": "not an https URL"}
    try:
        r = runner.capture(
            ["git", "ls-remote", url, "HEAD", "refs/tags/*"], {"GIT_TERMINAL_PROMPT": "0"}, timeout=TIMEOUT * 2
        )
    except runner.TimeoutExpired:
        raise Offline(f"{_host(url)} did not answer (git ls-remote {url}, {TIMEOUT * 2} s)") from None
    if r.returncode:
        err = (r.stderr.strip().splitlines() or ["failed"])[-1]
        if re.search(r"resolve host|Failed to connect|timed out|Network is unreachable", err):
            raise Offline(f"{_host(url)} did not answer (git ls-remote {url}: {err})")
        return {"_error": f"git ls-remote failed: {err}"}
    refs: dict[str, str] = {}
    for line in r.stdout.splitlines():
        sha, _, ref = line.partition("\t")
        if ref.endswith("^{}"):
            refs[ref[:-3]] = sha
        else:
            refs.setdefault(ref, sha)
    return refs


def _vkey(tag: str):
    m = _VERSION.fullmatch(tag)
    return tuple(int(x) for x in m.group(1).split(".")) if m else None


def _releases(refs: dict) -> tuple[dict[str, str], list[str]]:
    """The tags (name → commit) and the release tags among them, oldest first (no pre-release such as v1.3.0-rc1)."""
    tags = {ref.removeprefix("refs/tags/"): sha for ref, sha in refs.items() if ref.startswith("refs/tags/")}
    return tags, sorted((t for t in tags if _vkey(t)), key=_vkey)


def _github(repo: str) -> str | None:
    """owner/name of a github.com repository URL (None: another host)."""
    m = re.fullmatch(r"https://github\.com/([\w.-]+/[\w.-]+?)(?:\.git)?/?", repo or "")
    return m.group(1) if m else None


def _row(state: str, status: str, **seen) -> dict:
    """An upstream row. at: the pin's release or version, None at a commit of no release."""
    return {
        "state": state,
        "status": status,
        "latest": "-",
        "release": None,
        "head": None,
        "url": None,
        "compare": None,
        "at": None,
        "step": None,
        **seen,
    }


# YY.MM (26.10, 25.10-py3) or YY.0M.x (24.04.1). A semver with a minor of 10 to 12 (v20.10.0) is not one
_CALENDAR = re.compile(r"v?(?:1[7-9]|[2-9]\d)\.(?:0[1-9](?:\.\d+)?|1[0-2](?!\.\d))(?!\d)")


def _step(at: str | None, new: str | None, key=_vkey) -> str | None:
    """major, minor or patch from at to a newer new; in 0.x the minor is the major, as semver reads it. None when new
    is not higher, or for a calendar version: it says nothing about compatibility."""
    a, b = (key(v) if v else None for v in (at, new))
    if not a or not b or a[0] >= 1000 or any(_CALENDAR.match(v) for v in (at, new)):
        return None
    width = max(len(a), len(b))
    a, b = a + (0,) * (width - len(a)), b + (0,) * (width - len(b))
    if b <= a:
        return None
    i = next(n for n in range(width) if a[n] != b[n])
    return "major" if i == 0 or (i == 1 and a[0] == 0) else "minor" if i == 1 else "patch"


def _home(rec) -> str | None:
    """The upstream's own page from pins/, no read. None for an image (its row has the registry's page)."""
    if rec.kind == "tool":
        return f"https://github.com/{RELEASES[rec.name]}" if rec.name in RELEASES else None
    page = _upstream(rec) if rec.kind in ("git", "hf") else None
    return page.removesuffix(".git") if page and page.startswith("https://") else None


def _not_checked(data: dict, hint: str = "") -> dict | None:
    if "_http" in data:
        return _row("not-checked", f"not checked: HTTP {data['_http']}{hint}")
    if "_error" in data:
        return _row("not-checked", f"not checked: {data['_error']}")
    return None


def _git_row(rec, refs: dict) -> dict:
    """release: a newer release than the pin's. head: the pin is at no release and HEAD moved. Without the history a
    commit cannot be ordered against a tag, so the compare page is against the newest release (GitHub tells which is
    ahead), else HEAD."""
    if (bad := _not_checked(refs)) is not None:
        return bad
    tags, releases = _releases(refs)
    newest = releases[-1] if releases else None
    head = refs.get("HEAD", "")
    value = str(rec.value)
    meta_tag = rec.meta.get("tag")
    if meta_tag and tags.get(meta_tag) != value:
        meta_tag = None  # upstream has no such tag, or it names another commit
    pinned_tag = (
        meta_tag
        or (value if value in tags or _vkey(value) else None)
        or next((t for t in releases[::-1] if tags[t] == value), None)
    )
    gh = _github(rec.meta.get("repo", ""))
    latest = f"{newest} ({tags[newest][:12]})" if newest else "-"
    latest += f", HEAD {head[:12]}" if head else ""
    seen = {
        "latest": latest,
        "release": newest,
        "head": head[:12] or None,
        "url": f"https://github.com/{gh}/releases/tag/{newest}" if gh and newest else None,
        "at": pinned_tag,
    }
    if pinned_tag and newest and _vkey(pinned_tag) and _vkey(newest) > _vkey(pinned_tag):
        return _row(
            "release",
            f"newer release {newest}",
            **seen,
            compare=f"https://github.com/{gh}/compare/{pinned_tag}...{newest}" if gh else None,
            step=_step(pinned_tag, newest),
        )
    if not pinned_tag and head and value != head:
        return _row(
            "head",
            "HEAD has moved (no release tag at the pin)" + (f"; newest release {newest}" if newest else ""),
            **seen,
            compare=f"https://github.com/{gh}/compare/{value}...{newest or head}" if gh else None,
        )
    return _row("current", "current", **seen)


def _hf_row(rec, data: dict) -> dict:
    page = (
        f"https://huggingface.co/{'datasets/' if rec.meta.get('type') == 'dataset' else ''}"
        f"{rec.meta['repo']}/commits/main"
    )
    if (bad := _not_checked(data, " (gated or private: read it on the Hub)")) is not None:
        return {**bad, "url": page}
    sha = str(data.get("sha") or "")
    if not sha:
        return _row("not-checked", "not checked: no sha in the answer", url=page)
    same = sha == rec.value
    return _row(
        "current" if same else "head",
        "current" if same else "main has moved",
        latest=f"main {sha[:12]}",
        head=sha[:12],
        url=page,
    )


def _tool_row(rec, refs: dict) -> dict:
    """The tool's newest GitHub release against the pinned version."""
    if (bad := _not_checked(refs)) is not None:
        return bad
    releases = _releases(refs)[1]
    if not releases:
        return _row("not-checked", "not checked: no release tag")
    newest = releases[-1]
    seen = {
        "latest": newest,
        "release": newest,
        "url": f"https://github.com/{RELEASES[rec.name]}/releases/tag/{newest}",
        "at": str(rec.value),
    }
    if _vkey(newest) > (_vkey(str(rec.value)) or ()):
        return _row("release", f"newer release {newest}", **seen, step=_step(str(rec.value), newest))
    return _row("current", "current", **seen)


# [host/]repository:tag@sha256:digest (a pin of only a tag or a digest is part of another pin)
_IMAGE = re.compile(
    r"(?:(?P<host>[a-z0-9-]+(?:\.[a-z0-9-]+)+)/)?(?P<repo>[a-z0-9][a-z0-9._/-]*):(?P<tag>[\w][\w.-]*)"
    r"@(?P<digest>sha256:[0-9a-f]{64})"
)
# The anonymous pull token and v2 API of each registry. Public images only: a login answers 401, not checked
_REGISTRIES = {
    "docker.io": (
        "https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull",
        "https://registry-1.docker.io",
    ),
    "public.ecr.aws": ("https://public.ecr.aws/token/?scope=repository:{repo}:pull", "https://public.ecr.aws"),
    "nvcr.io": ("https://nvcr.io/proxy_auth?scope=repository:{repo}:pull", "https://nvcr.io"),
    "quay.io": ("https://quay.io/v2/auth?service=quay.io&scope=repository:{repo}:pull", "https://quay.io"),
    "ghcr.io": ("https://ghcr.io/token?service=ghcr.io&scope=repository:{repo}:pull", "https://ghcr.io"),
}
# An index (multi-platform) first, then a single manifest
_MANIFESTS = ", ".join(
    (
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    )
)
_TAG_PAGES = 20  # Link: rel="next" pages at most


def _image(value: str) -> tuple[str, str, str, str] | None:
    """(registry, repository, tag, digest); Docker Hub's short names get their namespace."""
    m = _IMAGE.fullmatch(value)
    if not m:
        return None
    host, name = m.group("host") or "docker.io", m.group("repo")
    if host == "docker.io" and "/" not in name:
        name = f"library/{name}"
    return host, name, m.group("tag"), m.group("digest")


def _http(url: str, headers: dict, method: str = "GET") -> tuple[int, dict, bytes]:
    """One https request: (status, headers, body). An HTTP error has no body; Offline when the host does not answer."""
    req = urllib.request.Request(url, method=method, headers={"User-Agent": "pai-pins-outdated", **headers})
    for attempt in (1, 2):
        try:
            with _https_opener().open(req, timeout=TIMEOUT) as r:
                return r.status, dict(r.headers), (r.read(MAX_JSON + 1) if method == "GET" else b"")
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt == 1:  # the rate limit of anonymous reads: wait once
                wait = str((e.headers or {}).get("Retry-After") or "")
                time.sleep(min(int(wait), 10) if wait.isdigit() else 2)
                continue
            return e.code, dict(e.headers or {}), b""
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise Offline(f"{url.split('/')[2]} did not answer ({getattr(e, 'reason', e)})") from None
    return 429, {}, b""


def _registry_read(value: str) -> dict:
    """The repository's tags and the digest that the pin's tag names now. An anonymous pull token; nothing is pulled."""
    host, name, tag, _ = _image(value)
    if host not in _REGISTRIES:
        return {"_error": f"no lookup for the registry {host}"}
    auth, api = _REGISTRIES[host]
    status, _, body = _http(auth.format(repo=name), {"Accept": "application/json"})
    if status != 200:
        return {"_http": status}
    try:
        token = json.loads(body).get("token") or json.loads(body).get("access_token")
    except (json.JSONDecodeError, UnicodeDecodeError, AttributeError):
        token = None
    if not token:
        return {"_error": "no pull token in the answer"}
    bearer = {"Authorization": f"Bearer {token}"}
    tags: list[str] = []
    url: str | None = f"{api}/v2/{name}/tags/list?n=1000"
    for _ in range(_TAG_PAGES):
        status, head, body = _http(url, {**bearer, "Accept": "application/json"})
        if status != 200:
            return {"_http": status}
        try:
            page = json.loads(body).get("tags") or []
        except (json.JSONDecodeError, UnicodeDecodeError, AttributeError):
            return {"_error": "the tag list is not JSON"}
        tags += [t for t in page if isinstance(t, str)]
        nxt = re.search(r'<([^>]+)>;\s*rel="next"', head.get("Link") or head.get("link") or "")
        if not nxt:
            break
        url = urllib.parse.urljoin(api, nxt.group(1))
    status, head, _ = _http(f"{api}/v2/{name}/manifests/{tag}", {**bearer, "Accept": _MANIFESTS}, method="HEAD")
    digest = (head.get("Docker-Content-Digest") or head.get("docker-content-digest")) if status == 200 else None
    return {"tags": tags, "digest": digest}


def _tag_key(tag: str) -> tuple[str, tuple[int, ...]]:
    """The tag's shape and numbers: only tags of one shape compare (3.12-slim with 3.13-slim, not 3.12.7-slim)."""
    parts = re.findall(r"\d+|\D+", tag)
    return "".join("#" if p.isdigit() else p for p in parts), tuple(int(p) for p in parts if p.isdigit())


def _image_page(host: str, name: str) -> str | None:
    if host == "docker.io":
        return f"https://hub.docker.com/{'_/' + name[8:] if name.startswith('library/') else 'r/' + name}/tags"
    if host == "public.ecr.aws":
        return f"https://gallery.ecr.aws/{name}"
    if host == "nvcr.io":
        org, *team, image = name.split("/")
        return f"https://catalog.ngc.nvidia.com/orgs/{org}/{'teams/' + team[0] + '/' if team else ''}containers/{image}"
    if host == "quay.io":
        return f"https://quay.io/repository/{name}?tab=tags"
    return None


def _image_row(rec, data: dict) -> dict:
    """release: a tag of the same shape with higher numbers (also the newest of the pin's own line: 7.4.6 beside
    8.12.0). head: no newer tag, but the pinned tag names another digest now (a rebuild)."""
    host, name, tag, digest = _image(str(rec.value))
    page = _image_page(host, name)
    if bad := _not_checked(data, " (a login: read the registry's page)" if data.get("_http") == 401 else ""):
        return {**bad, "url": page, "at": tag}
    shape, nums = _tag_key(tag)
    newer = sorted(
        (t for t in data["tags"] if _tag_key(t)[0] == shape and _tag_key(t)[1] > nums), key=lambda t: _tag_key(t)[1]
    )
    now = data.get("digest")
    rebuilt = f"the tag {tag} names another digest now ({now[7:19]}): a rebuild" if now and now != digest else ""
    if newer:
        line = [t for t in newer if nums and _tag_key(t)[1][0] == nums[0]]
        status = f"newer tag {newer[-1]}" + (f", in its own line {line[-1]}" if line and line[-1] != newer[-1] else "")
        return _row(
            "release",
            status + (f"; {rebuilt}" if rebuilt else ""),
            latest=newer[-1],
            release=newer[-1],
            url=page,
            at=tag,
            step=_step(tag, newer[-1], key=lambda t: _tag_key(t)[1]),
        )
    if rebuilt:
        return _row("head", rebuilt, latest=f"{tag} ({now[7:19]})", head=now[7:19], url=page, at=tag)
    return _row("current", "current" if now else "current (the tag's digest not read)", latest=tag, url=page, at=tag)


def _hf_api(rec) -> str:
    """The Hub's URL for main. Without expand=sha the answer is the whole file tree (megabytes for a dataset)."""
    api = "datasets" if rec.meta.get("type") == "dataset" else "models"
    return f"https://huggingface.co/api/{api}/{rec.meta['repo']}/revision/main?expand=sha"


def _lookup(rec) -> tuple[str, str] | None:
    """(kind, URL) of a record's one upstream read; None: no lookup."""
    if rec.kind == "git" and rec.meta.get("repo"):
        return "git", rec.meta["repo"]
    if rec.kind == "hf" and rec.meta.get("repo"):
        return "hf", _hf_api(rec)
    if rec.kind == "tool" and rec.name in RELEASES:
        return "tool", f"https://github.com/{RELEASES[rec.name]}"
    if rec.kind == "image" and _image(str(rec.value)):
        return "image", str(rec.value)
    return None


def _fetch(job: tuple[str, str]) -> dict:
    """One upstream read. An upstream that does not answer is this job's error only."""
    kind, url = job
    try:
        return {"hf": _get_json, "image": _registry_read}.get(kind, _ls_remote)(url)
    except Offline as e:
        return {"_error": str(e), "_offline": True}


def outdated(mod, kind: str | None = None) -> list[dict]:
    """The pins against their upstream's newest, one read per upstream. Offline raises only when no upstream answers.
    A pin with a hold (pins.toml `hold = "<why>"`) is current, so no upgrade is asked of it."""
    recs = [
        r
        for r in mod.records()
        if r.kind in ((kind,) if kind else OUTDATED_KINDS) and (r.kind != "image" or _image(str(r.value)))
    ]
    keys = [_lookup(r) for r in recs]
    jobs = list(dict.fromkeys(k for k in keys if k))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        got = dict(zip(jobs, pool.map(_fetch, jobs)))
    if got and all(d.get("_offline") for d in got.values()):
        raise Offline(next(iter(got.values()))["_error"])
    rowers = {"git": _git_row, "hf": _hf_row, "tool": _tool_row, "image": _image_row}

    def upstream(r, k) -> dict:
        row = rowers[k[0]](r, got[k]) if k else _row("no-lookup", "no upstream lookup (the vendor's page)")
        if r.meta.get("hold") and row["state"] in ("release", "head"):
            row = {**row, "state": "current", "status": f"held: {r.meta['hold']} (upstream: {row['status']})"}
        return row

    return [
        {
            "name": r.name,
            "kind": r.kind,
            "pinned": text_value(r.value),
            **upstream(r, k),
            "hold": r.meta.get("hold"),
            "repo": _home(r),
            "source": r.source,
        }
        for r, k in zip(recs, keys)
    ]


# --- deployed (S3, read-only session) -----------------------------------------------------------------------------
def _object(aws: Aws, where: str, bucket: str, key: str, denied_is_missing: bool = True) -> str | None:
    """An object's first MiB as text, None when missing (or denied, with denied_is_missing)."""
    try:
        body = aws.client("s3", where).get_object(Bucket=bucket, Key=key, Range="bytes=0-1048575")["Body"].read()
    except Exception as e:  # noqa: BLE001
        if code(e) in ("NoSuchKey", "404", "NotFound") or (denied_is_missing and code(e) in ("403", "AccessDenied")):
            return None
        raise
    return body.decode("utf-8", errors="replace")


def deploys(aws: Aws, stacks: list[str]) -> list[dict]:
    """The `infra deploy` plans of these stacks, one per region: bin/deploy.sh deploys every stack it is given in one
    region. The data lake's stacks go in --src-region."""
    lake = repo.load("bin/lib/checklist.py").DATA_LAKE_STACKS
    split = aws.src_region != aws.region
    by: dict[str, list[str]] = {}
    for s in stacks:
        by.setdefault(aws.src_region if s in lake else aws.region, []).append(s)
    return [
        {"region": r, "stacks": ss, "command": hints.cmd(["infra", "deploy", *ss], region=r if split else None)}
        for r, ss in by.items()
    ]


def deployed(aws: Aws, mod) -> list[dict]:
    """Each pins.env copy against the checkout's (D4). A deploy is due only for a copy that is missing or differs in
    pins that its readers use (USES). A USES row can name no pin: pins/ changed where pins.env does not show it.
    CARRIER's row also says whether the launches stop and whether the desktop needs a refresh."""
    buckets = {
        ("gpu", "artifacts"): contract.find(aws, "artifacts", "bucket", "gpu"),
        ("lake", "datalake"): contract.find(aws, "datalake", "bucket", "lake"),
    }
    search = contract.find(aws, "search", "vector-bucket-name", "lake") if buckets[("lake", "datalake")] else None
    out = []
    for stack, where, (comp, _), key in DEPLOYED:
        r = {
            "stack": stack,
            "region": aws.region_of(where),
            "key": key,
            "status": "",
            "differs": [],
            "deploy": deploys(aws, [stack])[0]["command"],
        }
        bucket = buckets[(where, comp)]
        if not bucket or (stack == "PhysicalAiAutoSearch" and not search):
            out.append({**r, "status": "not deployed", "deploy": None})
            continue
        text = _object(aws, where, bucket, key)
        if text is None:
            out.append({**r, "status": "missing (deployed before pins/)"})
            continue
        folder = key.rpartition("/")[0]
        beside = functools.cache(lambda f, b=bucket, w=where, d=folder: _object(aws, w, b, f"{d}/{f}"))
        state, names = mod.stale(key, text, stack == CARRIER, beside)  # the desktop reads code/scripts/ only
        if stack == CARRIER:
            launches = mod.stale(key, text, beside=beside)[0]
            r |= {
                "launches_stop": launches in ("uses", "missing"),
                "desktop": hints.cmd("desktop refresh") if state == "uses" else None,
            }
        status = {"same": "same", "missing": "missing (deployed before pins/)", "uses": USES, "unused": UNUSED}[state]
        out.append(
            {**r, "status": status, "differs": names, "deploy": r["deploy"] if state in ("uses", "missing") else None}
        )
    return out


def stale_copies(rows: list[dict]) -> bool:
    return any(r["status"] == USES or r["status"].startswith("missing") for r in rows)


_ENV_LINE = re.compile(r"(PIN_[A-Z0-9_]+)='([^'\n]*)'")


def copy_view(aws: Aws, mod, n: int) -> dict:
    """One pins.env copy of DEPLOYED by its index, so no other bucket or key can be asked for. A line that differs
    has the checkout's value. An AccessDenied raises: it is not a missing copy."""
    if isinstance(n, bool) or not isinstance(n, int) or not 0 <= n < len(DEPLOYED):
        raise BadKey(f"a pins.env copy is 0 to {len(DEPLOYED) - 1} (the stacks of the Deployed table)")
    stack, where, (comp, name), key = DEPLOYED[n]
    bucket = contract.find(aws, comp, name, where)
    if not bucket or (
        stack == "PhysicalAiAutoSearch" and not contract.find(aws, "search", "vector-bucket-name", where)
    ):
        raise NotFound(f"{stack} is not deployed: no pins.env copy")
    text = _object(aws, where, bucket, key, denied_is_missing=False)
    if text is None:
        raise NotFound(f"{key} is missing: {stack} was deployed before pins/")
    want = {**mod.env(), "PIN_SOURCE_SHA256": mod.source_sha256()}
    lines, seen = [], set()
    for raw in text.splitlines():
        line = {"text": mask.for_terminal(raw)}
        if (m := _ENV_LINE.fullmatch(raw)) and m.group(1) != "PIN__END":
            seen.add(m.group(1))
            if want.get(m.group(1)) != m.group(2):
                line["checkout"] = mask.for_terminal(want[m.group(1)]) if m.group(1) in want else None
        lines.append(line)
    return {
        "stack": stack,
        "region": aws.region_of(where),
        "key": key,
        "lines": lines,
        "absent": sorted(set(want) - seen),
    }


# --- status: deployed, upstream, recommended and Dependabot in one read --------------------------------------------
LICENCES = "THIRD_PARTY_LICENSES.md"  # then the NOTICE files: the licence records an upgrade checks


def _slug(rec) -> str | None:
    """owner/name of the GitHub repository of a git or tool pin."""
    return RELEASES.get(rec.name) if rec.kind == "tool" else _github(rec.meta.get("repo", ""))


def _licence(slug: str | None, release: str, texts: list[tuple[str, str]], name: str = "") -> str:
    """A pointer to an upstream's licence record, no judgement: the first line that names the pin (`NAME`), else its
    github.com address, else its owner/name."""
    pats = [(f"`{name}`", re.compile(rf"`{re.escape(name)}`"))] if name else []
    if slug:
        pats += [
            (slug, re.compile(p, re.I))
            for p in (rf"github\.com/{re.escape(slug)}(?![\w-])", rf"(?<![\w.-]){re.escape(slug)}(?![\w-])")
        ]
    for what, found in pats:
        for rel, text in texts:
            for n, line in enumerate(text.splitlines(), 1):
                if found.search(line):
                    return f"{rel}:{n} names {what}: read its licence at {release} against it"
    if not slug:
        return f"read its licence and its row in {LICENCES}"
    return f"no row names {slug}: read its licence and add its row"


def _licence_texts(root: Path) -> list[tuple[str, str]]:
    """THIRD_PARTY_LICENSES.md, then the NOTICE files (the root's first)."""
    notices = sorted(
        (p for p in files(root) if p.rsplit("/", 1)[-1].startswith("NOTICE")), key=lambda p: (p.count("/"), p)
    )
    return [(rel, t) for rel in (LICENCES, *notices) if (t := _text(root, rel)) is not None]


def _gate(mod, name: str, spec: dict | None) -> dict | None:
    """What the Flywheel Spec asks of its pin: a version canary before the deploy (gated_by), else the registry check
    after it."""
    c = spec_component(mod, name, spec)
    if c is None:
        return None
    gated = gated_by(mod, name, spec)
    if gated is None:
        return {
            "component": c["name"],
            "overridable": False,
            "built": False,
            "commands": [hints.cmd("flywheel registry check")],
        }
    return {"component": gated[0], "overridable": True, "built": gated[1], "commands": gate_commands(*gated)}


def _recommend(aws: Aws, mod, rec, row: dict, spec: dict | None, texts: list, root: Path) -> dict:
    """A newer release with what its upgrade needs. show() scans every file, so only for these few rows."""
    dep = show(mod, rec, root)["deploy"]
    stacks = dep["stacks"]
    return {
        "name": rec.name,
        "kind": rec.kind,
        "pinned": row["pinned"],
        "release": row["release"],
        "url": row["url"],
        "compare": row["compare"],
        "licence": _licence(_slug(rec), row["release"], texts, rec.name),
        "gate": _gate(mod, rec.name, spec),
        "with": [{"name": r.name, "source": r.source} for r in mod.records() if FOLLOWS.get(r.name) == rec.name],
        "stacks": stacks,
        "deploy": deploys(aws, stacks),
        "desktop": dep["desktop"] if dep["desktop_reads"] else None,
        "cache": dep["cache"],
        "show": hints.cmd(["pins", "show"], rec.name),
    }


def accepted_findings(text: str) -> list[dict]:
    """The entries of a .trivyignore.yaml, read by the file's own shape so the CLI needs no YAML library.
    tests/test_cli_pins.py compares it with PyYAML on the real file."""
    out: list[dict] = []
    for raw in text.splitlines():
        line = re.sub(r"\s+#.*$", "", raw).rstrip()
        if m := re.match(r"\s*-\s+id:\s*(\S+)$", line):
            out.append({"id": _unquote(m.group(1)), "expired_at": None})
        elif out and (m := re.match(r"\s+expired_at:\s*(\S+)$", line)):
            out[-1]["expired_at"] = _unquote(m.group(1))
    return out


def security(root: Path = repo.ROOT, today: datetime.date | None = None) -> dict:
    """`pins status`'s Security part, offline. The scan reports an expired finding again."""
    path = root / TRIVYIGNORE
    today = today or datetime.date.today()
    rows: list[dict] = []
    for e in accepted_findings(path.read_text(encoding="utf-8")) if path.is_file() else []:
        try:
            days = (datetime.date.fromisoformat(e["expired_at"]) - today).days
        except (TypeError, ValueError):
            days = None
        state = (
            "no end"
            if days is None
            else "expired"
            if days < 0
            else "expires soon"
            if days <= ACCEPT_SOON_DAYS
            else "accepted"
        )
        rows.append({**e, "days_left": days, "state": state})
    return {
        "accepted": rows,
        "error": None if path.is_file() else f"{TRIVYIGNORE} is missing",
        "pages": ["docs/pinned-dependencies.md#known-vulnerabilities"],
        "scan": [
            "python3 -I tools/vuln_scan.py fetch-trivy /tmp/trivy-bin",
            "python3 -I tools/vuln_scan.py pins --trivy /tmp/trivy-bin/trivy",
        ],
    }


def status(aws: Aws, mod, kind: str | None = None, upstream: bool = True, root: Path = repo.ROOT) -> dict:
    """`pins status` in one read. A part that cannot be read has its error, and the others still show."""
    try:
        dep = {"rows": deployed(aws, mod), "error": None}
    except (BotoCoreError, ClientError, ReadOnlyError) as e:  # no credentials, AccessDenied; a bug still raises
        dep = {"rows": [], "error": f"not read: {code(e) or type(e).__name__}"}
    up = {
        "releases": [],
        "heads": [],
        "not_checked": [],
        "current_pins": [],
        "current": 0,
        "no_lookup": 0,
        "error": None,
    }
    rows: list[dict] = []
    if not upstream:
        up["error"] = "not checked"
    else:
        try:
            rows = outdated(mod, kind)
        except Offline as e:
            up["error"] = f"not checked: offline? {e}"
    lists = {"release": "releases", "head": "heads", "not-checked": "not_checked", "current": "current_pins"}
    for r in rows:
        if r["state"] in lists:
            up[lists[r["state"]]].append({**r, "follows": FOLLOWS.get(r["name"])})
        if r["state"] in ("current", "no-lookup"):
            up[r["state"].replace("-", "_")] += 1
    spec, spec_error = read_spec(mod)
    # A Spec pin's moved head gets its gate too, for when its compare page shows a release ahead
    up["heads"] = [
        {**r, "gate": (g := _gate(mod, r["name"], spec)), "show": hints.cmd(["pins", "show"], r["name"]) if g else None}
        for r in up["heads"]
    ]
    recs = {r.name: r for r in mod.records()}
    texts = _licence_texts(root) if up["releases"] else []
    counts: dict[str, int] = {}
    for r in recs.values():
        if r.ecosystem:
            counts[r.ecosystem] = counts.get(r.ecosystem, 0) + 1
    path = root / DEPENDABOT
    return {
        "deployed": dep,
        "upstream": up,
        "recommended": [
            _recommend(aws, mod, recs[r["name"]], r, spec, texts, root) for r in up["releases"] if not r["follows"]
        ],
        "dependabot": {
            "pins": counts,
            "note": "the public images, pip and npm are moved by Dependabot pull requests; review each with "
            f"`{hints.cmd(['pins', 'show'], 'NAME')}`",
            "blocks": dependabot_blocks(path.read_text(encoding="utf-8")) if path.is_file() else [],
            "error": None if path.is_file() else f"{DEPENDABOT} is missing",
        },
        "security": security(root),
        "spec_error": spec_error,
    }
