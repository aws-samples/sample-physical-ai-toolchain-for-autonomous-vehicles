#!/usr/bin/env python3
"""The setup checks (the CLI's setup and the Checks of its ui) and the reader of the -c gates of pai.toml and cdk.json.

The texts and next steps live only here: bin/setup.sh and bin/preflight.sh print the lines, and the ui makes its
fixes from them. No AWS call: the scripts pass their AWS reads on stdin as facts. The CLI passes the settings
(PAI_CONTEXT_JSON), so it parses no TOML and runs with any python3, 3.9 included.

python3 -I bin/lib/checklist.py …
  checklist|gates|lake <region> <src_region> [<cdk.json>] < facts
      "<SECTION|PASS|WARN|SKIP|FAIL|DETAIL>\t<text>" lines. "next: / then: <command>" details are commands to copy.
  lake-tars              the tar key of each default data-lake model
  context [<cdk.json>]   "<gate>\t<on|off|invalid>". A wrong pai.toml: its error on stderr, exit 1.
  launch-plan <spec>     "<repos for net_check.sh --repos, or ->\t<plain call 0|1>". Run it in the launch's
                         environment: HF_REPOS_SOME_INPUTS reads it.
  launch <region> <spec> <network 0|1> <what> < facts     the check before a billed launch: lines on stderr, exit 0
                         to go, 1 to stop
  changes                "<gate>\t<stacks>\t<SSM name>\t<what it adds>\t<0|1>" for bin/deploy.sh
  <spec>: hf|ngc|stage|org/name, comma separated. <cdk.json>: only its context.

Facts: tab separated, one per line. No line: the read failed. A failed list: name * (stack: status ERROR).
  stack <region> <name> <status>, param <region> <name>, secret hf|ngc|lake-hf set|placeholder|unknown|missing,
  object gpu|lake <prefix or tar key> 0|1, marker <key>@<rev>, lakemarker <key>@<rev>, local <tool> 0|1,
  captionimage <image> present|missing|norepo|unknown|other (other: not in the region's ECR. "- none": no caption
  job), replication <regions> <filters> ("-": no rule. No filter: all repos.), quota <code> <value> (empty: unread),
  net|repos <exit code> then netline|reposline
"""

from __future__ import annotations

import json
import os
import re
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# By path: -I puts no repository on sys.path
CLI = runpy.run_path(str(ROOT / "pipeline_cli/core/repo.py"))["cli_name"]()
NS = "/pai-auto/"
REGION_RE = re.compile(r"[a-z]{2}(-gov)?-[a-z]+-[0-9]")
REPO_RE = re.compile(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+")  # as bin/lib/net_check.sh --repos
# As report_stack in bin/lib/checks.sh. In CLEANUP_IN_PROGRESS the update is done and only old resources go.
UP = {
    "CREATE_COMPLETE",
    "UPDATE_COMPLETE",
    "UPDATE_ROLLBACK_COMPLETE",
    "IMPORT_COMPLETE",
    "UPDATE_COMPLETE_CLEANUP_IN_PROGRESS",
}
FRESH = "docs/runbooks/fresh-account-setup.md"


def _read(rel: str) -> str:
    try:
        return (ROOT / rel).read_text()
    except OSError:
        return ""


_PINS: dict = {}


def _pins() -> dict:
    """stacks/pins.py, loaded once (Python 3.11 or newer: tomllib)."""
    if not _PINS:
        _PINS.update(runpy.run_path(str(ROOT / "stacks/pins.py")))
    return _PINS


def _cache_manifest() -> dict:
    """The shared cache list (stacks/pins.py cache_manifest), or {} if it cannot be read."""
    try:
        return _pins()["cache_manifest"]()
    except (OSError, ValueError, KeyError):
        return {}


def _lake_manifest() -> dict:
    """The data-lake list (stacks/pins.py lake_manifest), or {} if it cannot be read."""
    try:
        return _pins()["lake_manifest"]()
    except (OSError, ValueError, KeyError, ImportError):
        return {}


def _stacks_sh() -> tuple[dict[str, str], tuple[str, ...], frozenset[str], frozenset[str]]:
    """The stack gates (empty: the default set), standing-cost, data-lake and network stacks of bin/lib/stacks.sh."""
    text = _read("bin/lib/stacks.sh")

    def words(name: str) -> list[str]:
        m = re.search(rf'^{name}="([^"]*)"', text, re.M)
        return (m.group(1) if m else "").split()

    gates = dict(w.split(":", 1) for w in words("PAI_STACK_GATES") if ":" in w)
    return (
        gates,
        tuple(words("PAI_STANDING_COST_STACKS")),
        frozenset(words("PAI_DATA_LAKE_STACKS")),
        frozenset(words("PAI_NETWORK_STACKS")),
    )


STACK_GATES, STANDING_COST, DATA_LAKE_STACKS, NETWORK_STACKS = _stacks_sh()
# The default-set stacks that an off() gate removes (app.py)
OFF_STACKS = {"PhysicalAiAutoOps": "ops"}
# In the default set while a caption path runs (caption_paths)
LAKE_STACK = "PhysicalAiAutoLakeCacheFill"
LAKE_HINT = "a data lake in another region: --src-region / SRC_REGION"
UNREAD_LIST = "stacks/pins.py of pins/cache.json, with Python 3.11 or newer"
# The boolean gates of app.py and their defaults (flag() and ctx_bool: off, off(): on)
BOOL_GATES = {
    **{n: False for n in re.findall(r'\b(?:flag|ctx_bool)\("(\w+)"', _read("app.py"))},
    **{n: True for n in re.findall(r'\boff\("(\w+)"', _read("app.py"))},
}
# Gate → (the stacks that read it, its SSM marker, what it adds). A deploy of one without the gate removes the feature,
# and infra deploy cannot infer it. The first stack writes the marker (stacks/ssm_contract.py). PhysicalAiAutoDataLake
# reads anonymise, recordings and datasetImport too: the restricted bucket's read denies exempt their ingest roles only
# while they are on (stacks/storage.py READER_GATES).
CHANGES = {
    "anonymise": (
        ("PhysicalAiAutoIngest", "PhysicalAiAutoDataLake"),
        "ingest/anonymise-job-queue",
        "the anonymisation queue",
    ),
    "autoCaption": (("PhysicalAiAutoIngest",), "ingest/caption-job-queue", "the auto-caption queue"),
    "captionTags": (("PhysicalAiAutoIngest",), "ingest/caption-tags", "the caption job's search tags"),
    "recordings": (
        ("PhysicalAiAutoIngest", "PhysicalAiAutoDataLake"),
        "ingest/recording-job-queue",
        "the recording queue",
    ),
    "datasetImport": (
        ("PhysicalAiAutoIngest", "PhysicalAiAutoDataLake"),
        "ingest/dataset-import-job-queue",
        "the dataset import queue",
    ),
    "dataLakeRead": (
        ("PhysicalAiAutoBase", "PhysicalAiAutoGpuBatch", "PhysicalAiAutoDesktop", "PhysicalAiAutoOrchestration"),
        "base/data-lake-clips-bucket",
        "the data lake read",
    ),
    "desktopTrigger": (("PhysicalAiAutoDesktop",), "desktop-trigger", "the desktop's launch permissions"),
    "desktopBedrock": (("PhysicalAiAutoDesktop",), "desktop/bedrock-models", "the desktop's Bedrock models"),
    "searchTags": (("PhysicalAiAutoSearch",), "search/tags-function-name", "the Bedrock tag enrichment"),
}


_CONFIG: dict = {}


def config() -> dict:
    """stacks/config.py, loaded once (tomllib only to read a pai.toml)."""
    if not _CONFIG:
        _CONFIG.update(runpy.run_path(str(ROOT / "stacks/config.py")))
    return _CONFIG


def context(path: Path | None = None) -> dict:
    """The effective settings, or only the context of the cdk.json at path ({} if unreadable).

    ValueError (one line) when pai.toml is wrong."""
    if path is None:
        return config()["effective"](ROOT)
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    c = doc.get("context") if isinstance(doc, dict) else None
    return c if isinstance(c, dict) else {}


def setting(name: str, value: object = True) -> str:
    """The pai.toml line of a context key: "[stages.curate] enabled = true"."""
    return config()["line"](name, value)


def label(name: str) -> str:
    """The pai.toml name of a context key: "[stages.curate] enabled"."""
    return config()["label"](name)


def settings_rows(error: str | None) -> list[tuple[str, str, list[str]]]:
    """The pai.toml rows of setup and preflight, with the deployment keys that cdk.json still holds."""
    cfg = config()
    path = cfg["config_path"](ROOT)
    left = sorted(cfg["deployment_keys"](cfg["cdk_json_context"](ROOT)))
    show, init = f"next: {CLI} config show", f"next: {CLI} config init"
    if error:
        return [("FAIL", f"{error} (synth fails)", [show])]
    if not path.exists() and left:
        return [
            (
                "WARN",
                f"no pai.toml, and cdk.json holds deployment settings ({', '.join(left)}): they win over pai.toml; "
                f"{CLI} config init writes pai.toml, then move them into it",
                [init],
            )
        ]
    if not path.exists():
        return [("SKIP", f"no pai.toml: every setting has its default ({cfg['EXAMPLE']} lists them)", [init])]
    rows = [("PASS", f"pai.toml: the deployment settings ({path})", [])]
    if left:
        rows.append(
            (
                "WARN",
                f"cdk.json still holds deployment settings ({', '.join(left)}): they win over pai.toml; "
                "delete them from its context once pai.toml has them",
                [show],
            )
        )
    return rows


def is_set(ctx: dict, name: str) -> bool:
    return ctx.get(name) not in (None, "")


def caption_paths(ctx: dict) -> list[str]:
    """The caption paths on, by app.py AUTO_CAPTION and HYPERPOD_CAPTIONS. Each makes PhysicalAiAutoLakeCacheFill."""
    lake = gate(ctx, "hyperpodLake") == "on" or is_set(ctx, "hyperpodLakeBucket")
    on = {"autoCaption": gate(ctx, "autoCaption") == "on", "hyperpod": gate(ctx, "hyperpod") == "on" and lake}
    return [p for p, yes in on.items() if yes]


def gate(ctx: dict, name: str) -> str:
    """on / off / invalid (the synth fails), by ctx_bool of app.py. Unset: the app.py default."""
    v = ctx.get(name)
    if v is None or v == "":
        return "on" if BOOL_GATES.get(name) else "off"
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, str) and v.lower() in ("true", "false"):
        return "on" if v.lower() == "true" else "off"
    return "invalid"


def gpu_types(ctx: dict) -> list[tuple[str, str, tuple[str, ...]]]:
    """(stack, lake or gpu, instance types) of each GPU Batch queue that these settings deploy."""
    c = runpy.run_path(str(ROOT / "stacks/constants.py"))
    transfer = ctx.get("transferBatchTypes") or c["TRANSFER_BATCH_TYPES"]
    if isinstance(transfer, str):  # -c takes a comma list
        transfer = transfer.split(",")
    ingest = (c["CAPTION_BATCH_TYPES"] if gate(ctx, "autoCaption") == "on" else ()) + (
        c["ANONYMISE_BATCH_TYPES"] if gate(ctx, "anonymise") == "on" else ()
    )
    rows = [
        ("PhysicalAiAutoIngest", "lake", ingest),
        ("PhysicalAiAutoSearch", "lake", c["EMBED_BATCH_TYPES"] if gate(ctx, "search") == "on" else ()),
        ("PhysicalAiAutoGpuBatch", "gpu", (*c["SCENE_BATCH_TYPES"], *(t.strip() for t in transfer))),
    ]
    return [(s, side, tuple(dict.fromkeys(types))) for s, side, types in rows if types]


GPU_TYPES_UNREAD = "could not read the instance types of each region (ec2:DescribeInstanceTypeOfferings)"


def gpu_types_row(stack: str, region: str, missing: str) -> str:
    c = runpy.run_path(str(ROOT / "stacks/constants.py"))
    lost = set(missing.split(", "))
    if stack == "PhysicalAiAutoGpuBatch" and not lost & set(c["SCENE_BATCH_TYPES"]):
        left = [t for t in c["TRANSFER_BATCH_TYPES"] if t not in lost]
        if left:
            return (
                f"{region} does not offer {missing}, which {stack} needs: its deploy would fail. Set batch_types = "
                f"{json.dumps(left)} under [stages.transfer] in pai.toml"
            )
    return (
        f"{region} does not offer {missing}, which {stack} needs: its deploy would fail. Choose a region with G6, G6e "
        "and G7e instances, for example us-east-1, us-east-2, us-west-2 or eu-central-1"
    )


_STAGES: dict = {}
_HF_REPOS: dict = {}
_HF_SOME: dict = {}


def _stages() -> dict:
    """STAGES, HF_REPOS and HF_REPOS_SOME_INPUTS of stacks/sfn_runner/stages.py, read once."""
    if not _STAGES:
        g = runpy.run_path(str(ROOT / "stacks/sfn_runner/stages.py"))
        _STAGES.update(g["STAGES"])
        _HF_REPOS.update(g["HF_REPOS"])
        _HF_SOME.update(g["HF_REPOS_SOME_INPUTS"])
    return _STAGES


# --- Facts ------------------------------------------------------------------------------------------------------------
class Facts:
    def __init__(self, lines):
        self.stacks: dict[tuple[str, str], str] = {}
        self.params: set[tuple[str, str]] = set()
        self.secrets: dict[str, str] = {}
        self.objects: dict[tuple[str, str], bool] = {}
        self.markers: set[str] = set()
        self.lake_markers: set[str] = set()
        self.caption_image: tuple[str, str] | None = None
        self.replication: list[tuple[list[str], list[str]]] | None = None
        self.local: dict[str, bool] = {}
        self.roles: dict[str, bool] = {}
        self.quotas: dict[str, int | None] = {}
        self.gpu_types_unread = False
        self.gpu_types: list[tuple[str, str, str]] = []  # (stack, region, the types that the region does not offer)
        self.net: int | None = None
        self.net_lines: list[str] = []
        self.repos: int | None = None
        self.repos_lines: list[str] = []
        for raw in lines:
            f = raw.rstrip("\n").split("\t")
            k, a = f[0], f[1:]
            if k == "stack" and len(a) == 3:
                self.stacks[(a[0], a[1])] = a[2]
            elif k == "param" and len(a) == 2:
                self.params.add((a[0], a[1].removeprefix(NS)))
            elif k == "secret" and len(a) == 2:
                self.secrets[a[0]] = a[1]
            elif k == "object" and len(a) == 3:
                self.objects[(a[0], a[1])] = a[2] == "1"
            elif k == "marker" and len(a) == 1:
                self.markers.add(a[0])
            elif k == "lakemarker" and len(a) == 1:
                self.lake_markers.add(a[0])
            elif k == "captionimage" and len(a) == 2:
                self.caption_image = (a[0], a[1])
            elif k == "replication" and a[:1] == ["-"]:
                self.replication = self.replication or []
            elif k == "replication" and len(a) in (1, 2):
                filters = a[1].split(",") if len(a) == 2 else []
                self.replication = [*(self.replication or []), (a[0].split(","), [x for x in filters if x])]
            elif k == "local" and len(a) == 2:
                self.local[a[0]] = a[1] == "1"
            elif k == "role" and len(a) == 2:
                self.roles[a[0]] = a[1] == "1"
            elif k == "gputypes" and a == ["unread"]:
                self.gpu_types_unread = True
            elif k == "gputypes" and len(a) == 3:
                self.gpu_types.append((a[0], a[1], a[2]))
            elif k == "quota" and len(a) == 2:
                self.quotas[a[0]] = int(float(a[1])) if re.fullmatch(r"\d+(\.\d+)?", a[1]) else None
            elif k == "net" and len(a) == 1 and a[0].isdigit():
                self.net = int(a[0])
            elif k == "netline":
                self.net_lines.append("\t".join(a))
            elif k == "repos" and len(a) == 1 and a[0].isdigit():
                self.repos = int(a[0])
            elif k == "reposline":
                self.repos_lines.append("\t".join(a))

    def stack(self, region: str, name: str) -> str | None:
        """The state. None if absent, ERROR if the list failed."""
        if (region, "*") in self.stacks:
            return "ERROR"
        return self.stacks.get((region, name))

    def param(self, region: str, name: str) -> bool | None:
        """Is the contract name (after /pai-auto/) there? None if the list failed."""
        return None if (region, "*") in self.params else (region, name) in self.params


class Run:
    """The input of one check. gpu and lake are the regions."""

    def __init__(self, facts: Facts, ctx: dict, gpu: str, lake: str, error: str | None = None):
        self.f, self.ctx, self.gpu, self.lake, self.error = facts, ctx, gpu, lake, error

    def region(self, stack: str) -> str:
        return self.lake if stack.split("-", 1)[0] in DATA_LAKE_STACKS else self.gpu

    def up(self, stack: str) -> bool:
        return self.f.stack(self.region(stack), stack) in UP

    def stack_row(self, stack: str, missing: str = "SKIP", region: str | None = None) -> tuple[str, str]:
        """The same text as report_stack in bin/lib/checks.sh: the ui's fixes match these lines."""
        r = region or self.region(stack)
        st = self.f.stack(r, stack)
        if st == "ERROR":
            return "FAIL", f"{stack} ({r}): list-stacks failed (permissions or region?)"
        if st is None:
            return missing, f"{stack} ({r}): not deployed"
        if st == "UPDATE_ROLLBACK_COMPLETE":
            return "WARN", f"{stack} ({r}): {st} — the last update rolled back"
        if st in UP:
            return "PASS", f"{stack} ({r}): {st}"
        return ("WARN" if st.endswith("_IN_PROGRESS") else "FAIL"), f"{stack} ({r}): {st}"

    def deploy(self, stack: str) -> str:
        return f"{CLI} infra deploy {stack} --region {self.region(stack)}"

    def on(self, name: str) -> bool:
        return gate(self.ctx, name) == "on"

    def secret(self, key: str) -> str:
        """ok / bad / placeholder / unknown / missing for hf or ngc: the net check first, else the version count.

        Exit 4 (network) can also carry a token FAIL line: a key that it names is bad, whichever exit code wins.
        """
        net = self.f.net
        if net == 0:
            return "ok"
        if net in (3, 4):
            failed = " ".join(x for x in self.f.net_lines if re.match(r"\s*FAIL\s+(secret|token):", x)).lower()
            hit = {"hf": bool(re.search(r"\bhf\b|hugging ?face", failed)), "ngc": "ngc" in failed}
            licence = any(re.match(r"\s*FAIL\s+licence:", x) for x in self.f.net_lines)
            # A FAIL line that names neither key makes both bad. So does exit 3 with no line, but not exit 3 with a
            # licence FAIL line: then the token was accepted.
            if hit[key] or (not any(hit.values()) and (failed or (net == 3 and not licence))):
                return "bad"
            if net == 3:
                return "ok"
        st = self.f.secrets.get(key, "missing")
        return "ok" if st == "set" else st


Row = tuple[str, str, list[str]]  # (level, text, detail lines: "next: …" / "then: …" / text)

LABEL = {"hf": ("HF token", "the HF token"), "ngc": ("NGC API key", "the NGC key")}


def _secrets_needed(run: Run, keys: tuple[str, ...], title: str) -> list[Row]:
    """The credential and network warnings of a GPU stage. Base / GPU has the fix."""
    bad = [k for k in keys if run.secret(k) in ("bad", "placeholder", "missing")]  # unknown: unread, say nothing
    rows: list[Row] = []
    if bad:
        what = bad[0] if len(bad) == 1 else "all"
        rows.append(
            (
                "WARN",
                f"{title} needs {' and '.join(LABEL[k][1] for k in bad)} (see Base / GPU)",
                [f"next: {CLI} secrets set {what} --region {run.gpu}"],
            )
        )
    if run.f.net == 4:
        rows.append(("WARN", f"{title}: the network check failed (see Tokens and network)", []))
    return rows


# --- Features ---------------------------------------------------------------------------------------------------------
def _account(run: Run) -> tuple[list[Row], bool]:
    rows, done = [], True
    for r in dict.fromkeys((run.gpu, run.lake)):
        level, msg = run.stack_row("CDKToolkit", "FAIL", r)
        boot = f"npx cdk bootstrap aws://$(aws sts get-caller-identity --query Account --output text)/{r}"
        rows.append((level, msg, [] if level == "PASS" else [f"next: {boot}"]))
        done = done and run.f.stack(r, "CDKToolkit") in UP
    if run.f.gpu_types_unread:  # same text as bin/preflight.sh
        rows.append(("WARN", GPU_TYPES_UNREAD, []))
    for missing in run.f.gpu_types:
        rows.append(("FAIL", gpu_types_row(*missing), ["docs/runbooks/gpu-quota-blocked.md"]))
        done = False
    od, spot = run.f.quotas.get("L-DB2E81BA"), run.f.quotas.get("L-3819A6DF")
    if (od or 0) >= 16 or (spot or 0) >= 16:
        code, v = ("L-DB2E81BA", od) if (od or 0) >= 16 else ("L-3819A6DF", spot)
        rows.append(
            (
                "PASS",
                f"G/VT {'on-demand' if code == 'L-DB2E81BA' else 'Spot'} ({code}) = {v} (>= 16: one "
                "g6e.4xlarge: NuRec / AlpaSim / desktop)",
                [],
            )
        )
    elif od is None or spot is None:
        code = "L-DB2E81BA" if od is None else "L-3819A6DF"
        rows.append(("WARN", f"G/VT quota ({code}): could not read (service-quotas:GetServiceQuota)", []))
    else:  # same text as bin/preflight.sh
        rows.append(
            (
                "FAIL",
                f"no G-family capacity: request L-DB2E81BA or L-3819A6DF >= 16 in {run.gpu} (Stages 5-8 cannot launch)",
                [
                    f"next: aws service-quotas request-service-quota-increase --region {run.gpu} --service-code ec2 "
                    "--quota-code L-DB2E81BA --desired-value 16",
                    "docs/runbooks/gpu-quota-blocked.md",
                ],
            )
        )
    return rows, done


def _base(run: Run) -> tuple[list[Row], bool]:
    rows: list[Row] = []
    # With a caption path the synth refuses lakeCacheFill off, so Cache fill names the setting, not a deploy that
    # fails. A network stack is in every region, and in none in attach mode ([network] vpc_id).
    default = [
        (s, r)
        for s, g in STACK_GATES.items()
        if not g
        and not (s in OFF_STACKS and gate(run.ctx, OFF_STACKS[s]) == "off")
        and not (s == LAKE_STACK and (not caption_paths(run.ctx) or gate(run.ctx, "lakeCacheFill") == "off"))
        and not (s in NETWORK_STACKS and is_set(run.ctx, "vpcId"))
        for r in (dict.fromkeys((run.gpu, run.lake)) if s in NETWORK_STACKS else (run.region(s),))
    ]
    missing = [(s, r) for s, r in default if run.f.stack(r, s) is None]
    for s, r in default:
        level, msg = run.stack_row(s, "FAIL", r)
        if level not in ("PASS", "FAIL") or (level == "FAIL" and (s, r) not in missing):
            rows.append((level, msg, [f"next: {CLI} infra deploy {s} --region {r}"] if level == "FAIL" else []))
    if missing:
        nxt = [f"next: {CLI} infra deploy --region {run.gpu}"] if any(r == run.gpu for _, r in missing) else []
        lake = {s for s, r in missing if r == run.lake != run.gpu}
        if lake - {LAKE_STACK}:
            nxt.append(f"next: {run.deploy('PhysicalAiAutoIngest')}")
        # It does not depend on PhysicalAiAutoIngest
        if LAKE_STACK in lake:
            nxt.append(f"next: {run.deploy(LAKE_STACK)}")
        # secrets set writes LakeHfToken of another region only with --src-region. Add it only while LakeHfToken
        # waits for its value: a set one stops the command (exit 3) before it writes the new region's secrets.
        waits = LAKE_STACK in lake or run.f.secrets.get("lake-hf") not in (None, "set")
        src = f" --src-region {run.lake}" if run.lake != run.gpu and waits else ""
        rows.insert(
            0,
            (
                "FAIL",
                "default stacks not deployed: " + ", ".join(f"{s} ({r})" for s, r in missing),
                nxt + [f"then: {CLI} secrets set all --region {run.gpu}{src}"],
            ),
        )
    elif not rows:
        regions = " / ".join(dict.fromkeys((run.gpu, run.lake)))
        rows.append(
            (
                "PASS",
                f"default stacks: all {len({s for s, _ in default})} stacks of the default set are deployed "
                f"({regions})",
                [],
            )
        )
    if run.up("PhysicalAiAutoBase"):
        for k in ("hf", "ngc"):
            label, st = LABEL[k][0], run.secret(k)
            cmd = f"{CLI} secrets set {k} --region {run.gpu}"
            if st == "ok":
                rows.append(
                    (
                        "PASS",
                        f"{label} set" + (" and accepted (net check)" if run.f.net in (0, 3) else " after deploy"),
                        [],
                    )
                )
            elif st == "placeholder":  # same text as bin/preflight.sh
                rows.append(("FAIL", f"{label} still holds the generated placeholder — run: {cmd}", [f"next: {cmd}"]))
            elif st == "bad":
                rows.append(("FAIL", f"{label} not accepted (see Tokens and network) — run: {cmd}", [f"next: {cmd}"]))
            elif st == "missing":
                rows.append(
                    (
                        "FAIL",
                        f"{label}: no such secret in PhysicalAiAutoBase ({run.gpu}) — redeploy PhysicalAiAutoBase",
                        [f"next: {run.deploy('PhysicalAiAutoBase')}"],
                    )
                )
            else:
                rows.append(("WARN", f"{label}: could not read whether it is set (list-secret-version-ids failed)", []))
    if run.f.net == 4:
        rows.append(
            (
                "FAIL",
                f"network: the GPU subnets ({run.gpu}) cannot reach a host the runs need (see Tokens and network)",
                ["docs/design/network-attach.md"],
            )
        )
    return rows, not missing and all(run.f.stack(r, s) in UP for s, r in default)


def _net(run: Run) -> tuple[list[Row], bool]:
    """The lines of bin/lib/net_check.sh as they are. Indented lines are details."""
    only = "the HF token and NGC key were checked for the generated placeholder only"
    if run.f.net is None:
        return [("SKIP", f"net check: bin/lib/net_check.sh is not in this checkout: {only}", [])], True
    if run.f.net == 5:
        nxt = [f"next: {run.deploy('PhysicalAiAutoBase')}"] if run.up("PhysicalAiAutoBase") else []
        return [("SKIP", f"net check: not deployed or not invokable (exit 5): {only}", nxt)], True
    rows: list[Row] = []
    for line in run.f.net_lines:
        if m := re.match(r"\s*(PASS|WARN|SKIP|FAIL)\s+(.*\S)", line):
            rows.append((m.group(1), m.group(2), []))
        elif line.strip() and rows:
            # Only this file makes commands to copy: a next: / then: of net_check stays text.
            d = line.strip()
            rows[-1][2].append(f"net check: {d}" if re.match(r"(next|then):", d) else d)
    if run.f.net not in (0, 3, 4) or not rows:
        rows.append(("WARN", f"net check: ended with exit {run.f.net}: {only}", []))
    return rows, True


def _cache(run: Run) -> tuple[list[Row], bool]:
    """The GPU and data-lake sides of the shared cache fill (docs/design/cache-fill.md D1)."""
    rows = _gpu_cache(run) + _lake_rows(run)
    return rows, all(r[0] in ("PASS", "SKIP") for r in rows)


def _gpu_cache(run: Run) -> list[Row]:
    stack = "PhysicalAiAutoCacheFill"
    if not run.on("cacheFill") and not run.up(stack):
        return [
            (
                "SKIP",
                "Cache fill off: GPU runs fill the shared cache themselves on first use "
                f"({setting('cacheFill')} adds the CodeBuild fill)",
                [f"next: {run.deploy(stack)}", f"then: {CLI} cache fill --region {run.gpu}"],
            )
        ]
    level, msg = run.stack_row(stack, "WARN")
    if level != "PASS":
        return [(level, msg, [f"next: {run.deploy(stack)}"])]
    rows: list[Row] = [(level, msg, [])]
    if run.f.param(run.gpu, "cache-fill/project-name") is False:
        rows.append(
            (
                "WARN",
                f"{stack} ({run.gpu}): SSM contract missing cache-fill/project-name — redeploy {stack}",
                [f"next: {run.deploy(stack)}"],
            )
        )
    rows += _secrets_needed(run, ("hf",), "Cache fill")
    manifest = _cache_manifest()
    want = [k for k in manifest.get("default_models", [])]
    have = [k for k in want if f"{k}@{manifest['models'][k]['revision']}" in run.f.markers]
    if ("gpu", "cache-fill/markers/") not in run.f.objects:
        rows.append(("WARN", "cache: could not list cache-fill/markers/ in the artifacts bucket (s3:ListBucket)", []))
    elif len(have) < len(want):
        rows.append(
            (
                "WARN",
                f"cache: default models not filled yet: {', '.join(k for k in want if k not in have)}",
                [f"next: {CLI} cache fill --region {run.gpu}"],
            )
        )
    else:
        rows.append(("PASS", f"cache: the {len(want)} default models are filled (pins/cache.json)", []))
    return rows


def _lake_rows(run: Run) -> list[Row]:
    """The data-lake side of the cache fill. A model is filled when its marker and its tar are there.

    (docs/design/cache-fill.md D2, D4, D12)"""
    stack, r, paths = LAKE_STACK, run.lake, caption_paths(run.ctx)
    if not paths and not run.up(stack):
        return [
            (
                "SKIP",
                f"data-lake fill off: no caption path runs ([stages.captions] enabled = false, no HyperPod captions), so "
                f"the app makes no {stack}",
                [],
            )
        ]
    if paths and gate(run.ctx, "lakeCacheFill") == "off":
        return [
            (
                "FAIL",
                f"pai.toml turns lakeCacheFill off while a caption path runs ({', '.join(paths)}): the synth refuses "
                f"it; set {setting('lakeCacheFill')} in pai.toml",
                [],
            )
        ]
    level, msg = run.stack_row(stack, "WARN")
    if level != "PASS":
        return [(level, msg, [f"next: {run.deploy(stack)}", LAKE_HINT])]
    rows: list[Row] = [(level, msg, [])]
    keys = ("lake-cache-fill/project-name", "lake-cache-fill/hf-secret-arn")
    if miss := [k for k in keys if run.f.param(r, k) is False]:
        rows.append(
            (
                "WARN",
                f"{stack} ({r}): SSM contract missing {', '.join(miss)} — redeploy {stack}",
                [f"next: {run.deploy(stack)}"],
            )
        )
    secret = f"{CLI} secrets set hf --overwrite --region {run.gpu} --src-region {r}"
    st = run.f.secrets.get("lake-hf")  # no line: not read (preflight's Credentials section reads it)
    if st == "set":
        rows.append(("PASS", "LakeHfToken (the HF token of the data-lake fill) set after deploy", []))
    elif st == "placeholder":
        rows.append(
            (
                "WARN",
                f"LakeHfToken (the HF token of the data-lake fill) still holds the generated placeholder — run: {secret}",
                [f"next: {secret}"],
            )
        )
    elif st == "missing":
        rows.append(
            ("WARN", f"LakeHfToken: no such secret in {stack} ({r}) — redeploy {stack}", [f"next: {run.deploy(stack)}"])
        )
    elif st == "unknown":
        rows.append(("WARN", "LakeHfToken: could not read whether it is set (list-secret-version-ids failed)", []))
    lake = _lake_manifest()
    if not lake:
        return [*rows, ("WARN", f"data-lake cache: could not read the data-lake list ({UNREAD_LIST})", [])]
    want, models = list(lake["default_models"]), lake["models"]
    tars = {k: run.f.objects.get(("lake", models[k]["key"])) for k in want}
    filled = "(a marker and a tar each)"
    if ("lake", "cache-fill/markers/") not in run.f.objects:
        rows.append(("WARN", f"data-lake cache: could not list cache-fill/markers/ in the data lake ({r})", []))
    elif missing := [k for k in want if models[k]["marker"] not in run.f.lake_markers or tars[k] is False]:
        fill = f"next: {CLI} cache fill --models {','.join(missing)} --src-region {r}"
        rows.append(("WARN", f"data-lake cache: default models not filled yet {filled}: {', '.join(missing)}", [fill]))
    elif unread := [k for k in want if tars[k] is None]:
        rows.append(("WARN", f"data-lake cache: could not read the tar of {', '.join(unread)} ({r}, head-object)", []))
    else:
        rows.append(("PASS", f"data-lake cache: the default models are filled {filled}: {', '.join(want)}", []))
    return rows + _image_rows(run, lake)


def _image_rows(run: Run, lake: dict) -> list[Row]:
    """Is the image of the deployed caption job's definition (what each job pulls) in ECR? No caption job: no line."""
    r, image, got = run.lake, lake["images"]["caption"], run.f.caption_image
    # A caption job (settings or contract) but no fact: a read failed
    job = run.on("autoCaption") or run.f.param(r, CHANGES["autoCaption"][1])
    if got is None and run.up("PhysicalAiAutoIngest") and job:
        return [("WARN", f"caption image: could not read the caption job of PhysicalAiAutoIngest ({r})", [])]
    if got is None or got[1] == "none":
        return []
    uri, state = got
    host, _, path = uri.partition("/")
    ref = path if ".dkr.ecr." in host else uri  # <repo>:<tag>, without the registry (it names the account)
    repo, _, tag = ref.rpartition(":")
    deploy = run.deploy("PhysicalAiAutoIngest")
    if state == "other" or repo != image["repo"]:
        return [
            (
                "WARN",
                f"caption image: the caption job of PhysicalAiAutoIngest ({r}) runs {ref}, not {image['repo']}: "
                f"deploy PhysicalAiAutoIngest ({CLI} infra diff first)",
                [f"next: {CLI} infra diff PhysicalAiAutoIngest --region {r}", f"then: {deploy}"],
            )
        ]
    note = [f"the checkout renders {repo}:{image['tag']}: a deploy of PhysicalAiAutoIngest moves the caption job to it"]
    note = note if tag != image["tag"] else []
    fill = f"{CLI} cache fill --models {','.join(lake['default_models'])} --fill image --src-region {r}"
    what = f"caption image: {ref} (the tag of the deployed caption job)"
    if state == "present":
        return [("PASS", f"{what} is in ECR ({r})", note)]
    if state == "missing":
        return [("WARN", f"{what} is not in ECR ({r}) yet", [f"next: {fill}", *note])]
    if state == "norepo":
        no_repo = f"caption image: no repository {repo} in {r} — redeploy PhysicalAiAutoIngest"
        return [("WARN", no_repo, [f"next: {deploy}", f"then: {fill}"])]
    return [("WARN", f"{what}: could not read it in ECR ({r}, describe-images failed)", [])]


def _caption_needs(run: Run) -> list[Row]:
    """What the caption job needs of the data-lake fill: without a model tar it exits 3, without the image its pull
    fails."""
    lake = _lake_manifest()
    if not lake:
        return []
    keys = lake["default_models"]
    tar = [k for k in keys if run.f.objects.get(("lake", lake["models"][k]["key"])) is False]
    state = run.f.caption_image[1] if run.f.caption_image else None
    image = state in ("missing", "norepo")
    if not tar and not image:
        return []
    what = [f"the word lists of the text check ({', '.join(tar)})"] * bool(tar) + ["the caption image"] * image
    fill = "" if tar and image else " --fill image" if image else " --fill models"
    nxt = [f"{CLI} cache fill --models {','.join(keys)}{fill} --src-region {run.lake}"]
    if state == "norepo":
        nxt.insert(0, run.deploy("PhysicalAiAutoIngest"))
    return [
        (
            "WARN",
            f"Captions need {' and '.join(what)} of the data-lake fill: each caption job stops before it stores a "
            "caption (see Cache fill)",
            [f"{'then' if i else 'next'}: {c}" for i, c in enumerate(nxt)],
        )
    ]


def _replication(run: Run) -> list[Row]:
    """Warn on an ECR replication rule that copies the caption image: it stays in this account's private ECR of its
    region (docs/design/cache-fill.md D5)."""
    if not run.on("autoCaption") and not (run.f.caption_image and run.f.caption_image[1] != "none"):
        return []  # HyperPod captions only: no image
    repo = _lake_manifest().get("images", {}).get("caption", {}).get("repo")
    r, rules = run.lake, run.f.replication
    if not repo:
        return [("WARN", f"ECR replication: could not read the data-lake list ({UNREAD_LIST})", [])]
    if rules is None:
        return [("WARN", f"ECR replication ({r}): could not read the rules of the registry (ecr:DescribeRegistry)", [])]
    hits = [dests for dests, filters in rules if not filters or any(repo.startswith(f) for f in filters)]
    to = sorted({d for dests in hits for d in dests})
    if not to:
        return [("PASS", f"ECR replication ({r}): no rule of the registry copies {repo}", [])]
    return [
        (
            "WARN",
            f"ECR replication ({r}): a rule of the registry copies {repo} to {', '.join(to)}: the caption image stays "
            f"in this account's private ECR of {r} (THIRD_PARTY_LICENSES.md); give the rule repository filters that "
            f"leave {repo} out",
            [],
        )
    ]


def _anonymise(run: Run) -> tuple[list[Row], bool]:
    anon = runpy.run_path(str(ROOT / "bin/lib/anonymise_setup.py"))
    present = {n for n in anon["FILES"] if run.f.objects.get(("lake", anon["PREFIX"] + n))}
    queued = bool(run.f.param(run.lake, CHANGES["anonymise"][1]))
    rows: list[Row] = []
    steps = False
    for level, msg in anon["preflight"](queued, run.up("PhysicalAiAutoIngest"), run.lake, present, run.ctx):
        if level == "STEP":
            rows[-1][2].append(msg)
            steps = True
        else:
            rows.append((level, msg, []))
    # Steps come only when a model-side line warns or fails. A missing pai.toml line names its own fix.
    if steps:
        cmds = anon["commands"](run.lake)
        rows[-1][2].extend([f"next: {cmds[0]}", f"then: {cmds[1]}", f"then: {cmds[2]}"])
    return rows, True


def _changes(run: Run, name: str, title: str, run_cmds: tuple[str, ...] = ()) -> tuple[list[Row], bool]:
    """A gate that changes an existing stack: the setting against the deployed feature."""
    stacks, param, what = CHANGES[name]
    stack = stacks[0]  # the stack that writes the marker
    r, g = run.region(stack), gate(run.ctx, name)
    has = run.f.param(r, param)
    edit = f"pai.toml: set {setting(name)}"
    # The data lake first: its read denies exempt the recording roles
    names = " ".join(dict.fromkeys(s for s in ("PhysicalAiAutoDataLake", *stacks) if s in stacks))
    redeploy = [f"next: {CLI} infra diff {names} --region {r}", f"then: {CLI} infra deploy {names} --region {r}"]
    if g == "invalid":
        return [("FAIL", f"cdk.json: {name}={run.ctx[name]!r} is not true or false (synth fails)", [])], False
    if has is None:
        return [("WARN", f"{title}: describe-parameters failed in {r} (permissions?)", [])], False
    if g == "off" and not has:
        return [("SKIP", f"{title} off: {setting(name)} in pai.toml adds {what} to {stack}", [edit, *redeploy])], False
    if g == "off":
        return [
            (
                "WARN",
                f"{stack} ({r}) has {what} but pai.toml does not set {label(name)}: a deploy without that setting "
                f"removes it; set {setting(name)} in pai.toml",
                [edit],
            )
        ], True
    if not has:
        on = f"pai.toml sets {setting(name)}" if name in run.ctx else f"{label(name)} is on by default"
        return [
            ("WARN", f"{on}, {stack} ({r}) runs without it: deploy {names} ({CLI} infra diff first)", redeploy)
        ], False
    return [("PASS", f"{title}: {stack} ({r}) has {what}", [f"next: {c}" for c in run_cmds])], True


def _recordings(run: Run) -> tuple[list[Row], bool]:
    return _changes(
        run, "recordings", "Your recordings", (f"{CLI} data upload <folder> --rig <rig.yaml> --src-region {run.lake}",)
    )


def _ingest(run: Run) -> tuple[list[Row], bool]:
    clips = run.f.objects.get(("lake", "clips/"))
    if clips is None:
        return [("WARN", f"clips/ in the data lake ({run.lake}): could not list (s3:ListBucket)", [])], False
    if clips:
        return [("PASS", f"clips/ in the data lake ({run.lake}): QC and split have made clips", [])], True
    return [
        (
            "WARN",
            f"no clips in the data lake ({run.lake}) yet: upload a camera video (QC and split then run by "
            "themselves, docs/deploy-and-run.md)",
            [f"next: {CLI} data upload <video.mp4> --camera <camera> --src-region {run.lake}"],
        )
    ], False


def _captions(run: Run) -> tuple[list[Row], bool]:
    rows, done = _changes(run, "autoCaption", "Captions")
    # The caption job stores a caption only after the text check (docs/design/cache-fill.md D9)
    if run.f.param(run.region("PhysicalAiAutoIngest"), CHANGES["autoCaption"][1]) and (need := _caption_needs(run)):
        return rows + need, False
    return rows, done


def _search(run: Run) -> tuple[list[Row], bool]:
    stack, rows = "PhysicalAiAutoSearch", []
    if not run.on("search") and not run.up(stack):
        return [
            (
                "SKIP",
                f"Search off: {stack} (an S3 Vectors index, no standing cost) indexes the clips for {CLI} search query",
                [f"next: {run.deploy(stack)}"],
            )
        ], True
    level, msg = run.stack_row(stack, "WARN")
    if level != "PASS":
        return [*rows, (level, msg, [f"next: {run.deploy(stack)}"])], False
    rows.append((level, msg, []))
    query = f'{CLI} search query "<text>" --src-region {run.lake}'
    # A search_result.json that names the pinned live index (bin/lib/search_index.py). None: a read failed.
    found = run.f.objects.get(("lake", "runs/stage=search/"))
    index = None if found is None else bool(found)
    if index is None:
        rows.append(("WARN", f"search index: could not read the search run folders in the data lake ({run.lake})", []))
    elif not index:
        rows.append(
            (
                "WARN",
                "no search index yet: no search embed has built the live index of the pinned model (a "
                "new embedding pin needs one)",
                [f"next: {CLI} search embed --src-region {run.lake}", f"then: {query}"],
            )
        )
    else:
        rows.append(
            ("PASS", "search index: a search embed has built the live index of the pinned model", [f"next: {query}"])
        )
    rt = "PhysicalAiAutoSearchRuntime"
    if run.on("searchRuntime") or run.up(rt):
        rev = _cache_manifest().get("models", {}).get("cosmos_embed1_448p", {}).get("revision", "")
        if f"cosmos_embed1_448p@{rev}" not in run.f.markers:
            rows.append(
                (
                    "WARN",
                    "search runtime: no Cosmos Embed in the model cache (it loads it at start)",
                    [f"next: {CLI} cache fill --models cosmos_embed1_448p --region {run.gpu}"],
                )
            )
        level, msg = run.stack_row(rt, "WARN")
        rows.append((level, msg, [] if level == "PASS" else [f"next: {run.deploy(rt)}"]))
    else:
        rows.append(
            (
                "SKIP",
                f"search runtime off: {CLI} search query launches one instance per query (about 10 min); "
                f"{setting('searchRuntime')} answers in seconds",
                [f"next: {run.deploy(rt)}"],
            )
        )
    return rows, all(r[0] in ("PASS", "SKIP") for r in rows)


def _stage(run: Run, stage: str, title: str, stack: str, cmd: str) -> tuple[list[Row], bool]:
    """A GPU stage: its stack, its credentials (HF, and NGC if stages.py sets ngc_key) and its input."""
    gated = bool(STACK_GATES.get(stack))
    if gated and not run.on(STACK_GATES[stack]) and not run.up(stack):
        return [
            (
                "SKIP",
                f"{title} off: {setting(STACK_GATES[stack])} in pai.toml adds {stack}",
                [f"next: {run.deploy(stack)}"],
            )
        ], True
    level, msg = run.stack_row(stack, "WARN")
    if level != "PASS":
        return [(level, msg, [f"next: {run.deploy(stack)}"])], False
    keys = ("hf", "ngc") if _stages()[stage]["ngc_key"] else ("hf",)
    rows = [(level, msg, []), *_secrets_needed(run, keys, title)]
    nxt = [f"next: {cmd} --region {run.gpu}"]
    if (
        stage in ("transfer", "curate")
        and run.f.objects.get(("gpu", "clips/")) is False
        and not run.f.param(run.gpu, CHANGES["dataLakeRead"][1])
    ):
        # The input is clips/ of the artifacts bucket, unless dataLakeRead makes the stage read the data lake.
        nxt.insert(0, f"next: {CLI} data sync-clips --drive <drive> --region {run.gpu} --src-region {run.lake}")
        nxt[1] = nxt[1].replace("next:", "then:", 1)
    if len(rows) == 1:
        rows[0] = (level, f"{title} ready: {msg}", nxt)
    return rows, len(rows) == 1


def _desktop(run: Run) -> tuple[list[Row], bool]:
    level, msg = run.stack_row("PhysicalAiAutoDesktop", "WARN")
    if level != "PASS":
        return [(level, msg, [f"next: {run.deploy('PhysicalAiAutoDesktop')}"])], False
    rows: list[Row] = [(level, f"Desktop ready: {msg}", [f"next: {CLI} desktop launch --region {run.gpu}"])]
    if run.f.local.get("session-manager-plugin") is False:  # same text as bin/preflight.sh
        rows.append(
            ("WARN", f"session-manager-plugin not found (needed for {CLI} desktop connect and {CLI} runs forward)", [])
        )
    return rows, True


def _optional(run: Run, stack: str, title: str, what: str, run_cmd: str = "") -> tuple[list[Row], bool]:
    """A gated stack with a standing cost (lineage, tracking)."""
    if not run.on(STACK_GATES[stack]) and not run.up(stack):
        return [
            (
                "SKIP",
                f"{title} off: {setting(STACK_GATES[stack])} in pai.toml adds {stack} ({what}, docs/cost-model.md)",
                [f"next: {run.deploy(stack)}"],
            )
        ], True
    level, msg = run.stack_row(stack, "WARN")
    return [
        (
            level,
            msg,
            [f"next: {run_cmd}"]
            if level == "PASS" and run_cmd
            else []
            if level == "PASS"
            else [f"next: {run.deploy(stack)}"],
        )
    ], level == "PASS"


def _settings(run: Run) -> tuple[list[Row], bool]:
    rows = settings_rows(run.error)
    return rows, rows[0][0] != "FAIL"


# (key, title, the features done first, check), in dependency order
FEATURES = [
    ("settings", "Settings (pai.toml)", (), _settings),
    ("account", "Account", (), _account),
    ("base", "Base / GPU", ("account",), _base),
    ("net", "Tokens and network", ("base",), _net),
    ("cache", "Cache fill", ("base",), _cache),
    ("anonymise", "Anonymisation", ("base",), _anonymise),
    ("recordings", "Your recordings", ("base",), _recordings),
    ("ingest", "Ingest", ("base",), _ingest),
    ("captions", "Captions", ("ingest",), _captions),
    ("search", "Search", ("ingest",), _search),
    (
        "curate",
        "Curation",
        ("ingest",),
        lambda r: _stage(r, "curate", "Curation", "PhysicalAiAutoCurate", f"{CLI} launch curate --drive <drive>"),
    ),
    (
        "transfer",
        "Transfer",
        ("base",),
        lambda r: _stage(r, "transfer", "Transfer", "PhysicalAiAutoTransfer", f"{CLI} launch transfer"),
    ),
    (
        "nurec",
        "NuRec",
        ("base",),
        lambda r: _stage(r, "nurec", "NuRec", "PhysicalAiAutoNuRec", f"{CLI} launch nurec --clip-id <uuid>"),
    ),
    (
        "alpasim",
        "AlpaSim",
        ("base",),
        lambda r: _stage(r, "alpasim", "AlpaSim", "PhysicalAiAutoAlpaSim", f"{CLI} launch alpasim"),
    ),
    ("desktop", "Desktop", ("base",), _desktop),
    (
        "lineage",
        "Lineage",
        ("base",),
        lambda r: _optional(r, "PhysicalAiAutoLineage", "Lineage", "Neptune and S3 Tables"),
    ),
    (
        "tracking",
        "Tracking",
        ("base",),
        lambda r: _optional(
            r, "PhysicalAiAutoTracking", "Tracking", "the MLflow App", f"{CLI} track log --region {r.gpu}"
        ),
    ),
]


def checklist(facts: Facts, ctx: dict, region: str, src_region: str, error: str | None = None) -> list[tuple[str, str]]:
    """The section and lines of each feature, or "needs <feature> first". With error (a wrong pai.toml), ctx is {}."""
    run, done, out = Run(facts, ctx, region, src_region, error), {}, []
    titles = {k: t for k, t, _, _ in FEATURES}
    for key, title, needs, check in FEATURES:
        out.append(("SECTION", title))
        blocked = [n for n in needs if not done.get(n)]
        try:
            rows, done[key] = ([("SKIP", f"needs {titles[blocked[0]]} first", [])], False) if blocked else check(run)
        except Exception as e:  # noqa: BLE001  an error in one feature must not hide the other sections
            rows, done[key] = [("FAIL", f"{title}: could not check ({type(e).__name__}: {e})", [])], False
        for level, msg, detail in rows:
            out.append((level, msg))
            out.extend(("DETAIL", d) for d in detail)
    return out


def gate_findings(
    facts: Facts, ctx: dict, region: str, src_region: str, error: str | None = None
) -> list[tuple[str, str]]:
    """Preflight's "Deployment settings (pai.toml)": pai.toml, then where the gates and the deployed stacks differ.

    With error, only that line. Anonymisation has its own section."""
    run, out = Run(facts, ctx, region, src_region), []
    for level, msg, detail in settings_rows(error):
        if level != "PASS":  # the lines below say what a good pai.toml's PASS line says
            out += [(level, msg), *(("DETAIL", d) for d in detail)]
    if error:
        return out
    n = len(out)
    for name in sorted(k for k in ctx if k in BOOL_GATES and gate(ctx, k) == "invalid"):
        out.append(("FAIL", f"cdk.json: {name}={ctx[name]!r} is not true or false (synth fails)"))
    for stack, name in STACK_GATES.items():
        if not name or gate(ctx, name) == "invalid":
            continue
        r = run.region(stack)
        if run.up(stack) and not is_set(ctx, name):
            out.append(
                (
                    "WARN",
                    f"{stack} ({r}) is deployed, pai.toml does not set {label(name)}: a deploy ({CLI} infra "
                    f"deploy) keeps it on for the deployed stack; set {setting(name)} in pai.toml",
                )
            )
        elif run.up(stack) and gate(ctx, name) == "off":
            out.append(
                (
                    "WARN",
                    f"pai.toml sets {setting(name, False)}, {stack} ({r}) is deployed: the stacks that read it lose "
                    "it at their next deploy; remove the stack as docs/teardown.md says, or set it true",
                )
            )
        elif gate(ctx, name) == "on" and not run.up(stack) and stack in STANDING_COST:
            out.append(
                (
                    "WARN",
                    f"pai.toml sets {setting(name)}: the next deploy ({CLI} infra deploy) creates {stack} ({r}), "
                    "which has a standing cost (docs/cost-model.md) and asks for --allow-standing-cost",
                )
            )
        elif gate(ctx, name) == "on":
            out.append(
                (
                    "PASS",
                    f"pai.toml: {setting(name)} ({stack} {'deployed' if run.up(stack) else 'not deployed yet'})",
                )
            )
    for name, (stacks, param, what) in CHANGES.items():
        stack = stacks[0]
        r, g = run.region(stack), gate(ctx, name)
        if name == "anonymise" or g == "invalid" or not run.up(stack):
            continue
        has = run.f.param(r, param)
        which = " / ".join(s for s in stacks if run.up(s))  # a deploy of any of them removes it
        on = f"pai.toml sets {setting(name)}" if is_set(ctx, name) else f"{label(name)} is on by default"
        if has and not is_set(ctx, name) and not BOOL_GATES.get(name):
            out.append(
                (
                    "WARN",
                    f"{stack} ({r}) has {what} but pai.toml does not set {label(name)}: a deploy without it "
                    f"removes it; set {setting(name)} in pai.toml",
                )
            )
        elif has and g == "off":
            out.append(
                (
                    "WARN",
                    f"pai.toml sets {setting(name, False)}, {stack} ({r}) has {what}: the next deploy of {which} "
                    "removes it",
                )
            )
        elif has is False and g == "on":
            out.append(("WARN", f"{on}, {stack} ({r}) runs without it: deploy {stack} ({CLI} infra diff first)"))
        elif has and g == "on":
            out.append(("PASS", f"{on} ({stack} has {what})"))
    if len(out) == n:
        out.append(
            (
                "SKIP",
                f"pai.toml sets no gate: {CLI} infra deploy deploys the default set and the gates of "
                "the deployed stacks",
            )
        )
    return out


def lake_findings(
    facts: Facts, ctx: dict, region: str, src_region: str, error: str | None = None
) -> list[tuple[str, str]]:
    """Preflight's "Data-lake fill": _lake_rows without the stack's PASS line (Stacks has it), and _replication."""
    run = Run(facts, ctx, region, src_region, error)
    rows = _lake_rows(run)
    if rows[0][0] == "PASS" and rows[0][1].startswith(f"{LAKE_STACK} "):
        rows = rows[1:]
    out = []
    for level, msg, detail in rows + _replication(run):
        out += [(level, msg), *(("DETAIL", d) for d in detail)]
    return out


# A billed launch stops if the GPU subnets cannot reach these hosts.
NEEDED_HOSTS = re.compile(r"huggingface\.co|\bhf\.co\b|nvcr\.io")
# The line for a repository whose licence the token has not accepted (the text of scripts/hf_access.py; the same as
# licence in STEPS of containers/preflight_check/handler.py)
LICENCE_MISSING = re.compile(r"FAIL\s+licence:.* has not accepted the ")


def launch_keys(spec: str) -> tuple[str, ...]:
    """The credentials that a spec needs: always hf, and ngc for ngc or a stage with ngc_key."""
    keys = {"hf"}
    for w in spec.split(","):
        if w == "ngc" or (w in _stages() and _stages()[w]["ngc_key"]):
            keys.add("ngc")
        elif w != "hf" and w not in _stages() and not REPO_RE.fullmatch(w):
            raise ValueError(f"not hf, ngc, a stage of stacks/sfn_runner/stages.py or org/name: {w!r}")
    return tuple(k for k in ("hf", "ngc") if k in keys)


def _has_input(cond: str) -> bool:
    """Is a HF_REPOS_SOME_INPUTS condition true in this environment?

    VAR (not empty), VAR=<value> (a trailing * matches a prefix) or VAR!=<value> (also unset).
    """
    var, _, want = cond.partition("=")
    if var.endswith("!"):
        return os.environ.get(var[:-1], "") != want
    v = os.environ.get(var, "")
    return bool(v) if not want else v == want or (want.endswith("*") and v.startswith(want[:-1]))


def launch_repos(spec: str) -> tuple[tuple[str, ...], dict[str, str]]:
    """spec → (the repos that need an accepted licence, {repo: its input} for the repos that only warn).

    A repo of HF_REPOS_SOME_INPUTS only warns while its input is not in the environment.
    """
    launch_keys(spec)  # check the words
    need: dict[str, None] = {}
    some: dict[str, list[str]] = {}
    for w in spec.split(","):
        conds = _HF_SOME.get(w, {})
        for r in _HF_REPOS.get(w, ()) if w in _stages() else (w,) if REPO_RE.fullmatch(w) else ():
            if r in conds and not _has_input(conds[r]):
                some.setdefault(r, []).append(conds[r] if "=" in conds[r] else f"{conds[r]}=…")
            else:
                need[r] = None
    return tuple(need), {r: " or ".join(dict.fromkeys(c)) for r, c in some.items() if r not in need}


def launch_plan(spec: str) -> tuple[tuple[str, ...], bool]:
    """spec → (the repos for net_check.sh --repos, is a plain call needed?).

    The warn-only repos go to --repos too, so a missing licence names its input. --repos does not check the NGC key.
    """
    need, some = launch_repos(spec)
    repos = need + tuple(some)
    return repos, "ngc" in launch_keys(spec) or not repos


def launch_check(
    facts: Facts, keys: tuple[str, ...], network: bool, region: str, what: str, some: dict[str, str] | None = None
) -> tuple[list[str], bool]:
    """The decision before a billed launch: (the lines to print, can it go?).

    It stops on a needed credential that is bad or a placeholder, an unreachable HF, CDN or nvcr.io host (exit 4), or
    a licence of --repos that is not accepted (the runners' rule). The repos of some only get a WARNING.
    """
    rc = facts.repos
    if facts.net is None and rc is not None:
        facts.net, facts.net_lines = rc, facts.repos_lines
    run = Run(facts, {}, region, region)
    lines = [x.strip() for x in facts.net_lines if x.strip()] if facts.net in (0, 3, 4) else []
    # Only the licence lines of --repos stop the launch. The licence lines of the plain call cover all models and
    # stay WARNINGs.
    lic = [x.strip() for x in facts.repos_lines if re.match(r"\s*(FAIL|WARN)\s+licence:", x)] if rc in (0, 3, 4) else []
    out, used, stop = [], set(), False
    if bad := [k for k in keys if run.secret(k) in ("bad", "placeholder")]:
        stop = True
        why = {"bad": "was not accepted (net check)", "placeholder": "still holds the generated placeholder"}
        out += [f"ERROR: {LABEL[k][0]} {why[run.secret(k)]}" for k in bad]
        mine = [x for x in lines if re.match(r"FAIL\s+(secret|token):", x)]
        out += [f"  {x}" for x in mine]
        used.update(mine)
        out.append(f"  run: {CLI} secrets set {bad[0] if len(bad) == 1 else 'all'} --region {region}")
    later = {x: r for x in lic for r in (some or {}) if LICENCE_MISSING.match(x) and f" for {r}: " in x}
    if missing := [x for x in lic if LICENCE_MISSING.match(x) and x not in later]:
        stop = True
        out.append("ERROR: the Hugging Face account of the token has not accepted a licence the run needs (net check):")
        out += [f"  {x}" for x in missing]
        used.update(missing)
        out.append("  sign in to huggingface.co as that account and accept the licence on the page the line names")
    out += [
        f"WARNING: net check: {x} (needed only with {(some or {})[r]}: the runner stops a run with it before its setup)"
        for x, r in later.items()
    ]
    used.update(later)
    if facts.net == 4 and network:
        net = [x for x in lines if re.match(r"FAIL\s+network:", x)]
        # Without a FAIL network: line, exit 4 does not tell which host failed: stop.
        hard = [x for x in net if NEEDED_HOSTS.search(x)] if net else ["exit 4 without a FAIL network: line"]
        if hard:
            stop = True
            out.append(f"ERROR: the GPU subnets ({region}) cannot reach a host the run needs (net check):")
            out += [f"  {x}" for x in hard]
            used.update(hard)
            out.append("  docs/design/network-attach.md")
    out += [
        f"WARNING: net check: {x}"
        for x in dict.fromkeys(lines + lic)
        if x not in used and re.match(r"(FAIL|WARN)\s", x)
    ]
    if facts.net is not None and facts.net not in (0, 3, 4):
        out.append(
            f"WARNING: net check: exit {facts.net} (not deployed or not invokable): the tokens were checked "
            "for the generated placeholder only"
        )
    if rc is not None and rc not in (0, 3, 4):
        out.append(
            f"WARNING: net check --repos: exit {rc}: the licences were not checked (the runner checks them "
            "before its setup)"
        )
    out += [
        f"WARNING: could not read whether {LABEL[k][1]} is set (list-secret-version-ids)"
        for k in keys
        if run.secret(k) in ("unknown", "missing")
    ]
    if stop:
        out.append(f"ERROR: {what}: nothing was launched")
    return out, not stop


def main(argv: list[str]) -> int:
    cmd, args = (argv[0], argv[1:]) if argv else ("", [])
    if cmd in ("checklist", "gates", "lake") and len(args) in (2, 3) and all(REGION_RE.fullmatch(a) for a in args[:2]):
        try:
            ctx, error = context(Path(args[2]) if len(args) == 3 else None), None
        except ValueError as e:  # pai.toml is wrong: its line, and the checks without settings
            ctx, error = {}, str(e)
        fn = {"checklist": checklist, "gates": gate_findings, "lake": lake_findings}[cmd]
        for level, msg in fn(Facts(sys.stdin), ctx, args[0], args[1], error):
            print(f"{level}\t{msg}")
        return 0
    if cmd == "lake-tars" and not args:
        lake = _lake_manifest()
        for k in lake.get("default_models", []):
            print(lake["models"][k]["key"])
        return 0
    if cmd == "context" and len(args) <= 1:
        try:
            ctx = context(Path(args[0]) if args else None)
        except ValueError as e:
            print(e, file=sys.stderr)
            return 1
        for name in sorted(k for k in ctx if k in BOOL_GATES and is_set(ctx, k)):
            print(f"{name}\t{gate(ctx, name)}")
        return 0
    if cmd == "setting" and len(args) == 1:  # one setting's value as the stacks read it (a list: one comma string)
        try:
            v = context().get(args[0])
        except ValueError as e:
            print(e, file=sys.stderr)
            return 1
        if isinstance(v, list):
            v = ",".join(str(x).strip() for x in v if str(x).strip())
        if v not in (None, ""):
            print(v)
        return 0
    if cmd == "launch-plan" and len(args) == 1:
        repos, plain = launch_plan(args[0])
        print(f"{','.join(repos) or '-'}\t{int(plain)}")
        return 0
    if cmd == "launch" and len(args) == 4 and REGION_RE.fullmatch(args[0]) and args[2] in ("0", "1"):
        lines, go = launch_check(
            Facts(sys.stdin), launch_keys(args[1]), args[2] == "1", args[0], args[3], launch_repos(args[1])[1]
        )
        for line in lines:
            print(line, file=sys.stderr)
        return 0 if go else 1
    if cmd == "gpu-types" and all("=" in a for a in args):  # the settings, then <key>=<value> of this run's -c
        try:
            ctx = {**context(), **dict(a.split("=", 1) for a in args)}
        except ValueError as e:
            print(e, file=sys.stderr)
            return 1
        for stack, side, types in gpu_types(ctx):
            print(f"{stack}\t{side}\t{','.join(types)}")
        return 0
    if cmd == "gpu-types-row" and len(args) == 3:
        print(gpu_types_row(*args))
        return 0
    if cmd == "changes" and not args:
        for name, (stacks, param, what) in CHANGES.items():  # last column: the default (1 = on by default, off())
            print("\t".join((name, " ".join(stacks), param, what, "1" if BOOL_GATES.get(name) else "0")))
        return 0
    print(
        "usage: checklist.py checklist|gates|lake <region> <src_region> [<cdk.json>] < facts | lake-tars | "
        "context [<cdk.json>] | setting <context key> | "
        "launch-plan <hf|ngc|stage|org/name,…> | launch <region> <hf|ngc|stage|org/name,…> <0|1> "
        "<what> < facts | changes | gpu-types [<key>=<value> …] | gpu-types-row <stack> <region> <types>",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
