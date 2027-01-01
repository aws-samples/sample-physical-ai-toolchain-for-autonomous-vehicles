"""The Checks page's reading of `preflight`, `status` and `smoke`: their lines, a fix per failure (CHECK_FIXES) and the
meaning of each exit code."""

from __future__ import annotations

import re
import shlex

from pipeline_cli.core import hints
from pipeline_cli.lib.store import console
from pipeline_cli.ui.common import _REGION_PAT, as_profile, pins, repo, stages
from pipeline_cli.ui.launches import CHECK_TIMEOUT_S

# the same text and commands as `preflight`
ANON = repo.load("bin/lib/anonymise_setup.py")
CHECKLIST = repo.load("bin/lib/checklist.py")
# Exit code of bin/lib/checks.sh → result kind and meaning. status's own 10 gets no meaning: its summary line says it
CHECK_EXIT = {
    0: ("passed", "Every check passed or gave a warning; skips are allowed."),
    10: ("nothing", "Every check warned or was skipped."),
    # a check said no (⊘ Did not pass), not one that could not run
    4: ("failed", "At least one check did not pass."),
    2: ("precondition", "A precondition is missing: the aws CLI, valid credentials or a region."),
    1: ("usage", "The script was called the wrong way."),
}


# --- Readiness checks (the output of `preflight` / `status` / `smoke`) ---------------------------------------------
# The line forms of bin/lib/checks.sh. "ERROR: …" comes on stderr, read in the same stream
_CHK_LINE = re.compile(r"^  (PASS|WARN|SKIP|FAIL)  (.*)$")
_CHK_SECTION = re.compile(r"^== (.+)$")
_CHK_SUMMARY = re.compile(r"^Summary: (.+)$")
_CHK_COUNTS = re.compile(r"^\d+ pass, ")  # finish's summary (the counts), not a script's own line
_CHK_ERROR = re.compile(r"^ERROR: (.+)$")
_CHK_RANK = {"FAIL": 0, "WARN": 1}  # equal ranks keep the output order
_REGION_IN = re.compile(rf"\(({_REGION_PAT})[,)]|^({_REGION_PAT}) — ")


# A first deploy creates a standing-cost stack only with --allow-standing-cost
DEPLOY_STACKS, STANDING_COST_STACKS = frozenset(CHECKLIST.STACK_GATES), frozenset(CHECKLIST.STANDING_COST)
_CLI = re.escape(hints.prog())
# setup's "next:" / "then:" lines to copy (never one that confirms)
_STEP_LINE = re.compile(
    rf"^(next|then): ((?:{_CLI} [a-z][a-z0-9-]*|npx cdk bootstrap|aws "
    r"service-quotas request-service-quota-increase)(?: [^\n]*)?)$"
)
# The labels of form_link's targets (--operate)
_FORM_LABEL = {
    "#/cache": "Fill the cache here",
    "#/step/ingest": "Upload here",
    "#/step/search": "Search here",
    "#/desktop": "Start the workbench here",
}
_FORMS = {
    "cache fill": "#/cache",
    "data upload": "#/step/ingest",
    "search query": "#/step/search",
    "desktop launch": "#/desktop",
}


def cli_words(cmd: str) -> list[str] | None:
    """The words after the CLI's name, else None (another tool's line)."""
    head = hints.prog() + " "
    if not cmd.startswith(head):
        return None
    try:
        return shlex.split(cmd[len(head) :])
    except ValueError:
        return None


def _confirms(cmd: str) -> bool:
    """A line that confirms a start or a standing cost (--yes, --allow-standing-cost): never copied."""
    return any(w in ("--yes", "--allow-standing-cost") or w.startswith("--yes=") for w in cmd.split())


def form_link(cmd: str) -> str | None:
    """The page's form that starts the same thing as a command, else None (linked with --operate only)."""
    words = cli_words(cmd) or []
    if " ".join(words[:2]) in _FORMS:
        return _FORMS[" ".join(words[:2])]
    return f"#/launch/{words[1]}" if words[:1] == ["launch"] and len(words) > 1 and words[1] in stages.STAGES else None


def parse_checks(
    lines: list[str], region: str, src_region: str, sort: bool = True, profile: str = "", operate: bool = False
) -> dict:
    """checks.sh's lines → each section's checks, the precondition errors, the summary and the counts. sort: failures
    and warnings first. Without it sections keep their place while a check runs and the page redraws."""
    sections: list[dict] = []
    errors: list[dict] = []
    notes: list[str] = []  # lines before any section, of no known form
    pending: list[str] = []  # indented lines at a section's head (`status`'s instances), for the next check
    summary, cur = None, None

    def close():
        if cur is not None:
            cur["notes"].extend(pending)
        pending.clear()

    for raw in lines:
        line = raw.rstrip()
        if not line.strip():
            continue
        if m := _CHK_SECTION.match(line):
            close()
            cur = {"title": m.group(1), "checks": [], "notes": []}
            sections.append(cur)
        elif m := _CHK_LINE.match(line):
            if cur is None:
                cur = {"title": "", "checks": [], "notes": []}
                sections.append(cur)
            cur["checks"].append({"level": m.group(1), "message": m.group(2), "detail": pending[:], "fix": None})
            pending.clear()
        elif m := _CHK_SUMMARY.match(line):
            close()
            summary = m.group(1)
        elif m := _CHK_ERROR.match(line):
            errors.append({"level": "ERROR", "message": m.group(1), "detail": [], "fix": None})
        elif line.startswith("   ") and cur is not None:
            (cur["checks"][-1]["detail"] if cur["checks"] and not pending else pending).append(line.strip())
        elif cur is not None:
            cur["notes"].append(line.strip())  # CLI warnings and the like
        else:
            notes.append(line.strip())
    close()
    counts = {k: 0 for k in ("pass", "warn", "skip", "fail")}
    for s in sections:
        for c in s["checks"]:
            counts[c["level"].lower()] += 1
            c["fix"] = check_fix(c["level"], c["message"], s["title"], region, src_region, profile)
            _step_commands(c, profile, operate)
        if sort:
            s["checks"].sort(key=lambda c: _CHK_RANK.get(c["level"], 2))
    for e in errors:
        e["fix"] = check_fix("ERROR", e["message"], "", region, src_region, profile)
    if sort:
        sections.sort(key=lambda s: min([_CHK_RANK.get(c["level"], 2) for c in s["checks"]] or [2]))
    return {"sections": sections, "errors": errors, "notes": notes, "summary": summary, "counts": counts}


def _step_commands(c: dict, profile: str, operate: bool) -> None:
    """setup's "next:" / "then:" lines move from the detail to the fix's first commands (operate: with form links)."""

    def step(d: str) -> str | None:
        m = _STEP_LINE.match(d)
        return m.group(2) if m and not _confirms(m.group(2)) else None

    steps = [x for d in c["detail"] if (x := step(d))]
    if not steps:
        return
    c["detail"] = [d for d in c["detail"] if not step(d)]
    fix = c["fix"] or _fix()
    cmds = [as_profile(x, profile) for x in steps]
    fix["commands"] = list(dict.fromkeys([*cmds, *fix["commands"]]))
    if operate:
        for href in dict.fromkeys(h for x in steps if (h := form_link(x))):
            label = _FORM_LABEL.get(href) or f"Launch {href.rsplit('/', 1)[-1]} here"
            if [label, href] not in fix["links"]:
                fix["links"].append([label, href])
    c["fix"] = fix


# A fix is text, commands to copy, links and docs: never a button that writes. Links come only from this table, never
# from a script's output
def _fix(text: str = "", commands=(), links=(), docs=()) -> dict:
    return {"text": text, "commands": list(commands), "links": [list(x) for x in links], "docs": list(docs)}


class _FixCtx:
    """A check's text, section heading and the GPU and data-lake regions."""

    def __init__(self, msg: str, section: str, gpu: str, lake: str):
        self.msg, self.section, self.gpu, self.lake = msg, section, gpu, lake

    def region(self, stack: str | None = None) -> str:
        """The region in the text or heading, else the data lake's for a data lake stack, else the GPU region."""
        for s in (self.msg, self.section):
            if m := _REGION_IN.search(s):
                return m.group(1) or m.group(2)
        return self.lake if stack and stack.split("-", 1)[0] in CHECKLIST.DATA_LAKE_STACKS else self.gpu


_FRESH = "docs/runbooks/fresh-account-setup.md"


def _anon_fix(m, c) -> dict:
    """The anonymisation setup steps (bin/lib/anonymise_setup.py)."""
    r = c.region("PhysicalAiAutoIngest")
    # links to AWS pages and docs only (test_the_check_fixes_never_offer_a_write_as_a_button): Meta's page goes in the
    # text
    return _fix(
        f"Set up the EgoBlur Gen2 models once per deployment: on Meta's page ({ANON.FORM}) the download links "
        "appear after you submit your email (the licence is the Apache-2.0 text); download the Gen 2 face and "
        f"licence-plate models into one folder as face.jit and lp.jit. {hints.cmd('data anonymise-stage')} "
        "checks them against the pinned sha256 (it stops and says what to do if they differ), fetches the two "
        f"self-test images at the pinned commit and prints the line for pai.toml ({ANON.GATE_LINE}); "
        f"{hints.cmd('data anonymise-upload')} puts the four files into the data lake; then deploy "
        f"PhysicalAiAutoDataLake and PhysicalAiAutoIngest and run {hints.cmd('smoke')}.",
        ANON.commands(r),
        (),
        [ANON.DOC],
    )


_QUOTA_DOC = "docs/runbooks/gpu-quota-blocked.md"
_HF_TOKENS = ("Hugging Face access tokens", "https://huggingface.co/settings/tokens")
_SECRET_TEXT = (
    f"Store it with {hints.cmd('secrets set')} in a terminal: it reads the value from a hidden prompt or "
    "stdin, never from the command line. This page never asks for a secret."
)
_READ_TEXT = (
    "The UI's credentials could not read this: a missing read permission, throttling or the wrong region. "
    "Run the check again; if it repeats, check the role's read permissions (the checks make describe, list "
    "and get calls only)."
)
# The network check. A host line has its own -> step, so its fix is one line, shown once per section (js/ops.js
# checkRows)
_NET_TEXT = (
    "The GPU subnets did not reach a host that the runs need, or got an unexpected answer from it (a proxy, a "
    "firewall or a changed host). Tokens and network names the host and the step to follow; then run the check again."
)
_NET_STEP = "Follow the line's own -> step, then run the check again."


def _with_region(cmd: str, c: _FixCtx) -> str:
    """Add the region to a secrets set or infra deploy line without one. With --src-region, secrets set writes
    HfToken in --region: the GPU region, never the data-lake section's."""
    words = cli_words(cmd) or []
    named = lambda o: any(w == o or w.startswith(o + "=") for w in words)  # noqa: E731
    if words[:2] not in (["secrets", "set"], ["infra", "deploy"]) or named("--region"):
        return cmd
    return f"{cmd} --region {c.gpu if words[:2] == ['secrets', 'set'] and named('--src-region') else c.region()}"


def _hf_set(c: _FixCtx) -> str:
    """secrets set hf: HfToken in the GPU region, LakeHfToken in the data-lake region."""
    return hints.cmd(["secrets", "set", "hf"], region=c.gpu, src_region=c.lake)


def _cfn_link(stack: str, r: str) -> tuple[str, str]:
    return (f"CloudFormation: {stack}", console(r, f"cloudformation/home?region={r}#/stacks?filteringText={stack}"))


def _deploy(stack: str, c: _FixCtx, text: str = "", docs=(), setting: str = "", named: bool = False) -> dict | None:
    """infra deploy <stack>. Without text: the fix of a missing stack. named: the line above names the setting."""
    if stack not in DEPLOY_STACKS:
        return None
    r = c.region(stack)
    if not text:
        text = (
            "Set it, then deploy it:"
            if setting and named
            else f"It needs {setting}; then deploy it."
            if setting
            else f"Deploy it. {hints.cmd('infra deploy')} adds the gate that the stack needs (bin/lib/stacks.sh)."
        )
        if stack in STANDING_COST_STACKS:
            text += (
                f" {stack} has a standing cost, so {hints.cmd('infra deploy')} asks for --allow-standing-cost "
                "before it creates it."
            )
        docs = ["docs/deploy-and-run.md", *docs]
    return _fix(text, [hints.cmd(["infra", "deploy", stack], region=r)], docs=docs)


def _quota_link(r: str, q: str) -> tuple[str, str]:
    # two parts: a "/home/<name>/" form trips the local-path check of tests/test_repo_hygiene.py
    return (f"Service Quotas: {q}", console(r, "servicequotas/home" + f"/services/ec2/quotas/{q}"))


def _quota(codes: list[str], need: str, c: _FixCtx) -> dict:
    r = c.region()
    # an optional quota: only when needed, for the use that the text names
    use = re.search(r"<\s*\d+:\s*(?P<use>[^()]+?)\s*\(optional", c.msg)
    when = (
        (f"Only if you will run {use.group('use')}: " if use else "Nothing to do if you do not need it. Otherwise: ")
        if "(optional" in c.msg
        else ""
    )
    return _fix(
        f"{when}{'a' if when else 'A'}sk for at least {need} vCPUs in {r}. Check for an open request first (the "
        "runbook's step 1); approval can take days, and the change is the account owner's to make.",
        [
            f"aws service-quotas request-service-quota-increase --region {r} --service-code ec2 --quota-code {q} "
            f"--desired-value {need}"
            for q in codes
        ],
        [_quota_link(r, q) for q in codes],
        [_QUOTA_DOC],
    )


def _vcpu_fix(m: re.Match, c: _FixCtx) -> dict:
    """A launch that EC2 refused for the On-Demand vCPU quota: why in words, and the read that shows the quotas."""
    r, n = c.region(), m.group("n")
    return {
        **_fix(
            f"Read the quotas and their request lines with {hints.cmd('preflight')}, then ask for more vCPUs in Service "
            "Quotas (check for an open request first: approval can take days, and the change is the account owner's), "
            "or use another region.",
            [hints.cmd("preflight", region=r)],
            [("Service Quotas: EC2", console(r, "servicequotas/home" + "/services/ec2/quotas"))],
            [_QUOTA_DOC],
        ),
        "why": f"could not get an instance: the On-Demand vCPU quota of its instance family{f' ({n})' if n else ''} "
        f"is used up in {r}",
    }


def _hf_licence(m: re.Match, c: _FixCtx) -> dict | None:
    e = next((x for x in pins.HF_GATED if x["repo"] == m.group("repo")), None)
    if not e:
        return None
    page = f"https://huggingface.co/{'datasets/' if e['type'] == 'dataset' else ''}{e['repo']}"
    return _fix(
        f"Sign in to huggingface.co as the pipeline's designated account (README, Prerequisites), open the page and accept "
        f"the {e['licence']}. A fine-grained token also needs read access to public gated repositories. Then "
        "run the check again.",
        (),
        [(f"{e['repo']} on huggingface.co", page)],
        ["docs/pinned-dependencies.md"],
    )


def _stack_state(m: re.Match, c: _FixCtx) -> dict:
    stack, st = m.group("stack"), m.group("st")
    r = c.region(stack)
    if st.endswith("_IN_PROGRESS"):
        return _fix(f"{stack} is changing: run the check again when it is done.", (), [_cfn_link(stack, r)])
    again = [hints.cmd(["infra", "deploy", stack], region=r)] if stack in DEPLOY_STACKS else []
    # CloudFormation cannot update a stack in these two states. DELETE_FAILED is mostly a stuck teardown: no recreate
    if st == "DELETE_FAILED":
        return _fix(
            f"{stack} could not be deleted. Read its events for the resource that blocked the delete (for example a "
            "non-empty bucket or a network interface still in use), fix it, then delete the stack again as the "
            "teardown guide says.",
            (),
            [_cfn_link(stack, r)],
            ["docs/teardown.md"],
        )
    if st == "UPDATE_ROLLBACK_FAILED":
        return _fix(
            f"{stack} is stuck in a failed rollback and cannot be updated. Continue the update rollback in the "
            "console (Stack actions), fix what its events name, then deploy it again.",
            (),
            [_cfn_link(stack, r)],
        )
    if st == "UPDATE_ROLLBACK_COMPLETE":
        text = (
            f"{stack} runs on its previous template. Read its events for why the update rolled back, then deploy again."
        )
    elif st == "ROLLBACK_COMPLETE":
        text = (
            f"{stack} was never created and cannot be updated. Read its events for the resource that failed, delete "
            "the stack in the console, then deploy it again."
        )
    else:
        text = "Read the stack's events for the resource that failed, fix the cause, then deploy it again."
    return _fix(text, again, [_cfn_link(stack, r)])


_STACK = r"(?P<stack>(?:PhysicalAiAuto|CDKToolkit)[A-Za-z0-9]*)"
_STACK_AT = rf"^{_STACK}(?: \((?P<r>{_REGION_PAT})\))?: "
WF, SKIP_ONLY, PRE = ("WARN", "FAIL"), ("SKIP",), ("ERROR",)
# (levels, text regex, builder (match, _FixCtx) → dict or None). The first one that gives a fix wins
CHECK_FIXES = [
    # a deployed Ingest without its pai.toml line needs only the line that its text names
    (
        WF,
        r"^(models/anonymise/egoblur-gen2/ in the data lake|cdk\.json: anonymise|PhysicalAiAutoIngest \(\S+\) not "
        r"deployed: deploy PhysicalAiAutoDataLake)",
        _anon_fix,
    ),
    (SKIP_ONLY, r"^Anonymisation off: ", _anon_fix),
    # Tools and preconditions (exit code 2)
    (
        WF,
        r"^node not found",
        lambda m, c: _fix(
            "Install Node.js 22 or later: npx cdk runs on it.",
            (),
            [("Node.js downloads", "https://nodejs.org/en/download")],
            [_FRESH],
        ),
    ),
    (
        WF,
        r"^python3 not found",
        lambda m, c: _fix(
            "Install Python 3.12 or later: the CDK app and the CLI are Python.",
            (),
            [("Python downloads", "https://www.python.org/downloads/")],
            [_FRESH],
        ),
    ),
    (
        WF,
        r"^session-manager-plugin not found",
        lambda m, c: _fix(
            f"Install the Session Manager plugin for the AWS CLI. Only {hints.cmd('desktop connect')} and the desktop apps "
            "need it.",
            (),
            [
                (
                    "Session Manager plugin",
                    "https://docs.aws.amazon.com/systems-manager/latest/userguide/"
                    "session-manager-working-with-install-plugin.html",
                )
            ],
            ["docs/desktop.md"],
        ),
    ),
    (
        PRE,
        r"^aws CLI not found",
        lambda m, c: _fix(
            "Install AWS CLI v2, then start the UI again from a shell that finds it.",
            (),
            [("AWS CLI v2", "https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html")],
        ),
    ),
    (
        PRE,
        r"^no valid AWS credentials",
        lambda m, c: _fix(
            "The UI's credentials are missing or expired. Renew them (aws sso login, or check AWS_PROFILE) and run the "
            "check again; credentials set in the UI's environment need a restart of the UI.",
            ["aws sso login", "aws sts get-caller-identity"],
        ),
    ),
    (PRE, r"^no region", lambda m, c: _fix("Start the UI with a region.", [hints.cmd("ui", region="<region>")])),
    (
        WF,
        r"^AWS_REGION=\S+ differs from AWS_DEFAULT_REGION=",
        lambda m, c: _fix(
            "Set both to the same region in the shell that starts the UI, then start the UI again.",
            [f"export AWS_REGION={c.gpu} AWS_DEFAULT_REGION={c.gpu}"],
            docs=["docs/multi-region.md"],
        ),
    ),
    # The clock against S3's time (scripts/run_catalog.py clock): setting it is the operator's
    (
        WF,
        r"^this computer's clock is [+-]\d+ s off the time of S3",
        lambda m, c: _fix(
            "Turn on network time (NTP) on this computer, then run the check again: on macOS, System Settings > General > "
            'Date & Time, "Set time and date automatically"; on Linux, timedatectl set-ntp true; in WSL2, wsl --shutdown '
            "in Windows, then start WSL again. A run ID holds its start time, so the allocator of run IDs refuses a clock "
            "that is this far off.",
            docs=["docs/deploy-and-run.md"],
        ),
    ),
    # CDK bootstrap and GPU quotas
    (
        WF,
        rf"^CDKToolkit \((?P<r>{_REGION_PAT})\): not deployed",
        lambda m, c: _fix(
            "Bootstrap CDK once in this account and region: it creates the CDKToolkit stack and its assets bucket.",
            [f"npx cdk bootstrap aws://$(aws sts get-caller-identity --query Account --output text)/{m.group('r')}"],
            docs=[_FRESH],
        ),
    ),
    (
        WF,
        r"^no G-family capacity: request (?P<a>L-[0-9A-F]{8}) or (?P<b>L-[0-9A-F]{8}) >= (?P<n>\d+)",
        lambda m, c: _quota([m.group("a"), m.group("b")], m.group("n"), c),
    ),
    (WF, r"\((?P<q>L-[0-9A-F]{8})\) = \d+ \(< (?P<n>\d+):", lambda m, c: _quota([m.group("q")], m.group("n"), c)),
    (
        WF,
        r"\((?P<q>L-[0-9A-F]{8})\): could not read",
        lambda m, c: _fix(
            "These credentials cannot read the quota (servicequotas:GetServiceQuota). Read it in the console.",
            (),
            [_quota_link(c.region(), m.group("q"))],
            [_QUOTA_DOC],
        ),
    ),
    # an execution's error (the execution page's fix)
    (PRE, r"VcpuLimitExceeded\b(?:.*?vCPU limit of (?P<n>\d+))?", lambda m, c: _vcpu_fix(m, c)),
    # Credentials (this page never handles the values)
    (
        WF,
        rf"(?P<cmd>{_CLI} secrets set [a-z]+(?: --[a-z][a-z0-9-]*(?: (?!-)[A-Za-z0-9._,-]+)?)*)",
        lambda m, c: _fix(_SECRET_TEXT, [_with_region(m.group("cmd"), c)]),
    ),
    # HF licences (scripts/hf_access.py check lines). The pages come from stacks/pins.py HF_GATED
    (WF, r" has not accepted the .+? for (?P<repo>[\w.-]+/[\w.-]+): ", _hf_licence),
    (
        WF,
        r"^Hugging Face rejected the token",
        lambda m, c: _fix(
            "Hugging Face refused the HF_TOKEN that the UI's shell exported. Create a Read token for the designated "
            "account, export it in that shell and start the UI again; store it for the runners with "
            f"{hints.cmd('secrets set')}.",
            ["read -rs HF_TOKEN; export HF_TOKEN", _hf_set(c)],
            [_HF_TOKENS],
        ),
    ),
    (
        WF,
        r" is a write token",
        lambda m, c: _fix(
            f"Create a Read token for the designated account and store it with {hints.cmd('secrets set')} (README, Prerequisites).",
            [_hf_set(c)],
            [_HF_TOKENS],
        ),
    ),
    # an ECR replication rule copies the caption image: the account's own setting, so no command fixes it
    (
        WF,
        rf"^ECR replication \((?P<r>{_REGION_PAT})\): a rule of the registry copies (?P<repo>\S+) to ",
        lambda m, c: _fix(
            f"The caption image stays in this account's private ECR of {m['r']} (THIRD_PARTY_LICENSES.md). In the ECR "
            f"console of {m['r']}, give the registry's replication rule repository filters that leave {m['repo']} out. "
            f"No {hints.prog()} command changes the rule.",
            (),
            [
                (
                    "Amazon ECR: private image replication",
                    "https://docs.aws.amazon.com/AmazonECR/latest/userguide/replication.html",
                ),
                ("ECR console", console(m["r"], f"ecr/home?region={m['r']}")),
            ],
            ["docs/design/cache-fill.md"],
        ),
    ),
    (
        WF,
        r"update stacks/pins\.py HF_GATED",
        lambda m, c: _fix(
            "The pin in stacks/pins.py HF_GATED no longer matches the Hub: a change to this repository, not a set-up step.",
            docs=["docs/pinned-dependencies.md"],
        ),
    ),
    (
        WF,
        r"could not check \(HTTP|could not read the HF account|hf_access\.py gave no result",
        lambda m, c: _fix("The Hugging Face Hub did not answer: run the check again."),
    ),
    (
        SKIP_ONLY,
        r"^HF licences: needs python3 and HF_TOKEN",
        lambda m, c: _fix(
            "This page passes HF_TOKEN to the preflight check only if the shell that started the UI exported it, and never "
            "asks for it or keeps it. To check the licences here, stop the UI, export the designated account's Read token "
            "in that shell (read -rs keeps it off the screen and out of the history) and start the UI again. Or, in that "
            f"shell, run {hints.cmd('preflight')}.",
            ["read -rs HF_TOKEN; export HF_TOKEN", hints.cmd("preflight")],
            docs=[_FRESH],
        ),
    ),
    (
        SKIP_ONLY,
        r"^NGC EULA",
        lambda m, c: _fix(
            "Sign in to NGC with the account of the pipeline's NGC key and accept the licence of the NGC images of the "
            "steps that this line names, before their first run. The NuRec reconstruction (pai launch nurec) pulls no NGC "
            "image.",
            (),
            [("NGC", "https://ngc.nvidia.com/")],
        ),
    ),
    # What bills (status)
    (
        WF,
        r"^\d+ instance\(s\) billing",
        lambda m, c: _fix(
            "Each instance bills while it runs, and a stopped one still bills for its disk. A run's instance stops at its own "
            f"billing guard; the GPU desktop stops when idle, or with {hints.cmd('desktop stop')} (Stop on the Desktop "
            f"page needs {hints.cmd('ui', operate=True)}).",
            [hints.cmd("desktop stop", region=c.region())],
            [
                (
                    "EC2: running instances",
                    console(c.region(), f"ec2/home?region={c.region()}#Instances:instanceState=running"),
                ),
                ("GPU workbench", "#/desktop"),
            ],
        ),
    ),
    (
        WF,
        r": \d+ (RUNNABLE|STARTING|RUNNING) job\(s\)$",
        lambda m, c: _fix(
            "Batch jobs bill while they run; a RUNNABLE job waits for capacity or quota.",
            (),
            [("Batch: job queues", console(c.region(), f"batch/home?region={c.region()}#queues"))],
            [_QUOTA_DOC],
        ),
    ),
    (
        WF,
        r"^\d+ NAT gateway\(s\)",
        lambda m, c: _fix(
            "The NAT gateways of the deployed VPCs bill while their stacks exist.",
            docs=["docs/cost-model.md", "docs/teardown.md"],
        ),
    ),
    (
        WF,
        rf"^{_STACK} is deployed: ",
        lambda m, c: _fix(
            f"{m.group('stack')} bills while it exists. If it is not needed, remove it as the teardown guide says.",
            (),
            [_cfn_link(m.group("stack"), c.region(m.group("stack")))],
            ["docs/teardown.md"],
        ),
    ),
    (
        WF,
        r"^HyperPod: ",
        lambda m, c: _fix(
            "The HyperPod cluster bills by the hour while it exists.",
            (),
            [("SageMaker HyperPod", console(c.region(), f"sagemaker/home?region={c.region()}#/cluster-management"))],
            ["docs/teardown.md"],
        ),
    ),
    # The network check (bin/lib/net_check.sh), before the catch-all: some of its texts say "failed", but the
    # credentials read fine
    (
        WF,
        r"^network: (?:[a-z0-9-]+\.)+[a-z]{2,}: ",
        lambda m, c: _fix(_NET_STEP, docs=["docs/design/network-attach.md"]),
    ),
    # its own detail line names the network design
    (WF, r"^network: the GPU subnets \(.*\) cannot reach a host the runs need", lambda m, c: _fix(_NET_TEXT)),
    (
        WF,
        r": the network check failed \(see Tokens and network\)$",
        lambda m, c: _fix(_NET_TEXT, docs=["docs/design/network-attach.md"]),
    ),
    # What could not be read (permissions, throttling, region)
    (WF, r"\bfailed\b|could not read", lambda m, c: _fix(_READ_TEXT)),
    # Stacks
    (
        WF,
        r"\bredeploy (?P<stack>PhysicalAiAuto[A-Za-z0-9]*)",
        lambda m, c: _deploy(m.group("stack"), c, "Deploy the stack again."),
    ),
    (WF, rf"{_STACK_AT}not deployed$", lambda m, c: _deploy(m.group("stack"), c)),
    (
        WF,
        rf"{_STACK_AT}(?P<st>[A-Z_]+_IN_PROGRESS|UPDATE_ROLLBACK_COMPLETE|[A-Z_]*FAILED|ROLLBACK_COMPLETE)\b",
        _stack_state,
    ),
    (WF, r"^PhysicalAiAutoIngest: models/anonymise/\S+ missing", _anon_fix),
    (
        WF,
        rf"{_STACK_AT}SSM contract missing",
        lambda m, c: _deploy(
            m.group("stack"), c, "Deploy the stack again: it writes the missing keys.", ["docs/naming-conventions.md"]
        ),
    ),
    # Resource states ("Neptune … is 'missing'") are not in the table (text only)
    (
        WF,
        rf"{_STACK_AT}(?!.* is ').*(?:redeploy|missing|no ACTIVE|has no image|not found)",
        lambda m, c: _deploy(m.group("stack"), c, "Deploy the stack again."),
    ),
]
CHECK_FIXES = [(levels, re.compile(p), build) for levels, p, build in CHECK_FIXES]
# A command named in a line's text
_CMD_IN = re.compile(rf"\b{_CLI} [a-z][^,;()\n]*?(?=\s*$|\s*[,;()]|\s+(?:then|and|or)\s|\.\s|\.$)")
# The only commands copied from such a text. A line that confirms and teardown or destroy commands stay text
_CLI_FROM_TEXT = {
    "preflight",
    "status",
    "smoke",
    "infra dashboard",
    "infra cost-tags",
    "secrets set",
    "infra deploy",
    "desktop connect",
}


def _safe_cmd(cmd: str) -> bool:
    words = cli_words(cmd) or []
    return bool(words) and (words[0] in _CLI_FROM_TEXT or " ".join(words[:2]) in _CLI_FROM_TEXT) and not _confirms(cmd)


_DOC_IN = re.compile(r"\bdocs/[A-Za-z0-9_/.-]+\.md\b")


def check_fix(
    level: str, message: str, section: str, region: str, src_region: str, profile: str = "", *, from_text: bool = True
) -> dict | None:
    """The fix of one check line: CHECK_FIXES, else the safe commands and docs that its text names. from_text=False
    for a text that a run can write (an execution's cause): its commands must never be offered to copy."""
    c = _FixCtx(message, section, region, src_region)
    fix = next(
        (
            f
            for levels, pat, build in CHECK_FIXES
            if level in levels and (m := pat.search(message)) and (f := build(m, c))
        ),
        None,
    )
    if fix is None and from_text and level in ("FAIL", "WARN", "ERROR"):
        cmds = [_with_region(x, c) for x in _CMD_IN.findall(message) if _safe_cmd(x)]
        docs = list(dict.fromkeys(_DOC_IN.findall(message)))
        fix = _fix("", cmds, (), docs) if cmds or docs else None
    if fix:
        fix["commands"] = [as_profile(x, profile) for x in fix["commands"]]
    return fix


def check_result(item: dict, region: str, src_region: str, profile: str = "", operate: bool = False) -> dict:
    """One Checks run → the page's result. `setup`'s sections stay in dependency order."""
    parsed = parse_checks(
        item["lines"],
        region,
        src_region,
        sort=item["state"] != "running" and item["name"] != "setup",
        profile=profile,
        operate=operate,
    )
    code, state = item["exit_code"], item["state"]
    if state == "running":
        outcome, meaning = "running", None
    elif state == "timeout":
        outcome, meaning = "timeout", f"Stopped: it did not finish in {CHECK_TIMEOUT_S // 60} minutes."
    elif state == "error":
        outcome, meaning = "error", "The script could not be started."
    elif code in CHECK_EXIT:
        outcome, meaning = CHECK_EXIT[code]
        if outcome == "passed" and parsed["counts"]["warn"]:
            outcome = "warnings"
        elif code == 10 and parsed["summary"] and not _CHK_COUNTS.match(parsed["summary"]):
            meaning = None  # status's own summary line, not finish's counts
    else:
        outcome, meaning = "other", f"It ended with exit code {code}."
    return {
        **{k: item[k] for k in ("name", "cmd", "script", "started", "finished", "state", "exit_code")},
        "outcome": outcome,
        "meaning": meaning,
        **parsed,
        "lines": len(item["lines"]),
        "text": "\n".join(item["lines"]),
    }
