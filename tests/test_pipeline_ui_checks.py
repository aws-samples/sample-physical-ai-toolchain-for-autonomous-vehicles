"""The UI's Checks page, the run page's record and results frame, and the Stage 8 results (AlpaSim's aggregate/ and
openscenario/). Offline: aws_fakes."""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path

import cfn
import pytest
from aws_fakes import (
    ACCOUNT,
    HF,
    LOOP_SM,
    P_BATCH,
    P_DONE,
    P_GYM,
    P_SIM,
    R_BATCH,
    R_DONE,
    R_GYM,
    R_SIM,
    T0,
    ru,
    run_json,
    run_key,
    ulid_run,
)
from helpers import cli_command as _cli_words
from helpers import load_module, page_js, ui_namespace, ui_source
from ui_fixtures import (
    NC_RUN,
    cache_aws,
    cache_build,
    cli,
    facts_of,
    flywheel_records,
    request,
)

# monkeypatch targets: the module whose code reads the name
from pipeline_cli.core import hints, prefixes
from pipeline_cli.ui import launches as ui_launches
from pipeline_cli.ui import results as ui_results
from stacks import pins

CLI = hints.prog()
ui = ui_namespace()
UI_SRC = ui_source()
ROOT = cfn.REPO_ROOT

# --- the Checks page (`preflight` / status / smoke) -------------------------------------------------------------
# A fake aws for the real check scripts: PhysicalAiAutoIngest up, PhysicalAiAutoBase rolled back, the NGC secret a
# placeholder, quotas G 64 / P unreadable / the rest 0; a desktop, a waiting GPU job and a NAT gateway bill.
CHECKS_AWS = r"""
args="$*"
opt() { n="$1"; shift; while [ $# -gt 0 ]; do [ "$1" = "$n" ] && { echo "$2"; return; }; shift; done; }
case "$args" in
  --version) echo "aws-cli/2.27.10 Python/3.13.3 Linux/6.1 source/x86_64" ;;
  "sts get-caller-identity"*) echo "arn:aws:sts::123456789012:assumed-role/Operator/me" ;;
  "cloudformation describe-stacks"*Outputs*) echo None ;;
  "cloudformation describe-stacks"*)
    case "$(opt --stack-name "$@")" in
      PhysicalAiAutoIngest) echo CREATE_COMPLETE ;;
      PhysicalAiAutoBase) echo UPDATE_ROLLBACK_COMPLETE ;;
      *) echo "An error occurred (ValidationError) when calling the DescribeStacks operation: Stack with id $(opt --stack-name "$@") does not exist" >&2; exit 254 ;;
    esac ;;
  "cloudformation describe-stack-resources"*NgcApiKey*) echo "arn:aws:secretsmanager:us-east-2:123456789012:secret:NgcApiKey-AbCdEf" ;;
  "cloudformation describe-stack-resources"*HfToken*) echo "arn:aws:secretsmanager:us-east-2:123456789012:secret:HfToken-AbCdEf" ;;
  "cloudformation list-stacks"*) printf 'PhysicalAiAutoIngest\tCREATE_COMPLETE\nPhysicalAiAutoBase\tUPDATE_ROLLBACK_COMPLETE\n' ;;  # pragma: allowlist secret  stack names and states of the fake aws
  "secretsmanager list-secret-version-ids"*NgcApiKey*) echo 1 ;;
  "secretsmanager list-secret-version-ids"*) echo 2 ;;
  "service-quotas get-service-quota"*L-DB2E81BA*) echo 64.0 ;;
  "service-quotas get-service-quota"*L-417A185B*) exit 255 ;;
  "service-quotas get-service-quota"*) echo 0.0 ;;
  "ssm describe-parameters"*) echo None ;;
  "ec2 describe-instances"*) printf 'i-0123456789abcdef0\tg6e.4xlarge\trunning\ton-demand\t2026-10-30T08:12:00+00:00\tpai-auto-desktop\n' ;;
  "batch describe-job-queues"*) echo pai-auto-gpu ;;
  "batch list-jobs"*RUNNABLE*) echo 1 ;;
  "batch list-jobs"*) echo 0 ;;
  "ec2 describe-nat-gateways"*) echo 1 ;;
  "eks list-clusters"*|"iam list-roles"*) echo "" ;;
  *) exit 254 ;;
esac
"""


def _check_lines(body: str) -> tuple[int, list[str]]:
    """The lines of bin/lib/checks.sh for a script `body` that runs after it, in the same shell."""
    with tempfile.TemporaryDirectory() as d:
        script = Path(d) / "body.sh"
        script.write_text(body + "\n")
        r = subprocess.run(
            ["bash", "-c", '. bin/lib/checks.sh\n. "$1"', "_", str(script)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            env={"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", d)},
        )
    return r.returncode, (r.stdout + r.stderr).splitlines()


def _ranks(checks):
    return [{"FAIL": 0, "WARN": 1}.get(c["level"], 2) for c in checks]


def test_checks_read_the_line_format_of_bin_lib_checks_sh():
    code, lines = _check_lines("""
        section "Tools"
        pass "aws CLI 2.27.10"
        warn "node not found (npx cdk needs Node.js 22+)"
        section "CDK bootstrap"
        fail "CDKToolkit (us-east-2): not deployed"
        echo "        -> npx cdk bootstrap aws://<account>/us-east-2"
        section "us-east-2 — running instances (Project=pai-auto)"
        printf '        %s\\n' "i-0123456789abcdef0 g6e.4xlarge running"
        warn "1 instance(s) billing (stopped ones still bill for EBS)"
        section "Licences"
        skip "NGC EULA of the NGC images that nurec-render alpagym curate pull (only these steps need the NGC key): not checkable from the CLI — accept it on ngc.nvidia.com"
        finish""")
    assert code == 4 and lines[-1] == "Summary: 1 pass, 2 warn, 1 skip, 1 fail"
    p = ui.parse_checks(lines, "us-east-2", "us-east-2")
    assert list(p["counts"].items()) == [("pass", 1), ("warn", 2), ("skip", 1), ("fail", 1)]
    assert p["summary"] == "1 pass, 2 warn, 1 skip, 1 fail"
    # failures first, then warnings, then the scripts' order; in a section too
    assert [s["title"] for s in p["sections"]] == [
        "CDK bootstrap",
        "Tools",
        "us-east-2 — running instances (Project=pai-auto)",
        "Licences",
    ]
    assert [c["level"] for c in p["sections"][1]["checks"]] == ["WARN", "PASS"]
    # an indented line is the detail of the check above it; before a section's first check, of the one below
    assert p["sections"][0]["checks"][0]["detail"] == ["-> npx cdk bootstrap aws://<account>/us-east-2"]
    assert p["sections"][2]["checks"][0]["detail"] == ["i-0123456789abcdef0 g6e.4xlarge running"]
    assert (
        ui.check_result(
            {
                "name": "preflight",
                "cmd": f"{CLI} preflight",
                "script": "bin/preflight.sh",
                "started": "a",
                "finished": "b",
                "state": "done",
                "exit_code": code,
                "lines": lines,
            },
            "us-east-2",
            "us-east-2",
        )["outcome"]
        == "failed"
    )

    # 10 is no pass and no failure, with warnings too
    def result(name, body):
        code, lines = _check_lines(body)
        item = {"name": name, "cmd": f"{CLI} {name}", "script": f"bin/{name}.sh", "started": "a", "finished": "b"}
        return code, ui.check_result(
            {**item, "state": "done", "exit_code": code, "lines": lines}, "us-east-2", "us-east-2"
        )

    for body, want in (
        ('pass "x"\nfinish', "passed"),
        ('pass "x"\nwarn "y"\nfinish', "warnings"),
        ('skip "x"\nfinish', "nothing"),
        ('warn "x"\nskip "y"\nfinish', "nothing"),
        ('precondition "no region: set REGION=..."', "precondition"),
    ):
        code, r = result("smoke", body)
        assert (r["outcome"], r["meaning"]) == (want, ui.CHECK_EXIT[code][1]), body
    assert set(ui.CHECK_EXIT) >= {0, 10, 4, 2}
    # status's own 10 (nothing is deployed or billing): its summary line says it, so no meaning
    code, nothing = result(
        "status", "pass \"no NAT gateways\"\nprintf '\\nSummary: nothing deployed or billing in x\\n'\nexit 10"
    )
    assert (code, nothing["outcome"], nothing["meaning"]) == (10, "nothing", None)
    assert nothing["summary"] == "nothing deployed or billing in x"
    assert r["errors"] == [
        {
            "level": "ERROR",
            "message": "no region: set REGION=...",
            "detail": [],
            "fix": {
                "text": "Start the UI with a region.",
                "commands": [f"{CLI} ui --region '<region>'"],
                "links": [],
                "docs": [],
            },
        }
    ]


@pytest.fixture
def check_scripts(tmp_path, monkeypatch):
    """The fake aws first on PATH, no region variables and no HF_TOKEN."""
    from helpers import write_exe

    (tmp_path / "bin").mkdir()
    write_exe(tmp_path / "bin", "aws", CHECKS_AWS)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    monkeypatch.setenv("HOME", str(tmp_path))
    for k in ("AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE", "HF_TOKEN", "OPERATE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("CLIP_ID", "00000000-0000-0000-0000-00000000dead")  # a stray shell variable


def _run_check(app, name):
    app.check_run({"name": name})
    for _ in range(600):
        if app.checks.running() is None:
            return app.checks_view()["checks"][name]
        time.sleep(0.1)
    raise AssertionError(f"{name} did not finish")


def _fix_of(result, start):
    hits = [c for s in result["sections"] for c in s["checks"] if c["message"].startswith(start)]
    assert hits, start
    return hits[0]["fix"]


def test_the_checks_run_the_real_scripts_and_say_how_to_fix_what_failed(fake, check_scripts):
    app = ui.App(fake)  # read-only: no --operate
    results = {name: _run_check(app, name) for name in ui.CHECKS}
    assert fake.calls == []  # the page reads nothing; the scripts make their own read-only calls
    for name, r in results.items():
        assert r["state"] == "done" and r["summary"] == "{pass} pass, {warn} warn, {skip} skip, {fail} fail".format(
            **r["counts"]
        ), (name, r["text"][-800:])
        assert {s["title"] for s in r["sections"]} == set(re.findall(r"^== (.+)$", r["text"], re.M)), name
        ranks = [min(_ranks(s["checks"]) or [2]) for s in r["sections"]]
        if name == "setup":  # setup keeps its order
            assert [s["title"] for s in r["sections"]] == re.findall(r"^== (.+)$", r["text"], re.M)
        else:
            assert ranks == sorted(ranks) and all(
                _ranks(s["checks"]) == sorted(_ranks(s["checks"])) for s in r["sections"]
            )
        assert "OPERATE" not in r["text"] and "dead" not in r["text"]
    pre, st = results["preflight"], results["status"]
    assert (pre["exit_code"], pre["outcome"]) == (4, "failed") and (st["exit_code"], st["outcome"]) == (0, "warnings")
    assert pre["sections"][0]["checks"][0]["level"] == "FAIL"
    boot = _fix_of(pre, "CDKToolkit (us-east-2): not deployed")
    assert boot["commands"] == [
        "npx cdk bootstrap aws://$(aws sts get-caller-identity --query Account --output text)/us-east-2"
    ] and boot["docs"] == ["docs/runbooks/fresh-account-setup.md"]
    spot = _fix_of(pre, "G/VT Spot (L-3819A6DF) = 0 (< 16")
    assert spot["commands"] == [
        "aws service-quotas request-service-quota-increase --region us-east-2 --service-code ec2 "
        "--quota-code L-3819A6DF --desired-value 16"
    ]
    assert spot["links"] == [
        [
            "Service Quotas: L-3819A6DF",
            "https://us-east-2.console.aws.amazon.com/servicequotas/home/" + "services/ec2/quotas/L-3819A6DF",
        ]
    ] and spot["docs"] == ["docs/runbooks/gpu-quota-blocked.md"]
    assert _fix_of(pre, "P on-demand (L-417A185B): could not read")["links"][0][0] == "Service Quotas: L-417A185B"
    assert _fix_of(pre, "PhysicalAiAutoNuRec (us-east-2): not deployed")["commands"] == [
        f"{CLI} infra deploy PhysicalAiAutoNuRec --region us-east-2"
    ]
    rolled = _fix_of(pre, "PhysicalAiAutoBase (us-east-2): UPDATE_ROLLBACK_COMPLETE")
    assert rolled["commands"] == [f"{CLI} infra deploy PhysicalAiAutoBase --region us-east-2"]
    assert rolled["links"][0][1].startswith("https://us-east-2.console.aws.amazon.com/cloudformation/")
    ngc = _fix_of(pre, "NGC API key still holds the generated placeholder")
    assert ngc["commands"] == [f"{CLI} secrets set ngc --region us-east-2"] and "never asks for a secret" in ngc["text"]
    # without HF_TOKEN in the UI's shell the licences are skipped, and the page says it never takes the token itself
    hf = _fix_of(pre, "HF licences: needs python3 and HF_TOKEN")
    assert "never asks for it or keeps it" in hf["text"]
    assert hf["commands"] == ["read -rs HF_TOKEN; export HF_TOKEN", f"{CLI} preflight"]
    # what bills links to where it is stopped
    inst = [c for s in st["sections"] for c in s["checks"] if c["message"].startswith("1 instance(s) billing")][0]
    assert inst["detail"] == [
        "i-0123456789abcdef0\tg6e.4xlarge\trunning\ton-demand\t2026-10-30T08:12:00+00:00\tpai-auto-desktop"
    ]
    assert ["GPU workbench", "#/desktop"] in inst["fix"]["links"]
    assert _fix_of(st, "pai-auto-gpu: 1 RUNNABLE job(s)")["links"][0][0] == "Batch: job queues"
    assert app.checks_view()["running"] is None and app.checks_view()["hf_token"] is False


def test_setup_steps_become_commands_to_copy_and_operate_links_to_the_forms():
    lines = [
        "== Cache fill\n",
        "  WARN  cache: default models not filled yet: cosmos_reason2_8b\n",
        f"        next: {CLI} cache fill --region us-east-2\n",
        "== Base / GPU\n",
        f"  FAIL  NGC API key still holds the generated placeholder — run: {CLI} secrets set ngc --region us-east-2\n",
        f"        next: {CLI} secrets set ngc --region us-east-2\n",
        "== Search\n",
        "  SKIP  Search off: PhysicalAiAutoSearch indexes the clips\n",
        "        next: make deploy STACKS=PhysicalAiAutoSearch\n",
        "        then: curl https://example.invalid\n",
        "== NuRec\n",
        "  PASS  NuRec ready: PhysicalAiAutoNuRec (us-east-2): CREATE_COMPLETE\n",
        f"        next: {CLI} launch nurec --clip-id '<uuid>' --region us-east-2\n",
        "== Ingest\n",
        "  PASS  Ingest ready\n",
        f"        next: {CLI} data upload '<video.mp4>' --drive '<drive>'\n",
        "== Lineage\n",
        "  SKIP  Lineage off\n",
        f"        next: {CLI} infra deploy PhysicalAiAutoLineage --allow-standing-cost\n",
        f"        then: {CLI} launch nurec --yes\n",
        "== Export\n",
        "  PASS  Export ready\n",
        f"        next: {CLI} launch alpamayo-export --region us-east-2\n",
        "Summary: 3 pass, 1 warn, 2 skip, 1 fail\n",
    ]
    item = {
        "name": "setup",
        "cmd": f"{CLI} setup",
        "script": "bin/setup.sh",
        "started": "a",
        "finished": "b",
        "state": "done",
        "exit_code": 4,
        "lines": lines,
    }
    r = ui.check_result(item, "us-east-2", "us-east-2", "operator")
    checks = {s["title"]: s["checks"][0] for s in r["sections"]}
    # the script's order, not the failures first
    assert list(checks) == ["Cache fill", "Base / GPU", "Search", "NuRec", "Ingest", "Lineage", "Export"]
    # a step becomes a command to copy, with the UI's profile
    assert checks["Cache fill"]["fix"]["commands"] == [f"{CLI} cache fill --region us-east-2 --profile operator"]
    assert checks["Cache fill"]["detail"] == [] and checks["Cache fill"]["fix"]["links"] == []
    ngc = checks["Base / GPU"]["fix"]
    assert ngc["commands"] == [f"{CLI} secrets set ngc --region us-east-2 --profile operator"] and ngc["text"]
    assert checks["Ingest"]["fix"]["commands"] == [
        f"{CLI} data upload '<video.mp4>' --drive '<drive>' --profile operator"
    ]
    # only CLI, cdk bootstrap and quota commands that do not confirm (--allow-standing-cost, --yes); the rest is text
    assert checks["Search"]["fix"] is None and checks["Search"]["detail"] == [
        "next: make deploy STACKS=PhysicalAiAutoSearch",
        "then: curl https://example.invalid",
    ]
    assert checks["Lineage"]["fix"] is None and checks["Lineage"]["detail"] == [
        f"next: {CLI} infra deploy PhysicalAiAutoLineage --allow-standing-cost",
        f"then: {CLI} launch nurec --yes",
    ]
    # --operate: a link to the form of the same command
    on = ui.check_result(item, "us-east-2", "us-east-2", "", operate=True)
    links = {s["title"]: s["checks"][0]["fix"]["links"] for s in on["sections"] if s["checks"][0]["fix"]}
    assert links["Cache fill"] == [["Fill the cache here", "#/cache"]] and links["Ingest"] == [
        ["Upload here", "#/step/ingest"]
    ]
    assert links["NuRec"] == [["Launch nurec here", "#/launch/nurec"]] and links["Base / GPU"] == []
    assert links["Export"] == [["Launch alpamayo-export here", "#/launch/alpamayo-export"]]
    form = ui.form_link
    assert [form(c) for c in ("make upload-video DRIVE=d FILE=f", "make desktop", "make nurec")] == [None] * 3
    assert [
        form(f"{CLI} {c}")
        for c in (
            "data upload f --drive d",
            "search query x",
            "search embed",
            "desktop launch",
            "desktop stop",
            "launch alpamayo-export",
            "infra deploy x",
            "cache fill",
        )
    ] == ["#/step/ingest", "#/step/search", None, "#/desktop", None, "#/launch/alpamayo-export", None, "#/cache"]


def test_the_data_lake_fill_lines_keep_their_src_region_and_link_to_the_cache_page():
    """A secrets set line with --src-region also gets the GPU region; the HF token fixes write LakeHfToken too."""
    repo_ = "pai-auto/cache/caption"
    lines = [
        "== Data-lake fill of the captions (us-west-2)\n",
        "  WARN  data-lake cache: default models not filled yet (0 of 1): cosmos_guardrail1_lists\n",
        f"        next: {CLI} cache fill --models cosmos_guardrail1_lists --region us-east-2 --src-region us-west-2\n",
        f"  WARN  LakeHfToken: still the generated placeholder — run: {CLI} secrets set hf --overwrite --src-region "
        "us-west-2\n",
        f"  WARN  ECR replication (us-west-2): a rule of the registry copies {repo_} to eu-west-1: the caption image "
        f"stays in this account's private ECR of us-west-2 (THIRD_PARTY_LICENSES.md); give the rule repository filters "
        f"that leave {repo_} out\n",
        "== Hugging Face\n",
        "  FAIL  Hugging Face rejected the token (HTTP 401)\n",
        "Summary: 0 pass, 3 warn, 0 skip, 1 fail\n",
    ]
    item = {
        "name": "preflight",
        "cmd": f"{CLI} preflight",
        "script": "bin/preflight.sh",
        "started": "a",
        "finished": "b",
        "state": "done",
        "exit_code": 1,
        "lines": lines,
    }
    r = ui.check_result(item, "us-east-2", "us-west-2", "")
    fill = _fix_of(r, "data-lake cache")
    assert fill["commands"] == [
        f"{CLI} cache fill --models cosmos_guardrail1_lists --region us-east-2 --src-region us-west-2"
    ]
    # the GPU region, not the data-lake section's
    assert _fix_of(r, "LakeHfToken")["commands"] == [
        f"{CLI} secrets set hf --overwrite --src-region us-west-2 --region us-east-2"
    ]
    rep = _fix_of(r, "ECR replication")
    assert rep["commands"] == [] and f"leave {repo_} out" in rep["text"]
    assert any(href.startswith("https://docs.aws.amazon.com/AmazonECR/") for _, href in rep["links"])
    assert (
        f"{CLI} secrets set hf --region us-east-2 --src-region us-west-2"
        in _fix_of(r, "Hugging Face rejected")["commands"]
    )
    on = ui.check_result(item, "us-east-2", "us-west-2", "", operate=True)
    assert ["Fill the cache here", "#/cache"] in _fix_of(on, "data-lake cache")["links"]


def test_a_hugging_face_licence_line_links_to_the_page_of_its_pin(monkeypatch):
    """For each HF_GATED repository: a WARN when only one command needs it ("only"), else a FAIL."""
    hf = load_module("hf_access_for_checks", ROOT / "scripts/hf_access.py")
    monkeypatch.setattr(hf, "_get", lambda *a, **k: (403, b""))
    for e in pins.HF_GATED:
        level, msg, missing = hf._check_repo(e, "pai-bot", "token", False)
        fix = ui.check_fix(level, msg, "Licences", "us-east-2", "us-east-2")
        page = f"https://huggingface.co/{'datasets/' if e['type'] == 'dataset' else ''}{e['repo']}"
        want = "WARN" if e.get("only") else "FAIL"
        assert (level, missing) == (want, True) and fix["links"] == [[f"{e['repo']} on huggingface.co", page]], msg
        assert e["licence"] in fix["text"] and fix["commands"] == []


@pytest.mark.parametrize(
    "level,message,section,want",
    [
        # a stack in the data lake region when the line names none
        (
            "WARN",
            "PhysicalAiAutoLineage: SSM contract missing under /pai-auto/lineage/: athena-workgroup — deploy "
            "the stack again (the scripts read these keys)",
            "Flag-gated stacks",
            [f"{CLI} infra deploy PhysicalAiAutoLineage --region us-east-1"],
        ),
        (
            "WARN",
            "PhysicalAiAutoBase (us-west-2): not deployed",
            "Stacks",
            [f"{CLI} infra deploy PhysicalAiAutoBase --region us-west-2"],
        ),
        (
            "FAIL",
            "HF token: no such secret in PhysicalAiAutoBase (us-east-2) — redeploy PhysicalAiAutoBase",
            "Credentials",
            [f"{CLI} infra deploy PhysicalAiAutoBase --region us-east-2"],
        ),
        # the script's own command; its region added if missing
        (
            "FAIL",
            f"NGC API key still holds the generated placeholder — run: {CLI} secrets set ngc --region us-east-2",
            "Credentials",
            [f"{CLI} secrets set ngc --region us-east-2"],
        ),
        (
            "FAIL",
            f"NGC API key still holds the generated placeholder — run: {CLI} secrets set ngc",
            "us-west-2 — secrets",
            [f"{CLI} secrets set ngc --region us-west-2"],
        ),
        # a stack the repository does not deploy gets no infra deploy
        ("WARN", "PhysicalAiAutoSomethingElse (us-east-2): not deployed", "Stacks", None),
        # CloudFormation cannot update a stack in these states; DELETE_FAILED is a stuck teardown, not one to re-create
        ("FAIL", "PhysicalAiAutoNuRec: DELETE_FAILED", "us-east-2 — stacks", []),
        ("FAIL", "PhysicalAiAutoNuRec: UPDATE_ROLLBACK_FAILED", "us-east-2 — stacks", []),
        (
            "FAIL",
            "PhysicalAiAutoNuRec: UPDATE_FAILED",
            "us-east-2 — stacks",
            [f"{CLI} infra deploy PhysicalAiAutoNuRec --region us-east-2"],
        ),
        # the operator sets the clock: no command
        (
            "FAIL",
            "this computer's clock is -600 s off the time of S3 (the limit is 60 s): set the clock (NTP), then start "
            "again",
            "Region and credentials",
            [],
        ),
    ],
)
def test_check_fixes_name_the_command_and_its_region(level, message, section, want):
    fix = ui.check_fix(level, message, section, "us-east-2", "us-east-1")
    assert (fix["commands"] if fix else None) == want


def test_a_network_line_gets_the_network_fix_not_the_credentials_text():
    # a host line of the network check has its own -> step
    net, doc = "Tokens and network", ["docs/design/network-attach.md"]
    for level, msg in (
        (
            "FAIL",
            "network: us.aws.cdn.hf.co: HTTP request failed after the TLS handshake (TimeoutError) after 5.1 s "
            "(Hugging Face downloads)",
        ),
        (
            "FAIL",
            "network: us.aws.cdn.hf.co: HTTP request failed: no answer 5 s after the request (TimeoutError) after "
            "5.1 s (Hugging Face downloads)",
        ),
        ("FAIL", "network: pypi.org: TCP connect timed out on 443 after 5.0 s (pip / uv index)"),
        ("FAIL", "network: pypi.org: DNS lookup failed (Name or service not known) after 0.1 s (pip / uv index)"),
        ("FAIL", "network: github.com: proxy or firewall answer: HTTP 407 from a proxy (git clone)"),
        ("WARN", "network: pypi.org: HTTP status 403 (expected 200 or 206) in 0.40 s (pip / uv index)"),
    ):
        fix = ui.check_fix(level, msg, net, "us-east-2", "us-east-2")
        assert fix["text"] == "Follow the line's own -> step, then run the check again.", msg
        assert fix["docs"] == doc and fix["commands"] == [], msg
    # the Base / GPU line names the design itself
    gpu = "network: the GPU subnets (us-east-2) cannot reach a host the runs need (see Tokens and network)"
    for level, msg, section, docs in (
        ("FAIL", gpu, "Base / GPU", []),
        ("WARN", "Cache fill: the network check failed (see Tokens and network)", "Cache fill", doc),
    ):
        fix = ui.check_fix(level, msg, section, "us-east-2", "us-east-2")
        assert "did not reach a host" in fix["text"] and "credentials" not in fix["text"], msg
        assert fix["docs"] == docs and fix["commands"] == [], msg
    # the attached-network lines of preflight are not about a host of the runs
    for level, msg in (
        ("WARN", "network: python3 not found (it reads vpc_id / private_subnets of pai.toml [network])"),
        ("FAIL", "network: stacks/network.py preflight gave no result"),
    ):
        fix = ui.check_fix(level, msg, "Network", "us-east-2", "us-east-2")
        assert not fix or not any(x in fix["text"] for x in ("did not reach a host", "-> step")), msg


def test_a_failed_delete_or_rollback_points_to_the_console_and_the_teardown_guide():
    gone = ui.check_fix("FAIL", "PhysicalAiAutoNuRec: DELETE_FAILED", "us-east-2 — stacks", "us-east-2", "us-east-2")
    assert gone["docs"] == ["docs/teardown.md"]
    assert gone["links"][0][0] == "CloudFormation: PhysicalAiAutoNuRec" and "deploy" not in gone["text"]
    stuck = ui.check_fix(
        "FAIL", "PhysicalAiAutoNuRec: UPDATE_ROLLBACK_FAILED", "us-east-2 — stacks", "us-east-2", "us-east-2"
    )
    assert stuck["links"][0][0] == "CloudFormation: PhysicalAiAutoNuRec"


def test_the_copied_commands_carry_the_ui_s_profile(monkeypatch):
    # a command pasted on another profile acts on that account; offline CLI commands stay as they are
    p = "pai-sandbox"
    assert ui.as_profile(f"{CLI} launch list", p) == f"{CLI} launch list"
    assert ui.check_fix("WARN", "PhysicalAiAutoBase (us-west-2): not deployed", "Stacks", "us-east-2", "us-east-2", p)[
        "commands"
    ] == [f"{CLI} infra deploy PhysicalAiAutoBase --region us-west-2 --profile {p}"]
    boot = ui.check_fix("WARN", "CDKToolkit (us-east-2): not deployed", "CDK", "us-east-2", "us-east-2", p)["commands"][
        0
    ]
    assert boot == (
        f"AWS_PROFILE={p} npx cdk bootstrap aws://$(AWS_PROFILE={p} aws sts get-caller-identity --query "
        "Account --output text)/us-east-2"
    )
    hf = ui.check_fix("SKIP", "HF licences: needs python3 and HF_TOKEN", "Licences", "us-east-2", "us-east-2", p)
    assert hf["commands"] == ["read -rs HF_TOKEN; export HF_TOKEN", f"{CLI} preflight --profile {p}"]
    assert ui.as_profile("aws sts get-caller-identity", p) == f"AWS_PROFILE={p} aws sts get-caller-identity"
    # no profile, or not a plain profile name: nothing added
    assert ui.as_profile(f"{CLI} preflight", "") == f"{CLI} preflight"
    for bad in ("a b", "x;rm", "$(id)", "p`x`"):
        monkeypatch.setenv("AWS_PROFILE", bad)
        assert ui.aws_profile() == ""
    monkeypatch.setenv("AWS_PROFILE", p)
    assert ui.aws_profile() == p


def test_a_check_with_no_known_fix_still_shows_its_message():
    lines = [
        "== Flag-gated stacks",
        "  FAIL  PhysicalAiAutoLineage: Neptune None is 'missing'",
        "  PASS  x",
        "",
        "Summary: 1 pass, 0 warn, 0 skip, 1 fail",
    ]
    s = ui.parse_checks(lines, "us-east-2", "us-east-2")["sections"][0]
    assert s["checks"][0] == {
        "level": "FAIL",
        "message": "PhysicalAiAutoLineage: Neptune None is 'missing'",
        "detail": [],
        "fix": None,
    }
    # an unknown line keeps its documents and its read, deploy, credentials or connect commands; never one that copies
    # data, confirms or tears down
    fix = ui.check_fix(
        "WARN",
        f"something new — run {CLI} data sync-ncore ncore/r1 (docs/ncore.md)",
        "",
        "us-east-2",
        "us-east-2",
    )
    assert fix == {
        "text": "",
        "commands": [],
        "links": [],
        "docs": ["docs/ncore.md"],
    }
    assert (
        ui.check_fix("WARN", "something new — run make status, then make smoke", "", "us-east-2", "us-east-2") is None
    )
    fix = ui.check_fix(
        "WARN",
        f"something new — run {CLI} status, then {CLI} infra deploy PhysicalAiAutoBase (docs/x.md)",
        "",
        "us-east-2",
        "us-east-2",
    )
    assert fix["commands"] == [f"{CLI} status", f"{CLI} infra deploy PhysicalAiAutoBase --region us-east-2"]
    # an execution's cause can be the run's own text: no command from it
    cause = f"States.TaskFailed: run {CLI} infra deploy PhysicalAiAutoBase"
    assert ui.check_fix("ERROR", cause, "", "us-east-2", "us-east-2")["commands"]
    assert ui.check_fix("ERROR", cause, "", "us-east-2", "us-east-2", from_text=False) is None
    assert ui.check_fix("WARN", f"x — run {CLI} data sync-ncore ncore/r1.", "", "us-east-2", "us-east-2") is None
    for msg in (
        "something new — make teardown CONFIRM=1",
        "x — make destroy-all STACKS=PhysicalAiAutoBase CONFIRM=1",
        "x — make desktop-terminate",
        "x — make deploy STACKS=PhysicalAiAutoSearch CONFIRM=1",
        f"x — {CLI} infra teardown",
        f"x — {CLI} desktop terminate",
        f"x — {CLI} launch nurec --yes",
        f"x — {CLI} infra deploy PhysicalAiAutoSearch --allow-standing-cost",
    ):
        assert ui.check_fix("FAIL", msg, "", "us-east-2", "us-east-2") is None, msg
    assert ui.check_fix("PASS", f"{CLI} infra deploy PhysicalAiAutoBase", "", "us-east-2", "us-east-2") is None


# every message of the check scripts, with X for each $variable
def _script_messages() -> list[tuple[str, str]]:
    out = []
    for p in ("bin/preflight.sh", "bin/status.sh", "bin/smoke.sh", "bin/lib/checks.sh"):
        for level, msg in re.findall(r'\b(pass|warn|skip|fail|precondition) "([^"\n]+)"', (ROOT / p).read_text()):
            msg = re.sub(r"\$\{?[A-Za-z_][A-Za-z0-9_#%*:-]*\}?|\$\([^)]*\)", "X", msg)
            out.append(("ERROR" if level == "precondition" else level.upper(), msg))
    return out


def test_the_check_fixes_never_offer_a_write_as_a_button():
    msgs = _script_messages()
    assert len(msgs) > 80
    msgs += [
        (lv, m)
        for lv in ("FAIL", "WARN")
        for m in (
            "CDKToolkit (us-east-2): not deployed",
            "PhysicalAiAutoNuRec (us-east-2): UPDATE_FAILED",
            "G/VT Spot (L-3819A6DF) = 0 (< 16: one g6e.4xlarge on Spot)",
        )
    ]
    hosts = re.compile(
        r"^https://([a-z0-9-]+\.console\.aws\.amazon\.com|console\.aws\.amazon\.com|docs\.aws\.amazon\.com|"
        r"huggingface\.co|nodejs\.org|www\.python\.org|ngc\.nvidia\.com)/"
    )
    seen = 0
    for level, msg in msgs:
        fix = ui.check_fix(level, msg, "Stacks", "us-east-2", "us-east-2")
        if not fix:
            continue
        seen += 1
        assert set(fix) == {"text", "commands", "links", "docs"}, msg
        assert all(isinstance(c, str) and "\n" not in c for c in fix["commands"]), msg
        for label, href in fix["links"]:  # a console or docs page, or one of the page's views
            assert hosts.match(href) or re.fullmatch(r"#/[a-z/]+", href), (msg, href)
            assert "/api/" not in href
        assert all(d.startswith(("docs/", "README.md")) for d in fix["docs"]), msg
        assert not any(
            re.search(r"(?:TOKEN|KEY|PASSWORD|PAT|SECRET)=\S|--secret-string", c) for c in fix["commands"]
        ), msg
    assert seen > 30
    # the page posts only the check's name
    js = page_js(ui)
    part = js[js.index("// --- Readiness checks (Checks in the ☰ menu") : js.index("// --- Launch (--operate)")]
    assert re.findall(r"\bpost\(([^)]*)\)", part) == ['"/api/checks/run", {name: cur.id}']
    assert part.count('h("button"') == 2  # Run, Output
    fix = part[part.index("function fixBlock") : part.index("function checkRow")]
    assert "copyCmd(x)" in fix and "fixLink" in fix and "button" not in fix and "api(" not in fix
    copy = js[js.index("function copyCmd") :]
    copy = copy[: copy.index("\n}\n")]
    assert "navigator.clipboard.writeText(text)" in copy and "post(" not in copy and "api(" not in copy
    # only core/runner.py starts processes: the UI and its library name no process call
    for f in [*(ROOT / "pipeline_cli/ui").glob("*.py"), *(ROOT / "pipeline_cli/lib").glob("*.py")]:
        assert not re.search(
            r"\bsubprocess\b|\bos\.(?:system|popen|exec|spawn|posix_spawn|fork)|\bimport pty\b", f.read_text()
        ), f
    assert "shell=True" not in UI_SRC


def test_every_command_the_page_offers_is_a_cli_command_without_yes(fake, monkeypatch):
    # none carries --yes: the operator types it after the plan (R14)
    lines = [x for s in ui.STEPS for x in s["hint"].split("\n") if x.startswith(CLI + " ")]
    lines += [c for s in ui.STEPS for x in s["substeps"] if x["cmd"] for c in x["cmd"].split("\n")]  # a line each
    lines += [c["cmd"] for c in ui.CHECKS.values()] + [label for _, label in ui.DESKTOP_ACTIONS.values()]
    fake.src_region = "us-west-2"
    fake.ssm.params["/pai-auto/tracking/tracking-uri"] = f"arn:aws:sagemaker:us-east-2:{ACCOUNT}:mlflow-app/x"
    fake.ssm.params["/pai-auto/orchestration/loop-state-machine-arn"] = LOOP_SM
    app = ui.App(fake)
    up, se = app.upload_info(), app.search_info()
    lines += [x for x in up["video"] + up["recording"] + up["catalog"] + up["find"] if not x.startswith("aws ")]
    lines += [c for _, c in up["reads"]]
    lines += [se["text"], se["example"]]
    lines += se["runtime_steps"] + [
        app.export_cmd("dr-test1", NC_RUN),
        app.summary_cmd("pai-transfer-20261030T050000Z-cc3333"),
    ]
    lines += [
        app.ncore_rerun({"drive": "d1", "start_s": "10", "duration_s": "20"}),
        *app.tracking_cmds("alpasim", R_SIM).values(),
    ]
    lines += [app.statemachine("cosmos3-wsm-stage-state-machine-arn")["command"]]
    lines += [
        c["cmd"] for c in ui.App(cache_aws(builds=[cache_build(3, "SUCCEEDED", "COMPLETED")])).cache_view()["commands"]
    ]
    lines += [
        c
        for lv, m in _script_messages()
        for c in (ui.check_fix(lv, m, "Stacks", "us-east-2", "us-east-2") or {"commands": []})["commands"]
        if c.startswith(CLI + " ")
    ]
    lines += [
        ui._map_check_cmd(
            {
                "inputs": [{"name": "scene_usdz", "uri": "s3://gpu-bucket/runs/nurec/r/a.usdz"}],
                "params": {"start_offset_us": "5"},
            },
            {"buckets": {"gpu-bucket": "gpu"}},
        )
    ]
    lines += [x for x in ui._map_georef() if x.startswith(CLI + " ")]
    lines += ui.ANON.commands("us-west-2")
    assert len(lines) > 60
    for line in lines:
        _cli_words(line)
    # each backticked command of the About texts is a registry path
    spans = re.findall(r"`([^`]+)`", json.dumps(ui.EXPLAIN))
    named = [x for x in spans if x.startswith(CLI + " ")]
    assert len(named) > 60 and "{cli}" not in json.dumps(ui.EXPLAIN)
    for x in named:
        _cli_words(x.replace("…", "x"), partial=True)


def test_the_checks_runner_takes_only_the_read_only_scripts():
    tree = ast.parse((ROOT / "tests/test_scripts.py").read_text())
    read_only = next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "READ_ONLY_SCRIPTS"
    )
    assert {c["script"] for c in ui.CHECKS.values()} == {
        "bin/setup.sh",
        "bin/preflight.sh",
        "bin/status.sh",
        "bin/smoke.sh",
    }
    assert {c["script"] for c in ui.CHECKS.values()} <= set(read_only)
    for name, c in ui.CHECKS.items():
        # the CLI's read command of the same name runs it
        assert shlex.split(c["cmd"]) == cli(name), name
        assert c["env"] == (("HF_TOKEN",) if name == "preflight" else ())


class CheckPopen:
    calls: list[dict] = []
    lines = [
        "== Tools\n",
        "  PASS  aws CLI 2.27.10\n",
        f"  WARN  role in account {ACCOUNT} cannot read; export HF_TOKEN={HF}\n",
        "\n",
        "Summary: 1 pass, 1 warn, 0 skip, 0 fail\n",
    ]

    def __init__(self, cmd, **kw):
        CheckPopen.calls.append({"cmd": cmd, **kw})
        self.pid = 999999
        self.stdout = iter(CheckPopen.lines)

    def wait(self):
        return 0


@pytest.mark.parametrize(
    "req",
    [
        {"name": "deploy"},
        {"name": "../bin/deploy.sh"},
        {"name": "bin/preflight.sh"},
        {"name": ["preflight"]},
        {},
        {"script": "bin/preflight.sh"},
        {"name": "preflight", "args": ["--fix"]},
        {"name": "preflight", "env": {"OPERATE": "1"}},
        {"name": "smoke", "REGION": "eu-west-1"},
        {"name": "status", "confirm": True},
        ["preflight"],
        "preflight",
    ],
)
def test_the_checks_runner_refuses_anything_but_a_check_name(fake, monkeypatch, req):
    CheckPopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", CheckPopen)
    with pytest.raises(ui.BadKey):
        ui.App(fake, operate=True).check_run(req)
    assert CheckPopen.calls == []


def test_the_checks_run_one_at_a_time_without_a_shell_or_operate(fake, monkeypatch):
    CheckPopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", CheckPopen)
    monkeypatch.setenv("AWS_PROFILE", "operator")
    monkeypatch.setenv("OPERATE", "1")  # an exported OPERATE does not reach them
    monkeypatch.setenv("CLIP_ID", "00000000-0000-0000-0000-00000000dead")  # a stray shell variable
    monkeypatch.setenv("HF_TOKEN", HF)
    app = ui.App(fake)
    for name in ui.CHECKS:
        app.check_run({"name": name})
        for _ in range(100):
            if app.checks.running() is None:
                break
            time.sleep(0.02)
    se, pre, st, sm = CheckPopen.calls
    for c, script in ((se, "bin/setup.sh"), (pre, "bin/preflight.sh"), (st, "bin/status.sh"), (sm, "bin/smoke.sh")):
        assert c["cmd"] == [script] and c["shell"] is False and c["cwd"] == ROOT and c["start_new_session"] is True
        assert c["stdin"] == subprocess.DEVNULL and c["env"]["REGION"] == c["env"]["SRC_REGION"] == "us-east-2"
        assert c["env"]["AWS_PROFILE"] == "operator" and not {"OPERATE", "CLIP_ID", "DRY_RUN"} & set(c["env"])
    # HF_TOKEN goes only to `preflight`, in its environment, never on a command line
    assert pre["env"]["HF_TOKEN"] == HF and not any("HF_TOKEN" in c["env"] for c in (se, st, sm))
    v = app.checks_view()
    assert v["hf_token"] is True and HF not in json.dumps(v)  # the page learns only that it is set
    assert "export HF_TOKEN=…(redacted)" in v["checks"]["preflight"]["text"]
    assert app.launches.list() == []  # not a launch


def test_a_check_that_hangs_is_stopped_and_a_second_waits_its_turn(fake, monkeypatch):
    killed = []

    class Hanging:
        def __init__(self, cmd, **kw):
            self.pid, self.gone = 424242, threading.Event()
            Hanging.last = self

            def out():
                yield "== Stacks\n"
                self.gone.wait(10)

            self.stdout = out()

        def wait(self):
            return -15

    def killpg(pid, sig):
        killed.append((pid, sig))
        Hanging.last.gone.set()

    monkeypatch.setattr(subprocess, "Popen", Hanging)
    monkeypatch.setattr(ui.os, "killpg", killpg)
    monkeypatch.setattr(ui_launches, "CHECK_TIMEOUT_S", 0.5)
    app = ui.App(fake)
    app.check_run({"name": "smoke"})
    with pytest.raises(ui.Forbidden, match=f"{CLI} smoke is still running: one check at a time"):
        app.check_run({"name": "preflight"})
    for _ in range(100):
        if app.checks.running() is None:
            break
        time.sleep(0.05)
    r = app.checks_view()["checks"]["smoke"]
    assert killed == [(424242, signal.SIGTERM)] and (r["state"], r["outcome"], r["exit_code"]) == (
        "timeout",
        "timeout",
        None,
    )
    assert r["sections"][0]["title"] == "Stacks" and "did not finish" in r["meaning"]


def test_a_check_that_ignores_sigterm_is_killed_and_frees_the_runner(fake, monkeypatch):
    # a child can keep the pipe open: SIGKILL to the group after CHECK_KILL_S; only the reader thread waits on it
    killed, release = [], threading.Event()

    class Stubborn:
        def __init__(self, cmd, **kw):
            self.pid = 434343

            def out():
                yield "== Stacks\n"
                release.wait(10)

            self.stdout = out()

        def wait(self):
            return -9

    monkeypatch.setattr(subprocess, "Popen", Stubborn)
    monkeypatch.setattr(ui.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    monkeypatch.setattr(ui_launches, "CHECK_TIMEOUT_S", 0.3)
    monkeypatch.setattr(ui_launches, "CHECK_KILL_S", 0.3)
    app = ui.App(fake)
    try:
        app.check_run({"name": "smoke"})
        for _ in range(100):
            if app.checks.running() is None:
                break
            time.sleep(0.05)
        r = app.checks_view()["checks"]["smoke"]
        assert killed == [(434343, signal.SIGTERM), (434343, signal.SIGKILL)]
        assert (r["state"], r["outcome"], r["exit_code"]) == ("timeout", "timeout", None) and r["finished"]
        app.check_run({"name": "preflight"})  # the runner is free again
    finally:
        release.set()


def test_the_checks_api_runs_read_only_and_masks_its_output(server, monkeypatch):
    CheckPopen.calls = []
    monkeypatch.setattr(subprocess, "Popen", CheckPopen)
    origin = {"Origin": f"http://127.0.0.1:{server.port}", "Content-Type": "application/json"}
    assert not server.app.operate
    r, _ = request(server, "POST", "/api/checks/run", {"Content-Type": "application/json"}, b'{"name": "preflight"}')
    assert r.status == 403 and CheckPopen.calls == []  # no Origin: another site
    r, body = request(server, "POST", "/api/checks/run", origin, b'{"name": "preflight", "env": {"X": "1"}}')
    assert r.status == 400 and CheckPopen.calls == []
    r, body = request(server, "POST", "/api/checks/run", origin, b'{"name": "preflight"}')
    assert r.status == 200 and json.loads(body)["check"]["name"] == "preflight"
    for _ in range(100):
        if server.app.checks.running() is None:
            break
        time.sleep(0.02)
    r, body = request(server, "GET", "/api/checks")
    text = body.decode()
    assert r.status == 200 and ACCOUNT not in text and HF not in text and "••••••••9012" in text
    d = json.loads(text)
    assert d["checks"]["preflight"]["outcome"] == "warnings" and d["checks"]["status"] is None and d["running"] is None


def test_the_checks_page_keeps_its_place_while_a_check_runs():
    # the page redraws every 2 s: the script's order until the result is final, so nothing moves under the user
    lines = [
        "== Tools",
        "  PASS  aws CLI",
        "== Credentials",
        "  FAIL  NGC API key still holds the generated placeholder",
    ]
    item = {
        "name": "preflight",
        "cmd": f"{CLI} preflight",
        "script": "bin/preflight.sh",
        "started": "a",
        "finished": None,
        "state": "running",
        "exit_code": None,
        "lines": lines,
    }
    assert [x["title"] for x in ui.check_result(item, "us-east-2", "us-east-2")["sections"]] == ["Tools", "Credentials"]
    done = {**item, "state": "done", "exit_code": 4, "finished": "b"}
    assert [x["title"] for x in ui.check_result(done, "us-east-2", "us-east-2")["sections"]] == ["Credentials", "Tools"]
    # the summary line is masked too
    js = page_js(ui)
    part = js[js.index("async function viewChecks") : js.index("// --- Launch (--operate)")]
    assert "maskErr(sentence(r.summary))" in part


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_checks_section_opens_on_what_did_not_pass_or_warned():
    # a section that newly needs a look gets another open-part key, so one closed in an earlier run opens
    js = (ui.STATIC / "js" / "ops.js").read_text()
    fn = js[js.index("const CHECK_NEED = ") : js.index("// Whether a line of the result")]
    levels = (("PASS", "a"), ("WARN", "b"), ("PASS", "c"), ("FAIL", "d"), ("SKIP", "e"))
    lines = [{"level": lv, "message": m} for lv, m in levels]
    prog = f"const groupParts = new Function({json.dumps(fn + '; return groupParts;')})();"
    prog += f"console.log(JSON.stringify([{json.dumps(lines)}, {json.dumps(lines[:1])}].map((x) => groupParts('Tools', x))));"
    need, clean = json.loads(subprocess.run(["node", "-e", prog], capture_output=True, text=True, check=True).stdout)
    assert [x["message"] for x in need["need"]] == ["d", "b"]
    assert [x["message"] for x in need["rest"]] == ["a", "c", "e"]
    assert need["said"] == ["1 did not pass", "1 warning", "2 passed", "1 skipped"] and need["open"] is True
    assert (clean["said"], clean["open"], clean["need"]) == (["1 passed"], False, [])
    assert need["key"] != clean["key"]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_lines_of_a_checks_section_that_share_a_fix_show_it_once():
    # lines with the same fix are one run at the place of the first, also across a failed and a warned line
    js = (ui.STATIC / "js" / "ops.js").read_text()
    fn = "\n".join(
        [
            js[js.index("const fixLabel = ") : js.index("// A fix: text")],
            js[js.index("// The same fix:") : js.index("// The lines of a part:")],
            js[js.index("const CHECK_NEED = ") : js.index("const FIX_FIRST = ")],
        ]
    )
    net = {
        "text": "Follow the line's own -> step.",
        "commands": [],
        "links": [],
        "docs": ["docs/design/network-attach.md"],
    }
    other = {**net, "text": "Store it with pai secrets set."}
    lines = [
        {"level": "FAIL", "message": "a", "fix": net},
        {"level": "FAIL", "message": "b", "fix": other},
        {"level": "FAIL", "message": "c", "fix": net},
        {"level": "PASS", "message": "d", "fix": None},
        {"level": "WARN", "message": "e", "fix": net},
    ]
    prog = f"const fixRuns = new Function({json.dumps(fn + '; return fixRuns;')})();"
    prog += f"console.log(JSON.stringify(fixRuns({json.dumps(lines)}, false).map((r) => r.map((x) => x.message))));"
    runs = json.loads(subprocess.run(["node", "-e", prog], capture_output=True, text=True, check=True).stdout)
    assert runs == [["a", "c", "e"], ["b"], ["d"]]


# --- run page: record (run.json), Open report, results frame, Use in hand-offs -----------------------------------
LABELS_SHA = "be" * 32
TRAIN_SHA = "7d" * 32


def test_home_s_checks_row_masks_its_first_failure():
    """The failure is AWS text, so it goes through the account mask."""
    js = page_js(ui)
    home = js[js.index("const setupRow = () =>") :]
    home = home[: home.index("\n  };\n")]
    assert "firstFail" in home and "maskErr(f)" in home


def metrics_json(base, tuned, frames=120, **extra):
    per = lambda xs: {"per_iou": {t: {"per_class": {"car": v}, "mAP": v} for t, v in zip(("0.3", "0.5", "0.7"), xs)}}  # noqa: E731
    return json.dumps(
        {
            "eval_frames": frames,
            "iou_method": "axis-aligned 3D IoU",
            "baseline": per(base),
            "finetuned": per(tuned),
            **extra,
        }
    ).encode()


def autolabel_train_run(fake, rid, status="SUCCEEDED", sha=TRAIN_SHA, labels=False, model_config=False, files=None):
    inputs = [{"uri": "s3://gpu-bucket/datasets/autolabel/init.pth", "name": "initial_checkpoint"}]
    if labels:
        inputs.append(
            {
                "uri": "s3://gpu-bucket/datasets/labels/set-a/labels.json",
                "name": "reviewed-labels",
                "sha256": LABELS_SHA,
            }
        )
    if model_config:
        inputs.append({"uri": "s3://gpu-bucket/datasets/autolabel/my.yaml", "name": "model_config"})
    g = fake.s3["gpu"].objects
    rid = ru(rid)
    g[run_key("autolabel-train", rid, "run.json")] = json.dumps(
        {
            "stage": "autolabel-train",
            "run_id": rid,
            "status": status,
            "started": "2026-10-30T08:00:00Z",
            "finished": "2026-10-30T09:00:00Z",
            "duration_s": 3600,
            "params": {"epochs": "5", "checkpoint_sha256": sha},
            "inputs": inputs,
            "parents": [],
        }
    ).encode()
    for k, v in (
        files
        if files is not None
        else {
            "checkpoint.pth": b"ck",
            "metrics.json": metrics_json((0.55, 0.412, 0.18), (0.66, 0.583, 0.15)),
            "preparation_stats.json": json.dumps(
                {
                    "train_frames": 960,
                    "per_sequence": {"a": {"frames_not_reviewed": 37}, "b": {"frames_not_reviewed": 12}},
                }
            ).encode(),
        }
    ).items():
        g[run_key("autolabel-train", rid, k)] = v


def test_open_report_is_offered_only_for_a_report_at_the_root_of_the_run_folder(server, fake):
    app = ui.App(fake)
    assert app.run("alpasim", R_SIM)["report"] == f"{P_SIM}report.html"  # any tool's report.html at the root
    batch = f"{P_BATCH}"
    fake.s3["gpu"].objects[batch + "scenarios/a/report.html"] = b"<p>nested</p>"
    assert app.run("alpasim-batch", R_BATCH)["report"] is None  # nested: listed in Files only
    fake.s3["gpu"].objects[batch + "report.html"] = b"<script>alert(1)</script><table><tr><td>PASS</td></tr></table>"
    app.cache.clear()
    assert app.run("alpasim-batch", R_BATCH)["report"] == batch + "report.html"
    # through the sandboxed /api/html
    r, body = request(server, "GET", "/api/html?b=gpu&key=" + urllib.parse.quote(batch + "report.html"))
    csp = r.getheader("Content-Security-Policy")
    assert r.status == 200 and csp.startswith("sandbox;") and "script-src" not in csp
    assert r.getheader("Cache-Control") == "no-store" and r.getheader("X-Frame-Options") == "SAMEORIGIN"


def test_results_read_the_auto_label_training_metrics(fake):
    autolabel_train_run(fake, "at1", labels=True)
    res = ui.App(fake).run("autolabel-train", ru("at1"))["results"]
    # better at 0.5 but lower at 0.7: a caution that names both, never a green Improved
    assert res["status"] == {"kind": "caution", "word": "Better at IoU 0.3 and 0.5 · lower at 0.7"}
    assert res["columns"] == ["IoU threshold", "Baseline mAP", "Fine-tuned mAP", "Change"]
    assert [(i["name"], i["status"]["kind"], i["cells"]) for i in res["items"]] == [
        ("IoU 0.3", "ok", ["0.550", "0.660", "+0.110"]),
        ("IoU 0.5", "ok", ["0.412", "0.583", "+0.171"]),
        ("IoU 0.7", "negative", ["0.180", "0.150", "-0.030"]),
    ]
    facts = dict(res["facts"])
    assert facts["Eval frames"] == "120" and facts["Training frames"] == "960"
    assert facts["Frames not reviewed"] == "49"  # trained on a reviewed label set
    # in the Results ⓘ, not a note
    assert any("reviewed label set" in a for a in res["about"]) and not any("reviewed" in n for n in res["notes"])
    assert res["sources"] == [
        run_key("autolabel-train", ru("at1"), "metrics.json"),
        run_key("autolabel-train", ru("at1"), "preparation_stats.json"),
    ]
    assert "next" not in res  # the reader's hand-offs join the page's Use in row
    # a lower fine-tuned mAP is the negative mark, not a failure
    autolabel_train_run(fake, "at2", files={"metrics.json": metrics_json((0.6, 0.5, 0.2), (0.6, 0.45, 0.2))})
    res = ui.App(fake).run("autolabel-train", ru("at2"))["results"]
    assert res["status"] == {"kind": "negative", "word": "Lower than baseline at IoU 0.5"}
    assert "Frames not reviewed" not in dict(res["facts"]) and res["items"][0]["status"]["word"] == "Unchanged"


def test_a_caution_block_is_lifted_to_the_results_head():
    # a head can say Passed while a block below needs a look: the page's header names the first such block
    raw = {
        "status": {"kind": "ok", "word": "Passed"},
        "blocks": [
            {"title": "Engines", "status": {"kind": "ok", "word": "Built"}},
            {"title": "Reference accuracy", "status": {"kind": "caution", "word": "3 of 4 clips measured"}},
            {"title": "Exported side", "status": {"kind": "failed", "word": "Not measured"}},
            {"title": "Notes"},
        ],
    }
    res = ui.finish_results(raw, "gpu", run_key("alpamayo-export", ru("i-0x")), set(), [])
    assert res["attention"] == [
        {"title": "Reference accuracy", "kind": "caution", "word": "3 of 4 clips measured"},
        {"title": "Exported side", "kind": "failed", "word": "Not measured"},
    ]
    assert "attention" not in ui.finish_results(
        {"status": {"kind": "ok", "word": "Passed"}}, "gpu", "runs/x/y/", set(), []
    )
    # without such a block, a failed or caution head names its failed rows and the column of the failed cell
    rows = {
        "status": {"kind": "caution", "word": "1 of 2 failed"},
        "columns": ["Preset", "Gate", "Blur"],
        "items": [
            {"name": "night_rain", "cells": [{"kind": "ok", "word": "Passed"}, {"kind": "ok", "word": "Blurred"}]},
            {"name": "snow_dusk", "cells": [{"kind": "ok", "word": "Passed"}, {"kind": "caution", "word": "Blocked"}]},
        ],
    }
    assert ui.finish_results(rows, "gpu", "runs/x/y/", set(), [])["attention"] == [
        {"title": "snow_dusk", "kind": "caution", "word": "Blur blocked"}
    ]
    assert "attention" not in ui.finish_results(
        {**rows, "status": {"kind": "ok", "word": "Passed"}}, "gpu", "runs/x/y/", set(), []
    )


def test_a_command_to_copy_keeps_its_copy_button_only_when_the_page_shows_all_of_it():
    # a command longer than the shown text would put unseen words on the clipboard
    def command(cmd):
        res = ui.finish_results(
            ui.read_alpamayo_export({"export.json": {"status": "passed", "command": cmd}}, {}),
            "gpu",
            run_key("alpamayo-export", ru("i-0x")),
            set(),
            [],
        )
        return next(f for f in res["facts"] if f[0] == "Command")

    short = "trtedge export /ck /onnx --dtype fp16"
    assert command(short) == ["Command", short, {"copy": short, "mono": True}]
    long = "trtedge export /ck /onnx " + "x" * 375
    assert len(long) == 400 and command(long) == ["Command", long[:300]]


def test_export_lines_to_copy_hold_only_fixed_text_and_plain_option_words():
    # runner code writes export.json; the shown text drops every control and format character
    def facts(e):
        res = ui.finish_results(
            ui.read_alpamayo_export({"export.json": {"status": "passed", "native": {"status": "built"}, **e}}, {}),
            "gpu",
            run_key("alpamayo-export", ru("i-0x")),
            set(),
            [],
        )
        eng = next(b for b in res["blocks"] if b["title"] == ui.ENGINES_TITLE)
        return {f[0]: f[1:] for f in res["facts"] + eng["facts"]}

    good = facts(
        {
            "command": "trtedge export <checkpoint> <onnx> --max-kv-cache-capacity 4096",
            "engine_build": {"llm": ["--max-batch-size", "6"]},
        }
    )
    assert good["Command"][1] == {
        "copy": "trtedge export <checkpoint> <onnx> --max-kv-cache-capacity 4096",
        "mono": True,
    }
    assert good["Engine options"] == [
        "llm_build --max-batch-size 6",
        {"copy": "llm_build --max-batch-size 6", "mono": True},
    ]
    for word in ("6;curl", "$(id)", "6\u202e", "\u20666", "6\u200b", "6\u0085", "\u009b6"):
        bad = facts(
            {"command": f"trtedge export <checkpoint> <onnx> --x {word}", "engine_build": {"llm": ["--x", word]}}
        )
        assert len(bad["Command"]) == 1 and len(bad["Engine options"]) == 1, word
        assert not any(ui_results._hidden(c) for c in bad["Command"][0] + bad["Engine options"][0]), word
    assert len(facts({"command": "aws s3 cp s3://b/k ."})["Command"]) == 1


def test_results_say_when_their_file_cannot_be_read_and_stay_off_without_one(fake, monkeypatch):
    autolabel_train_run(fake, "bad", files={"metrics.json": b"{not json"})
    res = ui.App(fake).run("autolabel-train", ru("bad"))["results"]
    assert res["status"]["kind"] == "unknown" and "not JSON or is larger than" in res["notes"][0] and not res["items"]
    autolabel_train_run(fake, "none", files={"checkpoint.pth": b"ck"})
    assert ui.App(fake).run("autolabel-train", ru("none"))["results"] is None  # no result file: no section
    assert ui.App(fake).run("alpagym", R_GYM)["results"] is None  # no reader for this folder
    # a file larger than TEXT_MAX is not read as a cut-off JSON
    monkeypatch.setattr(prefixes, "TEXT_MAX", 64)
    autolabel_train_run(fake, "big", files={"metrics.json": metrics_json((0.1, 0.2, 0.3), (0.2, 0.3, 0.4))})
    assert ui.App(fake).run("autolabel-train", ru("big"))["results"]["status"]["word"] == "Not readable"


def test_a_nurec_run_shows_the_other_road_users_of_its_scene(fake):
    """Tracks of 3 s or more, by class; none is No road users."""
    assert ui.App(fake).run("nurec", R_DONE)["results"]["status"] == {"kind": "idle", "word": "Tracks not recorded"}
    # without the count, a run that wrote its scene leads with that
    wrote = ui.read_nurec({"run.json": {"params": {}, "outputs": [{"uri": "s3://b/runs/x/last.usdz"}]}}, {})
    assert wrote["status"] == {"kind": "ok", "word": "Scene written"}
    some = ui.read_nurec(
        {"run.json": {"params": {"scene_tracks": "3", "scene_tracks_by_class": "automobile:2,pedestrian:1"}}}, {}
    )
    assert some["status"] == {"kind": "ok", "word": "3 tracks"} and facts_of(some) == {
        "Other road users": "3 tracks of 3 s or more",
        "By class": "automobile 2, pedestrian 1",
    }
    none_ = ui.read_nurec({"run.json": {"params": {"scene_tracks": "0"}}}, {})
    assert none_["status"] == {"kind": "caution", "word": "No road users"} and "NO_ACTORS" in none_["notes"][0]


def test_a_nurec_run_shows_its_reconstruction_quality(fake):
    """Its state is recon_quality, its values quality.json's; the note says it is the fit on the logged views."""
    q = {
        "cameras": ["cam_a"],
        "frames": 2,
        "aggregated": {"psnr_db": {"mean": 27.25, "min": 25.5}, "ssim": {"mean": 0.8}},
        "per_frame": [
            {"camera": "cam_a", "t_us": 1, "psnr_db": 25.5, "ssim": 0.8},
            {"camera": "cam_a", "psnr_db": 29.0},
        ],
    }
    p = {
        "recon_quality": "measured",
        "train_steps_state": "complete",
        "train_steps_reached": "30000",
        "train_steps_expected": "30000",
    }
    res = ui.read_nurec({"run.json": {"params": p}, "quality.json": q}, {})
    (block,) = res["blocks"]
    # a measured fit has no lamp of its own: the run's head says the PSNR
    assert "status" not in block and "not novel-view quality" in block["about"][0]
    # the neutral mark: no limit says what PSNR is good enough
    assert res["status"] == {"kind": "idle", "word": "PSNR 27.25 dB mean, 25.50 dB worst"}
    tracked = ui.read_nurec({"run.json": {"params": {**p, "scene_tracks": "4"}}, "quality.json": q}, {})
    assert tracked["status"]["word"] == "PSNR 27.25 dB mean, 25.50 dB worst · 4 tracks"
    assert facts_of(block) == {
        "PSNR (dB)": "mean 27.25, worst 25.50 (higher is better)",
        "SSIM": "0.800 (higher is better, 1 = the same)",
        "Frames": "2",
        "Training steps": "30000 of 30000 (complete)",
    }
    assert [(i["name"], i["cells"]) for i in block["items"]] == [("cam_a", ["2", "27.25", "25.50", "0.800", ""])]
    (block,) = ui.read_nurec({"run.json": {"params": {"recon_quality": "skipped_restored"}}}, {})["blocks"]
    assert block["status"]["kind"] == "idle" and not block["items"] and not facts_of(block)


def test_results_text_is_redacted_and_their_files_must_be_listed_under_the_run_prefix():
    prefix = "runs/x/r1/"
    raw = {
        "status": {"kind": "ok", "word": f"\x1b[31mGood {HF}"},
        "columns": ["Scenario", "Value"],
        "facts": [["Token", f"HF_TOKEN={HF}"], ["Skipped", None], "bad"],
        "items": [
            {
                "name": "a\x07\nb",
                "status": {"kind": "evil", "word": "x"},
                "cells": ["1", "2", "3"],
                "files": [
                    "out/a.mp4",
                    "../../y/z.mp4",
                    "missing.mp4",
                    {"name": "out/b.png", "label": "frame"},
                    "/etc/passwd",
                ],
            }
        ],
        "notes": ["n" * 1000, 5],
    }
    out = ui.finish_results(raw, "gpu", prefix, {"out/a.mp4", "out/b.png", "metrics.json"}, ["metrics.json"])
    assert out["status"] == {"kind": "ok", "word": "Good hf_…(redacted)"} and HF not in json.dumps(out)
    assert out["facts"] == [["Token", "HF_TOKEN=…(redacted)"]]
    item = out["items"][0]
    assert item["name"] == "a b" and item["status"] is None and item["cells"] == ["1"]  # one cell per value column
    assert item["files"] == [
        {"key": prefix + "out/a.mp4", "kind": "video", "label": "a.mp4"},
        {"key": prefix + "out/b.png", "kind": "image", "label": "frame"},
    ]
    assert len(out["notes"]) == 1 and len(out["notes"][0]) == 400 and out["sources"] == [prefix + "metrics.json"]
    # a reader that returns nothing usable still gives the one shape
    assert ui.finish_results(None, "gpu", prefix, set(), []) == {
        "status": {"kind": "unknown", "word": "No result"},
        "facts": [],
        "columns": [],
        "items": [],
        "notes": [],
        "sources": [],
        "next": [],
    }


def test_results_are_kept_in_memory_and_reread_only_when_the_file_changes(fake):
    autolabel_train_run(fake, "at1")
    app = ui.App(fake)
    reads = lambda: sum(1 for s, n in fake.calls if (s, n) == ("s3", "get_object"))  # noqa: E731
    app.run("autolabel-train", ru("at1"))
    first = reads()
    app.run("autolabel-train", ru("at1"))
    assert reads() == first  # the parsed result is in the Ttl cache
    fake.s3["gpu"].objects[run_key("autolabel-train", ru("at1"), "metrics.json")] = metrics_json(
        (0.1, 0.2, 0.3), (0.3, 0.4, 0.5), 7
    )
    listing = ("list", "gpu", run_key("autolabel-train", ru("at1")), False, ui.MAX_LIST)
    for k in [k for k in app.cache._d if k[:5] == listing]:  # an ended run's listing is kept: drop it for the new size
        app.cache.drop(k)
    assert dict(app.run("autolabel-train", ru("at1"))["results"]["facts"])["Eval frames"] == "7"
    src = UI_SRC
    assert "write_text(" not in src and "write_bytes(" not in src and not re.search(r"\bopen\([^)]*['\"]w", src)


def test_the_run_list_shows_a_result_only_for_succeeded_runs_with_a_reader(server, fake):
    autolabel_train_run(fake, "at1")
    autolabel_train_run(fake, "at-failed", status="FAILED")
    fake.s3["gpu"].objects[run_key("autolabel-train", ru("at1"), "metrics.json")] = metrics_json(
        (0.55, 0.412, 0.18), (0.66, 0.583, 0.15), data_terms=f"account {ACCOUNT}"
    )
    rows = {r["run_id"]: r for r in ui.App(fake).runs("autolabel-train")}
    assert rows[ru("at1")]["result"] == {
        "kind": "caution",
        "word": "Better at IoU 0.3 and 0.5 · lower at 0.7",
        "text": "mAP@0.7 0.180 → 0.150",
    }
    assert "result" not in rows[ru("at-failed")]
    assert not any("result" in r for r in ui.App(fake).runs("nurec"))
    r, body = request(server, "GET", f"/api/run?b=gpu&dir=autolabel-train&id={ru('at1')}")
    assert r.status == 200 and r.getheader("Cache-Control") == "no-store" and ACCOUNT not in body.decode()


def test_use_in_hands_a_succeeded_run_to_the_next_stage(fake):
    app = ui.App(fake)
    # AlpaGym trains on NVIDIA scenes only, so NuRec offers AlpaSim only
    assert app.run("nurec", R_DONE)["next"] == [
        {"label": "AlpaSim on this scene", "stage": "alpasim", "params": {"NUREC_RUN": R_DONE}, "named": []},
    ]
    assert app.run("alpagym", R_GYM)["next"] == []  # no driver/ export yet
    fake.s3["gpu"].objects[f"{P_GYM}driver/model.safetensors"] = b"w"
    app.cache.clear()
    assert [(n["stage"], n["params"]) for n in app.run("alpagym", R_GYM)["next"]] == [
        ("alpasim", {"ALPAGYM_RUN": R_GYM})
    ]
    g = fake.s3["gpu"].objects
    for rid, inp in (("al1", "ncore"), ("al-points", "points")):
        rid = ru(rid)
        g[run_key("autolabel", rid, "run.json")] = json.dumps(
            {
                "stage": "autolabel",
                "run_id": rid,
                "status": "SUCCEEDED",
                "inputs": [{"uri": "s3://gpu-bucket/datasets/x/", "name": inp}],
            }
        ).encode()
        for k in ("manifest.json", "cuboids.json", "detections.jsonl"):
            g[run_key("autolabel", rid, k)] = b"{}"
    assert [n["params"] for n in app.run("autolabel", ru("al1"))["next"]] == [{"AUTOLABEL_RUN": ru("al1")}]
    assert app.run("autolabel", ru("al-points"))["next"] == []  # point clouds only: no cameras to render
    autolabel_train_run(fake, "at1", model_config=True)
    (n,) = app.run("autolabel-train", ru("at1"))["next"]
    assert n["stage"] == "autolabel" and n["params"] == {
        "CHECKPOINT_S3": f"s3://gpu-bucket/{run_key('autolabel-train', ru('at1'), 'checkpoint.pth')}",
        "CHECKPOINT_SHA256": TRAIN_SHA,
    }
    assert n["named"] == [{"key": "MODEL_CONFIG_S3", "why": ui.NEXT["autolabel-train"][0]["name"]["model_config"][1]}]
    ui.stages.check_locations("autolabel", ui.stages.validate_params("autolabel", n["params"]), "gpu-bucket")
    # the weights go only with their pin, from a succeeded run and a checkpoint in the listing
    autolabel_train_run(fake, "no-pin", sha="not-a-sha")
    autolabel_train_run(fake, "lost", status="FAILED")
    autolabel_train_run(fake, "no-ckpt", files={"metrics.json": metrics_json((0.1, 0.2, 0.3), (0.2, 0.3, 0.4))})
    for rid in ("no-pin", "lost", "no-ckpt"):
        assert app.run("autolabel-train", ru(rid))["next"] == [], rid
    # an execution that still checks a succeeded run.json's outputs hands nothing over yet
    assert ui.handoffs("nurec", R_DONE, {"status": "FAILED", "params": {}}, {"output/a/artifacts/last.usdz"}, "b") == []
    assert ui.handoffs("nurec", "../x", {"status": "SUCCEEDED"}, {"output/a/artifacts/last.usdz"}, "b") == []
    # containers write run.json too: inputs that are not a list leave the page standing
    g[run_key("autolabel", ru("al-odd"), "run.json")] = json.dumps(
        {"stage": "autolabel", "run_id": ru("al-odd"), "status": "SUCCEEDED", "inputs": 5}
    ).encode()
    page = app.run("autolabel", ru("al-odd"))
    assert page["info"]["status"] == "SUCCEEDED" and page["relaunch"]["stage"] == "autolabel"


def test_every_hand_off_fills_keys_its_stage_takes_in_their_formats():
    for producer, entries in ui.NEXT.items():
        assert producer in ui.stages.STAGES, producer
        for n in entries:
            spec = ui.stages.STAGES[n["stage"]]
            for key, how in n["keys"].items():
                assert key in spec["env"] and key not in ui.stages.OPERATOR_ONLY_ENV.get(n["stage"], ()), (n, key)
                assert how == "run" or how.startswith(("key:", "param:")), how
                # a format, or an S3 location that check_locations holds to its prefixes
                assert (
                    key in ui.stages.FORMATS
                    or key in ui.HANDOFF_FORMATS
                    or (how.startswith("key:") and key in ui.stages.S3_PREFIX)
                ), key
            for p in n.get("needs", ()):
                re.compile(p)
            for k, _ in (n.get("name") or {}).values():
                assert k in spec["env"], k
    # the scene that the AlpaSim runner and stages.py look for
    assert ui._NUREC_SCENE in ui.stages.NUREC_USDZ.pattern


# --- Stage 8 results: AlpaSim's aggregate/ and openscenario/, `launch alpasim-batch`'s gates.json ---------------------------
AL = ui.AL  # scripts/alpasim_library.py, as the page loads it
AB = load_module("alpasim_batch_ui", ROOT / "scripts/alpasim_batch.py")  # `launch alpasim-batch`'s summary parser
OSC_SHA = "5c" * 32  # the pinned sha256 of a scenario file


def results_summary(means, rollouts, errors=0):
    """aggregate/results-summary.json: the means (with _std) and a row per rollout, the last `errors` failed."""
    return {
        "metrics_results": [{**means, **{f"{k}_std": 0.1 for k in means}}],
        "rollouts": [{"metrics": dict(means)} for _ in range(rollouts - errors)]
        + [{"metrics": {"error": "driver timed out"}} for _ in range(errors)],
    }


def alpasim_run(fake, rid, params=None, status="SUCCEEDED", summary=None, nurec=None, report=None, inputs=(), files=()):
    g = fake.s3["gpu"].objects
    rid = ru(rid)
    base = run_key("alpasim", rid)
    g[base + "run.json"] = json.dumps(
        {
            "stage": "alpasim",
            "run_id": rid,
            "status": status,
            "started": "2026-10-30T08:00:00Z",
            "finished": "2026-10-30T09:00:00Z",
            "duration_s": 3600,
            "params": params or {},
            "inputs": list(inputs),
            "parents": [],
        }
    ).encode()
    for key, doc in (
        ("aggregate/results-summary.json", summary),
        ("nurec/aggregate/results-summary.json", nurec),
        ("openscenario/report.json", report),
    ):
        if doc is not None:
            g[base + key] = doc if isinstance(doc, bytes) else json.dumps(doc).encode()
    for f in files:
        g[base + f] = b"x"
    return base


def osc_report(dry_run=False):
    """openscenario/report.json as scripts/openscenario.py apply writes it."""
    return {
        "tool": "scripts/openscenario.py",
        "esmini_ref": "1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f9a0b",  # pragma: allowlist secret  a made-up commit
        "dry_run": dry_run,
        "start_us": 1500000,
        "t0_us": 1700000001500000,
        "T_s": 8.0,
        "n_sim_steps": 80,
        "events": {"CutIn": 3.2, "Brake": 5.75},
        "ego_speed_at_t0_mps": 11.2,
        "ego_esmini_first_speed_mps": 11.0,
        "tracks": [
            {
                "entity": "Lead",
                "track": 4,
                "label": "automobile",
                "dims": [4.61, 1.92, 1.55],
                "recorded_span_us": [1700000000000000, 1700000012400000],
                "span_us": [1, 2],
                "samples": 81,
                "max_distance_from_recorded_path_m": 3.214,
                "max_map_ground_gap_m": 0.1,
                "first_speed_mps": 9.0,
                "moves_m": 60.2,
            }
        ],
        "map_check": {"warnings": [["LANE_WIDTH", "lane -1 of road 3 is 2.4 m wide"]]},
        "warnings": [f"Lead (track 4) is drawn 0.6 s outside its recorded time span {HF}"],
    }


def test_an_alpasim_run_with_rollouts_without_the_scene_score_never_reads_green():
    # an unscored rollout passed nothing
    doc = results_summary({"progress": 0.9}, 4)
    assert (ui.line_alpasim(doc)["kind"], ui.line_alpasim(doc)["word"]) == ("idle", "No scene score · 4 rollouts")
    for r, st in zip(doc["rollouts"], ["pass", "pass", "unscored", "unscored"]):
        r["status"] = st
    assert (ui.line_alpasim(doc)["kind"], ui.line_alpasim(doc)["word"]) == ("caution", "2 of 4 not scored")
    # a tile without an event says No scene score, unless the head says it
    bare = results_summary({"collision_at_fault": 0.0, "offroad": 0.0}, 2)
    s = ui.alpasim_summary(bare)
    tiles = {
        t["key"]: t for t in ui._drive_stats(bare, s, {"kind": "caution", "word": "1 of 2 not scored"}, {})["tiles"]
    }
    assert (tiles["offroad"]["value"], tiles["offroad"]["rule"]) == ("0", "No scene score")
    # with no event the at-fault count still leads, with the neutral mark
    assert ui._rollouts_status(s) == {"kind": "idle", "word": "0 of 2 collided at fault · no scene score"}
    tiles = {t["key"]: t for t in ui._drive_stats(bare, s, ui._rollouts_status(s), {})["tiles"]}
    assert (tiles["offroad"]["value"], tiles["offroad"]["rule"]) == ("0", None)
    # the head names only the counted events
    late = {**s, "after": [{"events": ["offroad"]}]}
    tiles = {t["key"]: t for t in ui._drive_stats(bare, late, ui._rollouts_status(s), {})["tiles"]}
    assert tiles["offroad"]["rule"] == "1 of 2 after scoring stopped · not counted"
    # an at-fault collision needs no score: it leads, with the caution mark
    doc = results_summary({"progress": 0.9}, 4)
    doc["rollouts"][1]["metrics"]["collision_at_fault"] = 1.0
    assert (ui.line_alpasim(doc)["kind"], ui.line_alpasim(doc)["word"]) == (
        "caution",
        "1 of 4 collided at fault · no scene score",
    )


def test_an_alpasim_run_without_road_users_or_a_map_never_reads_as_a_full_pass(fake):
    # The library gates' NO_ACTORS: no other road user in the scored window, whatever scene_tracks says
    def run(name, distance, **params):
        doc = results_summary({"progress": 0.9, "collision_at_fault": 0.0, "offroad": 0.0}, 2)
        for r in doc["rollouts"]:
            r["status"] = "pass"
            r["metrics"]["min_distance_to_obstacle_m"] = distance
        alpasim_run(fake, name, params=params, summary=doc)
        app = ui.App(fake)
        res = app.run("alpasim", ru(name))["results"]
        line = next(r for r in app.runs("alpasim") if r["run_id"] == ru(name))["result"]
        assert (line["kind"], line["word"]) == (res["status"]["kind"], res["status"]["word"])  # the list and the page
        return res, {x["key"]: (x["value"], x["mark"], x["rule"]) for x in res["stats"]["tiles"]}, line

    off = ("–", "idle", "Not scored: no road users")
    res, tiles, line = run("i-0none", None, scene_tracks="0", scene_has_map="1")
    assert res["status"] == {"kind": "idle", "word": "2 rollouts · not scored: no road users"}
    assert tiles["collision_at_fault"] == off and tiles["offroad"] == ("0", "ok", "0 allowed")
    assert tiles["min_distance_to_obstacle_m"][::2] == ("–", "No road users")
    assert "collided" not in line["text"] and res["blocks"][0]["items"][0]["cells"][0] == "Not scored"
    # tracks outside the scored window are no evidence either
    assert run("i-0out", None, scene_tracks="7", scene_has_map="1")[1]["collision_at_fault"] == off
    res, tiles, _ = run("i-0bare", None, scene_tracks="0", scene_has_map="0")
    assert res["status"] == {"kind": "idle", "word": "2 rollouts · not scored: no road users, no map"}
    assert not [k for k, (_, mark, _) in tiles.items() if mark == "ok"]
    assert {i["status"]["kind"] for i in res["blocks"][0]["items"]} == {"idle"}  # each rollout's Passed, not green
    # a road user and no collision still passes; without a map, the head names it
    res, tiles, line = run("i-0seen", 3.2, scene_tracks="7", scene_has_map="1")
    assert res["status"] == {"kind": "ok", "word": "2 rollouts"} and "0 of 2 collided at fault" in line["text"]
    assert tiles["collision_at_fault"] == ("0", "ok", "0 allowed")
    # a run from before the distance was recorded: no claim about road users
    old = results_summary({"progress": 0.9, "collision_at_fault": 0.0}, 1)
    assert ui._drive_stats(old, ui.alpasim_summary(old), {}, {})["tiles"][-1]["rule"] == "Not recorded"
    assert run("i-0road", 3.2, scene_has_map="0")[0]["status"]["word"] == "2 rollouts · not scored: no map"


def test_a_recorded_run_says_that_its_nurec_pass_is_not_scored_only_when_it_has_no_scene_score(fake):
    def status(name, main, nurec):  # (rollout status, distance to the closest road user) of each pass
        docs = []
        for st, distance in (main, nurec):
            doc = results_summary(
                {"progress": 0.9, "collision_at_fault": 0.0, "min_distance_to_obstacle_m": distance}, 1
            )
            doc["rollouts"][0].update({"status": st} if st else {})
            docs.append(doc)
        alpasim_run(fake, name, params={"renderer": "recorded"}, summary=docs[0], nurec=docs[1])
        return ui.App(fake).run("alpasim", ru(name))["results"]["status"]

    gap = {"kind": "idle", "word": "1 rollout · not scored: no road users"}
    unscored = {"kind": "caution", "word": "The NuRec pass is not scored"}
    assert status("i-0ra", ("pass", 3.2), ("pass", None))["kind"] == "ok"  # scored, without road users
    assert status("i-0rb", ("pass", None), ("pass", 3.2)) == gap
    assert status("i-0rc", ("pass", None), (None, None)) == unscored == status("i-0rd", ("pass", 3.2), (None, 3.2))


def test_an_alpasim_run_that_passed_only_up_to_a_scoring_cut_never_reads_green():
    # AlpaSim stops the scoring 4 m off the logged path: a caution, never the ✓
    m = {"progress": 0.9, "collision_at_fault": 0.0, "dist_to_gt_trajectory": 0.5, "duration_frac_20s": 1.0}
    doc = results_summary(m, 2)
    for r in doc["rollouts"]:
        r["status"] = "pass"
    assert ui.line_alpasim(doc)["kind"] == "ok"
    tile = lambda d: ui._drive_stats(d, ui.alpasim_summary(d), None, {})["tiles"][0]  # noqa: E731
    assert (tile(doc)["mark"], tile(doc)["rule"]) == ("ok", "0 allowed")
    hit = json.loads(json.dumps(doc))
    hit["rollouts"][0].update(status="fail", metrics={**m, "collision_at_fault": 1.0})
    assert (tile(hit)["mark"], tile(hit)["rule"]) == ("negative", "Over the limit: 0 allowed")
    doc["rollouts"][1]["metrics"].update(dist_to_gt_trajectory=4.2, duration_frac_20s=0.15511)
    # whole (a status word has 60 characters), its seconds to 0.1 s
    said = {"kind": "caution", "word": "1 of 2 scored for 3.1 s only: left the logged path"}
    assert ui._status_of(ui.line_alpasim(doc)) == said
    # the at-fault tile's pass is no green: events after the cut do not count
    rows = ui._rollouts_block(doc)["items"]
    assert ui._status_of(rows[0]["status"]) == {
        "kind": "caution",
        "word": "Scored for 3.1 s only: left the logged path",
    }
    st = ui._drive_stats(doc, ui.alpasim_summary(doc), said, {})
    t = st["tiles"][0]
    assert (t["mark"], t["rule"]) == ("caution", "0 allowed · 1 of 2 rollouts scored only in part")
    # the head says how many, so clean counts never read as a full pass
    assert st["part"] == 1 and "part" not in ui._drive_stats(hit, ui.alpasim_summary(hit), None, {})


def test_a_crash_that_the_video_shows_after_alpasim_stopped_scoring_is_never_a_pass(fake):
    step = 100_000
    series = {
        "eval_relevant": [0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        "dist_to_gt_trajectory": [0, 0, 0, 1, 2, 3, ui.AL.MAX_DIST_TO_GT_M + 0.5, 5, 5, 5],
        "collision_front": [0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
    }
    rows = [
        {"name": k, "timestamps_us": i * step, "values": v, "clipgt_id": "clipgt-a", "rollout_id": "r0"}
        for k, vs in series.items()
        for i, v in enumerate(vs)
    ]
    facts = json.loads(json.dumps(ui.AL.RF.facts(rows)))
    doc = results_summary({"collision_at_fault": 0.0, "progress": 0.9, "dist_to_gt_trajectory": 4.5}, 1)
    doc["rollouts"][0].update(status="pass", scene_key="clipgt-a", rollout_id="r0")
    doc["rollouts"][0]["metrics"]["duration_frac_20s"] = 0.02  # scored from the handover to the cut: 0.4 s
    # without rollout-facts.json, the cut's own words
    assert ui._status_of(ui.line_alpasim(doc))["word"] == "Scored for 0.4 s only: left the logged path"
    video = "videos/clipgt-a/r0/clipgt-a_r0.mp4"
    base = alpasim_run(fake, "i-0late", summary=doc, files=[video])
    fake.s3["gpu"].objects[base + "rollout-facts.json"] = json.dumps(facts).encode()
    res = ui.App(fake).run("alpasim", ru("i-0late"))["results"]
    said = {"kind": "caution", "word": "Collided 0.2 s after scoring stopped"}
    assert res["status"] == said
    tile = {t["key"]: t for t in res["stats"]["tiles"]}["collision_at_fault"]
    assert (tile["value"], tile["mark"], tile["rule"]) == (
        "0",
        "caution",
        "1 of 1 after scoring stopped · not counted",
    )
    assert res["stats"]["part"] == 1  # the head says it: the tile's own note is the crash after the cut
    assert res["stats"]["cues"][video]["events"][-1] == {
        "at": 0.8,
        "say": "Collision at fault: front",
        "fail": True,
        "late": True,
    }
    # the rollout review's At-fault cell is Not counted, never a plain No; its ⓘ says why
    two = {**doc, "rollouts": [doc["rollouts"][0], {**doc["rollouts"][0], "scene_key": "clipgt-b", "rollout_id": "r1"}]}
    review = {x["name"]: x for x in ui._rollouts_block(two, None, [video], facts)["items"]}
    assert (review["r0"]["cells"][0], review["r1"]["cells"][0]) == ({"kind": "caution", "word": "Not counted"}, "No")
    assert any(a.startswith("Not counted: ") for a in ui._rollouts_block(two, None, [video], facts)["about"])
    row = next(r for r in ui.App(fake).runs("alpasim") if r["run_id"] == ru("i-0late"))
    assert (row["result"]["kind"], row["result"]["word"]) == ("caution", said["word"])
    assert "collided at fault" not in row["result"]["text"]


def test_an_alpasim_run_s_rollout_review_puts_the_worst_rollout_first_and_its_closest_distance():
    doc = results_summary({"collision_at_fault": 0.5, "min_distance_to_obstacle_m": 4.0, "progress": 0.8}, 2)
    m0 = {"collision_at_fault": 0.0, "min_distance_to_obstacle_m": 6.0, "progress": 0.9}
    m1 = {"collision_at_fault": 1.0, "min_distance_to_obstacle_m": 2.0, "progress": 0.7}
    doc["rollouts"][0].update(status="pass", rollout_id="r0", scene_key="s", metrics=m0)
    doc["rollouts"][1].update(
        status="fail", failure_reason="collision_at_fault", rollout_id="r1", scene_key="s", metrics=m1
    )
    # each row plays its rollout's video, named "the video"; a row without one says so
    names = {"videos/s/r1/s_r1.mp4", "nurec/videos/s/r0/s_r0.mp4"}
    block = ui._rollouts_block(doc, None, names)
    assert block["status_title"] == "Scene score"
    # the tiles' columns, Wrong lane too (no rule: no mark)
    assert block["columns"][1:] == [
        "At-fault collision",
        "Off-road",
        "Wrong lane",
        "Route progress",
        "Closest road user",
    ]
    assert [(i["name"], i["status"]["word"], i["cells"], i["files"], i.get("no_files")) for i in block["items"]] == [
        (
            "r1",
            "Did not pass: an at-fault collision",
            [{"kind": "negative", "word": "Collided"}, "–", "–", "70 %", "2.0 m"],
            [{"name": "videos/s/r1/s_r1.mp4", "label": "the video"}],
            None,
        ),
        ("r0", "Passed", ["No", "–", "–", "90 %", "6.0 m"], [], "No video"),
    ]
    assert any(a.startswith("No video: ") for a in block["about"])
    # a scene without a map does not score off-road and wrong lane: never "No"
    no_map = ui._rollouts_block(doc, {"scene_has_map": "0"})["items"]
    assert [i["cells"][1:3] for i in no_map] == [["Not scored", "Not scored"]] * 2
    # a lane change and a corridor exit, where recorded, have their columns
    m0.update(wrong_lane=1.0, left_corridor_laterally=0.0)
    m1.update(left_corridor_laterally=1.0)
    wide = ui._rollouts_block(doc, None, names)
    assert wide["columns"][3:5] == ["Left the corridor", "Wrong lane"]
    assert [i["cells"][2:4] for i in wide["items"]] == [
        [{"kind": "negative", "word": "Off the logged path"}, "–"],
        ["No", "Yes"],
    ]
    # no rollout scored: the run's Outcome says it, not every row
    for r in doc["rollouts"]:
        r.pop("status")
    bare = ui._rollouts_block(doc, None, names)
    assert "status_title" not in bare and all("status" not in i for i in bare["items"])
    tiles = {t["key"]: t for t in ui._drive_stats(doc, ui.alpasim_summary(doc), {"kind": "ok"}, {})["tiles"]}
    closest = tiles["min_distance_to_obstacle_m"]
    assert (closest["value"], closest["rule"]) == ("2.0", "Closest of 2 rollouts · mean 4.0 m")


def test_a_rollout_video_has_its_scored_window_and_events_at_their_seconds():
    # the scored window runs from the handover to the last scored step; the NuRec pass's video has none
    ev = {
        "v": 2,
        "first_us": 0,
        "handover_us": 1_700_000,
        "last_us": 9_900_000,
        "step_us": 100_000,
        "metrics": {
            # one front crash is three metrics at one step: one row; wrong lane has no scene-score rule
            "collision_any": {"t_us": 3_100_000, "index": 31},
            "collision_front": {"t_us": 3_100_000, "index": 31},
            "collision_at_fault": {"t_us": 3_100_000, "index": 31},
            "wrong_lane": {"t_us": 2_400_000, "index": 24},
        },
        "n_frames": 100,
        "spans": {},
    }
    facts = {
        "v": 1,
        "kind": "rollout-facts",
        "rollouts": [
            {
                "clipgt_id": "s",
                "rollout_id": "r1",
                "events": ev,
                "motion": {"v": 1, "driven_m": 9.0, "logged_min_m": 8.0, "no_motion": False},
            }
        ],
    }
    names = {"videos/s/r1/s_r1.mp4", "nurec/videos/s/r1/s_r1.mp4", "videos/s/r0/s_r0.mp4"}
    cues = ui._rollout_cues(facts, names)
    assert cues == {
        "videos/s/r1/s_r1.mp4": {
            "from": 1.7,
            "to": 9.9,
            "step": 0.1,
            "events": [
                {"at": 2.4, "say": "Wrong lane", "fail": False},
                {"at": 3.1, "say": "Collision at fault: front", "fail": True},
            ],
        }
    }
    out = ui._stats_out({"n": 1, "tiles": [], "cues": cues, "cues_about": ui.EVENTS_ABOUT})
    assert out["cues"] == cues and "4 m off the logged path" in out["cues_about"]
    assert ui._rollout_cues({"_unreadable": True}, names) == {}


def test_an_alpasim_rollout_that_failed_its_scene_score_is_a_drive_that_did_not_pass(fake):
    # no error, but a failed scene score: the negative mark (it ran to its end), not "1 rollout"
    doc = results_summary({"collision_at_fault": 0.0, "offroad": 1.0, "progress": 0.19}, 1)
    doc["rollouts"][0].update(status="fail", failure_reason="offroad", score=0)
    alpasim_run(fake, "i-0off", summary=doc)
    res = ui.App(fake).run("alpasim", ru("i-0off"))["results"]
    assert res["status"] == {"kind": "negative", "word": "Did not pass: off-road"}
    tiles = {t["key"]: t for t in res["stats"]["tiles"]}
    assert (tiles["offroad"]["value"], tiles["offroad"]["mark"]) == ("1", "negative")
    assert (tiles["collision_at_fault"]["value"], tiles["collision_at_fault"]["mark"]) == ("0", "ok")
    assert tiles["progress"]["value"] == "19" and tiles["progress"]["unit"] == "%"
    # the scene score has no progress rule: no mark and no invented limit
    assert tiles["progress"]["mark"] is None and tiles["progress"]["rule"] == ""
    assert tiles["progress"]["title"].startswith("No limit: ")
    row = next(r for r in ui.App(fake).runs("alpasim") if r["run_id"] == ru("i-0off"))
    assert row["result"]["kind"] == "negative" and row["result"]["word"] == "Did not pass: off-road"


def test_an_alpasim_rollout_that_left_the_corridor_sideways_says_so(fake):
    # AlpaSim's scene score also fails a rollout that got max_dist_to_gt_trajectory sideways from the logged path
    doc = results_summary({"collision_at_fault": 0.0, "offroad": 0.0, "left_corridor_laterally": 1.0}, 1)
    doc["rollouts"][0].update(status="fail", failure_reason="left_corridor_laterally", score=0)
    alpasim_run(fake, "i-0lat", summary=doc)
    res = ui.App(fake).run("alpasim", ru("i-0lat"))["results"]
    assert res["status"] == {"kind": "negative", "word": "Did not pass: off the logged path"}
    # its own tile fails, so the page does not show only the other rules' passes
    tiles = {t["key"]: t for t in res["stats"]["tiles"]}
    assert (tiles["left_corridor_laterally"]["value"], tiles["left_corridor_laterally"]["mark"]) == ("1", "negative")


def test_alpasim_results_read_the_run_level_means_as_launch_alpasim_batch_does(fake):
    doc = results_summary({"collision_at_fault": 0.25, "progress": 0.75, "offroad": 0.0}, 3, errors=1)
    # the driver containers can write this file: the batch's rules apply
    doc["metrics_results"][0].update({"a<b": 1.0, "x<script>": 2.0, "flag": True, "nan_metric": float("nan"), HF: 0.5})
    base = alpasim_run(
        fake,
        "i-0abc",
        params={
            "driver": "vavam",
            "traffic": "catk",
            "renderer": "nurec",
            "ego": "closed",
            "requirement": "REQ-1,REQ-2",
            "scene_has_map": "0",
            "start_offset_us": "1500000",
        },
        summary=doc,
        files=(
            "metrics_plot.png",
            "videos/clipgt-a/0/camera_front.mp4",
            "videos/clipgt-a@t0=AUTO/1/camera_front.mp4",
            "aggregate/videos/all/x.mp4",
        ),
    )
    res = ui.App(fake).run("alpasim", ru("i-0abc"))["results"]
    means, rows = AB.parse_summary(json.loads(json.dumps(doc)))
    assert (
        res["status"]
        == {"kind": "caution", "word": "1 of 3 rollouts failed"}
        == {"kind": "caution", "word": f"{sum(r['error'] for r in rows)} of {len(rows)} rollouts failed"}
    )
    assert res["columns"] == ["Metric", "Mean", "Std"]
    # a known metric is named in words, with its key, meaning and direction in the ⓘ
    shown = {i["name"]: i["cells"] for i in res["items"]}
    words = {"collision_at_fault": "Collision at fault", "offroad": "Off road", "progress": "Progress"}
    assert set(shown) == {words.get(k, k) if k != HF else "hf_…(redacted)" for k in means} and HF not in json.dumps(res)
    assert shown["Collision at fault"] == ["0.25", "0.1"] and "a<b" not in shown and "nan_metric" not in shown
    hints = {i["name"]: i.get("hint") for i in res["items"]}
    assert all(hints[w].startswith(f"{k}: ") for k, w in words.items())
    facts = dict(res["facts"])
    assert facts["Rollouts"] == "3, 1 with errors" and facts["Requirement"] == "REQ-1,REQ-2"
    assert (facts["Traffic"], facts["Renderer"], facts["Ego"]) == ("Reactive (CATK)", "NuRec", "Closed loop")
    # every traffic mode has its words
    from pipeline_cli.ui.results_nurec import TRAFFIC_WORDS

    assert set(TRAFFIC_WORDS) == set(ui.stages.FORMATS["TRAFFIC"].split("|")) == set(AB.TRAFFIC_MODES)
    assert (
        facts["Map"].startswith("None in the scene: offroad")
        and facts["Start offset"] == "1.5 s after the first rig pose"
    )
    assert res["warnings"] == [AL.CATK_WARNING]
    assert res["figures"] == [{"key": base + "metrics_plot.png", "kind": "image", "label": "metrics_plot.png"}]
    rolls, videos = res["blocks"][:2]
    assert rolls["title"] == "Rollouts" and rolls["items"][0]["status"]["word"] == "Error"
    # the Driving result starts on the worst rollout's video, if any
    worst = rolls["items"][0]["files"]
    assert res["stats"]["first"] == (worst[0]["key"][len(base) :] if worst else None)
    # each video by its scene and rollout, not its file's path
    assert videos["title"] == "Rollout videos" and [i["name"] for i in videos["items"]] == [
        "clipgt-a · 0",
        "clipgt-a@t0=AUTO · 1",
    ]  # the runner's videos/ (also with a scene key), not AlpaSim's links
    assert videos["items"][0]["files"] == [
        {"key": base + "videos/clipgt-a/0/camera_front.mp4", "kind": "video", "label": "the video"}
    ]
    assert res["sources"] == [base + "aggregate/results-summary.json"] and "verdict" not in res
    # when the rollout rows play every video, no Rollout videos list
    for r, rid in zip(doc["rollouts"], ("0", "1", "2")):
        r["rollout_id"] = rid
    alpasim_run(
        fake,
        "i-0own",
        summary=doc,
        files=("videos/clipgt-a/0/camera_front.mp4", "videos/clipgt-a@t0=AUTO/1/camera_front.mp4"),
    )
    titles = [b["title"] for b in ui.App(fake).run("alpasim", ru("i-0own"))["results"]["blocks"]]
    assert titles[0] == "Rollouts" and "Rollout videos" not in titles
    # no results file: no section
    assert ui.App(fake).run("alpasim", R_SIM)["results"] is None
    alpasim_run(fake, "i-0bad", summary=b"{nope")
    bad = ui.App(fake).run("alpasim", ru("i-0bad"))["results"]
    assert bad["status"]["word"] == "Not readable" and "not JSON" in bad["notes"][0]
    alpasim_run(fake, "i-0all", summary=results_summary({"progress": 0.1}, 2, errors=2))
    assert ui.App(fake).run("alpasim", ru("i-0all"))["results"]["status"] == {
        "kind": "failed",
        "word": "All 2 rollouts failed",
    }
    # the run list reads the summary once: the page's 30 s redraws do not read it again
    gpu, keys = fake.s3["gpu"], []
    real = gpu.get_object

    def spy(*a, **kw):
        keys.append(kw.get("Key") or a[1])
        return real(*a, **kw)

    gpu.get_object = spy
    app = ui.App(fake)
    rows = {r["run_id"]: r for r in app.runs("alpasim")}
    assert rows[ru("i-0abc")]["result"] == {
        "kind": "caution",
        "word": "1 of 3 rollouts failed",
        # the run page's words, not the raw means
        "text": "2 of 3 collided at fault · lowest route progress 75 %",
    }
    first = [k for k in keys if k.endswith("aggregate/results-summary.json")]
    app.runs("alpasim")
    assert first and [k for k in keys if k.endswith("aggregate/results-summary.json")] == first


def test_alpasim_results_put_the_nurec_and_recorded_passes_side_by_side(fake):
    params = {
        "driver": "alpamayo1_5",
        "renderer": "recorded",
        "ego": "logged",
        "recorded_frames": "180",
        "nre_frames": "0",
    }
    base = alpasim_run(
        fake,
        "i-0rec",
        params=params,
        summary=results_summary({"min_ade@2s(GT)": 0.8}, 2),
        nurec=results_summary({"min_ade@2s(GT)": 1.1}, 2),
        files=("videos/s/0/front.mp4", "nurec/videos/s/0/front.mp4"),
    )
    res = ui.App(fake).run("alpasim", ru("i-0rec"))["results"]
    # no scene-score status: the neutral mark, never the green one
    assert res["status"] == {"kind": "idle", "word": "No scene score · 2 rollouts"} and "warnings" not in res
    assert res["columns"] == ["Metric", "NuRec pass", "Recorded pass"]
    assert [(i["name"], i["cells"]) for i in res["items"]] == [("minADE@2s(GT)", ["1.1", "0.8"])]
    facts = dict(res["facts"])
    assert facts["Rollouts, recorded pass"] == facts["Rollouts, NuRec pass"] == "2"
    assert facts["Renderer"] == "Logged camera frames, after a NuRec pass" and facts["Ego"] == "Follows the logged path"
    assert facts["Recorded pass frames"] == "180 logged, 0 drawn by NuRec"
    assert [(i["name"], i["cells"]) for i in res["blocks"][0]["items"]] == [
        ("s · 0", ["NuRec"]),
        ("s · 0", ["Recorded"]),
    ]
    assert res["sources"] == [base + "aggregate/results-summary.json", base + "nurec/aggregate/results-summary.json"]
    # NuRec frames in the recorded pass, or a NuRec pass with failed rollouts, are worth a look
    alpasim_run(
        fake,
        "i-0mix",
        params={**params, "nre_frames": "3"},
        summary=results_summary({"x": 1.0}, 2),
        nurec=results_summary({"x": 1.0}, 2, errors=1),
    )
    mix = ui.App(fake).run("alpasim", ru("i-0mix"))["results"]
    assert mix["status"] == {"kind": "caution", "word": "The NuRec pass has failed rollouts"}
    assert mix["warnings"][0].startswith("The recorded pass shows frames NuRec drew (nre_frames=3)")
    alpasim_run(fake, "i-0one", params=params, summary=results_summary({"x": 1.0}, 2))
    assert ui.App(fake).run("alpasim", ru("i-0one"))["results"]["status"]["word"] == "No readable NuRec pass"


def test_alpamayo2edge_results_show_the_bench_and_stream_its_videos_no_store(server, fake):
    """A row per event, without its reasoning text or positions; the event videos are labelled confidential
    (docs/design/alpamayo2-edge.md D9)."""
    clip, other, sha = "1ae17e2a-bc07-4e57-a04b-e9d5a372cd1e", "2be17e2a-bc07-4e57-a04b-e9d5a372cd1e", "ab" * 20
    base, g, text = run_key("alpamayo2edge", ru("edge01")), fake.s3["gpu"].objects, "THE-MODEL-REASONING-TEXT"
    g[base + "run.json"] = json.dumps(
        {
            "stage": "alpamayo2edge",
            "run_id": ru("edge01"),
            "status": "SUCCEEDED",
            "params": {"tag": "edge01", "video": "1"},
        }
    ).encode()
    g[base + "result.json"] = json.dumps(
        {
            "status": "partial",
            "events": 2,
            "measured": 1,
            "skipped": ["x"],
            "horizon_s": 5.0,
            "min_ade_m_mean": 1.25,
            "min_fde_m_mean": 2.5,
            "model_load_s": 20.0,
            "load_s_median": 3.0,
            "infer_s_median": 1.5,
            "infer_s_first": 9.0,
            "peak_allocated_gib": 12.0,
            "peak_reserved_gib": 13.0,
            "gpu": "NVIDIA L40S",
            "a2e_rev": sha,
            "a2e_ref": sha,
            "torch": "2.8.0",
            "videos": 1,
        }
    ).encode()
    g[base + "samples.jsonl"] = "\n".join(
        json.dumps(x)
        for x in (
            {
                "clip_id": clip,
                "t0_us": 5_784_920,
                "min_ade_m": 1.25,
                "min_fde_m": 2.5,
                "cot": [[[text]]],
                "pred_xyz": [[[1.0, 0.0, 0.0]]],
            },
            {"clip_id": other, "t0_us": 3_000_000, "error": "ValueError: no camera"},
        )
    ).encode()
    video = f"videos/{clip}_5784920.mp4"
    g[base + video], g[base + "videos/videos.json"] = b"0123456789", b"{}"
    res = ui.App(fake).run("alpamayo2edge", ru("edge01"))["results"]
    assert res["status"] == {"kind": "caution", "word": "1 of 2 events measured"}
    # the run list's Result is the lamp only, so a partly measured run never reads Succeeded
    (row,) = ui.App(fake).runs("alpamayo2edge")
    assert row["result"] == {"kind": "caution", "word": "1 of 2 events measured", "text": ""}
    facts = dict(res["facts"])
    assert facts["Events"] == "1 of 2 measured, 1 left out" and facts["Mean minADE / minFDE at 5 s"].startswith(
        "1.250 m"
    )
    assert facts["Videos"] == "1 of 1 measured events" and facts["Pins"] == f"model {sha[:12]}, code {sha[:12]}"
    assert (facts["Source"], facts["Data"]) == ("PhysicalAI-AV navigation events", "confidential (PhysicalAI-AV)")
    assert res["columns"] == ["Clip", "t0", "minADE", "minFDE"]
    assert [(i["name"], i["cells"], i["status"]) for i in res["items"]] == [
        (clip, ["5.785 s", "1.250 m", "2.500 m"], None),
        (other, ["3.000 s", "", ""], {"kind": "failed", "word": "Failed"}),
    ]
    (vids,) = res["blocks"]
    assert vids["title"] == "Event videos (confidential)" and vids["items"][0]["files"] == [
        {"key": base + video, "kind": "video", "label": video.rsplit("/", 1)[-1]}
    ]
    assert (
        any("confidential" in a for a in res["about"])
        and text not in json.dumps(res)
        and "pred_xyz" not in json.dumps(res)
    )
    r, body = request(server, "GET", f"/api/run?b=gpu&dir=alpamayo2edge&id={ru('edge01')}")
    assert r.status == 200 and r.getheader("Cache-Control") == "no-store" and text not in body.decode()
    r, body = request(server, "GET", f"/api/object?b=gpu&key={base}{video}", {"Sec-Fetch-Site": "same-origin"})
    assert (r.status, body, r.getheader("Content-Type"), r.getheader("Cache-Control")) == (
        200,
        b"0123456789",
        "video/mp4",
        "no-store",
    )


def test_alpamayo2edge_results_show_the_alpajudge_scores_without_any_text(fake):
    """A Judge column with the best candidate's RB (else the mean); a failed judge says so (D12)."""
    clip = "1ae17e2a-bc07-4e57-a04b-e9d5a372cd1e"
    base, g = run_key("alpamayo2edge", ru("edge01")), fake.s3["gpu"].objects
    g[base + "run.json"] = json.dumps(
        {
            "stage": "alpamayo2edge",
            "run_id": ru("edge01"),
            "status": "SUCCEEDED",
            "params": {"tag": "edge01", "judge": "1"},
        }
    ).encode()
    judge = {
        "status": "scored",
        "rb": {"scored": 1, "mean": 0.6, "best_mean": 0.82},
        "rf": {"scored": 0},
        "nominal_skipped": 2,
        "no_reference": 0,
    }
    g[base + "result.json"] = json.dumps({"status": "measured", "events": 1, "measured": 1, "judge": judge}).encode()
    g[base + "samples.jsonl"] = "\n".join(
        json.dumps({"clip_id": clip, "t0_us": t0, "min_ade_m": 1.0, "min_fde_m": 2.0}) for t0 in (5_000_000, 9_000_000)
    ).encode()
    g[base + "judge.jsonl"] = "\n".join(
        json.dumps(x)
        for x in (  # two events of one clip: each row its own score
            {
                "clip_id": clip,
                "t0_us": 5_000_000,
                "rb_best": 0.82,
                "rb_mean": 0.6,
                "nominal": [1, 3],
                "reference": True,
            },
            {"clip_id": clip, "t0_us": 9_000_000, "rb_best": 0.4, "rb_mean": 0.3, "nominal": [], "reference": True},
        )
    ).encode()
    res = ui.App(fake).run("alpamayo2edge", ru("edge01"))["results"]
    facts = dict(res["facts"])
    assert facts["AlpaJudge-RB"] == "mean 0.600 over the candidates of 1 events; best candidate 0.820"
    assert facts["AlpaJudge left out"] == "2 <NOMINAL> texts" and "AlpaJudge-RF" not in facts
    assert res["columns"][-1] == "Judge" and [i["cells"][-1] for i in res["items"]] == ["RB 0.82", "RB 0.40"]
    g[base + "result.json"] = json.dumps(
        {"status": "measured", "events": 1, "measured": 1, "judge": {"status": "failed", "error": "OutOfMemoryError"}}
    ).encode()
    assert (
        dict(ui.App(fake).run("alpamayo2edge", ru("edge01"))["results"]["facts"])["AlpaJudge"]
        == "Failed (OutOfMemoryError): judge.log"
    )


def test_alpamayo2edge_results_on_an_operator_sample_set_name_the_set_and_its_label(fake):
    """The set's manifest sha256 too; the label is "operator data, private", not "confidential" (D10)."""
    base, g, sha = run_key("alpamayo2edge", ru("own01")), fake.s3["gpu"].objects, "cd" * 32
    g[base + "run.json"] = json.dumps(
        {
            "stage": "alpamayo2edge",
            "run_id": ru("own01"),
            "status": "SUCCEEDED",
            "params": {"tag": "own01", "video": "1"},
        }
    ).encode()
    g[base + "result.json"] = json.dumps(
        {
            "status": "measured",
            "source": "samples",
            "sample_set": {"name": "set1", "manifest_sha256": sha},
            "events": 2,
            "measured": 2,
            "scored": 1,
            "horizon_s": 5.0,
            "min_ade_m_mean": 0.5,
            "min_fde_m_mean": 1.0,
            "videos": 1,
        }
    ).encode()
    g[base + "samples.jsonl"] = "\n".join(
        json.dumps(x)
        for x in (
            {"sample_id": R_SIM, "t0_us": 2_000_000, "min_ade_m": 0.5, "min_fde_m": 1.0, "uniform_cameras": []},
            {"sample_id": "s2", "t0_us": 2_000_000, "uniform_cameras": ["CAMERA_REAR_LEFT_70FOV"]},
        )
    ).encode()
    g[base + "videos/s1.mp4"] = b"0123456789"
    res = ui.App(fake).run("alpamayo2edge", ru("own01"))["results"]
    facts = dict(res["facts"])
    assert facts["Source"] == f"Operator sample set set1, manifest sha256 {sha}"
    assert (
        facts["Data"] == "operator data, private"
        and facts["Samples"] == "2 of 2 measured, 1 with a logged future (scored)"
    )
    assert res["columns"] == ["Sample", "t0", "minADE", "minFDE", "Uniform"]
    assert [(i["name"], i["cells"]) for i in res["items"]] == [
        (R_SIM, ["2.000 s", "0.500 m", "1.000 m", ""]),
        ("s2", ["2.000 s", "", "", "REAR_LEFT_70FOV"]),
    ]
    (vids,) = res["blocks"]
    assert vids["title"] == "Sample videos (operator data, private)" and vids["items"][0]["name"] == "s1.mp4"
    assert "operator data, private" in res["about"][0] and "confidential" not in json.dumps(res)
    # without result.json yet: the label comes from run.json's samples param
    g[base + "run.json"] = json.dumps(
        {
            "stage": "alpamayo2edge",
            "run_id": ru("own01"),
            "status": "RUNNING",
            "params": {"tag": "own01", "samples": f"set1/{sha}"},
        }
    ).encode()
    del g[base + "result.json"]
    res = ui.App(fake).run("alpamayo2edge", ru("own01"))["results"]
    facts = dict(res["facts"])
    assert (facts["Source"], facts["Data"]) == (
        f"Operator sample set set1, manifest sha256 {sha}",
        "operator data, private",
    )
    assert "operator data, private" in res["about"][0] and "confidential" not in json.dumps(res)
    # the folder names the run, not the set: a samples- folder name without the samples param decides nothing
    other = run_key("alpamayo2edge", ru("samples-own02"))
    g[other + "run.json"] = json.dumps(
        {"stage": "alpamayo2edge", "run_id": ru("samples-own02"), "status": "FAILED", "params": {"tag": "own02"}}
    ).encode()
    g[other + "samples.jsonl"] = g[base + "samples.jsonl"]
    res = ui.App(fake).run("alpamayo2edge", ru("samples-own02"))["results"]
    assert dict(res["facts"])["Data"] == "confidential (PhysicalAI-AV)", res["facts"]
    # a known source of result.json decides
    g[other + "result.json"] = json.dumps(
        {"status": "measured", "source": "physicalai_av", "events": 1, "measured": 1}
    ).encode()
    res = ui.App(fake).run("alpamayo2edge", ru("samples-own02"))["results"]
    facts = dict(res["facts"])
    assert (facts["Source"], facts["Data"]) == ("PhysicalAI-AV navigation events", "confidential (PhysicalAI-AV)")
    assert "operator data" not in json.dumps(res)


def test_alpasim_results_show_openscenario_and_the_driver_plugin_hooks(fake):
    params = {
        "driver": "my_driver",
        "openscenario_tracks": "Lead:4",
        "openscenario_n_sim_steps": "80",
        "driver_plugin_post_eval": "lane_score,ttc,never",
        "post_eval.lane_score.status": "scored",
        "post_eval.lane_score.exit_code": "0",
        "post_eval.lane_score.duration_s": "42",
        "post_eval.ttc.status": "timeout",
        "post_eval.ttc.exit_code": "124",
        "post_eval.old.status": "failed",
    }
    base = alpasim_run(
        fake,
        "i-0osc",
        params=params,
        summary=results_summary({"progress": 0.9}, 1),
        report=osc_report(),
        inputs=[{"uri": "s3://gpu-bucket/datasets/scenarios/cut-in.xosc", "name": "openscenario", "sha256": OSC_SHA}],
        files=(
            "openscenario/input.xosc",
            "openscenario/resolved.xosc",
            "aggregate/lane_score.json",
            "aggregate/ttc.json.partial",
        ),
    )
    res = ui.App(fake).run("alpasim", ru("i-0osc"))["results"]
    osc, hooks = res["blocks"]
    assert osc["title"] == "OpenSCENARIO" and osc["status"] == {"kind": "caution", "word": "2 warnings"}
    facts = facts_of(osc)
    assert facts["Scenario file"] == f"cut-in.xosc, sha256 {OSC_SHA[:12]}…"
    assert facts["Rollout start (t0)"] == "1.5 s after the first rig pose" and facts["Length (T)"] == "8 s"
    assert facts["Control steps"] == "80" and facts["esmini"] == "commit 1a2b3c4d5e6f…"
    assert facts["Event CutIn"] == "starts at 3.20 s" and facts["Event Brake"] == "starts at 5.75 s"
    assert osc["columns"][0] == "Entity" and osc["items"] == [
        {
            "name": "Lead",
            "status": None,
            "files": [],
            "cells": ["4", "automobile", "4.6 × 1.9 × 1.6", "12.4 s", "3.21 m"],
        }
    ]
    assert osc["warnings"][1] == "Map check LANE_WIDTH: lane -1 of road 3 is 2.4 m wide" and HF not in json.dumps(osc)
    assert [f["key"] for f in osc["files"]] == [base + "openscenario/input.xosc", base + "openscenario/resolved.xosc"]
    assert {f["kind"] for f in osc["files"]} == {"text"}
    assert base + "openscenario/report.json" in res["sources"]
    # every report.json field the block reads is one scripts/openscenario.py writes
    src = (ROOT / "scripts/openscenario.py").read_text()
    for field in (
        "esmini_ref",
        "dry_run",
        "start_us",
        "T_s",
        "n_sim_steps",
        "events",
        "tracks",
        "entity",
        "track",
        "label",
        "dims",
        "recorded_span_us",
        "max_distance_from_recorded_path_m",
        "map_check",
        "warnings",
    ):
        assert f'"{field}"' in src, field
    assert hooks["title"] == "Driver plugin hooks (post_eval)"
    assert [(i["name"], i["status"]["word"], i["cells"], [f["key"] for f in i["files"]]) for i in hooks["items"]] == [
        ("lane_score", "Scored", ["0", "42 s"], [base + "aggregate/lane_score.json"]),
        ("ttc", "Timed out", ["124", ""], []),
        ("never", "Not run", ["", ""], []),
        ("old", "Failed", ["", ""], []),
    ]
    assert all(i["status"]["kind"] != "failed" for i in hooks["items"])  # hooks only warn
    assert (ui._secs("1800"), ui._secs("125"), ui._secs("x")) == ("30 min", "2 min 5 s", "")
    assert "never change the run's result" in hooks["about"][0]
    # a dry run stopped before the rewrite
    alpasim_run(fake, "i-0dry", summary=results_summary({"progress": 0.9}, 1), report=osc_report(dry_run=True))
    assert ui.App(fake).run("alpasim", ru("i-0dry"))["results"]["blocks"][0]["status"]["word"] == "Dry run"
    alpasim_run(fake, "i-0junk", report={})
    junk = ui.App(fake).run("alpasim", ru("i-0junk"))["results"]
    assert junk["status"]["word"] == "No scores recorded" and junk["blocks"][0]["status"]["word"] == "No tracks"
    for i, body in enumerate((b"{no", b"[]")):
        alpasim_run(fake, f"i-0junk{i}", report=body)
        assert (
            ui.App(fake).run("alpasim", ru(f"i-0junk{i}"))["results"]["blocks"][0]["status"]["word"] == "Not readable"
        )


MC = load_module("map_check_ui", ROOT / "scripts/map_check.py")


def osc_prepare(usdz, xodr: str) -> dict:
    """openscenario/prepare.json as scripts/openscenario.py prepare writes it (no MAP_XODR: the map is in the scene)."""
    fails, warns, lines = MC.check(str(usdz), xodr.encode(), 200_000)
    rec = {
        "tool": "scripts/openscenario.py",
        "start_us": 200_000,
        "map_check": {"fails": fails, "warnings": [w for w in warns if w[0] != "MAP_XODR"], "lines": lines},
    }
    if fails:
        rec.update(
            status="refused",
            fails=[
                (
                    "MAP_CHECK",
                    f"the scene's map.xodr fails map_check.py {r} (the pose is in "
                    "prepare.json; `map check` on the desktop)",
                )
                for r, _ in fails
            ],
        )
    return json.loads(json.dumps(rec))


def test_alpasim_results_show_the_map_check_with_the_route_at_every_step_and_the_ego_box(fake, tmp_path):
    """map_check.py's verdict from openscenario/prepare.json, each reason in full, and a refused prepare."""
    from helpers import nurec_scene, xodr_road
    from test_alpasim_map import RIG_BBOX, _ring_scene, _ring_xodr

    drive = [float(x) for x in range(61)]
    clean = osc_prepare(nurec_scene(tmp_path / "a.usdz", drive, rig={"rig_bbox": RIG_BBOX}), xodr_road())
    base = alpasim_run(fake, "i-0mc1", summary=results_summary({"progress": 0.9}, 1), report=osc_report())
    fake.s3["gpu"].objects[base + "openscenario/prepare.json"] = json.dumps(clean).encode()
    res = ui.App(fake).run("alpasim", ru("i-0mc1"))["results"]
    osc, mc = res["blocks"][:2]
    assert mc["title"] == "Map check" and mc["status"] == {"kind": "ok", "word": "Passed"}
    rows = {i["name"]: (i["status"]["word"], i["cells"]) for i in mc["items"]}
    assert rows == {
        "The route at every step (ROUTE_SNAP)": ("Passed", ["No jump ahead over 59 poses"]),
        "The ego box against the lanes (LANE_UNION)": ("Passed", ["Inside at all 42 scored poses"]),
    }
    assert facts_of(mc)["Poses"].startswith("59 from 0.2 s") and facts_of(mc)["Route past the last pose"].startswith(
        "90.0 m"
    )
    # the map's own warnings go with the map check, not again under OpenSCENARIO
    assert (
        not any(w.startswith("Map check") for w in osc.get("warnings", []))
        and base + "openscenario/prepare.json" in res["sources"]
    )
    # a lane 1 m beside the drive
    beside = osc_prepare(nurec_scene(tmp_path / "b.usdz", drive, rig={"rig_bbox": RIG_BBOX}), xodr_road(offset=2.75))
    base = alpasim_run(fake, "i-0mc2", summary=results_summary({"progress": 0.9}, 1))
    fake.s3["gpu"].objects[base + "openscenario/prepare.json"] = json.dumps(beside).encode()
    (mc,) = ui.App(fake).run("alpasim", ru("i-0mc2"))["results"]["blocks"]
    ((rule, text),) = beside["map_check"]["warnings"]
    assert mc["status"] == {"kind": "caution", "word": "1 warning"} and rule == "LANE_UNION"
    assert mc["items"][1]["status"]["word"] == "Leaves the lanes" and mc["items"][1]["cells"] == [
        "Outside at 42 of 42 scored poses"
    ]
    joined = lambda xs: " ".join(x.removeprefix("… ").removesuffix(" …") for x in xs)  # noqa: E731
    assert joined(mc["warnings"]) == f"LANE_UNION: {text}" and all(len(w) <= 400 for w in mc["warnings"])
    # a route round a ring: ROUTE_SNAP fails and the prepare refuses the scene
    ring = osc_prepare(_ring_scene(tmp_path / "c.usdz", 15), _ring_xodr())
    base = alpasim_run(fake, "i-0mc3", status="FAILED")
    fake.s3["gpu"].objects[base + "openscenario/prepare.json"] = json.dumps(ring).encode()
    res = ui.App(fake).run("alpasim", ru("i-0mc3"))["results"]
    (mc,) = res["blocks"]
    ((rule, text),) = ring["map_check"]["fails"]
    # no rollout ran, so no results-summary.json
    assert res["status"] == {"kind": "failed", "word": "Stopped at the map check"}
    assert mc["status"] == {"kind": "negative", "word": "Does not pass ROUTE_SNAP"}
    assert [(i["status"]["word"], i["cells"]) for i in mc["items"]] == [
        ("Does not pass", ["From pose 0 (t=0.2 s), 14 poses in all"]),
        ("Not run", ["It runs after the route passed"]),
    ]
    assert joined(mc["notes"][:-1]) == f"{rule}: {text}" and "cutting that lane link" in mc["notes"][-2]
    assert "refused the scene (MAP_CHECK)" in mc["notes"][-1]
    plain = osc_prepare(nurec_scene(tmp_path / "d.usdz", drive), xodr_road())
    base = alpasim_run(fake, "i-0mc4", summary=results_summary({"progress": 0.9}, 1))
    fake.s3["gpu"].objects[base + "openscenario/prepare.json"] = json.dumps(plain).encode()
    (mc,) = ui.App(fake).run("alpasim", ru("i-0mc4"))["results"]["blocks"]
    assert mc["items"][1]["status"]["word"] == "Not checked" and mc["items"][1]["cells"][0].startswith("no rig_bbox")
    # an unreadable prepare.json says so; one from before the map check is not shown
    for rid, body in (("i-0mc5", b"{no"), ("i-0mc6", json.dumps({"tool": "scripts/openscenario.py"}).encode())):
        base = alpasim_run(fake, rid, summary=results_summary({"progress": 0.9}, 1))
        fake.s3["gpu"].objects[base + "openscenario/prepare.json"] = body
    assert ui.App(fake).run("alpasim", ru("i-0mc5"))["results"]["blocks"][0]["status"]["word"] == "Not readable"
    assert ui.App(fake).run("alpasim", ru("i-0mc6"))["results"].get("blocks") is None


def library_gates(passing=False, traffic="replay"):
    """gates.json as scripts/alpasim_library.evaluate writes it, for three scenarios x one driver. Unless passing,
    ped-crossing collides and night-merge's launch is missing."""
    base = {
        "repeats": 1,
        "rollouts": 2,
        "traffic": traffic,
        "renderer": "nurec",
        "ego": "closed",
        "start_us": "",
        "own": False,
        "consistency": False,
        "harmonizer": False,
        "openscenario_tracks": "",
        "drivers": ["vavam"],
    }
    scenarios = [
        {
            **base,
            "id": "left-turn",
            "key": "urban@3/left-turn",
            "scene": "clipgt-a",
            "odd": ["weather=rain", "ego_maneuver=left_turn"],
            "requirements": ["REQ-1"],
        },
        {
            **base,
            "id": "ped-crossing",
            "key": "urban@3/ped-crossing",
            "scene": "clipgt-b",
            "odd": ["critical_objects=pedestrian"],
            "requirements": ["REQ-1", "REQ-2"],
        },
        {
            **base,
            "id": "night-merge",
            "key": "urban@3/night-merge",
            "scene": "clipgt-c",
            "odd": ["time_of_day=night"],
            "requirements": ["REQ-3"],
        },
    ]
    gates = [
        AL._gate({"metric": "collision_at_fault", "max": 0}, 1, scenarios),
        AL._gate({"metric": "progress", "min": 0.8, "mark": "advisory"}, 2, scenarios),
        AL._gate(
            {"metric": "offroad", "max": 1.0 if passing else 0.5, "stat": "upper95", "requirement": "REQ-2"},
            3,
            scenarios,
        ),
        AL._gate({"metric": "comfort", "max": 1, "mark": "not_evaluated"}, 4, scenarios),
    ]
    library = {
        "name": "urban",
        "version": 3,
        "sha256": "ab" * 32,
        "scenarios": scenarios,
        "split": None,
        "gates": gates,
    }
    wiz_extra = "runtime.simulation_config.n_rollouts=2;eval.parse_unstructured_debug_info=false"
    rec = {
        "traffic": traffic,
        "renderer": "nurec",
        "ego": "closed",
        "openscenario_tracks": "",
        "scene_has_map": "1",
        "driver": "vavam",
        "harmonizer": "0",
        "wiz_extra": wiz_extra,
        "planner_delay_ms": "0",
    }
    # the AlpaSim config that ran (wizard-config.yaml): what the batch asked for
    executed = {
        "n_rollouts": 2,
        "n_sim_steps": 200,
        "control_timestep_us": 100_000,
        "planner_delay_us": 0,
        "start_time_offset_us": None,
        "parse_unstructured_debug_info": False,
        "force_gt_duration_us": 1_700_000,
    }

    def launch(n, sid, iid, collision):
        return {
            "scenario": sid,
            "driver": "vavam",
            "n": n,
            "status": "OK",
            "record": rec,
            "executed": executed,
            "wiz_extra": wiz_extra,
            "s3": f"s3://gpu-bucket/{run_key('alpasim', iid)}",
            "per_rollout": [
                {
                    "metrics": {"collision_at_fault": collision, "progress": 0.9, "offroad": 0.0},
                    "error": False,
                    "actors_seen": True,
                }
            ]
            * 2,
        }

    results = [
        launch(1, "left-turn", ulid_run(71), 0.0),
        launch(2, "ped-crossing", ulid_run(72), 0.0 if passing else 1.0),
    ]
    if passing:
        results.append(launch(3, "night-merge", ulid_run(73), 0.0))
    return json.loads(json.dumps(AL.evaluate(library, results)))


def consistency_csv(rows):
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(AL.CONSISTENCY_COLUMNS)
    w.writerows([AB.fmt(r.get(c)) for c in AL.CONSISTENCY_COLUMNS] for r in rows)
    return out.getvalue().encode()


def batch_run(fake, ts, gates=None, consistency=None, status="SUCCEEDED"):
    g = fake.s3["gpu"].objects
    base = run_key("alpasim-batch", ts)
    g[base + "run.json"] = json.dumps(
        {
            "stage": "alpasim-batch",
            "run_id": ts,
            "status": status,
            "exit_code": 0,
            "started": "2026-10-30T07:00:00Z",
            "finished": "2026-10-30T09:00:00Z",
            "duration_s": 7200,
            "params": {"library": "urban", "library_version": "3"},
            "parents": [{"stage": "alpasim", "run_id": R_SIM}],
        }
    ).encode()
    if gates is not None:
        g[base + "gates.json"] = gates if isinstance(gates, bytes) else json.dumps(gates).encode()
    if consistency is not None:
        g[base + "consistency.csv"] = consistency
    return base


def test_a_failed_launch_of_a_batch_names_its_scenario_driver_and_cause_and_opens_its_run():
    # "launch 2 failed" alone cannot be traced
    rid = "01m60mxzc0026mjjf710yx1cxk"
    runs = [
        {"n": 1, "label": "own-a", "driver": "alpamayo1_5", "status": "OK", "run_id": "01m60mxzc0026mjjf710yx1cxa"},
        {"n": 2, "scenario": "nv-ped", "driver": "alpamayo1_5", "status": "FAIL", "run_id": rid, "cause_line": "rc=1"},
    ]
    b = ui._failed_launches(runs)
    assert b["status"] == {"kind": "failed", "word": "1 of 2 failed"}
    (it,) = b["items"]
    # the driver in words (driver_say)
    assert (it["name"], it["cells"]) == ("Launch 2", ["nv-ped", "Alpamayo (1.5)", "rc=1"])
    assert it["runs"] == [{"b": "gpu", "dir": "alpasim", "run_id": rid, "label": "Open the run of nv-ped"}]
    assert ui._failed_launches(runs[:1]) is None and ui._failed_launches("x") is None
    # a driver on an AlpaGym run's weights is said from AlpaGym, with the run's cut ID
    gym = {**runs[1], "driver": f"alpamayo1_5@alpagym:{ulid_run(95)}"}
    assert ui._failed_launches([gym])["items"][0]["cells"][1] == f"Alpamayo (1.5) from AlpaGym {ulid_run(95)[:10]}…"


def test_a_library_batch_shows_each_scenario_with_its_scene_rollouts_and_source_clip(fake):
    # the source clip: the NCore window's start plus start_us (a string in run.json), or the launch's own start; a
    # time that no clip holds names the drive alone
    L = ui_results.layout
    ts, nr, nc, sims = ulid_run(301), ulid_run(302), ulid_run(303), [ulid_run(304), ulid_run(305)]
    base = batch_run(fake, ts, library_gates())
    gpu, lake = fake.s3["gpu"].objects, fake.s3["lake"].objects
    doc = json.loads(gpu[base + "run.json"])
    doc["scenarios"] = [
        {"key": "urban@3/left-turn", "odd": ["weather=rain"], "scene": f"nurec:{nr}", "start_us": "2000000"},
        {"key": "urban@3/ped-crossing", "odd": [], "requirements": ["REQ-9"], "scene": "clipgt-b"},
    ]
    doc["results"] = [
        {"scenario": f"urban@3/{s}", "driver": "vavam", "runs": [r]}
        for s, r in zip(("left-turn", "ped-crossing"), sims)
    ]
    gpu[base + "run.json"] = json.dumps(doc).encode()
    seq = f"s3://gpu-bucket/ncore/source=own/drive_id=drv1/run_id={nc}/sequence/"
    gpu[run_key("nurec", nr, "run.json")] = json.dumps(
        {"run_id": nr, "inputs": [{"name": "dataset", "uri": seq}]}
    ).encode()
    fake.s3["restricted"].objects[run_key("ncore", nc, "run.json")] = json.dumps(
        {"run_id": nc, "params": {"drive": "drv1", "source": "own", "start_s": "30", "duration_s": "20"}}
    ).encode()
    clip = L.clip_file("own", "drv1", 8, "front")
    lake[L.clips_index_key("own", "drv1")] = json.dumps(
        {"cameras": ["front"], "clips": [{"clip": 8, "cameras": ["front"]}]}
    ).encode()
    lake[clip] = b"v"
    ok = {"text_guardrail": {"verdict": "pass"}}
    lake[L.clip_file("own", "drv1", 8, "front", "captions.json")] = json.dumps(
        {"schema_version": L.CAPTION_SCHEMA, "clips": [{"name": "front.mp4", "caption": "A wet street.", **ok}]}
    ).encode()
    lake[L.clip_file("own", "drv1", 8, "front", "tags.json")] = json.dumps(
        {"clips": {"front.mp4": {"tags": {"tag_weather": "rain"}, **ok}}}
    ).encode()
    left, ped = ui.App(fake).run("alpasim-batch", ts)["results"]["scenarios"]
    assert (left["id"], left["scene"], left["odd_say"]) == ("left-turn", {"run": nr}, ["Weather: rain"])
    # 30 s + 2 s: clip 8 of the 4 s windows
    src = left["source"]
    assert (src["drive"], src["at_s"], src["clip"], src["key"], src["caption"]) == (
        "drv1",
        32.0,
        8,
        clip,
        "A wet street.",
    )
    assert "rain" in src["tags"]
    # the scene's whole window (30-50 s) and the 4 s clips that it covers
    assert src["scene"] == {"start_s": 30.0, "end_s": 50.0, "first": 7, "last": 12}
    assert left["launches"] == [
        {"run_id": sims[0], "driver": "vavam", "videos": run_key("alpasim", sims[0], "videos/")}
    ]
    # its requirements come from run.json and gates.json
    assert ped["verdict"]["kind"] == "negative" and ped["scene"] == {"key": "clipgt-b"} and "source" not in ped
    assert {"metric": "Collision at fault", "status": "Did not pass", "advisory": False} in [
        {"metric": c["metric"], "status": c["status"]["word"], "advisory": c["advisory"]} for c in ped["checks"]
    ]
    assert ped["requirements"][0] == "REQ-9" and {"REQ-1", "REQ-2"} <= set(ped["requirements"])
    # the launch started 6 s into the scene: clip 9, whose caption the text check blocked
    gpu[run_key("alpasim", sims[0], "run.json")] = json.dumps({"params": {"start_offset_us": "6000000"}}).encode()
    lake[L.clips_index_key("own", "drv1")] = json.dumps(
        {"cameras": ["front"], "clips": [{"clip": 9, "cameras": ["front"]}]}
    ).encode()
    lake[L.clip_file("own", "drv1", 9, "front")] = b"v"
    lake[L.clip_file("own", "drv1", 9, "front", "captions.json")] = json.dumps(
        {
            "schema_version": L.CAPTION_SCHEMA,
            "clips": [{"name": "front.mp4", "caption": "x", "text_guardrail": {"verdict": L.TEXT_VERDICTS[1]}}],
        }
    ).encode()
    src = ui.App(fake).run("alpasim-batch", ts)["results"]["scenarios"][0]["source"]
    assert (src["at_s"], src["clip"], src["held"]) == (36.0, 9, "blocked") and "caption" not in src
    lake[L.clips_index_key("own", "drv1")] = json.dumps(
        {"cameras": ["front"], "clips": [{"clip": 0, "cameras": ["front"]}]}
    ).encode()
    left = ui.App(fake).run("alpasim-batch", ts)["results"]["scenarios"][0]
    assert left["source"] == {"drive": "drv1", "at_s": 36.0, "scene": src["scene"]}
    # a launch that did not end OK (runs.json) has no videos
    gpu[base + "runs.json"] = json.dumps(
        [
            {"n": 1, "scenario": "left-turn", "driver": "vavam", "status": "OK", "run_id": sims[0]},
            {"n": 2, "scenario": "ped-crossing", "driver": "vavam", "status": "FAIL", "run_id": sims[1]},
        ]
    ).encode()
    gpu[base + "run.json"] = json.dumps({**doc, "parents": [{"stage": "alpasim", "run_id": r} for r in sims]}).encode()
    page = ui.App(fake).run("alpasim-batch", ts)
    left, ped = page["results"]["scenarios"]
    assert (
        ped["launches"] == [{"run_id": sims[1], "driver": "vavam", "failed": True}] and "videos" in left["launches"][0]
    )
    marks = {x["run"]["id"]: x.get("state") for x in page["io"]["input"] if x.get("run")}
    assert marks[sims[1]] == {"kind": "failed", "word": "Failed"} and marks[sims[0]] is None


def test_batch_results_put_the_gate_verdict_next_to_the_launch_status(server, fake):
    gates = library_gates()
    gates["checks"][1]["reason"] = f"see HF_TOKEN={HF}"  # redacted like any reason
    ts = R_BATCH
    base = batch_run(
        fake,
        ts,
        gates,
        consistency_csv(
            [
                {
                    "scenario": "replay-a",
                    "driver": "alpamayo1_5",
                    "horizon_s": 2.0,
                    "n_nurec": 4,
                    "n_real": 4,
                    "ade_nurec": 1.25,
                    "ade_real": 0.75,
                    "gap": 0.5,
                    "noise": 0.2,
                    "resolved": True,
                    "status": "OK",
                    "reason": "",
                }
            ]
        ),
    )
    app = ui.App(fake)
    run = app.run("alpasim-batch", ts)
    assert run["info"]["status"] == "SUCCEEDED"  # run.json records the launch outcome only
    res = run["results"]
    assert res["status"] == {"kind": "negative", "word": "Gates did not pass"} and res["verdict"] is True
    facts = facts_of(res)
    # the provenance block closed, then Next's plan (a placeholder when no library file is recorded)
    prov, rerun = res["blocks"][-2:]
    assert rerun["place"] == "next" and rerun["title"] == "Run the missing launches again"
    assert rerun["commands"] == [
        f"{CLI} launch alpasim-batch '<library>.yaml' --reuse alpasim-batch/{ts} --region us-east-2"
    ]
    assert rerun["notes"][-1] == "Put the path of the library file that the batch ran in place of <library>.yaml"
    # a recorded library file is its name only (alpasim_batch.py args.batch.name)
    ctx = {"prefix": base, "doc": {"params": {"batch_file": "urban.yaml"}}}
    named = ui._rerun_block([{"reason": "1 of 1 launch(es) missing"}], ctx)
    assert named["commands"] == [f"{CLI} launch alpasim-batch urban.yaml --reuse alpasim-batch/{ts}"]
    assert named["notes"][-1].startswith("urban.yaml is the name of the library file that the batch ran: run the")
    # pai pipeline library records the batch folder's copy (batch.yaml), not the operator's file: the placeholder
    g = fake.s3["gpu"].objects
    doc = json.loads(g[base + "run.json"])
    for name, want in (("urban.yaml", "urban.yaml"), ("batch.yaml", "'<library>.yaml'")):
        g[base + "run.json"] = json.dumps({**doc, "params": {**doc["params"], "batch_file": name}}).encode()
        (cmd,) = ui.App(fake).run("alpasim-batch", ts)["results"]["blocks"][-1]["commands"]
        assert cmd == f"{CLI} launch alpasim-batch {want} --reuse alpasim-batch/{ts} --region us-east-2", name
    assert [b["title"] for b in res["blocks"][:2]] == ["Required checks", "Requirements"]
    assert prov["title"].startswith("Library and provenance") and not prov.get("open") and "Split" not in facts
    facts = {**facts, **facts_of(prov)}
    assert facts["Library"] == "urban@3" and facts["Library sha256"] == "abababababab…" and "Ran as sha256" not in facts
    assert facts["Driver"] == "VaVAM"  # one driver: a fact, not a column
    assert facts["Split"].startswith("None: leakage") and "Required checks" not in facts  # the block's head
    assert facts["Requirements"] == "0 of 3 pass"
    assert facts["Scenarios without other road users"] == "0 of 3"  # every rollout had one (NO_ACTORS: none)
    assert facts["Warm-up on the logged path"] == "1.7 s"  # wizard-config.yaml force_gt_duration_us of the groups
    # no launch record names its scene's sha256, and no scenario pins one
    assert (
        facts["Scene set sha256"].startswith("Not known")
        and facts["Scenarios without a sha256"] == "left-turn, ped-crossing, night-merge"
    )
    required, reqs, advisory, cons, odd, evidence, _, _ = res["blocks"]
    assert reqs["columns"] == ["Requirement", "Checks", "Scenarios"]
    assert [(i["name"], i["status"]["word"], i["cells"]) for i in reqs["items"]] == [
        ("REQ-1", "Did not pass", ["2", "left-turn, ped-crossing"]),
        ("REQ-2", "Did not pass", ["2", "ped-crossing"]),
        ("REQ-3", "Did not pass", ["1", "night-merge"]),
    ]
    # an NVIDIA scene has its map; night-merge did not run
    assert [(i["name"], i["cells"]) for i in evidence["items"]] == [
        ("left-turn", ["map, other road users, NVIDIA scene"]),
        ("ped-crossing", ["map, other road users, NVIDIA scene"]),
        ("night-merge", ["map, road users not recorded, NVIDIA scene"]),
    ]
    assert ui.evidence_words(
        {
            "map": False,
            "actors": False,
            "ground": "added",
            "cameras": "camera_a=640x480",
            "replay_offroad": True,
            "source": "nurec",
        }
    ) == (
        "no map, no other road user, flat ground added, 1 camera at the scene's size, the logged drive leaves the road "
        "in the replay, NuRec scene"
    )
    assert required["status"] == {"kind": "negative", "word": "2 of 4 did not pass, 1 not checked"}
    assert required["title"] == "Required checks" and required["columns"] == [
        "Scenario",
        "Metric",
        "Limit",
        "Value",
        "Evaluated",
    ]
    # failures, then other checks that did not pass, then passes, each in the file's order
    assert [(i["name"], i["status"]["word"]) for i in required["items"]] == [
        ("ped-crossing", "Did not pass"),
        # an upper 95 % bound that fails with no event
        ("ped-crossing", "Too few scenarios"),
        ("night-merge", "Error"),
        ("left-turn", "Pass"),
    ]
    col, up, err, ok = required["items"]
    # an event metric's mean is the count of rollouts with the event
    assert col["cells"][1:] == ["mean, max 0", "2 of 2 rollouts (100 %)", "2 of 2 rollouts"]
    assert col["cells"][0]["text"] == "Collision at fault" and col["cells"][0]["title"].startswith(
        "collision_at_fault: "
    )
    assert col["note"] == "see HF_TOKEN=…(redacted)"
    assert (
        err["note"] == "Its launch is missing: Next has the command to run it again"
        and err["status"]["kind"] == "caution"
    )
    # the value is the bound beside the count of events seen, not a rate that reads as 95 % off-road
    assert up["cells"][1:] == [
        "upper 95 %, max 0.5",
        "0 of 1 with an event (upper 95 % 0.95)",
        "1 scenario, 0 with an event",
    ]
    assert up["status"]["kind"] == "negative"
    assert up["cells"][0]["text"] == "Off road"
    assert up["note"] == "Needs more scenarios to bound the rate under 0.5"
    # the library's note on event metrics is in the block's ⓘ
    assert "note" not in ok and not required.get("notes") and required["about"] == [ui.EVENT_SAY]
    gates["checks"][1].pop("reason")  # without a reason, a failing check links the launches whose videos to review
    bare = ui._check_item(gates["checks"][1], False)
    # the run ID once, named by its scenario and rollouts
    assert "note" not in bare and [(r["run_id"], r["label"]) for r in bare["runs"]] == [
        (ulid_run(72), f"Videos of {bare['name']} (2 rollouts)")
    ]
    # several drivers: a Driver column, each in words
    assert ui._check_item(gates["checks"][1], True)["cells"][0] == "VaVAM"
    # run states in the reason read in lower case, as the page writes them
    failed = ui._check_item(
        {**gates["checks"][1], "reason": "launch 2 FAILED; launch 3: DROPPED 2 of 2 rollouts"}, False
    )
    assert failed["note"] == "launch 2 failed; launch 3: dropped 2 of 2 rollouts"
    again = ui._check_item({**gates["checks"][1], "reason": "launch 2 FAILED"}, False, True)
    assert again["note"] == "launch 2 failed: Next has the command to run it again"
    # the event note's duration_frac_20s and truncated rollouts show when they matter
    short = {**gates["checks"][1], "truncated": 1, "duration_frac_20s": 0.85}
    assert ui._check_item(short, False)["cells"][-1] == "2 of 2 rollouts, 1 cut at 4 m, 85 % of 20 s"
    assert advisory["title"] == "Advisory and not-evaluated checks"
    assert {i["status"]["word"] for i in advisory["items"]} == {"Pass", "Error", "Not evaluated"}
    assert cons["title"].startswith("Log-to-sim consistency") and cons["items"][0]["cells"] == [
        "Alpamayo (1.5)",
        "2 s",
        "1.25",
        "0.75",
        "0.5",
        "0.2",
        "Yes",
    ]
    assert cons["items"][0]["status"] == {"kind": "ok", "word": "OK"} and "note" not in cons["items"][0]
    assert " ".join(cons["about"]) == AL.CONSISTENCY_NOTE and all(len(n) <= 400 for n in cons["about"])
    # as the 0 rows of report.html's ODD coverage; the field's key is in the row's title
    assert odd["title"] == "ODD values without a scenario" and odd["columns"] == ["ODD field", "Values"]
    gaps = dict((i["name_title"], i["cells"][0]) for i in odd["items"])
    assert gaps["weather"] == "clear, overcast, snow, fog, haze" and "rain" not in gaps["weather"]
    names = {i["name_title"]: i["name"] for i in odd["items"]}
    # as the scenario cards say it (odd_say)
    assert (names["time_of_day"], names["ego_maneuver"]) == ("Time of day", "Manoeuvre (v1)")
    assert "_" not in "".join(i["name"] + i["cells"][0] for i in odd["items"])
    assert set(gaps) == {c["key"] for c in gates["coverage"] if not c["scenarios"]} and res["notes"] == []
    assert res["sources"] == [base + "gates.json", base + "consistency.csv"] and HF not in json.dumps(res)
    # one gates.json read, kept in memory; subject is the library, driver the one driver of its checks
    rows = {r["run_id"]: r for r in app.runs("alpasim-batch")}
    assert rows[ts]["result"] == {
        "kind": "negative",
        "word": "Gates did not pass",
        # the metric that failed on one scenario and is not checked on another is named once, under failed
        "text": "urban@3: 2 of 4 required checks did not pass (Collision at fault, Off road), 1 not checked",
        "subject": "urban@3",
        "driver": "vavam",
    }
    reads = sum(1 for s, n in fake.calls if n == "get_object")
    app.runs("alpasim-batch")
    assert sum(1 for s, n in fake.calls if n == "get_object") == reads
    r, body = request(server, "GET", f"/api/run?b=gpu&dir=alpasim-batch&id={ts}")
    assert r.status == 200 and r.getheader("Cache-Control") == "no-store" and ACCOUNT not in body.decode()


def test_batch_gates_say_pass_no_evidence_and_unknown_words_as_they_are(fake):
    gates = library_gates(passing=True)
    gates["library"]["ran_sha256"] = "cd" * 32
    gates["split"] = {"file": "split.csv", "sha256": "12" * 32, "set": "validation", "seal": "3a" * 32}
    batch_run(fake, ulid_run(39), gates)
    res = ui.App(fake).run("alpasim-batch", ulid_run(39))["results"]
    assert res["status"] == {"kind": "ok", "word": "Gates passed"}
    facts = {**facts_of(res), **facts_of(res["blocks"][-1])}  # with the closed provenance block
    assert facts["Ran as sha256"] == "cdcdcdcdcdcd…" and facts["Split"] == "split.csv, validation set"
    assert facts["Split seal"] == "3a3a3a3a3a3a…"
    # a relative gate's verdict decides the head as it decides the exit code: a PASS does not hide a NO-GO (exit 3)
    gates["baseline"] = {"run_id": ulid_run(36), "verdict": "NO-GO", "gate": "gate.json"}
    batch_run(fake, ulid_run(33), gates)
    nogo = ui.App(fake).run("alpasim-batch", ulid_run(33))["results"]
    assert nogo["status"] == {"kind": "negative", "word": "No-go against baseline"}
    base = next(f for f in nogo["facts"] if f[0] == "Against baseline")
    assert base[1:] == [
        f"NO-GO against alpasim-batch/{ulid_run(36)}",
        {"b": "gpu", "dir": "alpasim-batch", "run_id": ulid_run(36)},
    ]
    # a baseline ID cut short gets no link
    batch_run(fake, ulid_run(97), {**gates, "baseline": {**gates["baseline"], "run_id": ulid_run(36)[:12]}})
    cut = ui.App(fake).run("alpasim-batch", ulid_run(97))["results"]
    assert next(f for f in cut["facts"] if f[0] == "Against baseline")[1:] == [
        "NO-GO against a batch whose ID does not read"
    ]
    assert ui.line_alpasim_batch(gates) == {
        "kind": "negative",
        "word": "No-go against baseline",
        "text": "urban@3",
        "subject": "urban@3",
        "driver": "vavam",
    }
    # a batch of two drivers names none
    two = {**gates, "checks": [*gates["checks"], {**gates["checks"][0], "driver": "alpamayo1_5"}]}
    assert "driver" not in ui.line_alpasim_batch(two)
    # also when a gate names one driver: its groups say what the batch ran
    ran = {**gates, "groups": [{"scenario": "s1", "driver": "vavam"}, {"scenario": "s1", "driver": "alpamayo1_5"}]}
    assert "driver" not in ui.line_alpasim_batch(ran)
    # the Driver fact of AlpaGym weights links that run; the Driver column has the run's cut ID
    gym = ulid_run(96)
    label = f"alpamayo1_5@alpagym:{gym}"
    one = {**gates, "checks": [{**c, "driver": label} for c in gates["checks"]]}
    batch_run(fake, ulid_run(94), one)
    head = ui.App(fake).run("alpasim-batch", ulid_run(94))["results"]
    assert next(f for f in head["facts"] if f[0] == "Driver") == [
        "Driver",
        f"Alpamayo (1.5) from alpagym/{gym}",
        {"b": "gpu", "dir": "alpagym", "run_id": gym},
    ]
    both = {**one, "checks": [*one["checks"], {**gates["checks"][0], "driver": "vavam"}]}
    batch_run(fake, ulid_run(93), both)
    cells = [
        c
        for b in ui.App(fake).run("alpasim-batch", ulid_run(93))["results"]["blocks"]
        for i in b.get("items") or []
        for c in i.get("cells") or []
        if isinstance(c, str)
    ]
    trained = f"Alpamayo (1.5) from AlpaGym {gym[:10]}…"
    assert {trained, "VaVAM"} <= set(cells) and label not in cells and "vavam" not in cells
    # two training rounds of one driver config: their Driver cells read apart
    gym2 = ulid_run(92, hours=-30)
    two_gym = {**one, "checks": [*one["checks"], {**gates["checks"][0], "driver": f"alpamayo1_5@alpagym:{gym2}"}]}
    batch_run(fake, ulid_run(91), two_gym)
    cells = {
        c
        for b in ui.App(fake).run("alpasim-batch", ulid_run(91))["results"]["blocks"]
        for i in b.get("items") or []
        for c in i.get("cells") or []
        if isinstance(c, str) and c.startswith("Alpamayo")
    }
    assert cells == {trained, f"Alpamayo (1.5) from AlpaGym {gym2[:10]}…"}
    policy_only = {
        **gates,
        "status": "NO_EVIDENCE",
        "checks": [],
        "requirements": [],
        "baseline": {**gates["baseline"], "verdict": "GO"},
    }
    assert ui.line_alpasim_batch(policy_only)["word"] == "Gates passed"
    assert ui.line_alpasim_batch({**policy_only, "baseline": {"verdict": "INCONCLUSIVE"}})["kind"] == "caution"
    assert set(ui.REL_VERDICT) == set(AL.P.VERDICTS)
    gates.pop("baseline")
    # an unknown status word shows as itself, never as a pass
    gates["status"] = "MAYBE"
    gates["checks"][0]["status"] = "SORT_OF"
    batch_run(fake, ulid_run(38), gates)
    odd = ui.App(fake).run("alpasim-batch", ulid_run(38))["results"]
    assert odd["status"] == {"kind": "unknown", "word": "MAYBE"}
    assert odd["blocks"][0]["items"][0]["status"] == {"kind": "unknown", "word": "SORT_OF"}
    assert ui.line_alpasim_batch(gates) == {
        "kind": "unknown",
        "word": "MAYBE",
        "text": "urban@3",
        "subject": "urban@3",
        "driver": "vavam",
    }
    assert ui.gate_lamp(None) == {"kind": "unknown", "word": "?"}
    # a consistency-only library has no required check: no gate evidence
    batch_run(fake, ulid_run(37), {**gates, "status": "NO_EVIDENCE", "checks": [], "requirements": []})
    none_ = ui.App(fake).run("alpasim-batch", ulid_run(37))["results"]
    assert none_["status"] == {"kind": "caution", "word": "No gate evidence"}
    assert facts_of(none_)["Required checks"] == "None"
    # a training batch has no gates and no verdict by design: no caution; Next has the plan of flywheel mine
    split = {"file": "split.csv", "sha256": "a" * 64, "set": "train", "seal": "b" * 64}
    train = {**gates, "status": "NO_EVIDENCE", "checks": [], "requirements": [], "split": split}
    train["rollouts"] = {"expected": 40, "seen": 38, "dropped": 2}
    batch_run(fake, ulid_run(32), train)
    tr = ui.App(fake).run("alpasim-batch", ulid_run(32))["results"]
    assert tr["status"] == {"kind": "idle", "word": "Training batch"} and not tr.get("verdict")
    assert facts_of(tr)["Required checks"] == ui.TRAIN_SAY and facts_of(tr)["Rollouts"] == "38 of 40, 2 dropped"
    mine = [x for x in tr["blocks"] if x.get("place") == "next"]
    assert f"flywheel mine alpasim-batch/{ulid_run(32)}" in mine[0]["commands"][0]
    assert ui.line_alpasim_batch(train)["text"] == "urban@3: 38 of 40 rollouts, 2 dropped"
    # a batch without a library writes no gates.json
    batch_run(fake, ulid_run(36))
    assert ui.App(fake).run("alpasim-batch", ulid_run(36))["results"] is None
    batch_run(fake, ulid_run(35), b"{", consistency=b"\xff\xfe")
    bad = ui.App(fake).run("alpasim-batch", ulid_run(35))["results"]
    assert bad["status"]["word"] == "Not readable" and bad["blocks"][0]["status"]["word"] == "Not readable"
    rows = {r["run_id"]: r for r in ui.App(fake).runs("alpasim-batch")}
    assert "result" not in rows[ulid_run(36)] and "result" not in rows[ulid_run(35)]
    batch_run(fake, ulid_run(34), library_gates(traffic="catk"))
    assert ui.App(fake).run("alpasim-batch", ulid_run(34))["results"]["warnings"] == [AL.CATK_WARNING]


def test_a_mined_training_batch_links_its_failure_set(fake, tmp_path):
    # Next lists the failure set in place of the plan to mine it
    fw = flywheel_records(fake, tmp_path)  # a failure set of fw["batch"]: 2 scenes, 1 held out, its review not complete
    split = {"file": "split.csv", "sha256": "a" * 64, "set": "train", "seal": "b" * 64}
    train = {**library_gates(), "status": "NO_EVIDENCE", "checks": [], "requirements": [], "split": split}

    def nxt(rid):
        return [x for x in ui.App(fake).run("alpasim-batch", rid)["results"]["blocks"] if x.get("place") == "next"]

    batch_run(fake, fw["batch"], train)
    (blk,) = nxt(fw["batch"])
    assert blk["title"] == "Review its failures" and "commands" not in blk
    (row,) = blk["items"]
    assert row["link"] == {"b": "gpu", "dir": "flywheel-mine", "run_id": fw["mine"]}
    # "did not pass", not "failed": the scenes' jobs completed
    assert row["cells"] == ["2 scenes did not pass, 1 held out", {"kind": "info", "word": "Review not complete"}]
    # another training batch has no failure set yet: the plan stays
    batch_run(fake, ulid_run(33), train)
    assert [x["title"] for x in nxt(ulid_run(33))] == [ui.MINE_TITLE]


def test_an_agreement_run_leads_with_its_verdict_and_gives_the_owner_s_plan_to_copy(fake, monkeypatch):
    # agreement.json of judge_check.evaluate on made-up labels: the families open, the other measures closed
    from test_flywheel_judge_check import CRIT, JC, _doc_rows, _judge

    from pipeline_cli.lib import rollout_judge as lib_rj

    doc, rows = _doc_rows()
    sample, key, gpu = f"{JC.SAMPLE}/{ulid_run(41)}", "c" * 64, fake.s3["gpu"].objects

    def report(got, **extra):
        judge = {"run": f"rollout-judge/{ulid_run(43)}", "model": "made-up/judge", "revision": "d" * 40}
        return {
            "v": 1,
            "sample": {"run": sample, "sha256": "a" * 64, "source": f"alpasim-batch/{ulid_run(42)}"},
            "labels": {"ref": f"verifier-labels/judge@v001#sha256:{'b' * 64}", "dataset": "judge", "version": "v001"},
            "judge": {**judge, "contract": "e" * 64, "version_key": key},
            "repeat": None,
            "criteria": {"file": "judge-criteria.yaml", "sha256": "f" * 64, "criteria": CRIT},
            "holdout": {"sha256": "1" * 64, "runs": [], "contracts": 1},
            **got,
            **extra,
        }

    def page(rid, rep):
        gpu[run_key(JC.AGREEMENT, rid, "run.json")] = run_json(JC.AGREEMENT, rid)
        gpu[run_key(JC.AGREEMENT, rid, JC.AGREEMENT_FILE)] = json.dumps(rep).encode()
        return ui.App(fake).run(JC.AGREEMENT, rid)

    rid = ulid_run(40)
    passed = report(JC.evaluate(doc, rows, _judge(rows), CRIT))
    out = page(rid, passed)
    res = out["results"]
    # a PASS has no headline: on an ok lamp the page reads one as a caveat
    assert res["status"] == {"kind": "ok", "word": "Agrees with your labels"} and "headline" not in res
    assert facts_of(res)["Covers"] == "qwen-vl" and res["panel"]["title"] == "Agreement facts"
    assert out["confidential"] is True  # the sample does not read: fail closed
    first = res["items"][0]
    assert (first["name"], first["note"], first["status"]["word"]) == (
        "Catches your fails",
        "Where the scorers said fail",
        "Meets",
    )
    assert first["cells"][1:] == ["40 of 40", "Lower bound ≥ 60%, n ≥ 10"] and first["cells"][0].startswith("100% [")
    assert res["items"][-1]["cells"][2] == "≤ 20%, n ≥ 50"  # inconclusive: at most its limit
    blocks = {b["title"]: b for b in res["blocks"]}
    assert [b["title"] for b in res["blocks"] if b.get("open")] == ["Policy families"]
    assert blocks["Policy families"]["items"][0]["status"] == {"kind": "ok", "word": "Covered"}
    assert {"Failure modes", "Against the scorers", "Weighted to the batch", "Provenance"} <= set(blocks)
    # the majority guess is one mode for every fail: it compares with the rate over all modes, not with one mode's
    assert blocks["Failure modes"]["notes"][0].startswith("Over all modes the judge names your mode for 50 of 50 fails")
    assert facts_of(blocks["Provenance"])["Repeat run"] == "None: no flip rate"
    assert blocks["Approve this judge version"]["place"] == "next"
    assert blocks["Approve this judge version"]["commands"] == [
        f"{CLI} flywheel registry approve rollout-judge --evidence {JC.AGREEMENT}/{rid} {key}"
    ]
    # the run list's line is the verdict word, never a value
    assert ui.line_flywheel_agreement(passed) == {
        "kind": "ok",
        "word": "Agrees with your labels",
        "text": f"rollout-judge {key[:12]}",
    }
    # a version key that is not one gives <version>, never the file's text
    odd = page(ulid_run(49), {**passed, "judge": {**passed["judge"], "version_key": "x; y"}})["results"]
    (nxt,) = [b for b in odd["blocks"] if b.get("place") == "next"]
    assert nxt["commands"][0].endswith(f"--evidence {JC.AGREEMENT}/{ulid_run(49)} '<version>'")
    # operator data: no tag, unless a review's labels are of NVIDIA scenes; also before run.json is written (save_run
    # writes agreement.json first)
    monkeypatch.setattr(lib_rj, "_sample", lambda _reader, ref: (ref, {}))
    monkeypatch.setattr(lib_rj, "sample_confidential", lambda _reader, _doc: False)
    assert page(ulid_run(44), passed)["confidential"] is False
    rvid = ulid_run(47)
    gpu[run_key("flywheel-review", rvid, "review.json")] = json.dumps(
        {"v": 1, "labels": [{"key": "clipgt-a"}]}
    ).encode()
    review = JC.review_agreement(f"flywheel-review/{rvid}", {}, {}, CRIT)
    out = page(ulid_run(48), {**passed, "review": review})
    assert out["confidential"] is True
    del gpu[run_key(JC.AGREEMENT, ulid_run(48), "run.json")]
    assert ui.App(fake).run_confidential("gpu", JC.AGREEMENT, ulid_run(48), None) is True
    assert ui.App(fake).run_confidential("gpu", JC.AGREEMENT, ulid_run(99), None) is True  # no report: fail closed
    # the review's labels read: on operator scenes no tag, so the True above is the scene rule, not a failed read
    monkeypatch.setattr(lib_rj.lib_bench, "_own_scenes", lambda _reader, d: d == {"scenarios": [{"scene": "clipgt-a"}]})
    assert page(ulid_run(52), {**passed, "review": review})["confidential"] is False

    # too few labels: Next saves more labels of the sample
    few = page(ulid_run(45), report(JC.evaluate(doc, rows, _judge(rows), {**CRIT, "min_items": 200})))["results"]
    assert few["status"] == {"kind": "caution", "word": "Too few labels"}
    assert few["headline"] == "Too few rollouts with a pass or fail label (min 200)"
    assert few["headline"] not in few.get("warnings", [])
    assert [b["commands"] for b in few["blocks"] if b.get("place") == "next"] == [
        [f"{CLI} flywheel judge labels --labels FILE {sample}"]
    ]
    # too few repeated answers for the flip rate: a second judge run, not labels
    flip = {**CRIT, "flip_rate": 0.1, "min_repeat": 5}
    flipped = report(JC.evaluate(doc, rows, _judge(rows), flip), criteria={"file": "c.yaml", "criteria": flip})
    rep = page(ulid_run(50), flipped)["results"]
    assert rep["status"] == {"kind": "caution", "word": "Too few repeated answers"}
    assert ui.line_flywheel_agreement(flipped)["word"] == "Too few repeated answers"
    assert rep["headline"] == "The flip rate needs a second judge run of the same version"  # not the lamp again
    (nxt,) = [b for b in rep["blocks"] if b.get("place") == "next"]
    assert nxt["title"] == "Judge the sample again" and "commands" not in nxt and "--repeat-run" in nxt["notes"][0]
    prov = {b["title"]: b for b in rep["blocks"]}["Provenance"]
    assert facts_of(prov)["Repeat run"] == "None: the flip rate has no repeated answers"
    # a judge that passes every fail misses the fail recall's limit
    wrong = {r["id"] for r in rows if r["human"]["outcome"] == "fail"}
    rep = report(JC.evaluate(doc, rows, _judge(rows, wrong), CRIT), holdout={"sha256": "1" * 64, "contracts": 3})
    bad = page(ulid_run(46), rep)["results"]
    assert bad["status"]["kind"] == "negative" and bad["items"][0]["status"] == {
        "kind": "negative",
        "word": "Below limit",
    }
    assert bad["headline"] == "2 checks miss their limit, 1 family below limit"
    one = {**rep, "checks": [{**x, "state": "PASS"} if i == 2 else x for i, x in enumerate(rep["checks"])]}
    assert page(ulid_run(51), one)["results"]["headline"].startswith("1 check misses its limit,")
    assert not [b for b in bad["blocks"] if b.get("place") == "next"]
    assert any(w.startswith("3 judge contracts were scored on this holdout") for w in bad["warnings"])
    # a review's labels: their own block, out of the verdict
    (blk,) = [b for b in out["results"]["blocks"] if b["title"] == "Review labels"]
    assert blk["status"] == {"kind": "idle", "word": "Out of the verdict"} and blk["lead"][0].startswith("Not blind")


def test_a_failed_batch_without_gate_rows_says_so_and_has_no_empty_block(fake):
    # an empty Required checks block would open on nothing
    batch_run(fake, ulid_run(31), {"status": "FAIL"})
    res = ui.App(fake).run("alpasim-batch", ulid_run(31))["results"]
    assert res["status"] == {"kind": "negative", "word": "Gates did not pass"}
    assert facts_of(res)["Required checks"] == "The library's gates record FAIL with no gate rows"
    assert "Required checks" not in [b["title"] for b in res.get("blocks") or []]
    batch_run(fake, ulid_run(32), library_gates())
    required = ui.App(fake).run("alpasim-batch", ulid_run(32))["results"]["blocks"][0]
    assert required["title"] == "Required checks" and required["items"][0]["status"]["word"] == "Did not pass"


def test_a_batch_whose_required_checks_only_went_unchecked_is_not_decided_never_gates_failed():
    # a launch that failed leaves its required checks in error: no check failed, so no regression of the driver
    g = {
        "status": "FAIL",
        "checks": [
            {"mark": "required", "status": "PASS"},
            {"mark": "required", "status": "ERROR"},
            {"mark": "advisory", "status": "FAIL"},
        ],
    }
    assert ui.batch_lamp(g) == {"kind": "caution", "word": "Not decided: 1 of 2 required checks not checked"}
    # a requirement without a required check (NO_EVIDENCE): not decided, never 0 of 2
    g["checks"][1]["status"] = "PASS"
    g["requirements"] = [{"id": "no_collision", "status": "PASS"}, {"id": "stays_in_lane", "status": "NO_EVIDENCE"}]
    assert ui.batch_lamp(g) == {
        "kind": "caution",
        "word": "Not decided: requirement stays_in_lane has no required check",
    }
    g["checks"][1]["status"] = "FAIL"
    assert ui.batch_lamp(g) == {"kind": "negative", "word": "Gates did not pass"}


def test_validation_s_closed_loop_says_what_its_library_found_in_counts(fake):
    # home's row and the stage head never say the bare verdict twice
    gpu, lib = fake.s3["gpu"].objects, ru("lib01", 0)
    gpu[run_key("alpasim-batch", lib, "run.json")] = run_json("alpasim-batch", lib, started="2026-10-30T07:30:00Z")
    gpu[run_key("alpasim-batch", lib, "gates.json")] = json.dumps(library_gates()).encode()
    (v,) = [s for s in ui.App(fake).pipeline()["steps"] if s["id"] == "validation"]
    assert (v["state"], v["word"], v["latest"]["id"]) == ("negative", "Gates did not pass", lib)
    assert (
        v["latest"]["result"]["text"]
        == "urban@3: 2 of 4 required checks did not pass (Collision at fault, Off road), 1 not checked"
    )
    gpu[run_key("alpasim-batch", lib, "gates.json")] = json.dumps({"status": "FAIL"}).encode()
    (v,) = [s for s in ui.App(fake).pipeline()["steps"] if s["id"] == "validation"]
    assert v["latest"]["result"] == {
        "kind": "negative",
        "word": "Gates did not pass",
        "text": "The library's gates record FAIL with no gate rows",
    }
    # a library that passes names the library only
    assert ui.line_alpasim_batch(library_gates(passing=True))["text"] == "urban@3"
    # a failing advisory check goes with the verdict: an at-fault collision must not sit only in the Advisory table
    adv = library_gates(passing=True)
    adv["checks"].append(
        {"metric": "collision_at_fault", "mark": "advisory", "status": "FAIL", "scenario": "left-turn"}
    )
    line = ui.line_alpasim_batch(adv)
    assert (line["kind"], line["text"]) == (
        "caution",
        "urban@3 · Collision at fault on left-turn",
    )
    assert ui.read_alpasim_batch({"gates.json": adv}, {})["warnings"][0] == (
        "Advisory checks that did not pass: Collision at fault on left-turn"
    )
    # the at-fault collision, the worst case, leads
    assert ui.read_alpasim_batch({"gates.json": adv}, {})["headline"] == (
        "1 of 3 scenarios collided at fault (advisory) · Gates passed · 1 advisory check did not pass"
    )
    only = {"status": "NO_EVIDENCE", "checks": [], "library": {"name": "urban", "version": 3}}
    assert ui.line_alpasim_batch(only)["text"] == "urban@3"


def test_a_plugin_run_s_measures_and_its_grading_show_on_the_run_batch_and_gate_pages(fake):
    """The run page checks time_aggregation against the metric contract; with a baseline, both sides are named."""
    v, g = AL.CONTRACT["version"], fake.s3["gpu"].objects
    params = {"graded_by": "plugin", "driver_source": "plugin", "time_aggregation": "unreadable"}
    base = alpasim_run(fake, "i-0plug", params=params, summary=results_summary({"progress": 0.9}, 1))
    events = {"v": 2, "first_us": 0, "handover_us": 0, "last_us": 2, "step_us": 1, "metrics": {}}
    events.update(n_frames=3, spans={})
    entry = {"clipgt_id": "clipgt-a", "rollout_id": "r0", "events": events, "motion": None, "kinematics": None}
    g[base + "rollout-facts.json"] = json.dumps({"v": 1, "rollouts": [entry, {"clipgt_id": "../x"}]}).encode()
    res = ui.App(fake).run("alpasim", ru("i-0plug"))["results"]
    facts = facts_of(res)
    assert res["status"]["kind"] == "idle" and facts["Metric contract"] == f"v{v}: unreadable"
    assert (
        facts["Rollout facts"] == "1 rollout: 1 with event times, 0 with kinematics" and "Time aggregation" not in facts
    )
    assert res["warnings"][0].startswith("time_aggregation is unreadable: the measure sandbox could not read")
    assert "checks of this launch are ERROR" in res["warnings"][0] and res["notes"] == [ui.RUN_GRADED_NOTE]
    # measures without time before the billing guard record nothing: not checked, and no rollout facts
    alpasim_run(fake, "i-0late", params={"graded_by": "plugin"}, summary=results_summary({"progress": 0.9}, 1))
    late = facts_of(ui.App(fake).run("alpasim", ru("i-0late"))["results"])
    assert late["Metric contract"].startswith("Not checked") and late["Rollout facts"].startswith("None")
    # the host's own measures: no grading
    name, e = next((m, e) for m, e in AL.CONTRACT["metrics"].items() if "*" not in m)
    other = next(a for a in AL.MC.TIME_AGGREGATIONS if a != e["time_aggregation"])
    for rid, agg, want in (("i-0ok", e["time_aggregation"], "matches"), ("i-0off", other, "1 mismatch")):
        alpasim_run(fake, rid, params={"time_aggregation": f"{name}={agg}"}, summary=results_summary({"x": 1.0}, 1))
        own = ui.App(fake).run("alpasim", ru(rid))["results"]
        assert (
            facts_of(own)["Metric contract"] == f"v{v}: {want}" and facts_of(own)["Time aggregation"] == f"{name}={agg}"
        )
        assert own["notes"] == [] and ("warnings" in own) == (want != "matches")
    # against a baseline: both sides of gate.json, with one note
    gates = library_gates(passing=True)
    gates.update(
        graded_by={"vavam": "plugin"},
        contract={"version": v, "checked": 3, "unchecked": 0, "mismatches": []},
        baseline={"run_id": ulid_run(31), "verdict": "GO", "gate": "gate.json"},
    )
    batch = batch_run(fake, ulid_run(32), gates)
    g[batch + "gate.json"] = json.dumps(
        {"verdict": "GO", "graded_by": {"baseline": {"alpamayo2_edge": "plugin"}, "candidate": {"vavam": "plugin"}}}
    ).encode()
    res = ui.App(fake).run("alpasim-batch", ulid_run(32))["results"]
    facts = {**facts_of(res), **facts_of(res["blocks"][-1])}
    assert res["status"] == {"kind": "ok", "word": "Gates passed"} and facts["Graded by plugin"] == "vavam"
    assert (
        facts["Baseline graded by plugin"] == "alpamayo2_edge"
        and facts["Metric contract"] == f"v{v}: 3 launches checked, 0 not checked"
    )
    assert res["notes"] == [f"Graded by plugin: baseline alpamayo2_edge, candidate vavam: {AL.GRADED_NOTE}."]
    # without a baseline: this batch's drivers only; without graded_by: no fact and no note
    gates.pop("baseline")
    batch_run(fake, ulid_run(30), gates)
    alone = ui.App(fake).run("alpasim-batch", ulid_run(30))["results"]
    assert alone["notes"] == [
        f"Graded by plugin: vavam: {AL.GRADED_NOTE}."
    ] and "Baseline graded by plugin" not in facts_of(alone)
    gates.pop("graded_by")
    batch_run(fake, ulid_run(29), gates)
    assert "Graded by plugin" not in facts_of(ui.App(fake).run("alpasim-batch", ulid_run(29))["results"])
    # a harness gate: the same line from its gate.json (bin/flywheel.py gate_graded_by)
    gate = {"verdict": "GO", "graded_by": {"baseline": {}, "candidate": {"vavam": "plugin"}}}
    page = ui.read_flywheel_gate({"gate.json": gate}, {})
    assert ["Graded by plugin", "baseline none, candidate vavam"] in page["facts"] and page["status"]["word"] == "GO"
    assert page["notes"][0] == f"Graded by plugin: baseline none, candidate vavam: {AL.GRADED_NOTE}."
    plain = ui.read_flywheel_gate({"gate.json": {**gate, "graded_by": None}}, {})
    assert not [n for n in plain["notes"] if "Graded by" in n]


def test_a_render_service_gives_the_port_forward_of_its_instance_while_it_serves_and_why_it_stopped(fake, monkeypatch):
    """The line is built from the run ID, never from serve.json; the listing line from run.json params."""
    monkeypatch.setenv("AWS_PROFILE", "operator")
    rid, iid = ru("serve1"), "i-0abc12345678"
    key = lambda path: run_key("nurec-serve", rid, path)  # noqa: E731
    serve = {
        "schema": "nurec-serve/1",
        "state": "serving",
        "region": "us-east-2",
        "port": 50051,
        "port_forward": ui.stages.serve_forward("us-east-2"),
        "idle_minutes": 30,
        "hours": None,
        "ready_at": "2026-10-30T09:10:00Z",
        "ends_by": "2026-10-30T13:40:00Z",
        "connected_s": 120,
        "connections_peak": 2,
        "end_reason": None,
        "scenes": [{"nurec_run": R_DONE, "scene_id": "own-scene_1", "sha256": "b" * 64}],
    }
    put = lambda s, status, params: fake.s3["gpu"].objects.update(  # noqa: E731
        {
            key("serve.json"): json.dumps(s).encode(),
            key("run.json"): json.dumps(
                {"status": status, "started": "2026-10-30T09:00:00Z", "params": params}
            ).encode(),
        }
    )
    put(serve, "RUNNING", {"nurec_run": R_DONE, "idle_minutes": "30"})
    fake.others["ec2"].tagged[rid] = [{"InstanceId": iid, "State": {"Name": "running"}, "LaunchTime": T0}]
    res = ui.App(fake).run("nurec-serve", rid)["results"]
    facts = {f[0]: f[1:] for f in res["facts"]}
    # pai runs forward finds the instance itself
    line = f"{CLI} runs forward nurec-serve/{rid} --region us-east-2 --profile operator"
    assert res["status"] == {"kind": "running", "word": "Serving"}
    assert facts["Port forward"] == [line, {"copy": line, "mono": True}]
    assert facts["Idle stop"] == ["after 30 min without a connection"] and facts["Peak connections"] == ["2"]
    assert facts["Ends by"] == ["2026-10-30 13:40:00 UTC"]
    assert [(i["name"], i["cells"], i["link"]) for i in res["items"]] == [
        (R_DONE, ["own-scene_1", "b" * 12], {"b": "gpu", "dir": "nurec", "run_id": R_DONE})
    ]
    # the run's role writes serve.json
    put({**serve, "port_forward": serve["port_forward"] + "; curl https://example.com"}, "RUNNING", {})
    res = ui.App(fake).run("nurec-serve", rid)["results"]
    assert dict((f[0], f[1]) for f in res["facts"])["Port forward"] == line
    bad = {"prefix": key("").replace(rid, "x;y"), "region": "us-east-2"}
    assert ui._forward_cmd("nurec-serve", bad) is None
    ended = {**serve, "state": "ended", "end_reason": "idle", "ended_at": "2026-10-30T10:00:00Z"}
    put(ended, "SUCCEEDED", {"end_reason": "idle", "served_s": "3000", "connected_s": "120"})
    app = ui.App(fake)
    res = app.run("nurec-serve", rid)["results"]
    facts = {f[0]: f[1:] for f in res["facts"]}
    assert res["status"] == {"kind": "ok", "word": "Stopped: idle"} and "Port forward" not in facts
    assert facts["Stopped"] == ["no connection for 30 min"] and facts["Served"] == ["50 min 0 s"]
    row = next(x for x in app.runs("nurec-serve") if x["run_id"] == rid)
    assert row["result"] == {"kind": "ok", "word": "Stopped: idle", "text": "served 50 min 0 s, connected 2 min 0 s"}


def test_an_environment_api_gives_its_port_forward_its_episodes_from_the_file_s_end_and_why_it_stopped(
    fake, monkeypatch
):
    """The line is built from the run ID, never from env.json; NUREC_RUNS gets Browse, which appends with a comma."""
    monkeypatch.setenv("AWS_PROFILE", "operator")
    rid, iid = ru("env1"), "i-0abc12345678"
    key = lambda path: run_key("alpasim-env", rid, path)  # noqa: E731
    src = (ROOT / "scripts/run_alpasim_env.sh").read_text()
    port = re.search(r"^ENV_PORT=(\d+)", src, re.M).group(1)
    fwd = re.search(r'^FORWARD="([^"]+)"', src, re.M).group(1)
    fwd = fwd.replace("$ENV_PORT", port).replace("${AWS_DEFAULT_REGION:-<region>}", "us-east-2")
    env = {"state": "ready", "stop": "", "region": "us-east-2", "port": port, "port_forward": fwd}
    env |= {"nurec_runs": R_DONE, "cameras": "camera_front_wide_120fov", "idle_minutes": "30", "max_episodes": "5"}
    ep = {"scene": "own-scene_1", "start_us": 0, "seed": 1, "steps": 40, "end": "done", "success": True}
    ep |= {"error": None, "reward": 1.5, "reward_terms": {"progress": 1.5}, "seconds": 61.0, "aggregated": {}}
    lines = lambda n: "".join(json.dumps({**ep, "episode": i}) + "\n" for i in range(1, n + 1)).encode()  # noqa: E731

    def put(e, status, params, eps):
        doc = {"status": status, "started": "2026-10-30T09:00:00Z", "params": {"scene_ids": "own-scene_1", **params}}
        fake.s3["gpu"].objects.update(
            {
                key("env.json"): json.dumps(e).encode(),
                key("episodes.jsonl"): eps,
                key("run.json"): json.dumps(doc).encode(),
            }
        )

    put(env, "RUNNING", {}, lines(2))
    fake.others["ec2"].tagged[rid] = [{"InstanceId": iid, "State": {"Name": "running"}, "LaunchTime": T0}]
    res = ui.App(fake).run("alpasim-env", rid)["results"]
    facts = {f[0]: f[1:] for f in res["facts"]}
    # not pai ui's own port, so the line works where the page is open
    local = ui.ENV_LOCAL_PORT
    assert local != ui.DEFAULT_PORT
    line = f"{CLI} runs forward alpasim-env/{rid} --local-port {local} --region us-east-2 --profile operator"
    assert res["status"] == {"kind": "running", "word": "Ready"}
    assert facts["Port forward"] == [line, {"copy": line, "mono": True}]
    assert facts["Idle stop"] == ["ends after 30 min without a request"]
    assert facts["Episodes"] == ["2 of 5 (the episode limit)"]
    assert [i["name"] for i in res["items"]] == ["2", "1"]
    assert res["items"][0]["cells"][:6] == ["own-scene_1", "0", "1", "40", "done", {"kind": "ok", "word": "Yes"}]
    assert res["items"][0]["note"] == "reward terms: progress 1.5"
    assert res["blocks"][0]["items"][0]["link"] == {"b": "gpu", "dir": "nurec", "run_id": R_DONE}
    # the run's role writes env.json
    put({**env, "port_forward": fwd + "; curl https://example.com"}, "RUNNING", {}, lines(2))
    res = ui.App(fake).run("alpasim-env", rid)["results"]
    assert dict((f[0], f[1]) for f in res["facts"])["Port forward"] == line
    # past one text read: the newest episodes from the file's end
    big = lines(6000)
    assert len(big) > ui_results.prefixes.TEXT_MAX
    put(
        {**env, "state": "ended", "stop": "episodes", "max_episodes": "6000"},
        "SUCCEEDED",
        {"stop": "episodes", "episodes": "6000"},
        big,
    )
    app = ui.App(fake)
    res = app.run("alpasim-env", rid)["results"]
    facts = {f[0]: f[1:] for f in res["facts"]}
    assert res["status"] == {"kind": "ok", "word": "Stopped: episode limit"} and "Port forward" not in facts
    assert facts["Episodes"] == ["6000 of 6000 (the episode limit)"] and res["items"][0]["name"] == "6000"
    row = next(x for x in app.runs("alpasim-env") if x["run_id"] == rid)
    assert row["result"] == {"kind": "ok", "word": "Stopped: episode limit", "text": "6000 episodes"}
    spec = app.launch_spec()
    assert (
        spec["stages"]["alpasim-env"]["lookups"]["NUREC_RUNS"] == "run:nurec" and "NUREC_RUNS" in spec["lookup_comma"]
    )


def test_the_alpasim_readers_share_the_library_s_names_and_status_words():
    assert ui.AL.METRIC_RE.pattern == re.search(
        r'METRIC_RE = re\.compile\(r"([^"]+)"\)', (ROOT / "scripts/alpasim_library.py").read_text()
    ).group(1)
    assert set(ui.GATE_LAMP) == set(AL.STATUS_WORDS) and set(ui.GATE_VERDICT) <= set(AL.STATUS_WORDS)
    plugin = (ROOT / "scripts/driver_plugin.sh").read_text()
    assert set(ui.POST_EVAL_LAMP) == set(re.findall(r"\bstatus=([a-z_]+)", plugin)) | set(
        re.findall(r'"post_eval\.\$name\.status" ([a-z_]+)', plugin)
    )
    # scripts/ is read by path, not put on sys.path (a name there would shadow another import)
    src = UI_SRC
    assert 'sys.path.insert(0, str(ROOT / "scripts"))' not in src and 'repo.load("scripts/alpasim_library.py")' in src


def test_results_blocks_figures_and_warnings_are_redacted_and_checked():
    prefix = run_key("alpasim", ru("r1"))
    names = {"metrics_plot.png", "videos/a.mp4", "openscenario/input.xosc"}
    raw = {
        "status": {"kind": "ok", "word": "fine"},
        "verdict": "yes",
        "figures": ["metrics_plot.png", "videos/a.mp4", "missing.png", "../x.png"],
        "warnings": [f"token {HF}", 3],
        "blocks": [
            {
                "title": f"Block {HF}",
                "status": {"kind": "bogus"},
                "columns": ["A", "B"],
                "items": [{"name": "x", "cells": ["1"], "files": ["videos/a.mp4", "/etc/passwd"]}],
                "files": ["openscenario/input.xosc", "openscenario/resolved.xosc"],
                "warnings": ["w"],
            },
            "junk",
        ],
    }
    out = ui.finish_results(raw, "gpu", prefix, names, [])
    assert out["figures"] == [{"key": prefix + "metrics_plot.png", "kind": "image", "label": "metrics_plot.png"}]
    assert "verdict" not in out  # only a literal true marks a verdict
    assert out["warnings"] == ["token hf_…(redacted)"]
    (b,) = out["blocks"]
    assert b["title"] == "Block hf_…(redacted)" and b["status"] is None and b["warnings"] == ["w"]
    assert b["items"][0]["files"] == [{"key": prefix + "videos/a.mp4", "kind": "video", "label": "a.mp4"}]
    assert b["files"] == [{"key": prefix + "openscenario/input.xosc", "kind": "text", "label": "input.xosc"}]
    assert ui._chunks("A b. C d. E" + "e" * 500) == ["A b. C d.", "E" + "e" * 500]  # long notes split between sentences


# --- The world-model renderer of AlpaSim (RENDERER=omnidreams) ------------------------------------------------------
def test_a_world_model_run_explains_its_lines_and_a_guardrail_stop_offers_no_relaunch(fake):
    """run.json alone is enough (a stop before the wizard writes no summary); a server end offers its relaunch."""
    st = ui.stages
    rid = ulid_run(71)
    stop = "FAIL: the Cosmos guardrails stopped the renderer (guard_proxy: STOP above): the run is not complete"
    # alpasim_block_imds: a daemon without the DOCKER-USER chain is a FAIL of the IMDS drop too
    daemon = "FAIL: the Docker daemon does not answer (no DOCKER-USER chain for the IMDS drop)"
    # run_alpasim.sh's probe pull names IMDS but is no IMDS stop: after the daemon line, a wrong match would replace
    # it (the last line of each kind)
    probe = "FAIL: cannot pull the IMDS probe image <image>"
    params = {
        "driver": st.OMNIDREAMS_DRIVER,
        "renderer": "omnidreams",
        "scene_ids": st.OMNIDREAMS_SCENE,
        "harmonizer": "0",
        "planner_delay_ms": "0",
        "container_imds": "blocked",
        "renderer_seed": "0",
        "guardrail": "cosmos-guardrail1",
        "driver_preset": "vavam_video_model",
    }
    doc = {
        "stage": "alpasim",
        "run_id": rid,
        "status": "FAILED",
        "params": params,
        "timings": [
            {"phase": "renderer: the renderer and the driver share GPU 0 (97887 MiB)"},
            {"phase": daemon},
            {"phase": probe},
            {"phase": stop},
        ],
        "failure": {"phase": stop},
    }
    gpu = fake.s3["gpu"].objects
    gpu[run_key("alpasim", rid, "run.json")] = json.dumps(doc).encode()
    gpu[run_key("alpasim", rid, "wizard-output.log")] = b"guard_proxy: STOP prompt\n"
    page = ui.App(fake).run("alpasim", rid)
    res = page["results"]
    assert res["status"] == {"kind": "failed", "word": "Stopped by the Cosmos guardrails"}
    facts = facts_of(res)
    assert facts["Container IMDS"].startswith("Blocked") and facts["Driver preset"] == "vavam_video_model"
    assert any("NuRec stays the renderer of validation scores" in n for n in res["notes"])
    (block,) = [b for b in res["blocks"] if b["title"] == "Renderer and container checks"]
    assert [(i["name"], i["status"]["kind"]) for i in block["items"]] == [
        (stop, "failed"),
        (daemon, "failed"),
        (doc["timings"][0]["phase"], "idle"),
    ]
    assert block["items"][0]["files"][0]["key"].endswith("/wizard-output.log")
    assert page["relaunch"] is None and "security stop" in page["no_relaunch"]
    # the server's end is no security stop
    end = "FAIL: the FlashDreams server of the renderer ended or did not start (guard_proxy: END above)"
    gpu[run_key("alpasim", rid, "run.json")] = json.dumps(
        {**doc, "timings": [{"phase": end}], "failure": {"phase": end}}
    ).encode()
    page = ui.App(fake).run("alpasim", rid)
    assert "no_relaunch" not in page and page["relaunch"]["params"]["RENDERER"] == "omnidreams"
    assert " --renderer omnidreams" in page["relaunch"]["cmd"] and "--backend" not in page["relaunch"]["cmd"]
    # the prompt file at its sha256, compared with this checkout's, or WIZ_EXTRA's; others read no file (D48)
    src = f"{st.WORLD_MODEL_PROMPT_DIR}/omnidreams.txt"
    mine = hashlib.sha256((ROOT / "scripts" / src).read_bytes()).hexdigest()
    prompt = lambda **p: facts_of(  # noqa: E731
        ui_results.read_alpasim({}, {"doc": {"params": {**params, **p}}, "names": set()})
    ).get("Renderer prompt")
    assert prompt(renderer_prompt=src, renderer_prompt_sha256=mine) == (
        f"scripts/{src}, sha256 {mine[:12]}…, as in this checkout"
    )
    assert prompt(renderer_prompt=src, renderer_prompt_sha256="0" * 64).endswith(", not as in this checkout")
    assert prompt(renderer_prompt="wiz_extra").startswith(f"WIZ_EXTRA's {st.WORLD_MODEL_PROMPT_KEY}")
    assert prompt(renderer_prompt="../../pyproject.toml", renderer_prompt_sha256=mine) == "../../pyproject.toml"
    assert prompt() is None and prompt(renderer_prompt=[src]) is None  # run.json is the run's to write
    nurec = ui_results.read_alpasim({}, {"doc": {"params": {"container_imds": "open-on-batch"}}, "names": set()})
    assert facts_of(nurec)["Container IMDS"].startswith("Open") and nurec["warnings"] == [ui.IMDS_OPEN]
    # the run list labels a world-model run's line, so its scores do not read as NuRec's
    assert ui_results.results_spec("alpasim", params)["line"] is ui_results.line_alpasim_world
    assert ui_results.results_spec("alpasim", {"renderer": "nurec"})["line"] is ui_results.line_alpasim


def test_a_world_model_run_s_renderer_prompt_follows_an_edit_of_the_checkout_s_prompt_file(fake, monkeypatch, tmp_path):
    """An ended run's Results stay cached (KEEP): the prompt file's size and time are in the cache key."""
    st = ui.stages
    monkeypatch.setattr("pipeline_cli.ui.results_alpasim.PROMPT_FILES", tmp_path)
    (tmp_path / "omnidreams.txt").write_text("A forward-facing vehicle camera records a drive.\n")
    rid, src = ulid_run(75), f"{st.WORLD_MODEL_PROMPT_DIR}/omnidreams.txt"
    sha = hashlib.sha256((tmp_path / "omnidreams.txt").read_bytes()).hexdigest()
    params = {"renderer": "omnidreams", "renderer_prompt": src, "renderer_prompt_sha256": sha}
    doc = {"stage": "alpasim", "run_id": rid, "status": "FAILED", "params": params, "failure": {"phase": "FAIL: x"}}
    fake.s3["gpu"].objects[run_key("alpasim", rid, "run.json")] = json.dumps(doc).encode()
    app = ui.App(fake)
    fact = lambda: facts_of(app.run("alpasim", rid)["results"])["Renderer prompt"]  # noqa: E731
    assert fact().endswith(", as in this checkout")
    (tmp_path / "omnidreams.txt").write_text("A forward-facing vehicle camera records a drive at dusk.\n")
    assert fact().endswith(", not as in this checkout")


# --- Copy CLI command: the plan line that runs an ended run again ---------------------------------------------------
def test_an_ended_run_has_the_plan_line_that_runs_it_again(fake, monkeypatch):
    """Never with --yes; a free-form value stays a named key; values that fail the checks give cmd_refused."""
    from pipeline_cli.lib.sfn import IMPROVE_MACHINE

    gpu = fake.s3["gpu"].objects
    rid, tid = ulid_run(73), ulid_run(74)
    scene = {"uri": f"s3://gpu-bucket/{run_key('nurec', R_DONE)}output/a/artifacts/last.usdz", "name": "scene_usdz"}
    doc = {"stage": "alpasim", "run_id": rid, "status": "SUCCEEDED", "inputs": [scene]}
    gpu[run_key("alpasim", rid, "run.json")] = json.dumps(
        {**doc, "params": {"driver": "alpamayo1_5", "wiz_extra": "x=$(id)"}}
    ).encode()
    rl = ui.App(fake).run("alpasim", rid)["relaunch"]
    words = shlex.split(rl["cmd"])
    assert words[:3] == cli("launch", "alpasim") and "--driver" in words and "--region" in words
    assert "--yes" not in words and "$(id)" not in rl["cmd"] and [n["key"] for n in rl["named"]] == ["WIZ_EXTRA"]
    # single-view Transfer without its clips: Launch leaves CLIPS empty, so no line passes the checks
    gpu[run_key("transfer", tid, "run.json")] = json.dumps(
        {"stage": "transfer", "run_id": tid, "status": "SUCCEEDED", "params": {"presets": "fog"}}
    ).encode()
    rl = ui.App(fake).run("transfer", tid)["relaunch"]
    assert rl["params"] == {"PRESET": "fog"} and rl["cmd_refused"] is True and "cmd" not in rl
    clip = "25cd4769-5dcf-4b53-a351-bf2c5deb6124"
    inp = {"clip_id": clip, "run_ids": {}, "label": "x"}
    monkeypatch.setattr(
        ui.Reader,
        "execution",
        lambda self, arn: {"machine": IMPROVE_MACHINE, "status": "SUCCEEDED", "input": json.dumps(inp), "error": ""},
    )
    monkeypatch.setattr(ui.App, "_execution_runs", lambda self, key, x: {})
    again = ui.App(fake).execution(f"arn:aws:states:us-east-2:{ACCOUNT}:execution:loop:e1")["again"]
    assert shlex.split(again)[:3] == cli("pipeline", "improve") and clip in again and "--yes" not in again


def test_the_launch_form_plans_a_world_model_launch_from_the_stages_values(fake):
    """RENDERER=omnidreams alone plans; Batch is refused, and the form hides the keys that renderer_errors refuses."""
    st = ui.stages
    app = ui.App(fake)
    req = {"kind": "stage", "stage": "alpasim", "params": {"RENDERER": "omnidreams"}}
    shown = app.launch_preview(req)
    assert {k: shown["params"][k] for k in ("DRIVER", "SCENE_IDS")} == {
        "DRIVER": st.OMNIDREAMS_DRIVER,
        "SCENE_IDS": st.OMNIDREAMS_SCENE,
    }
    assert shown["types"] == st.instance_types("alpasim", {"RENDERER": "omnidreams"}) == st.OMNIDREAMS_TYPES
    assert shown["notes"] == ui.lib_launch.renderer_notes("alpasim", {"RENDERER": "omnidreams"})
    assert any(n.startswith("driver") and "(the default)" in n for n in shown["notes"])
    # a typed driver is the operator's: its line has no "(the default)", and Alpamayo (1.5) adds its warning
    alt = next(d for d in st.OMNIDREAMS_DRIVERS if d != st.OMNIDREAMS_DRIVER)
    notes = app.launch_preview({**req, "params": {"RENDERER": "omnidreams", "DRIVER": alt}})["notes"]
    assert any(n.startswith("warning") for n in notes) and not any(
        n.startswith("driver") and "(the default)" in n for n in notes
    )
    # Alpamayo (1.5) gets its own GPU
    a15 = app.launch_preview({**req, "params": {"RENDERER": "omnidreams", "DRIVER": "alpamayo1_5_1cam"}})
    assert a15["types"] == st.instance_types("alpasim", a15["params"]) == st.OMNIDREAMS_ALPAMAYO_TYPES
    row = " ".join(dict(ui._stage_rows("alpasim"))["Instance types"])
    for d in st.OMNIDREAMS_DRIVERS:
        ts = ", ".join(f"`{t}`" for t in st.instance_types("alpasim", {"RENDERER": "omnidreams", "DRIVER": d}))
        assert f"`--driver {d}`{' (the default)' if d == 'vavam' else ''} {ts}" in row, row
    assert "on one GPU with Alpamayo (1.5), the run stops" in row, row
    # Alpamayo 2 Edge shares GPU 0 as VaVAM does, and its own set-up adds its minutes to the renderer's
    assert "for `--driver vavam` and `--driver alpamayo2_edge_1cam`, one GPU of 90 GB" in row, row
    edge = st.A2E_GUARD_EXTRA_MIN + st.OMNIDREAMS_GUARD_EXTRA_MIN
    assert (
        f"With `--driver alpamayo2_edge_1cam`, it adds {edge} min" in dict(ui._stage_rows("alpasim"))["Billing guard"]
    )
    assert dict(ui._stage_rows("alpasim"))["Instance types"][-1].startswith("These are the tested types."), row
    with pytest.raises(ui.BadKey, match=r"runs on BACKEND=ec2 \(the default\) only: .*IMDS"):
        app.launch_preview({**req, "backend": "batch"})
    when = app.launch_spec()["stages"]["alpasim"]["when"]["RENDERER=omnidreams"]
    hide = when["hide"]
    assert {"HARMONIZER", "EGO", "ALPAGYM_RUN", "OPENSCENARIO", "ASSET_SWAP"} <= set(hide)
    # own scenes (D27) and driver plugins (D32) run with the world model: their keys show, each with a hint
    own = {"SCENE_USDZ", "NUREC_RUN", "SCENE_MAP", "START_OFFSET_US", "FRONT_CAMERA", "DRIVER_PLUGIN"}
    assert not own & set(hide) and own <= set(when["hints"])
    assert " alpamayo1_5_1cam needs a camera of at least" in when["hints"]["FRONT_CAMERA"]  # not Alpamayo 2 Edge
    for k in hide:
        assert st.renderer_errors({"RENDERER": "omnidreams", k: "x"}), k
    # the check takes a prompt with a comma in Hydra's double quotes only: unquoted, it is a sweep on the instance,
    # after the image build
    key = st.WORLD_MODEL_PROMPT_KEY
    for r in st.WORLD_MODEL_RENDERERS:
        hint = app.launch_spec()["stages"]["alpasim"]["when"][f"RENDERER={r}"]["hints"]["WIZ_EXTRA"]
        assert f'{key}="<text>"' in hint and f"scripts/{st.WORLD_MODEL_PROMPT_DIR}/{r}.txt" in hint, hint
        assert not st.world_model_prompt_errors({"RENDERER": r, "WIZ_EXTRA": f'{key}="a road, at dusk"'})
        assert st.world_model_prompt_errors({"RENDERER": r, "WIZ_EXTRA": f"{key}=a road, at dusk"})
    # a SUITE is cut with the one WIZ_EXTRA key that the renderer takes
    cut = {"RENDERER": "omnidreams", "SUITE": st.OMNIDREAMS_SUITES[0], "WIZ_EXTRA": "scenes.limit_to_first_n=2"}
    assert app.launch_preview({**req, "params": cut})["params"]["WIZ_EXTRA"] == cut["WIZ_EXTRA"]


def test_how_it_runs_names_the_guardrail_licence_for_both_world_model_renderers():
    """stages.HF_REPOS_SOME_INPUTS: Cosmos-Guardrail1 with RENDERER=omnidreams|sim-auto, omni-dreams-models with one."""
    rows = dict(ui._stage_rows("alpasim"))
    guard = "nvidia/Cosmos-Guardrail1"
    both = "(with `--renderer omnidreams` or `--renderer sim-auto` only)"
    assert any(m.startswith(f"`{guard}`") and m.endswith(both) for m in rows["Models"]), rows["Models"]
    assert any(m.endswith("(with `--renderer omnidreams` only)") for m in rows["Models"]), rows["Models"]
    sim = next(x for x in rows["Licences"] if x.startswith("A bare `--renderer sim-auto` launch"))
    assert sim.split(": the account")[0].endswith(f"`{guard}`") and "`nvidia/omni-dreams-models` only with" in sim, sim


def test_a_world_model_run_on_a_scene_from_your_drives_shows_its_conversion_its_lines_and_relaunches_it(fake):
    """With a driver plugin. The relaunch fills the keys with their pins, never a renderer_scene_* param."""
    st = ui.stages
    rid, sha = ulid_run(72), lambda c: c * 64  # noqa: E731
    plugin = "s3://gpu-bucket/models/alpasim/my-drv/"
    fit = "WARNING: the FTheta fit of camera_front (opencv_pinhole): the FTheta camera that AlpaSim gives the driver …"
    stop = (
        "FAIL: the driver plugin my_drv asks for another camera than the one camera_front_wide_120fov of "
        "RENDERER=omnidreams (check: above): give the plugin a driver config of that one camera"
    )
    params = {
        "driver": "my_drv",
        "renderer": "omnidreams",
        "start_offset_us": "600000",
        "front_camera": "camera_front",
        "driver_plugin_requirements_sha256": sha("c"),
        "renderer_scene_converter": "2",
        "renderer_scene_camera": "camera_front",
        "renderer_scene_camera_model": "opencv_pinhole",
        "renderer_scene_camera_fitted": "1",
        "renderer_scene_camera_fit_max_px": "3.500",
        "renderer_scene_camera_fit_limit_px": "3",
        "renderer_scene_first_frame_us": "600010",
        "renderer_scene_map": "map.xodr",
        "renderer_scene_record": "sha256:" + sha("d"),
    }
    doc = {
        "stage": "alpasim",
        "run_id": rid,
        "status": "FAILED",
        "params": params,
        "timings": [{"phase": fit}, {"phase": stop}],
        "failure": {"phase": stop},
        "inputs": [
            {"name": "scene_usdz", "uri": f"s3://gpu-bucket/{P_DONE}output/a/artifacts/last.usdz", "sha256": sha("e")},
            {"name": "scene_map", "uri": "s3://gpu-bucket/datasets/maps/site.xodr"},
            {"name": "driver_plugin", "uri": plugin + "my_drv-1.0-py3-none-any.whl", "sha256": sha("a")},
        ],
        # the plugin-camera stop comes before the weights and data download: they are in the request only
        "request": {
            "stage": "alpasim",
            "params": {
                "DRIVER_WEIGHTS": plugin + "w.safetensors",
                "DRIVER_WEIGHTS_SHA256": sha("b"),
                "DRIVER_DATA": plugin + "data/",
            },
        },
    }
    cam = lambda m, w, h: {"model": m, "resolution_w": w, "resolution_h": h, "params": {}}  # noqa: E731
    record = {
        "camera": {
            "scene_camera": "camera_front",
            "scene_model": cam("opencv_pinhole", 1920, 1080),
            "model": {**cam("ftheta", 1280, 704), "params": {"angle_to_pixeldist_poly": [0.0] * 6}},
            "runtime": cam("ftheta", 1920, 1080),
            "frames": "scene_model",
            "fitted": True,
            "fit": {"max_px": 3.5, "mean_px": 1.1, "degree": 3, "domain": "frame", "rays": 900, "rises_to_deg": 95.0},
            "letterbox": {"scale": 0.65},
            "unmapped_px": 12,
        },
        "first_frame": {"frame_end_us": 600010, "source": "ncore", "source_size": [3840, 2160]},
        "map": {"source": "map.xodr", "road_boundaries": 0, "lane_lines": 0, "junction_roads": 2, "z_offset_m": -1.5},
        "proxy": {"camera.json": sha("1"), "maps.npz": sha("2")},
    }
    gpu = fake.s3["gpu"].objects
    gpu[run_key("alpasim", rid, "run.json")] = json.dumps(doc).encode()
    gpu[run_key("alpasim", rid, ui_results.SCENE_RECORD)] = json.dumps(record).encode()
    page = ui.App(fake).run("alpasim", rid)
    res = page["results"]
    (scene,) = [b for b in res["blocks"] if b["title"] == "Scene from your drives"]
    facts = facts_of(scene)
    # the fit above its limit, the black pixels and a map.xodr without lines
    assert scene["status"]["kind"] == "caution" and len(scene["warnings"]) == 3
    assert "degree 3 (up to 5)" in facts["Fit"] and "resized to 1920x1080" in facts["First frame"]
    assert facts["Map"].startswith("map.xodr: 0 road boundaries, 0 lane lines")
    assert scene["files"][0]["key"].endswith("/" + ui_results.SCENE_RECORD)
    assert sum(1 for k in facts if k.startswith("Proxy ")) == 2
    (lines,) = [b for b in res["blocks"] if b["title"] == "Renderer and container checks"]
    assert [(i["name"], i["status"]["kind"]) for i in lines["items"]] == [(stop, "failed"), (fit, "caution")]
    assert res["status"]["word"] == "Stopped at a renderer or container check" and page["relaunch"]
    # the converter's stderr line is in the runner's log only: a mark of the log view
    marks = [m["re"].replace("(?:^|\\n)", "^") for m in ui.App(fake).launch_spec()["log_marks"]]
    why = "scene: ValueError: no frame of the source within half a frame period of 5 us: give NUREC_RUN=<run-id>"
    assert sum(1 for m in marks if re.search(m, why)) == 1
    # Steps: the driver's frames are the scene camera's own, the CameraSpec its FTheta fit
    sc = {k: record["camera"][k] for k in ("scene_camera", "scene_model", "fitted", "fit", "frames")}
    view = ui.rollout_view("p/", [], False, [], [], {"cameras": [{"camera": "cam", "scene": sc}]})
    assert view["cameras"][0]["scene"] == {
        "camera": "camera_front",
        "model": "opencv_pinhole",
        "resolution": "1920×1080",
        "frames": True,
        "fitted": True,
        "fit_max_px": 3.5,
    }
    # the weights and the data prefix come from the request
    rl = ui.relaunch("alpasim", doc)
    assert rl["params"] == {
        "DRIVER": "my_drv",
        "RENDERER": "omnidreams",
        "START_OFFSET_US": "600000",
        "FRONT_CAMERA": "camera_front",
        "DRIVER_PLUGIN_REQUIREMENTS_SHA256": sha("c"),
        "SCENE_USDZ": doc["inputs"][0]["uri"],
        "SCENE_MAP": doc["inputs"][1]["uri"],
        "DRIVER_PLUGIN": doc["inputs"][2]["uri"],
        "DRIVER_PLUGIN_SHA256": sha("a"),
        **doc["request"]["params"],
    }
    st.validate_params("alpasim", rl["params"])
    # a wheel or weights without a recorded pin are named, never filled (a recorded input wins over the request)
    bare = {
        **doc,
        "inputs": [{**e, "sha256": None} if e["name"] == "driver_plugin" else e for e in doc["inputs"]]
        + [{"name": "driver_weights", "uri": plugin + "w.pt"}],
    }
    rl = ui.relaunch("alpasim", bare)
    assert not {"DRIVER_PLUGIN", "DRIVER_WEIGHTS", "DRIVER_WEIGHTS_SHA256"} & set(rl["params"])
    assert {"DRIVER_PLUGIN", "DRIVER_WEIGHTS"} <= {n["key"] for n in rl["named"]}


def test_a_route_b_alpasim_run_relaunches_on_its_transfer_auto_run_and_builds_its_scene_again():
    auto, sim = ulid_run(250), ulid_run(251)
    doc = {
        "params": {
            "driver": "alpamayo2_edge_1cam",
            "transfer_auto_run": auto,
            "route_b_scene_record": "sha256:" + "d" * 64,
            "renderer": "sim-auto",
            "traffic": "replay",
            "ego": "closed",
        },
        "inputs": [
            {"uri": f"s3://gpu-bucket/{run_key('cosmos3', auto)}outputs/p/", "name": "transfer_auto"},
            {"uri": f"s3://gpu-bucket/{run_key('cosmos3', ulid_run(252))}rds-hq/", "name": "wsm"},
            {"uri": f"s3://gpu-bucket/{run_key('scenario', ulid_run(253))}input/", "name": "scenario"},
            # the scene that the run built in its own folder: lineage takes it only there
            {"uri": f"s3://gpu-bucket/{run_key('alpasim', sim)}scene/scene.usdz", "name": "scene_usdz"},
        ],
    }
    rl = ui.relaunch("alpasim", doc)
    assert rl["params"] == {"DRIVER": "alpamayo2_edge_1cam", "TRANSFER_AUTO_RUN": auto, "RENDERER": "sim-auto"}
    ui.stages.validate_params("alpasim", rl["params"])  # the runner refuses SCENE_USDZ with TRANSFER_AUTO_RUN


def test_a_batch_shows_its_world_model_launches_apart_and_mining_says_why_it_left_launches_out():
    """world_model.csv is a block of its own; mining offers no training action for the launches it left out."""
    ab = ui_results.AB
    rows = {
        "header": [*ab.SUMMARY_GROUP, "runs_ok", "collision_at_fault", "progress"],
        "rows": [
            {**dict.fromkeys(ab.SUMMARY_GROUP, ""), "label": "s1", "driver": "vavam", "renderer": "omnidreams"}
            | {"runs_ok": "2", "collision_at_fault": "0.5", "progress": "0.25"}
        ],
    }
    res = ui_results.read_alpasim_batch({ab.WORLD_MODEL_FILE: rows}, {})
    # a world-model item is never in a library: no gates.json, but not an unknown lamp
    assert res["status"]["kind"] == "idle"
    assert ui_results.read_alpasim_batch({}, {})["status"]["kind"] == "unknown"
    (world,) = [b for b in res["blocks"] if b["title"] == ab.WORLD_MODEL_TITLE]
    assert world["about"] == [ab.WORLD_MODEL_NOTE] and world["columns"][:3] == [
        "Group",
        "Runs OK",
        "collision_at_fault",
    ]
    assert world["items"][0]["cells"] == ["2", "0.5", "0.25"] and "renderer omnidreams" in world["items"][0]["note"]
    assert ab.WORLD_MODEL_FILE in ui_results.RESULTS["alpasim-batch"]["files"]
    mine = ui_results.read_flywheel_mine(
        {
            "failures.json": {
                "scenes": [],
                "counts": {},
                "not_read": [
                    {"launch": f"alpasim/{R_SIM}", "status": "OK", "reason": ui.lib_flywheel.MINING.WORLD_SKIP}
                ],
            }
        },
        {},
    )
    (skipped,) = mine["blocks"]
    assert skipped["items"][0]["cells"] == [ui.lib_flywheel.MINING.WORLD_SKIP] and not mine["items"]
    # a scene names its triggers, mining's own too, and its ODD tags in words
    scene = {
        "key": "s1",
        "metrics": ["collision_at_fault", ui.lib_flywheel.MINING.FAILED],
        "odd": ["weather=rain", "time_of_day=night"],
        "failures": [{"launch": f"alpasim/{R_SIM}"}],
    }
    (item,) = ui_results.read_flywheel_mine({"failures.json": {"scenes": [scene], "counts": {}}}, {})["items"]
    assert item["cells"][1] == "Collision at fault, Failed rollout"
    # each trigger that the rules have on (mining.triggers)
    rules = {"metrics": {"collision_at_fault": {}}, "left_logged_path": True, "failed_rollouts": True}
    got = ui_results.read_flywheel_mine({"failures.json": {"scenes": [], "counts": {}, "rules": rules}}, {})
    assert facts_of(got)["Triggers"] == "Collision at fault, Left the logged path, Failed rollout"
    assert item["cells"][3] == ", ".join(ui.odd_say(t) for t in scene["odd"])
    assert "=" not in item["cells"][3]
    assert [x["label"] for x in item["runs"]] == ["Open launch"]


def test_a_gate_reaches_the_page_only_through_setting_code():
    # a gate setting is wider than some boxes: settingCode breaks it only between its table and its key
    direct = re.compile(
        r'h\("code", \{[^}]*text: [^}]*(?:\bgate\b|\.off\b|gateOf\()|\bcode\((?:[\w.]+\.)?(?:g|gate|off)\)|\bcode\(gateOf\('
    )
    hits = [
        f"{p.name}:{n}"
        for p in sorted((ui.STATIC / "js").glob("*.js"))
        for n, line in enumerate(p.read_text().splitlines(), 1)
        if direct.search(line)
    ]
    assert hits == [], hits
    assert "settingCode" in (ui.STATIC / "js" / "dom.js").read_text()


def test_the_line_s_read_of_a_station_with_loops_reads_no_drive_table(fake, monkeypatch):
    # App._step(page=False) runs every 30 s. The newest loops have their own name, so they never stand in for
    # output_word's page flag
    app = ui.App(fake)
    s = {**next(x for x in app.steps() if x["id"] == "ingest"), "loops": True}
    monkeypatch.setattr(ui.App, "newest_loops", lambda self: {"items": [], "more": False})
    monkeypatch.setattr(ui.App, "drive_rows", lambda self, *a, **k: pytest.fail("the line's read read the drive table"))
    assert app._step(s, page=False)["loops"] == []


def test_a_gate_s_metric_rows_show_no_text_that_is_not_a_metric_name():
    # gate.json is a bucket file whose rows reach the Approve and Reject confirmation. A non-metric name's row still
    # counts, so no failure hides
    g = {
        "metrics": [
            {"metric": "wrong_lane", "state": "INSUFFICIENT_EVIDENCE"},
            {"metric": "collision", "state": "PASS"},
            {"metric": "a b\nApprove anyway", "state": "FAIL"},
            {"metric": "x" * 200, "state": "FAIL"},
            {"metric": 7, "state": "FAIL"},
        ]
    }
    bad = "a metric with a name that cannot be shown did not pass"
    assert ui.lib_flywheel.gate_checks(g) == ["Wrong lane has too few pairs", bad, bad]


# --- the Agent guard page (js/agent.js): its head, its masks and its Show all names
AGENT_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("// --- What the auto mode's newest answers say"), js.indexOf("// --- The page ---"));
const autoAnswers = new Function(`${part}; return autoAnswers;`)();
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0, "utf8")).map((audit) => autoAnswers(audit, true))));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_agent_guard_head_names_a_checkout_that_held_back_and_a_mode_that_asked(tmp_path):
    """js/agent.js autoAnswers; a budget ask in permission mode default is neither a hold nor a mode ask."""
    rule = "the profile does not allow it: in Claude Code's permission mode {} the mode allows a start only from a "
    held = {
        "mode": "auto",
        "decision": "deny",
        "permission_mode": "auto",
        "why": rule.format("auto") + "clean checkout on origin/main, and HEAD is not on origin/main.",
    }
    held_default = {
        **held,
        "decision": "ask",
        "permission_mode": "default",
        "why": rule.format("default") + "clean checkout on origin/main, and the checkout has a changed file (x.py).",
    }
    old = {
        "mode": "auto",
        "decision": "ask",
        "permission_mode": "auto",
        "why": "only in Claude Code's permission mode default, and this call has the permission mode auto",
    }
    edits = {
        "mode": "auto",
        "decision": "ask",
        "permission_mode": "acceptEdits",
        "why": "not in permission mode default",
    }
    budget = {"mode": "auto", "decision": "ask", "permission_mode": "default", "why": "the session budget is used up"}
    cases = [[old, old, held], [edits, edits, edits], [old, old, old], [budget, budget, budget], [budget, held_default]]
    script = tmp_path / "agent.mjs"
    script.write_text(AGENT_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "agent.js")],
        input=json.dumps(cases),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    dirty, asked, before, budgeted, in_default = json.loads(r.stdout)
    assert dirty["held"] == {"decision": "deny", "mode": "auto", "cause": "HEAD is not on origin/main"}
    assert dirty["allAsk"] is True  # the old asks count as the permission mode's
    assert in_default["held"] == {
        "decision": "ask",
        "mode": "default",
        "cause": "the checkout has a changed file (x.py)",
    }
    assert asked == {"n": 3, "allAsk": True, "held": None} and before["allAsk"] is True and before["held"] is None
    assert budgeted == {"n": 3, "allAsk": False, "held": None}


AGENT_MASK_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("// --- What the page masks"), js.indexOf("// --- What the auto mode's newest answers say"));
const [maskCmd, maskWhy] = new Function(`${part}; return [maskCmd, maskWhy];`)();
const [cmds, whys] = JSON.parse(fs.readFileSync(0, "utf8"));
console.log(JSON.stringify([cmds.map((c) => [maskCmd(c, false), maskCmd(c, true)]),
  whys.map(([w, c]) => [maskWhy(w, c, false), maskWhy(w, c, true)])]));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_agent_guard_page_masks_profile_names_and_local_paths_until_asked(tmp_path):
    """js/agent.js maskCmd and maskWhy: S3 locations and checkout paths stay; a reason masks its command's profiles."""
    mac = "/Users/" + "alice"  # a made-up home, split so that the repository's home-path scan does not take it
    cmds = {
        "pai launch transfer --region us-east-2 --profile my-admin --clips ~/Documents/a.mp4": (
            "pai launch transfer --region us-east-2 --profile … --clips ~/…"
        ),
        "AWS_PROFILE=dev pai status --profile='prod one'": "AWS_PROFILE=… pai status --profile=…",
        "cat '/private/tmp/a b/c' /tmp/x /var/folders/ab/T/y \"~/my dir/z\"": "cat '<tmp>/…' <tmp>/… <tmp>/… \"~/…\"",
        "aws s3 cp s3://bucket/tmp/x - --value file:///dev/stdin": "aws s3 cp s3://bucket/tmp/x - --value file:///dev/stdin",
        "Edit tools/agent_guard.py ./tmp/x": "Edit tools/agent_guard.py ./tmp/x",
        f"cat {mac}/a.mp4 --out=/home/bob '{mac}/my dir/x'": "cat ~/… --out=~/… '~/…'",
        "pai status '--profile=prod one' 'AWS_PROFILE=a b'": "pai status '--profile=…' 'AWS_PROFILE=…'",
    }
    cmd = "pai launch transfer --profile my-admin --yes"
    whys = {
        "--profile selects an AWS account that the profile does not bind": (
            "--profile selects an AWS account that the profile does not bind"
        ),
        "the region us-east-2; --profile my-admin selects the account": "the region us-east-2; --profile … selects the account",
        "the checkout ~/Documents/Work/x has a changed file (x.py)": "the checkout ~/… has a changed file (x.py)",
        "the profile lists no command for `pai my-admin`": "the profile lists no command for `pai my-admin`",
        f"the profile {mac}/.config/pai/profile.json is a link": "the profile ~/… is a link",
        # in a sentence the value ends at a ":", ",", ";" or ")"
        "--profile=my-admin: not in the profile": "--profile=…: not in the profile",
        "with --profile my-admin, the region": "with --profile …, the region",
        "(AWS_PROFILE=my-admin) selects the account": "(AWS_PROFILE=…) selects the account",
    }
    script = tmp_path / "agent_mask.mjs"
    script.write_text(AGENT_MASK_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "agent.js")],
        input=json.dumps([list(cmds), [[w, cmd] for w in whys]]),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr
    got_cmds, got_whys = json.loads(r.stdout)
    assert [m for m, _ in got_cmds] == list(cmds.values())
    assert [f for _, f in got_cmds] == list(cmds)  # Show full commands: as logged
    assert [m for m, _ in got_whys] == list(whys.values())
    assert [f for _, f in got_whys] == list(whys)


AGENT_NAME_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("const cmdName = "), js.indexOf("const auditCmd = "));
const okTime = (iso) => !!iso && !Number.isNaN(Date.parse(iso));
const {cmdName, cmdNames} = new Function("okTime", `${part}; return {cmdName, cmdNames};`)(okTime);
const same = ["2026-01-02T03:04:05.100Z", "2026-01-02T03:04:05.900Z", "2026-01-02T03:04:06.000Z"].map((time) => ({time}));
console.log(JSON.stringify([["2026-01-02T03:04:05.678Z", "not a time", null].map(cmdName), cmdNames(same)]));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_each_audit_row_s_show_all_names_its_time(tmp_path):
    # js/agent.js cmdName: so a screen reader tells the buttons apart; rows of one second add their place
    script = tmp_path / "agent_name.mjs"
    script.write_text(AGENT_NAME_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "agent.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    names, same = json.loads(r.stdout)
    assert names == ["the command of 2026-01-02 03:04:05 UTC", "the command", "the command"]
    assert same == [
        "the command of 2026-01-02 03:04:05 UTC, 1 of 2",
        "the command of 2026-01-02 03:04:05 UTC, 2 of 2",
        "the command of 2026-01-02 03:04:06 UTC",
    ]


AGENT_START_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const part = js.slice(js.indexOf("const startProfile = "), js.indexOf("// The first prompt"));
const [startProfile, startLines] = new Function(`${part}; return [startProfile, startLines];`)();
const p = [{dotenv_profile: "op-env", aws_profile: "op-dev"}, {dotenv_profile: null, aws_profile: "op-dev"},
  {dotenv_profile: null, aws_profile: null}].map(startProfile);
console.log(JSON.stringify([p, startLines("op-dev"), startLines(null)]));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_each_agent_start_line_sets_the_aws_profile_of_dotenv(tmp_path):
    # in auto mode the guard starts nothing alone when .env sets another AWS_PROFILE than the agent's
    script = tmp_path / "agent_start.mjs"
    script.write_text(AGENT_START_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "agent.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    picked, named, bare = json.loads(r.stdout)
    assert picked == ["op-env", "op-dev", None]
    assert [x for _, x in named["claude"]] == [
        "AWS_PROFILE=op-dev PAI_AGENT_GUARD=auto claude",
        "AWS_PROFILE=op-dev PAI_AGENT_GUARD=ask claude",
        "AWS_PROFILE=op-dev claude",
    ]
    assert named["codex"] == [
        ["auto", "AWS_PROFILE=op-dev PAI_AGENT_GUARD=auto codex"],
        ["on", "AWS_PROFILE=op-dev codex"],
    ]
    assert named["kiro"] == "AWS_PROFILE=op-dev kiro-cli chat"
    # no profile known: a line of auto mode still shows that it needs one
    auto = "AWS_PROFILE=<profile> PAI_AGENT_GUARD=auto"
    assert [x for _, x in bare["claude"]] == [f"{auto} claude", "PAI_AGENT_GUARD=ask claude", "claude"]
    assert bare["codex"] == [["auto", f"{auto} codex"], ["on", "codex"]]
    assert bare["kiro"] == "kiro-cli chat"


def test_the_controls_on_a_line_of_text_are_24_px_targets():
    # WCAG 2.5.8; a negative margin as large as the padding keeps the line where it was
    css = (ui.STATIC / "app.css").read_text()
    rule = lambda sel: re.search(re.escape(sel) + r"\s*\{([^}]*)\}", css).group(1)  # noqa: E731
    assert "min-height: 24px" in rule("details > summary")
    links = rule("a.id-link, :is(a, button).attn-stage, a.mono")
    assert "padding-block: 3px" in links and "margin-block: -3px" in links
    copy = rule(".idbox-copy .quiet, .fact-copy .quiet, .clamp-tools .quiet")
    assert "height: 24px" in copy and "margin-block: -2px" in copy
    # the Copy on a run list's 16 px sub-line too: next to its ID link no 24 px spacing circle fits
    sub = rule(".cell-sub:is(.mono, .run-drive) .idbox-copy .quiet")
    assert "height: 24px" in sub and "margin-block: -4px" in sub
    # Drives (a button in the stage link's look) keeps that padding: its own rule resets only the sides
    assert "padding-inline: 0" in rule("button.attn-jump") and "padding: 0" not in rule("button.attn-jump")


BENCH_FORM_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const at = js.indexOf("const PCT_MEASURES");
const numFormat = new Function(`${js.slice(at, js.indexOf("const RAW =", at))}; return numFormat;`)();
const v = (mean, lower95, upper95) => ({mean, lower95, upper95});
const rows = [{values: {collision_at_fault: v(0.125, 0.02242, 0.4709), progress: v(0.8333, 0.756, 0.909),
  jerk: v(12.3456, 3.1, 20.25)}}, {values: {}}];
const [a, p, j] = [["collision_at_fault", "event"], ["progress", "continuous"], ["jerk", "continuous"]]
  .map(([metric, kind]) => numFormat({metric, kind}, rows));
console.log(JSON.stringify([a.one(0.125), a.span(0.02242, 0.4709), p.one(0.8333), j.one(12.3456), j.span(3.1, 20.25),
  j.one(null)]));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_bench_measure_shows_one_form_per_column(tmp_path):
    # js/bench.js numFormat: shares as % with one decimal; else 4 figures for the column's largest value
    script = tmp_path / "bench_form.mjs"
    script.write_text(BENCH_FORM_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "bench.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    pct = "\u00a0%"  # a no-break space: the unit never starts a line
    assert json.loads(r.stdout) == [f"12.5{pct}", f"2.2–47.1{pct}", f"83.3{pct}", "12.35", "3.10–20.25", "—"]


BENCH_GLANCE_JS = r"""
import fs from "node:fs";
const js = fs.readFileSync(process.argv[2], "utf8");
const at = js.indexOf("const VS_REF");
const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
const [vsRef, tallySay, oneRunRef] = new Function("plural",
  `${js.slice(at, js.indexOf("// The board at a glance", at))}; return [vsRef, tallySay, oneRunRef];`)(plural);
const one = (mean) => ({n: null, mean, lower95: null, upper95: null});
const ci = (mean, lower95, upper95) => ({n: 20, mean, lower95, upper95});
const hi = {direction: "higher"};
const run = {rows: [{subject: "baseline", reference: true}, {subject: "finetuned", reference: true}]};
const runs = {rows: [{subject: "x", reference: true}, {subject: "x", reference: false}]};
console.log(JSON.stringify({refs: oneRunRef(run).rows.map((r) => r.reference), kept: oneRunRef(runs) === runs,
  states: [vsRef(hi, one(0.66), one(0.55)), vsRef(hi, one(0.15), one(0.18)), vsRef(hi, one(0.2), one(0.2)),
    vsRef(hi, ci(0.8, 0.75, 0.85), ci(0.5, 0.45, 0.55)), vsRef(hi, ci(0.52, 0.4, 0.6), ci(0.5, 0.45, 0.55))],
  said: tallySay(["oneBetter", "oneBetter", "oneWorse"])}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_a_bench_board_of_one_run_compares_its_subjects_with_the_first(tmp_path):
    # the server marks every row of one run the reference; only intervals that do not overlap give Better or Worse
    script = tmp_path / "bench_glance.mjs"
    script.write_text(BENCH_GLANCE_JS)
    r = subprocess.run(
        ["node", str(script), str(ui.STATIC / "js" / "bench.js")], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == {
        "refs": [True, False],
        "kept": True,
        "states": ["oneBetter", "oneWorse", "same", "better", "even"],
        "said": "better on 2 and worse on 1 of 3 measures, one value per run with no interval",
    }
