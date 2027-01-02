"""Repository hygiene: no account IDs, internal hostnames, secrets or resource IDs in tracked files. Fix the file,
do not widen an allowlist, unless the value is a documented placeholder. Unmatched private identifiers go in
PAI_SCRUB_IDENTIFIERS (comma-separated) or tests/.scrub_identifiers.json (a gitignored JSON list of strings)."""

from __future__ import annotations

import ast
import fnmatch
import functools
import json
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

import cfn
from helpers import code_only, source_tree_args, tracked_files
from stacks import build_info, pins

ROOT = cfn.REPO_ROOT
SELF = Path(__file__).resolve()

# documented placeholders: the AWS docs example account and the all-zero and all-one IDs
ALLOWED_ACCOUNT_IDS = {"123456789012", "000000000000", "111111111111"}
ALLOWED_INSTANCE_IDS = {"i-0123456789abcdef0", "i-1234567890abcdef0"}

# cdk.context.json, the CDK CLI's untracked cache, holds the deploying accounts: a local copy is exempt.
EXEMPT = {".gitignore", "cdk.context.json"}

PATTERNS = {
    "AWS account ID": re.compile(r"(?<![\w.-])\d{12}(?![\w])"),
    # the internal domain suffixes, and every host under amazon.com but the public AWS ones (_allowed)
    "internal hostname": re.compile(
        r"\b[\w.-]*\.(?:aws\.dev|a2z\.com|amazon\.com\.internal)\b"
        r"|\b[\w.-]+\.amazon\.com\b"
        r"|\bgitlab\.[\w.-]*amazon[\w.-]*\b",
        re.I,
    ),
    "AWS access key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "AWS secret key assignment": re.compile(r"aws_secret_access_key\s*[=:]\s*['\"]?[A-Za-z0-9/+=]{40}"),
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    "NGC / NVIDIA API key": re.compile(r"\bnvapi-[A-Za-z0-9_-]{20,}\b"),
    "GitHub token": re.compile(r"\b(?:ghp|gho|ghs|github_pat)_[A-Za-z0-9_]{20,}\b"),
    "Slack token": re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    # the image and host users' homes. flashdreams is the OmniDreams renderer image's non-root user.
    "local home path": re.compile(
        r"/Users/[a-z][\w.-]+/|/home/(?!ubuntu/|ec2-user/|runner/|flashdreams/)[a-z][\w.-]+/"
    ),
    "EC2 instance ID": re.compile(r"\bi-[0-9a-f]{17}\b"),
    "generated bucket name": re.compile(r"\b(?:pipelineingest|physicalaibase)-[a-z]+[0-9a-f]{8}-[a-z0-9]{8,}\b"),
    # the account ID scan does not see an ID between hyphens (docs/naming-conventions.md)
    "bucket name with an account ID": re.compile(r"\bpai-auto-[a-z0-9-]*?-\d{12}(?!\w)"),
}

_BINARY = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".zip", ".gz", ".mp4", ".usdz", ".drawio"}


def _tracked() -> list[str]:
    """Scan the index or the contents of a source archive."""
    paths = tracked_files()
    assert paths, "no source files to check"
    return paths


def _text(rel: str) -> str | None:
    p = ROOT / rel
    if p.suffix.lower() in _BINARY or not p.is_file():
        return None
    data = p.read_bytes()
    if b"\0" in data[:8192]:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _private_identifiers() -> list[str]:
    vals = [v.strip() for v in os.environ.get("PAI_SCRUB_IDENTIFIERS", "").split(",")]
    side = Path(__file__).resolve().parent / ".scrub_identifiers.json"
    if side.is_file():
        try:
            data = json.loads(side.read_text())
        except ValueError as e:  # a broken sidecar must not silently disable the check
            pytest.fail(f"{side.name} is not valid JSON: {e}")
        if not isinstance(data, list):
            pytest.fail(f"{side.name} must be a JSON list of strings")
        vals += [str(v) for v in data]
    return sorted({v for v in vals if len(v) >= 2})


def _allowed(label: str, match: str) -> bool:
    if label == "AWS account ID":
        return match in ALLOWED_ACCOUNT_IDS
    if label == "bucket name with an account ID":
        return match[-12:] in ALLOWED_ACCOUNT_IDS
    if label == "EC2 instance ID":
        return match in ALLOWED_INSTANCE_IDS
    if label == "internal hostname":  # the public AWS sites and the shop
        host = match.lower()
        return host in {"aws.amazon.com", "www.amazon.com"} or host.endswith(".aws.amazon.com")
    return False


def scan(files: list[str], extra: list[str]) -> dict[str, list[str]]:
    hits: dict[str, list[str]] = {}
    for rel in files:
        if rel in EXEMPT or (ROOT / rel).resolve() == SELF:
            continue
        text = _text(rel)
        if text is None:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            for label, pat in PATTERNS.items():
                for m in pat.finditer(line):
                    if not _allowed(label, m.group(0)):
                        hits.setdefault(label, []).append(f"{rel}:{n}")
            for ident in extra:
                if ident.lower() in line.lower():
                    hits.setdefault("private identifier (configured)", []).append(f"{rel}:{n}")
    return hits


def test_no_sensitive_values_in_tracked_files():
    hits = scan(_tracked(), _private_identifiers())
    if hits:
        lines = ["Sensitive values in tracked files (replace with placeholders such as <ACCOUNT_ID>):"]
        for label, where in sorted(hits.items()):
            lines.append(f"  {label}:")
            lines += [f"    - {w}" for w in where[:30]]
        pytest.fail("\n".join(lines))


def test_cdk_context_is_not_tracked():
    """The CDK CLI's cache carries account IDs."""
    tracked = subprocess.run(
        ["git", *source_tree_args(), "ls-files", "--error-unmatch", "cdk.context.json"], cwd=ROOT, capture_output=True
    )
    assert tracked.returncode != 0, "cdk.context.json is tracked (git rm --cached cdk.context.json)"
    ignored = subprocess.run(["git", *source_tree_args(), "check-ignore", "-q", "cdk.context.json"], cwd=ROOT)
    assert ignored.returncode == 0, "cdk.context.json must be gitignored"


@pytest.mark.parametrize(
    "path",
    [
        "tests/.scrub_identifiers.json",
        # pai desktop pull's default DEST: a desktop's untracked files and diff must not reach a commit
        "desktop-workspace/i-x/untracked.tgz",
    ],
)
def test_local_copies_are_ignored(path):
    r = subprocess.run(["git", *source_tree_args(), "check-ignore", "-q", path], cwd=ROOT)
    assert r.returncode == 0, f"{path} must be gitignored"


def test_bin_scripts_are_executable_in_git():
    """The CLI runs bin/*.sh directly: a script committed as 100644 fails with exit 126."""
    if not (ROOT / ".git").exists():
        scripts = tracked_files(":(glob)bin/*.sh")
        assert scripts and all(os.access(ROOT / p, os.X_OK) for p in scripts), "bin/*.sh must be executable"
        return
    r = subprocess.run(
        ["git", "ls-files", "-s", "--", ":(glob)bin/*.sh"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    assert r.stdout, "no bin/*.sh in the git index"
    modes = {line.split("\t", 1)[1]: line.split()[0] for line in r.stdout.splitlines()}
    assert [p for p, mode in sorted(modes.items()) if mode != "100755"] == [], "git update-index --chmod=+x <path>"


# --- the scanner itself -----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "label,sample",
    [
        ("AWS account ID", "arn:aws:iam::" + "4" * 12 + ":role/x"),
        ("internal hostname", "https://repo" + ".aws.dev/someone/repo"),
        ("internal hostname", "see https://x" + ".amazon.com/page"),
        ("AWS access key", "AKIA" + "ABCDEFGHIJKLMNOP"),
        ("Hugging Face token", "hf_" + "a" * 34),
        ("private key", "-----BEGIN RSA " + "PRIVATE KEY-----"),
        ("local home path", "/Users/" + "someone/repo"),
        (
            "EC2 instance ID",
            "i-" + "0a1b2c3d4e5f60718",  # pragma: allowlist secret  a made-up instance ID, the sample of the check
        ),
        ("generated bucket name", "pipelineingest-" + "datalakee1234567-abcdefghijkl"),
        ("bucket name with an account ID", "s3://pai-auto-datalake-" + "4" * 12 + "-us-east-2/raw/"),
    ],
)
def test_scanner_catches(label, sample):
    assert any(m and not _allowed(label, m.group(0)) for m in [PATTERNS[label].search(sample)]), sample


@pytest.mark.parametrize(
    "sample",
    [
        "arn:aws:iam::123456789012:role/x",
        "https://docs.aws.amazon.com/cli/",
        "/home/ubuntu/bench.log",
        "i-0123456789abcdef0",
        "nvcr.io/nvidia/pytorch:25.10-py3",
        "sha256:" + "ab" * 32,
        "ALPASIM_REF=affc2eab209fa43bdfa2f26c0f8d437922d78a68",
        "pai-auto-datalake-123456789012-us-east-2-an",
    ],
)
def test_scanner_allows(sample):
    for label, pat in PATTERNS.items():
        for m in pat.finditer(sample):
            assert _allowed(label, m.group(0)), f"{label} false positive on {sample!r}"


# --- licence guards (THIRD_PARTY_LICENSES.md) --------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _tracked_text() -> tuple[tuple[str, str], ...]:
    """(path, text) of each tracked text file but this one, cached."""
    out = []
    for rel in _tracked():
        if (ROOT / rel).resolve() == SELF:
            continue
        text = _text(rel)
        if text is not None:
            out.append((rel, text))
    return tuple(out)


def test_cosmos_guardrails_are_never_disabled():
    """The Cosmos guardrails stay on (NVIDIA Open Model License)."""
    bad = re.compile(r"disable[_-]guardrail|guardrail[_-]bypass|--no[_-]guardrail", re.I)
    # the Transfer runners' refusal test of DISABLE_GUARDRAIL(S) is the one allowed mention
    refusal = re.compile(r'\[ -[zn] "\$\{DISABLE_GUARDRAIL:-\}\$\{DISABLE_GUARDRAILS:-\}" \]')
    hits = [
        rel
        for rel, text in _tracked_text()
        if rel.endswith((".sh", ".py", ".json", ".yaml", ".yml", ".env")) and bad.search(refusal.sub("", text))
    ]
    assert not hits, f"guardrail bypass in {hits}"
    # tests/ builds files with guardrails off as fail-closed fixtures, so it is not scanned
    off = re.compile(r"""guardrails["']?\s*[:=]\s*(false|0)\b""", re.I)
    hits = [
        rel
        for rel, text in _tracked_text()
        if rel.endswith((".sh", ".py", ".json", ".yaml", ".yml", ".env"))
        and not rel.startswith("tests/")
        and off.search(text)
    ]
    assert not hits, f"guardrails turned off in {hits}"


# Where the HF token may enter an environment: hf_token.sh exports it, the others pass it on by name. Curator gets
# it only in its 0600 config file (test_hardening.py).
HF_TOKEN_HANDOFFS = {
    ("scripts/hf_token.sh", "assign"),
    ("scripts/hf_token.sh", "export"),
    ("scripts/run_alpasim.sh", "environments"),  # the built-in AlpaSim drivers (gated Cosmos Reason)
    ("scripts/desktop/bin/alpasim-drive", "environments"),
    ("scripts/desktop_setup.sh", "preserve-env"),  # AlpaSim's setup_local_env.sh as ubuntu
}
_HF = r"(?:HF_TOKEN|HUGGING_FACE_HUB_TOKEN)\b"
_HF_ENV = {
    "export": re.compile(rf"\bexport\b[^;&|\n]*\b{_HF}"),
    "assign": re.compile(r"(?<![\w$.{-])(?:HF_TOKEN|HUGGING_FACE_HUB_TOKEN)="),  # also an env prefix
    "-e": re.compile(rf"(?:^|\s)(?:-e|--env)[ =]{_HF}"),
    "preserve-env": re.compile(rf"--preserve-env=[\w,]*\b{_HF}"),
    "environments": re.compile(rf"environments=\[[^\]]*\b{_HF}"),
    "ssm": re.compile(r"get-parameter[^\n]*/pai-auto/hf-token\b|/pai-auto/hf-token\b[^\n]*--with-decryption"),
}


def _hf_token_uses(text: str) -> set[str]:
    code = code_only(text)
    return {kind for kind, rx in _HF_ENV.items() if rx.search(code)}


def test_the_hf_token_enters_only_the_listed_environments():
    """Only scripts/hf_token.sh reads /pai-auto/hf-token. Only HF_TOKEN_HANDOFFS pass the token on."""
    for sample, kind in (
        ("export HF_TOKEN=$(aws ssm get-parameter --name x)", "export"),
        ('export HF_TOKEN HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"', "export"),
        ('snap=$(HF_TOKEN="$tok" uvx python -c x)', "assign"),
        ("docker run -e HF_TOKEN img", "-e"),
        ("sudo --preserve-env=HF_TOKEN docker run", "preserve-env"),
        ('WIZ_ARGS+=("++services.driver.environments=[HF_TOKEN]")', "environments"),
        ("aws ssm get-parameter --name /pai-auto/hf-token --with-decryption", "ssm"),
    ):
        assert kind in _hf_token_uses(sample), sample
    for sample in (
        'HF_TOKEN_PATH="$HOME/.cache/huggingface/token"',
        "env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN cmd",
        "unset HF_TOKEN HUGGING_FACE_HUB_TOKEN",
        'echo "${HF_TOKEN-unset}"',
        "export HF_TOKEN_PATH=/x",
    ):
        assert not _hf_token_uses(sample), sample
    found = set()
    # what runs on the GPU hosts, Batch, HyperPod and the desktop (bin/ is the operator's)
    for rel, text in _tracked_text():
        if rel.startswith(("scripts/", "containers/")) and (
            rel.endswith(".sh") or rel.startswith("scripts/desktop/bin/")
        ):
            found |= {(rel, kind) for kind in _hf_token_uses(text)}
        elif rel.startswith(("scripts/", "containers/", "bin/", "pipeline_cli/")) and rel.endswith(".py"):
            assert "/pai-auto/hf-token" not in text, rel
    assert found == HF_TOKEN_HANDOFFS, sorted(found ^ HF_TOKEN_HANDOFFS)


def test_ngc_images_are_not_mirrored():
    """NGC images are pulled at run time only. Their removal before an AMI: tests/test_desktop_tools.py."""
    for rel, text in _tracked_text():
        if not rel.endswith((".sh", ".py")):
            continue
        for line in text.splitlines():
            if re.search(r"docker\s+(tag|push)\b", line) and "nvcr.io" in line:
                pytest.fail(f"{rel}: re-tags or pushes an NGC image: {line.strip()}")


def test_third_party_licenses_lists_what_the_code_fetches():
    doc = (ROOT / "THIRD_PARTY_LICENSES.md").read_text().lower()
    fetched = set()
    for rel, text in _tracked_text():
        if rel.endswith((".sh", ".py")) and not rel.startswith("tests/"):
            fetched |= set(re.findall(r"\bnvidia/(?:Cosmos|Alpamayo|PhysicalAI)[\w.-]*", text))
            # the Git LFS spec URL (git-lfs.github.com/spec/v1) names no repository
            fetched |= {
                re.sub(r"\.git$", "", m) for m in re.findall(r"(?<!git-lfs\.)github\.com/([\w-]+/[\w.-]+)", text)
            }
            fetched |= set(re.findall(r"nvcr\.io/nvidia/[\w-]+(?:/[\w-]+)?", text))
    missing = sorted(f for f in fetched if f.lower() not in doc)
    assert not missing, f"add to THIRD_PARTY_LICENSES.md: {missing}"


# Written out, not read from the root NOTICE, so that a NOTICE and its root entry cannot both go unnoticed
NOTICE_REQUIRED = {
    "scripts",  # map_check.py: AlpaSim's route rule and trajdata's OpenDRIVE reading
    "scripts/patches",  # the AlpaSim patches
    "scripts/autolabel",  # OpenPCDet's config format and shims
    "scripts/transfer_ncore",  # the NCore SDK and the NCore clips' terms
    "scripts/desktop",  # the console session of sample-remote-aws-development-station
    "scripts/alpamayo_export",  # pai_action_loop.cpp from TensorRT Edge-LLM
    "scripts/omnidreams_renderer",  # the Dockerfile, from FlashDreams'
    "scripts/alpasim_prompts",  # the world-model renderers' prompts, from AlpaSim
    "scripts/transfer_presets",  # the negative prompt, from Cosmos Transfer 2.5
    "containers/search",  # metrics_calculator.py from Cosmos Dataset Search
    "containers/search_runtime",  # an unmodified BERT config.json
    "bin/pipeline-ui",  # the bundled Chart.js, Cytoscape.js, cytoscape-dagre, dagre and IBM Plex
}


def _notice_dirs() -> list[str]:
    """Directories listed under "Code adapted from other projects" in the root NOTICE (lines "- <dir>/NOTICE")."""
    text = (ROOT / "NOTICE").read_text()
    section = text.split("Code adapted from other projects", 1)[1]
    return re.findall(r"^- (\S+)/NOTICE$", section, re.M)


def test_every_directory_in_the_root_notice_has_its_own_notice():
    """Each NOTICE follows the format of aws-samples/sample-the-physical-ai-toolchain-on-aws."""
    dirs = _notice_dirs()
    licences = (ROOT / "THIRD_PARTY_LICENSES.md").read_text()
    tracked = set(_tracked())
    for d in sorted(NOTICE_REQUIRED):
        assert f"{d}/NOTICE" in tracked and d in dirs, f"{d} holds code of other projects: its NOTICE and a root entry"
    notices = sorted(f.rsplit("/", 1)[0] for f in tracked if f.endswith("/NOTICE"))
    assert notices == sorted(dirs), "every per-directory NOTICE is listed in the root NOTICE, and only those"
    for d in dirs:
        text = (ROOT / d / "NOTICE").read_text()
        assert "Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved." in text, d
        assert "This component integrates or adapts code from the following projects:" in text, d
        assert re.search(r"^- .+ \(https://github\.com/[\w.-]+/[\w.-]+\)$", text, re.M), f"{d}/NOTICE: no project URL"
        assert f"]({d}/NOTICE)" in licences, f"THIRD_PARTY_LICENSES.md does not link {d}/NOTICE"


def test_apache_licensed_files_come_with_the_licence_text():
    """Apache-2.0 section 4(a). The NOTICE nearest to each such file points to LICENSES/Apache-2.0.txt."""
    text = (ROOT / "LICENSES/Apache-2.0.txt").read_text()
    assert text.lstrip().startswith("Apache License\n") and "END OF TERMS AND CONDITIONS" in text
    for rel, body in _tracked_text():
        if rel.startswith(("tests/", "docs/")) or "SPDX-License-Identifier: Apache-2.0" not in body:
            continue
        d = (ROOT / rel).parent
        while not (d / "NOTICE").is_file():
            d = d.parent
        assert "LICENSES/Apache-2.0.txt" in (d / "NOTICE").read_text(), (rel, d)


def test_map_check_keeps_nvidias_copyright_line():
    """Apache-2.0 section 4(c): it adapts AlpaSim code, so it keeps the copyright line of AlpaSim's files."""
    head = (ROOT / "scripts/map_check.py").read_text().splitlines()[:4]
    assert "# Copyright (c) 2025-2026 NVIDIA Corporation" in "\n".join(head)


def test_licence_notices_cite_their_sources():
    """The attributions that the model licences require."""
    text = (ROOT / "NOTICE").read_text()
    for needle in (
        "Built on NVIDIA Cosmos",
        "nvidia-open-model-license",
        "RESEARCH-ONLY RAIL-M",
        "valeoai/VideoActionModel/blob/v1.0.0/LICENSE_MODEL",
        # the Alpamayo (1) and Alpamayo (1.5) cards: the licence first
        "weights are released under the OpenMDW-1.1 license",
        "non-commercial use",  # and the cards' own line, quoted
        "openmdw.ai/license/1-1",
        "Licensed by NVIDIA Corporation under the NVIDIA Open Model License",
    ):
        assert needle in text, needle
    doc = (ROOT / "THIRD_PARTY_LICENSES.md").read_text()
    assert re.search(r"checked (?:on )?\d{4}-\d{2}-\d{2}", doc), "THIRD_PARTY_LICENSES.md: no licence check date"
    for section in (
        "## 1. Upstream code repositories",
        "## 2. Models, datasets & container images",
        "## 3. Python / pip dependencies",
        "## 4. Other installed tools",
    ):
        assert section in doc, section
    # each table row has a source: an https URL, a pointer to another section, or UNVERIFIED
    for line in doc.splitlines():
        if line.startswith("| ") and not line.startswith(("| Component", "| Artifact", "| Tool", "| Package", "|---")):
            assert "https://" in line or "§1" in line or "§2" in line or "UNVERIFIED" in line, line[:120]


# --- Infrastructure is managed by CDK only (docs/infra-ownership.md) ---------------------------------------
# Scripts run workloads and move data, never change infrastructure. A new write call fails: move the resource into
# its CDK stack. List only a workload, runtime artifact, hand-set secret or teardown step, also in the doc.
INFRA_SCAN_DIRS = ("bin/", "scripts/", "containers/", "pipeline_cli/")
INFRA_WRITE_VERB = re.compile(
    r"^(create|put|update|modify|delete|authorize|revoke|attach|detach|associate|disassociate|register|deregister|"
    r"enable|disable|tag|untag|set|add|remove|import|replace|activate|purchase|apply|reset|restore|copy|schedule|"
    r"batch-(?!get|describe))(-|$)"
)
# aws [--global-option [value]]… <service> <verb>
_AWS_CLI = re.compile(r"(?<![\w-])aws((?:\s+--[\w-]+(?:[ =](?!-)\S+)?)*)\s+([a-z0-9-]+)\s+([a-z0-9-]+)")
_AWS_PY_CLI = re.compile(r"""\baws\(\s*["']([a-z0-9-]+)["']\s*,\s*["']([a-z0-9-]+)["']""")  # aws("s3api", …) helpers
_SDK_WRITE = re.compile(
    r"\.((?:create|put|update|modify|delete|authorize|revoke|attach|detach|tag|register|"
    r"deregister|enable|disable|associate)_[a-z_]+)\("
)
_SDK_FILE = re.compile(r"\bimport (boto3|pyiceberg)\b|\bfrom (boto3|pyiceberg)[\w.]* import\b")
# Object / index data, not infrastructure (any file)
DATA_PLANE_CALLS = {
    "s3api create-multipart-upload",
    "s3api complete-multipart-upload",
    "s3api upload-part",
    "s3api put-object",
    "sdk put_object",
    "sdk put_vectors",
    "sdk delete_vectors",
}
NOT_AWS_SERVICES = {"configure"}  # aws configure set: local CLI settings

INFRA_WRITE_ALLOWLIST: dict[tuple[str, str], str] = {
    # the value of a CDK-made secret: values never belong in a template
    ("bin/bootstrap-secrets.sh", "secretsmanager put-secret-value"): "hand-set secret",
    # desktop: its per-launch SecureStrings
    ("scripts/desktop/lib.sh", "ssm put-parameter"): "hand-set secret",
    ("scripts/desktop/lib.sh", "ssm delete-parameter"): "hand-set secret",
    # desktop: its AMI, and the per-launch secrets of a stopped or terminated desktop
    ("bin/desktop.sh", "ssm delete-parameter"): "runtime artifact",
    ("bin/desktop.sh", "ec2 create-image"): "runtime artifact",
    ("bin/desktop.sh", "ssm put-parameter"): "runtime artifact",
    ("bin/desktop.sh", "ec2 deregister-image"): "runtime artifact",
    ("bin/desktop.sh", "ec2 delete-snapshot"): "runtime artifact",
    # desktop: its stopped desktop's instance type, when start-instances has no capacity and TYPES is given
    ("bin/desktop.sh", "ec2 modify-instance-attribute"): "workload",
    # `track ui`: a short-lived MLflow login URL, a credential
    ("bin/track.sh", "sagemaker create-presigned-mlflow-app-url"): "workload",
    # a run tags its own folder's versions with the PII class: object tags
    ("scripts/run_catalog.py", "sdk tag_version"): "runtime artifact",
    # Iceberg tables inside the CDK-made table bucket
    ("containers/lineage/build_lineage.py", "sdk create_namespace"): "runtime artifact",
    ("containers/lineage/build_lineage.py", "sdk create_table"): "runtime artifact",
    # the full-text fields of the CDK-made S3 Vectors index (CloudFormation has no property for them)
    ("containers/search/vector_index.py", "sdk update_metadata_configuration"): "runtime artifact",
    # teardown: what cdk destroy leaves, GuardDuty-made endpoints too
    ("bin/teardown.sh", "ssm delete-parameter"): "teardown",
    ("bin/teardown.sh", "s3api delete-objects"): "teardown",
    ("bin/teardown.sh", "s3api delete-bucket"): "teardown",
    ("bin/teardown.sh", "logs delete-log-group"): "teardown",
    ("bin/teardown.sh", "s3tables delete-table"): "teardown",
    ("bin/teardown.sh", "s3tables delete-namespace"): "teardown",
    ("bin/teardown.sh", "ec2 deregister-image"): "teardown",
    ("bin/teardown.sh", "ec2 delete-snapshot"): "teardown",
    ("bin/teardown.sh", "ec2 delete-vpc-endpoints"): "teardown",
    ("bin/teardown.sh", "ec2 delete-security-group"): "teardown",
    ("bin/teardown.sh", "kms schedule-key-deletion"): "teardown",
}
INFRA_CATEGORIES = {"workload", "runtime artifact", "hand-set secret", "teardown"}


def _code_lines(text: str) -> list[str]:
    """Code lines, continuations joined. Comment lines (usage text) are dropped."""
    return code_only(text.replace("\\\n", " ")).splitlines()


def infra_writes(rel: str, text: str) -> set[str]:
    """'<service> <verb>' of each AWS CLI or SDK write call in one file, without data-plane calls."""
    out = set()
    sdk = rel.endswith(".py") and _SDK_FILE.search(text)
    for line in _code_lines(text):
        for m in _AWS_CLI.finditer(line):
            if m.group(2) not in NOT_AWS_SERVICES and INFRA_WRITE_VERB.match(m.group(3)):
                out.add(f"{m.group(2)} {m.group(3)}")
        for m in _AWS_PY_CLI.finditer(line):
            if INFRA_WRITE_VERB.match(m.group(2)):
                out.add(f"{m.group(1)} {m.group(2)}")
        if sdk:
            out |= {f"sdk {m.group(1)}" for m in _SDK_WRITE.finditer(line)}
    return out - DATA_PLANE_CALLS


def _infra_scan() -> dict[tuple[str, str], None]:
    found = {}
    for rel, text in _tracked_text():
        if rel == "Makefile" or rel.startswith(INFRA_SCAN_DIRS):
            for call in infra_writes(rel, text):
                found[(rel, call)] = None
    return found


def test_no_new_cli_infrastructure_writes():
    found = _infra_scan()
    new = sorted(k for k in found if k not in INFRA_WRITE_ALLOWLIST)
    assert not new, (
        "CLI / SDK infrastructure writes outside the allowlist (move them into a CDK stack; "
        f"docs/infra-ownership.md): {new}"
    )
    stale = sorted(k for k in INFRA_WRITE_ALLOWLIST if k not in found)
    assert not stale, f"allowlist entries no longer in the code (remove them here and in infra-ownership.md): {stale}"
    assert set(INFRA_WRITE_ALLOWLIST.values()) <= INFRA_CATEGORIES


def test_infra_ownership_doc_lists_every_allowed_write():
    doc = (ROOT / "docs/infra-ownership.md").read_text()
    rows = [line for line in doc.splitlines() if line.startswith("|")]
    for (rel, call), category in INFRA_WRITE_ALLOWLIST.items():
        shown = f"`aws {call}`" if not call.startswith("sdk ") else f"`{call[4:]}`"
        assert any(f"`{rel}`" in r and shown in r and category in r for r in rows), (
            f"docs/infra-ownership.md: add a row with `{rel}`, {shown} and the category '{category}'"
        )


def test_instances_launch_from_cdk_launch_templates():
    """The template sets the security group, role, IMDSv2, encryption and guard."""
    for rel, text in _tracked_text():
        if not (rel == "Makefile" or rel.startswith(INFRA_SCAN_DIRS)):
            continue
        for line in _code_lines(text):
            if re.search(r"(?<![\w-])aws\b.*\bec2 run-instances\b", line) or re.match(r"\s*run-instances\b", line):
                assert (
                    "--launch-template" in line or "ARGS" in line or "${" in line.split("run-instances", 1)[1][:40]
                ), f"{rel}: run-instances without --launch-template: {line.strip()[:160]}"
                for opt in (
                    "--image-id",
                    "--security-group-ids",
                    "--iam-instance-profile",
                    "--associate-public-ip-address",
                ):
                    assert opt not in line, f"{rel}: run-instances {opt} (use the CDK launch template)"


@pytest.mark.parametrize(
    "sample,want",
    [
        ("aws ec2 create-security-group --group-name x", {"ec2 create-security-group"}),
        ('aws --region "$R" iam put-role-policy --role-name r', {"iam put-role-policy"}),
        (
            "OUT=$(aws ec2 \\\n  authorize-security-group-ingress --group-id sg)",
            {"ec2 authorize-security-group-ingress"},
        ),
        (
            "aws ce update-cost-allocation-tags-status --cost-allocation-tags-status x",
            {"ce update-cost-allocation-tags-status"},
        ),
        ("aws s3 cp a s3://b/c", set()),
        ("aws ec2 run-instances --launch-template LaunchTemplateId=lt", set()),
        ("# aws ec2 create-vpc (usage text)", set()),
        ("aws s3api put-object --bucket b --key k", set()),
        ("run aws kms schedule-key-deletion --key-id k", {"kms schedule-key-deletion"}),
        ("aws codebuild batch-get-builds --ids x", set()),
    ],
)
def test_infra_write_scanner(sample, want):
    assert infra_writes("bin/x.sh", sample) == want


def test_infra_write_scanner_python_sdk():
    src = "import boto3\nc = boto3.client('ec2')\nc.create_security_group(GroupName='x')\ns3.put_object(Bucket='b')\n"
    assert infra_writes("containers/x.py", src) == {"sdk create_security_group"}
    assert infra_writes("scripts/x.py", "w.register_component_writer(X)\n") == set()  # not an AWS SDK file


def test_hf_cli_installs_pin_click():
    """The hf CLI imports click, which typer 0.27 and later do not install."""
    out = subprocess.run(
        [
            "git",
            *source_tree_args(),
            "grep",
            *(["--untracked", "--exclude-standard"] if not (ROOT / ".git").exists() else []),
            "-n",
            "-E",
            r"uvx [^|]*[\"']hf==|huggingface_hub\[([a-z_]+,)*cli[],]",
            "--",
            "scripts",
            "bin",
            "stacks",
            "containers",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert out, "no hf CLI installs found (the grep pattern is stale)"
    bad = [
        l for l in out if f"click=={pins.HF_CLI_CLICK_VERSION}" not in l and "click==$PIN_HF_CLI_CLICK_VERSION" not in l
    ]
    assert not bad, "hf CLI installed without click pin:\n" + "\n".join(bad)


def test_every_asset_excludes_bytecode():
    """Local runs leave bytecode that would change the asset hashes and ship with the code."""
    missing = []
    for path in sorted((ROOT / "stacks").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("asset", "from_asset")
            ):
                continue
            exclude = next((k.value for k in node.keywords if k.arg == "exclude"), None)
            patterns = {e.value for e in exclude.elts} if isinstance(exclude, ast.List) else set()
            if exclude is not None and ast.unparse(exclude) == "list(build_info.SCRIPTS_EXCLUDE)":
                patterns = set(build_info.SCRIPTS_EXCLUDE)  # the Scripts asset: one rule with its digest
            if not (patterns & {"__pycache__", "**/__pycache__"} and "*.pyc" in patterns):
                missing.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert missing == [], f'assets without exclude=["**/__pycache__", "*.pyc"]: {missing}'


# Closed-loop metric values next to their names (AlpaSim / AlpaGym results on PhysicalAI-AV scenes)
_DATASET_METRIC = re.compile(
    r"progress[ =:]+[0-9]\.[0-9]|reward[ =:]+[0-9]|報酬 ?[0-9]|collision[a-z_]*[ =:]+[0-9]"
    r"|off-?road[a-z_]*[ =:]+[0-9]|wrong[-_ ]lane[a-z_]*[ =:]+[0-9]",
    re.I,
)


def test_no_dataset_derived_metric_values_in_tracked_docs():
    """The dataset agreement makes benchmark results NVIDIA Confidential Information: docs state what ran, not the
    scores (THIRD_PARTY_LICENSES.md)."""
    # made-up values, one in each form that the scan must catch
    for sample in ("progress 0.12 vs 0.34", "reward 0.5", "報酬 0.5", "collision_front=0.25", "offroad: 0.5"):
        assert _DATASET_METRIC.search(sample), sample
    hits = [
        f"{rel}:{n}: {line.strip()[:120]}"
        for rel, text in _tracked_text()
        if rel.endswith((".md", ".txt")) or rel == "NOTICE"
        for n, line in enumerate(text.splitlines(), 1)
        if _DATASET_METRIC.search(line)
    ]
    assert not hits, hits


# An amount of money differs by region and account (docs/writing-style.md)
_AMOUNT = r"\d[\d.,]*(?:\s?[–-]\s?\$?\d[\d.,]*)?"
_MONEY = re.compile(
    rf"[~≈]\s?\$\s?\d|\$\d[\d.,]*\s?[–-]\s?\$?\d|\\\$\d"
    rf"|\$\s?{_AMOUNT}\+?\s?(?:/|per |an? |each\b|(?:h|hour|day|month|year|GB|run)\b)"
    rf"|\b(?:about|under|over|at most|up to|around|roughly|costs?|bills?)\s+\$\d"
    r"|\b\d[\d.,]*\s?(?:USD|EUR)\b|\$%[.\d]*[fd]"
    r"|\b(?:tens|hundreds|thousands|a few|few) (?:of )?(?:cents|dollars)\b|\b(?:cents|dollars) (?:a|an|per|each)\b"
    r"|\bcost class\b|\brough(?:ly)? costs?\b|\bbills? cents\b",
    re.I,
)
_NO_MONEY_SCAN = re.compile(r"^tests/|(?:^|/)(?:LICENSES|vendor)/|THIRD_PARTY|NOTICE|lock|\.svg$|\.patch$")


def test_no_amount_of_money_in_tracked_text():
    """Say what bills and while it exists; for an amount, link to the AWS Pricing Calculator."""

    def shell(rel, text):
        return rel.endswith(".sh") or re.match(r"#!.*\b(?:ba)?sh\b", text)

    for sample in ("about $1", "$1–2 a day", "~$50/month", "over $100 a month", "a few dollars", "$30+/h", "2 USD"):
        assert _MONEY.search(sample), sample
    for sample in ("bills by the hour", "budget_usd = <monthly-limit>", "under 10 a month"):
        assert not _MONEY.search(sample), sample
    hits = [
        f"{rel}:{n}: {line.strip()[:120]}"
        for rel, text in _tracked_text()
        if not _NO_MONEY_SCAN.search(rel)
        for n, line in enumerate(text.splitlines(), 1)
        # $1 in a shell script is an argument; an escaped one and $10 are amounts
        if _MONEY.search(re.sub(r"(?<!\\)\$\d(?!\d)", "", line) if shell(rel, text) else line)
    ]
    assert not hits, hits


# PhysicalAI-AV and NuRec outputs must not be redistributed. A new docs/ figure with no dataset output goes into
# DOCS_FIGURES. The one exception is pipeline.gif (THIRD_PARTY_LICENSES.md section 5).
_MEDIA = re.compile(
    r"\.(?:mp4|m4v|mov|avi|mkv|webm|gif|png|jpe?g|webp|usdz?|ply|pcd|la[sz]|npy|npz|parquet|zarr|itar|"
    r"mcap|bag|db3|h5|hdf5|tar|zip|gz)(?:/|$)",
    re.I,
)
DOCS_FIGURES = re.compile(
    r"docs/images/(?:architecture(?:-dark|-data-lake|-gpu|-overview|-loop|-simple)?\.png|pipeline\.gif|flywheel\.png)|"
    r"docs/diagrams/architecture\.drawio"
)
DOCS_MAX_BYTES = 500_000  # the limit of the check-added-large-files hook


def _dataset_media(files: list[tuple[str, int]]) -> list[str]:
    """The paths of media or large files under docs/ or in .kiro/workspace/."""
    return [
        rel
        for rel, size in files
        if rel.startswith(".kiro/workspace/")
        or rel.startswith("docs/")
        and not DOCS_FIGURES.fullmatch(rel)
        and (_MEDIA.search(rel) or size > DOCS_MAX_BYTES)
    ]


def test_no_dataset_media_under_docs_or_in_the_kiro_workspace():
    refused = [
        ("docs/demo-x/clip.mp4", 10),
        ("docs/demo-x/scene.usdz", 10),
        ("docs/demo-x/frame.png", 10),
        ("docs/demo-x/pipeline.gif", 10),
        ("docs/demo-x/points.ply", 10),
        ("docs/demo-x/table.parquet", 10),
        ("docs/demo-x/x.zarr/0.0", 10),
        ("docs/demo-x/scene.itar", 10),
        ("docs/demo-x/notes.md", 600_000),
        ("docs/images/reference-figure.png", 311_493),
        (".kiro/workspace/x/README.md", 10),
    ]
    assert _dataset_media(refused) == [rel for rel, _ in refused]
    assert (
        _dataset_media(
            [
                ("docs/images/architecture-dark.png", 4_643_801),
                ("docs/diagrams/architecture.drawio", 150_271),
                ("docs/overview.md", 40_000),
                ("scripts/x.png", 10),
            ]
        )
        == []
    )
    tracked = [(rel, (ROOT / rel).stat().st_size) for rel in _tracked() if (ROOT / rel).is_file()]
    assert _dataset_media(tracked) == [], "dataset media in docs/ or .kiro/workspace/: remove them (git rm)"


# --- map panels (docs/desktop.md) ------------------------------------------------------------------------------
# a Map panel ("Map!<id>"), rerun's map types, a FiftyOne location field or a Mapbox token
_MAP_PANEL = re.compile(
    r'"Map![^"]*"|\b(?:MapView|GeoPoints|GeoLineStrings|GeoLocation|MAPBOX_TOKEN|'
    r"mapboxAccessToken|LocationFix(?:es)?|GeoJSON)\b"
)


def test_no_shipped_layout_or_dataset_opens_a_map_panel():
    """Each public tile request names the area on screen. Lichtblick and rerun put Foxglove location and GeoJSON
    messages on a map."""
    for sample in (
        '{"configById": {"Map!3kd2": {"layer": "map"}}}',
        "rr.log('drive', rr.GeoPoints(lat_lon=p))",
        'sample["location"] = fo.GeoLocation(point=p)',
        "export MAPBOX_TOKEN=pk.x",
        "from foxglove_schemas_protobuf.LocationFix_pb2 import LocationFix",
        'w.register_schema(name="foxglove.LocationFixes")',
        'schema = "foxglove.GeoJSON"',
    ):
        assert _MAP_PANEL.search(sample), sample
    hits = [
        rel
        for rel, text in _tracked_text()
        if not rel.startswith(("docs/", "tests/")) and not rel.endswith(".md") and _MAP_PANEL.search(text)
    ]
    assert not hits, f"a map panel or map data in {hits}: see docs/desktop.md (Map tiles)"


# Files beyond pins/ and JSON that .ashrc.yaml may name: a marker comment would change deployed code or an image, so
# a redeploy with no change of behaviour.
ASH_CONFIG_DEPLOYED = {"stacks/layout.py", "containers/search_runtime/Dockerfile"}
# The start of the one line that carries the marker. A line number in .ashrc.yaml would move with each line above.
ASH_INLINE_MARKERS = {"pins/pins.toml": "AWSCLI_KEY_FPR = ", "stacks/layout.py": "_CROCKFORD = "}


def test_the_ash_config_suppresses_one_rule_in_files_of_one_kind():
    """.ashrc.yaml (ASH) is for JSON files (no comments), pins/ and ASH_CONFIG_DEPLOYED. Other code takes the
    scanner's marker. Each suppression names a path, one rule and its reason, never a tree or a line."""
    cfg = yaml.safe_load((ROOT / ".ashrc.yaml").read_text())
    # No scanner settings, extends or patch: they could turn a scanner off or read suppressions from another file.
    assert set(cfg) <= {"project_name", "fail_on_unknown_keys", "global_settings"}, set(cfg)
    assert cfg["fail_on_unknown_keys"] is True and set(cfg["global_settings"]) == {"suppressions"}
    tracked = _tracked()
    for path, start in ASH_INLINE_MARKERS.items():
        at = [line for line in (ROOT / path).read_text().splitlines() if line.startswith(start)]
        assert len(at) == 1 and re.search(r"#\s*pragma: allowlist secret\s+\S", at[0]), (path, at)
    for e in cfg["global_settings"]["suppressions"]:
        assert set(e) == {"path", "rule_id", "reason"} and len(e["reason"]) > 40, e
        assert re.fullmatch(r"SECRET-[A-Z0-9-]+|CKV2?_[A-Z]+_\d+", e["rule_id"]), e
        assert e["path"].startswith("pins/") or e["path"].endswith(".json") or e["path"] in ASH_CONFIG_DEPLOYED, e
        files = [f for f in tracked if fnmatch.fnmatchcase(f, e["path"])]
        assert "**" not in e["path"] and files, e
        # ASH matches with fnmatchcase, where * also matches a /: each file sits at the depth of the pattern.
        assert all(f.count("/") == e["path"].count("/") for f in files), (e["path"], files)
        assert len({Path(f).suffix or Path(f).name for f in files}) == 1, (e["path"], files)


def test_bin_scripts_run_the_repos_python_with_the_cli_interpreter():
    """pai sets PYTHON to its own interpreter. A bare python3 on the PATH can be older than tomllib needs (3.11)."""
    bare = re.compile(r'(?<![\w${:."/-])python3(\s+-[IB])*\s+"?(\$[A-Za-z_{}]+/)?[\w./-]*\.py\b')
    found = [
        f"{rel}:{n}: {line.strip()}"
        for rel in tracked_files("bin/*.sh")  # git pathspec: also bin/lib/
        for n, line in enumerate((ROOT / rel).read_text().splitlines(), 1)
        if not line.lstrip().startswith("#") and bare.search(line)
    ]
    assert not found, "\n".join(found)
