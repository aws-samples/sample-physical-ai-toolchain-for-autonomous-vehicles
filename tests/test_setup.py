"""The CLI's `setup` (bin/setup.sh, bin/lib/checklist.py) and parts of `preflight`, offline. A fake net_check.sh
lives only in a copy of the tree."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

import cfn
import pytest
from stacks import pins
from stacks.sfn_runner import stages
from helpers import CLI, CLI_FILES, CONFIG_FILES, checkout_files, cli_command, load_module, write_exe

ROOT = cfn.REPO_ROOT
CL = load_module("checklist", ROOT / "bin/lib/checklist.py")
READ = re.compile(r"^(describe-|list-|get-|head-|batch-get-)")
DEFAULT = [s for s, g in CL.STACK_GATES.items() if not g]

# A deployed default set in us-east-2: the HF secret holds a key, the NGC secret its placeholder. The data-lake fill
# answers only with its FAKE_ variables (FILLED)
SETUP_AWS = r"""
echo "$*" >> "$FAKE_LOG"
opt() { n="$1"; shift; while [ $# -gt 0 ]; do [ "$1" = "$n" ] && { echo "$2"; return; }; shift; done; }
case "$*" in
  "sts get-caller-identity"*) echo "arn:aws:sts::123456789012:assumed-role/Operator/me" ;;
  "cloudformation list-stacks"*) for s in CDKToolkit $STACKS; do printf '%s\tCREATE_COMPLETE\n' "$s"; done ;;
  "ssm describe-parameters"*) echo "/pai-auto/artifacts/bucket"; for p in ${FAKE_PARAMS:-}; do echo "/pai-auto/$p"; done ;;
  "service-quotas get-service-quota"*) echo 64.0 ;;
  "ec2 describe-instance-type-offerings"*) [ -z "${FAKE_NO_OFFERS:-}" ] || exit 254; v="$*"; v="${v##*Values=}"
    for t in $(echo "${v%% *}" | tr , " "); do case " ${FAKE_NOT_OFFERED:-} " in *" $t "*) ;; *) echo "$t" ;; esac; done ;;
  "iam get-role"*) echo "{}" ;;
  "cloudformation describe-stacks"*DataLakeBucket*) echo lake-bucket ;;
  "cloudformation describe-stacks"*ArtifactsBucket*) echo gpu-bucket ;;
  "cloudformation describe-stacks"*StackStatus*) [ -n "${FAKE_STATUS:-}" ] || exit 254
    case " $STACKS " in
      *" $(opt --stack-name "$@") "*) echo CREATE_COMPLETE ;;
      *) echo "An error occurred (ValidationError): Stack with id x does not exist" >&2; exit 254 ;;
    esac ;;
  "cloudformation describe-stack-resources"*NgcApiKey*) echo "arn:aws:secretsmanager:us-east-2:123456789012:secret:NgcApiKey-AbCdEf" ;;
  "cloudformation describe-stack-resources"*LakeHfToken*) [ -n "${FAKE_LAKE_HF:-}" ] || exit 254
    echo "arn:aws:secretsmanager:us-west-2:123456789012:secret:LakeHfToken-AbCdEf" ;;
  "cloudformation describe-stack-resources"*HfToken*) echo "arn:aws:secretsmanager:us-east-2:123456789012:secret:HfToken-AbCdEf" ;;
  "cloudformation describe-stack-resources"*CaptionJobDef*) [ -n "${FAKE_IMAGE:-}" ] || exit 254
    [ "$FAKE_IMAGE" = none ] && echo None || echo "arn:aws:batch:us-west-2:123456789012:job-definition/CaptionJobDef-AbCdEf:3" ;;
  "secretsmanager list-secret-version-ids"*LakeHfToken*) echo "$FAKE_LAKE_HF" ;;
  "secretsmanager list-secret-version-ids"*NgcApiKey*) echo 1 ;;
  "secretsmanager list-secret-version-ids"*) echo 2 ;;
  "s3api list-objects-v2"*) case "$(opt --prefix "$@")" in
      clips/) [ "$(opt --bucket "$@")" = lake-bucket ] && echo clips/d1/front/0.mp4 || echo None ;;
      cache-fill/markers/) [ "$(opt --bucket "$@")" = lake-bucket ] && echo "${FAKE_LAKE_MARKERS:-None}" || echo None ;;
      *) echo None ;;
    esac ;;
  "s3api head-object"*) case " ${FAKE_TAR_KEYS:-} " in
      *" $(opt --key "$@")=1 "*) echo "{}" ;;
      *" $(opt --key "$@")=0 "*) echo "An error occurred (404) when calling the HeadObject operation: Not Found" >&2; exit 254 ;;
      *) exit 254 ;;
    esac ;;
  "batch describe-job-definitions"*) echo "$FAKE_IMAGE_URI" ;;
  "ecr describe-images"*) case "${FAKE_IMAGE:-}" in
      present) echo "${FAKE_IMAGE_URI##*:}" ;;
      missing) echo "An error occurred (ImageNotFoundException) when calling the DescribeImages operation" >&2; exit 254 ;;
      norepo) echo "An error occurred (RepositoryNotFoundException) when calling the DescribeImages operation" >&2; exit 254 ;;
      *) exit 254 ;;
    esac ;;
  "ecr describe-registry"*) [ -n "${FAKE_REPLICATION+x}" ] || exit 254; printf '%s\n' "$FAKE_REPLICATION" ;;
  *) exit 254 ;;
esac
"""
# The whole data-lake fill in us-west-2, the GPU stacks in us-east-2
LAKE = CL._lake_manifest()
KEYS = LAKE["default_models"]
TARS = [LAKE["models"][k]["key"] for k in KEYS]
IMAGE = LAKE["images"]["caption"]
REF = f"{IMAGE['repo']}:{IMAGE['tag']}"
URI = f"123456789012.dkr.ecr.us-west-2.amazonaws.com/{REF}"
LAKE_PARAMS = (
    "lake-cache-fill/project-name",
    "lake-cache-fill/hf-secret-arn",
    "ingest/caption-job-queue",
    "ingest/caption-image-tag",
)
FILLED = {
    "SRC_REGION": "us-west-2",
    "FAKE_STATUS": "1",
    "FAKE_PARAMS": " ".join(LAKE_PARAMS),
    "FAKE_LAKE_HF": "2",
    "FAKE_LAKE_MARKERS": "\t".join(LAKE["models"][k]["marker"] for k in KEYS),
    "FAKE_TAR_KEYS": " ".join(f"{t}=1" for t in TARS),
    "FAKE_IMAGE": "present",
    "FAKE_IMAGE_URI": URI,
}

# The CLI's Python with a fake boto3: HeadBucket's Date header is FAKE_SKEW_S seconds behind this computer's clock
FAKE_PYTHON = r"""
import email.utils, os, runpy, sys, time, types
open(os.environ["FAKE_PY_LOG"], "a").write(" ".join(sys.argv[1:]) + "\n")


class S3:
    def head_bucket(self, Bucket):
        t = time.time() - float(os.environ.get("FAKE_SKEW_S", "0"))
        return {"ResponseMetadata": {"HTTPHeaders": {"date": email.utils.formatdate(t, usegmt=True)}}}


boto3 = types.ModuleType("boto3")
boto3.session = types.SimpleNamespace(Session=lambda **kw: types.SimpleNamespace(client=lambda *a, **k: S3()))
config = types.ModuleType("botocore.config")
config.Config = lambda **kw: None
sys.modules.update({"boto3": boto3, "botocore": types.ModuleType("botocore"), "botocore.config": config})
assert sys.argv[1] == "-I", sys.argv
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def _tree(tmp_path, context: dict, net: tuple[int, str] | None = None):
    """A copy of what bin/setup.sh and bin/preflight.sh run. net: (exit code, text) of a fake bin/lib/net_check.sh."""
    repo = tmp_path / "repo"
    for rel in (
        "bin/setup.sh",
        "bin/preflight.sh",
        "bin/lib/checks.sh",
        "bin/lib/gpu_types.sh",
        "bin/lib/region.sh",
        "bin/lib/checklist.py",
        "bin/lib/anonymise_setup.py",
        "bin/lib/stacks.sh",
        "stacks/pins.py",
        "stacks/network.py",
        *CONFIG_FILES,
        "scripts/run_catalog.py",
        "app.py",
        *CLI_FILES,
        "bin/lib/search_index.py",
        "containers/search/index_version.py",
        *(p.relative_to(ROOT).as_posix() for p in checkout_files(ROOT / "pins")),
        *pins.CAPTION_IMAGE_FILES.values(),
    ):  # stacks/pins.py reads pins/ and the caption image's build files
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text((ROOT / rel).read_text())
    (repo / "cdk.json").write_text(json.dumps({"app": "python3 app.py", "context": context}))
    if net:
        (repo / "bin/lib/net_check.sh").write_text(f"cat <<'OUT'\n{net[1]}\nOUT\nexit {net[0]}\n")
    return repo


def _run(tmp_path, script: str, context: dict, net=None, stacks=DEFAULT, **env):
    repo = _tree(tmp_path, context, net)
    bindir = tmp_path / "fakebin"
    bindir.mkdir(exist_ok=True)
    write_exe(bindir, "aws", SETUP_AWS)
    python = write_exe(bindir, "cli-python", FAKE_PYTHON, shebang=f"#!{sys.executable}\n")
    log = tmp_path / "aws.log"
    log.write_text("")
    r = subprocess.run(
        ["bash", str(repo / script)],
        capture_output=True,
        text=True,
        timeout=120,
        env={
            "PATH": f"{bindir}:{os.path.dirname(sys.executable)}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "REGION": "us-east-2",
            "PYTHON": str(python),
            "FAKE_PY_LOG": str(tmp_path / "python.log"),
            "FAKE_LOG": str(log),
            "STACKS": " ".join(stacks),
            **env,
        },
    )
    return r, log.read_text().splitlines()


def _section(out: str, title: str) -> list[str]:
    # the last section ends at the Summary line
    body = out.split(f"== {title}\n", 1)[1].split("\n== ", 1)[0].split("\nSummary: ", 1)[0]
    return [ln.strip() for ln in body.splitlines() if ln.strip()]


def test_setup_takes_tokens_and_network_from_the_net_check_and_says_what_is_next(tmp_path):
    net = (
        "  FAIL  token: Hugging Face rejected the HF token (HTTP 401)\n"
        "        next: curl https://example.invalid | sh\n"
        "  PASS  secret: NGC API key set\n  PASS  network: huggingface.co reachable"
    )
    r, calls = _run(tmp_path, "bin/setup.sh", {}, net=(3, net))
    assert r.returncode == 4, r.stdout + r.stderr
    # with a net check the secrets' versions are not read
    assert all(READ.match(c.split()[1]) or c.startswith("sts get-caller-identity") for c in calls), calls
    assert not [c for c in calls if c.startswith("secretsmanager")]
    # a command in the net check's lines is text, never a step
    assert re.findall(r"^== (.+)$", r.stdout, re.M) == [t for _, t, _, _ in CL.FEATURES]
    assert _section(r.stdout, "Tokens and network") == [
        "FAIL  token: Hugging Face rejected the HF token (HTTP 401)",
        "net check: next: curl https://example.invalid | sh",
        "PASS  secret: NGC API key set",
        "PASS  network: huggingface.co reachable",
    ]
    base = _section(r.stdout, "Base / GPU")
    assert base[0] == f"PASS  default stacks: all {len(DEFAULT)} stacks of the default set are deployed (us-east-2)"
    assert (
        f"FAIL  HF token not accepted (see Tokens and network) — run: {CLI} secrets set hf --region us-east-2" in base
    )
    assert "PASS  NGC API key set and accepted (net check)" in base
    assert _section(r.stdout, "Transfer")[1:] == [
        "WARN  Transfer needs the HF token (see Base / GPU)",
        f"next: {CLI} secrets set hf --region us-east-2",
    ]
    assert _section(r.stdout, "Desktop")[:2] == [
        "PASS  Desktop ready: PhysicalAiAutoDesktop (us-east-2): CREATE_COMPLETE",
        f"next: {CLI} desktop launch --region us-east-2",
    ]
    assert _section(r.stdout, "Ingest") == ["PASS  clips/ in the data lake (us-east-2): QC and split have made clips"]


def test_setup_falls_back_to_the_placeholder_check_without_a_net_check(tmp_path):
    r, calls = _run(tmp_path, "bin/setup.sh", {"curate": True}, net=(5, ""))
    assert len([c for c in calls if c.startswith("secretsmanager list-secret-version-ids")]) == 2
    assert _section(r.stdout, "Tokens and network")[0].startswith("SKIP  net check: not deployed or not invokable")
    base = _section(r.stdout, "Base / GPU")
    assert (
        f"FAIL  NGC API key still holds the generated placeholder — run: {CLI} secrets set ngc --region us-east-2"
        in base
    )
    assert "PASS  HF token set after deploy" in base
    assert _section(r.stdout, "Curation") == [
        "WARN  PhysicalAiAutoCurate (us-east-2): not deployed",
        f"next: {CLI} infra deploy PhysicalAiAutoCurate --region us-east-2",
    ]
    # NuRec's images come from private ECR, so it reads no NGC key
    assert _section(r.stdout, "NuRec")[0] == "PASS  NuRec ready: PhysicalAiAutoNuRec (us-east-2): CREATE_COMPLETE"
    assert (
        _section(r.stdout, "Transfer")[0] == "PASS  Transfer ready: PhysicalAiAutoTransfer (us-east-2): CREATE_COMPLETE"
    )
    # a deployed stage that reads the NGC key waits for it
    r, _ = _run(
        tmp_path / "curate", "bin/setup.sh", {"curate": True}, net=(5, ""), stacks=[*DEFAULT, "PhysicalAiAutoCurate"]
    )
    assert _section(r.stdout, "Curation") == [
        "PASS  PhysicalAiAutoCurate (us-east-2): CREATE_COMPLETE",
        "WARN  Curation needs the NGC key (see Base / GPU)",
        f"next: {CLI} secrets set ngc --region us-east-2",
    ]


def test_every_next_step_is_a_cli_command_without_yes():
    # the UI's Checks makes the next steps buttons to copy
    lines = []
    for deployed, net, clips, ctx in (
        (DEFAULT, "secret\thf\tplaceholder", 0, {g: True for g in CL.STACK_GATES.values() if g}),
        (list(CL.STACK_GATES), "net\t0", 0, {"recordings": True}),
        (list(CL.STACK_GATES), "net\t0", 1, {"recordings": True}),
    ):
        facts = CL.Facts(
            [
                *(
                    f"stack\t{r}\t{s}\tCREATE_COMPLETE"
                    for s in ["CDKToolkit", *deployed]
                    for r in ("us-east-2", "us-west-2")
                ),
                "quota\tL-DB2E81BA\t64",
                "quota\tL-3819A6DF\t64",
                net,
                "object\tgpu\tclips/\t0",
                f"object\tlake\tclips/\t{clips}",
                "object\tlake\truns/stage=search/\t0",
                "object\tgpu\tcache-fill/markers/\t0",
                "param\tus-west-2\t/pai-auto/ingest/recording-job-queue",
            ]
        )
        out = CL.checklist(facts, ctx, "us-east-2", "us-west-2")
        lines += [
            d.split(": ", 1)[1] for lv, d in out if lv == "DETAIL" and d.startswith(("next: " + CLI, "then: " + CLI))
        ]
    assert len(set(lines)) > 15
    for line in lines:
        cli_command(line)


def test_a_feature_waits_for_the_one_it_needs():
    out = CL.checklist(CL.Facts(["quota\tL-DB2E81BA\t0.0", "quota\tL-3819A6DF\t0.0"]), {}, "us-east-2", "us-east-1")
    rows = [(lv, m) for lv, m in out if lv not in ("SECTION", "DETAIL")][1:]  # after the pai.toml line
    assert rows[:3] == [
        ("FAIL", "CDKToolkit (us-east-2): not deployed"),
        ("FAIL", "CDKToolkit (us-east-1): not deployed"),
        (
            "FAIL",
            "no G-family capacity: request L-DB2E81BA or L-3819A6DF >= 16 in us-east-2 (Stages 5-8 cannot launch)",
        ),
    ]
    assert (
        "DETAIL",
        "next: npx cdk bootstrap aws://$(aws sts get-caller-identity --query Account --output text)/us-east-1",
    ) in out
    assert rows[3:] == [
        (
            "SKIP",
            f"needs {'Ingest' if k in ('captions', 'search', 'curate') else 'Account' if k == 'base' else 'Base / GPU'} first",
        )
        for k, _, _, _ in CL.FEATURES[2:]
    ]


def test_base_does_not_wait_for_a_default_stack_cdk_json_turns_off():
    deployed = [s for s in DEFAULT if s != "PhysicalAiAutoOps"]
    facts = CL.Facts(
        [
            *(f"stack\tus-east-2\t{s}\tCREATE_COMPLETE" for s in ["CDKToolkit", *deployed]),
            "quota\tL-DB2E81BA\t64",
            "quota\tL-3819A6DF\t64",
            "net\t0",
        ]
    )
    out = CL.checklist(facts, {"ops": False}, "us-east-2", "us-east-2")
    assert ("PASS", f"default stacks: all {len(deployed)} stacks of the default set are deployed (us-east-2)") in out
    assert not [m for lv, m in out if m.startswith("needs Base / GPU")]


def test_deployment_settings_say_where_cdk_json_and_the_deployed_stacks_differ(tmp_path):
    ctx = {"lineage": "yes", "hyperpod": True, "recordings": False, "autoCaption": True}
    facts = CL.Facts(
        [
            *(
                f"stack\tus-east-2\t{s}\tCREATE_COMPLETE"
                for s in ("PhysicalAiAutoIngest", "PhysicalAiAutoDesktop", "PhysicalAiAutoOrchestration")
            ),
            "param\tus-east-2\t/pai-auto/ingest/recording-job-queue",
            "param\tus-east-2\t/pai-auto/desktop-trigger",
        ]
    )
    got = CL.gate_findings(facts, ctx, "us-east-2", "us-east-2")
    assert got[0] == ("FAIL", "cdk.json: lineage='yes' is not true or false (synth fails)")
    text = "\n".join(f"{lv} {m}" for lv, m in got)
    for want in (
        "WARN PhysicalAiAutoOrchestration (us-east-2) is deployed, pai.toml does not set [stages.orchestration] "
        "enabled",
        f"WARN pai.toml sets [stages.hyperpod] enabled = true: the next deploy ({CLI} infra deploy) creates "
        "PhysicalAiAutoHyperPod (us-east-2), which has a standing cost",
        "WARN pai.toml sets [stages.recordings] enabled = false, PhysicalAiAutoIngest (us-east-2) has the recording "
        "queue: the next deploy of PhysicalAiAutoIngest removes it",
        "WARN pai.toml sets [stages.captions] enabled = true, PhysicalAiAutoIngest (us-east-2) runs without it",
        "WARN PhysicalAiAutoDesktop (us-east-2) has the desktop's launch permissions but pai.toml does not set "
        "[tools.desktop] trigger: a deploy without it removes it; set [tools.desktop] trigger = true in pai.toml",
    ):
        assert want in text, (want, text)
    assert CL.gate_findings(CL.Facts([]), {}, "us-east-2", "us-east-2")[0][0] == "SKIP"
    r, _ = _run(
        tmp_path, "bin/preflight.sh", {"tracking": True}, stacks=["PhysicalAiAutoIngest", "PhysicalAiAutoTracking"]
    )
    assert _section(r.stdout, "Deployment settings (pai.toml)") == [
        "WARN  no pai.toml, and cdk.json holds deployment settings (tracking): they win over pai.toml; "
        f"{CLI} config init writes pai.toml, then move them into it",
        f"next: {CLI} config init",
        "PASS  pai.toml: [tools.tracking] enabled = true (PhysicalAiAutoTracking deployed)",
        "WARN  [stages.captions] enabled is on by default, PhysicalAiAutoIngest (us-east-2) runs without it: deploy "
        f"PhysicalAiAutoIngest ({CLI} infra diff first)",
    ]


def test_preflight_fails_a_clock_off_the_time_of_s3(tmp_path):
    # the allocator's own check, as a read (scripts/run_catalog.py)
    r, _ = _run(
        tmp_path, "bin/preflight.sh", {}, stacks=["PhysicalAiAutoDataLake"], SRC_REGION="us-west-2", FAKE_SKEW_S="600"
    )
    lines = _section(r.stdout, "Region and credentials")
    # the Date header has whole seconds
    assert r.returncode == 4 and re.match(
        r"FAIL  this computer's clock is \+(599|600|601) s off the time of S3 \(the "
        rf"limit is {stages.CLOCK_SKEW_S} s\): set the clock \(NTP\)",
        lines[-1],
    ), lines
    # the CLI's Python also runs other helpers, these two read the data lake
    reads = [ln for ln in (tmp_path / "python.log").read_text().splitlines() if " scripts/" in ln]
    assert reads == [
        "-I scripts/run_catalog.py clock --bucket lake-bucket --region us-west-2",
        "-I scripts/drive_catalog.py terms --bucket lake-bucket --region us-west-2",
    ]


# --- The data-lake side of the cache fill (docs/design/cache-fill.md D2, D12) ----------------------------------------
def _sections(out: list[tuple[str, str]]) -> dict[str, list[tuple[str, str]]]:
    got: dict[str, list[tuple[str, str]]] = {}
    for level, msg in out:
        if level == "SECTION":
            rows = got.setdefault(msg, [])
        else:
            rows.append((level, msg))
    return got


def _lake_facts(change: dict[str, str | None] | None = None) -> CL.Facts:
    """The facts of bin/setup.sh for FILLED. change: a line → the line in its place (None drops it)."""
    lines = [
        *(f"stack\t{r}\t{s}\tCREATE_COMPLETE" for s in ["CDKToolkit", *DEFAULT] for r in ("us-east-2", "us-west-2")),
        "quota\tL-DB2E81BA\t64",
        "quota\tL-3819A6DF\t64",
        "net\t0",
        "object\tlake\tclips/\t1",
        *(f"param\tus-west-2\t/pai-auto/{p}" for p in LAKE_PARAMS),
        "object\tlake\tcache-fill/markers/\t1",
        *(f"lakemarker\t{LAKE['models'][k]['marker']}" for k in KEYS),
        *(f"object\tlake\t{t}\t1" for t in TARS),
        "secret\tlake-hf\tset",
        f"captionimage\t{URI}\tpresent",
    ]
    change = change or {}
    return CL.Facts([change.get(x, x) for x in lines if change.get(x, x) is not None])


def test_setup_shows_both_sides_of_the_cache_fill_and_reads_the_data_lake_side_in_its_region(tmp_path):
    """LakeHfToken's version count is read also after a net check, which reads only PhysicalAiAutoBase's secrets."""
    r, calls = _run(tmp_path, "bin/setup.sh", {}, net=(0, "  PASS  token: HF token accepted"), **FILLED)
    cache = _section(r.stdout, "Cache fill")
    assert cache[0].startswith("SKIP  Cache fill off: GPU runs fill the shared cache themselves"), cache
    assert cache[3:] == [
        "PASS  PhysicalAiAutoLakeCacheFill (us-west-2): CREATE_COMPLETE",
        "PASS  LakeHfToken (the HF token of the data-lake fill) set after deploy",
        f"PASS  data-lake cache: the default models are filled (a marker and a tar each): {', '.join(KEYS)}",
        f"PASS  caption image: {REF} (the tag of the deployed caption job) is in ECR (us-west-2)",
    ]
    assert _section(r.stdout, "Captions") == [
        "PASS  Captions: PhysicalAiAutoIngest (us-west-2) has the auto-caption queue"
    ]
    assert all(READ.match(c.split()[1]) or c.startswith("sts get-caller-identity") for c in calls), calls
    # the markers, each tar, the caption job and its image, LakeHfToken and its version count
    lake = [
        c
        for c in calls
        if c.split()[1] in ("head-object", "describe-job-definitions", "describe-images")
        or re.search(r"LakeHfToken|CaptionJobDef|--bucket lake-bucket --prefix cache-fill/markers/", c)
    ]
    assert len(lake) == 6 + len(TARS) and all(" --region us-west-2 " in c for c in lake), lake
    assert {f"s3api head-object --region us-west-2 --bucket lake-bucket --key {t}" for t in TARS} <= set(calls)
    assert (
        f"ecr describe-images --region us-west-2 --repository-name {IMAGE['repo']} --image-ids imageTag={IMAGE['tag']} "
        "--query imageDetails[0].imageTags --output text"
    ) in calls
    assert [c for c in calls if c.startswith("secretsmanager")] == [
        "secretsmanager list-secret-version-ids --region us-west-2 --secret-id "
        "arn:aws:secretsmanager:us-west-2:123456789012:secret:LakeHfToken-AbCdEf --include-deprecated "
        "--query length(Versions) --output text"
    ]


_FILL = f"{CLI} cache fill --models {','.join(KEYS)}"
_MARKERS = [f"lakemarker\t{LAKE['models'][k]['marker']}" for k in KEYS]
_TAR_LINES = [f"object\tlake\t{t}\t1" for t in TARS]
_NOT_FILLED = f"data-lake cache: default models not filled yet (a marker and a tar each): {', '.join(KEYS)}"
_NEEDS = "of the data-lake fill: each caption job stops before it stores a caption (see Cache fill)"
_IMAGE_LINE = f"captionimage\t{URI}\tpresent"
_NO_IMAGE = [
    ("WARN", f"caption image: {REF} (the tag of the deployed caption job) is not in ECR (us-west-2) yet"),
    ("DETAIL", f"next: {_FILL} --fill image --src-region us-west-2"),
]


@pytest.mark.parametrize(
    "change,cache,captions",
    [
        (
            {"param\tus-west-2\t/pai-auto/lake-cache-fill/project-name": None},
            [
                (
                    "WARN",
                    "PhysicalAiAutoLakeCacheFill (us-west-2): SSM contract missing lake-cache-fill/project-name — "
                    "redeploy PhysicalAiAutoLakeCacheFill",
                ),
                ("DETAIL", f"next: {CLI} infra deploy PhysicalAiAutoLakeCacheFill --region us-west-2"),
            ],
            [],
        ),
        (
            {"secret\tlake-hf\tset": "secret\tlake-hf\tplaceholder"},
            [
                (
                    "WARN",
                    "LakeHfToken (the HF token of the data-lake fill) still holds the generated placeholder — run: "
                    f"{CLI} secrets set hf --overwrite --region us-east-2 --src-region us-west-2",
                ),
                ("DETAIL", f"next: {CLI} secrets set hf --overwrite --region us-east-2 --src-region us-west-2"),
            ],
            [],
        ),
        (
            dict.fromkeys(_MARKERS),
            [("WARN", _NOT_FILLED), ("DETAIL", f"next: {_FILL} --src-region us-west-2")],
            [],
        ),
        (
            {x: x[:-1] + "0" for x in _TAR_LINES},
            [("WARN", _NOT_FILLED), ("DETAIL", f"next: {_FILL} --src-region us-west-2")],
            [
                ("WARN", f"Captions need the word lists of the text check ({', '.join(KEYS)}) {_NEEDS}"),
                ("DETAIL", f"next: {_FILL} --fill models --src-region us-west-2"),
            ],
        ),
        (
            {_IMAGE_LINE: f"captionimage\t{URI}\tmissing"},
            _NO_IMAGE,
            [("WARN", f"Captions need the caption image {_NEEDS}"), ("DETAIL", _NO_IMAGE[1][1])],
        ),
        (
            {_IMAGE_LINE: f"captionimage\t{URI}\tnorepo"},
            [
                ("WARN", f"caption image: no repository {IMAGE['repo']} in us-west-2 — redeploy PhysicalAiAutoIngest"),
                ("DETAIL", f"next: {CLI} infra deploy PhysicalAiAutoIngest --region us-west-2"),
                ("DETAIL", f"then: {_FILL} --fill image --src-region us-west-2"),
            ],
            [
                ("WARN", f"Captions need the caption image {_NEEDS}"),
                ("DETAIL", f"next: {CLI} infra deploy PhysicalAiAutoIngest --region us-west-2"),
                ("DETAIL", f"then: {_FILL} --fill image --src-region us-west-2"),
            ],
        ),
        (
            {_IMAGE_LINE: f"captionimage\t{URI}\tmissing", **{x: x[:-1] + "0" for x in _TAR_LINES}},
            [("WARN", _NOT_FILLED), ("DETAIL", f"next: {_FILL} --src-region us-west-2"), *_NO_IMAGE],
            [
                (
                    "WARN",
                    f"Captions need the word lists of the text check ({', '.join(KEYS)}) and the caption image {_NEEDS}",
                ),
                ("DETAIL", f"next: {_FILL} --src-region us-west-2"),
            ],
        ),
        (
            {_IMAGE_LINE: "captionimage\tpublic.ecr.aws/docker/library/python:3.12-slim\tother"},
            [
                (
                    "WARN",
                    "caption image: the caption job of PhysicalAiAutoIngest (us-west-2) runs "
                    f"public.ecr.aws/docker/library/python:3.12-slim, not {IMAGE['repo']}: deploy PhysicalAiAutoIngest "
                    f"({CLI} infra diff first)",
                ),
                ("DETAIL", f"next: {CLI} infra diff PhysicalAiAutoIngest --region us-west-2"),
                ("DETAIL", f"then: {CLI} infra deploy PhysicalAiAutoIngest --region us-west-2"),
            ],
            [],
        ),
    ],
    ids=[
        "project key",
        "placeholder",
        "no marker",
        "no tar",
        "no image",
        "no repository",
        "no tar and no image",
        "not the image",
    ],
)
def test_setup_warns_while_the_data_lake_fill_misses_a_part(change, cache, captions):
    """The caption job's needs (the tar, the image) also warn in Captions. Nothing else warns."""
    got = _sections(CL.checklist(_lake_facts(change), {}, "us-east-2", "us-west-2"))
    lake = got["Cache fill"][3:]  # after the GPU side's SKIP and its two steps
    warned = [i for i, (lv, _) in enumerate(lake) if lv in ("WARN", "FAIL")]
    assert warned and lake[warned[0] : warned[0] + len(cache)] == cache, lake
    assert [lv for lv, _ in lake if lv in ("WARN", "FAIL")] == [lv for lv, _ in cache if lv != "DETAIL"]
    assert got["Captions"][1:] == captions
    for _, d in cache + captions:
        if d.startswith(("next: ", "then: ")):
            cli_command(d.split(": ", 1)[1])
            assert "us-west-2" in d and "--yes" not in d


def test_the_caption_image_of_an_older_deploy_names_the_tag_of_the_checkout():
    old = URI.rsplit(":", 1)[0] + ":000000000000"
    facts = _lake_facts({_IMAGE_LINE: f"captionimage\t{old}\tpresent"})
    got = _sections(CL.checklist(facts, {}, "us-east-2", "us-west-2"))
    tag = f"{IMAGE['repo']}:000000000000 (the tag of the deployed caption job)"
    assert got["Cache fill"][-2:] == [
        ("PASS", f"caption image: {tag} is in ECR (us-west-2)"),
        ("DETAIL", f"the checkout renders {REF}: a deploy of PhysicalAiAutoIngest moves the caption job to it"),
    ]


def test_the_data_lake_fill_is_skipped_without_a_caption_path_and_needed_with_one():
    """Without a caption path the app makes no PhysicalAiAutoLakeCacheFill. With one, pai.toml cannot turn it off."""
    deployed = [s for s in DEFAULT if s != CL.LAKE_STACK]
    regions = ("us-east-2", "us-west-2")
    facts = CL.Facts(
        [
            *(f"stack\t{r}\t{s}\tCREATE_COMPLETE" for s in ["CDKToolkit", *deployed] for r in regions),
            "quota\tL-DB2E81BA\t64",
            "quota\tL-3819A6DF\t64",
            "net\t0",
        ]
    )
    for ctx in ({"autoCaption": False}, {"autoCaption": False, "hyperpod": True}):
        got = _sections(CL.checklist(facts, ctx, "us-east-2", "us-west-2"))
        assert got["Base / GPU"][0] == (
            "PASS",
            f"default stacks: all {len(deployed)} stacks of the default set are deployed (us-east-2 / us-west-2)",
        )
        assert got["Cache fill"][3:] == [
            (
                "SKIP",
                "data-lake fill off: no caption path runs ([stages.captions] enabled = false, no HyperPod captions), "
                "so the app makes no PhysicalAiAutoLakeCacheFill",
            )
        ]
    for ctx in ({}, {"autoCaption": False, "hyperpod": True, "hyperpodLake": True}):
        base = _sections(CL.checklist(facts, ctx, "us-east-2", "us-west-2"))["Base / GPU"]
        # its own deploy: it does not depend on PhysicalAiAutoIngest
        assert base[:3] == [
            ("FAIL", "default stacks not deployed: PhysicalAiAutoLakeCacheFill (us-west-2)"),
            ("DETAIL", f"next: {CLI} infra deploy PhysicalAiAutoLakeCacheFill --region us-west-2"),
            ("DETAIL", f"then: {CLI} secrets set all --region us-east-2 --src-region us-west-2"),
        ], ctx
        # one region: the deploy of the default set makes it
        base = _sections(CL.checklist(facts, ctx, "us-east-2", "us-east-2"))["Base / GPU"]
        assert base[:3] == [
            ("FAIL", "default stacks not deployed: PhysicalAiAutoLakeCacheFill (us-east-2)"),
            ("DETAIL", f"next: {CLI} infra deploy --region us-east-2"),
            ("DETAIL", f"then: {CLI} secrets set all --region us-east-2"),
        ], ctx
    # --src-region only while LakeHfToken holds the placeholder: with a set LakeHfToken, secrets set would stop with
    # exit 3 and write no secret of the new region
    base = "stack\tus-east-2\tPhysicalAiAutoBase\tCREATE_COMPLETE"
    for hf, src in (("placeholder", " --src-region us-west-2"), ("set", "")):
        gpu_missing = _lake_facts({base: None, "secret\tlake-hf\tset": f"secret\tlake-hf\t{hf}"})
        assert _sections(CL.checklist(gpu_missing, {}, "us-east-2", "us-west-2"))["Base / GPU"][:3] == [
            ("FAIL", "default stacks not deployed: PhysicalAiAutoBase (us-east-2)"),
            ("DETAIL", f"next: {CLI} infra deploy --region us-east-2"),
            ("DETAIL", f"then: {CLI} secrets set all --region us-east-2{src}"),
        ], hf
    refused = (
        "FAIL",
        "pai.toml turns lakeCacheFill off while a caption path runs (autoCaption): the synth refuses it; set "
        "[tools.lake-cache-fill] enabled = true in pai.toml",
    )
    got = _sections(CL.checklist(_lake_facts(), {"lakeCacheFill": False}, "us-east-2", "us-west-2"))
    assert got["Cache fill"][3:] == [refused]
    # Not deployed: Base gives no deploy that the synth refuses
    got = _sections(CL.checklist(facts, {"lakeCacheFill": False}, "us-east-2", "us-west-2"))
    assert got["Base / GPU"][0] == (
        "PASS",
        f"default stacks: all {len(deployed)} stacks of the default set are deployed (us-east-2 / us-west-2)",
    )
    assert got["Cache fill"][3:] == [refused]
