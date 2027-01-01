"""The SSM parameter contract /pai-auto/<component>/<key> (stacks/ssm_contract.py), offline: the synth publishes it,
and bin/, scripts/, containers/ and pipeline_cli/ read it."""

from __future__ import annotations

import fnmatch
import json
import re
import subprocess

import pytest

import cfn
from helpers import code_only, fake_aws_env, run_bash
from stacks import ssm_contract as sc
from stacks.log_groups import JOB_LOG_GROUPS

ROOT = cfn.REPO_ROOT

COMPONENT_STACK = {
    "network": "PhysicalAiAutoNetwork",
    "datalake": "PhysicalAiAutoDataLake",
    "artifacts": "PhysicalAiAutoArtifacts",
    "query": "PhysicalAiAutoQuery",
    "base": "PhysicalAiAutoBase",
    "ingest": "PhysicalAiAutoIngest",
    "search": "PhysicalAiAutoSearch",
    "lineage": "PhysicalAiAutoLineage",
    "nurec": "PhysicalAiAutoNuRec",
    "alpasim": "PhysicalAiAutoAlpaSim",
    "alpamayo": "PhysicalAiAutoAlpamayo",
    "transfer": "PhysicalAiAutoTransfer",
    "curate": "PhysicalAiAutoCurate",
    "autolabel": "PhysicalAiAutoAutolabel",
    "annotation": "PhysicalAiAutoAnnotation",
    "autolabel-train": "PhysicalAiAutoAutolabelTrain",
    "desktop": "PhysicalAiAutoDesktop",
    "gpu-batch": "PhysicalAiAutoGpuBatch",
    "hyperpod": "PhysicalAiAutoHyperPod",
    "ops": "PhysicalAiAutoOps",
    "cache-fill": "PhysicalAiAutoCacheFill",
    "lake-cache-fill": "PhysicalAiAutoLakeCacheFill",
    "orchestration": "PhysicalAiAutoOrchestration",
    "transfer-mv": "PhysicalAiAutoTransferMultiview",
    "cosmos3": "PhysicalAiAutoCosmos3",
    "alpamayo-export": "PhysicalAiAutoAlpamayoExport",
    "rollout-judge": "PhysicalAiAutoRolloutJudge",
    "tracking": "PhysicalAiAutoTracking",
    "search-runtime": "PhysicalAiAutoSearchRuntime",
    "scenario": "PhysicalAiAutoScenario",
}

# ALL_FLAGS leaves out desktopTrigger and desktopBedrock, which add keys
BEDROCK_CONTEXT = {
    "desktopBedrock": "true",
    "desktopBedrockModels": f"arn:aws:bedrock:us-east-2:{cfn.TEST_ACCOUNT}:inference-profile/us.anthropic.example-v1:0",
}
FULL = {**cfn.ALL_FLAGS, "desktopTrigger": "true", **BEDROCK_CONTEXT}
# Keys that FULL cannot publish: -c captionTags excludes searchTags (tests/test_caption_tags.py)
APART = {("ingest", "caption-tags")}

# contract key -> the CfnOutput of the same value (outputs stay for humans)
SAME_AS_OUTPUT = {
    ("datalake", "bucket"): "DataLakeBucket",
    ("artifacts", "bucket"): "ArtifactsBucket",
    ("ingest", "job-queue-name"): "JobQueueName",
    ("ingest", "job-definition"): "JobDefinitionName",
    ("ingest", "recording-job-queue"): "RecordingJobQueue",
    ("ingest", "ncore-job-definition"): "NcoreJobDefinition",
    ("base", "cache-fs-id"): "CacheFileSystemId",
    ("base", "runs-fs-id"): "RunsFileSystemId",
    ("base", "preflight-check-function"): "PreflightCheckFunctionName",
    ("search", "vector-index-arn"): "VectorIndexArn",
    ("search", "embed-launch-template-id"): "EmbedLaunchTemplate",
    ("search", "tags-function-name"): "TagsFunctionName",
    ("search", "tags-failed-queue-url"): "TagsFailedQueueUrl",
    ("search", "tags-model-id"): "TagsModelId",
    ("lineage", "table-bucket-arn"): "TableBucketArn",
    ("lineage", "neptune-endpoint"): "NeptuneEndpoint",
    ("lineage", "athena-workgroup"): "AthenaWorkGroup",
    ("nurec", "launch-template-id"): "LaunchTemplateId",
    ("alpasim", "launch-template-id"): "LaunchTemplateId",
    ("alpamayo", "launch-template-id"): "LaunchTemplateId",
    ("autolabel", "launch-template-id"): "LaunchTemplateId",
    ("desktop", "launch-template-id"): "LaunchTemplateId",
    ("transfer", "launch-template-id"): "TransferLtId",
    ("curate", "launch-template-id"): "CurateLtId",
    ("transfer-mv", "launch-template-id"): "TransferMultiviewLtId",
    ("cosmos3", "launch-template-id"): "LaunchTemplateId",
    ("cosmos3", "instance-role-arn"): "InstanceRoleArn",
    ("alpamayo-export", "launch-template-id"): "LaunchTemplateId",
    ("alpamayo-export", "instance-role-arn"): "InstanceRoleArn",
    ("rollout-judge", "launch-template-id"): "LaunchTemplateId",
    ("rollout-judge", "instance-role-arn"): "InstanceRoleArn",
    ("gpu-batch", "job-queue-name"): "QueueName",
    ("gpu-batch", "alpasim-job-definition"): "AlpaSimJobDef",
    ("hyperpod", "cluster-name"): "ClusterNameOut",
    ("ops", "alerts-topic-arn"): "AlertsTopicArn",
    ("ops", "dashboard-name"): "DashboardName",
    ("tracking", "tracking-uri"): "TrackingUri",
    ("lake-cache-fill", "project-name"): "ProjectName",
    ("scenario", "job-queue"): "JobQueueName",
    ("scenario", "job-definition"): "JobDefinitionName",
}
# contract key -> {"Ref": <logical ID with this prefix>}, with no output
SAME_AS_REF = {
    ("artifacts", "bucket"): "Artifacts",
    ("base", "ngc-secret-arn"): "NgcApiKey",
    ("base", "hf-secret-arn"): "HfToken",
    ("lake-cache-fill", "hf-secret-arn"): "LakeHfToken",
    ("network", "vpc-id"): "Vpc",
}
# contract key -> the key that the stack reads at deploy and publishes again
SAME_AS_READ = {("base", "vpc-id"): ("network", "vpc-id"), ("ingest", "vpc-id"): ("network", "vpc-id")}

# Resources that hold data or identity, and pai-run's marker parameter. A new logical ID makes a new, empty resource
# and retains or deletes the old one, or leaves a gap for the readers.
DATA_BEARING = {
    "PhysicalAiAutoNetwork": ["Vpc8378EB38"],
    "PhysicalAiAutoArtifacts": ["ArtifactsKeyA65E83CB", "AccessLogs8B620ECA", "Artifacts82DD59A1"],
    "PhysicalAiAutoBase": [
        "NgcApiKeyDEDC4369",
        "HfToken056A5198",
        "AlpaSimImageCacheBAE47A4D",
        "AlpaSimBuildCacheF4668141",
        "CacheFileSystem",
        "RunsFileSystem",
        "GpuInstanceRole141744D4",
        "AlpaSimInstanceRole9D8E8AF2",
    ],
    "PhysicalAiAutoDesktop": ["TriggerEnabledParam7AC9855D"],  # /pai-auto/desktop-trigger
    "PhysicalAiAutoLakeCacheFill": ["LakeHfToken7479E7AC"],  # a new ID is a new secret without the stored token
    "PhysicalAiAutoDataLake": [
        "DataLakeKey37130A3E",
        "AccessLogs8B620ECA",
        "DataLakeE54831B2",
        "RestrictedKey5EEAC67C",
        "RestrictedAccessLogs4BC25E35",
        "RestrictedB3B47D0F",
        "MetadataKey159764F6",
    ],
    "PhysicalAiAutoSearch": ["VectorStore", "VectorStoreIndex", "TagsFailed1A0044FB"],
    "PhysicalAiAutoLineage": ["LineageTableBucket", "LineageGraph"],
    "PhysicalAiAutoHyperPod": ["Cluster"],
    "PhysicalAiAutoOps": ["AlertsKey9D05DB5E", "AlertsTopic3414BE91"],
    "PhysicalAiAutoTracking": ["TrackingApp"],  # a new ID replaces the App and loses its index
}


@pytest.fixture(scope="module")
def asm() -> cfn.Assembly:
    return cfn.synth(FULL)


def _params(asm: cfn.Assembly) -> dict[str, tuple[str, dict]]:
    """parameter name -> (stack, resource) for every AWS::SSM::Parameter."""
    out = {}
    for stack, _, res in asm.all_resources("AWS::SSM::Parameter"):
        name = res["Properties"]["Name"]
        assert name not in out, f"{name} is created by both {out[name][0]} and {stack}"
        out[name] = (stack, res)
    return out


# --- produced side ----------------------------------------------------------------------------------------
def test_contract_names_are_well_formed():
    for comp, keys in sc.CONTRACT.items():
        assert comp in COMPONENT_STACK, f"add {comp} to COMPONENT_STACK"
        for key in keys:
            name = sc.param_name(comp, key)
            assert re.fullmatch(r"/pai-auto/[a-z0-9-]+/[a-z0-9-]+", name), name
            assert name not in sc.OPERATOR_PARAMS and name not in sc.LEGACY_MARKERS, name
            assert not name.startswith("/pai-auto/credentials/"), "secrets never go in the String contract"
            # the per-instance desktop secrets (denied to every runtime role) never cover a contract name
            assert not fnmatch.fnmatch(name, sc.DESKTOP_SECRET_PATTERN), name
    with pytest.raises(ValueError):
        sc.param_name("base", "no-such-key")


def test_every_declared_key_is_published_by_its_stack(asm):
    params = _params(asm)
    for comp, keys in sc.CONTRACT.items():
        for key in keys:
            name = sc.param_name(comp, key)
            if (comp, key) in APART:
                continue
            assert name in params, f"{name} is declared in CONTRACT but no stack publishes it"
            stack = params[name][0]
            assert stack == COMPONENT_STACK[comp], f"{name} is published by {stack}, not {COMPONENT_STACK[comp]}"


def test_nothing_undeclared_under_the_prefix(asm):
    declared = {sc.param_name(c, k) for c, ks in sc.CONTRACT.items() for k in ks}
    allowed = declared | sc.LEGACY_MARKERS
    extra = sorted(n for n in _params(asm) if n.startswith(sc.PREFIX + "/") and n not in allowed)
    assert not extra, f"published but not in stacks/ssm_contract.py: {extra}"
    # The S3 Files IDs have one name each, in the contract
    assert {"/pai-auto/cache-fs-id", "/pai-auto/runs-fs-id"}.isdisjoint(_params(asm))


def test_values_match_outputs_and_resources(asm):
    params = _params(asm)
    for (comp, key), out in SAME_AS_OUTPUT.items():
        stack, res = params[sc.param_name(comp, key)]
        assert res["Properties"]["Value"] == asm.templates[stack]["Outputs"][out]["Value"], (comp, key, out)
    for (comp, key), prefix in SAME_AS_REF.items():
        stack, res = params[sc.param_name(comp, key)]
        ref = res["Properties"]["Value"].get("Ref", "")
        assert ref.startswith(prefix) and ref in asm.templates[stack]["Resources"], (comp, key, ref)
    for (comp, key), read in SAME_AS_READ.items():
        stack, res = params[sc.param_name(comp, key)]
        ref = res["Properties"]["Value"].get("Ref", "")
        assert asm.templates[stack]["Parameters"][ref]["Default"] == sc.param_name(*read), (comp, key, ref)


def test_the_desktop_trigger_marker_is_published(asm):
    params = _params(asm)
    for m in sc.LEGACY_MARKERS:
        assert m in params, m


def test_s3files_false_drops_the_file_system_keys():
    params = _params(cfn.synth({"s3files": "false"}))
    assert "/pai-auto/base/cache-fs-id" not in params and "/pai-auto/base/runs-fs-id" not in params


# --- consumed side ----------------------------------------------------------------------------------------
_PAI_GET = re.compile(r"\b(?:pai_get|pai_find|contract\.sh get)\s+([a-z0-9-]+)\s+([a-z0-9-]+)")
_PY_GET = re.compile(r'"get",\s*"([a-z0-9-]+)",\s*"([a-z0-9-]+)"')
_LITERAL = re.compile(r"(?<![\w.$}])/pai-auto/([A-Za-z0-9_$*{}<>.-]+(?:/[A-Za-z0-9_$*{}<>.-]+)*)")


def _consumer_files():
    pats = [
        "bin/*.sh",
        "bin/lib/*.sh",
        "bin/*.py",
        "scripts/**/*.sh",
        "scripts/**/*.py",
        "scripts/desktop/bin/*",
        "containers/**/*.sh",
        "containers/**/*.py",
        "pipeline_cli/**/*.py",
    ]
    seen = set()
    for pat in pats:
        for p in sorted(ROOT.glob(pat)):
            if p.is_file() and p not in seen:
                seen.add(p)
                yield p


def _consumers():
    gets, literals = set(), set()
    for p in _consumer_files():
        rel = str(p.relative_to(ROOT))
        text = p.read_text(errors="replace")
        py_lib = rel.endswith(".py") and "contract.sh" in text  # ["bash", <contract.sh>, "get", "base", …]
        for line in text.splitlines():
            if line.lstrip().startswith("#") and "pai_get" not in line:
                continue
            gets |= {(m.group(1), m.group(2), rel) for m in _PAI_GET.finditer(line)}
            if py_lib:
                gets |= {(m.group(1), m.group(2), rel) for m in _PY_GET.finditer(line)}
            literals |= {("/pai-auto/" + m.group(1).rstrip("."), rel) for m in _LITERAL.finditer(line)}
    return gets, literals


def test_scripts_read_only_published_keys(asm):
    gets, _ = _consumers()
    published = set(_params(asm))
    files = {g[2] for g in gets}
    assert (
        len(gets) >= 20
        and {"bin/run-gpu.sh", "bin/desktop.sh", "bin/usdz-graft-map.py", "scripts/alpasim_batch.py"} <= files
    ), sorted(gets)
    for comp, key, src in sorted(gets, key=str):
        if comp == "<component>":
            continue
        name = sc.param_name(comp, key)  # raises for an undeclared key
        assert name in published, f"{src}: {name} is not published by any stack"


def test_smoke_checks_declared_keys():
    """bin/lib/checks.sh contract_ok WARNs on a missing key. It checks nothing undeclared."""
    text = (ROOT / "bin/smoke.sh").read_text().replace("\\\n", " ")  # join continued lines
    calls = re.findall(r'\bcontract_ok[ \t]+"\$\w+"[ \t]+(\S+)[ \t]+\S+((?:[ \t]+[a-z0-9-]+)+)[ \t]*$', text, re.M)
    assert len(calls) >= 10, calls
    checked = {}
    for comp, keys in calls:
        comps = [comp]
        if comp == '"$C"':  # launch-template loops: PhysicalAiAutoNuRec -> nurec, …
            comps = [s[len("PhysicalAiAuto") :].lower() for s in re.findall(r"(PhysicalAiAuto\w+):\w+", text)]
        for c in comps:
            for k in keys.split():
                sc.param_name(c, k)  # raises for an undeclared key
                checked.setdefault(c, set()).add(k)
    for comp, keys in sc.CONTRACT.items():
        assert checked.get(comp) == set(keys), f"smoke checks {sorted(checked.get(comp, []))} of {comp}"


def test_literal_parameter_names_are_known(asm):
    _, literals = _consumers()
    published = set(_params(asm))
    # the job log groups share the prefix (the erase names them as leftovers): not parameters
    known = published | {sc.param_name(c, k) for c, k in APART} | sc.OPERATOR_PARAMS | set(JOB_LOG_GROUPS.values())
    checked = 0
    for name, src in sorted(literals):
        if re.search(r"[$*{}<>]", name):  # built at run time (/pai-auto/desktop/$IID/password, $c/$k)
            continue
        checked += 1
        assert name in known, f"{src}: {name} is neither published by a stack nor an operator parameter"
    assert checked >= 10, sorted(literals)


# --- deploy order and migration safety ----------------------------------------------------------------------
def _deps(asm: cfn.Assembly, stack: str, seen=None) -> set[str]:
    seen = set() if seen is None else seen
    for d in asm.manifest["artifacts"][stack].get("dependencies", []):
        if d in asm.templates and d not in seen:
            seen.add(d)
            _deps(asm, d, seen)
    return seen


@pytest.mark.parametrize("ctx", [FULL, {"desktopTrigger": "true"}], ids=["all", "desktopTrigger"])
def test_contract_readers_deploy_after_the_publisher(ctx):
    asm = cfn.synth(ctx)
    params = _params(asm)
    reads = 0
    for stack, tmpl in asm.templates.items():
        for p in (tmpl.get("Parameters") or {}).values():
            name = p.get("Default", "")
            if p.get("Type", "").startswith("AWS::SSM::Parameter::Value") and name.startswith(sc.PREFIX + "/"):
                reads += 1
                assert name in params, f"{stack} reads {name}, which no stack publishes"
                # `cdk deploy` re-resolves SSM-typed parameters unless the description holds [cdk:skip]. Never opt
                # out: a replaced launch template would stay stale in the policy
                assert "[cdk:skip]" not in p.get("Description", ""), (stack, name)
                producer = params[name][0]
                assert producer == stack or producer in _deps(asm, stack), (
                    f"{stack} reads {name} at deploy time but does not depend on {producer} (add_dependency)"
                )
    assert reads >= 6, "the desktop trigger reads its launch templates / roles / VPC from the contract"


def _exports(asm: cfn.Assembly, stack: str) -> set[str]:
    return {o["Export"]["Name"] for o in asm.templates[stack].get("Outputs", {}).values() if "Export" in o}


@pytest.mark.parametrize(
    "ctx",
    [
        {"search": "true"},
        {"lineage": "true"},
        {"curate": "true"},
        {"autolabel": "true"},
        {"hyperpod": "true"},
        {"desktopTrigger": "true"},
        {"search": "true", "searchTags": "true"},
        FULL,
        # an off() gate of PhysicalAiAutoBase: its readers name no key ARN
        {"secretsKey": "false"},  # pragma: allowlist secret  a -c gate, not a secret
    ],
    ids=lambda c: ",".join(sorted(c)),
)
def test_flags_never_change_exports_of_always_on_stacks(default_asm, ctx):
    """CloudFormation rejects a deploy that drops an export that a deployed consumer imports."""
    asm = cfn.synth(ctx)
    for stack in default_asm.templates:
        assert _exports(asm, stack) == _exports(default_asm, stack), (
            f"{stack}: exports differ with {ctx}: +{sorted(_exports(asm, stack) - _exports(default_asm, stack))} "
            f"-{sorted(_exports(default_asm, stack) - _exports(asm, stack))}"
        )


def test_every_import_is_exported_by_an_always_on_stack(default_asm, asm):
    exported = {n for s in default_asm.templates for n in _exports(default_asm, s)}
    for stack, tmpl in asm.templates.items():
        for imp in re.findall(r'"Fn::ImportValue":\s*"([^"]+)"', json.dumps(tmpl)):
            assert imp in exported, f"{stack} imports {imp}, which the default deploy set does not export"


def test_data_bearing_logical_ids_are_stable(asm):
    missing = [(s, lid) for s, lids in DATA_BEARING.items() for lid in lids if lid not in asm.templates[s]["Resources"]]
    assert not missing, f"data-bearing resources renamed or removed: {missing}"


# --- bin/lib/contract.sh against a fake aws CLI --------------------------------------------------------------
_FAKE_AWS = r"""echo "$*" >> "$FAKE_LOG"
case "$*" in
  *"ssm get-parameter"*) [ -n "${FAKE_SSM:-}" ] && { echo "$FAKE_SSM"; exit 0; }
                         echo "${FAKE_SSM_ERR:-An error occurred (ParameterNotFound)}" >&2; exit 254 ;;
  *"list-stack-resources"*)
    # As the CLI does with --output text, the query runs on each page: each page prints its own resources, and a
    # query ending in |[0] prints None for a page without a match. FAKE_VPC_PAGES=<n> puts FAKE_VPC on the last of n
    # pages, after the other resources of that page
    n=${FAKE_VPC_PAGES:-1}; i=1
    while [ "$i" -le "$n" ]; do
      printf 'AWS::S3::Bucket\tCREATE_COMPLETE\tbucket-%s\n' "$i"
      if [ "$i" = "$n" ] && [ -n "${FAKE_VPC:-}" ]; then printf 'AWS::EC2::VPC\tCREATE_COMPLETE\t%s\n' "$FAKE_VPC"
      else case "$*" in *"|[0]"*) echo None ;; esac; fi
      i=$((i + 1))
    done ;;
  *"cloudformation"*) echo "FAKE: a CloudFormation read" ;;
  *) exit 1 ;;
esac
"""


@pytest.fixture()
def fake_aws(tmp_path):
    """run(<args of contract.sh>) runs contract.sh; run.sourced(<function>, <args>) calls one of its functions."""
    log = tmp_path / "aws.log"
    env = {**fake_aws_env(tmp_path, _FAKE_AWS), "FAKE_LOG": str(log)}

    lib = str(ROOT / "bin/lib/contract.sh")

    def done(r):
        run.stderr = r.stderr
        return r.returncode, r.stdout.strip(), log.read_text().splitlines()

    def run(*args, **extra):
        log.write_text("")
        return done(
            subprocess.run(["bash", lib, *args], env={**env, **extra}, capture_output=True, text=True, timeout=30)
        )

    def sourced(fn, *args, **extra):
        log.write_text("")
        wrapper = '. "$1"; shift; "$@"'
        return done(
            subprocess.run(
                ["bash", "-c", wrapper, "bash", lib, fn, *args],
                env={**env, **extra},
                capture_output=True,
                text=True,
                timeout=30,
            )
        )

    run.sourced = sourced
    return run


def test_contract_sh_warns_on_ssm_errors_other_than_not_found(fake_aws):
    rc, out, calls = fake_aws(
        "get",
        "base",
        "data-bucket",
        FAKE_SSM_ERR="An error occurred (AccessDeniedException) when calling GetParameter",
    )
    assert (rc, out) == (1, "") and len(calls) == 1
    assert "warning: SSM /pai-auto/base/data-bucket" in fake_aws.stderr and "AccessDenied" in fake_aws.stderr


def test_contract_sh_reads_ssm_only(fake_aws):
    rc, out, calls = fake_aws("get", "base", "data-bucket", FAKE_SSM="bkt-ssm")
    assert (rc, out) == (0, "bkt-ssm")
    assert len(calls) == 1 and "ssm get-parameter --name /pai-auto/base/data-bucket" in calls[0]
    assert "--with-decryption" not in calls[0]
    rc, out, calls = fake_aws("get", "nurec", "launch-template-id", FAKE_SSM="lt-0abc", PAI_REGION="us-west-2")
    assert (rc, out) == (0, "lt-0abc") and all(c.startswith("--region us-west-2 ") for c in calls), calls
    # ParameterNotFound: no value, no message (the caller names the stack) and no other read
    rc, out, calls = fake_aws("get", "base", "data-bucket")
    assert (rc, out, fake_aws.stderr) == (1, "", "") and len(calls) == 1, calls


def test_contract_sh_refuses_a_fallback_argument(fake_aws):
    """A CloudFormation fallback (out|res|vpc <Stack> …) stops before any AWS call."""
    for extra in (("res", "PhysicalAiAutoBase", "DataBucket"), ("out", "PhysicalAiAutoNuRec", "X"), ("vpc", "S")):
        assert fake_aws("get", "base", "data-bucket", *extra, FAKE_SSM="bkt")[::2] == (2, []), extra
        rc, out, calls = fake_aws.sourced("pai_get", "base", "data-bucket", *extra, FAKE_SSM="bkt")
        assert (rc, out, calls) == (2, "", []) and "<component> <key> only" in fake_aws.stderr, extra


def test_no_script_names_a_contract_fallback():
    """Each such call would stop with exit 2."""
    extra = re.compile(r"\b(?:pai_get|contract\.sh get)\s+[a-z0-9-]+\s+[a-z0-9-]+\s+(?:out|res|vpc)\b")
    found = [
        (str(p.relative_to(ROOT)), m.group(0)) for p in _consumer_files() for m in extra.finditer(p.read_text("utf-8"))
    ]
    assert not found, found


def test_stack_vpc_is_read_from_every_page(fake_aws):
    """With --output text, a query that ends in |[0] prints None for each page without the VPC: clean_guardduty would
    get "None vpc-…" and stop the VPC deletion."""
    rc, out, calls = fake_aws.sourced("pai_stack_vpc", "PhysicalAiAutoBase", FAKE_VPC="vpc-0abc", FAKE_VPC_PAGES="3")
    # describe-stack-resources returns the first 100 resources only
    assert "cloudformation list-stack-resources --stack-name PhysicalAiAutoBase" in calls[0], calls
    assert (rc, out) == (0, "vpc-0abc") and "|[0]" not in calls[0], (out, calls)
    assert fake_aws.sourced("pai_stack_vpc", "PhysicalAiAutoBase", FAKE_VPC_PAGES="3")[:2] == (0, "")
    code = {p.relative_to(ROOT).as_posix(): code_only(p.read_text()) for p in sorted((ROOT / "bin").rglob("*.sh"))}
    assert [p for p, t in code.items() if "list-stack-resources" in t] == ["bin/lib/contract.sh"]
    assert code["bin/lib/contract.sh"].count("list-stack-resources") == 1
    for p in ("bin/deploy.sh", "bin/teardown.sh"):
        assert "pai_stack_vpc " in code[p], p


def test_contract_sh_missing_value_fails(fake_aws):
    assert fake_aws("get", "base", "data-bucket")[:2] == (1, "")
    assert fake_aws("get", "base", "data-bucket", FAKE_SSM="None")[:2] == (1, "")
    assert fake_aws()[0] == 2 and fake_aws("get", "base")[0] == 2


def test_smoke_contract_ok_passes_and_warns(tmp_path):
    """One describe-parameters call per component."""
    log = tmp_path / "aws.log"
    aws = 'echo "$*" >> "$FAKE_LOG"\nprintf "/pai-auto/base/data-bucket\\t/pai-auto/base/vpc-id\\n"\n'
    env = {**fake_aws_env(tmp_path, aws), "FAKE_LOG": str(log)}

    def run(*keys):
        log.write_text("")
        script = '. "$1/bin/lib/checks.sh"; shift; contract_ok us-east-2 base PhysicalAiAutoBase "$@"\n'
        r = run_bash(script, ROOT, *keys, capture_output=True, text=True, timeout=30, env=env)
        return r.stdout, log.read_text().splitlines()

    out, calls = run("data-bucket", "vpc-id")
    assert "PASS" in out and len(calls) == 1 and "Key=Path,Option=OneLevel,Values=/pai-auto/base" in calls[0], (
        out,
        calls,
    )
    out, _ = run("data-bucket", "gpu-sg-id")
    assert "WARN" in out and "gpu-sg-id" in out and "data-bucket" not in out.split("base/:")[-1], out
