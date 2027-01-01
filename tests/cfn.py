"""Offline synth of app.py and the CloudFormation template helpers of the tests.

Nothing reaches AWS, and cdk.context.json is never read or written. The xdist workers share one synth cache per run.
"""

from __future__ import annotations

import atexit
import functools
import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from filelock import FileLock

REPO_ROOT = Path(__file__).resolve().parent.parent

TEST_ACCOUNT = "123456789012"  # AWS documentation placeholder, never a real account
TEST_REGION = "us-east-2"
# conftest.py makes the cache in the controller, and the xdist workers inherit it
RUN_CACHE_ENV = "PAI_TEST_SYNTH_CACHE"

# Offline AZ lookups, as the CLI caches them: us-east-1 for the S3 Files skip-AZ path, us-west-2 for a second GPU region
AZ_CONTEXT = {
    f"availability-zones:account={TEST_ACCOUNT}:region={region}": [f"{region}{z}" for z in zones]
    for region, zones in (("us-east-2", "abc"), ("us-east-1", "abcdef"), ("us-west-2", "abcd"))
}

# -c replicateClips needs a destination: a placeholder bucket and cross-region KMS key.
REPLICA_CONTEXT = {
    "replicaBucket": "pai-test-gpu-bucket",
    "replicaKeyArn": f"arn:aws:kms:us-west-2:{TEST_ACCOUNT}:key/00000000-0000-0000-0000-000000000000",
    "replicaSources": "physicalai-av,own-rig",
}
# -c anonymise needs the sha256 of its two model files: placeholders.
ANON_CONTEXT = {"anonymiseFaceSha256": "a" * 64, "anonymiseLpSha256": "b" * 64}
# Attach mode, one subnet per AZ. Not in ALL_FLAGS: those tests expect the created VPCs (docs/design/network-attach.md).
ATTACH_CONTEXT = {
    "vpcId": "vpc-0123456789abcdef0",
    "vpcPrivateSubnets": "subnet-0123456789abcdef0:us-east-2a,subnet-0123456789abcdef1:us-east-2b,"
    "subnet-0123456789abcdef2:us-east-2c",
}
# Every -c gate that adds a stack or resources, billing ones too. Left out: desktopTrigger (the GPU-runtime checks
# forbid its RunInstances and PassRole), desktopBedrock (needs model ARNs, the desktop IAM checks assert no Bedrock),
# trackingResults (stays off), captionTags (a second writer of the tags files, refused with searchTags) and nag
# (test_synth.py adds it).
ALL_FLAGS = {
    "search": "true",
    "lineage": "true",
    "hyperpod": "true",
    "curate": "true",
    "autolabel": "true",
    "autolabelTrain": "true",
    "searchTags": "true",
    "cacheFill": "true",
    "lakeCacheFill": "true",  # on by default (an off() gate)
    "orchestration": "true",
    "orchestrationHyperPod": "true",
    "hyperpodLake": "true",
    "activateCostTags": "true",
    "dataLakeRead": "true",
    "replicateClips": "true",
    "lineageRuns": "true",
    "annotationRender": "true",
    "transferMultiview": "true",
    "anonymise": "true",
    "recordings": "true",
    "datasetImport": "true",
    "cosmos3": "true",
    "alpamayoExport": "true",
    "rolloutJudge": "true",
    "tracking": "true",
    "searchRuntime": "true",
    "flywheelSchedule": "true",
    "scenario": "true",
    **REPLICA_CONTEXT,
    **ANON_CONTEXT,
}

# PhysicalAiAutoLakeCacheFill needs a caption path (-c autoCaption, on by default) and -c lakeCacheFill
PIPELINE_STACKS = {
    "PhysicalAiAutoDataLake",
    "PhysicalAiAutoIngest",
    "PhysicalAiAutoLakeCacheFill",
    "PhysicalAiAutoQuery",
}
FLAGGED_PIPELINE_STACKS = {
    "PhysicalAiAutoSearch",
    "PhysicalAiAutoLineage",
    "PhysicalAiAutoSearchRuntime",
}
COMPONENT_STACKS = {
    "PhysicalAiAutoArtifacts",
    "PhysicalAiAutoBase",
    "PhysicalAiAutoNuRec",
    "PhysicalAiAutoAlpamayo",
    "PhysicalAiAutoAlpaSim",
    "PhysicalAiAutoTransfer",
    "PhysicalAiAutoDesktop",
    "PhysicalAiAutoGpuBatch",
    "PhysicalAiAutoOps",  # default on; -c ops=false removes it
}
FLAGGED_COMPONENT_STACKS = {
    "PhysicalAiAutoHyperPod",
    "PhysicalAiAutoCurate",
    "PhysicalAiAutoAutolabel",
    "PhysicalAiAutoAnnotation",
    "PhysicalAiAutoAutolabelTrain",
    "PhysicalAiAutoCacheFill",
    "PhysicalAiAutoOrchestration",
    "PhysicalAiAutoTransferMultiview",
    "PhysicalAiAutoCosmos3",
    "PhysicalAiAutoAlpamayoExport",
    "PhysicalAiAutoRolloutJudge",
    "PhysicalAiAutoTracking",
    "PhysicalAiAutoScenario",
}
# One VPC per region, none in attach mode (bin/lib/stacks.sh PAI_NETWORK_STACKS)
NETWORK_STACKS = {"PhysicalAiAutoNetwork"}
DEFAULT_STACKS = NETWORK_STACKS | PIPELINE_STACKS | COMPONENT_STACKS
# The data lake region's stacks. The network is in every region, the rest in a GPU region (bin/lib/stacks.sh
# PAI_DATA_LAKE_STACKS)
LAKE_STACKS = PIPELINE_STACKS | FLAGGED_PIPELINE_STACKS
ALL_STACKS = DEFAULT_STACKS | FLAGGED_PIPELINE_STACKS | FLAGGED_COMPONENT_STACKS


@dataclass
class Assembly:
    outdir: Path
    templates: dict[str, dict]
    manifest: dict
    stderr: str = ""
    errors: list[str] = field(default_factory=list)

    def resources(self, stack: str, rtype: str | None = None) -> dict[str, dict]:
        res = self.templates[stack].get("Resources", {})
        return {k: v for k, v in res.items() if rtype is None or v.get("Type") == rtype}

    def all_resources(self, rtype: str | None = None):
        """Yield (stack, logical_id, resource) over every stack."""
        for stack in sorted(self.templates):
            for lid, res in self.resources(stack, rtype).items():
                yield stack, lid, res


def _metadata_messages(manifest: dict, level: str) -> list[str]:
    out = []
    for name, art in (manifest.get("artifacts") or {}).items():
        for path, entries in (art.get("metadata") or {}).items():
            for e in entries:
                if e.get("type") == level:
                    out.append(f"{name}{path}: {e.get('data')}")
    return out


def open_run_cache() -> Path | None:
    """Make this run's synth cache and set RUN_CACHE_ENV. The caller deletes it. None in an xdist worker."""
    if os.environ.get(RUN_CACHE_ENV):
        return None
    path = Path(tempfile.mkdtemp(prefix="pai-synth-run-"))
    os.environ[RUN_CACHE_ENV] = str(path)
    return path


def _run_app(outdir: Path, context_json: str, region: str, config: str) -> tuple[int, str]:
    """Synthesize app.py into `outdir` and return its exit code and stderr."""
    if not shutil.which(os.environ.get("JSII_NODE", "node")):
        pytest.skip("CDK synth requires Node.js for jsii")
    settings = outdir / "pai.toml"  # never the checkout's
    settings.write_text(config)
    env = {
        **os.environ,
        "PAI_CONFIG": str(settings),
        "CDK_OUTDIR": str(outdir),
        "CDK_CONTEXT_JSON": context_json,
        "CDK_DEFAULT_ACCOUNT": TEST_ACCOUNT,
        "CDK_DEFAULT_REGION": region,
        # app.py's S3 Files AZ lookup runs the AWS CLI: keep it away from real credentials.
        **dict.fromkeys(("AWS_PROFILE", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"), ""),
        "AWS_CONFIG_FILE": os.devnull,
        "AWS_SHARED_CREDENTIALS_FILE": os.devnull,
        "AWS_EC2_METADATA_DISABLED": "true",
    }
    from helpers import run_python  # a late import: helpers imports this module

    proc = run_python("app.py", cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=600)
    return proc.returncode, proc.stderr


@functools.lru_cache(maxsize=None)
def _synth_cached(context_json: str, region: str, config: str = "") -> Assembly:
    shared = os.environ.get(RUN_CACHE_ENV)
    if shared:  # the first worker synthesizes, the others read its output
        key = hashlib.sha256(json.dumps([context_json, region, config]).encode()).hexdigest()[:32]
        outdir, done, part = (Path(shared) / f"{key}{end}" for end in ("", ".done.json", ".part.json"))
        with FileLock(Path(shared) / f"{key}.lock"):
            if not done.exists():  # done is written last: the synth ended
                shutil.rmtree(outdir, ignore_errors=True)  # what a killed worker left
                outdir.mkdir()
                rc, stderr = _run_app(outdir, context_json, region, config)
                part.write_text(json.dumps({"rc": rc, "stderr": stderr}))
                part.replace(done)
        result = json.loads(done.read_text())
        rc, stderr = result["rc"], result["stderr"]
    else:  # outside pytest: a synth of this process only
        outdir = Path(tempfile.mkdtemp(prefix="pai-synth-"))
        atexit.register(shutil.rmtree, outdir, ignore_errors=True)  # cloud assemblies hold staged asset copies
        rc, stderr = _run_app(outdir, context_json, region, config)
    if rc != 0:
        raise RuntimeError(f"app.py synth failed (rc={rc}):\n{stderr[-4000:]}")
    manifest = json.loads((outdir / "manifest.json").read_text())
    templates = {}
    for name, art in manifest.get("artifacts", {}).items():
        if art.get("type") == "aws:cloudformation:stack":
            tfile = art["properties"]["templateFile"]
            templates[name] = json.loads((outdir / tfile).read_text())
    return Assembly(
        outdir=outdir,
        templates=templates,
        manifest=manifest,
        stderr=stderr,
        errors=_metadata_messages(manifest, "aws:cdk:error"),
    )


def cdk_json_context(path: Path | None = None) -> dict:
    """The "@" feature flags of cdk.json, which the CLI merges and a bare app.py run does not."""
    ctx = json.loads((path or REPO_ROOT / "cdk.json").read_text()).get("context", {})
    return {k: v for k, v in ctx.items() if k.startswith("@")}


def synth(context: dict | None = None, region: str = TEST_REGION, config: str = "") -> Assembly:
    """Synthesize app.py offline, cached per argument. config is a pai.toml text. Without it, app.py reads none."""
    ctx = {**cdk_json_context(), **AZ_CONTEXT, **(context or {})}
    return _synth_cached(json.dumps(ctx, sort_keys=True), region, config)


def warnings(asm: Assembly) -> list[str]:
    """cdk:warning metadata messages of every stack."""
    return _metadata_messages(asm.manifest, "aws:cdk:warning")


# ---------------------------------------------------------------------------
# Template traversal
# ---------------------------------------------------------------------------
def base_id(lid: str) -> str:
    """A logical ID without the 8-hex hash CDK appends (GpuInstanceRole141744D4 -> GpuInstanceRole)."""
    return re.sub(r"[0-9A-F]{8}$", "", lid)


def project_tag(stack: str) -> str:
    """The Project tag of every stack (stacks/cost_tags.py PROJECT_TAG)."""
    return "pai-auto"


def as_list(v) -> list:
    if v is None:
        return []
    return list(v) if isinstance(v, list) else [v]


def render(value) -> str:
    """Render a CloudFormation value (intrinsics included) to a comparable string, such as "${X.Arn}/runs/*"."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and len(value) == 1:
        ((k, v),) = value.items()
        if k == "Ref":
            return "${%s}" % v
        if k == "Fn::GetAtt":
            return "${%s}" % ".".join(as_list(v))
        if k == "Fn::ImportValue":
            return "${import:%s}" % render(v)
        if k == "Fn::Join":
            sep, parts = v
            return sep.join(render(p) for p in parts)
        if k == "Fn::Sub":
            return v if isinstance(v, str) else v[0]
        if k == "Fn::Select":
            return "${select:%s}" % json.dumps(v, sort_keys=True)
    return json.dumps(value, sort_keys=True)


def iter_policy_statements(template: dict):
    """Yield (logical_id, policy_resource, statement) for every identity-policy statement."""
    for lid, res in (template.get("Resources") or {}).items():
        rtype = res.get("Type")
        props = res.get("Properties") or {}
        if rtype in ("AWS::IAM::Policy", "AWS::IAM::ManagedPolicy"):
            for st in (props.get("PolicyDocument") or {}).get("Statement", []) or []:
                yield lid, res, st
        elif rtype == "AWS::IAM::Role":
            for inline in props.get("Policies") or []:
                for st in (inline.get("PolicyDocument") or {}).get("Statement", []) or []:
                    yield lid, res, st


def role_logical_id(template: dict, prefix: str) -> str:
    """The unique AWS::IAM::Role whose logical ID starts with ``prefix``."""
    ids = [lid for lid, r in template["Resources"].items() if r["Type"] == "AWS::IAM::Role" and lid.startswith(prefix)]
    assert len(ids) == 1, f"expected one role starting with {prefix}, found {ids}"
    return ids[0]


def statements_for_role(asm: Assembly, stack: str, prefix: str) -> list[dict]:
    """A role's inline statements and those of policies in any stack that reference it by Ref or import."""
    lid = role_logical_id(asm.templates[stack], prefix)
    role = asm.templates[stack]["Resources"][lid]
    out = []
    for inline in role["Properties"].get("Policies") or []:
        out.extend(inline["PolicyDocument"]["Statement"])
    for s, tmpl in asm.templates.items():
        for res in (tmpl.get("Resources") or {}).values():
            if res.get("Type") not in ("AWS::IAM::Policy", "AWS::IAM::ManagedPolicy"):
                continue
            if any(
                (s == stack and r == {"Ref": lid})
                or (isinstance(r, dict) and "Fn::ImportValue" in r and lid in render(r) and stack in render(r))
                for r in as_list(res["Properties"].get("Roles"))
            ):
                out.extend(res["Properties"]["PolicyDocument"]["Statement"])
    return out


def is_allow(st: dict) -> bool:
    return st.get("Effect", "Allow") == "Allow"


def allow_statements_for_role(asm: Assembly, stack: str, prefix: str) -> list[dict]:
    return [st for st in statements_for_role(asm, stack, prefix) if is_allow(st)]


def managed_policy_arns(asm: Assembly, stack: str, prefix: str) -> list[str]:
    lid = role_logical_id(asm.templates[stack], prefix)
    return [render(a) for a in asm.templates[stack]["Resources"][lid]["Properties"].get("ManagedPolicyArns") or []]


def allowed_actions(statements: list[dict]) -> set[str]:
    return {a for st in statements if is_allow(st) for a in as_list(st.get("Action"))}


# ---------------------------------------------------------------------------
# Step Functions definitions
# ---------------------------------------------------------------------------
def state_machines(asm: Assembly, stack: str = "PhysicalAiAutoOrchestration") -> dict[str, dict]:
    """{StateMachineName: {"asl": parsed definition, "props": resource properties}}. Tokens become "TOKEN"."""
    out = {}
    for r in asm.resources(stack, "AWS::StepFunctions::StateMachine").values():
        d = r["Properties"]["DefinitionString"]
        out[r["Properties"]["StateMachineName"]] = {
            "asl": json.loads("".join(x if isinstance(x, str) else "TOKEN" for x in d["Fn::Join"][1])),
            "props": r["Properties"],
        }
    return out


def iter_states(asl: dict):
    """Yield (name, state) for every state, including those inside Map item processors and Parallel branches."""
    for name, st in asl["States"].items():
        yield name, st
        for sub in [st.get("ItemProcessor")] + list(st.get("Branches") or []):
            if sub:
                yield from iter_states(sub)


def stage_backends(asl: dict) -> set[str]:
    """The backends a stage machine offers (its Backend? choice)."""
    return {c["StringEquals"] for c in asl["States"]["Backend?"]["Choices"]}
