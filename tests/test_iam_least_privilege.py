"""IAM least privilege over the synthesized templates (cfn.ALL_FLAGS, offline). An Allow fails on (a) Action and
Resource "*", (b) AdministratorAccess, (c) an ARN with "*" for region and account, (d) Resource "*" with an action
outside LEGITIMATE_WILDCARD_ALLOWLIST. Do not weaken a check: scope the grant, or list the action with its reason."""

from __future__ import annotations

import fnmatch
import json
import re

import pytest

import cfn
import runners
from helpers import code_only
from stacks import layout, pins

# ---------------------------------------------------------------------------------------------------------
# Actions allowed with Resource "*": none has resource-level permissions in the IAM reference
# ---------------------------------------------------------------------------------------------------------
LEGITIMATE_WILDCARD_ALLOWLIST: frozenset[str] = frozenset(
    {
        "ec2:DescribeTags",  # the GPU dispatcher reads its AlpamayoVersion tag
        "ecr:GetAuthorizationToken",  # registry-level token
        "logs:PutResourcePolicy",  # the OpenSearch log-group policy (AwsCustomResource)
        "logs:DeleteResourcePolicy",  # the same, on delete
        # Ops collector: instances by Stage tag. Runner roles: the claim checks that the last attempt's instance ended
        "ec2:DescribeInstances",
        "batch:DescribeJobQueues",  # Ops collector: queue depth
        "batch:ListJobs",
        # Step Functions .sync polls the job. Batch job roles: the claim checks that the last attempt's job ended
        "batch:DescribeJobs",
        # the EC2 runner Lambda's capacity fallback: subnet AZs and type x AZ offerings
        "ec2:DescribeSubnets",
        "ec2:DescribeInstanceTypeOfferings",
        # the same Lambda: the reservation of a RESERVATION launch
        "ec2:DescribeCapacityReservations",
        # Step Functions logging and X-Ray tracing: AWS documents Resource "*"
        # (docs.aws.amazon.com/step-functions/latest/dg/cw-logs.html, xray-iam.html)
        "logs:CreateLogDelivery",
        "logs:DeleteLogDelivery",
        "logs:DescribeLogGroups",
        "logs:DescribeResourcePolicies",
        "logs:GetLogDelivery",
        "logs:ListLogDeliveries",
        "logs:UpdateLogDelivery",
        "xray:GetSamplingRules",
        "xray:GetSamplingTargets",
        "xray:PutTelemetryRecords",
        "xray:PutTraceSegments",
        # Ops -c activateCostTags=true: an account-level billing setting
        "ce:UpdateCostAllocationTagsStatus",
    }
)

# Resource "*" accepted only with this condition, by action.
CONDITIONED_WILDCARD = {
    # Search / Lineage self-terminate, by tag
    "ec2:TerminateInstances": lambda cond: "aws:ResourceTag/Project" in json.dumps(cond),
    # Else a role could grant itself Decrypt on any IAM-delegated key. A guard: unused on "*".
    "kms:CreateGrant": lambda cond: cond.get("Bool", {}).get("kms:GrantIsForAWSResource") == "true",
    # Ops collector: its own namespace only
    "cloudwatch:PutMetricData": lambda cond: "cloudwatch:namespace" in json.dumps(cond),
}

# The only statements exempt from (d), by (stack, Sid), pinned to their exact actions
KNOWN_BROAD_STATEMENTS = {
    # PreflightCheck VPC Lambda: no resource-level permissions. DenyEc2FromFunctionCode keeps them from its code
    ("PhysicalAiAutoBase", "LambdaVpcReads"): frozenset({"ec2:DescribeNetworkInterfaces", "ec2:DescribeSubnets"}),
    # CreateFunction accepts it only on "*". The same deny keeps it from the function code
    ("PhysicalAiAutoBase", "LambdaVpcDeleteInterface"): frozenset({"ec2:DeleteNetworkInterface"}),
}

# (c) exempt: the AWS-documented S3 Files sync-role policy (writes conditioned on events:ManagedBy)
STAR_STAR_ARN_EXCEPTIONS = {
    ("PhysicalAiAutoBase", "CacheSyncRole"),
    ("PhysicalAiAutoBase", "RunsSyncRole"),
}

_ARN_SERVICE_STAR_STAR = re.compile(r"arn:(aws[a-z-]*|\$\{AWS::Partition\}):[a-z0-9-]+:\*:\*:")


def assert_iam_least_privilege(template: dict, stack: str) -> None:
    """Checks (a)-(d) over one synthesized template (dict)."""
    for lid, res in (template.get("Resources") or {}).items():
        if res.get("Type") == "AWS::IAM::Role":
            for arn in res.get("Properties", {}).get("ManagedPolicyArns") or []:
                assert ":policy/AdministratorAccess" not in json.dumps(arn), (
                    f"[{stack}] role {lid} attaches AdministratorAccess"
                )

    for lid, _res, st in cfn.iter_policy_statements(template):
        if not cfn.is_allow(st):
            continue
        actions = cfn.as_list(st.get("Action"))
        resources = cfn.as_list(st.get("Resource"))
        sid = st.get("Sid")
        assert not ("*" in actions and "*" in resources), f"[{stack}] {lid} grants Action '*' AND Resource '*'"
        if not any(lid.startswith(p) for s, p in STAR_STAR_ARN_EXCEPTIONS if s == stack):
            for r in resources:
                assert not _ARN_SERVICE_STAR_STAR.search(cfn.render(r)), (
                    f"[{stack}] {lid} uses a region+account wildcard ARN: {cfn.render(r)}"
                )
        if "*" in resources:
            known = KNOWN_BROAD_STATEMENTS.get((stack, sid), frozenset())
            bad = []
            for a in actions:
                if a in LEGITIMATE_WILDCARD_ALLOWLIST or a in known:
                    continue
                check = CONDITIONED_WILDCARD.get(a)
                if check and check(st.get("Condition") or {}):
                    continue
                bad.append(a)
            assert not bad, (
                f"[{stack}] {lid} grants Resource '*' for {bad}, which are not in LEGITIMATE_WILDCARD_ALLOWLIST. "
                f"Scope the resource, or add the action with a reason if it has no resource-level permissions."
            )


def test_iam_least_privilege(full_asm):
    for stack, template in full_asm.templates.items():
        assert_iam_least_privilege(template, stack)


def test_no_tag_grant_waits_for_a_conditional_write_header(full_asm):
    """s3:PutObjectTagging of a tagged create has no if-none-match or if-match, so a conditioned tag grant denies it.
    A create-only grant gives its tag in a statement of its own (storage.only_tag)."""
    bad = [
        (s, st.get("Sid"))
        for s, t in full_asm.templates.items()
        for _lid, _r, st in cfn.iter_policy_statements(t)
        if st.get("Effect", "Allow") == "Allow"
        and "s3:PutObjectTagging" in cfn.as_list(st.get("Action"))
        and any(k in ("s3:if-none-match", "s3:if-match") for op in (st.get("Condition") or {}).values() for k in op)
    ]
    assert not bad, bad


def test_known_broad_statements_match_the_templates(full_asm):
    found = {
        (s, st.get("Sid")): frozenset(cfn.as_list(st.get("Action")))
        for s, t in full_asm.templates.items()
        for _lid, _r, st in cfn.iter_policy_statements(t)
    }
    for key, actions in KNOWN_BROAD_STATEMENTS.items():
        assert key in found, f"remove from KNOWN_BROAD_STATEMENTS (no longer present): {key}"
        assert found[key] == actions, (
            f"{key} changed: added {sorted(found[key] - actions)}, removed {sorted(actions - found[key])}"
        )


# Each rule fails a template that breaks it.
def _policy(statements: list) -> dict:
    return {
        "Resources": {"P": {"Type": "AWS::IAM::Policy", "Properties": {"PolicyDocument": {"Statement": statements}}}}
    }


ADMIN_ROLE = {
    "Resources": {
        "R": {
            "Type": "AWS::IAM::Role",
            "Properties": {
                "ManagedPolicyArns": [
                    {"Fn::Join": ["", ["arn:", {"Ref": "AWS::Partition"}, ":iam::aws:policy/AdministratorAccess"]]}
                ]
            },
        }
    }
}


@pytest.mark.parametrize(
    "template,stack,match",
    [
        (_policy([{"Effect": "Allow", "Action": "*", "Resource": "*"}]), "x", "Action '\\*' AND"),
        (ADMIN_ROLE, "x", "AdministratorAccess"),
        (
            _policy([{"Effect": "Allow", "Action": ["ssm:GetParameter"], "Resource": ["arn:aws:ssm:*:*:parameter/x"]}]),
            "x",
            "region\\+account wildcard",
        ),
        (
            _policy(
                [
                    {
                        "Effect": "Allow",
                        "Action": ["events:PutRule"],
                        "Resource": [{"Fn::Join": ["", ["arn:", {"Ref": "AWS::Partition"}, ":events:*:*:rule/x"]]}],
                    }
                ]
            ),
            "x",
            "region\\+account wildcard",
        ),
        (
            _policy([{"Effect": "Allow", "Action": ["s3:GetObject"], "Resource": "*"}]),
            "x",
            "not in LEGITIMATE_WILDCARD_ALLOWLIST",
        ),
        (
            _policy([{"Effect": "Allow", "Action": "ec2:TerminateInstances", "Resource": "*"}]),
            "x",
            "TerminateInstances",
        ),
        (
            _policy(
                [
                    {
                        "Effect": "Allow",
                        "Sid": "LambdaVpcReads",
                        "Resource": "*",
                        "Action": ["ec2:DescribeNetworkInterfaces", "secretsmanager:GetSecretValue"],
                    }
                ]
            ),
            "PhysicalAiAutoBase",
            "secretsmanager",
        ),
    ],
    ids=["star-star", "admin", "star-arn", "star-arn-partition", "unlisted", "terminate-unconditioned", "known-broad"],
)
def test_guard_catches(template, stack, match):
    with pytest.raises(AssertionError, match=match):
        assert_iam_least_privilege(template, stack)


def test_guard_passes_scoped_allowlisted_conditioned_and_deny_statements():
    assert_iam_least_privilege(
        _policy(
            [
                {"Effect": "Allow", "Action": ["s3:GetObject"], "Resource": ["arn:aws:s3:::bucket/runs/*"]},
                {"Effect": "Allow", "Action": ["ecr:GetAuthorizationToken"], "Resource": "*"},
                {"Effect": "Allow", "Action": ["iam:PassRole"], "Resource": ["arn:aws:iam::123456789012:role/r"]},
                {
                    "Effect": "Allow",
                    "Action": "ec2:TerminateInstances",
                    "Resource": "*",
                    "Condition": {"StringEquals": {"aws:ResourceTag/Project": "x"}},
                },
                {"Effect": "Deny", "Action": "*", "Resource": "*"},
            ]
        ),
        "x",
    )


# ---------------------------------------------------------------------------------------------------------
# Prefix scopes of the runtime roles
# ---------------------------------------------------------------------------------------------------------
# (stack, role logical-ID prefix) of every GPU runtime role
GPU_RUNTIME_ROLES = [
    ("PhysicalAiAutoBase", "GpuInstanceRole"),  # EC2: Transfer / NuRec / Curate / Autolabel
    ("PhysicalAiAutoBase", "AlpamayoInstanceRole"),
    ("PhysicalAiAutoBase", "AlpaSimInstanceRole"),
    ("PhysicalAiAutoGpuBatch", "NuRecJobRole"),  # Batch: NuRec / NuRec AV
    ("PhysicalAiAutoGpuBatch", "TransferJobRole"),
    ("PhysicalAiAutoGpuBatch", "AlpaSimJobRole"),
    ("PhysicalAiAutoGpuBatch", "NuRecAvExecutionRole"),  # the ECS agent pulls the NuRec images
    ("PhysicalAiAutoDesktop", "DesktopInstanceRole"),
    ("PhysicalAiAutoAnnotation", "AnnotationInstanceRole"),  # auto-label overlay rendering
    ("PhysicalAiAutoAutolabelTrain", "AutolabelTrainInstanceRole"),
    ("PhysicalAiAutoCosmos3", "Cosmos3InstanceRole"),  # World Scenario Map controls
    ("PhysicalAiAutoAlpamayoExport", "AlpamayoExportInstanceRole"),  # Alpamayo (1) export
    ("PhysicalAiAutoRolloutJudge", "RolloutJudgeInstanceRole"),
]
GPU_READ_PREFIXES = {"code/scripts", "code/config", "datasets", "clips", "runs", "cache", "ncore"}
# Each role's run folders and the NuRec reuse index, pinned exactly: a wider or a narrower grant fails.
# test_runner_write_destinations_are_granted checks them against the scripts.
REUSE = "state/reuse/stage=nurec"
GPU_WRITE_PREFIXES = {
    "GpuInstanceRole": {
        "runs/stage=transfer",
        "runs/stage=nurec",
        "runs/stage=nurec-render",
        "runs/stage=curate",
        "runs/stage=autolabel",
        REUSE,
    },
    "AlpamayoInstanceRole": {
        "runs/stage=alpamayo1",
        "runs/stage=alpamayo15",
        "runs/stage=alpamayo2super",
        "runs/stage=alpamayo2edge",
        "runs/stage=alpamayo2edgesft",
    },
    # these four share the AlpaSim launch template
    "AlpaSimInstanceRole": {
        "runs/stage=alpasim",
        "runs/stage=alpagym",
        "runs/stage=nurec-serve",
        "runs/stage=alpasim-env",
    },
    "NuRecJobRole": {"runs/stage=nurec", REUSE},
    "TransferJobRole": {"runs/stage=transfer"},
    "AlpaSimJobRole": {"runs/stage=alpasim"},
    "NuRecAvExecutionRole": set(),
    # ${aws:userid} is <role-id>:<instance-id>
    "DesktopInstanceRole": {"desktop/logs", "runs/desktop/labels", "desktop/workspace/${aws:userid}"},
    "AnnotationInstanceRole": {"runs/stage=annotation"},
    "AutolabelTrainInstanceRole": {"runs/stage=autolabel-train"},
    "Cosmos3InstanceRole": {"runs/stage=cosmos3"},
    "AlpamayoExportInstanceRole": {"runs/stage=alpamayo-export"},
    "RolloutJudgeInstanceRole": {"runs/stage=rollout-judge"},
}
# Desktop data lake reads: clips/ with -c dataLakeRead=true, search results with -c search=true
DESKTOP_LAKE_READ = {"runs/stage=search-query", "clips"}
# Operator-uploaded AlpaSim drivers (--driver-plugin). Not AlpaSimJobRole: Batch refuses plugins, and its jobs have
# host root and IMDS.
MODELS_PREFIX = "models/alpasim"
MODELS_READERS = {"AlpaSimInstanceRole": "PhysicalAiAutoBase", "DesktopInstanceRole": "PhysicalAiAutoDesktop"}
# The map.xodr of each imported drive: read only, by the roles that run AlpaSim or AlpaGym with SCENE_MAP
SCENE_MAPS = "maps/source=*/drive_id=*/run_id=*/map.xodr"
SCENE_MAP_READERS = {"AlpaSimInstanceRole", "AlpaSimJobRole", "DesktopInstanceRole"}
S3_WRITE = re.compile(r"^s3:(Put|Abort|Create|Restore|Replicate)")
S3_DELETE = re.compile(r"^s3:(\*|.*Delete.*)$")

# The buckets as deploy-time SSM parameters of the storage stacks, no export
_GPU_BUCKET = r"arn:aws:s3:::\$\{SsmParameterValuepaiautoartifactsbucket[0-9A-F]+Parameter\}"
_DATALAKE = r"arn:aws:s3:::\$\{SsmParameterValuepaiautodatalakebucket[0-9A-F]+Parameter\}"
_RESTRICTED = r"arn:aws:s3:::\$\{SsmParameterValuepaiautodatalakerestrictedbucket[0-9A-F]+Parameter\}"
# The catalogue by name (app.py CATALOG): a GPU Region cannot read the home Region's SSM contract
_CATALOG = r"arn:aws:s3:::pai-auto-datalake-123456789012-us-east-2-an"
# A GPU Region's artifacts bucket by name, for the home Region's export job (app.py export_target)
_ARTIFACTS_NAMED = r"arn:aws:s3:::pai-auto-artifacts-123456789012-us-east-2-an"
_ARTIFACTS = f"(?:{_GPU_BUCKET}|{_ARTIFACTS_NAMED})"
# Runner roles read and write the status records of their run folders, with the record tag
STATUS_ACTIONS = ["s3:GetObject", "s3:PutObject", "s3:PutObjectTagging"]


def _status(write_prefixes) -> set[str]:
    """The status records of these runs/stage=<stage> or runs/<stage> write prefixes."""
    return {
        "catalog/status/stage=" + w.split("/")[1].rpartition("=")[2] for w in write_prefixes if w.startswith("runs/")
    }


def _object_prefix(resource: str, bucket_re: str) -> str | None:
    """'bucket', the prefix of '<bucket>/<prefix>/*', '*' for '<bucket>/*', a key pattern, or None (another bucket)."""
    m = re.fullmatch(bucket_re + r"(?:/(?P<key>.+))?", resource)
    if not m:
        return None
    key = m.group("key")
    if key is None:
        return "bucket"
    return key[:-2] if key.endswith("/*") else key


def _covers(resource: str, key: str, bucket_re: str = _GPU_BUCKET) -> bool:
    """True when the S3 resource ("*" included) covers the object key in that bucket."""
    m = re.fullmatch(bucket_re + r"/(?P<key>.+)", resource)
    return resource == "*" or bool(m and fnmatch.fnmatchcase(key, m.group("key")))


def _s3_statements(statements):
    for st in statements:
        if cfn.is_allow(st):
            acts = [a for a in cfn.as_list(st.get("Action")) if a.startswith("s3:")]
            if acts:
                yield acts, [cfn.render(r) for r in cfn.as_list(st.get("Resource"))]


@pytest.mark.parametrize("stack,role", GPU_RUNTIME_ROLES)
def test_gpu_runtime_role_is_prefix_scoped(full_asm, stack, role):
    """Deletes: test_only_the_listed_roles_delete_and_only_their_prefixes."""
    written, reads_models, reads_maps, statuses = set(), False, False, set()
    for acts, resources in _s3_statements(cfn.statements_for_role(full_asm, stack, role)):
        writes = [a for a in acts if S3_WRITE.match(a)]
        for r in resources:
            if role == "DesktopInstanceRole" and re.fullmatch(r"arn:aws:s3:::dcv-license\.[a-z0-9-]+/\*", r):
                assert acts == ["s3:GetObject"], f"{role}: DCV licence bucket must be GetObject only: {acts}"
                continue
            status = _object_prefix(r, _CATALOG)
            if status is not None:  # its own stages' status records only
                assert status in _status(GPU_WRITE_PREFIXES[role]) and role != "DesktopInstanceRole", (role, r)
                assert sorted(acts) == STATUS_ACTIONS, (role, acts)
                statuses.add(status)
                continue
            lake = _object_prefix(r, _DATALAKE)
            if lake is not None and role == "DesktopInstanceRole":
                assert lake in DESKTOP_LAKE_READ | {"bucket"}, (
                    f"{role}: data lake grant beyond {DESKTOP_LAKE_READ}: {r}"
                )
                assert acts == (["s3:GetObject"] if lake != "bucket" else ["s3:ListBucket"]), (
                    f"{role}: data lake {lake}: {acts} (read only)"
                )
                continue
            if lake is not None and role != "DesktopInstanceRole":
                assert lake in ("clips", "bucket"), f"{role}: data lake grant beyond clips/: {r}"
                assert acts == (["s3:GetObject"] if lake == "clips" else ["s3:ListBucket"]), (
                    f"{role}: data lake {lake}: {acts} (GetObject on clips/* / ListBucket only)"
                )
                continue
            prefix = _object_prefix(r, _GPU_BUCKET)
            assert prefix is not None, f"{role}: S3 grant outside the artifacts bucket: {r}"
            assert prefix != "*", f"{role}: whole-bucket object grant {r}"
            if prefix == "bucket":
                assert not writes, f"{role}: write action on the bucket ARN itself: {writes}"
                continue
            if role == "DesktopInstanceRole" and prefix == "desktop/repo-*":  # repository bundle (read only)
                assert not writes, f"{role}: write action on the repository bundle desktop/repo-*: {writes}"
                continue
            if prefix == MODELS_PREFIX:
                assert role in MODELS_READERS, f"{role}: reads {MODELS_PREFIX}/* (only {sorted(MODELS_READERS)} may)"
                assert not writes, f"{role}: write action on {MODELS_PREFIX}/*: {writes} (the operator uploads them)"
                reads_models = True
                continue
            if prefix == SCENE_MAPS:
                assert role in SCENE_MAP_READERS and not writes, (role, acts)
                reads_maps = True
                continue
            assert not prefix.startswith("maps/"), f"{role}: {r} (only {SCENE_MAPS}, and only for {SCENE_MAP_READERS})"
            if writes:
                assert prefix in GPU_WRITE_PREFIXES[role], (
                    f"{role}: {writes} on {prefix}/* — this role may write only {sorted(GPU_WRITE_PREFIXES[role])} "
                    f"(code/scripts/ and code/config/ are written by the CDK BucketDeployment alone)"
                )
                written.add(prefix)
                continue
            # a role reads its own write prefix: training continues from an earlier run
            assert (
                prefix in GPU_READ_PREFIXES
                or any(prefix.startswith(p + "/") for p in GPU_READ_PREFIXES)
                or prefix in GPU_WRITE_PREFIXES[role]
            ), f"{role}: unexpected prefix {prefix!r} in {r}"
    assert written == GPU_WRITE_PREFIXES[role], (
        f"{role} writes {sorted(written)}, expected {sorted(GPU_WRITE_PREFIXES[role])}"
    )
    want = set() if role in ("DesktopInstanceRole", "NuRecAvExecutionRole") else _status(GPU_WRITE_PREFIXES[role])
    assert statuses == want, f"{role} reads and writes the status records {sorted(statuses)}, expected {sorted(want)}"
    assert reads_models == (role in MODELS_READERS), f"{role}: reads {MODELS_PREFIX}/*: {reads_models}"
    assert reads_maps == (role in SCENE_MAP_READERS), f"{role}: reads {SCENE_MAPS}: {reads_maps}"


# Roles that run third-party model code on PhysicalAI-AV data read only their runs, inputs, cache and scripts
THIRD_PARTY_READS = {
    # runs/stage=scenario: the route b previews (--scenario-run), which no GPU job writes
    ("PhysicalAiAutoCosmos3", "Cosmos3InstanceRole"): {
        "runs/stage=cosmos3",
        "runs/stage=scenario",
        "clips",
        "datasets",
        "ncore",
    },
    ("PhysicalAiAutoAlpamayoExport", "AlpamayoExportInstanceRole"): {"runs/stage=alpamayo-export", "datasets/alpamayo"},
    ("PhysicalAiAutoRolloutJudge", "RolloutJudgeInstanceRole"): {
        "runs/stage=alpasim",
        "runs/stage=alpasim-batch",
        "runs/stage=flywheel-mine",
        "runs/stage=flywheel-label-sample",
        "runs/stage=rollout-judge",
    },
}


@pytest.mark.parametrize("stack,role", sorted(THIRD_PARTY_READS))
def test_third_party_code_roles_read_only_their_inputs(full_asm, stack, role):
    statements = cfn.statements_for_role(full_asm, stack, role)
    reads = set()
    for acts, resources in _s3_statements(statements):
        if any(a.startswith("s3:GetObject") for a in acts):
            reads |= {_object_prefix(r, _GPU_BUCKET) for r in resources} - {"bucket", None}
    assert reads == {"code/scripts", "cache"} | THIRD_PARTY_READS[(stack, role)], reads
    if role == "RolloutJudgeInstanceRole":  # no secret: its model comes from the shared cache only
        assert not [a for a in cfn.allowed_actions(statements) if a.startswith("secretsmanager:")]


def test_read_only_cache_roles_list_only_the_fill_markers(full_asm):
    """They link only the models that the fill job marked complete, and the fill role stays the only writer."""
    for stack, role in THIRD_PARTY_READS:
        statements = [st for st in cfn.statements_for_role(full_asm, stack, role) if cfn.is_allow(st)]
        markers = [st for st in statements if st.get("Sid") == "ListCacheFillMarkers"]
        assert len(markers) == 1 and cfn.as_list(markers[0]["Action"]) == ["s3:ListBucket"], markers
        assert markers[0]["Condition"] == {"StringLike": {"s3:prefix": ["cache-fill/markers/*"]}}, markers
        assert not [st for st in statements if "cache-fill/" in json.dumps(st.get("Resource"))], role


# The runner Lambda reads to validate a driver. The BucketDeployment writes bucket-wide but syncs code/ only.
MODELS_PRINCIPALS = {
    **{(stack, role): "read" for role, stack in MODELS_READERS.items()},
    ("PhysicalAiAutoOrchestration", "Ec2RunnerServiceRole"): "read",
    ("PhysicalAiAutoBase", "CustomCDKBucketDeployment"): "write",
}
_SAMPLE_MODEL_KEYS = (
    "models/alpasim/my-driver/my_driver-1.0-py3-none-any.whl",
    "models/alpasim/my-driver/weights/v1/x",
)


def test_models_prefix_is_read_only_for_its_principals(full_asm):
    """Only the operator's credentials put a driver."""
    found: dict[tuple[str, str], str] = {}
    for stack, lid, statements in _role_statements(full_asm):
        for acts, resources in _s3_statements(statements):
            if any(_covers(r, k) for r in resources for k in _SAMPLE_MODEL_KEYS):
                kind = "write" if any(S3_WRITE.match(a) or S3_DELETE.match(a) for a in acts) else "read"
                k = _key((stack, lid), MODELS_PRINCIPALS)
                assert k, f"{stack}/{lid}: {acts} covers models/alpasim/* (only {sorted(MODELS_PRINCIPALS)})"
                found[k] = "write" if "write" in (kind, found.get(k)) else "read"
    assert found == MODELS_PRINCIPALS, found
    # the runner Lambda lists only by s3:prefix
    lists = [
        s
        for s in cfn.statements_for_role(full_asm, "PhysicalAiAutoOrchestration", "Ec2RunnerServiceRole")
        if "s3:ListBucket" in cfn.as_list(s.get("Action"))
    ]
    assert lists and all(s["Condition"]["StringLike"]["s3:prefix"] for s in lists)
    assert any("models/alpasim/*" in s["Condition"]["StringLike"]["s3:prefix"] for s in lists)
    # the BucketDeployment prunes only its destination prefixes, none under models/
    prefixes = {
        r["Properties"].get("DestinationBucketKeyPrefix")
        for _s, _l, r in full_asm.all_resources("Custom::CDKBucketDeployment")
        if "paiautoartifactsbucket" in json.dumps(r["Properties"])
    }
    assert prefixes and all(p and not p.startswith("models") for p in prefixes), prefixes


def _desktop_lake_policies(asm: cfn.Assembly) -> dict[str, dict]:
    return {
        lid: r
        for lid, r in asm.resources("PhysicalAiAutoDesktop", "AWS::IAM::ManagedPolicy").items()
        if lid.startswith(("DesktopLakeClipsPolicy", "DesktopSearchReadPolicy"))
    }


def test_desktop_reads_data_lake_clips_with_data_lake_read_alone(default_asm):
    """Without the flag it reads nothing. The search results need -c search=true."""
    assert not _desktop_lake_policies(default_asm)
    asm = cfn.synth({"dataLakeRead": "true"})
    pols = _desktop_lake_policies(asm)
    assert [lid.startswith("DesktopLakeClipsPolicy") for lid in pols] == [True], sorted(pols)
    sts = next(iter(pols.values()))["Properties"]["PolicyDocument"]["Statement"]
    assert sorted(a for st in sts for a in cfn.as_list(st["Action"])) == [
        "kms:Decrypt",
        "s3:GetObject",
        "s3:ListBucket",
    ]
    gets = [cfn.render(r) for st in sts if st["Action"] == "s3:GetObject" for r in cfn.as_list(st["Resource"])]
    assert [_object_prefix(r, _DATALAKE) for r in gets] == ["clips"], gets
    lst = next(st for st in sts if st["Action"] == "s3:ListBucket")
    assert [_object_prefix(cfn.render(r), _DATALAKE) for r in cfn.as_list(lst["Resource"])] == ["bucket"]
    assert lst["Condition"] == {"StringLike": {"s3:prefix": ["clips/*"]}}
    kms = next(st for st in sts if st["Action"] == "kms:Decrypt")
    assert list(kms["Condition"]["StringEquals"]) == ["kms:ViaService"]
    assert "PhysicalAiAutoDataLake" in asm.manifest["artifacts"]["PhysicalAiAutoDesktop"]["dependencies"]


def test_gpu_runtime_roles_have_no_ec2_lifecycle_or_admin(full_asm):
    """Instances stop with shutdown -h and the launch template's shutdown behaviour."""
    lifecycle = {"ec2:TerminateInstances", "ec2:StopInstances", "ec2:RunInstances", "iam:PassRole"}
    for stack, role in GPU_RUNTIME_ROLES:
        acts = cfn.allowed_actions(cfn.statements_for_role(full_asm, stack, role))
        forbidden = {a for a in acts if a in lifecycle or a.endswith(":*") or a == "*"}
        assert not forbidden, f"{role}: {sorted(forbidden)}"
        managed = cfn.managed_policy_arns(full_asm, stack, role)
        assert all(m.endswith(":iam::aws:policy/AmazonSSMManagedInstanceCore") for m in managed), (role, managed)
        assert not (managed and stack == "PhysicalAiAutoGpuBatch"), f"{role}: a Batch job role needs no managed policy"


def test_no_s3_star_anywhere(full_asm):
    hits = [
        (s, lid)
        for s, t in full_asm.templates.items()
        for lid, _r, st in cfn.iter_policy_statements(t)
        if cfn.is_allow(st) and {"s3:*", "*"} & set(cfn.as_list(st.get("Action")))
    ]
    assert not hits, hits


# The roles that delete S3 objects: an unlisted deleter or a stale entry fails
# Bucket-wide: the BucketDeployment prune
BUCKET_WIDE_DELETE_ALLOWED = {
    ("PhysicalAiAutoBase", "CustomCDKBucketDeployment"),
    ("PhysicalAiAutoIngest", "CustomCDKBucketDeployment"),
    ("PhysicalAiAutoSearch", "CustomCDKBucketDeployment"),
    ("PhysicalAiAutoLineage", "CustomCDKBucketDeployment"),
}
# S3 Files sync roles (AWS-documented): deletes on the synced prefix propagate from the file system
SYNC_ROLE_DELETES = {("PhysicalAiAutoBase", "CacheSyncRole"): "cache", ("PhysicalAiAutoBase", "RunsSyncRole"): "runs"}
# s3:DeleteObject only, never DeleteObjectVersion: the runner Lambda frees its concurrency slot, sfn_inbox.sh moves
# the HyperPod requests
PREFIX_DELETES = {
    ("PhysicalAiAutoOrchestration", "Ec2RunnerServiceRole"): {"state/orchestration/runner-slots"},
    ("PhysicalAiAutoHyperPod", "ClusterExecRole"): {
        "state/hyperpod/inbox",
        "state/hyperpod/cancel",
        "state/hyperpod/submitted",
    },
}


def _role_statements(asm):
    """(stack, role logical ID, its statements) for every AWS::IAM::Role."""
    for stack, tmpl in asm.templates.items():
        for lid, r in tmpl["Resources"].items():
            if r["Type"] == "AWS::IAM::Role":
                yield stack, lid, cfn.statements_for_role(asm, stack, lid)


def _key(found_lid: tuple[str, str], table) -> tuple[str, str] | None:
    return next((k for k in table if k[0] == found_lid[0] and found_lid[1].startswith(k[1])), None)


def test_only_the_listed_roles_delete_and_only_their_prefixes(full_asm):
    grants: dict[tuple[str, str], list] = {}
    for stack, lid, statements in _role_statements(full_asm):
        for acts, resources in _s3_statements(statements):
            if dels := [a for a in acts if S3_DELETE.match(a)]:
                grants.setdefault((stack, lid), []).append((dels, resources))
    unexpected, stale = _match_prefixes(set(grants), [*BUCKET_WIDE_DELETE_ALLOWED, *SYNC_ROLE_DELETES, *PREFIX_DELETES])
    assert not unexpected, f"roles with s3 delete permissions: {sorted(unexpected)}"
    assert not stale, f"no longer delete, remove them from the tables: {sorted(stale)}"
    seen = {}
    for found, role_grants in grants.items():
        if _key(found, BUCKET_WIDE_DELETE_ALLOWED):
            continue
        sync, prefix_role = _key(found, SYNC_ROLE_DELETES), _key(found, PREFIX_DELETES)
        for dels, resources in role_grants:
            prefixes = {_object_prefix(r, _GPU_BUCKET) for r in resources}
            if sync:
                assert prefixes == {SYNC_ROLE_DELETES[sync]}, (found, resources)
            else:
                assert dels == ["s3:DeleteObject"], f"{found}: {dels} (DeleteObject only, never DeleteObjectVersion)"
                seen.setdefault(prefix_role, set()).update(prefixes)
    assert seen == PREFIX_DELETES, seen


# ---------------------------------------------------------------------------------------------------------
# The flag-gated runtime roles
# ---------------------------------------------------------------------------------------------------------
def _grants_by_kind(asm, stack, role, bucket_re):
    """(reads, writes, bucket-ARN actions) of one bucket for one role, deletes skipped; no whole-bucket grant."""
    reads, writes, lists = set(), set(), set()
    for acts, resources in _s3_statements(cfn.statements_for_role(asm, stack, role)):
        if any(S3_DELETE.match(a) for a in acts):
            continue
        for r in resources:
            p = _object_prefix(r, bucket_re)
            if p is None:
                continue
            assert p != "*", f"{role}: whole-bucket object grant {acts} on {r}"
            if p == "bucket":
                lists.update(acts)
            else:
                (writes if any(S3_WRITE.match(a) for a in acts) else reads).add(p)
    return reads, writes, lists


def test_hyperpod_cluster_role_is_prefix_scoped(full_asm):
    statements = cfn.statements_for_role(full_asm, "PhysicalAiAutoHyperPod", "ClusterExecRole")
    reads, writes, lists = _grants_by_kind(full_asm, "PhysicalAiAutoHyperPod", "ClusterExecRole", _GPU_BUCKET)
    assert reads == GPU_READ_PREFIXES - {"cache"} | {
        "state/hyperpod/inbox",
        "state/hyperpod/cancel",
        "state/hyperpod/submitted",
        "state/hyperpod/jobs",
    }, reads
    assert writes == {
        "runs/stage=alpagym",
        "state/hyperpod/inbox",
        "state/hyperpod/submitted",
        "state/hyperpod/cancelled",
        "state/hyperpod/rejected",
        "state/hyperpod/failed",
        "state/hyperpod/jobs",
    }, writes
    # the status records of its runs, and of Stage 3 with the data lake
    status = {p for _a, rs in _s3_statements(statements) for p in (_object_prefix(r, _CATALOG) for r in rs) if p}
    assert status == _status(["runs/alpagym/*", "runs/caption/*"]), status
    assert not [a for a in lists if S3_WRITE.match(a)], lists


def _hyperpod_lake(asm, bucket_re: str):
    by_sid = {}
    for st in cfn.statements_for_role(asm, "PhysicalAiAutoHyperPod", "ClusterExecRole"):
        if (st.get("Sid") or "").startswith("DataLakeCurator"):
            by_sid[st["Sid"]] = st
    assert set(by_sid) == {
        "DataLakeCuratorRead",
        "DataLakeCuratorClips",
        "DataLakeCuratorList",
        "DataLakeCuratorWrite",
        "DataLakeCuratorKey",
        "DataLakeCuratorRegister",
        "DataLakeCuratorClipClass",
        "DataLakeCuratorWordLists",
    }, by_sid

    def prefixes(st):
        return {_object_prefix(cfn.render(r), bucket_re) for r in cfn.as_list(st["Resource"])}

    assert cfn.as_list(by_sid["DataLakeCuratorRead"]["Action"]) == ["s3:GetObject"]
    assert prefixes(by_sid["DataLakeCuratorRead"]) == {"pipeline/ingest", "catalog/drives", "runs/stage=caption"}
    # the text guardrail's word lists, exact key: run_caption.sh checks each text
    assert cfn.as_list(by_sid["DataLakeCuratorWordLists"]["Action"]) == ["s3:GetObject"]
    assert prefixes(by_sid["DataLakeCuratorWordLists"]) == {LAKE_TAR["key"]}
    # a statement of their own, with the gates' tag condition
    assert cfn.as_list(by_sid["DataLakeCuratorClips"]["Action"]) == ["s3:GetObject"]
    assert prefixes(by_sid["DataLakeCuratorClips"]) == {"clips"}
    # each caption PUT carries the class tag, which needs PutObjectTagging
    assert sorted(cfn.as_list(by_sid["DataLakeCuratorWrite"]["Action"])) == ["s3:PutObject", "s3:PutObjectTagging"]
    # the register record of sbatch_curator.sh's ID (write-once: DenyRegisterOverwrite)
    assert sorted(cfn.as_list(by_sid["DataLakeCuratorRegister"]["Action"])) == [
        "s3:GetObject",
        "s3:PutObject",
        "s3:PutObjectTagging",
    ]
    assert prefixes(by_sid["DataLakeCuratorRegister"]) == {"catalog/runs"}
    assert prefixes(by_sid["DataLakeCuratorWrite"]) == {"clips/*.captions.json", "runs/stage=caption"}
    # a caption gets the class of its clip (caption.py clip_class)
    assert cfn.as_list(by_sid["DataLakeCuratorClipClass"]["Action"]) == ["s3:GetObjectTagging"]
    assert prefixes(by_sid["DataLakeCuratorClipClass"]) == {"clips/*.mp4"}
    assert prefixes(by_sid["DataLakeCuratorList"]) == {"bucket"}
    assert by_sid["DataLakeCuratorList"]["Condition"] == {
        "StringLike": {"s3:prefix": ["pipeline/ingest/*", "clips/*", "catalog/drives/*", "runs/stage=caption/*"]}
    }
    key = by_sid["DataLakeCuratorKey"]
    assert sorted(cfn.as_list(key["Action"])) == ["kms:Decrypt", "kms:GenerateDataKey"]
    return key


def test_hyperpod_stage3_reads_its_data_lake_inputs(full_asm):
    """Stage 3 (sbatch_curator.sh) gets the data lake scope of CaptionJobRole."""
    key = _hyperpod_lake(full_asm, _DATALAKE)
    assert "paiautodatalakekeyarn" in cfn.render(cfn.as_list(key["Resource"])[0])
    assert "s3.us-east-2.amazonaws.com" == key["Condition"]["StringEquals"]["kms:ViaService"]
    deps = set(full_asm.manifest["artifacts"]["PhysicalAiAutoHyperPod"].get("dependencies") or [])
    assert "PhysicalAiAutoDataLake" in deps


def test_hyperpod_stage3_explicit_cross_region_lake():
    asm = cfn.synth(
        {
            "hyperpod": "true",
            "hyperpodLakeBucket": "pai-test-lake",
            "hyperpodLakeKeyArn": cfn.REPLICA_CONTEXT["replicaKeyArn"],
        }
    )
    key = _hyperpod_lake(asm, r"arn:aws:s3:::pai-test-lake")
    assert cfn.as_list(key["Resource"]) == [cfn.REPLICA_CONTEXT["replicaKeyArn"]]
    assert key["Condition"]["StringEquals"]["kms:ViaService"] == "s3.us-west-2.amazonaws.com"
    assert "PhysicalAiAutoIngest" not in set(
        asm.manifest["artifacts"]["PhysicalAiAutoHyperPod"].get("dependencies") or []
    )


def test_hyperpod_without_lake_context_has_no_lake_grant():
    """Split-region safe: no PhysicalAiAutoIngest dependency."""
    asm = cfn.synth({"hyperpod": "true"})
    assert "DataLakeCurator" not in json.dumps(asm.templates["PhysicalAiAutoHyperPod"])
    assert "PhysicalAiAutoIngest" not in set(
        asm.manifest["artifacts"]["PhysicalAiAutoHyperPod"].get("dependencies") or []
    )


# --- the data-lake fill (docs/design/cache-fill.md D6) ---------------------------------------------------------------
# The keys of pipeline/ingest/ that cache_fill.sh SIDE=lake reads: the script, the pins, its list, the licence check and
# the build files of the caption image
LAKE_FILL_CODE = [
    "cache_fill.sh",
    "pins.env",
    "hf_access.py",
    "hf_gated.json",
    "lake_cache_manifest.json",
    "caption.Dockerfile",
    "text_guard.sh",
    "text_guard.py",
]
_LAKE_PARAM = re.compile(r"\$\{SsmParameterValuepaiautodatalake(bucket|keyarn)[0-9A-F]+Parameter\}")
_OWN_REF = re.compile(r"\$\{([A-Za-z]+?)[0-9A-F]{8}(\.Arn)?\}")


def _norm(x) -> str:
    """A rendered value, the lake's contract parameters as <bucket> / <keyarn>, this stack's resources by base ID."""
    return _OWN_REF.sub(r"<\1\2>", _LAKE_PARAM.sub(r"<\1>", cfn.render(x)))


def _lake_fill_policy(asm) -> set[tuple]:
    out = set()
    for st in cfn.statements_for_role(asm, "PhysicalAiAutoLakeCacheFill", "LakeCacheFillRole"):
        cond = {
            op: {k: sorted(_norm(v) for v in cfn.as_list(vs)) for k, vs in kv.items()}
            for op, kv in (st.get("Condition") or {}).items()
        }
        out.add(
            (
                st.get("Effect", "Allow"),
                tuple(sorted(cfn.as_list(st["Action"]))),
                tuple(sorted(_norm(r) for r in cfn.as_list(st["Resource"]))),
                json.dumps(cond, sort_keys=True),
            )
        )
    return out


@pytest.mark.parametrize(
    "ctx",
    [{}, {"gpuRegions": "us-west-2"}, {"gpuRegions": f"{cfn.TEST_REGION},us-west-2"}],
    ids=["one-region", "lake-A-gpu-B", "lake-A-gpu-A-and-B"],
)
def test_the_data_lake_fill_role_names_exact_resources_only(ctx):
    """The whole policy, pinned in every layout: no artifacts bucket, no other region, no CDK grant (D6)."""
    region, account = cfn.TEST_REGION, cfn.TEST_ACCOUNT
    lake = "arn:aws:s3:::<bucket>/"
    ecr = ["ecr:GetDownloadUrlForLayer", "ecr:BatchGetImage", "ecr:BatchCheckLayerAvailability", "ecr:DescribeImages"]
    ecr += ["ecr:DescribeRepositories", "ecr:InitiateLayerUpload", "ecr:UploadLayerPart", "ecr:CompleteLayerUpload"]
    secret_cond = {
        "StringEquals": {
            "kms:EncryptionContext:SecretARN": ["<LakeHfToken>"],
            "kms:ViaService": [f"secretsmanager.{region}.amazonaws.com"],
        }
    }
    want = {
        ("Allow", ("s3:GetObject",), tuple(sorted(lake + "pipeline/ingest/" + n for n in LAKE_FILL_CODE)), "{}"),
        ("Allow", ("s3:GetObject", "s3:PutObject"), tuple(sorted(lake + LAKE_TAR[k] for k in ("key", "marker"))), "{}"),
        (
            "Allow",
            ("kms:Decrypt", "kms:Encrypt", "kms:GenerateDataKey*", "kms:ReEncrypt*"),
            ("<keyarn>",),
            "{}",
        ),
        ("Allow", ("secretsmanager:GetSecretValue",), ("<LakeHfToken>",), "{}"),
        ("Allow", ("kms:Decrypt",), ("<LakeSecretsKey.Arn>",), json.dumps(secret_cond, sort_keys=True)),
        ("Allow", ("logs:CreateLogStream", "logs:PutLogEvents"), ("<LakeCacheFillLogs.Arn>",), "{}"),
        ("Allow", ("ecr:GetAuthorizationToken",), ("*",), "{}"),
        (
            "Allow",
            tuple(sorted([*ecr, "ecr:PutImage"])),
            (f"arn:aws:ecr:{region}:{account}:repository/{CAPTION_REPO}",),
            "{}",
        ),
    }
    asm = cfn.synth(ctx)
    assert asm.manifest["artifacts"]["PhysicalAiAutoLakeCacheFill"]["environment"] == f"aws://{account}/{region}"
    assert _lake_fill_policy(asm) == want


def test_the_caption_roles_read_the_word_lists_tar_and_delete_nothing(full_asm):
    for stack, role in (("PhysicalAiAutoIngest", "CaptionJobRole"), ("PhysicalAiAutoHyperPod", "ClusterExecRole")):
        statements = cfn.statements_for_role(full_asm, stack, role)
        reads = {
            _object_prefix(r, _DATALAKE)
            for acts, rs in _s3_statements(statements)
            if any(fnmatch.fnmatchcase("s3:GetObject", a) for a in acts)
            for r in rs
        }
        assert LAKE_TAR["key"] in reads, (role, reads)
        deletes = [a for a in cfn.allowed_actions(statements) if S3_DELETE.match(a)]
        if role == "CaptionJobRole":
            assert not deletes, deletes
        else:  # its HyperPod request queue only (PREFIX_DELETES)
            assert {
                _object_prefix(r, _GPU_BUCKET)
                for acts, rs in _s3_statements(statements)
                if any(S3_DELETE.match(a) for a in acts)
                for r in rs
            } == PREFIX_DELETES[(stack, role)]


@pytest.mark.parametrize("role,stage", [("EmbedRole", "search-query"), ("EmbedJobRole", "search")])
def test_search_embed_role_is_prefix_scoped(full_asm, role, stage):
    """The drive records give a vector's vehicle and rig (pai-pii=none). Captions run as CaptionJobRole."""
    reads, writes, _lists = _grants_by_kind(full_asm, "PhysicalAiAutoSearch", role, _DATALAKE)
    runs = {f"runs/stage={stage}"}
    assert reads == {"clips", "pipeline/search", "catalog/drives"} | runs | _status(runs), reads
    assert writes == runs | _status(runs), writes


@pytest.mark.parametrize(
    "stack,role,want",
    [
        ("PhysicalAiAutoIngest", "CaptionJobRole", {"clips/*.mp4"}),
        ("PhysicalAiAutoHyperPod", "ClusterExecRole", {"clips/*.mp4"}),
        ("PhysicalAiAutoSearch", "EmbedRole", set()),
        ("PhysicalAiAutoSearch", "EmbedJobRole", set()),
    ],
)
def test_caption_writers_read_the_class_tag_of_the_clip_videos_only(full_asm, stack, role, want):
    """A caption gets the class of its clip, and GetObject does not return the tags."""
    tag_reads = {
        p
        for st in cfn.allow_statements_for_role(full_asm, stack, role)
        if any(fnmatch.fnmatch("s3:GetObjectTagging", a) for a in cfn.as_list(st["Action"]))
        for r in cfn.as_list(st["Resource"])
        for p in [_object_prefix(cfn.render(r), _DATALAKE)]
        if p and (p == "*" or p.startswith("clips"))
    }
    assert tag_reads == want, tag_reads


def test_the_caption_job_writes_the_tags_files_only_with_caption_tags(default_asm):
    """It reads an earlier tags file through the clips read."""
    tagged_asm = cfn.synth({"captionTags": "true"})
    default = _grants_by_kind(default_asm, "PhysicalAiAutoIngest", "CaptionJobRole", _DATALAKE)
    tagged = _grants_by_kind(tagged_asm, "PhysicalAiAutoIngest", "CaptionJobRole", _DATALAKE)
    assert "clips/*.captions.json" in default[1] and not [p for p in default[1] if "tags" in p], default[1]
    assert tagged[1] - default[1] == {"clips/*.tags.json"} and default[1] <= tagged[1], tagged[1]
    assert (tagged[0], tagged[2]) == (default[0], default[2])
    actions = cfn.allowed_actions(cfn.statements_for_role(tagged_asm, "PhysicalAiAutoIngest", "CaptionJobRole"))
    deletes = [a for a in actions if S3_DELETE.match(a)]
    assert not deletes, deletes


def test_runner_roles_use_the_catalogue_key_by_its_alias_and_never_write_the_register(full_asm):
    """A GPU Region cannot read the home Region's SSM contract, so it names DataLakeKey by alias.
    A data lake that the deployment brings gives its key ARN."""
    import aws_cdk as cdk
    from aws_cdk import aws_iam as iam
    from stacks.base_stack import grant_status_records

    via = {"kms:ViaService": "s3.us-east-2.amazonaws.com"}
    (key,) = [
        st
        for st in cfn.statements_for_role(full_asm, "PhysicalAiAutoBase", "GpuInstanceRole")
        if st.get("Sid") == "CatalogStatusKey"
    ]
    assert key["Condition"] == {
        "StringEquals": via,
        "ForAnyValue:StringEquals": {"kms:ResourceAliases": "alias/pai-auto-datalake"},
    }
    assert cfn.render(key["Resource"]) == f"arn:aws:kms:us-east-2:{cfn.TEST_ACCOUNT}:key/*"
    assert sorted(cfn.as_list(key["Action"])) == ["kms:Decrypt", "kms:GenerateDataKey"]
    app = cdk.App()
    stack = cdk.Stack(app, "Gpu", env=cdk.Environment(account=cfn.TEST_ACCOUNT, region="us-west-2"))
    role = iam.Role(stack, "R", assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"))
    arn = f"arn:aws:kms:us-east-2:{cfn.TEST_ACCOUNT}:key/00000000-0000-0000-0000-000000000000"
    grant_status_records(stack, role, ["nurec"], ("own-lake", "us-east-2", arn))
    doc = json.dumps(app.synth().get_stack_by_name("Gpu").template)
    assert f'"Resource": "{arn}"' in doc and "kms:ResourceAliases" not in doc and '"s3.us-east-2.amazonaws.com"' in doc
    writers = {
        (stack, cfn.base_id(lid))
        for stack, tmpl in full_asm.templates.items()
        for lid, _r, st in cfn.iter_policy_statements(tmpl)
        if cfn.is_allow(st)
        and any(S3_WRITE.match(a) for a in cfn.as_list(st.get("Action")))
        and any("catalog/runs/" in cfn.render(r) for r in cfn.as_list(st.get("Resource")))
    }
    assert writers == {
        ("PhysicalAiAutoIngest", "CaptionJobRoleDefaultPolicy"),
        *(
            ("PhysicalAiAutoIngest", f"{r}JobRoleDefaultPolicy")
            for r in ("Qc", "Probe", "Recording", "Split", "Anonymise", "Ncore", "NcoreExport")
        ),
        ("PhysicalAiAutoHyperPod", "ClusterExecRoleDefaultPolicy"),
        ("PhysicalAiAutoOrchestration", "Ec2RunnerCatalogPolicy"),
        ("PhysicalAiAutoOrchestration", "OuterJobRoleDefaultPolicy"),
    }, writers


def test_lineage_runner_role_is_prefix_scoped(full_asm):
    """It only lists raw/ and anonymised/."""
    reads, writes, _lists = _grants_by_kind(full_asm, "PhysicalAiAutoLineage", "RunnerRole", _DATALAKE)
    assert reads == {"validated", "quarantine", "clips", "runs", "catalog/status", "pipeline/lineage"}, reads
    assert writes == {"lineage"}, writes
    # only the Iceberg REST operations of build_lineage.py write_iceberg. No policy: a cross-account share outlives
    # the runner
    from stacks.lineage_stack import LINEAGE_S3TABLES_ACTIONS

    acts = {
        a
        for a in cfn.allowed_actions(cfn.statements_for_role(full_asm, "PhysicalAiAutoLineage", "RunnerRole"))
        if a.startswith("s3tables:")
    }
    assert acts == set(LINEAGE_S3TABLES_ACTIONS), acts
    assert not [
        a
        for a in acts
        if "*" in a
        or re.search(
            r"Policy|Encryption|Maintenance|Metrics|DeleteTableBucket"
            r"|DeleteNamespace|RenameTable|Tag",
            a,
        )
    ], acts


def test_tracking_app_role_reads_and_writes_only_mlflow(full_asm):
    """The App reads a model version's source with this role, so a wider grant lets any App caller read past mlflow/."""
    statements = cfn.statements_for_role(full_asm, "PhysicalAiAutoTracking", "TrackingAppRole")
    assert cfn.allowed_actions(statements) == {
        "s3:GetObject",
        "s3:PutObject",
        "s3:ListBucket",
        "s3:GetBucketLocation",
        "kms:Decrypt",
        "kms:GenerateDataKey",
    }
    for _acts, resources in _s3_statements(statements):
        assert all(_object_prefix(r, _GPU_BUCKET) for r in resources), resources  # the artifacts bucket only
    reads, writes, _lists = _grants_by_kind(full_asm, "PhysicalAiAutoTracking", "TrackingAppRole", _GPU_BUCKET)
    assert reads | writes == {"mlflow"}, (reads, writes)
    (listing,) = [st for st in statements if "s3:ListBucket" in cfn.as_list(st["Action"])]
    assert listing["Condition"] == {"StringLike": {"s3:prefix": ["mlflow/*"]}}
    (key,) = [st for st in statements if "kms:Decrypt" in cfn.as_list(st["Action"])]
    assert key["Condition"]["StringEquals"]["kms:ViaService"] == f"s3.{cfn.TEST_REGION}.amazonaws.com"
    # S3 Bucket Key: the encryption context is the bucket ARN
    context = key["Condition"]["StringEquals"]["kms:EncryptionContext:aws:s3:arn"]
    assert _object_prefix(cfn.render(context), _GPU_BUCKET) == "bucket"
    tmpl = full_asm.templates["PhysicalAiAutoTracking"]
    lid = cfn.role_logical_id(tmpl, "TrackingAppRole")
    role = tmpl["Resources"][lid]["Properties"]
    (trust,) = role["AssumeRolePolicyDocument"]["Statement"]
    assert trust["Principal"] == {"Service": "sagemaker.amazonaws.com"}
    assert trust["Condition"]["StringEquals"] == {"aws:SourceAccount": cfn.TEST_ACCOUNT}
    assert cfn.render(trust["Condition"]["ArnLike"]["aws:SourceArn"]).endswith(
        f":sagemaker:{cfn.TEST_REGION}:{cfn.TEST_ACCOUNT}:mlflow-app/*"
    )
    assert not role.get("ManagedPolicyArns")
    (app,) = full_asm.resources("PhysicalAiAutoTracking", "AWS::SageMaker::MlflowApp").values()
    assert app["Properties"]["RoleArn"] == {"Fn::GetAtt": [lid, "Arn"]}
    assert app["Properties"]["ModelRegistrationMode"] == "AutoModelRegistrationDisabled"
    assert cfn.render(app["Properties"]["ArtifactStoreUri"]).endswith("/mlflow/")


# AWS writes these managed policies, so a new one fails until someone checks it for MLflow App actions.
KNOWN_MANAGED_POLICIES = {
    "AWSLambdaBasicExecutionRole",
    "AWSLambdaVPCAccessExecutionRole",
    "AmazonEC2ContainerServiceforEC2Role",
    "AmazonSSMManagedInstanceCore",
    "AmazonSageMakerClusterInstanceRolePolicy",
}
MLFLOW_APP_ACTIONS = ("sagemaker:CallMlflowAppApi", "sagemaker:CreatePresignedMlflowAppUrl")


def _covers_mlflow_app(action: str) -> bool:
    return any(fnmatch.fnmatchcase(a.lower(), action.lower()) for a in MLFLOW_APP_ACTIONS)


def test_no_role_can_call_the_mlflow_app(full_asm):
    """Only operators call it. Only a simulate on AWS confirms AmazonSageMakerClusterInstanceRolePolicy."""
    for stack, tmpl in full_asm.templates.items():
        for lid, _r, st in cfn.iter_policy_statements(tmpl):
            if cfn.is_allow(st):
                assert "NotAction" not in st, (stack, lid)
                assert not [a for a in cfn.as_list(st.get("Action")) if _covers_mlflow_app(a)], (stack, lid)
    managed = {
        cfn.render(arn).rsplit("/", 1)[-1]
        for _stack, _lid, r in full_asm.all_resources("AWS::IAM::Role")
        for arn in r["Properties"].get("ManagedPolicyArns") or []
    }
    assert managed <= KNOWN_MANAGED_POLICIES, sorted(managed - KNOWN_MANAGED_POLICIES)
    assert all(_covers_mlflow_app(a) for a in ("*", "sagemaker:*", "SageMaker:Call*", "sagemaker:*MlflowApp*"))
    assert not _covers_mlflow_app("sagemaker:DescribeCluster")


# Runner -> (output bucket, roles): each role writes and reads back every run folder, so a narrowed grant fails here
RUNNERS = {path: (row["bucket"], row["roles"]) for path, row in runners.RUNNERS.items()} | {
    # Transfer's user data writes the boot logs into the run folder
    "stacks/transfer_stack.py": ("gpu", ["GpuInstanceRole"]),
}
ROLE_STACK = {
    "GpuInstanceRole": "PhysicalAiAutoBase",
    "AlpamayoInstanceRole": "PhysicalAiAutoBase",
    "AlpaSimInstanceRole": "PhysicalAiAutoBase",
    "NuRecJobRole": "PhysicalAiAutoGpuBatch",
    "TransferJobRole": "PhysicalAiAutoGpuBatch",
    "AlpaSimJobRole": "PhysicalAiAutoGpuBatch",
    "ClusterExecRole": "PhysicalAiAutoHyperPod",
    "AnnotationInstanceRole": "PhysicalAiAutoAnnotation",
    "AutolabelTrainInstanceRole": "PhysicalAiAutoAutolabelTrain",
    "Cosmos3InstanceRole": "PhysicalAiAutoCosmos3",
    "AlpamayoExportInstanceRole": "PhysicalAiAutoAlpamayoExport",
    "RolloutJudgeInstanceRole": "PhysicalAiAutoRolloutJudge",
    "EmbedRole": "PhysicalAiAutoSearch",
    "EmbedJobRole": "PhysicalAiAutoSearch",
    "CaptionJobRole": "PhysicalAiAutoIngest",
    "AnonymiseJobRole": "PhysicalAiAutoIngest",
    "NcoreJobRole": "PhysicalAiAutoIngest",
}
_DEST_ASSIGN = re.compile(r'\b(?:S3|BRIEF|S3DBG|S3OUT)="?s3://\$\{?(?:BUCKET|B)\}?/(runs/[a-z0-9-]+)/')
_DEST_COPY = re.compile(r'aws s3 (?:cp|sync) (?!"?s3://)\S+ "?s3://\$\{?(?:BUCKET|B)\}?/(runs/[a-z0-9-]+)/')
_DEST_LAYOUT = re.compile(r"\b(?:pai_run_dir|run-folders) (?:artifacts|datalake|restricted) ([a-z0-9-]+) ")


def _write_destinations(path: str) -> set[str]:
    text = (cfn.REPO_ROOT / path).read_text()
    return (
        set(_DEST_ASSIGN.findall(text))
        | set(_DEST_COPY.findall(text))
        | {f"runs/stage={s}" for s in _DEST_LAYOUT.findall(text)}
    )


def _role_prefixes(asm, role: str, which: str, granted=lambda a: S3_WRITE.match(a)) -> set[str]:
    """Prefixes of the runner bucket where the role has an action that granted() takes (default: a write)."""
    stack = ROLE_STACK[role]
    out = set()
    for acts, resources in _s3_statements(cfn.statements_for_role(asm, stack, role)):
        if not any(granted(a) for a in acts):
            continue
        bucket_re = {"gpu": _GPU_BUCKET, "restricted": _RESTRICTED}.get(which, _DATALAKE)
        out |= {p for r in resources if (p := _object_prefix(r, bucket_re)) not in (None, "bucket")}
    return out


def test_runner_write_destinations_are_granted(full_asm):
    problems = []
    for path, (which, roles) in sorted(RUNNERS.items()):
        dests = _write_destinations(path)
        assert dests, f"{path}: no runs/<stage>/ write destination found (update the regexes or RUNNERS)"
        for role in roles:
            granted = _role_prefixes(full_asm, role, which)
            if missing := dests - granted:
                problems.append(f"{path} writes {sorted(missing)} but {role} may write only {sorted(granted)}")
            reads = _role_prefixes(full_asm, role, which, lambda a: fnmatch.fnmatchcase("s3:GetObject", a))
            if unread := {d for d in dests if not any(p == "*" or d == p or d.startswith(p + "/") for p in reads)}:
                problems.append(f"{path}'s end step reads {sorted(unread)} but {role} may read only {sorted(reads)}")
    assert not problems, "\n".join(problems)


def test_runners_do_not_delete_from_s3():
    """No role deletes on runs/, so `sync --delete` or `rm` fails on a retry with the same RUN_ID (--dryrun reads)."""
    hits = []
    for path in sorted(p for p in RUNNERS if p.endswith(".sh")):
        for n, line in enumerate((cfn.REPO_ROOT / path).read_text().splitlines(), 1):
            code = line.split(" #", 1)[0]
            if (re.search(r"aws s3 (sync|cp|mv)\b.*--delete\b", code) and "--dryrun" not in code) or re.search(
                r"aws s3 (rm|mv) +\"?s3://", code
            ):
                hits.append(f"{path}:{n}: {line.strip()}")
    assert not hits, hits


# RUNNERS assumes this wiring. The desktop and Step Functions PassRole are pinned to GpuInstanceRole.
LT_ROLES = {
    "PhysicalAiAutoTransfer": "GpuInstanceRole",
    "PhysicalAiAutoNuRec": "GpuInstanceRole",
    "PhysicalAiAutoCurate": "GpuInstanceRole",
    "PhysicalAiAutoAutolabel": "GpuInstanceRole",
    "PhysicalAiAutoAlpamayo": "AlpamayoInstanceRole",
    "PhysicalAiAutoAlpaSim": "AlpaSimInstanceRole",
}
JOB_ROLES = {
    "NuRecAvBatch": "NuRecJobRole",
    "TransferBatch": "TransferJobRole",
    "AlpaSimBatch": "AlpaSimJobRole",
}


def test_runner_roles_are_wired_per_template_and_job(full_asm):
    for stack, role in LT_ROLES.items():
        profiles = full_asm.resources(stack, "AWS::IAM::InstanceProfile")
        assert len(profiles) == 1, stack
        roles = [cfn.render(r) for p in profiles.values() for r in p["Properties"]["Roles"]]
        assert len(roles) == 1 and f"ExportsOutputRef{role}" in roles[0], (stack, roles)
    found = {}
    for lid, r in full_asm.resources("PhysicalAiAutoGpuBatch", "AWS::Batch::JobDefinition").items():
        props = r["Properties"]
        arn = props.get("ContainerProperties", {}).get("JobRoleArn") or props.get("EcsProperties", {}).get(
            "TaskProperties", [{}]
        )[0].get("TaskRoleArn")
        jid = next(j for j in JOB_ROLES if re.fullmatch(j + "([0-9A-F]{8})?", lid))
        found[jid] = arn["Fn::GetAtt"][0]
    assert set(found) == set(JOB_ROLES)
    for jid, role in JOB_ROLES.items():
        assert found[jid].startswith(role), (jid, found[jid])


def _roles_with(asm, predicate) -> set[tuple[str, str]]:
    return {
        (stack, lid)
        for stack, lid, stmts in _role_statements(asm)
        if any(cfn.is_allow(st) and predicate(st) for st in stmts)
    }


def _match_prefixes(found: set[tuple[str, str]], allowed) -> tuple[set, set]:
    unexpected = {f for f in found if not any(f[0] == s and f[1].startswith(p) for s, p in allowed)}
    stale = {a for a in allowed if not any(f[0] == a[0] and f[1].startswith(a[1]) for f in found)}
    return unexpected, stale


# Who writes or deletes an object besides the operator. No runtime role writes a human gate's records, so a run
# cannot rewrite what it is judged by.
BUCKET_DEPLOYMENT = {("PhysicalAiAutoBase", "CustomCDKBucketDeployment"): "it syncs code/scripts/ and code/config/"}
# Batch evidence, failure sets, their reviews and the other Flywheel run records (safety-evidence.md D5)
RUN_RECORD_WRITERS = {
    **BUCKET_DEPLOYMENT,
    ("PhysicalAiAutoBase", "RunsSyncRole"): "S3 Files sync of runs/* (its clients mount runs/ read-only)",
}
# The library's Report job writes the batch evidence after every launch ended. No launch role does
LIBRARY_REPORT_WRITERS = {("PhysicalAiAutoOrchestration", "LibraryReportJobRole"): "WriteBatchFolders"}
# The Outer loop's job (-c flywheelSchedule=true): batch, mine and cycle folders, new files only. Never a human
# gate's record
OUTER_WRITERS = {("PhysicalAiAutoOrchestration", "OuterJobRole"): "WriteOuterRuns"}
# A GPU run cannot rewrite the criteria that judge it
VERDICT_WRITERS = {
    **RUN_RECORD_WRITERS,
    ("PhysicalAiAutoOrchestration", "Ec2RunnerServiceRole"): "ImproveVerdictRecords",
}
# Eval sets and runs (bin/search_eval.py): the Selector under test cannot rewrite its judgments or scores
EVAL_WRITERS = {
    ("PhysicalAiAutoIngest", "CustomCDKBucketDeployment"): "pipeline/ingest/",
    ("PhysicalAiAutoSearch", "CustomCDKBucketDeployment"): "pipeline/search/",
    ("PhysicalAiAutoLineage", "CustomCDKBucketDeployment"): "pipeline/lineage/",
}
# The runtimes write the cache through the file system. Only the fill job writes the fill markers, outside cache/.
CACHE_FILL = {("PhysicalAiAutoCacheFill", "CacheFillRole"): "the fill job"}
CACHE_WRITERS = {**BUCKET_DEPLOYMENT, **CACHE_FILL, ("PhysicalAiAutoBase", "CacheSyncRole"): "S3 Files sync of cache/*"}
# The data-lake fill writes only its list's tars and markers. No other role but the lake's BucketDeployments does
LAKE_FILL = {("PhysicalAiAutoLakeCacheFill", "LakeCacheFillRole"): "the data-lake fill"}
LAKE_TAR = next(m for k, m in pins.lake_manifest()["models"].items() if not k.startswith("_"))


def _run_key(stage: str, name: str, bucket: str = "artifacts") -> str:
    return layout.run_prefix(stage, layout.new_run_id(ms=1_800_000_000_000, rnd=3), bucket) + name


OUTER_KEYS = [
    _run_key("alpasim-batch", "gates.json"),  # scripts/alpasim_batch.py batch_folder()
    _run_key("flywheel-mine", "failures.json"),
    _run_key("flywheel-cycle", "cycle.json"),
]
WRITERS = [
    (OUTER_KEYS[0], _GPU_BUCKET, {**RUN_RECORD_WRITERS, **LIBRARY_REPORT_WRITERS, **OUTER_WRITERS}),
    *((key, _GPU_BUCKET, {**RUN_RECORD_WRITERS, **OUTER_WRITERS}) for key in OUTER_KEYS[1:]),
    *(
        (_run_key(stage, name), _GPU_BUCKET, RUN_RECORD_WRITERS)
        for stage, name in (
            ("flywheel-review", "review.json"),
            ("flywheel-generate", "generate.json"),
            ("flywheel-candidate", "candidate.json"),
            ("flywheel-gate", "gate.json"),
            ("flywheel-label-sample", "sample.json"),
            ("flywheel-agreement", "agreement.json"),
        )
    ),
    (_run_key("improve", "criteria.json"), _GPU_BUCKET, VERDICT_WRITERS),
    # Flywheel registry and exports: no run approves, rejects or trains on its own records
    (layout.registry_key("simulator", "0" * 64), _GPU_BUCKET, BUCKET_DEPLOYMENT),
    *(
        (layout.dataset_prefix(kind, "flywheel", 1) + "manifest.jsonl", _GPU_BUCKET, BUCKET_DEPLOYMENT)
        for kind in sorted(layout.FLYWHEEL_EXPORTS.values())
    ),
    (layout.eval_set_prefix("own", 1) + "manifest.jsonl", _DATALAKE, EVAL_WRITERS),
    (_run_key("search-eval", "result.json", "datalake"), _DATALAKE, EVAL_WRITERS),
    # by SSM token or by name (the dataset import and NCore export jobs)
    ("cache/hf/models--x/blobs/x", _ARTIFACTS, CACHE_WRITERS),
    ("cache-fill/markers/x@0", _ARTIFACTS, {**BUCKET_DEPLOYMENT, **CACHE_FILL}),
    (LAKE_TAR["key"], _DATALAKE, {**EVAL_WRITERS, **LAKE_FILL}),
    (LAKE_TAR["marker"], _DATALAKE, {**EVAL_WRITERS, **LAKE_FILL}),
    ("cache-fill/markers/x@0", _DATALAKE, EVAL_WRITERS),
    (
        layout.key_for("model_rev", "datalake", family="nvidia", model="x", rev="0" * 40, path="x.tar"),
        _DATALAKE,
        EVAL_WRITERS,
    ),
]


def _writes(st: dict, key: str, bucket_re: str = _GPU_BUCKET) -> bool:
    """The statement allows a write or delete that covers the key."""
    return any(S3_WRITE.match(a) or S3_DELETE.match(a) for a in cfn.as_list(st.get("Action"))) and any(
        _covers(cfn.render(r), key, bucket_re) for r in cfn.as_list(st.get("Resource"))
    )


@pytest.mark.parametrize("key,bucket_re,allowed", WRITERS, ids=[key for key, _b, _a in WRITERS])
def test_only_the_listed_roles_write(full_asm, key, bucket_re, allowed):
    unexpected, stale = _match_prefixes(_roles_with(full_asm, lambda st: _writes(st, key, bucket_re)), allowed)
    assert not unexpected, f"roles that can write {key}: {sorted(unexpected)}"
    assert not stale, f"no longer write {key}, remove them from the table: {sorted(stale)}"


def test_the_outer_loop_only_adds_files(full_asm):
    """If-None-Match on each write: approved evidence or an operator's failure set stays as it is."""
    for key in OUTER_KEYS:
        writes = [
            st
            for st in cfn.allow_statements_for_role(full_asm, "PhysicalAiAutoOrchestration", "OuterJobRole")
            if _writes(st, key)
        ]
        assert writes and all(st.get("Condition") == {"Null": {"s3:if-none-match": "false"}} for st in writes), writes


# The one GPU-region TerminateInstances: the runner Lambda stops only its own executions' instances.
STEP_FUNCTIONS_TERMINATE = ("PhysicalAiAutoOrchestration", "Ec2RunnerServiceRoleDefaultPolicy")


def _is_sfn_runner_terminate(stack: str, lid: str, st: dict) -> bool:
    if (stack, cfn.base_id(lid)) != STEP_FUNCTIONS_TERMINATE:
        return False
    cond = st.get("Condition") or {}
    resources = [cfn.render(r) for r in cfn.as_list(st.get("Resource"))]
    return (
        cfn.as_list(st.get("Action")) == ["ec2:TerminateInstances"]
        and all(r.endswith(":instance/*") for r in resources)
        and cond.get("StringEquals", {}).get("aws:ResourceTag/Project") == "pai-auto"
        and ":execution:pai-auto-stage-*"
        in cfn.render(cond.get("StringLike", {}).get("aws:ResourceTag/SfnExecution", ""))
    )


def test_terminate_instances_only_tag_conditioned_outside_gpu(full_asm):
    """Every stack has Project=pai-auto, so a data lake grant also names its runners' Component."""
    components = {
        ("PhysicalAiAutoSearch", "EmbedRoleDefaultPolicy"): ["search"],
        ("PhysicalAiAutoLineage", "RunnerRoleDefaultPolicy"): "lineage",
    }
    found_lake = set()
    found_sfn = False
    for stack, tmpl in full_asm.templates.items():
        for lid, _r, st in cfn.iter_policy_statements(tmpl):
            if cfn.is_allow(st) and "ec2:TerminateInstances" in cfn.as_list(st.get("Action")):
                if _is_sfn_runner_terminate(stack, lid, st):
                    found_sfn = True
                    continue
                assert stack.split("-", 1)[0] in cfn.LAKE_STACKS, (
                    f"{stack}/{lid}: TerminateInstances on a GPU-region role"
                )
                cond = (st.get("Condition") or {}).get("StringEquals", {})
                assert cond.get("aws:ResourceTag/Project") == cfn.project_tag(stack), f"{stack}/{lid}"
                assert cond.get("aws:ResourceTag/Component") == components.get((stack, cfn.base_id(lid))), (
                    f"{stack}/{lid}: {cond}"
                )
                found_lake.add((stack, cfn.base_id(lid)))
    assert found_sfn, "the Step Functions runner terminate changed shape: update STEP_FUNCTIONS_TERMINATE"
    assert found_lake == set(components), found_lake


# Ingest grants by (gate, role), no delete. "on" is cfn.ALL_FLAGS: split reads only the blurred video. "recordings"
# has no anonymise: split also reads the camera videos. "r:" is the restricted bucket (the original video).
INGEST_GATES = {"off": {"anonymise": "false"}, "recordings": {"recordings": "true"}}


def _job_records(stage: str) -> tuple[set, set]:
    return (
        {"pipeline/ingest", "catalog/drives", "catalog/runs", f"catalog/status/stage={stage}"},
        {"catalog/runs", f"catalog/status/stage={stage}"},
    )


_NCORE = ({"r:extracted", "r:ncore", "r:runs/stage=ncore"}, {"r:ncore", "r:runs/stage=ncore"})
_QC = (
    _job_records("qc")[0] | {"r:raw/*.mp4"},
    _job_records("qc")[1] | {"r:validated/*.mp4.qc.json", "r:quarantine/*.mp4.qc.json"},
)
INGEST_ROLES = {
    ("off", "QcJobRole"): _QC,
    ("off", "SplitJobRole"): (
        _job_records("split")[0] | {"clips", "r:validated/*.mp4.qc.json", "r:raw/*.mp4"},
        _job_records("split")[1] | {"clips"},
    ),
    ("recordings", "SplitJobRole"): (
        _job_records("split")[0] | {"clips", "r:validated/*.mp4.qc.json", "r:raw/*.mp4", "r:extracted/*/cameras/*.mp4"},
        _job_records("split")[1] | {"clips"},
    ),
    ("on", "QcJobRole"): _QC,
    ("on", "SplitJobRole"): (_job_records("split")[0] | {"clips", "anonymised"}, _job_records("split")[1] | {"clips"}),
    ("on", "AnonymiseJobRole"): (
        _job_records("anonymise")[0]
        | {
            "models/anonymise",
            "anonymised",
            "catalog/sources",
            "r:validated/*.mp4.qc.json",
            "r:raw/*.mp4",
            "r:extracted/*/cameras/*.mp4",
            "r:runs/stage=anonymise",
        },
        _job_records("anonymise")[1] | {"anonymised", "r:runs/stage=anonymise"},
    ),
    ("on", "ProbeJobRole"): (
        _job_records("probe")[0] | {f"r:raw/*.{u}" for u in ("mcap", "bag", "db3")},
        _job_records("probe")[1]
        | {f"r:{t}/*.{u}.qc.json" for t in ("validated", "quarantine") for u in ("mcap", "bag", "db3")},
    ),
    ("on", "RecordingJobRole"): (
        _job_records("extract")[0] | {"r:raw", "r:private/drives", "r:runs/stage=extract"},
        _job_records("extract")[1]
        | {"r:extracted", "r:validated/*.mp4.qc.json", "r:runs/stage=extract", "r:private/drives"},
    ),
    ("recordings", "NcoreJobRole"): (_job_records("ncore")[0] | _NCORE[0], _job_records("ncore")[1] | _NCORE[1]),
    ("on", "NcoreJobRole"): (
        _job_records("ncore")[0] | _NCORE[0] | {"anonymised"},
        _job_records("ncore")[1] | _NCORE[1],
    ),
    # "a:" is each GPU Region's artifacts bucket: the samples job reads only the NCore files and checks there
    ("recordings", "NcoreExportJobRole"): (
        _job_records("ncore-export")[0]
        | {"r:ncore", "r:runs/stage=ncore-export"}
        | {
            "a:ncore/*/sequence/*.zarr.itar",
            "a:ncore/*/sequence/sequence.sha256",
            "a:ncore/*/checks/checks.json",
            "a:datasets/*.zarr.itar",
        },
        _job_records("ncore-export")[1] | {"r:runs/stage=ncore-export", "a:ncore"},
    ),
}


@pytest.mark.parametrize("gate,role", sorted(INGEST_ROLES))
def test_ingest_roles_match_f2(full_asm, gate, role):
    reads, writes = INGEST_ROLES[(gate, role)]
    asm = full_asm if gate == "on" else cfn.synth(INGEST_GATES[gate])
    got_r, got_w = set(), set()
    statements = cfn.statements_for_role(asm, "PhysicalAiAutoIngest", role)
    assert not [a for a in cfn.allowed_actions(statements) if a.startswith("ssm:")], f"{role} reads SSM"
    for acts, resources in _s3_statements(statements):
        assert not [a for a in acts if S3_DELETE.match(a)], f"{role}: {acts}"
        is_write = any(S3_WRITE.match(a) for a in acts)
        for r in resources:
            p = _object_prefix(r, _DATALAKE)
            if p is None and _object_prefix(r, _RESTRICTED) is not None:
                p = "r:" + _object_prefix(r, _RESTRICTED)
            if p is None and _object_prefix(r, _ARTIFACTS_NAMED) is not None:
                p = "a:" + _object_prefix(r, _ARTIFACTS_NAMED)
            assert p is not None and p not in ("*", "r:*", "r:bucket"), f"{role}: {r}"
            if p == "bucket":
                assert not is_write
                continue
            (got_w if is_write else got_r).add(p)
    assert got_r == reads, f"{role} reads {sorted(got_r)}, expected {sorted(reads)}"
    assert got_w == writes, f"{role} writes {sorted(got_w)}, expected {sorted(writes)}"


def test_restricted_key_grants_hold_only_for_their_prefixes_through_s3(full_asm):
    """No Bucket Key, so each object's encryption context is its ARN. GenerateDataKey only with a write."""
    found = {}
    for stack, tmpl in full_asm.templates.items():
        for lid, _r, st in cfn.iter_policy_statements(tmpl):
            if not (cfn.is_allow(st) and "restrictedkeyarn" in cfn.render(st.get("Resource")).lower()):
                continue
            assert stack == "PhysicalAiAutoIngest", (stack, lid)
            cond = st["Condition"]
            assert cond["StringEquals"] == {"kms:ViaService": f"s3.{cfn.TEST_REGION}.amazonaws.com"}, lid
            context = [cfn.render(c) for c in cfn.as_list(cond["StringLike"]["kms:EncryptionContext:aws:s3:arn"])]
            assert context and all(re.fullmatch(_RESTRICTED + r"/[a-z]+/\S+", c) for c in context), (lid, context)
            found.setdefault(cfn.base_id(lid), []).append((sorted(cfn.as_list(st["Action"])), context))
    assert set(found) == {
        f"{r}JobRoleDefaultPolicy"
        for r in ("Qc", "Probe", "Recording", "Anonymise", "Ncore", "NcoreExport", "DatasetImport")
    }, found
    # create-only (If-None-Match), one PutObject: no Decrypt of a multipart write
    create_only = {"DatasetImportJobRoleDefaultPolicy"}
    for role, grants in found.items():
        want = [
            ["kms:Decrypt"],
            ["kms:GenerateDataKey"] if role in create_only else ["kms:Decrypt", "kms:GenerateDataKey"],
        ]
        assert sorted(a for a, _ in grants) == want, grants


def _read_only_asm() -> cfn.Assembly:
    """-c cacheReadOnly=true: the runtimes read the cache, CodeBuild fills it."""
    return cfn.synth({**cfn.ALL_FLAGS, "cacheReadOnly": "true"})


def _cache_writers(asm) -> set[tuple[str, str]]:
    writers = set()
    for stack, tmpl in asm.templates.items():
        for lid, _r, st in cfn.iter_policy_statements(tmpl):
            if {"s3files:ClientWrite", "s3files:ClientRootAccess"} & set(cfn.as_list(st.get("Action"))):
                assert "CacheFileSystem" in cfn.render(cfn.as_list(st["Resource"])[0]), (stack, lid)
                writers.add((stack, cfn.base_id(lid.split("DefaultPolicy")[0])))
    return writers


def _cache_mode(asm) -> list[str]:
    return [
        r["Properties"]["Value"]
        for _s, _l, r in asm.all_resources("AWS::SSM::Parameter")
        if r["Properties"].get("Name") == "/pai-auto/base/cache-mode"
    ]


@pytest.mark.parametrize("mode", ["writable", "read-only"])
def test_s3files_client_grants_scoped_to_one_file_system(full_asm, mode):
    """Write and root only on the cache. runs/ is always mount-only, and so is every client with -c cacheReadOnly."""
    asm = full_asm if mode == "writable" else _read_only_asm()
    seen = 0
    for stack, tmpl in asm.templates.items():
        for lid, _r, st in cfn.iter_policy_statements(tmpl):
            acts = [a for a in cfn.as_list(st.get("Action")) if a.startswith("s3files:")]
            if not acts or not cfn.is_allow(st):
                continue
            seen += 1
            res = [cfn.render(r) for r in cfn.as_list(st.get("Resource"))]
            assert len(res) == 1, f"{stack}/{lid}: {res}"
            assert re.fullmatch(r"arn:aws:s3files:[a-z0-9-]+:\d{12}:file-system/\$\{.+\}", res[0]), (
                f"{stack}/{lid}: not a single, token-resolved file system: {res[0]}"
            )
            if {"s3files:ClientWrite", "s3files:ClientRootAccess"} & set(acts):
                assert "CacheFileSystem" in res[0], f"{stack}/{lid}: write/root access outside the cache: {res[0]}"
            if "RunsFileSystem" in res[0]:
                assert acts == ["s3files:ClientMount"], f"{stack}/{lid}: runs/ must be mount-only: {acts}"
            if mode == "read-only":
                assert acts == ["s3files:ClientMount"], f"{stack}/{lid}: -c cacheReadOnly=true is mount-only: {acts}"
    assert seen >= 4, "expected S3 Files client grants (GPU, AlpaSim, desktop cache + runs)"


ECR_PULL = {
    "ecr:BatchCheckLayerAvailability",
    "ecr:BatchGetImage",
    "ecr:GetDownloadUrlForLayer",
    "ecr:DescribeImages",
    "ecr:DescribeRepositories",
    "ecr:GetAuthorizationToken",
}
ECR_PUSH = {"ecr:InitiateLayerUpload", "ecr:UploadLayerPart", "ecr:CompleteLayerUpload", "ecr:PutImage"}


def test_desktop_is_ecr_pull_only_and_writes_only_its_secrets(full_asm):
    """It cannot overwrite the SSM contract. No Bedrock without -c desktopBedrock=true."""
    stmts = cfn.statements_for_role(full_asm, "PhysicalAiAutoDesktop", "DesktopInstanceRole")
    assert stmts
    contract = ["/pai-auto/desktop/launch-template-id", "/pai-auto/desktop/ami-id", "/pai-auto/desktop/bedrock-models"]
    for st in stmts:
        acts = set(cfn.as_list(st.get("Action")))
        res = [cfn.render(r) for r in cfn.as_list(st.get("Resource"))]
        ecr = {a for a in acts if a.startswith("ecr:")}
        assert ecr <= ECR_PULL, f"desktop ECR actions beyond pull: {sorted(ecr - ECR_PULL)}"
        if ecr - {"ecr:GetAuthorizationToken"}:
            assert all(
                r.endswith((":repository/pai-auto/cache/alpasim-base", ":repository/" + NUREC_RUN_REPO)) for r in res
            ), res
        ssm_write = {a for a in acts if a.startswith("ssm:") and not a.startswith(("ssm:Get", "ssm:Describe"))}
        if ssm_write and cfn.is_allow(st):
            assert ssm_write == {"ssm:PutParameter", "ssm:DeleteParameter"}, sorted(ssm_write)
            for r in res:
                assert re.fullmatch(
                    r"arn:aws:ssm:[a-z0-9-]+:\d{12}:parameter"
                    r"/pai-auto/desktop/i-\*/[a-z-]+",
                    r,
                ), r
                assert not any(fnmatch.fnmatchcase(n, r.split(":parameter", 1)[1]) for n in contract), r
        assert not any(a.startswith("bedrock:") for a in acts), "Bedrock without -c desktopBedrock=true"


ALPASIM_REPOS = {"pai-auto/cache/alpasim-base", "pai-auto/cache/alpasim-buildcache"}
CURATOR_REPO = "pai-auto/cache/cosmos-curate"
CAPTION_REPO = "pai-auto/cache/caption"
SCENARIO_REPO = "pai-auto/cache/scenario"  # -c scenario=true. Only the fill job pushes it
NUREC_RUN_REPO = "pai-auto/cache/nurec-run"
NUREC_REPOS = {NUREC_RUN_REPO, "pai-auto/cache/nurec-tools"}


def _assert_ecr_push_roles(asm, expected: set[tuple[str, str]]) -> None:
    found = _roles_with(asm, lambda st: bool(ECR_PUSH & set(cfn.as_list(st.get("Action")))))
    assert {(s, cfn.base_id(r)) for s, r in found} == expected, found
    for stack, tmpl in asm.templates.items():
        for lid, _r, st in cfn.iter_policy_statements(tmpl):
            if ECR_PUSH & set(cfn.as_list(st.get("Action"))):
                res = {cfn.render(r).rsplit(":repository/", 1)[-1] for r in cfn.as_list(st.get("Resource"))}
                # only the fill job pushes the Curator, NuRec and scenario images, in every cache mode. The data-lake
                # fill pushes only the caption image
                own = {CURATOR_REPO, *NUREC_REPOS, SCENARIO_REPO}
                want = ALPASIM_REPOS | (own if stack == "PhysicalAiAutoCacheFill" else set())
                if stack == "PhysicalAiAutoLakeCacheFill":
                    want = {CAPTION_REPO}
                assert res == want, (stack, lid, res)


def test_ecr_push_only_for_the_cache_fill_role_when_read_only():
    """Each fill role pushes to its own repositories. The AlpaSim runtimes only pull."""
    asm = _read_only_asm()
    _assert_ecr_push_roles(
        asm, {("PhysicalAiAutoCacheFill", "CacheFillRole"), ("PhysicalAiAutoLakeCacheFill", "LakeCacheFillRole")}
    )
    for stack, role in (("PhysicalAiAutoBase", "AlpaSimInstanceRole"), ("PhysicalAiAutoGpuBatch", "AlpaSimJobRole")):
        for st in cfn.statements_for_role(asm, stack, role):
            acts = set(cfn.as_list(st.get("Action")))
            if acts & ECR_PULL - {"ecr:GetAuthorizationToken"}:
                res = {cfn.render(r).rsplit(":repository/", 1)[-1] for r in cfn.as_list(st.get("Resource"))}
                assert res <= ALPASIM_REPOS | {NUREC_RUN_REPO}, (role, res)
    assert _cache_writers(asm) == set()
    assert _cache_mode(asm) == ["read-only"]


def test_nurec_images_are_pushed_by_the_fill_job_and_only_pulled_by_the_runtimes(full_asm):
    def on_repo(st):
        return any(cfn.render(r).rsplit(":repository/", 1)[-1] in NUREC_REPOS for r in cfn.as_list(st.get("Resource")))

    found = {(s, cfn.base_id(r)) for s, r in _roles_with(full_asm, on_repo)}
    fill = ("PhysicalAiAutoCacheFill", "CacheFillRole")
    runtimes = {
        ("PhysicalAiAutoBase", "GpuInstanceRole"),
        ("PhysicalAiAutoBase", "AlpaSimInstanceRole"),
        ("PhysicalAiAutoGpuBatch", "AlpaSimJobRole"),
        ("PhysicalAiAutoGpuBatch", "NuRecJobRole"),
        ("PhysicalAiAutoGpuBatch", "NuRecAvExecutionRole"),
        ("PhysicalAiAutoDesktop", "DesktopInstanceRole"),
    }
    assert {fill} | runtimes <= found, found
    for stack, role in found - {fill}:
        for st in cfn.allow_statements_for_role(full_asm, stack, role):
            if on_repo(st):
                assert set(cfn.as_list(st["Action"])) <= ECR_PULL, (stack, role, st)


def test_curator_image_cache_is_pushed_by_the_fill_job_and_pulled_by_curate(full_asm):
    """Curate pulls it as GpuInstanceRole, through PhysicalAiAutoCurate's CuratorImageRead policy."""

    def on_repo(st):
        return any(cfn.render(r).endswith(":repository/" + CURATOR_REPO) for r in cfn.as_list(st.get("Resource")))

    found = {(s, cfn.base_id(r)) for s, r in _roles_with(full_asm, on_repo)}
    assert found == {("PhysicalAiAutoCacheFill", "CacheFillRole"), ("PhysicalAiAutoBase", "GpuInstanceRole")}, found
    for st in cfn.allow_statements_for_role(full_asm, "PhysicalAiAutoBase", "GpuInstanceRole"):
        if on_repo(st):
            assert set(cfn.as_list(st["Action"])) <= ECR_PULL, st
    # the pull comes with -c curate=true only
    without = cfn.synth({k: v for k, v in cfn.ALL_FLAGS.items() if k != "curate"})
    assert not [st for st in cfn.statements_for_role(without, "PhysicalAiAutoBase", "GpuInstanceRole") if on_repo(st)]


def test_caption_image_is_pushed_by_the_data_lake_fill_and_pulled_by_the_caption_job_only(full_asm):
    """The repository has no policy, so no other account or role gets it from there (cache-fill D5)."""
    ((lid, repo),) = [
        (lid, r)
        for lid, r in full_asm.resources("PhysicalAiAutoIngest", "AWS::ECR::Repository").items()
        if r["Properties"]["RepositoryName"] == CAPTION_REPO
    ]
    assert "RepositoryPolicyText" not in repo["Properties"]

    def on_repo(st):
        return any(
            cfn.render(r).endswith(":repository/" + CAPTION_REPO) or cfn.render(r) == f"${{{lid}.Arn}}"
            for r in cfn.as_list(st.get("Resource"))
        )

    found = {(s, cfn.base_id(r)) for s, r in _roles_with(full_asm, on_repo)}
    assert found == {
        ("PhysicalAiAutoLakeCacheFill", "LakeCacheFillRole"),
        ("PhysicalAiAutoIngest", "CaptionContainerExecutionRole"),
    }, found
    for st in cfn.allow_statements_for_role(full_asm, "PhysicalAiAutoIngest", "CaptionContainerExecutionRole"):
        if on_repo(st):
            assert set(cfn.as_list(st["Action"])) <= ECR_PULL, st
    # the HyperPod captions alone build no image
    asm = cfn.synth({"autoCaption": "false", "hyperpod": "true", "hyperpodLake": "true"})
    assert not asm.resources("PhysicalAiAutoIngest", "AWS::ECR::Repository")
    acts = cfn.allowed_actions(cfn.statements_for_role(asm, "PhysicalAiAutoLakeCacheFill", "LakeCacheFillRole"))
    assert not [a for a in acts if a.startswith("ecr:")], acts


def test_cache_is_writable_by_default(full_asm):
    """Cosmos3InstanceRole mounts the cache read-only in every mode, so it cannot write what other stages load."""
    _assert_ecr_push_roles(
        full_asm,
        {
            ("PhysicalAiAutoBase", "AlpaSimInstanceRole"),
            ("PhysicalAiAutoGpuBatch", "AlpaSimJobRole"),
            ("PhysicalAiAutoCacheFill", "CacheFillRole"),
            ("PhysicalAiAutoLakeCacheFill", "LakeCacheFillRole"),
        },
    )
    assert _cache_writers(full_asm) == {
        ("PhysicalAiAutoBase", "GpuInstanceRole"),
        ("PhysicalAiAutoBase", "AlpaSimInstanceRole"),
        ("PhysicalAiAutoDesktop", "DesktopInstanceRole"),
        ("PhysicalAiAutoAutolabelTrain", "AutolabelTrainInstanceRole"),
    }
    assert _cache_mode(full_asm) == ["writable"]


def test_cache_fill_markers_are_outside_cache():
    """The fill skips a model whose marker exists, and the runtimes can write cache/ through S3 Files."""
    from stacks.base_stack import CACHE_FILL_MARKER_PREFIX, CACHE_PREFIX

    assert not CACHE_FILL_MARKER_PREFIX.startswith(CACHE_PREFIX), "the fill markers are inside the S3 Files cache"
    fill = code_only((cfn.REPO_ROOT / "scripts/cache_fill.sh").read_text())
    assert f'"s3://$BUCKET/{CACHE_FILL_MARKER_PREFIX.rstrip("/")}"' in fill, "the fill writes its markers elsewhere"
    assert ".pai-fill" not in fill, "the fill writes a marker inside cache/"


# The SSM parameter reads of the one managed policy on these roles that has them.
_MANAGED_SSM_READS = {
    "AmazonSSMManagedInstanceCore": [
        {"Effect": "Allow", "Action": ["ssm:GetParameter", "ssm:GetParameters"], "Resource": "*"}
    ]
}
_NORMALIZE = {"${AWS::Partition}": "aws", "${AWS::Region}": cfn.TEST_REGION, "${AWS::AccountId}": cfn.TEST_ACCOUNT}


def _arn(value) -> str:
    s = cfn.render(value)
    for k, v in _NORMALIZE.items():
        s = s.replace(k, v)
    return s


def _can(statements: list[dict], action: str, resource: str) -> bool:
    """IAM evaluation for one action / resource: an explicit Deny wins, else any Allow (conditions ignored)."""

    def applies(st):
        if not any(fnmatch.fnmatchcase(action, a) for a in cfn.as_list(st.get("Action"))):
            return False
        if "NotResource" in st:
            return not any(fnmatch.fnmatchcase(resource, _arn(r)) for r in cfn.as_list(st["NotResource"]))
        return any(fnmatch.fnmatchcase(resource, _arn(r)) for r in cfn.as_list(st.get("Resource")))

    hits = [st for st in statements if applies(st)]
    return any(cfn.is_allow(st) for st in hits) and not any(not cfn.is_allow(st) for st in hits)


def _ssm_readers(asm, name: str, region: str = cfn.TEST_REGION) -> set[tuple[str, str]]:
    """(stack, base logical ID) of the roles that can read the parameter `name`."""
    resource = f"arn:aws:ssm:{region}:{cfn.TEST_ACCOUNT}:parameter{name}"
    found = set()
    for stack, lid, sts in _role_statements(asm):
        for arn in cfn.managed_policy_arns(asm, stack, lid):
            sts = sts + _MANAGED_SSM_READS.get(arn.rsplit("/", 1)[-1], [])
        if any(_can(sts, a, resource) for a in ("ssm:GetParameter", "ssm:GetParameters")):
            found.add((stack, cfn.base_id(lid)))
    return found


def test_ssm_reads_stay_in_the_namespace(full_asm):
    """AmazonSSMManagedInstanceCore allows ssm:GetParameter(s) on "*": explicit Denies keep the roles in /pai-auto/*."""
    contract = _ssm_readers(full_asm, "/pai-auto/base/hf-secret-arn")
    assert {
        ("PhysicalAiAutoBase", "AlpamayoInstanceRole"),
        ("PhysicalAiAutoDesktop", "DesktopInstanceRole"),
        ("PhysicalAiAutoAnnotation", "AnnotationInstanceRole"),
        ("PhysicalAiAutoAutolabelTrain", "AutolabelTrainInstanceRole"),
        ("PhysicalAiAutoGpuBatch", "TransferJobRole"),
    } <= contract, contract
    # operators read other names with their own credentials
    for name in ("/other-workload/hf-token", "/other-workload/docker-pat", "/other-workload/db-password"):
        assert not _ssm_readers(full_asm, name), name
    # every role with the managed SSM policy carries the Denies
    denies = {"DenyDesktopSecrets", "DenyParametersOutsideNamespace"}
    for stack, lid, sts in _role_statements(full_asm):
        if any(a.endswith("/AmazonSSMManagedInstanceCore") for a in cfn.managed_policy_arns(full_asm, stack, lid)):
            sids = {st.get("Sid") for st in sts if not cfn.is_allow(st)}
            assert denies <= sids or "DenyParameterReads" in sids, (stack, lid, sids)
    # Batch hosts read no parameter: their jobs' roles do
    for host in (
        ("PhysicalAiAutoGpuBatch", "EcsInstanceRole"),
        ("PhysicalAiAutoIngest", "CaptionHostRole"),
        ("PhysicalAiAutoIngest", "AnonymiseHostRole"),
    ):
        assert host not in contract, host


# The roles whose runs download gated Hugging Face content
HF_SECRET_READERS = {
    ("PhysicalAiAutoBase", "GpuInstanceRole"),
    ("PhysicalAiAutoBase", "AlpamayoInstanceRole"),
    ("PhysicalAiAutoBase", "AlpaSimInstanceRole"),
    ("PhysicalAiAutoGpuBatch", "NuRecJobRole"),
    ("PhysicalAiAutoGpuBatch", "TransferJobRole"),
    ("PhysicalAiAutoGpuBatch", "AlpaSimJobRole"),
    ("PhysicalAiAutoDesktop", "DesktopInstanceRole"),
    ("PhysicalAiAutoHyperPod", "ClusterExecRole"),
    ("PhysicalAiAutoAnnotation", "AnnotationInstanceRole"),
    ("PhysicalAiAutoAutolabelTrain", "AutolabelTrainInstanceRole"),
    ("PhysicalAiAutoCosmos3", "Cosmos3InstanceRole"),
    ("PhysicalAiAutoAlpamayoExport", "AlpamayoExportInstanceRole"),
    ("PhysicalAiAutoCacheFill", "CacheFillRole"),
    # its own stack's LakeHfToken, data lake region only (cache-fill D7)
    ("PhysicalAiAutoLakeCacheFill", "LakeCacheFillRole"),
    (
        "PhysicalAiAutoBase",
        "PreflightCheckRole",
    ),  # `preflight` checks the stored token and NGC key
    # the dataset import's ECS secret (a gated origin), data lake Region only
    ("PhysicalAiAutoIngest", "DatasetImportContainerExecutionRole"),
}


def _hf_secret_reads(asm: cfn.Assembly) -> dict[tuple[str, str], set[str]]:
    """(stack, role) -> Secrets Manager actions on HfToken or LakeHfToken, by Ref, export or contract parameter."""
    hf = re.compile(r"HfToken[0-9A-F]{8}|(base|lakecachefill)hfsecretarn")
    found: dict[tuple[str, str], set[str]] = {}
    for stack, lid, sts in _role_statements(asm):
        for st in filter(cfn.is_allow, sts):
            acts = {a for a in cfn.as_list(st["Action"]) if a.startswith("secretsmanager:")}
            if acts and any(hf.search(cfn.render(x)) for x in cfn.as_list(st.get("Resource"))):
                found.setdefault((stack, cfn.base_id(lid)), set()).update(acts)
    return found


def test_hf_token_secret_is_read_by_the_gated_download_roles_only(full_asm):
    """GetSecretValue and DescribeSecret only, in each GPU region."""
    reads = _hf_secret_reads(full_asm)
    assert set(reads) == HF_SECRET_READERS, sorted(set(reads) ^ HF_SECRET_READERS)
    for role, acts in reads.items():
        assert acts <= {"secretsmanager:GetSecretValue", "secretsmanager:DescribeSecret"}, (role, acts)
    second = "us-west-2"
    asm = cfn.synth({**cfn.ALL_FLAGS, "gpuRegions": f"{cfn.TEST_REGION},{second}", "dataLakeRead": "true"})
    regional = {
        (s, r)
        for s, r in HF_SECRET_READERS
        if s
        not in (
            "PhysicalAiAutoDesktop",
            "PhysicalAiAutoHyperPod",
            "PhysicalAiAutoIngest",
            "PhysicalAiAutoLakeCacheFill",
        )
    }
    assert {k for k in _hf_secret_reads(asm) if k[0].endswith(second)} == {(f"{s}-{second}", r) for s, r in regional}


def _contract_param_ref(name: str) -> dict:
    """The Ref that value_for_string_parameter makes for `name`: its alphanumerics, then a fixed aws-cdk-lib GUID."""
    return {"Ref": f"SsmParameterValue{re.sub(r'[^0-9A-Za-z]', '', name)}C96584B6F00A464EAD1953AFF4B05118Parameter"}


@pytest.mark.parametrize(
    "resource,found",
    [
        (_contract_param_ref("/pai-auto/lake-cache-fill/hf-secret-arn"), True),
        (_contract_param_ref("/pai-auto/base/hf-secret-arn"), True),
        ({"Ref": "LakeHfToken7479E7AC"}, True),
        (_contract_param_ref("/pai-auto/base/ngc-secret-arn"), False),
    ],
    ids=["lake-contract", "base-contract", "lake-ref", "ngc-contract"],
)
def test_the_hf_reader_check_sees_a_read_through_either_contract_key(resource, found):
    policy = {"Statement": [{"Effect": "Allow", "Action": "secretsmanager:GetSecretValue", "Resource": resource}]}
    template = {
        "Resources": {
            "ReaderRole1234ABCD": {"Type": "AWS::IAM::Role", "Properties": {}},
            "ReaderPolicy": {
                "Type": "AWS::IAM::Policy",
                "Properties": {"Roles": [{"Ref": "ReaderRole1234ABCD"}], "PolicyDocument": policy},
            },
        }
    }
    asm = cfn.Assembly(outdir=cfn.REPO_ROOT, templates={"PhysicalAiAutoX": template}, manifest={})
    want = {("PhysicalAiAutoX", "ReaderRole"): {"secretsmanager:GetSecretValue"}} if found else {}
    assert _hf_secret_reads(asm) == want


DESKTOP_SECRET_NAMES = [f"/pai-auto/desktop/i-0123456789abcdef0/{k}" for k in ("dcv-token", "password")]


@pytest.mark.parametrize("ctx", [None, {"desktopTrigger": "true"}], ids=["full", "desktopTrigger"])
def test_no_role_reads_the_desktop_secrets(full_asm, ctx):
    """IAM cannot match a parameter name to the caller's instance ID, so every role is denied desktop/i-*."""
    from stacks import ssm_contract

    asm = full_asm if ctx is None else cfn.synth(ctx)
    for name in DESKTOP_SECRET_NAMES:
        for region in (cfn.TEST_REGION, "us-west-2"):
            assert not _ssm_readers(asm, name, region), (name, region)
    assert ("PhysicalAiAutoDesktop", "DesktopInstanceRole") in _ssm_readers(asm, "/pai-auto/base/hf-secret-arn")
    assert ("PhysicalAiAutoDesktop", "DesktopInstanceRole") in _ssm_readers(asm, "/pai-auto/desktop/launch-template-id")
    # the Deny covers the per-instance path itself and the values under it
    arn = f"arn:aws:ssm:{cfn.TEST_REGION}:{cfn.TEST_ACCOUNT}:parameter"
    stmts = cfn.statements_for_role(asm, "PhysicalAiAutoDesktop", "DesktopInstanceRole")
    (deny,) = [st for st in stmts if st.get("Sid") == "DenyDesktopSecrets"]
    assert sorted(cfn.as_list(deny["Action"])) == sorted(ssm_contract.SSM_VALUE_READS)
    for a in ssm_contract.SSM_VALUE_READS:
        for res in (f"{arn}/pai-auto/desktop/i-0123456789abcdef0", *(arn + n for n in DESKTOP_SECRET_NAMES)):
            assert not _can([{"Effect": "Allow", "Action": a, "Resource": "*"}, deny], a, res), (a, res)


def test_no_role_lists_the_desktop_secrets_from_a_parent_path(full_asm):
    """SSM returns denied sub-parameters to a recursive GetParametersByPath, so a Deny on desktop/i-* is not enough."""
    from stacks import ssm_contract

    for stack, tmpl in full_asm.templates.items():
        for lid, _r, st in cfn.iter_policy_statements(tmpl):
            if cfn.is_allow(st):
                for a in cfn.as_list(st.get("Action")):
                    assert not fnmatch.fnmatchcase("ssm:GetParametersByPath", a), (stack, lid, a)
    roles = 0
    allow_all = [{"Effect": "Allow", "Action": "ssm:GetParametersByPath", "Resource": "*"}]
    for stack, lid, sts in _role_statements(full_asm):
        if not any(st.get("Sid") == "DenyDesktopSecrets" for st in sts):
            continue
        roles += 1
        for region in (cfn.TEST_REGION, "us-west-2"):
            base = f"arn:aws:ssm:{region}:{cfn.TEST_ACCOUNT}:parameter"
            for path in (
                *ssm_contract.DESKTOP_SECRET_ANCESTORS,
                "/pai-auto/desktop/i-0123456789abcdef0",  # pragma: allowlist secret  a placeholder instance ID
            ):
                assert not _can(allow_all + sts, "ssm:GetParametersByPath", base + path), (stack, lid, path)
            assert _can(allow_all + sts, "ssm:GetParametersByPath", base + "/pai-auto/base")
    assert roles >= 10, roles


def check_launches_name_the_contract_subnets(asm: cfn.Assembly) -> None:
    """RunInGpuVpc names the private subnets, never ec2:Vpc: in a created VPC that also allows the public-nat
    subnets (network-attach D6)."""
    for stack in ("PhysicalAiAutoDesktop", "PhysicalAiAutoOrchestration"):
        tmpl = asm.templates[stack]
        (st,) = [st for _, _, st in cfn.iter_policy_statements(tmpl) if st.get("Sid") == "RunInGpuVpc"]
        assert cfn.as_list(st["Action"]) == ["ec2:RunInstances"] and cfn.render(st["Resource"]).endswith(":subnet/*")
        assert list(st["Condition"]) == ["StringEquals"] and list(st["Condition"]["StringEquals"]) == ["ec2:SubnetID"]
        sep, ref = st["Condition"]["StringEquals"]["ec2:SubnetID"]["Fn::Split"]
        param = tmpl["Parameters"][ref["Ref"]]
        assert sep == "," and param["Default"] == "/pai-auto/base/private-subnet-ids", param
        assert param["Type"] == "AWS::SSM::Parameter::Value<String>"
        assert "ec2:Vpc" not in json.dumps(tmpl), stack


def test_launches_name_the_contract_subnets():
    check_launches_name_the_contract_subnets(cfn.synth({"desktopTrigger": "true", "orchestration": "true"}))


def test_ncore_export_writes_only_ncore_of_each_gpu_regions_artifacts_bucket():
    """Its one read in a GPU Region's artifacts bucket, for `data samples --sequence-s3`, has an explicit deny of
    PhysicalAI-AV data."""
    asm = cfn.synth({"recordings": "true", "gpuRegions": "us-east-2,us-west-2"})
    sts = {
        st.get("Sid"): st
        for st in cfn.statements_for_role(asm, "PhysicalAiAutoIngest", "NcoreExportJobRole")
        if (st.get("Sid") or "").startswith(("NcoreCopy", "NcoreSamples"))
    }
    assert sorted(sts) == [
        "NcoreCopy0",
        "NcoreCopy0Key",
        "NcoreCopy1",
        "NcoreCopy1Key",
        "NcoreSamplesDenyConfidential0",
        "NcoreSamplesDenyConfidential1",
        "NcoreSamplesRead0",
        "NcoreSamplesRead1",
    ], sorted(sts)
    for n, region in enumerate(("us-east-2", "us-west-2")):
        bucket = f"arn:aws:s3:::pai-auto-artifacts-{cfn.TEST_ACCOUNT}-{region}-an"
        put, key, read = sts[f"NcoreCopy{n}"], sts[f"NcoreCopy{n}Key"], sts[f"NcoreSamplesRead{n}"]
        assert cfn.as_list(read["Action"]) == ["s3:GetObject"]
        assert sorted(cfn.render(r) for r in cfn.as_list(read["Resource"])) == [
            f"{bucket}/datasets/*.zarr.itar",
            f"{bucket}/ncore/*/checks/checks.json",
            f"{bucket}/ncore/*/sequence/*.zarr.itar",
            f"{bucket}/ncore/*/sequence/sequence.sha256",
        ]
        deny = sts[f"NcoreSamplesDenyConfidential{n}"]
        assert deny["Effect"] == "Deny" and cfn.as_list(deny["Action"]) == ["s3:GetObject"]
        denied = [cfn.render(r)[len(bucket) + 1 :] for r in cfn.as_list(deny["Resource"])]
        # each PhysicalAI-AV key form of scripts/lineage/sources.py
        pai = [
            "ncore/source=physicalai-av/drive_id=physicalai-av-0a1b/run_id=x/sequence/s.ncore4.zarr.itar",
            "ncore/source=own/drive_id=physicalai-av-0a1b/run_id=x/sequence/s.ncore4.zarr.itar",
            "datasets/ncore/physicalai-av-clip/r/s.ncore4.zarr.itar",
            "datasets/nvidia/PhysicalAI-Autonomous-Vehicles/s.ncore4.zarr.itar",
            "datasets/copy/clipgt-0a1b/s.ncore4.zarr.itar",
        ]
        assert all(any(fnmatch.fnmatchcase(k, d) for d in denied) for k in pai), denied
        assert not any(fnmatch.fnmatchcase("datasets/own/bag01/bag01.ncore4.zarr.itar", d) for d in denied)
        assert sorted(cfn.as_list(put["Action"])) == ["s3:AbortMultipartUpload", "s3:PutObject", "s3:PutObjectTagging"]
        assert cfn.render(put["Resource"]) == bucket + "/ncore/*"
        assert cfn.render(key["Resource"]) == f"arn:aws:kms:{region}:{cfn.TEST_ACCOUNT}:key/*"
        assert key["Condition"] == {
            "StringEquals": {"kms:ViaService": f"s3.{region}.amazonaws.com", "kms:EncryptionContext:aws:s3:arn": bucket}
        }


def test_every_runner_role_lists_versions_only_under_the_run_folders_it_writes(full_asm):
    """The end of a run tags every version of its run folder (run_catalog.py tag_run). bucket.grant_read also allows
    s3:List*, so a deny limits it to the run folders, also without a prefix."""
    for stack, role in GPU_RUNTIME_ROLES:
        writes = sorted(w + "/*" for w in GPU_WRITE_PREFIXES[role] if w.startswith("runs/stage="))
        sts = cfn.statements_for_role(full_asm, stack, role)
        lists = [
            s
            for s in sts
            if any(fnmatch.fnmatchcase("s3:ListBucketVersions", a) for a in cfn.as_list(s["Action"]))
            and any(not cfn.render(r).endswith("*") for r in cfn.as_list(s["Resource"]))
        ]
        allows = [s for s in lists if s["Effect"] == "Allow"]
        denies = [s for s in lists if s["Effect"] == "Deny"]
        scoped = [s for s in allows if "s3:ListBucketVersions" in cfn.as_list(s["Action"])]
        if writes:
            assert len(scoped) == 1, (role, scoped)
            assert sorted(cfn.as_list(scoped[0]["Condition"]["StringLike"]["s3:prefix"])) == writes, role
        else:
            assert not scoped, (role, scoped)
        if not allows:
            continue
        assert len(denies) == 1, (role, denies)
        cond = denies[0].get("Condition")
        assert (sorted(cfn.as_list(cond["StringNotLike"]["s3:prefix"])) if cond else []) == writes, (role, cond)


# Every gate but -c anonymise and -c replicateClips, which needs it, so each mode below adds only its own gate
_NO_ANON = {
    k: v
    for k, v in cfn.ALL_FLAGS.items()
    if k not in ("anonymise", "replicateClips", *cfn.ANON_CONTEXT, *cfn.REPLICA_CONTEXT)
}
# The clip writers read the clips back for their join: not a compute read
_LAKE_CLIP_WRITERS = ("SplitJobRole", "DatasetImportJobRole")


@pytest.mark.parametrize(
    "extra,condition",
    [
        (_NO_ANON, None),
        (cfn.ALL_FLAGS, {"StringNotEquals": {"s3:ExistingObjectTag/pai-pii": "unredacted"}}),
        (
            {**_NO_ANON, "piiStrictReads": "true"},
            {"StringEquals": {"s3:ExistingObjectTag/pai-pii": ["redacted", "none"]}},
        ),
    ],
    ids=["default", "anonymise", "piiStrictReads"],
)
def test_lake_clip_reads_carry_the_tag_condition_of_their_mode(extra, condition):
    """No condition by default, so a customer's own data reads out of the box. The search results never carry one."""
    asm = cfn.synth(extra)
    seen = {}
    for stack, tmpl in asm.templates.items():
        for lid, _res, st in cfn.iter_policy_statements(tmpl):
            if st.get("Effect") != "Allow" or lid.startswith(_LAKE_CLIP_WRITERS):
                continue
            if not any(fnmatch.fnmatch("s3:GetObject", a) for a in cfn.as_list(st.get("Action"))):
                continue
            res = [cfn.render(r) for r in cfn.as_list(st.get("Resource"))]
            if any(r.endswith("/clips/*") and "datalake" in r for r in res):
                if not all(r.endswith("/clips/*") for r in res):  # the one statement of clips and results, no condition
                    assert condition is None and "Condition" not in st, res
                seen.setdefault(stack, []).append(st.get("Condition"))
    assert set(seen) == {
        "PhysicalAiAutoBase",
        "PhysicalAiAutoGpuBatch",
        "PhysicalAiAutoDesktop",
        "PhysicalAiAutoIngest",
        "PhysicalAiAutoSearch",
        "PhysicalAiAutoHyperPod",
        "PhysicalAiAutoLineage",
    }, sorted(seen)
    assert all(c == condition for conds in seen.values() for c in conds), seen


@pytest.mark.parametrize(
    "stack, role, projects",
    [
        ("PhysicalAiAutoLakeCacheFill", "LakeCacheFillRole", ["pai-auto-lake-cache-fill"]),
        ("PhysicalAiAutoCacheFill", "CacheFillRole", ["pai-auto-cache-fill"]),
    ],
)
def test_a_codebuild_role_trusts_only_the_projects_of_its_stack(full_asm, stack, role, projects):
    """Another project of the account cannot run as it, read the HF token or push the cache images."""
    tmpl = full_asm.templates[stack]
    trust = tmpl["Resources"][cfn.role_logical_id(tmpl, role)]["Properties"]["AssumeRolePolicyDocument"]["Statement"]
    (st,) = trust
    assert st["Principal"] == {"Service": "codebuild.amazonaws.com"}
    assert st["Condition"]["StringEquals"] == {"aws:SourceAccount": cfn.TEST_ACCOUNT}
    arns = [cfn.render(a) for a in cfn.as_list(st["Condition"]["ArnLike"]["aws:SourceArn"])]
    assert [a.split(f":codebuild:{cfn.TEST_REGION}:{cfn.TEST_ACCOUNT}:", 1)[-1] for a in arns] == [
        f"project/{p}" for p in projects
    ], arns
