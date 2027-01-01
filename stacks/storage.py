"""The storage of the app and how the other stacks find it (ADR-005).

Stacks import a bucket and key from the SSM contract (Store), not an export, so `pai infra teardown --keep-data` can
keep the storage stacks. The app makes nothing for a brought bucket (BYO_KEYS) and puts no policy on it. The top level
needs the standard library only: bin/preflight.sh runs `byo` and `restricted-check` (main()) with python3 -I and parses
their "<what>\t<bucket>\t<key ARN>\t<region>" and "<PASS|WARN|STEP>\t<text>" lines.
"""

from __future__ import annotations

import json
import re
import runpy
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
# What a deployment can bring -> the context keys of its bucket and KMS key
BYO_KEYS = {
    "datalake": ("dataLakeBucket", "dataLakeKeyArn"),
    "restricted": ("restrictedBucket", "restrictedKeyArn"),
    "artifacts": ("artifactsBucket", "artifactsKeyArn"),
}
BUCKET_RE = re.compile(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]")
KEY_ARN_RE = re.compile(r"arn:aws[a-z-]*:kms:([a-z0-9-]+):\d{12}:key/(mrk-)?[0-9a-f-]+")  # mrk-: multi-Region
# The ingest roles that the payload deny exempts, with their gate (None: always). Their stacks deploy later, so each
# role has a fixed name, with the Region in it as IAM names are per account (64 characters at most). split only
# without -c anonymise: with it, split reads the data lake's anonymised/.
RESTRICTED_READERS = {
    "qc": None,
    "probe": "recordings",
    "extract": "recordings",
    "anonymise": "anonymise",
    "split": None,
    "ncore": "recordings",
    "ncore-export": "recordings",
    "dataset-import": "datasetImport",
}
# The ingest roles that read the private drive records (GPS, pseudonyms, original file names), with their gate
PRIVATE_READERS = {"extract": "recordings"}
# app.py passes these to PhysicalAiAutoDataLake as well as to PhysicalAiAutoIngest
READER_GATES = ("anonymise", "recordings", "datasetImport")


def exempt_readers(readers: dict, gates) -> list[str]:
    """The purposes in `readers` whose role exists with `gates` on, in table order."""
    on = set(gates)
    return [r for r, g in readers.items() if (g is None or g in on) and not (r == "split" and "anonymise" in on)]


@dataclass(frozen=True)
class Byo:
    """A bucket that the deployment brings, and its KMS key. The region comes from the key ARN."""

    bucket: str
    key_arn: str
    region: str


_CONFIG: dict = {}


def _config(name: str):
    """A function of stacks/config.py, loaded by path once (python3 -I has no stacks package)."""
    if not _CONFIG:
        _CONFIG.update(runpy.run_path(str(Path(__file__).with_name("config.py"))))
    return _CONFIG[name]


def label(ctx: str) -> str:
    """The pai.toml name of a context key: "[storage] datalake_bucket" (stacks/config.py label)."""
    return _config("label")(ctx)


def bucket_and_key(bucket, key, what: str, bucket_ctx: str, key_ctx: str) -> Byo | None:
    """-c <bucket_ctx> -c <key_ctx> -> Byo, or None if both are missing. A ValueError stops the synth."""
    if not bucket and not key:
        return None
    if not (bucket and key):
        raise ValueError(f"{what}: set both {label(bucket_ctx)} and {label(key_ctx)} in pai.toml")
    if not BUCKET_RE.fullmatch(str(bucket)):
        raise ValueError(f"{label(bucket_ctx)} = {_config('toml_value')(str(bucket))}: not an S3 bucket name")
    m = KEY_ARN_RE.fullmatch(str(key))
    if not m:
        raise ValueError(f"{label(key_ctx)}: expected arn:aws:kms:<region>:<account>:key/<id>")
    return Byo(str(bucket), str(key), m.group(1))


def byo(get) -> dict[str, Byo]:
    """The buckets that the deployment brings. get(key) reads the context."""
    out = {}
    for what, (b, k) in BYO_KEYS.items():
        found = bucket_and_key(get(b), get(k), label(b), b, k)
        if found:
            out[what] = found
    return out


def fixed_role_name(component: str, purpose: str, region: str) -> str:
    return f"pai-auto-{component}-{purpose}-{region}"


# ---------------------------------------------------------------------------------------------------------------
# The restricted bucket's read denies: one source for its policy and for the check of a brought bucket
# ---------------------------------------------------------------------------------------------------------------
# A copy needs GetObject on the source, replication GetObjectVersionForReplication, and the Attributes reads show
# sizes, parts and checksums.
PAYLOAD_READ_ACTIONS = [
    "s3:GetObject",
    "s3:GetObjectVersion",
    "s3:GetObjectAttributes",
    "s3:GetObjectVersionAttributes",
    "s3:GetObjectVersionForReplication",
]
# The denies whose exempt roles -c rawReaders extends (the private drive records have no such exception)
RAW_READER_SIDS = ("DenyPayloadReads", "DenyCameraReads")


def _restricted_patterns() -> tuple[tuple, str, str]:
    """The restricted patterns of stacks/layout.py, loaded by path: python3 -I puts no package on sys.path, and the
    file needs the standard library only."""
    names = runpy.run_path(str(REPO / "stacks" / "layout.py"))
    return names["RESTRICTED_READABLE"], names["RESTRICTED_PRIVATE"], names["RESTRICTED_CAMERAS"]


def restricted_statements(bucket_arn: str, role_arn, gates, raw_readers=()) -> list[dict]:
    """The deny statements of the restricted bucket's policy; role_arn(purpose) gives a fixed ingest role's ARN. A Deny
    in the bucket policy also blocks the operator, wide reads (ReadOnlyAccess), copies and replication.
    DenyPayloadReads is an allow-list: a key that RESTRICTED_READABLE does not name is payload, so a new tier is denied
    until layout.py names it (IAM `*` matches `/`, so the readable names are reserved at any depth)."""
    readable, private, cameras = _restricted_patterns()
    on = set(gates)

    def exempt(arns) -> dict:
        # An empty ArnNotEquals list is not valid: no condition, so the deny holds for all
        arns = list(arns)
        return {"Condition": {"ArnNotEquals": {"aws:PrincipalArn": arns}}} if arns else {}

    out = [
        {
            "Sid": "DenyPayloadReads",
            "Effect": "Deny",
            "Principal": {"AWS": "*"},
            "Action": PAYLOAD_READ_ACTIONS,
            "NotResource": [f"{bucket_arn}/{k}" for k in readable],
            **exempt([*(role_arn(r) for r in exempt_readers(RESTRICTED_READERS, on)), *raw_readers]),
        },
        {
            "Sid": "DenyPrivateDriveReads",
            "Effect": "Deny",
            "Principal": {"AWS": "*"},
            "Action": "s3:GetObject*",
            "Resource": f"{bucket_arn}/{private}",
            **exempt(role_arn(r) for r in exempt_readers(PRIVATE_READERS, on)),
        },
    ]
    if "anonymise" in on:
        out.append(
            {
                "Sid": "DenyCameraReads",
                "Effect": "Deny",
                "Principal": {"AWS": "*"},
                "Action": PAYLOAD_READ_ACTIONS,
                "Resource": f"{bucket_arn}/{cameras}",
                **exempt([role_arn("anonymise"), *raw_readers]),
            }
        )
    return out


def _as_list(v) -> list:
    return [] if v is None else list(v) if isinstance(v, list) else [v]


def _norm(st: dict) -> tuple[str, set]:
    """A statement without its Sid in one form, and apart from it the roles of its ArnNotEquals aws:PrincipalArn."""
    out, exempt = {}, set()
    for k, v in st.items():
        if k == "Sid":
            continue
        if k == "Principal":
            v = {"AWS": ["*"]} if v == "*" else {p: sorted(_as_list(x)) for p, x in v.items()}
        elif k in ("Action", "NotAction"):
            v = sorted(a.lower() for a in _as_list(v))
        elif k in ("Resource", "NotResource"):
            v = sorted(_as_list(v))
        elif k == "Condition":
            cond = {}
            for op, keys in v.items():
                for ck, cv in keys.items():
                    if (op, ck.lower()) == ("ArnNotEquals", "aws:principalarn"):
                        exempt = set(_as_list(cv))
                    else:
                        cond.setdefault(op, {})[ck.lower()] = sorted(map(str, _as_list(cv)))
            if not cond:
                continue  # only the exempt roles: the same statement as one without a condition
            v = cond
        out[k] = v
    return json.dumps(out, sort_keys=True), exempt


def _partition(region: str) -> str:
    return "aws-cn" if region.startswith("cn-") else "aws-us-gov" if region.startswith("us-gov-") else "aws"


def restricted_check(policy: str, bucket: str, account: str, region: str, gates) -> list[tuple[str, str]]:
    """(level, text) lines for a brought restricted bucket's policy: PASS per statement that it holds, else WARN and
    the statement as STEP lines. Not a refusal: the bucket's owner decides (docs/organisation-rollout.md)."""
    try:
        have = _as_list((json.loads(policy) if policy.strip() else {}).get("Statement"))
    except (ValueError, AttributeError):
        return [
            ("WARN", f"restricted: the policy of s3://{bucket} is not policy JSON: its read denies are not checked")
        ]
    part = _partition(region)
    role = lambda r: f"arn:{part}:iam::{account}:role/{fixed_role_name('ingest', r, region)}"  # noqa: E731
    found = [_norm(st) for st in have if isinstance(st, dict)]
    what = {
        "DenyPayloadReads": "any principal with s3:GetObject on the bucket reads the originals, extractions and "
        "NCore runs",
        "DenyPrivateDriveReads": "any principal with s3:GetObject on the bucket reads the private drive records "
        "(the original file names and the precise time base)",
        "DenyCameraReads": "with [stages.anonymise] enabled = true, the ingest roles that read the payloads (not "
        "only the anonymise job) read the unblurred camera videos of the extraction",
    }
    # The fixed ingest names of every gate: an exempt one that the deployment does not make is free
    fixed = {role(r) for r in {**RESTRICTED_READERS, **PRIVATE_READERS}}
    lines = []
    for want in restricted_statements(f"arn:{part}:s3:::{bucket}", role, gates):
        sid, (core, exempt) = want["Sid"], _norm(want)
        # The same statement but the Sid. More exempt roles only where -c rawReaders adds them, and no free ingest name.
        extra = next(
            (
                h_ex - exempt
                for h_core, h_ex in found
                if h_core == core
                and exempt <= h_ex
                and (h_ex == exempt or sid in RAW_READER_SIDS)
                and not (h_ex - exempt) & fixed
            ),
            None,
        )
        if extra is not None:
            more = (
                f" (and {len(extra)} other exempt role{'s' * (len(extra) > 1)}: {label('rawReaders')})" if extra else ""
            )
            lines.append(("PASS", f"restricted: s3://{bucket} has the read deny {sid}{more}"))
            continue
        hint = f" (add the {label('rawReaders')} roles to its aws:PrincipalArn list)" if sid in RAW_READER_SIDS else ""
        lines.append(
            (
                "WARN",
                f"restricted: s3://{bucket} lacks the read deny {sid} (or it differs): {what[sid]}. "
                f"The stacks put no policy on a brought bucket; its owner adds this statement{hint}:",
            )
        )
        lines += [("STEP", ln) for ln in json.dumps(want, indent=2).splitlines()]
    return lines


# ---------------------------------------------------------------------------------------------------------------
# The CDK side (aws_cdk imports stay in the functions, for the command line)
# ---------------------------------------------------------------------------------------------------------------
def fixed_role_arn(scope, component: str, purpose: str) -> str:
    """A fixed role name's ARN in the Region of scope's stack (no reference to the role)."""
    from aws_cdk import Stack

    stack = Stack.of(scope)
    return stack.format_arn(
        service="iam", region="", resource="role", resource_name=fixed_role_name(component, purpose, stack.region)
    )


@dataclass(frozen=True)
class Store:
    """A bucket that a storage stack publishes in the SSM contract, and that stack. An importing stack deploys after
    it."""

    component: str  # datalake | artifacts
    stack: object

    def ref(self, scope) -> tuple[str, str]:
        """(bucket name, KMS key ARN), resolved at deploy."""
        from aws_cdk import Stack

        from stacks import ssm_contract

        if Stack.of(scope) is not self.stack:
            Stack.of(scope).add_dependency(self.stack)
        return (ssm_contract.read(scope, self.component, "bucket"), ssm_contract.read(scope, self.component, "key-arn"))

    def bucket(self, scope):
        """The bucket with its key as an s3.IBucket of scope (the bucket grants add the KMS permissions)."""
        from aws_cdk import aws_kms as kms, aws_s3 as s3

        cid = "DataLakeBucket" if self.component == "datalake" else "ArtifactsBucket"
        found = scope.node.try_find_child(cid)
        if found is not None:
            return found
        name, key_arn = self.ref(scope)
        key = kms.Key.from_key_arn(scope, cid.replace("Bucket", "Key"), key_arn)
        return s3.Bucket.from_bucket_attributes(scope, cid, bucket_name=name, encryption_key=key)

    def restricted(self, scope) -> tuple[str, str]:
        """(restricted bucket name, RestrictedKey ARN), resolved at deploy. Grant it with restricted_grant(), not with
        bucket grants: they give the key without a prefix condition."""
        from aws_cdk import Stack

        from stacks import ssm_contract

        if self.component != "datalake":
            raise ValueError("only the data lake's contract has the restricted bucket")
        if Stack.of(scope) is not self.stack:
            Stack.of(scope).add_dependency(self.stack)
        return (
            ssm_contract.read(scope, "datalake", "restricted-bucket"),
            ssm_contract.read(scope, "datalake", "restricted-key-arn"),
        )


def restricted_grant(role, restricted: tuple[str, str], read=(), write=(), create=(), create_tags=None) -> None:
    """A role's grants on restricted bucket prefixes, once per role (fixed statement IDs). The bucket policy is the
    boundary, and this is depth. read has GetObjectVersion: the recording readers pin each read to a version. write has
    AbortMultipartUpload and Decrypt, for multipart parts. create needs If-None-Match, so an object never changes.
    create_tags ({prefix: pii class}) allows only the tag value that the prefix's writer sets, so a tag write lowers no
    class. No Bucket Key, so the key grant is per object ARN."""
    from aws_cdk import Stack, aws_iam as iam

    stack, (bucket, key_arn) = Stack.of(role), restricted
    objects = lambda prefixes: [f"arn:{stack.partition}:s3:::{bucket}/{p}" for p in prefixes]  # noqa: E731
    via = {"kms:ViaService": f"s3.{stack.region}.amazonaws.com"}
    for sid, actions, prefixes, keys, cond in (
        ("RestrictedRead", ["s3:GetObject", "s3:GetObjectVersion"], read, ["kms:Decrypt"], None),
        (
            "RestrictedWrite",
            ["s3:PutObject", "s3:PutObjectTagging", "s3:AbortMultipartUpload"],
            write,
            ["kms:Decrypt", "kms:GenerateDataKey"],
            None,
        ),
        (
            "RestrictedCreate",
            ["s3:PutObject"],
            create,
            ["kms:GenerateDataKey"],
            {"Null": {"s3:if-none-match": "false"}},
        ),
    ):
        if not prefixes:
            continue
        role.add_to_principal_policy(
            iam.PolicyStatement(sid=sid, actions=actions, resources=objects(prefixes), conditions=cond)
        )
        role.add_to_principal_policy(
            iam.PolicyStatement(
                sid=sid + "Key",
                actions=keys,
                resources=[key_arn],
                conditions={"StringEquals": via, "StringLike": {"kms:EncryptionContext:aws:s3:arn": objects(prefixes)}},
            )
        )
    tags = dict(create_tags or {})
    if set(tags) - set(create):
        raise ValueError(f"create_tags names prefixes that are not create prefixes: {sorted(set(tags) - set(create))}")
    for pii in sorted(set(tags.values())):
        role.add_to_principal_policy(
            iam.PolicyStatement(
                sid="RestrictedCreateTag" + pii.capitalize(),
                actions=["s3:PutObjectTagging"],
                resources=objects([q for q in create if tags.get(q) == pii]),
                conditions=only_tag(pii),
            )
        )


def only_tag(pii: str) -> dict:
    """The conditions of a PutObjectTagging grant that sets only pai-pii, to pii. A create-only grant needs it: S3
    authorizes a PutObject's tag as PutObjectTagging, which has no s3:if-none-match, so the create condition on it
    would deny every tagged create."""
    from stacks.layout import PII_TAG

    return {
        "StringEquals": {f"s3:RequestObjectTag/{PII_TAG}": pii},
        "ForAllValues:StringEquals": {"s3:RequestObjectTagKeys": [PII_TAG]},
    }


@dataclass(frozen=True)
class ExportTarget:
    """A GPU Region's artifacts bucket that a home Region job writes. key_arn: a brought bucket's key, or None for the
    Region's ArtifactsKey (no alias: the grant is key/* there, held to the bucket by the encryption context)."""

    region: str
    bucket: str
    key_arn: str | None = None


def artifacts_put_grant(role, target: ExportTarget, prefix: str, sid: str) -> None:
    """Writes of one prefix of an artifacts bucket in any Region, with its key through S3 for that bucket only (Bucket
    Key: the context is the bucket ARN). Decrypt too: a multipart SSE-KMS write decrypts its parts."""
    from aws_cdk import Stack, aws_iam as iam

    stack = Stack.of(role)
    bucket_arn = f"arn:{stack.partition}:s3:::{target.bucket}"
    role.add_to_principal_policy(
        iam.PolicyStatement(
            sid=sid,
            actions=["s3:PutObject", "s3:PutObjectTagging", "s3:AbortMultipartUpload"],
            resources=[f"{bucket_arn}/{prefix}"],
        )
    )
    key = target.key_arn or f"arn:{stack.partition}:kms:{target.region}:{stack.account}:key/*"
    role.add_to_principal_policy(
        iam.PolicyStatement(
            sid=sid + "Key",
            actions=["kms:Decrypt", "kms:GenerateDataKey"],
            resources=[key],
            conditions={
                "StringEquals": {
                    "kms:ViaService": f"s3.{target.region}.amazonaws.com",
                    "kms:EncryptionContext:aws:s3:arn": bucket_arn,
                }
            },
        )
    )


def artifacts_read_grant(role, target: ExportTarget, patterns, sid: str) -> None:
    """GetObject (no list) on key patterns of an artifacts bucket in any Region. The key grant comes from the role's
    artifacts_put_grant on that bucket."""
    from aws_cdk import Stack, aws_iam as iam

    bucket_arn = f"arn:{Stack.of(role).partition}:s3:::{target.bucket}"
    role.add_to_principal_policy(
        iam.PolicyStatement(sid=sid, actions=["s3:GetObject"], resources=[f"{bucket_arn}/{p}" for p in patterns])
    )


def artifacts_deny_read(role, target: ExportTarget, patterns, sid: str) -> None:
    """An explicit Deny of GetObject on key patterns of an artifacts bucket: it wins over artifacts_read_grant's
    wildcards."""
    from aws_cdk import Stack, aws_iam as iam

    bucket_arn = f"arn:{Stack.of(role).partition}:s3:::{target.bucket}"
    role.add_to_principal_policy(
        iam.PolicyStatement(
            sid=sid,
            effect=iam.Effect.DENY,
            actions=["s3:GetObject"],
            resources=[f"{bucket_arn}/{p}" for p in patterns],
        )
    )


# ---------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------
def cdk_json_context() -> dict:
    """The effective settings (stacks/config.py)."""
    return runpy.run_path(str(Path(__file__).with_name("config.py")))["effective"](REPO)


def ctx_bool(ctx: dict, name: str) -> bool:
    """A boolean gate by the rule of stacks/context.py ctx_bool (missing or empty: off). A copy, because python3 -I
    runs without the stacks package (tests/test_context.py compares the two)."""
    v = ctx.get(name)
    if v is None or v == "" or isinstance(v, bool):
        return bool(v)
    if isinstance(v, str) and v.lower() in ("true", "false"):
        return v.lower() == "true"
    raise ValueError(f"{label(name)} = {_config('toml_value')(v)}: expected true or false")


def main(argv: list[str]) -> int:
    try:
        if argv == ["byo"]:
            for what, b in byo(cdk_json_context().get).items():
                print(f"{what}\t{b.bucket}\t{b.key_arn}\t{b.region}")
            return 0
        if argv[:1] == ["restricted-check"] and len(argv) == 4:
            ctx = cdk_json_context()
            gates = [g for g in READER_GATES if ctx_bool(ctx, g)]
            for level, msg in restricted_check(sys.stdin.read(), *argv[1:], gates):
                print(f"{level}\t{msg}")
            return 0
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    print("usage: storage.py byo | restricted-check <bucket> <account> <region> < policy.json", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
