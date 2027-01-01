"""The storage stacks (stacks/storage.py) hold every bucket, keep it on a delete, and reach the other stacks through the
SSM contract only."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

import pytest

import cfn
from helpers import CLI_FILES, CONFIG_FILES, fake_aws_env, write_exe
from stacks import layout, storage

STORAGE = {"PhysicalAiAutoDataLake", "PhysicalAiAutoArtifacts"}
BYO_LAKE = {
    "dataLakeBucket": "own-data-lake",
    "dataLakeKeyArn": f"arn:aws:kms:{cfn.TEST_REGION}:{cfn.TEST_ACCOUNT}:key/11111111-1111-1111-1111-111111111111",
}


def _params(asm: cfn.Assembly, stack: str) -> dict[str, object]:
    return {
        r["Properties"]["Name"]: r["Properties"]["Value"] for r in asm.resources(stack, "AWS::SSM::Parameter").values()
    }


def test_only_the_storage_stacks_hold_buckets_and_they_keep_them(full_asm):
    """Their deny and TLS policies stay too."""
    holders = {s for s, _, _ in full_asm.all_resources("AWS::S3::Bucket")}
    assert holders == STORAGE
    for rtype in ("AWS::S3::Bucket", "AWS::S3::BucketPolicy"):
        found = list(full_asm.all_resources(rtype))
        assert found
        for stack, lid, r in found:
            assert r.get("DeletionPolicy") == "Retain" and r.get("UpdateReplacePolicy") == "Retain", f"{stack}/{lid}"


def test_the_data_lake_has_a_bucket_key_and_eventbridge_on_the_bucket(full_asm):
    (lake,) = [
        r["Properties"]
        for lid, r in full_asm.resources("PhysicalAiAutoDataLake", "AWS::S3::Bucket").items()
        if lid.startswith("DataLake")
    ]
    (rule,) = lake["BucketEncryption"]["ServerSideEncryptionConfiguration"]
    assert rule["BucketKeyEnabled"] is True and rule["ServerSideEncryptionByDefault"]["SSEAlgorithm"] == "aws:kms"
    assert lake["NotificationConfiguration"] == {"EventBridgeConfiguration": {"EventBridgeEnabled": True}}
    # no BucketNotificationsHandler Lambda (its log group has no retention)
    assert not [lid for _, lid, _ in full_asm.all_resources("Custom::S3BucketNotifications")]
    aliases = [
        r["Properties"]["AliasName"] for r in full_asm.resources("PhysicalAiAutoDataLake", "AWS::KMS::Alias").values()
    ]
    assert aliases == ["alias/pai-auto-datalake"]


def test_no_stack_exports_or_imports_a_storage_value(full_asm):
    for stack in STORAGE:
        assert not [o for o in full_asm.templates[stack].get("Outputs", {}).values() if "Export" in o], stack
    for stack, tmpl in full_asm.templates.items():
        imports = re.findall(r'"Fn::ImportValue": "([^"]+)"', json.dumps(tmpl))
        assert not [i for i in imports if i.startswith(tuple(STORAGE)) or re.search(r"DataLake", i)], (stack, imports)


def test_a_data_lake_that_the_deployment_brings_gets_no_resource_and_the_contract_points_at_it():
    asm = cfn.synth(BYO_LAKE)
    res = asm.resources("PhysicalAiAutoDataLake")
    # the restricted bucket is made unless brought too. MetadataKey: the region's key of the S3 Metadata tables
    assert not [
        lid
        for lid, r in res.items()
        if r["Type"] in ("AWS::S3::Bucket", "AWS::S3::BucketPolicy", "AWS::KMS::Key")
        and not lid.startswith(("Restricted", "MetadataKey"))
    ]
    params = _params(asm, "PhysicalAiAutoDataLake")
    assert params["/pai-auto/datalake/bucket"] == BYO_LAKE["dataLakeBucket"]
    assert params["/pai-auto/datalake/key-arn"] == BYO_LAKE["dataLakeKeyArn"]


@pytest.mark.parametrize(
    "ctx,msg",
    [
        (
            {"dataLakeBucket": "own-data-lake"},
            re.escape("set both [storage] datalake_bucket and [storage] datalake_key_arn"),
        ),
        (
            {**BYO_LAKE, "dataLakeKeyArn": BYO_LAKE["dataLakeKeyArn"].replace(cfn.TEST_REGION, "us-west-2")},
            "the data lake region is",
        ),
    ],
)
def test_a_brought_bucket_needs_its_key_in_its_region(ctx, msg):
    with pytest.raises(RuntimeError, match=msg):
        cfn.synth(ctx)


def test_an_artifacts_bucket_that_the_deployment_brings_is_used_in_the_region_of_its_key():
    own = {
        "artifactsBucket": "own-artifacts",
        "artifactsKeyArn": f"arn:aws:kms:us-west-2:{cfn.TEST_ACCOUNT}:key/22222222-2222-2222-2222-222222222222",
    }
    asm = cfn.synth({**own, "gpuRegions": f"{cfn.TEST_REGION},us-west-2"})
    assert asm.resources("PhysicalAiAutoArtifacts", "AWS::S3::Bucket")  # the primary region makes its own
    assert not asm.resources("PhysicalAiAutoArtifacts-us-west-2", "AWS::S3::Bucket")
    params = _params(asm, "PhysicalAiAutoArtifacts-us-west-2")
    assert params["/pai-auto/artifacts/bucket"] == "own-artifacts"
    assert params["/pai-auto/artifacts/key-arn"] == own["artifactsKeyArn"]


def test_a_restricted_bucket_that_the_deployment_brings_gets_no_policy():
    own = {
        "restrictedBucket": "own-restricted",
        "restrictedKeyArn": f"arn:aws:kms:{cfn.TEST_REGION}:{cfn.TEST_ACCOUNT}:key/33333333-3333-3333-3333-333333333333",
    }
    asm = cfn.synth(own)
    assert not [lid for lid in asm.resources("PhysicalAiAutoDataLake") if lid.startswith("Restricted")]
    params = _params(asm, "PhysicalAiAutoDataLake")
    assert params["/pai-auto/datalake/restricted-bucket"] == "own-restricted"
    assert params["/pai-auto/datalake/restricted-key-arn"] == own["restrictedKeyArn"]


def test_a_teardown_with_keep_data_keeps_the_storage_stacks(tmp_path):
    """Without --keep-data the storage stacks go too (dry run, fake aws)."""
    stacks = (
        "PhysicalAiAutoNetwork PhysicalAiAutoDataLake PhysicalAiAutoIngest PhysicalAiAutoArtifacts PhysicalAiAutoBase"
    )
    aws = f"""case "$1 $2" in
  "sts get-caller-identity") echo {cfn.TEST_ACCOUNT} ;;
  "cloudformation list-stacks") printf '%s\\t' {stacks}; echo ;;
  "batch describe-job-queues") echo '{{"jobQueues": []}}' ;;
  "cloudformation get-template") echo '{{}}' ;;
esac
"""
    env = fake_aws_env(tmp_path, aws)
    for flags, kept in ((["--keep-data"], True), ([], False)):
        r = subprocess.run(
            ["bash", "bin/teardown.sh", *flags], cwd=cfn.REPO_ROOT, env=env, capture_output=True, text=True
        )
        assert r.returncode == 0, r.stderr
        destroyed = {
            s
            for line in r.stdout.splitlines()
            if "npx cdk destroy" in line
            for s in line.split()
            if s.startswith("PhysicalAiAuto")
        }
        assert {"PhysicalAiAutoNetwork", "PhysicalAiAutoIngest", "PhysicalAiAutoBase"} <= destroyed, r.stdout
        assert bool(STORAGE & destroyed) is not kept, r.stdout
        assert (f"infra deploy --region {cfn.TEST_REGION}" in r.stdout) is kept and "--yes" not in r.stdout


# --- the restricted bucket (stacks/layout.py RESTRICTED_READABLE) -----------------------------------------------------
def _policy(asm: cfn.Assembly, prefix: str) -> list[dict]:
    (pol,) = [
        r["Properties"]["PolicyDocument"]["Statement"]
        for r in asm.resources("PhysicalAiAutoDataLake", "AWS::S3::BucketPolicy").values()
        if r["Properties"]["Bucket"]["Ref"].startswith(prefix) and "AccessLogs" not in r["Properties"]["Bucket"]["Ref"]
    ]
    return pol


def test_the_restricted_bucket_denies_every_payload_read(full_asm):
    """The keys that the allow-list lets through: tests/test_layout.py."""
    (bucket,) = [
        r["Properties"]
        for lid, r in full_asm.resources("PhysicalAiAutoDataLake", "AWS::S3::Bucket").items()
        if lid.startswith("Restricted") and "LoggingConfiguration" in r["Properties"]
    ]
    (rule,) = bucket["BucketEncryption"]["ServerSideEncryptionConfiguration"]
    assert rule.get("BucketKeyEnabled") is not True  # every read is a KMS call with the object ARN
    sts = {st.get("Sid"): st for st in _policy(full_asm, "Restricted")}
    deny = sts["DenyPayloadReads"]
    assert deny["Effect"] == "Deny" and deny["Principal"] == {"AWS": "*"}
    assert sorted(deny["Action"]) == [
        "s3:GetObject",
        "s3:GetObjectAttributes",
        "s3:GetObjectVersion",
        "s3:GetObjectVersionAttributes",
        "s3:GetObjectVersionForReplication",
    ]
    # the data lake's denies (raw/, extracted/ camera videos; -c anonymise=true) block the same reads
    lake = {st.get("Sid"): st for st in _policy(full_asm, "DataLake")}
    for sid in ("DenyRawReads", "DenyExtractedVideoReads"):
        assert sorted(lake[sid]["Action"]) == sorted(deny["Action"]), sid
    assert [cfn.render(r).split("}/", 1)[1] for r in deny["NotResource"]] == list(layout.RESTRICTED_READABLE)
    exempt = deny["Condition"]["ArnNotEquals"]["aws:PrincipalArn"]
    arn = f"arn:aws:iam::{cfn.TEST_ACCOUNT}:role/pai-auto-ingest-%s-{cfn.TEST_REGION}"
    # -c anonymise=true: split reads anonymised/, so it is not exempt
    assert exempt == [arn % r for r in storage.RESTRICTED_READERS if r != "split"]
    # every exempt name is a role that a stack makes
    made = {
        r["Properties"]["RoleName"]
        for _, _, r in full_asm.all_resources("AWS::IAM::Role")
        if isinstance(r["Properties"].get("RoleName"), str)
    }
    readers = {*storage.RESTRICTED_READERS, *storage.PRIVATE_READERS}
    assert {storage.fixed_role_name("ingest", r, cfn.TEST_REGION) for r in readers} <= made
    assert sts["DenyPrivateDriveReads"]["Condition"]["ArnNotEquals"]["aws:PrincipalArn"] == [arn % "extract"]
    assert sts["DenyCameraReads"]["Condition"]["ArnNotEquals"]["aws:PrincipalArn"] == [arn % "anonymise"]
    assert cfn.render(sts["DenyCameraReads"]["Resource"]).endswith("/" + layout.RESTRICTED_CAMERAS)


def _concrete(v, bucket_arn: str):
    """A synthesized policy value with the restricted bucket's ARN in place of its GetAtt (the roles are plain ARNs)."""
    if isinstance(v, list):
        return [_concrete(x, bucket_arn) for x in v]
    if isinstance(v, dict) and not (len(v) == 1 and next(iter(v)).startswith(("Fn::", "Ref"))):
        return {k: _concrete(x, bucket_arn) for k, x in v.items()}
    return re.sub(r"\$\{Restricted\w*\.Arn\}", bucket_arn, cfn.render(v))


def test_preflight_looks_for_the_restricted_denies_that_the_stack_writes_and_warns_without_one(full_asm):
    """One source (storage.restricted_statements). The exempt roles of -c rawReaders pass. A missing or widened deny
    warns, with the statement."""
    bucket = "own-restricted"
    sts = _concrete(_policy(full_asm, "Restricted"), f"arn:aws:s3:::{bucket}")

    def check(stmts, gates=storage.READER_GATES):  # full_asm has every gate on
        doc = json.dumps({"Statement": stmts})
        return storage.restricted_check(doc, bucket, cfn.TEST_ACCOUNT, cfn.TEST_REGION, gates)

    assert [(lvl, m.split("read deny ")[1]) for lvl, m in check(sts)] == [
        ("PASS", "DenyPayloadReads"),
        ("PASS", "DenyPrivateDriveReads"),
        ("PASS", "DenyCameraReads"),
    ]
    by_sid = {st.get("Sid"): st for st in sts}
    dpo = f"arn:aws:iam::{cfn.TEST_ACCOUNT}:role/dpo"
    by_sid["DenyPayloadReads"]["Condition"]["ArnNotEquals"]["aws:PrincipalArn"].append(dpo)  # -c rawReaders
    by_sid["DenyPrivateDriveReads"]["Condition"]["ArnNotEquals"]["aws:PrincipalArn"].append(dpo)
    camera = by_sid.pop("DenyCameraReads")
    lines = check(list(by_sid.values()))
    assert [lvl for lvl, _ in lines if lvl != "STEP"] == ["PASS", "WARN", "WARN"]
    assert lines[0][1].endswith("DenyPayloadReads (and 1 other exempt role: [storage] raw_readers)")
    printed = [m for lvl, m in lines[lines.index(next(ln for ln in lines if "DenyCameraReads" in ln[1])) + 1 :]]
    assert storage._norm(json.loads("\n".join(printed))) == storage._norm(camera)  # the statement to add
    # without the gates, the policy exempts ingest names that no stack makes and that are no -c rawReaders: no PASS
    lines = check(_concrete(_policy(full_asm, "Restricted"), f"arn:aws:s3:::{bucket}"), gates=())
    assert [(lvl, m.split("read deny ")[1].split(" ")[0]) for lvl, m in lines if lvl != "STEP"] == [
        ("WARN", "DenyPayloadReads"),
        ("WARN", "DenyPrivateDriveReads"),
    ]


@pytest.mark.parametrize(
    "gates", [(), ("recordings",), ("datasetImport",), ("anonymise",)], ids=lambda g: "+".join(g) or "none"
)
def test_every_exempt_name_of_the_restricted_denies_is_a_role_of_the_same_synth(gates):
    """A free name would let any principal that can create IAM roles read the payloads."""
    from stacks import storage

    asm = cfn.synth({**{g: "true" for g in gates}, **(cfn.ANON_CONTEXT if "anonymise" in gates else {})})
    made = {
        r["Properties"]["RoleName"]
        for _, _, r in asm.all_resources("AWS::IAM::Role")
        if isinstance(r["Properties"].get("RoleName"), str)
    }
    prefix = f"arn:aws:iam::{cfn.TEST_ACCOUNT}:role/"
    statements = _policy(asm, "Restricted")
    exempt = lambda st: [  # noqa: E731
        cfn.render(a) for a in st.get("Condition", {}).get("ArnNotEquals", {}).get("aws:PrincipalArn", [])
    ]
    for st in statements:  # every statement, also those without a Sid
        assert [a for a in exempt(st) if not (a.startswith(prefix) and a[len(prefix) :] in made)] == [], st.get("Sid")
    if not gates:
        sts = {st.get("Sid"): st for st in statements}
        name = lambda r: prefix + storage.fixed_role_name("ingest", r, cfn.TEST_REGION)  # noqa: E731
        assert exempt(sts["DenyPayloadReads"]) == [name("qc"), name("split")]
        assert "Condition" not in sts["DenyPrivateDriveReads"]


def test_the_run_register_is_write_once(default_asm):
    (st,) = [s for s in _policy(default_asm, "DataLake") if s.get("Sid") == "DenyRegisterOverwrite"]
    assert st["Effect"] == "Deny" and st["Action"] == "s3:PutObject"
    assert cfn.render(st["Resource"]).endswith("/catalog/runs/*")
    assert st["Condition"] == {"Null": {"s3:if-none-match": "true"}}


def test_restricted_readers_may_read_a_pinned_object_version(full_asm):
    """The recording readers pin every read to an object version."""
    stmts = [
        s
        for st in full_asm.templates
        if "Restricted" not in st
        for _, _, s in cfn.iter_policy_statements(full_asm.templates[st])
        if s.get("Sid") == "RestrictedRead"
    ]
    assert stmts
    for s in stmts:
        assert cfn.as_list(s["Action"]) == ["s3:GetObject", "s3:GetObjectVersion"]


# --- preflight (bin/preflight.sh, fake aws): brought buckets, no original left in the data lake -----------------------
_BYO_AWS = r"""
import json, os, sys
a = sys.argv[1:]
open(os.environ["FAKE_LOG"], "a").write(" ".join(a) + "\n")
opt = lambda k: a[a.index(k) + 1] if k in a else ""
if a == ["--version"]:
    print("aws-cli/2.15.0 Python/3.11"); sys.exit(0)
if a[:3] == ["configure", "get", "region"]:
    print("us-east-2"); sys.exit(0)
if a[:2] == ["sts", "get-caller-identity"]:
    print("arn:aws:sts::123456789012:assumed-role/Operator/me"); sys.exit(0)
if a[:2] == ["cloudformation", "describe-stacks"] and opt("--stack-name") == "PhysicalAiAutoDataLake":
    q = opt("--query")
    print("CREATE_COMPLETE" if "StackStatus" in q else "own-data-lake" if "DataLakeBucket" in q else "None"); sys.exit(0)
if a[:2] == ["s3api", "list-object-versions"]:   # a copy outside `pai data upload` is in raw/ only
    print(json.dumps("raw/own-drive/front.mp4") if opt("--prefix") == "raw/" else "null"); sys.exit(0)
bucket = opt("--bucket")
if a[:2] == ["s3api", "head-bucket"]:
    sys.exit(0 if bucket != "missing-bucket" else 254)
if a[:2] == ["s3api", "get-bucket-encryption"]:
    print("aws:kms\tarn:aws:kms:us-east-2:123456789012:key/" + ("44444444-4444-4444-4444-444444444444"
                                                               if bucket.startswith("own-") else "other")); sys.exit(0)
if a[:2] == ["kms", "describe-key"]:
    print("Enabled"); sys.exit(0)
if a[:2] == ["s3api", "get-bucket-notification-configuration"]:   # EventBridge on the data lake only
    print("{}" if bucket == "own-data-lake" else "null"); sys.exit(0)
if a[:2] == ["s3api", "get-bucket-policy"]:   # the restricted bucket has no policy
    print("An error occurred (NoSuchBucketPolicy) when calling the GetBucketPolicy operation", file=sys.stderr)
    sys.exit(254)
sys.exit(254)
"""


def test_preflight_checks_a_brought_bucket_with_reads(tmp_path):
    repo = tmp_path / "repo"
    for rel in (
        "bin/preflight.sh",
        "bin/lib/checks.sh",
        "bin/lib/gpu_types.sh",
        "bin/lib/region.sh",
        "stacks/network.py",
        *CONFIG_FILES,
        "stacks/storage.py",
        *CLI_FILES,
    ):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text((cfn.REPO_ROOT / rel).read_text())
    key = f"arn:aws:kms:{cfn.TEST_REGION}:{cfn.TEST_ACCOUNT}:key/44444444-4444-4444-4444-444444444444"
    (repo / "cdk.json").write_text(
        json.dumps(
            {
                "context": {
                    "dataLakeBucket": "own-data-lake",
                    "dataLakeKeyArn": key,
                    "restrictedBucket": "own-restricted",
                    "restrictedKeyArn": key,
                    "anonymise": True,
                    "artifactsBucket": "missing-bucket",
                    "artifactsKeyArn": key.replace("4444", "5555"),
                }
            }
        )
    )
    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    write_exe(bindir, "aws", _BYO_AWS, shebang=f"#!{sys.executable}\n")
    log = tmp_path / "aws.log"
    log.write_text("")
    r = subprocess.run(
        ["bash", str(repo / "bin/preflight.sh")],
        capture_output=True,
        text=True,
        timeout=120,
        env={
            "PATH": f"{bindir}:/usr/bin:/bin:{os.path.dirname(sys.executable)}",
            "HOME": str(tmp_path),
            "REGION": cfn.TEST_REGION,
            "FAKE_LOG": str(log),
        },
    )
    section = r.stdout.split("== Storage that the deployment brings (pai.toml)\n", 1)[1].split("\n== ", 1)[0]
    lines = [ln.strip() for ln in section.splitlines() if ln.startswith("  ") and not ln.startswith("        ")]
    assert lines[:4] == [
        "PASS  datalake: s3://own-data-lake exists in us-east-2 and is reachable",
        "PASS  datalake: s3://own-data-lake is encrypted with its key (SSE-KMS)",
        "PASS  datalake: its KMS key is enabled",
        "PASS  datalake: s3://own-data-lake sends its events to EventBridge (the ingest triggers)",
    ]
    assert lines[-1] == (
        "FAIL  artifacts: s3://missing-bucket does not exist in us-east-2, is not this account's, or "
        "this account cannot reach it (head-bucket)"
    ), lines
    # a brought restricted bucket: no EventBridge fails (no ingest job starts). A missing read deny only warns
    restricted = [ln[:6] + ln[6:].split(",")[0].split(" (")[0] for ln in lines[4:-1]]
    assert restricted == [
        "PASS  restricted: s3://own-restricted exists in us-east-2 and is reachable",
        "PASS  restricted: s3://own-restricted is encrypted with its key",
        "PASS  restricted: its KMS key is enabled",
        "FAIL  restricted: s3://own-restricted does not send its events to EventBridge",
        "WARN  restricted: s3://own-restricted lacks the read deny DenyPayloadReads",
        "WARN  restricted: s3://own-restricted lacks the read deny DenyPrivateDriveReads",
        "WARN  restricted: s3://own-restricted lacks the read deny DenyCameraReads",
    ], restricted
    assert section.count('        "Sid": "Deny') == 3
    calls = [c for c in log.read_text().splitlines() if c.startswith(("s3api", "kms"))]
    assert all(c.split()[1].startswith(("head-", "get-", "describe-", "list-")) for c in calls), calls
    # the data lake has no read deny on raw/, extracted/ or runs/ncore/: a version left there fails, its key not shown
    section = r.stdout.split("== Data lake: no originals outside the restricted bucket\n", 1)[1].split("\n== ", 1)[0]
    lines = [ln.strip() for ln in section.splitlines() if ln.strip()]
    assert [ln[:6] + ln[6:].split(" holds ")[0] for ln in lines] == [
        "FAIL  s3://own-data-lake/raw/",
        "PASS  s3://own-data-lake/extracted/",
        "PASS  s3://own-data-lake/runs/ncore/",
    ]
    assert "own-drive" not in r.stdout and r.returncode == 4


# --- the lifecycle table (stacks/layout.py LIFECYCLE_DEFAULTS) -------------------------------------------------------
def _rules(asm: cfn.Assembly, stack: str, prefix: str) -> list[dict]:
    (bucket,) = [
        r["Properties"]
        for lid, r in asm.resources(stack, "AWS::S3::Bucket").items()
        if lid.startswith(prefix) and "AccessLogs" not in lid
    ]
    return bucket["LifecycleConfiguration"]["Rules"]


def test_the_buckets_get_the_tidy_set_and_the_table_values(default_asm):
    d = {k: v.default for k, v in layout.LIFECYCLE_DEFAULTS.items()}
    for stack, prefix, noncurrent in (
        ("PhysicalAiAutoDataLake", "DataLake", d["datalakeNoncurrentDays"]),
        ("PhysicalAiAutoDataLake", "Restricted", d["restrictedNoncurrentDays"]),
        ("PhysicalAiAutoArtifacts", "Artifacts", d["artifactsNoncurrentDays"]),
    ):
        (tidy,) = [r for r in _rules(default_asm, stack, prefix) if r.get("Id") == "tidy"]
        assert tidy == {
            "Id": "tidy",
            "Status": "Enabled",
            "ExpiredObjectDeleteMarker": True,
            "NoncurrentVersionExpiration": {"NoncurrentDays": noncurrent},
            "AbortIncompleteMultipartUpload": {"DaysAfterInitiation": d["abortMultipartDays"]},
        }, prefix
    art = {r["Id"]: r for r in _rules(default_asm, "PhysicalAiAutoArtifacts", "Artifacts")}
    assert art["data-clips"]["ExpirationInDays"] == d["artifactsClipsDays"]
    assert art["noncurrent-cache"]["NoncurrentVersionExpiration"] == {
        "NoncurrentDays": d["artifactsCacheNoncurrentDays"]
    }
    assert art["noncurrent-checkpoints"]["NoncurrentVersionExpiration"] == {
        "NoncurrentDays": d["artifactsCheckpointNoncurrentDays"]
    }
    assert "ExpirationInDays" not in art["data-runs"] and "ExpirationInDays" not in art["data-models"]  # kept
    # no Intelligent-Tiering on the small, often rewritten prefixes
    for stack, prefix in (("PhysicalAiAutoDataLake", "DataLake"), ("PhysicalAiAutoArtifacts", "Artifacts")):
        tiered = {r.get("Prefix") for r in _rules(default_asm, stack, prefix) if r.get("Transitions")}
        assert not tiered & set(layout.STANDARD_PREFIXES), tiered


def test_raw_retention_reaches_every_unredacted_copy(default_asm):
    """-c rawRetentionDays: an expiry per PII_PREFIXES entry (prefix and tag pai-pii=unredacted) and per restricted
    payload prefix. Without it nothing expires."""
    asm = cfn.synth({"rawRetentionDays": "45"})
    for stack, prefix, bucket in (
        ("PhysicalAiAutoDataLake", "DataLake", "datalake"),
        ("PhysicalAiAutoArtifacts", "Artifacts", "artifacts"),
    ):
        tagged = {r["Prefix"]: r for r in _rules(asm, stack, prefix) if r.get("TagFilters")}
        assert set(tagged) == set(layout.PII_PREFIXES[bucket]), (bucket, set(tagged))
        assert all(
            r["TagFilters"] == [{"Key": "pai-pii", "Value": "unredacted"}] and r["ExpirationInDays"] == 45
            for r in tagged.values()
        )
    restricted = {r.get("Prefix"): r for r in _rules(asm, "PhysicalAiAutoDataLake", "Restricted")}
    assert all(restricted[p]["ExpirationInDays"] == 45 for p in layout.ARCHIVE_PREFIXES)
    assert not [r for r in _rules(default_asm, "PhysicalAiAutoArtifacts", "Artifacts") if r.get("TagFilters")]


def test_archive_tiers_are_on_the_restricted_payloads_only(default_asm):
    tiered = [
        (lid, r["Properties"]["IntelligentTieringConfigurations"])
        for _, lid, r in default_asm.all_resources("AWS::S3::Bucket")
        if r["Properties"].get("IntelligentTieringConfigurations")
    ]
    ((lid, archive),) = tiered
    assert lid.startswith("Restricted")
    assert [c["Prefix"] for c in archive] == list(layout.ARCHIVE_PREFIXES)
    assert all(
        c["Tierings"]
        == [{"AccessTier": "ARCHIVE_ACCESS", "Days": 365}, {"AccessTier": "DEEP_ARCHIVE_ACCESS", "Days": 730}]
        for c in archive
    )
    off = cfn.synth({"dataArchive": "false"})
    assert not [
        r for _, _, r in off.all_resources("AWS::S3::Bucket") if r["Properties"].get("IntelligentTieringConfigurations")
    ]


def test_a_lifecycle_override_outside_its_range_stops_the_synth():
    """Every key's range: tests/test_layout.py."""
    with pytest.raises(RuntimeError, match="artifactsClipsDays"):
        cfn.synth({"artifactsClipsDays": "0"})


def test_the_storage_stacks_write_no_literal_number_of_days():
    """layout.LIFECYCLE_DEFAULTS is the one table that the overrides check."""
    for f in ("stacks/datalake_stack.py", "stacks/artifacts_stack.py", "stacks/buckets.py"):
        text = (cfn.REPO_ROOT / f).read_text()
        assert not re.findall(r"Duration\.days\(\s*[1-9]", text), f
        assert not re.findall(r"days=\s*[1-9]", text), f


# --- S3 Metadata, the inventory and the trigger gate -----------------------------------------------------------------
def test_s3_metadata_tables_use_one_key_per_region():
    asm = cfn.synth({"gpuRegions": f"{cfn.TEST_REGION},us-west-2"})
    keys = {
        s: [lid for lid in asm.resources(s, "AWS::KMS::Key") if lid.startswith("MetadataKey")] for s in asm.templates
    }
    assert [s for s, k in keys.items() if k] == ["PhysicalAiAutoDataLake", "PhysicalAiAutoArtifacts-us-west-2"]
    for stack in ("PhysicalAiAutoDataLake", "PhysicalAiAutoArtifacts", "PhysicalAiAutoArtifacts-us-west-2"):
        for lid, b in asm.resources(stack, "AWS::S3::Bucket").items():
            if "LoggingConfiguration" not in b["Properties"]:
                continue  # an access-log bucket
            mc = b["Properties"]["MetadataConfiguration"]
            assert mc["JournalTableConfiguration"]["RecordExpiration"] == {"Expiration": "ENABLED", "Days": 90}, lid
            enc = mc["JournalTableConfiguration"]["EncryptionConfiguration"]
            assert (
                enc["SseAlgorithm"] == "aws:kms"
                and mc["InventoryTableConfiguration"]["ConfigurationState"] == "ENABLED"
            )
            assert mc["InventoryTableConfiguration"]["EncryptionConfiguration"] == enc
    # the home region's artifacts bucket takes the data lake's key from the contract
    home = asm.templates["PhysicalAiAutoArtifacts"]["Parameters"]
    assert "/pai-auto/datalake/metadata-key-arn" in {p.get("Default") for p in home.values()}
    assert "PhysicalAiAutoDataLake" in asm.manifest["artifacts"]["PhysicalAiAutoArtifacts"]["dependencies"]
    (key,) = [
        k
        for lid, k in asm.resources("PhysicalAiAutoDataLake", "AWS::KMS::Key").items()
        if lid.startswith("MetadataKey")
    ]
    stmt = next(s for s in key["Properties"]["KeyPolicy"]["Statement"] if s.get("Sid") == "S3MetadataTables")
    assert sorted(stmt["Principal"]["Service"]) == ["maintenance.s3tables.amazonaws.com", "metadata.s3.amazonaws.com"]
    off = cfn.synth({"s3Metadata": "false"})
    assert not [r for _, _, r in off.all_resources("AWS::S3::Bucket") if "MetadataConfiguration" in r["Properties"]]


def test_the_restricted_bucket_has_a_weekly_inventory(default_asm):
    (bucket,) = [
        r["Properties"]
        for lid, r in default_asm.resources("PhysicalAiAutoDataLake", "AWS::S3::Bucket").items()
        if lid.startswith("Restricted") and "LoggingConfiguration" in r["Properties"]
    ]
    (inv,) = bucket["InventoryConfigurations"]
    assert inv["ScheduleFrequency"] == "Weekly" and inv["Destination"]["Format"] == "Parquet"
    assert inv["Destination"]["Prefix"] == "inventory" and "IntelligentTieringAccessTier" in inv["OptionalFields"]


def test_ingest_triggers_false_deploys_the_rules_disabled():
    asm = cfn.synth({"ingestTriggers": "false", "search": "true", "searchTags": "true"})
    for stack in ("PhysicalAiAutoIngest", "PhysicalAiAutoSearch"):
        rules = [
            r["Properties"]
            for r in asm.resources(stack, "AWS::Events::Rule").values()
            if r["Properties"].get("EventPattern", {}).get("source") == ["aws.s3"]
            and r["Properties"].get("Name") != "pai-auto-restore-completed"  # log-only, not a trigger
        ]
        assert rules and all(r["State"] == "DISABLED" for r in rules), stack
    on = cfn.synth({"search": "true", "searchTags": "true"})
    assert all(
        r["Properties"].get("State", "ENABLED") == "ENABLED"
        for s in ("PhysicalAiAutoIngest", "PhysicalAiAutoSearch")
        for r in on.resources(s, "AWS::Events::Rule").values()
    )
