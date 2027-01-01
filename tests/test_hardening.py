"""Hardening checks on the cfn.ALL_FLAGS synth, and the runner and launcher rules that keep secrets out of logs and
hosts off public IPs."""

from __future__ import annotations

import json
import re
import sys

import pytest

import cfn
from helpers import code_only, run_bash, tracked_files, write_exe

# Launch templates without an InstanceInitiatedShutdownBehavior: Batch manages its own hosts.
SHUTDOWN_EXEMPT = {
    ("PhysicalAiAutoGpuBatch", "GpuBatchLt"),
    ("PhysicalAiAutoGpuBatch", "GpuBatchPrefetchLt"),
    ("PhysicalAiAutoIngest", "CaptionLt"),
    ("PhysicalAiAutoIngest", "AnonymiseLt"),
    ("PhysicalAiAutoSearch", "EmbedHostLt"),
}
# IMDS hop limit 2 only where containers on the host need the instance role
HOP_LIMIT_2 = {
    ("PhysicalAiAutoNuRec", "NuRecLt"),
    ("PhysicalAiAutoAlpamayo", "AlpamayoLt"),
    ("PhysicalAiAutoAlpaSim", "AlpaSimLt"),
    ("PhysicalAiAutoDesktop", "DesktopLt"),
    ("PhysicalAiAutoGpuBatch", "GpuBatchLt"),
    ("PhysicalAiAutoGpuBatch", "GpuBatchPrefetchLt"),
}


def _lts(asm):
    for stack, lid, r in asm.all_resources("AWS::EC2::LaunchTemplate"):
        yield stack, lid, r["Properties"]["LaunchTemplateData"]


def test_launch_template_count_is_pinned(full_asm):
    names = {(s, cfn.base_id(l)) for s, l, _ in _lts(full_asm)}
    assert len(names) == 20, f"launch templates changed; review the hardening exemptions: {sorted(names)}"


def test_launch_templates_imdsv2_encrypted_no_public_ip(full_asm, stack=None):
    """test_network_attach.py runs it per stack in attach mode."""
    for s, lid, d in _lts(full_asm):
        if stack and s != stack:
            continue
        key = (s, cfn.base_id(lid))
        md = d.get("MetadataOptions") or {}
        assert md.get("HttpTokens") == "required", f"{key}: IMDSv2 not required"
        hop = md.get("HttpPutResponseHopLimit", 1)
        assert hop == (2 if key in HOP_LIMIT_2 else 1), f"{key}: hop limit {hop}"
        bdms = d.get("BlockDeviceMappings") or []
        assert bdms, f"{key}: no explicit root volume (encryption would depend on the account default)"
        for b in bdms:
            assert b.get("Ebs", {}).get("Encrypted") is True, f"{key}: unencrypted EBS {b}"
            if s.split("-", 1)[0] not in cfn.LAKE_STACKS or s == "PhysicalAiAutoSearch":
                assert b["Ebs"].get("VolumeType") == "gp3", f"{key}: {b}"
        for ni in d.get("NetworkInterfaces") or []:
            assert not ni.get("AssociatePublicIpAddress"), f"{key}: public IP"
        if key not in SHUTDOWN_EXEMPT:
            assert d.get("InstanceInitiatedShutdownBehavior") == "terminate", (
                f"{key}: the shutdown -h billing guard must terminate, not stop (stopped hosts keep EBS billing)"
            )


def test_no_public_ip_anywhere(full_asm):
    for stack, tmpl in full_asm.templates.items():
        text = json.dumps(tmpl)
        assert '"AssociatePublicIpAddress": true' not in text, stack
        # Elastic IPs only for the NAT gateways
        nat_eips = {
            cfn.render(r["Properties"]["AllocationId"])
            for r in tmpl["Resources"].values()
            if r["Type"] == "AWS::EC2::NatGateway"
        }
        for lid, r in tmpl["Resources"].items():
            if r["Type"] == "AWS::EC2::EIP":
                assert "${%s.AllocationId}" % lid in nat_eips, f"{stack}/{lid}: Elastic IP not used by a NAT gateway"
        for lid, r in tmpl["Resources"].items():
            if r["Type"] == "AWS::EC2::Instance":
                pytest.fail(f"{stack}/{lid}: standalone EC2 instance (instances come from launch templates)")


def test_fargate_jobs_get_no_public_ip(full_asm):
    """A Fargate task's public IP follows the job's AssignPublicIp, not the subnet (ADR-001)."""
    jobs = [
        (s, lid, r["Properties"])
        for s, lid, r in full_asm.all_resources("AWS::Batch::JobDefinition")
        if "FARGATE" in (r["Properties"].get("PlatformCapabilities") or [])
    ]
    assert jobs
    for s, lid, p in jobs:
        assert p["ContainerProperties"]["NetworkConfiguration"]["AssignPublicIp"] == "DISABLED", f"{s}/{lid}"


def test_project_tags_on_launched_instances(full_asm):
    """The Project tag drives the billing and IAM conditions."""
    for stack, lid, d in _lts(full_asm):
        want = cfn.project_tag(stack)
        specs = {
            ts["ResourceType"]: {t["Key"]: t["Value"] for t in ts["Tags"]} for ts in d.get("TagSpecifications") or []
        }
        for rtype in ("instance", "volume"):
            assert specs.get(rtype, {}).get("Project") == want, f"{stack}/{lid}: {rtype} tags {specs.get(rtype)}"


def _sg_ingress(asm):
    """(stack, group logical id, rule) for inline and standalone ingress rules."""
    for stack, lid, r in asm.all_resources("AWS::EC2::SecurityGroup"):
        for rule in r["Properties"].get("SecurityGroupIngress") or []:
            yield stack, lid, rule
    for stack, _lid, r in asm.all_resources("AWS::EC2::SecurityGroupIngress"):
        yield stack, cfn.render(r["Properties"]["GroupId"]), r["Properties"]


def test_no_ingress_from_the_internet(full_asm):
    for stack, gid, rule in _sg_ingress(full_asm):
        assert rule.get("CidrIp") not in ("0.0.0.0/0",) and rule.get("CidrIpv6") not in ("::/0",), (
            f"{stack}/{gid}: ingress from the internet {rule}"
        )


def test_gpu_security_group_has_no_ingress_and_limited_egress(full_asm):
    base = full_asm.templates["PhysicalAiAutoBase"]["Resources"]
    sg_id = next(l for l, r in base.items() if r["Type"] == "AWS::EC2::SecurityGroup" and l.startswith("GpuSg"))
    sg = base[sg_id]["Properties"]
    assert not sg.get("SecurityGroupIngress"), sg.get("SecurityGroupIngress")
    for stack, gid, rule in _sg_ingress(full_asm):
        assert sg_id not in gid, f"{stack}: ingress rule on the GPU security group: {rule}"
    egress = {(e.get("CidrIp"), e["IpProtocol"], e.get("FromPort"), e.get("ToPort")) for e in sg["SecurityGroupEgress"]}
    assert egress == {("0.0.0.0/0", "tcp", 443, 443), ("0.0.0.0/0", "tcp", 80, 80)}, egress
    extra = [r["Properties"] for l, r in base.items() if r["Type"] == "AWS::EC2::SecurityGroupEgress"]
    for e in extra:  # only NFS to the S3 Files mount targets
        assert (e["FromPort"], e["ToPort"]) == (2049, 2049) and "CacheMountTargetSg" in cfn.render(
            e["DestinationSecurityGroupId"]
        ), e


def test_cache_mount_targets_accept_nfs_from_gpu_sg_only(full_asm):
    ingress = [r for s, g, r in _sg_ingress(full_asm) if "CacheMountTargetSg" in g]
    assert ingress and all(
        (r["FromPort"], r["ToPort"]) == (2049, 2049) and "GpuSg" in cfn.render(r.get("SourceSecurityGroupId"))
        for r in ingress
    ), ingress


def test_neptune_takes_8182_from_the_lineage_runner_and_sends_443_only(full_asm):
    """The bulk loader reads S3 over 443."""
    res = full_asm.templates["PhysicalAiAutoLineage"]["Resources"]
    sg_id = next(l for l, r in res.items() if r["Type"] == "AWS::EC2::SecurityGroup" and l.startswith("NeptuneSg"))
    rules = res[sg_id]["Properties"]["SecurityGroupEgress"]
    egress = {(e.get("CidrIp"), e["IpProtocol"], e.get("FromPort"), e.get("ToPort")) for e in rules}
    assert egress == {("0.0.0.0/0", "tcp", 443, 443)}, egress
    ingress = [r for s, g, r in _sg_ingress(full_asm) if s == "PhysicalAiAutoLineage" and sg_id in g]
    assert ingress and all(
        (r["FromPort"], r["ToPort"]) == (8182, 8182) and "RunnerSg" in cfn.render(r.get("SourceSecurityGroupId"))
        for r in ingress
    ), ingress


def test_buckets(full_asm):
    """Retain and the lifecycle rules: test_storage.py."""
    buckets = list(full_asm.all_resources("AWS::S3::Bucket"))
    assert buckets
    for stack, lid, b in buckets:
        p = b["Properties"]
        assert p["PublicAccessBlockConfiguration"] == {
            "BlockPublicAcls": True,
            "BlockPublicPolicy": True,
            "IgnorePublicAcls": True,
            "RestrictPublicBuckets": True,
        }, lid
        assert p["OwnershipControls"]["Rules"][0]["ObjectOwnership"] == "BucketOwnerEnforced", lid
        assert "AccessControl" not in p, lid
        (pol,) = [
            v["Properties"]["PolicyDocument"]["Statement"]
            for v in full_asm.resources(stack, "AWS::S3::BucketPolicy").values()
            if v["Properties"]["Bucket"] == {"Ref": lid}
        ]
        tls = [
            st
            for st in pol
            if st["Effect"] == "Deny" and st.get("Condition", {}).get("Bool", {}).get("aws:SecureTransport") == "false"
        ]
        assert tls, f"{lid}: no TLS-only deny statement"
        if "AccessLogs" in lid:
            assert p["LifecycleConfiguration"]["Rules"] == [{"ExpirationInDays": 90, "Status": "Enabled"}], lid
            allow = [st for st in pol if st["Effect"] == "Allow"]
            assert allow, lid
            for st in allow:
                assert st["Principal"] == {"Service": "logging.s3.amazonaws.com"}, st
                cond = json.dumps(st.get("Condition"))
                assert "aws:SourceArn" in cond and "aws:SourceAccount" in cond, st
            continue
        assert p["VersioningConfiguration"]["Status"] == "Enabled", lid
        # SSE-C lets a writer overwrite with a key that only it holds
        ssec = [
            st
            for st in pol
            if st["Effect"] == "Deny"
            and st.get("Principal") == {"AWS": "*"}
            and st.get("Action") == "s3:PutObject"
            and st.get("Condition") == {"Null": {"s3:x-amz-server-side-encryption-customer-algorithm": "false"}}
        ]
        assert ssec and cfn.render(ssec[0]["Resource"]).endswith("/*"), f"{lid}: no SSE-C deny"
        sse = p["BucketEncryption"]["ServerSideEncryptionConfiguration"][0]["ServerSideEncryptionByDefault"]
        assert sse["SSEAlgorithm"] == "aws:kms" and "Key" in cfn.render(sse["KMSMasterKeyID"]), lid
        logs = ("Restricted" if lid.startswith("Restricted") else "") + "AccessLogs"
        assert cfn.render(p["LoggingConfiguration"]["DestinationBucketName"]).startswith("${" + logs), lid


# A destroy deletes the data of these keys too, so a retained key would bill and protect nothing. SecretsKey and
# LakeSecretsKey keep 30 days, the recovery window of their secrets.
DESTROYABLE_KEYS = {
    ("PhysicalAiAutoOps", "AlertsKey"),
    ("PhysicalAiAutoSearch", "VectorKey"),
    ("PhysicalAiAutoBase", "SecretsKey"),
    ("PhysicalAiAutoLakeCacheFill", "LakeSecretsKey"),
}


def test_kms_keys_rotate_and_are_retained(full_asm):
    keys = list(full_asm.all_resources("AWS::KMS::Key"))
    assert keys
    for stack, lid, k in keys:
        assert k["Properties"].get("EnableKeyRotation") is True, f"{stack}/{lid}"
        if any(stack == s and lid.startswith(p) for s, p in DESTROYABLE_KEYS):
            assert k["Properties"].get("PendingWindowInDays", 30) >= 7, f"{stack}/{lid}"
            continue
        assert k.get("DeletionPolicy") == "Retain", f"{stack}/{lid}"


def _secret_reads(asm) -> dict:
    """(stack, policy) -> (secrets it reads, its kms:Decrypt statements through Secrets Manager)."""
    got: dict = {}
    for stack, t in asm.templates.items():
        for lid, _res, st in cfn.iter_policy_statements(t):
            reads, keys = got.setdefault((stack, lid), (set(), []))
            if "secretsmanager:GetSecretValue" in cfn.as_list(st["Action"]):
                reads.update(cfn.render(r) for r in cfn.as_list(st["Resource"]))
            if "secretsmanager" in json.dumps(st.get("Condition")) and "kms:Decrypt" in cfn.as_list(st["Action"]):
                keys.append(st)
    return got


def test_secrets_use_the_secrets_key_and_each_reader_decrypts_only_its_own(full_asm):
    """A reader decrypts through key/* of its region (no stack imports SecretsKey) or its own stack's key."""
    secrets = list(full_asm.all_resources("AWS::SecretsManager::Secret"))
    assert {cfn.base_id(lid) for _, lid, _ in secrets} == {
        "NgcApiKey",
        "HfToken",
        "LakeHfToken",
    }
    assert all(r["Properties"].get("KmsKeyId") for _, _, r in secrets)
    (lake_secret,) = [r for s, lid, r in secrets if s == "PhysicalAiAutoLakeCacheFill"]
    lake_key = lake_secret["Properties"]["KmsKeyId"]["Fn::GetAtt"][0]
    assert cfn.base_id(lake_key) == "LakeSecretsKey"
    assert full_asm.resources("PhysicalAiAutoLakeCacheFill")[lake_key]["Type"] == "AWS::KMS::Key"
    readers = 0
    for (stack, lid), (reads, keys) in _secret_reads(full_asm).items():
        if not reads:
            assert not keys, f"{stack}/{lid}"
            continue
        readers += 1
        own = [f"${{{lake_key}.Arn}}"] if stack == "PhysicalAiAutoLakeCacheFill" else None
        want = own or [f"arn:aws:kms:{cfn.TEST_REGION}:{cfn.TEST_ACCOUNT}:key/*"]
        assert [cfn.render(k["Resource"]) for k in keys] == want, f"{stack}/{lid}"
        cond = keys[0]["Condition"]["StringEquals"]
        assert cond["kms:ViaService"] == f"secretsmanager.{cfn.TEST_REGION}.amazonaws.com", f"{stack}/{lid}"
        assert {cfn.render(a) for a in cfn.as_list(cond["kms:EncryptionContext:SecretARN"])} == reads, f"{stack}/{lid}"
    assert readers >= 11
    # -c secretsKey=false: aws/secretsmanager, no key, no kms grant. A switch changes the key of an existing secret
    off = cfn.synth({"secretsKey": "false"})
    assert not off.resources("PhysicalAiAutoBase", "AWS::KMS::Key")
    assert not off.resources("PhysicalAiAutoLakeCacheFill", "AWS::KMS::Key")
    off_secrets = list(off.all_resources("AWS::SecretsManager::Secret"))
    assert len(off_secrets) == 3  # NgcApiKey, HfToken, LakeHfToken
    assert all(r["Properties"].get("KmsKeyId") == "alias/aws/secretsmanager" for _, _, r in off_secrets)
    assert not any(keys for _, keys in _secret_reads(off).values())


def test_ops_log_groups_use_the_ops_key(full_asm):
    """The AlertsKey policy allows the logs service."""
    groups = full_asm.resources("PhysicalAiAutoOps", "AWS::Logs::LogGroup")
    assert {cfn.base_id(lid) for lid in groups} >= {"BatchEvents", "CollectorLogs", "DeployLogs"}
    for lid, g in groups.items():
        assert cfn.base_id(g["Properties"].get("KmsKeyId", {}).get("Fn::GetAtt", [""])[0]) == "AlertsKey", lid


def test_every_vpc_has_flow_logs(full_asm):
    for stack, lid, _ in full_asm.all_resources("AWS::EC2::VPC"):
        flows = [
            r
            for r in full_asm.resources(stack, "AWS::EC2::FlowLog").values()
            if r["Properties"]["ResourceId"] == {"Ref": lid}
        ]
        assert flows, f"{stack}/{lid}: no flow log"


def test_batch_compute_environments_private_and_scale_to_zero(full_asm):
    """The GPU queue also takes Spot before on-demand."""
    ces = list(full_asm.all_resources("AWS::Batch::ComputeEnvironment"))
    assert ces
    for stack, lid, ce in ces:
        cr = ce["Properties"]["ComputeResources"]
        assert cr.get("MinvCpus", 0) == 0, f"{stack}/{lid}"  # Fargate has no MinvCpus
        for sn in cr["Subnets"]:
            assert "paiautonetworkprivatesubnetids" in cfn.render(sn), f"{stack}/{lid}: not a private subnet"
    (queue,) = [
        q
        for q in full_asm.resources("PhysicalAiAutoGpuBatch", "AWS::Batch::JobQueue").values()
        if q["Properties"].get("JobQueueName") == "pai-auto-gpu"
    ]
    order = sorted(queue["Properties"]["ComputeEnvironmentOrder"], key=lambda o: o["Order"])
    assert "CeSpot" in cfn.render(order[0]["ComputeEnvironment"]), order


def test_batch_jobs_have_timeouts_and_docker_socket_only_on_gpu_jobs(full_asm):
    """The job timeout is a billing guard."""
    for stack, lid, jd in full_asm.all_resources("AWS::Batch::JobDefinition"):
        assert jd["Properties"].get("Timeout", {}).get("AttemptDurationSeconds"), f"{stack}/{lid}: no timeout"
        vols = json.dumps(jd["Properties"].get("ContainerProperties", {}).get("Volumes") or [])
        if "docker.sock" in vols:
            assert stack == "PhysicalAiAutoGpuBatch", f"{stack}/{lid}: mounts the docker socket"


def test_secrets_are_not_in_templates(full_asm):
    """Secrets are set after deploy."""
    for stack, lid, r in full_asm.all_resources("AWS::SecretsManager::Secret"):
        assert "SecretString" not in r["Properties"], f"{stack}/{lid}"
    for stack, lid, r in full_asm.all_resources("AWS::SSM::Parameter"):
        assert r["Properties"]["Type"] == "String", f"{stack}/{lid}"
        name = r["Properties"].get("Name", "")
        if re.search(r"token|password|secret|key", name, re.I):
            # the contract publishes only ARNs: an "-arn" name with a Ref or GetAtt value
            v = r["Properties"]["Value"]
            assert name.endswith("-arn") and isinstance(v, dict) and set(v) <= {"Ref", "Fn::GetAtt"} and len(v) == 1, (
                f"{stack}/{lid}: {v}"
            )
    for stack, tmpl in full_asm.templates.items():
        text = json.dumps(tmpl)
        for pat in (r"hf_[A-Za-z0-9]{30,}", r"nvapi-[A-Za-z0-9_-]{20,}", r"AKIA[0-9A-Z]{16}"):
            assert not re.search(pat, text), f"{stack}: {pat}"


# A secret read: SSM SecureString / Secrets Manager values, or the hand-set HF / NGC / Docker Hub names.
_SECRET_READ = re.compile(
    r"--with-decryption|get-secret-value|hf_token_export|/hf-token|/ngc-api-key|/docker-pat|SECRET_ARN"
)
_XTRACE = re.compile(r"\bbash\s+-[a-wyz]*x|\bset\s+-[a-wyz]*x|\bset\s+-o\s+xtrace|\bBASH_XTRACEFD\b")


def _user_data(d) -> str:
    ud = d.get("UserData")
    return cfn.render(ud["Fn::Base64"]) if isinstance(ud, dict) and "Fn::Base64" in ud else cfn.render(ud or "")


def test_no_xtrace_where_secrets_are_read(full_asm):
    """Bash -x prints expanded assignments, so the HF token would land in the runner log, which goes to S3."""
    traced = []
    for stack, lid, d in _lts(full_asm):
        ud = _user_data(d)
        assert not re.search(r"\bbash\s+-[a-wyz]*x", ud), f"{stack}/{lid}: a runner under bash -x"
        if _XTRACE.search(ud):
            traced.append((stack, cfn.base_id(lid)))
            assert not _SECRET_READ.search(ud), f"{stack}/{lid}: set -x in user data that reads a secret"
    assert traced == [("PhysicalAiAutoLineage", "RunnerLt")], traced  # the one traced user data (no secrets)
    scripts = [p for p in tracked_files() if p.endswith(".sh") or p.startswith(("scripts/desktop/bin/", "bin/"))]
    readers = []
    for path in scripts:
        text = code_only((cfn.REPO_ROOT / path).read_text(errors="ignore"))
        if _SECRET_READ.search(text):
            readers.append(path)
            assert not _XTRACE.search(text), f"{path}: reads a secret and turns on bash tracing"
    assert {"scripts/run_transfer.sh", "scripts/hf_token.sh", "bin/run-gpu.sh"} <= set(readers), readers


# A name that ends in _PATH, _FILE, _DIR or _ARN points at a secret and holds none.
_SECRET_NAME = re.compile(r"(?:^|_)(?:TOKEN|KEY|SECRET|PASSWORD|PASSWD|CREDENTIALS?)(?:_|$)")
_SECRET_REF = re.compile(r"_(?:PATH|FILE|DIR|ARN)$")
_DOCKER_RUN = re.compile(r"\bdocker\s+(?:container\s+)?(?:run|create)\b")
# The flag may be quoted ("-e" in an array), and its word may be a variable that holds NAME or NAME=value.
_ENV_FLAG = re.compile(r"""(?:^|\s)["']?(?:-e|--env)["']?(?:[ \t]+|=)["']?(\$\{?)?([A-Za-z_]\w*)(=\S*)?""")


def _secrets_in_docker_env(text: str) -> list[str]:
    """The -e / --env flags that give a container a secret, by name or through a variable, and every --env-file."""
    code = code_only(text)
    if not _DOCKER_RUN.search(code):
        return []
    held = set(re.findall(r"\b([A-Za-z_]\w*)=\$\(aws secretsmanager get-secret-value\b", code))

    def secret(name: str) -> bool:
        return name in held or bool(_SECRET_NAME.search(name) and not _SECRET_REF.search(name))

    hits = [m.group(0).strip() for m in re.finditer(r"(?:^|\s)--env-file\b\S*", code)]
    for m in _ENV_FLAG.finditer(code):
        values = re.findall(r"\$\{?([A-Za-z_]\w*)", m.group(3) or "")
        if secret(m.group(2)) or any(secret(v) for v in values):
            hits.append(m.group(0).strip())
    return hits


def test_no_secret_in_a_docker_run_environment():
    """`docker inspect` shows each -e / --env value and --env-file to anyone with docker access on the host."""
    held = "NGC=$(aws secretsmanager get-secret-value --secret-id a --query SecretString --output text)\n"
    for sample in (
        "sudo docker run --rm -e NGC_API_KEY img",
        "docker run --env=HF_TOKEN img",
        'DOCKER=(sudo docker run --rm\n  -e "HUGGING_FACE_HUB_TOKEN=$HF_TOKEN" img)',
        held + 'docker run -e X="$NGC" img',
        held + "docker run --env=Y=${NGC} img",
        "docker run --env-file /run/x.env img",
        'D=(docker run "-e" "HF_TOKEN" img)',
        held + 'docker run -e "$NGC" img',
    ):
        assert _secrets_in_docker_env(sample), sample
    for sample in (
        "docker run -e HF_HOME=/hf -e TOKENIZERS_PARALLELISM=false -e HF_TOKEN_PATH=/run/s/hf -e SECRET_ARN=a img",
        held + 'printf \'%s\' "$NGC" | sudo docker login nvcr.io --password-stdin\n[ -e "$f" ] && docker run img',
    ):
        assert not _secrets_in_docker_env(sample), sample
    found, scanned = {}, set()
    for path in tracked_files():
        if path.startswith(("scripts/", "bin/", "containers/")) and (
            path.endswith(".sh") or path.startswith("scripts/desktop/bin/")
        ):
            text = (cfn.REPO_ROOT / path).read_text(errors="ignore")
            if _DOCKER_RUN.search(code_only(text)):
                scanned.add(path)
            if hits := _secrets_in_docker_env(text):
                found[path] = hits
    assert {"scripts/run_nurec.sh", "scripts/run_nurec_render.sh", "scripts/run_curate.sh"} <= scanned, sorted(scanned)
    assert not found, found


def test_no_stage_takes_an_hf_token_or_endpoint_from_its_caller():
    """Else a StartExecution caller could send the token to another host."""
    from stacks.sfn_runner import stages

    allow = [k for st in stages.STAGES.values() for k in st["env"]]
    allow += [k for table in (stages.BATCH_ENV, stages.HYPERPOD_ENV) for keys in table.values() for k in keys]
    assert allow and not [k for k in allow if re.match(r"HF_TOKEN|HUGGING_FACE|HF_ENDPOINT$", k)]


def test_transfer_syncs_its_environment_from_the_lock_without_the_hf_token():
    """uv sync runs the build backends of a git dependency and sdists. --locked: a stale lock stops the run."""
    code = code_only((cfn.REPO_ROOT / "scripts/run_transfer.sh").read_text())
    (sync,) = [line for line in code.splitlines() if re.search(r"\btimeout \S+ uv sync\b", line)]
    assert sync.startswith("env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN "), f"it gets the HF token: {sync}"
    assert "--locked" in sync.split(), "uv sync resolves again instead of installing uv.lock"


@pytest.mark.parametrize("imds_rc", [0, 3])
def test_the_harvest_container_runs_off_imds_without_the_hf_token_from_one_index(tmp_path, imds_rc):
    """It runs C-RADIO's remote code, so its Docker network rejects IMDS. A probe that reaches IMDS exits 1, not
    the "no objects" 3."""
    text = (cfn.REPO_ROOT / "scripts/run_nurec.sh").read_text()
    func = re.search(r"^harvest_assets\(\) \{.*?^\}", text, re.S | re.M).group(0)
    token = "hf_" + "t" * 30
    stub, calls, h = tmp_path / "stub", tmp_path / "calls.log", tmp_path / "work/harvest"
    stub.mkdir()
    calls.write_text("")
    write_exe(stub, "sudo", 'exec "$@"\n')
    write_exe(stub, "timeout", 'shift; exec "$@"\n')
    write_exe(stub, "git", '[ "$1" = clone ] && mkdir -p "$4/.git"; exit 0\n')
    write_exe(stub, "iptables", 'echo "iptables $*" >> "$CALLS"\n')
    write_exe(
        stub,
        "docker",
        'echo "docker $*" | tr "\\n" " " >> "$CALLS"; echo >> "$CALLS"\ncase "$*" in\n'
        '  "network inspect -f"*) echo 0123456789abcdef ;;\n'
        '  "network inspect"*) exit 1 ;;\n'
        '  *169.254.169.254*) exit "$IMDS_RC" ;;\n'
        '  *run_in_container.sh*) mkdir -p "$H/assets" && touch "$H/assets/metadata.yaml" "$H/assets/a.ply" ;;\n'
        "esac\nexit 0\n",
    )
    r = run_bash(
        func + "\nharvest_assets\n",
        capture_output=True,
        text=True,
        timeout=60,
        env={
            "PATH": f"{stub}:/usr/bin:/bin",
            "CALLS": str(calls),
            "IMDS_RC": str(imds_rc),
            "WORK": str(tmp_path / "work"),
            "H": str(h),
            "DS": str(tmp_path / "ds"),
            "AH_IMAGE": "pytorch/pytorch:x@sha256:" + "0" * 64,
            "AH_REF": "a" * 40,
            "HARVEST_TIMEOUT": "150m",
            "MANIFEST": "m.json",
            "HF_TOKEN": token,
            "HUGGING_FACE_HUB_TOKEN": token,
        },
    )
    log = calls.read_text().splitlines()
    rule = "iptables -I DOCKER-USER -i br-0123456789ab -d 169.254.169.254 -j REJECT"
    probe = next(i for i, x in enumerate(log) if x.startswith("docker run") and "169.254.169.254" in x)
    assert rule in log and log.index(rule) < probe and "--network pai-harvest" in log[probe], log
    harvest = [x for x in log if "--name nurec-harvest" in x]
    if imds_rc:
        assert r.returncode == 1 and "still reaches the instance metadata service" in r.stdout and not harvest, log
        return
    assert r.returncode == 0, r.stdout + r.stderr
    assert len(harvest) == 1 and "--network pai-harvest" in harvest[0] and log.index(harvest[0]) > probe, log
    assert not re.search(rf"HF_TOKEN|HUGGING_FACE|{token}", harvest[0]), "the harvest container gets the HF token"
    script = (h / "run_in_container.sh").read_text()
    pips = [x for x in script.replace("\\\n", " ").splitlines() if "pip install" in x]
    assert len(pips) == 3 and all("--index-url https://pypi.org/simple" in x and "extra-index" not in x for x in pips)
    # Ubuntu's Python: else pip refuses the install (PEP 668).
    brk = re.search(r"^export .*\bPIP_BREAK_SYSTEM_PACKAGES=1\b", script, re.M)
    assert brk and brk.start() < re.search(r"^pip install", script, re.M).start(), "pip refuses the image's Python"


def test_harvest_uploads_refuse_and_never_follow_links(tmp_path):
    """The harvester container writes $H as root."""
    text = code_only((cfn.REPO_ROOT / "scripts/run_nurec.sh").read_text())
    syncs = [x for x in text.replace("\\\n", " ").splitlines() if re.search(r"aws s3 sync \S*\$H/", x)]
    assert syncs and all("--no-follow-symlinks" in x for x in syncs), syncs
    for d in ("assets", "repackaged"):
        check, sync = (re.search(rf"{cmd} \S*\$H/{d}\b", text) for cmd in ("harvest_no_links", "aws s3 sync"))
        assert check and sync and check.start() < sync.start(), f"{d}: uploaded without the link check first"
    func = re.search(r"^harvest_no_links\(\) \{.*\}$", text, re.M).group(0)
    stub, tree, real = tmp_path / "stub", tmp_path / "h", tmp_path / "real"
    for p in (stub, tree / "assets/sub", real):
        p.mkdir(parents=True)
    write_exe(stub, "sudo", 'exec "$@"\n')
    (tree / "assets/sub/a.ply").write_text("")

    def rc(path):
        script = func + '\nharvest_no_links "$1"\n'
        return run_bash(script, path, capture_output=True, env={"PATH": f"{stub}:/usr/bin:/bin"}, timeout=30).returncode

    assert rc(tree / "assets") == 0
    (tree / "repackaged").symlink_to(real, target_is_directory=True)
    assert rc(tree / "repackaged") == 1
    (tree / "assets/sub/config.json").symlink_to("/etc/hostname")
    assert rc(tree / "assets") == 1


def test_uploads_of_container_written_folders_do_not_follow_links():
    """A planted link would copy a host file to S3."""
    for path in ("scripts/run_curate.sh", "scripts/run_nurec_render.sh"):
        text = code_only((cfn.REPO_ROOT / path).read_text()).replace("\\\n", " ")
        ups = [l for l in text.splitlines() if re.search(r'aws s3 sync "(?!s3://)', l)]
        assert ups and all("--no-follow-symlinks" in l for l in ups), (path, ups)


def test_run_gpu_prints_run_written_text_only_through_mask_lines(tmp_path):
    """remote_text drops escapes and C1 controls (U+009B is a CSI), masks tokens and goes on after bad UTF-8."""
    text = code_only((cfn.REPO_ROOT / "bin/run-gpu.sh").read_text())
    assert "tr -d '\\000-\\010\\013-\\037\\177'" not in text, "a control-character filter instead of remote_text"
    # the followed log ("$tmp") and the keys and files under $RUN_PREFIX
    lines = text.replace("\\\n", " ").splitlines()
    shown = [x for x in lines if re.search(r'tail -c .*"\$tmp"|aws s3 \S+ \S*RUN_PREFIX', x)]
    bare = [x.strip() for x in shown if "| remote_text" not in x]
    assert shown and not bare, f"printed without remote_text: {bare}"
    func = re.search(r"^remote_text\(\) \{.*\}$", text, re.M).group(0)
    token = "hf_" + "a" * 30
    data = f"\x1b[31mred\x1b[0m \u009b2J HF_TOKEN={token}\n".encode() + b"\xff bad\nlast line\n"
    r = run_bash(
        func + "\nremote_text\n",
        input=data,
        capture_output=True,
        timeout=30,
        env={"PATH": "/usr/bin:/bin", "PYTHON": sys.executable, "REPO_DIR": str(cfn.REPO_ROOT)},
    )
    out = r.stdout
    assert r.returncode == 0 and out.startswith(b"red 2J HF_TOKEN=") and b"last line\n" in out, (out, r.stderr)
    assert b"\x1b" not in out and "\u009b".encode() not in out and token.encode() not in out, out


def test_run_gpu_follow_prints_whole_lines_only(tmp_path):
    """The batch's echo filters whole result lines (R-CONF). The last line shows when the instance ends."""
    line = "runtime-0-1  | Aggregated metrics for r-1: {'offroad': '0.4242'}"
    snaps = [
        f"step 1\n{line[:50]}",  # the first poll cuts the result line
        f"step 1\n{line[: line.index(chr(39) + '0.')]}",  # the second cuts it after ': '
        f"step 1\n{line}\nstep 2\nlast",
    ]
    assert _follow(tmp_path, snaps, "follow 0", ended_at=3) == ["step 1", line, "step 2", "last"]


def test_run_gpu_follow_shows_a_relaunch_s_new_log_from_its_start(tmp_path):
    """The new log shows from its start when its bytes before OLD differ, also when its first lines match."""
    old, new = "attempt 1 line\n", "attempt 2 starts here\nstep A\n"
    assert len(new) > len(old)
    shown = _follow(tmp_path, [old, new, new + "step B\n"], f"follow 0; follow {len(old)}; follow {len(new)}", 0)
    assert shown == ["attempt 1 line", "attempt 2 starts here", "step A", "step B"]
    first = [f"[PHASE +{i}s] run_id=r output=s3://b/k/ step {i} of the start" for i in range(20)]
    old, new = "\n".join([*first, "attempt 1 line\n"]), "\n".join([*first, "attempt 2 line", "step A\n"])
    assert len(first[0]) * len(first) > 512 and len(new) > len(old)
    shown = _follow(tmp_path / "same-start", [old, new], f"follow 0; follow {len(old)}", 0)
    assert shown == [*first, "attempt 1 line", *first, "attempt 2 line", "step A"]


def _follow(tmp_path, snaps: list[str], calls: str, ended_at: int) -> list[str]:
    """The lines that follow() shows, one snapshot per poll of a stub aws; the instance ends at poll ended_at."""
    text = (cfn.REPO_ROOT / "bin/run-gpu.sh").read_text()
    funcs = [re.search(rf"^{name}\(\) \{{.*?^\}}$", text, re.M | re.S).group(0) for name in ("cut_tail", "follow")]
    one_line = [re.search(rf"^{name}\(\) \{{.*\}}", text, re.M).group(0) for name in ("remote_text", "log_mark")]
    tmp_path.mkdir(exist_ok=True)
    for i, snap in enumerate(snaps, 1):
        (tmp_path / str(i)).write_text(snap)
    stubs = (
        'N=0; aws() { case "$1 $2" in "s3 cp") N=$((N + 1)); cp "$SNAPS/$N" "$4" ;; '
        '"ec2 describe-instances") if [ "$N" -ge "$ENDED_AT" ]; then echo terminated; else echo running; fi ;; esac; }\n'
        'fresh() { return 0; }\nsleep() { :; }\ndie() { echo "die: $*"; exit 1; }\n'
    )
    r = run_bash(
        "\n".join(["set -uo pipefail", *one_line, *funcs, stubs, calls]),  # the options of bin/run-gpu.sh
        capture_output=True,
        text=True,
        timeout=60,
        env={
            "PATH": "/usr/bin:/bin",
            "PYTHON": sys.executable,
            "REPO_DIR": str(cfn.REPO_ROOT),
            "SNAPS": str(tmp_path),
            "ENDED_AT": str(ended_at),
            "BUCKET": "b",
            "LOG_KEY": "k/alpasim.log",
            "WAIT_MIN": "5",
            "IID": "i-0123456789abcdef0",  # pragma: allowlist secret  a placeholder instance ID
        },
    )
    assert r.returncode == 0, (r.stdout, r.stderr)
    return [x for x in r.stdout.splitlines() if not x.startswith(("following ", "instance "))]


def test_launchers_do_not_request_public_ips():
    root = cfn.REPO_ROOT
    for path in (
        sorted((root / "bin").glob("*.sh")) + sorted((root / "pipeline_cli").rglob("*.py")) + [root / "Makefile"]
    ):
        text = path.read_text()
        assert "--associate-public-ip-address" not in text, path.name
        assert "map-public-ip-on-launch,Values=true" not in text, path.name
        assert "is-default,Values=true" not in text, f"{path.name}: launch into a default VPC"


def test_transfer_launchers_set_no_image_security_group_or_regions_of_their_own():
    """They come from the PhysicalAiAutoTransfer launch template and the SSM contract (tests/test_gpu_regions.py)."""
    for name in ("transfer-hunter.sh", "launch-transfer-cb.sh"):
        text = (cfn.REPO_ROOT / "bin" / name).read_text()
        assert not re.search(r"--image-id|--security-group-ids", text), f"{name}: overrides the launch template"
    hunter = (cfn.REPO_ROOT / "bin/transfer-hunter.sh").read_text()
    assert not re.search(r"^\s*MAIN_REGIONS=|ap-south-1|sa-east-1", hunter, re.M), "hard-coded hunt regions"


def test_launchers_take_subnets_only_from_the_contract_list():
    """An attached VPC also holds public subnets (network-attach D7)."""
    root = cfn.REPO_ROOT
    launchers = []
    for p in sorted((root / "bin").glob("*.sh")):
        code = code_only(p.read_text())
        if re.search(r"--subnet-id\s|\bpai_launch_first\b|\bpai_private_subnets\b", code):
            launchers.append(p.name)
            assert "pai_private_subnets" in code, f"{p.name}: subnets not through pai_private_subnets"
            assert re.search(r"pai_get (base|ingest) private-subnet-ids", code), f"{p.name}: not the contract list (D7)"
    assert {"run-gpu.sh", "desktop.sh", "search.sh"} <= set(launchers), launchers  # the scan finds the launchers
    users = {
        p.relative_to(root).as_posix()
        for p in root.glob("bin/**/*.sh")
        if "describe-subnets" in code_only(p.read_text())
    }
    assert users == {"bin/lib/launch.sh", "bin/preflight.sh"}, users
    lib = code_only((root / "bin/lib/launch.sh").read_text())
    assert lib.count("describe-subnets") == 1, "a subnet lookup outside pai_private_subnets"


def test_spot_requests_are_not_conditioned_on_the_launch_template():
    """spot-instances-request has no ec2:LaunchTemplate key, so requiring it denies every Spot launch."""
    asm = cfn.synth({**cfn.ALL_FLAGS, "desktopTrigger": "true"})
    spot = [
        st
        for tmpl in asm.templates.values()
        for _lid, _r, st in cfn.iter_policy_statements(tmpl)
        if "ec2:RunInstances" in cfn.as_list(st.get("Action"))
        and any("spot-instances-request" in cfn.render(r) for r in cfn.as_list(st.get("Resource")))
    ]
    assert {st.get("Sid") for st in spot} == {"RunSpotRequests"}, [st.get("Sid") for st in spot]
    assert all("ec2:LaunchTemplate" not in json.dumps(st.get("Condition") or {}) for st in spot)


def test_ops_batch_rules_match_queue_arns_by_prefix_without_wildcards(full_asm):
    """EventBridge refuses a pattern with many leading wildcards ("Rule is too complex")."""
    from stacks.ops_stack import BATCH_QUEUE_PREFIXES, queue_watched

    rules = {
        cfn.base_id(lid): r["Properties"]["EventPattern"]
        for lid, r in full_asm.resources("PhysicalAiAutoOps", "AWS::Events::Rule").items()
        if r["Properties"].get("EventPattern", {}).get("source") == ["aws.batch"]
    }
    assert set(rules) == {"BatchJobFailed", "BatchJobStates"}, set(rules)
    for name, pattern in rules.items():
        assert "wildcard" not in json.dumps(pattern), name
        queues = pattern["detail"]["jobQueue"]
        assert queues and all(set(q) == {"prefix"} for q in queues), (name, queues)
        assert sorted(cfn.render(q["prefix"]).rsplit(":job-queue/", 1)[1] for q in queues) == sorted(
            BATCH_QUEUE_PREFIXES
        ), name
    names = [
        res["Properties"].get("JobQueueName") or cfn.base_id(lid)
        for _, lid, res in full_asm.all_resources("AWS::Batch::JobQueue")
    ]
    assert names and all(isinstance(n, str) and queue_watched(n) for n in names), names
