"""The network: PhysicalAiAutoNetwork's VPC through the SSM contract, or in attach mode (-c vpcId / -c
vpcPrivateSubnets) one existing VPC and no network stack (docs/design/network-attach.md)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib

import pytest

import cfn
import test_hardening as hardening
import test_iam_least_privilege as iam
from helpers import CLI_FILES, CONFIG_FILES, SETTINGS_ENV, catalog_python, run_python, write_exe
from stacks import config, network

ROOT = cfn.REPO_ROOT
VPC = cfn.ATTACH_CONTEXT["vpcId"]
GOOD = cfn.ATTACH_CONTEXT["vpcPrivateSubnets"]
PAIRS = [tuple(p.split(":")) for p in GOOD.split(",")]
SUBNETS = [s for s, _ in PAIRS]
# The resource types of a created network: none of them in attach mode
NETWORK_TYPES = {
    "AWS::EC2::VPC",
    "AWS::EC2::Subnet",
    "AWS::EC2::RouteTable",
    "AWS::EC2::Route",
    "AWS::EC2::SubnetRouteTableAssociation",
    "AWS::EC2::NatGateway",
    "AWS::EC2::EIP",
    "AWS::EC2::InternetGateway",
    "AWS::EC2::VPCGatewayAttachment",
    "AWS::EC2::VPCEndpoint",
    "AWS::EC2::FlowLog",
    "Custom::VpcRestrictDefaultSG",
}
# PhysicalAiAutoNetwork in create mode (3 AZs in TEST_REGION), by logical ID without its hash
NETWORK_IDS = {
    "Vpc",
    "VpcFlowLog",
    "VpcFlowLogIAMRole",
    "VpcFlowLogLogGroup",
    "VpcIGW",
    "VpcRestrictDefaultSecurityGroupCustomResource",
    "VpcS3Endpoint",
    "VpcVPCGW",
    *(
        f"Vpc{tier}Subnet{i}{part}"
        for tier in ("private", "publicnat")
        for i in (1, 2, 3)
        for part in ("DefaultRoute", "RouteTable", "RouteTableAssociation", "Subnet")
    ),
    *(f"VpcpublicnatSubnet1{part}" for part in ("EIP", "NATGateway")),
}


@pytest.fixture(scope="module")
def attach_asm() -> cfn.Assembly:
    """Every gate of cfn.ALL_FLAGS on the attached VPC (cfn.ATTACH_CONTEXT)."""
    return cfn.synth({**cfn.ALL_FLAGS, **cfn.ATTACH_CONTEXT})


def _literals(value) -> set[str]:
    """The literal subnet IDs in a CloudFormation value (anything else is rendered as a token)."""
    return {v if isinstance(v, str) else cfn.render(v) for v in cfn.as_list(value)}


# --- cdk.json and the default synth --------------------------------------------------------------------------------
def test_cdk_json_context_keeps_only_the_feature_flags(tmp_path):
    """A deployment's own context (attach keys, -c anonymise) never reaches the offline tests."""
    p = tmp_path / "cdk.json"
    p.write_text(
        json.dumps(
            {
                "app": "python3 app.py",
                "context": {"@aws-cdk/core:checkSecretUsage": True, **cfn.ATTACH_CONTEXT, "anonymise": True},
            }
        )
    )
    assert cfn.cdk_json_context(p) == {"@aws-cdk/core:checkSecretUsage": True}
    local = json.loads((ROOT / "cdk.json").read_text())["context"]  # may hold this deployment's own keys
    assert set(cfn.cdk_json_context()) == {k for k in local if k.startswith("@")}
    tracked = subprocess.run(["git", "show", "HEAD:cdk.json"], cwd=ROOT, capture_output=True, text=True)
    if tracked.returncode == 0:
        assert all(k.startswith("@") or k == "cli-telemetry" for k in json.loads(tracked.stdout)["context"])


def test_default_synth_creates_one_network_in_its_own_stack(default_asm):
    net = default_asm.templates["PhysicalAiAutoNetwork"]["Resources"]
    got = {
        lid
        for lid, r in net.items()
        if r["Type"] in NETWORK_TYPES | {"AWS::IAM::Role", "AWS::Logs::LogGroup"} and lid.startswith("Vpc")
    }
    assert {cfn.base_id(lid) for lid in got} == NETWORK_IDS
    assert len(default_asm.resources("PhysicalAiAutoNetwork", "AWS::EC2::NatGateway")) == 1
    for stack, lid, r in default_asm.all_resources():
        assert stack == "PhysicalAiAutoNetwork" or r["Type"] not in NETWORK_TYPES, f"{stack}/{lid}: {r['Type']}"


def test_every_stack_finds_the_network_through_the_contract(full_asm):
    """No export: each stack reads the VPC from the SSM contract (stacks/network.py Shared)."""
    groups = list(full_asm.all_resources("AWS::EC2::SecurityGroup"))
    assert len(groups) >= 10
    for stack, lid, r in groups:
        ref = r["Properties"]["VpcId"].get("Ref", "")
        param = full_asm.templates[stack]["Parameters"].get(ref, {})
        assert param.get("Default") == "/pai-auto/network/vpc-id", f"{stack}/{lid}: {r['Properties']['VpcId']}"
    for stack, lid, r in full_asm.all_resources("AWS::Batch::ComputeEnvironment"):
        assert "network/private-subnet-ids" in json.dumps(
            {
                p: full_asm.templates[stack]["Parameters"][p]
                for p in re.findall(
                    r'"Ref": "(SsmParameterValue\w+)"', json.dumps(r["Properties"]["ComputeResources"]["Subnets"])
                )
            }
        ), lid


# --- attach mode -----------------------------------------------------------------------------------------------------
def test_attach_mode_creates_no_network_and_uses_the_attached_vpc(attach_asm):
    assert set(attach_asm.templates) == cfn.ALL_STACKS - cfn.NETWORK_STACKS
    for stack, lid, r in attach_asm.all_resources():
        assert r["Type"] not in NETWORK_TYPES, f"{stack}/{lid}: {r['Type']} in attach mode"
    reads = {p.get("Default") for t in attach_asm.templates.values() for p in (t.get("Parameters") or {}).values()}
    assert not reads & {"/pai-auto/network/vpc-id", "/pai-auto/network/private-subnet-ids"}
    groups = list(attach_asm.all_resources("AWS::EC2::SecurityGroup"))
    assert len(groups) >= 10
    for stack, lid, r in groups:
        assert r["Properties"]["VpcId"] == VPC, f"{stack}/{lid}: {r['Properties']['VpcId']}"


def test_every_network_bound_resource_takes_listed_subnets_only(attach_asm):
    seen: dict[str, set[str]] = {}

    def check(where: str, value) -> None:
        got = _literals(value)
        assert got and got <= set(SUBNETS), f"{where}: {sorted(got)}"
        seen[where] = got

    for stack, lid, r in attach_asm.all_resources("AWS::Batch::ComputeEnvironment"):
        check(f"{stack}/{lid}", r["Properties"]["ComputeResources"]["Subnets"])
    for stack, lid, r in attach_asm.all_resources("AWS::Lambda::Function"):
        if "VpcConfig" in r["Properties"]:
            check(f"{stack}/{lid}", r["Properties"]["VpcConfig"]["SubnetIds"])
    for stack, lid, r in attach_asm.all_resources("AWS::Neptune::DBSubnetGroup"):
        check(f"{stack}/{lid}", r["Properties"]["SubnetIds"])
        assert _literals(r["Properties"]["SubnetIds"]) == set(SUBNETS)  # two AZs or more
    for stack, lid, r in attach_asm.all_resources("AWS::S3Files::MountTarget"):
        check(f"{stack}/{lid}", r["Properties"]["SubnetId"])
    for stack, tmpl in attach_asm.templates.items():
        if "SubnetIds" in tmpl.get("Outputs", {}):  # the runner stacks' launch hint
            assert tmpl["Outputs"]["SubnetIds"]["Value"] == ",".join(SUBNETS), stack
    stacks = {w.split("/")[0] for w in seen}
    assert {
        "PhysicalAiAutoIngest",
        "PhysicalAiAutoBase",
        "PhysicalAiAutoGpuBatch",
        "PhysicalAiAutoSearch",
        "PhysicalAiAutoLineage",
    } <= stacks
    ces = [
        w for w in seen if w.startswith(("PhysicalAiAutoIngest/", "PhysicalAiAutoGpuBatch/")) and "MountTarget" not in w
    ]
    assert all(seen[w] == set(SUBNETS) for w in ces), {w: seen[w] for w in ces}  # every AZ for capacity


def test_one_cache_and_one_runs_mount_target_per_listed_az(attach_asm):
    mts = attach_asm.resources("PhysicalAiAutoBase", "AWS::S3Files::MountTarget")
    assert sorted(mts) == sorted(f"{fs}MountTarget{i}" for fs in ("Cache", "Runs") for i in range(len(SUBNETS)))
    for lid, r in mts.items():
        assert r["Properties"]["SubnetId"] == SUBNETS[int(lid[-1])], lid
    skip = cfn.synth({**cfn.ATTACH_CONTEXT, "s3filesSkipAzs": PAIRS[1][1]})
    assert sorted(skip.resources("PhysicalAiAutoBase", "AWS::S3Files::MountTarget")) == [
        "CacheMountTarget0",
        "CacheMountTarget2",
        "RunsMountTarget0",
        "RunsMountTarget2",
    ]


def test_the_contract_holds_the_attached_vpc_and_subnets(attach_asm):
    for stack, component in (("PhysicalAiAutoBase", "base"), ("PhysicalAiAutoIngest", "ingest")):
        params = {
            r["Properties"]["Name"]: r["Properties"]["Value"]
            for r in attach_asm.resources(stack, "AWS::SSM::Parameter").values()
        }
        assert params[f"/pai-auto/{component}/vpc-id"] == VPC
        assert params[f"/pai-auto/{component}/private-subnet-ids"] == ",".join(SUBNETS)


def test_no_vpc_or_subnet_value_is_exported_or_imported(attach_asm, full_asm):
    def exported(asm, stack):
        return {cfn.render(o["Value"]) for o in asm.templates[stack].get("Outputs", {}).values() if "Export" in o}

    for stack in ("PhysicalAiAutoIngest", "PhysicalAiAutoBase"):
        assert not {v for v in exported(attach_asm, stack) if re.search(r"Vpc|vpc-|subnet-", v)}, stack
        # the other exports stay (bucket, key, roles)
        assert exported(attach_asm, stack) == {v for v in exported(full_asm, stack) if not re.search(r"Vpc", v)}, stack
    for asm in (attach_asm, full_asm):
        for stack, tmpl in asm.templates.items():
            imports = re.findall(r'"Fn::ImportValue": "([^"]+)"', json.dumps(tmpl))
            assert not [i for i in imports if re.search(r"Vpc|Subnet", i)], (stack, imports)


def test_attach_mode_adds_no_warning(attach_asm, full_asm):
    assert set(cfn.warnings(attach_asm)) <= set(cfn.warnings(full_asm)), sorted(
        set(cfn.warnings(attach_asm)) - set(cfn.warnings(full_asm))
    )[:5]
    assert not attach_asm.errors


@pytest.mark.parametrize(
    "name",
    [
        "test_launch_template_count_is_pinned",
        "test_no_public_ip_anywhere",
        "test_project_tags_on_launched_instances",
        "test_no_ingress_from_the_internet",
        "test_gpu_security_group_has_no_ingress_and_limited_egress",
        "test_cache_mount_targets_accept_nfs_from_gpu_sg_only",
        "test_fargate_jobs_get_no_public_ip",
    ],
)
def test_hardening_holds_in_attach_mode(attach_asm, name):
    getattr(hardening, name)(attach_asm)


def test_launch_templates_hold_in_attach_mode(attach_asm):
    """IMDSv2, encrypted gp3, no public IP, terminate on shutdown."""
    for stack in sorted(attach_asm.templates):
        hardening.test_launch_templates_imdsv2_encrypted_no_public_ip(attach_asm, stack)


def test_attach_mode_ingress_names_security_groups_only(attach_asm):
    """Other workloads share the attached VPC's CIDRs, so every ingress rule names a security group of the stacks
    (AGENTS.md: no inbound rule from outside the VPC)."""
    rules = list(hardening._sg_ingress(attach_asm))
    assert len(rules) >= 2  # the cache mount targets and the Neptune graph
    for stack, gid, rule in rules:
        assert rule.get("SourceSecurityGroupId") and not {"CidrIp", "CidrIpv6", "SourcePrefixListId"} & set(rule), (
            stack,
            gid,
            rule,
        )


def test_launches_name_the_contract_subnets_in_attach_mode():
    iam.check_launches_name_the_contract_subnets(
        cfn.synth({**cfn.ATTACH_CONTEXT, "desktopTrigger": "true", "orchestration": "true"})
    )


# --- DNS: the Amazon resolver only -----------------------------------------------------------------------------------
def _is_dns(rule: dict) -> bool:
    return 53 in (rule.get("FromPort"), rule.get("ToPort"))


def test_no_port_53_rule_in_either_mode(default_asm, full_asm, attach_asm):
    """The hosts use the Amazon resolver, which security groups never filter. Preflight P4 fails on another DNS
    server."""
    for asm in (default_asm, full_asm, attach_asm):
        for stack, lid, r in asm.all_resources():
            if r["Type"] == "AWS::EC2::SecurityGroup":
                rules = (r["Properties"].get("SecurityGroupEgress") or []) + (
                    r["Properties"].get("SecurityGroupIngress") or []
                )
            elif r["Type"] in ("AWS::EC2::SecurityGroupEgress", "AWS::EC2::SecurityGroupIngress"):
                rules = [r["Properties"]]
            else:
                continue
            assert not [e for e in rules if _is_dns(e)], (stack, lid)


# --- the rules (stacks/network.py parse()) ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "vpc,subnets,region,msg",
    [
        (VPC, None, None, "needs [network] private_subnets"),
        ("", GOOD, None, "needs [network] vpc_id"),
        ("vpc-123", GOOD, None, "expected vpc- and 8 or 17"),
        (VPC, ["subnet-0123456789abcdef0:us-east-2a"], None, "expected one string"),
        (VPC, "subnet-0123456789abcdef0,subnet-0123456789abcdef1", None, "is not <subnet-id>:<az>"),
        (VPC, "subnet-0123456789abcdef0:us-west-2-lax-1a,subnet-0123456789abcdef1:us-west-2b", None, "Local Zones"),
        (VPC, "subnet-0123456789abcdef0:us-east-2a,subnet-0123456789abcdef0:us-east-2b", None, "more than once"),
        (
            VPC,
            "subnet-0123456789abcdef0:us-east-2a,subnet-0123456789abcdef1:us-east-2a",
            None,
            "one private subnet per AZ",
        ),
        (VPC, "subnet-0123456789abcdef0:us-east-2a", None, "2 AZs or more"),
        (VPC, "subnet-0123456789abcdef0:us-east-2a,subnet-0123456789abcdef1:us-west-2b", None, "span regions"),
        (VPC, GOOD, "us-west-2", "the CDK CLI region is us-west-2"),
    ],
)
def test_parse_refuses(vpc, subnets, region, msg):
    with pytest.raises(ValueError, match=re.escape(msg)):
        network.parse(vpc, subnets, region)


def test_parse_keeps_the_listed_order():
    assert network.parse(None, "") is None and network.parse("", " ") is None
    a = network.parse(f" {VPC} ", "subnet-0123456789abcdef1:us-east-2b , subnet-01234567:us-east-2a,", "us-east-2")
    assert a == network.Attach(VPC, (("subnet-0123456789abcdef1", "us-east-2b"), ("subnet-01234567", "us-east-2a")))
    assert (a.subnet_ids, a.azs, a.region) == (
        ["subnet-0123456789abcdef1", "subnet-01234567"],
        ["us-east-2b", "us-east-2a"],
        "us-east-2",
    )


def test_attach_mode_runs_in_the_vpcs_region_only():
    attach = network.parse(VPC, GOOD)
    for regions in (["us-east-2", "us-west-2"], ["us-west-2"]):
        with pytest.raises(ValueError, match="attach mode runs in the VPC's region only"):
            network.check_gpu_regions(attach, regions)
    network.check_gpu_regions(attach, ["us-east-2"])
    network.check_gpu_regions(attach, [None])
    network.check_gpu_regions(None, ["us-east-2", "us-west-2"])


@pytest.mark.parametrize(
    "context,region,msg",
    [
        # app.py gives the GPU regions to check_gpu_regions and the CLI's region to parse
        ({**cfn.ATTACH_CONTEXT, "gpuRegions": "us-east-2,us-west-2"}, cfn.TEST_REGION, "the VPC's region only"),
        (cfn.ATTACH_CONTEXT, "us-west-2", "the CDK CLI region is us-west-2"),
    ],
)
def test_the_synth_stops_on_a_refused_context(context, region, msg):
    with pytest.raises(RuntimeError, match=re.escape(msg)):
        cfn.synth(context, region=region)


def _cli(tmp_path, *args, context: dict | None = None, stdin: str = ""):
    """stacks/network.py run as the scripts run it, in a copy that reads `context` as its cdk.json."""
    for rel in ("stacks/network.py", *CONFIG_FILES):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text((ROOT / rel).read_text())
    (tmp_path / "cdk.json").write_text(json.dumps({"app": "python3 app.py", "context": context or {}}))
    env = {**os.environ, "PAI_CDK_JSON": str(tmp_path / "cdk.json")}
    return run_python(
        "-I", tmp_path / "stacks/network.py", *args, input=stdin, env=env, capture_output=True, text=True, timeout=30
    )


def test_check_prints_the_attached_network_or_nothing(tmp_path):
    """bin/deploy.sh and bin/preflight.sh read these lines: none without the attach keys, else the VPC and one
    "<subnet> <az>" line each."""
    r = _cli(tmp_path, "check", "us-east-2", context={"@aws-cdk/core:checkSecretUsage": True})
    assert (r.returncode, r.stdout, r.stderr) == (0, "", "")
    r = _cli(tmp_path, "check", "us-east-2", context=cfn.ATTACH_CONTEXT)
    assert r.returncode == 0 and r.stdout.splitlines() == [VPC, *(f"{s} {az}" for s, az in PAIRS)], r.stderr
    r = _cli(tmp_path, "check", "us-east-2", context={"vpcId": VPC})
    assert r.returncode == 1 and not r.stdout and "needs [network] private_subnets" in r.stderr


def _described(*subnets: dict) -> str:
    return json.dumps(
        {"Subnets": [{"MapPublicIpOnLaunch": False, "AssignIpv6AddressOnCreation": False, **s} for s in subnets]}
    )


def test_network_context_prints_the_pai_toml_lines_in_az_order(tmp_path):
    described = _described(
        {"SubnetId": SUBNETS[2], "AvailabilityZone": "us-east-2c"},
        {"SubnetId": SUBNETS[0], "AvailabilityZone": "us-east-2a"},
        {"SubnetId": SUBNETS[1], "AvailabilityZone": "us-east-2b"},
    )
    r = _cli(tmp_path, "context", VPC, ",".join(reversed(SUBNETS)), "us-east-2", stdin=described)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines == ["[network]", f'vpc_id = "{VPC}"', "private_subnets = " + json.dumps(GOOD.split(","))]
    ctx = config.to_context(config.check(tomllib.loads("\n".join(lines))))
    assert network.parse(ctx["vpcId"], ctx["vpcPrivateSubnets"], "us-east-2").subnet_ids == SUBNETS


@pytest.mark.parametrize(
    "subnets,msg",
    [
        ([{"SubnetId": SUBNETS[0], "AvailabilityZone": "us-east-2a"}], f"{SUBNETS[1]}: not found"),
        (
            [
                {"SubnetId": SUBNETS[0], "AvailabilityZone": "us-east-2a", "MapPublicIpOnLaunch": True},
                {"SubnetId": SUBNETS[1], "AvailabilityZone": "us-east-2b"},
            ],
            "maps public IPs",
        ),
        (
            [
                {"SubnetId": SUBNETS[0], "AvailabilityZone": "us-east-2a"},
                {"SubnetId": SUBNETS[1], "AvailabilityZone": "us-east-2b", "AssignIpv6AddressOnCreation": True},
            ],
            "IPv6",
        ),
        (
            [
                {"SubnetId": SUBNETS[0], "AvailabilityZone": "us-east-2a"},
                {"SubnetId": SUBNETS[1], "AvailabilityZone": "us-east-2a"},
            ],
            "one private subnet per AZ",
        ),
    ],
)
def test_network_context_refuses(tmp_path, subnets, msg):
    r = _cli(tmp_path, "context", VPC, ",".join(SUBNETS[:2]), stdin=_described(*subnets))
    assert r.returncode == 1 and not r.stdout and msg in r.stderr


# --- `preflight` "Network" (stacks/network.py preflight(): the pure part of D9) ----------------------------------
ACCOUNT = cfn.TEST_ACCOUNT
FULL_ACCESS = json.dumps({"Statement": [{"Effect": "Allow", "Principal": "*", "Action": "*", "Resource": "*"}]})


def _network(**over) -> dict:
    """The describe-* answers of a network that passes every check."""
    data = {
        "vpcs": {
            "Vpcs": [
                {
                    "VpcId": VPC,
                    "OwnerId": ACCOUNT,
                    "State": "available",
                    "CidrBlock": "10.20.0.0/16",
                    "DhcpOptionsId": "dopt-1",
                }
            ]
        },
        "dns-support": {"VpcId": VPC, "EnableDnsSupport": {"Value": True}},
        "dns-hostnames": {"VpcId": VPC, "EnableDnsHostnames": {"Value": True}},
        "dhcp-options": {
            "DhcpOptions": [
                {
                    "DhcpOptionsId": "dopt-1",
                    "DhcpConfigurations": [{"Key": "domain-name-servers", "Values": [{"Value": "AmazonProvidedDNS"}]}],
                }
            ]
        },
        "subnets": {
            "Subnets": [
                {
                    "SubnetId": s,
                    "VpcId": VPC,
                    "State": "available",
                    "AvailabilityZone": az,
                    "AvailabilityZoneId": f"use2-az{i + 1}",
                    "CidrBlock": f"10.20.{16 * i}.0/20",
                    "AvailableIpAddressCount": 4000,
                    "MapPublicIpOnLaunch": False,
                    "AssignIpv6AddressOnCreation": False,
                    "Tags": [{"Key": "Name", "Value": f"app-private-{az}"}],
                }
                for i, (s, az) in enumerate(PAIRS)
            ]
        },
        "route-tables": {
            "RouteTables": [
                {
                    "RouteTableId": "rtb-main",
                    "Associations": [{"Main": True}],
                    "Routes": [{"DestinationCidrBlock": "10.20.0.0/16", "GatewayId": "local", "State": "active"}],
                },
                {
                    "RouteTableId": "rtb-private",
                    "Associations": [{"SubnetId": s} for s in SUBNETS],
                    "Routes": [
                        {"DestinationCidrBlock": "10.20.0.0/16", "GatewayId": "local", "State": "active"},
                        {"DestinationCidrBlock": "0.0.0.0/0", "NatGatewayId": "nat-1", "State": "active"},
                        {"DestinationPrefixListId": "pl-s3", "GatewayId": "vpce-s3", "State": "active"},
                    ],
                },
            ]
        },
        "nat-gateways": {
            "NatGateways": [{"NatGatewayId": "nat-1", "State": "available", "ConnectivityType": "public"}]
        },
        "prefix-lists": {"PrefixLists": [{"PrefixListId": "pl-s3", "PrefixListName": "com.amazonaws.us-east-2.s3"}]},
        "vpc-endpoints": {
            "VpcEndpoints": [
                {
                    "VpcEndpointId": "vpce-s3",
                    "VpcEndpointType": "Gateway",
                    "ServiceName": "com.amazonaws.us-east-2.s3",
                    "State": "available",
                    "PolicyDocument": FULL_ACCESS,
                },
                *(
                    {
                        "VpcEndpointId": f"vpce-{n}",
                        "VpcEndpointType": "Interface",
                        "ServiceName": f"com.amazonaws.us-east-2.{n}",
                        "State": "available",
                        "PrivateDnsEnabled": True,
                        "Groups": [{"GroupId": "sg-endpoints"}],
                    }
                    for n in ("ssm", "ssmmessages", "ec2messages")
                ),
            ]
        },
        "security-groups": {
            "SecurityGroups": [
                {
                    "GroupId": "sg-endpoints",
                    "IpPermissions": [
                        {"IpProtocol": "tcp", "FromPort": 443, "ToPort": 443, "IpRanges": [{"CidrIp": "10.20.0.0/16"}]}
                    ],
                }
            ]
        },
        "network-acls": {
            "NetworkAcls": [
                {
                    "NetworkAclId": "acl-1",
                    "Associations": [{"SubnetId": s} for s in SUBNETS],
                    "Entries": [
                        {"RuleNumber": n, "Protocol": "-1", "RuleAction": a, "Egress": e, "CidrBlock": "0.0.0.0/0"}
                        for e in (False, True)
                        for n, a in ((100, "allow"), (32767, "deny"))
                    ],
                }
            ]
        },
        "flow-logs": {"FlowLogs": [{"FlowLogId": "fl-1", "ResourceId": VPC}]},
    }
    for path, value in over.items():  # "subnets.0.MapPublicIpOnLaunch": True
        *keys, last = path.split(".")
        node = data
        for k in keys:
            node = node[int(k)] if isinstance(node, list) else node[k]
        node[int(last) if isinstance(node, list) else last] = value
    return data


def _route(**target) -> list:
    return [
        {"DestinationCidrBlock": "10.20.0.0/16", "GatewayId": "local", "State": "active"},
        {"DestinationCidrBlock": "0.0.0.0/0", "State": "active", **target},
    ]


def _findings(data: dict, errors: dict | None = None) -> list[tuple[str, str]]:
    return network.preflight(network.parse(VPC, GOOD), data, errors or {}, "us-east-2", ACCOUNT)


def _levels(findings, needle: str) -> set[str]:
    return {lvl for lvl, msg in findings if needle in msg}


def test_preflight_passes_a_network_that_gives_what_the_hosts_need():
    f = _findings(_network())
    assert {lvl for lvl, _ in f} == {"PASS"}, [x for x in f if x[0] != "PASS"]
    text = "\n".join(m for _, m in f)
    for s in SUBNETS:
        assert f"{s} egress: 0.0.0.0/0 -> NAT gateway nat-1" in text and f"{s} S3: gateway endpoint vpce-s3" in text
    assert "AZ ID use2-az1" in text and "SSM: ssm and ssmmessages" in text and "ssm endpoint vpce-ssm" in text


@pytest.mark.parametrize(
    "over,needle,level",
    [
        ({"vpcs.Vpcs.0.OwnerId": "111111111111"}, "organisation-rollout", "FAIL"),
        ({"vpcs.Vpcs.0.State": "pending"}, f"VPC {VPC}: pending", "FAIL"),
        ({"dns-hostnames.EnableDnsHostnames.Value": False}, "enableDnsHostnames false", "FAIL"),
        ({"dns-support.EnableDnsSupport.Value": False}, "enableDnsSupport false", "FAIL"),
        (
            {"dhcp-options.DhcpOptions.0.DhcpConfigurations.0.Values": [{"Value": "169.254.169.253"}]},
            "DHCP options",
            "PASS",
        ),
        ({"dhcp-options.DhcpOptions.0.DhcpConfigurations.0.Values": [{"Value": "10.20.0.2"}]}, "DHCP options", "PASS"),
        ({"dhcp-options.DhcpOptions.0.DhcpConfigurations": []}, "no domain-name-servers", "WARN"),
        ({"subnets.Subnets.1.AssignIpv6AddressOnCreation": True}, "assigns IPv6 addresses", "FAIL"),
        ({"subnets.Subnets.0.MapPublicIpOnLaunch": True}, "maps public IPs", "FAIL"),
        ({"subnets.Subnets.0.AvailabilityZone": "us-east-2c"}, "pai.toml lists us-east-2a", "FAIL"),
        ({"subnets.Subnets.2.VpcId": "vpc-0fedcba9876543210"}, "not in " + VPC, "FAIL"),
        ({"subnets.Subnets.2.AvailableIpAddressCount": 12}, "12 free addresses", "WARN"),
        (
            {"subnets.Subnets.0.Tags": [{"Key": "aws-cdk:subnet-type", "Value": "Public"}]},
            "tagged as a public subnet",
            "FAIL",
        ),
        (
            {"subnets.Subnets.0.Tags": [{"Key": "aws-cdk:subnet-type", "Value": "Isolated"}]},
            "subnet-type=Isolated",
            "WARN",
        ),
        ({"nat-gateways.NatGateways.0.ConnectivityType": "private"}, "private NAT gateway", "WARN"),
        ({"nat-gateways.NatGateways.0.State": "failed"}, "nat-1 (failed)", "FAIL"),
        ({"route-tables.RouteTables.1.Routes": _route(GatewayId="igw-0abc")}, "internet gateway igw-0abc", "FAIL"),
        (
            {"route-tables.RouteTables.1.Routes": _route(TransitGatewayId="tgw-0abc")},
            "transit gateway tgw-0abc",
            "PASS",
        ),
        ({"route-tables.RouteTables.1.Routes": _route(GatewayId="vpce-0fw")}, "Gateway Load Balancer endpoint", "PASS"),
        ({"route-tables.RouteTables.1.Routes": _route(NetworkInterfaceId="eni-0abc")}, "appliance eni-0abc", "PASS"),
        ({"route-tables.RouteTables.1.Routes": _route(VpcPeeringConnectionId="pcx-0abc")}, "pcx-0abc", "WARN"),
        ({"route-tables.RouteTables.1.Routes": _route(NatGatewayId="nat-1", State="blackhole")}, "blackhole", "FAIL"),
        ({"route-tables.RouteTables.1.Associations": []}, "rtb-main has no 0.0.0.0/0 route", "FAIL"),
        ({"route-tables.RouteTables.1.Routes": _route(NatGatewayId="nat-1")}, "through the default route only", "WARN"),
        (
            {
                "vpc-endpoints.VpcEndpoints.0.PolicyDocument": json.dumps(
                    {
                        "Statement": [
                            {
                                "Effect": "Allow",
                                "Principal": "*",
                                "Action": "s3:GetObject",
                                "Resource": "arn:aws:s3:::b/*",
                            }
                        ]
                    }
                )
            },
            "starport-layer-bucket",
            "WARN",
        ),
        (
            {"security-groups.SecurityGroups.0.IpPermissions.0.IpRanges": [{"CidrIp": "10.0.0.0/8"}]},
            "ssm endpoint",
            "PASS",
        ),
        (
            {
                "security-groups.SecurityGroups.0.IpPermissions.0.IpRanges": [],
                "security-groups.SecurityGroups.0.IpPermissions.0.UserIdGroupPairs": [{"GroupId": "sg-0other"}],
            },
            "only sg-0other",
            "WARN",
        ),
        (
            {
                "security-groups.SecurityGroups.0.IpPermissions.0.FromPort": 80,
                "security-groups.SecurityGroups.0.IpPermissions.0.ToPort": 80,
            },
            "allow no 443",
            "FAIL",
        ),
        (
            {"security-groups.SecurityGroups.0.IpPermissions.0.IpRanges": [{"CidrIp": "10.20.0.0/20"}]},
            f"allow no 443 from {SUBNETS[1]}, {SUBNETS[2]};",
            "FAIL",
        ),
        ({"network-acls.NetworkAcls.0.Entries.0.Protocol": "6"}, "network ACL acl-1", "WARN"),
        ({"flow-logs.FlowLogs": []}, "no flow log", "WARN"),
    ],
)
def test_preflight_names_what_the_network_lacks(over, needle, level):
    f = _findings(_network(**over))
    assert _levels(f, needle) == {level}, f


def _dhcp_servers(*servers: str) -> dict:
    """_network() with these DHCP domain-name-servers (the VPC is 10.20.0.0/16)."""
    return _network(**{"dhcp-options.DhcpOptions.0.DhcpConfigurations.0.Values": [{"Value": s} for s in servers]})


@pytest.mark.parametrize(
    "servers,needle",
    [
        (
            ("10.50.0.10",),
            "DNS server 10.50.0.10 is not the Amazon resolver; the stacks' security groups allow only 443 / 80 / 2049 "
            "out, so lookups to it time out",
        ),
        (("AmazonProvidedDNS", "10.50.0.10"), "the network's own DNS servers: docs/organisation-rollout.md"),
    ],
)
def test_preflight_p4_takes_the_amazon_resolver_only(servers, needle):
    f = _findings(_dhcp_servers(*servers))
    assert _levels(f, needle) == {"FAIL"}, f


def test_preflight_without_ssm_endpoints_relies_on_egress():
    data = _network()
    data["vpc-endpoints"]["VpcEndpoints"] = data["vpc-endpoints"]["VpcEndpoints"][:1]
    assert _levels(_findings(data), "SSM: no ssm / ssmmessages endpoints;") == {"PASS"}
    data["route-tables"]["RouteTables"][1]["Routes"] = _route(GatewayId="igw-0abc")
    assert _levels(_findings(data), "Session Manager cannot reach") == {"FAIL"}
    data = _network()
    data["vpc-endpoints"]["VpcEndpoints"] = data["vpc-endpoints"]["VpcEndpoints"][:2]
    assert _levels(_findings(data), "only the ssm endpoint") == {"WARN"}
    # ssm only and no egress: ssmmessages has no path
    data["route-tables"]["RouteTables"][1]["Routes"] = _route(GatewayId="igw-0abc")
    assert _levels(_findings(data), "only the ssm endpoint and no egress") == {"FAIL"}
    # no subnet checked: no egress verdict, so no SSM verdict (the subnet FAILs say why)
    data = _network(**{"subnets.Subnets": []})
    data["vpc-endpoints"]["VpcEndpoints"] = data["vpc-endpoints"]["VpcEndpoints"][:1]
    f = _findings(data)
    assert not [m for _, m in f if m.startswith("SSM:")] and _levels(f, f"{SUBNETS[0]}: not found") == {"FAIL"}, f


def test_preflight_warns_on_a_network_acl_deny_before_its_allow_all():
    """A partial deny (here NFS) ahead of the allow-all rule makes it not allow-all."""
    data = _network()
    entries = data["network-acls"]["NetworkAcls"][0]["Entries"]
    assert not _levels(_findings(data), "network ACL acl-1")
    entries.append(
        {
            "RuleNumber": 50,
            "Protocol": "6",
            "PortRange": {"From": 2049, "To": 2049},
            "RuleAction": "deny",
            "Egress": False,
            "CidrBlock": "10.20.0.0/16",
        }
    )
    assert _levels(_findings(data), "network ACL acl-1") == {"WARN"}
    entries[-1]["RuleNumber"] = 200  # behind the allow-all rule: never reached
    assert not _levels(_findings(data), "network ACL acl-1")


def test_preflight_s3_interface_endpoint_counts_with_private_dns_for_the_vpc_only():
    """Private DNS only for inbound Resolver endpoints leaves the VPC's own S3 names on the gateway route."""
    data = _network(**{"route-tables.RouteTables.1.Routes": _route(NatGatewayId="nat-1")})  # no gateway route
    s3if = {
        "VpcEndpointId": "vpce-s3if",
        "VpcEndpointType": "Interface",
        "ServiceName": "com.amazonaws.us-east-2.s3",
        "State": "available",
        "PrivateDnsEnabled": True,
        "Groups": [{"GroupId": "sg-0none"}],
        "DnsOptions": {"PrivateDnsOnlyForInboundResolverEndpoint": True},
    }
    data["vpc-endpoints"]["VpcEndpoints"].append(s3if)
    f = _findings(data)
    assert _levels(f, "S3: through the default route only") == {"WARN"} and not _levels(f, "vpce-s3if"), f
    s3if["DnsOptions"]["PrivateDnsOnlyForInboundResolverEndpoint"] = False
    f = _findings(data)
    assert _levels(f, "S3: interface endpoint vpce-s3if with private DNS") == {"PASS"}, f
    assert _levels(f, "s3 endpoint vpce-s3if: its security groups allow no 443") == {"FAIL"}, f


def test_preflight_fails_a_call_it_could_not_make_and_a_missing_vpc():
    data = _network()
    data.pop("route-tables")
    f = _findings(data, {"route-tables": "An error occurred (UnauthorizedOperation)"})
    assert _levels(f, "route tables: ec2 describe call failed (An error occurred (UnauthorizedOperation))") == {"FAIL"}
    assert _levels(_findings(_network(**{"vpcs.Vpcs": []})), f"VPC {VPC} not found") == {"FAIL"}


# --- launchers: bin/lib/launch.sh pai_private_subnets (D7) ---------------------------------------------------------
# A fake aws: FAKE_SSM, run-instances, and describe-subnets over FAKE_SUBNETS; every other call gives nothing
_LAUNCH_AWS = r"""
import json, os, sys
a = sys.argv[1:]
open(os.environ["FAKE_LOG"], "a").write(" ".join(a) + "\n")
a = a[2:] if a[0] == "--region" else a
if a[:2] == ["ssm", "get-parameter"]:
    v = json.loads(os.environ.get("FAKE_SSM", "{}")).get(a[a.index("--name") + 1])
    if v is None:
        print("An error occurred (ParameterNotFound)", file=sys.stderr); sys.exit(254)
    print(v); sys.exit(0)
if a[:2] == ["ec2", "run-instances"]:
    print("i-0abc"); sys.exit(0)
if a[:2] != ["ec2", "describe-subnets"]:
    sys.exit(0)
filters = a[a.index("--filters") + 1:a.index("--query")]
want = {f.split(",", 1)[0][5:]: f.split("Values=", 1)[1].split(",") for f in filters}
rows = []
for s in json.loads(os.environ["FAKE_SUBNETS"]):
    if s["vpc"] not in want["vpc-id"] or str(s["public"]).lower() not in want["map-public-ip-on-launch"]:
        continue
    if "subnet-id" in want and s["id"] not in want["subnet-id"]:
        continue
    if "tag:aws-cdk:subnet-type" in want and s.get("tag") not in want["tag:aws-cdk:subnet-type"]:
        continue
    if "AssignIpv6AddressOnCreation!=`true`" in a[a.index("--query") + 1] and s["ipv6"]:
        continue
    rows.append(f"{s['id']}\t{s['az']}")
print("\n".join(rows))
"""
_FAKE_SUBNETS = [
    {"id": "subnet-0b", "az": "us-east-2b", "vpc": VPC, "public": False, "ipv6": False},
    {"id": "subnet-0a", "az": "us-east-2a", "vpc": VPC, "public": False, "ipv6": False, "tag": "Private"},
    {"id": "subnet-0pub", "az": "us-east-2a", "vpc": VPC, "public": True, "ipv6": False, "tag": "Public"},
    {"id": "subnet-0v6", "az": "us-east-2c", "vpc": VPC, "public": False, "ipv6": True},
    {"id": "subnet-0db", "az": "us-east-2c", "vpc": VPC, "public": False, "ipv6": False, "tag": "Private"},
    {"id": "subnet-0other", "az": "us-east-2a", "vpc": "vpc-0fedcba9876543210", "public": False, "ipv6": False},
]


def _launch_env(tmp_path, **env) -> dict:
    """The fake aws first on PATH, an empty FAKE_LOG, and none of the checkout's settings."""
    bindir = tmp_path / "fakebin"
    bindir.mkdir(exist_ok=True)
    write_exe(bindir, "aws", _LAUNCH_AWS, shebang=f"#!{sys.executable}\n")
    (tmp_path / "aws.log").write_text("")
    return {
        **SETTINGS_ENV,
        "PATH": f"{bindir}:/usr/bin:/bin",
        "FAKE_LOG": str(tmp_path / "aws.log"),
        "FAKE_SUBNETS": json.dumps(_FAKE_SUBNETS),
        **env,
    }


def _subnets(tmp_path, *args, **env):
    r = subprocess.run(
        ["bash", "-c", '. "$1"; shift; pai_private_subnets "$@"', "_", str(ROOT / "bin/lib/launch.sh"), *args],
        env=_launch_env(tmp_path, **env),
        capture_output=True,
        text=True,
        timeout=30,
    )
    return r, (tmp_path / "aws.log").read_text().splitlines()


def test_launch_subnets_are_the_contract_list_without_public_or_ipv6_ones(tmp_path):
    ids = "subnet-0b,subnet-0a,subnet-0pub,subnet-0v6,subnet-0gone,subnet-0other"
    r, calls = _subnets(tmp_path, VPC, ids)
    assert r.returncode == 0 and r.stdout.splitlines() == ["subnet-0a\tus-east-2a", "subnet-0b\tus-east-2b"], r
    warned = re.findall(r"warning: subnet (\S+) \(SSM contract private-subnet-ids\)", r.stderr)
    assert warned == ["subnet-0pub", "subnet-0v6", "subnet-0gone", "subnet-0other"], r.stderr
    (call,) = calls  # one call: a filter, so a deleted ID is no InvalidSubnetID.NotFound for the whole list
    assert f"Name=subnet-id,Values={ids}" in call and "--subnet-ids" not in call and "aws-cdk:subnet-type" not in call
    r, _ = _subnets(tmp_path, VPC, ids, "us-east-2b")
    assert r.stdout.splitlines() == ["subnet-0b\tus-east-2b"]
    r, calls = _subnets(tmp_path, VPC, "subnet-0a", PAI_REGION="us-west-2")
    assert calls[0].startswith("--region us-west-2 ec2 describe-subnets") and not r.stderr


def test_launch_subnets_fall_back_to_the_cdk_tag_without_the_contract_list(tmp_path):
    """A PhysicalAiAutoBase without base/private-subnet-ids: the CDK tag, still without public subnets."""
    r, calls = _subnets(tmp_path, VPC, "")
    assert r.stdout.splitlines() == ["subnet-0a\tus-east-2a", "subnet-0db\tus-east-2c"] and not r.stderr
    assert "Name=tag:aws-cdk:subnet-type,Values=Private" in calls[0] and "subnet-id" not in calls[0]


def test_alpamayo_launcher_takes_only_the_contract_subnets(tmp_path):
    """The launch template sets no network interface, so a public subnet would give the instance a public IP."""
    ssm = {
        "/pai-auto/base/vpc-id": VPC,
        "/pai-auto/artifacts/bucket": "gpu-bucket",
        "/pai-auto/base/private-subnet-ids": "subnet-0a,subnet-0b,subnet-0pub",
        "/pai-auto/datalake/bucket": "lake",
    }

    def run(subnets: str):
        env = _launch_env(tmp_path, HOME=str(tmp_path), FAKE_SSM=json.dumps(ssm), AWS_REGION="us-east-2")
        env["PYTHON"] = str(catalog_python(tmp_path / "fakebin"))
        r = subprocess.run(
            ["bash", str(ROOT / "bin/launch-alpamayo.sh"), "lt-0123456789abcdef0", subnets],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        return r, [c for c in (tmp_path / "aws.log").read_text().splitlines() if "run-instances" in c]

    r, runs = run("subnet-0b,subnet-0a")
    assert r.returncode == 0 and "LAUNCHED: i-0abc (p5.48xlarge @ subnet-0b)" in r.stdout, (r.stdout, r.stderr)
    assert len(runs) == 1 and "--subnet-id subnet-0b" in runs[0]
    # the RunId tag is the run ID; the folder is the default job's (alpamayo15)
    rid = r.stdout.split("RUN_ID=", 1)[1].split()[0]
    assert f"{{Key=RunId,Value={rid}}}" in runs[0] and "RUN_URI=s3://gpu-bucket/runs/stage=alpamayo15/" in r.stdout
    for bad in ("subnet-0pub", "subnet-0db", "subnet-0other"):  # listed but public; private but not listed; other VPC
        r, runs = run(f"subnet-0a,{bad}")
        assert r.returncode == 1 and not runs, (bad, r.stdout, r.stderr)
        assert f"ERROR: {bad} is not a PhysicalAiAutoBase private subnet" in r.stderr, r.stderr


# --- bin/preflight.sh "Network" against a fake aws ------------------------------------------------------------------
_PREFLIGHT_AWS = r"""
import json, os, sys
a = sys.argv[1:]
open(os.environ["FAKE_LOG"], "a").write(" ".join(a) + "\n")
if a == ["--version"]:
    print("aws-cli/2.15.0 Python/3.11"); sys.exit(0)
if a[:3] == ["configure", "get", "region"]:
    print("us-east-2"); sys.exit(0)
if a[:2] == ["sts", "get-caller-identity"]:
    print(f"arn:aws:sts::{os.environ['FAKE_ACCOUNT']}:assumed-role/Operator/me"); sys.exit(0)
if a[0] == "ec2" and a[1].startswith("describe-"):
    name = {"describe-vpcs": "vpcs", "describe-dhcp-options": "dhcp-options", "describe-subnets": "subnets",
            "describe-route-tables": "route-tables", "describe-nat-gateways": "nat-gateways",
            "describe-prefix-lists": "prefix-lists", "describe-vpc-endpoints": "vpc-endpoints",
            "describe-security-groups": "security-groups", "describe-network-acls": "network-acls",
            "describe-flow-logs": "flow-logs"}.get(a[1])
    if a[1] == "describe-vpc-attribute":
        name = {"enableDnsSupport": "dns-support", "enableDnsHostnames": "dns-hostnames"}[a[a.index("--attribute") + 1]]
    path = os.path.join(os.environ["FAKE_NET"], f"{name}.json")
    if name and os.path.exists(path):
        print(open(path).read()); sys.exit(0)
print("An error occurred (UnauthorizedOperation) when calling the operation", file=sys.stderr)
sys.exit(254)
"""


def _preflight(tmp_path, context: dict, data: dict | None = None, **env):
    """bin/preflight.sh in a copy, `context` as cdk.json, the fake aws answering from `data`; only Network is read."""
    repo = tmp_path / "repo"
    for rel in (
        "bin/preflight.sh",
        "bin/lib/checks.sh",
        "bin/lib/gpu_types.sh",
        "bin/lib/region.sh",
        "stacks/network.py",
        *CONFIG_FILES,
        *CLI_FILES,
    ):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text((ROOT / rel).read_text())
    (repo / "cdk.json").write_text(json.dumps({"app": "python3 app.py", "context": context}))
    net = tmp_path / "net"
    net.mkdir()
    for name, value in (data or {}).items():
        (net / f"{name}.json").write_text(json.dumps(value))
    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    write_exe(bindir, "aws", _PREFLIGHT_AWS, shebang=f"#!{sys.executable}\n")
    log = tmp_path / "aws.log"
    log.write_text("")
    r = subprocess.run(
        ["bash", str(repo / "bin/preflight.sh")],
        capture_output=True,
        text=True,
        timeout=120,
        env={
            "PATH": f"{bindir}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "REGION": "us-east-2",
            "FAKE_LOG": str(log),
            "FAKE_NET": str(net),
            "FAKE_ACCOUNT": ACCOUNT,
            **env,
        },
    )
    section = r.stdout.split("== Network\n", 1)[1].split("\n== ", 1)[0]
    return r, [ln.strip() for ln in section.splitlines() if ln.strip()], log.read_text().splitlines()


def test_preflight_skips_the_network_without_vpc_id(tmp_path):
    r, lines, calls = _preflight(tmp_path, {"@aws-cdk/core:checkSecretUsage": True})
    assert lines == [
        "SKIP  network: no [network] vpc_id in pai.toml, PhysicalAiAutoNetwork creates the VPC of each region"
    ], r.stdout
    assert not [c for c in calls if c.startswith("ec2 describe-vpc")]


def test_preflight_checks_the_attached_network_with_read_only_calls(tmp_path):
    r, lines, calls = _preflight(tmp_path, cfn.ATTACH_CONTEXT, _network())
    assert lines and all(ln.startswith("PASS") for ln in lines), lines
    assert any(f"VPC {VPC}: available" in ln for ln in lines) and any("SSM: ssm and ssmmessages" in ln for ln in lines)
    ec2 = [c for c in calls if c.startswith("ec2 ")]
    assert {c.split()[1] for c in ec2} == {
        "describe-vpcs",
        "describe-vpc-attribute",
        "describe-dhcp-options",
        "describe-subnets",
        "describe-route-tables",
        "describe-nat-gateways",
        "describe-prefix-lists",
        "describe-vpc-endpoints",
        "describe-security-groups",
        "describe-network-acls",
        "describe-flow-logs",
    }
    assert all("--region us-east-2" in c and "--output json" in c for c in ec2), ec2
    assert any(f"Name=subnet-id,Values={','.join(SUBNETS)}" in c for c in ec2)


def test_preflight_network_failures_reach_the_summary(tmp_path):
    data = _network(**{"route-tables.RouteTables.1.Routes": _route(GatewayId="igw-0abc")})
    data.pop("flow-logs")  # the call fails: a FAIL line, not a crash
    r, lines, _ = _preflight(tmp_path, cfn.ATTACH_CONTEXT, data)
    assert r.returncode == 4
    assert any(ln.startswith("FAIL") and "internet gateway igw-0abc" in ln for ln in lines), lines
    assert any(
        ln.startswith("FAIL") and "flow logs: ec2 describe call failed (An error occurred (Unauthorized" in ln
        for ln in lines
    ), lines
    r, lines, _ = _preflight(tmp_path / "x", cfn.ATTACH_CONTEXT, _network(), SRC_REGION="us-west-2")
    assert lines == ["FAIL  network: attach mode puts every stack in one VPC in us-east-2, but SRC_REGION=us-west-2"]
    r, lines, _ = _preflight(tmp_path / "y", {"vpcId": VPC})
    assert len(lines) == 1 and lines[0].startswith(
        "FAIL  pai.toml [network] (vpc_id / private_subnets): [network] vpc_id needs"
    ), lines


@pytest.mark.parametrize(
    "context,want",
    [
        ({}, "PASS  no NAT gateways\n"),
        (
            cfn.ATTACH_CONTEXT,
            f"PASS  no NAT gateways of this app (attach mode: the egress of {VPC} is not created by this app",
        ),
    ],
)
def test_status_labels_the_nat_gateways_in_attach_mode(tmp_path, context, want):
    """`status` counts the NAT gateways with the Project tags; in attach mode those are none by design."""
    repo = tmp_path / "repo"
    for rel in (
        "bin/status.sh",
        "bin/lib/checks.sh",
        "bin/lib/gpu_types.sh",
        "bin/lib/cost-tags.sh",
        "bin/lib/region.sh",
        "stacks/network.py",
        *CONFIG_FILES,
    ):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text((ROOT / rel).read_text())
    (repo / "cdk.json").write_text(json.dumps({"app": "python3 app.py", "context": context}))
    bindir = tmp_path / "fakebin"
    bindir.mkdir()
    write_exe(
        bindir,
        "aws",
        """case "$*" in
      "sts get-caller-identity"*) echo arn:aws:sts::123456789012:assumed-role/Operator/me ;;
      *"describe-nat-gateways"*) echo 0 ;;
      *"list-stacks"*) ;;
      *) exit 254 ;;
    esac
    """,
    )
    r = subprocess.run(
        ["bash", str(repo / "bin/status.sh")],
        capture_output=True,
        text=True,
        timeout=120,
        env={"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(tmp_path), "REGION": "us-east-2"},
    )
    assert want in r.stdout, r.stdout
