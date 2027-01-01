"""The VPC of the stacks: PhysicalAiAutoNetwork's through the SSM contract (Shared), or an existing VPC (Attach:
-c vpcId / -c vpcPrivateSubnets). app.py, preflight and the CLI use the same parse(), so the rules live here only.

The top level imports the standard library only; run it with python3 -I (commands: main()). check prints, in attach
mode only, the VPC ID on line 1, then "<subnet-id> <az>" in list order. preflight prints "<PASS|WARN|FAIL>\t<message>"
lines and calls no AWS API (docs/design/network-attach.md).
"""

from __future__ import annotations

import ipaddress
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
KEYS = ("vpcId", "vpcPrivateSubnets")
VPC_ID_RE = re.compile(r"vpc-(?:[0-9a-f]{8}|[0-9a-f]{17})")
SUBNET_ID_RE = re.compile(r"subnet-(?:[0-9a-f]{8}|[0-9a-f]{17})")
AZ_NAME_RE = re.compile(r"(?P<region>[a-z]{2}(-gov)?-[a-z]+-\d)[a-z]")  # us-east-1e (no Local Zone names)
# Neptune and the ingest side need 2 AZs.
MIN_AZS = 2
# The AZ IDs that AgentCore Runtime V2 (ARM64) accepts in VPC mode: the regions in both AWS tables,
# https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-regions.html (V2, ARM64) and
# .../agentcore-vpc.html (the AZ IDs). AZ names map to other AZ IDs in each account, so preflight checks the AZ IDs.
AGENTCORE_VPC_AZ_IDS = {
    "us-east-1": ["use1-az1", "use1-az2", "use1-az4", "use1-az6"],
    "us-east-2": ["use2-az1", "use2-az2", "use2-az3"],
    "us-west-2": ["usw2-az1", "usw2-az2", "usw2-az3"],
    "ca-central-1": ["cac1-az1", "cac1-az2", "cac1-az4"],
    "sa-east-1": ["sae1-az1", "sae1-az2", "sae1-az3"],
    "eu-central-1": ["euc1-az1", "euc1-az2", "euc1-az3"],
    "eu-north-1": ["eun1-az1", "eun1-az2", "eun1-az3"],
    "eu-south-1": ["eus1-az1", "eus1-az2", "eus1-az3"],
    "eu-south-2": ["eus2-az1", "eus2-az2", "eus2-az3"],
    "eu-west-1": ["euw1-az1", "euw1-az2", "euw1-az3"],
    "eu-west-2": ["euw2-az1", "euw2-az2", "euw2-az3"],
    "eu-west-3": ["euw3-az1", "euw3-az2", "euw3-az3"],
    "ap-northeast-1": ["apne1-az1", "apne1-az2", "apne1-az4"],
    "ap-northeast-2": ["apne2-az1", "apne2-az2", "apne2-az3"],
    "ap-south-1": ["aps1-az1", "aps1-az2", "aps1-az3"],
    "ap-southeast-1": ["apse1-az1", "apse1-az2", "apse1-az3"],
    "ap-southeast-2": ["apse2-az1", "apse2-az2", "apse2-az3"],
    "ap-southeast-5": ["apse5-az1", "apse5-az2", "apse5-az3"],
    "ap-southeast-7": ["apse7-az1", "apse7-az2", "apse7-az3"],
}
DESIGN = "docs/design/network-attach.md"
# CDK warns that an imported subnet has no route table ID.
NO_ROUTE_TABLE_WARNING = "@aws-cdk/aws-ec2:noSubnetRouteTableId"


@dataclass(frozen=True)
class Attach:
    """The VPC ID and the (subnet ID, AZ name) pairs in settings order. A deployed stack accepts new pairs at the end
    only."""

    vpc_id: str
    subnets: tuple[tuple[str, str], ...]

    @property
    def subnet_ids(self) -> list[str]:
        return [s for s, _ in self.subnets]

    @property
    def azs(self) -> list[str]:
        return [az for _, az in self.subnets]

    @property
    def region(self) -> str:
        return AZ_NAME_RE.fullmatch(self.subnets[0][1])["region"]


@dataclass(frozen=True)
class Shared:
    """PhysicalAiAutoNetwork's VPC in the stack's Region. azs (one private subnet each) is known at synth; the IDs
    come from the SSM contract at deploy."""

    azs: tuple[str, ...]
    stack: object


def _absent(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def parse(vpc_id, subnets, region: str | None = None) -> Attach | None:
    """-c vpcId / -c vpcPrivateSubnets (<subnet-id>:<az>,…) -> Attach, or None without both keys.
    region: the CDK CLI Region, if known. A ValueError stops the synth."""
    if _absent(vpc_id) and _absent(subnets):
        return None
    if _absent(subnets):
        raise ValueError(
            f'[network] vpc_id needs [network] private_subnets = ["<subnet-id>:<az>", …] in pai.toml as well '
            f"(`infra network-context` prints both; {DESIGN})"
        )
    if _absent(vpc_id):
        raise ValueError(
            f'[network] private_subnets needs [network] vpc_id = "<vpc-id>" in pai.toml as well ({DESIGN})'
        )
    if not (isinstance(vpc_id, str) and VPC_ID_RE.fullmatch(vpc_id.strip())):
        raise ValueError(f"[network] vpc_id = {vpc_id!r}: expected vpc- and 8 or 17 lowercase hex digits")
    if not isinstance(subnets, str):
        raise ValueError(
            f"[network] private_subnets: expected one string <subnet-id>:<az>,… (got a JSON {type(subnets).__name__})"
        )
    pairs: list[tuple[str, str]] = []
    for item in (t.strip() for t in subnets.split(",")):
        if not item:
            continue
        sid, sep, az = (p.strip() for p in item.partition(":"))
        if not sep or not SUBNET_ID_RE.fullmatch(sid) or not AZ_NAME_RE.fullmatch(az):
            raise ValueError(
                f"[network] private_subnets: {item!r} is not <subnet-id>:<az> (subnet- and 8 or 17 lowercase "
                "hex digits, then an AZ name such as us-east-2a; Local Zones are not supported)"
            )
        pairs.append((sid, az))
    ids = [s for s, _ in pairs]
    if dup := sorted({s for s in ids if ids.count(s) > 1}):
        raise ValueError(f"[network] private_subnets: {', '.join(dup)} is listed more than once")
    azs = [az for _, az in pairs]
    if dup := sorted({az for az in azs if azs.count(az) > 1}):
        raise ValueError(
            f"[network] private_subnets: more than one subnet in {', '.join(dup)}: list one private subnet per "
            "AZ (S3 Files takes one mount target per AZ, and the stacks make one per listed subnet)"
        )
    if len(pairs) < MIN_AZS:
        raise ValueError(
            f"[network] private_subnets: list private subnets in {MIN_AZS} AZs or more (got {len(pairs)}; "
            "Neptune and the ingest side need two AZs)"
        )
    regions = sorted({AZ_NAME_RE.fullmatch(az)["region"] for az in azs})
    if len(regions) > 1:
        raise ValueError(
            f"[network] private_subnets: the AZs span regions ({', '.join(regions)}); a VPC is in one region"
        )
    if region and regions[0] != region:
        raise ValueError(
            f"[network] private_subnets: the AZs are in {regions[0]}, the CDK CLI region is {region} "
            "(set AWS_REGION and AWS_DEFAULT_REGION to the VPC's region, docs/multi-region.md)"
        )
    return Attach(vpc_id.strip(), tuple(pairs))


def check_gpu_regions(attach: Attach | None, gpu_regions: list[str | None]) -> None:
    """Refuse a GPU Region other than the VPC's in attach mode: a 2nd GPU Region would make its own VPC and NAT
    gateway. None in gpu_regions: the CLI Region, unknown at synth."""
    if attach is None:
        return
    named = [r for r in gpu_regions if r]
    if len(gpu_regions) > 1 or any(r != attach.region for r in named):
        raise ValueError(
            f"[network] vpc_id: attach mode runs in the VPC's region only ({attach.region}); [global] gpu_regions = "
            f"{','.join(r or '<CLI region>' for r in gpu_regions)} names another region. A second GPU "
            f"region would create its own VPC and NAT gateway (docs/organisation-rollout.md)"
        )


def vpc(scope, net: Attach | Shared):
    """The stack's VPC (construct ID "Vpc"), imported without a lookup so the synth needs no credentials. With
    Shared, the stack deploys after the network stack."""
    from aws_cdk import Annotations, Fn, Stack, aws_ec2 as ec2

    if isinstance(net, Attach):
        imported = ec2.Vpc.from_vpc_attributes(
            scope, "Vpc", vpc_id=net.vpc_id, availability_zones=net.azs, private_subnet_ids=net.subnet_ids
        )
    else:
        from stacks import ssm_contract

        Stack.of(scope).add_dependency(net.stack)
        ids = Fn.split(",", ssm_contract.read(scope, "network", "private-subnet-ids"), len(net.azs))
        imported = ec2.Vpc.from_vpc_attributes(
            scope,
            "Vpc",
            vpc_id=ssm_contract.read(scope, "network", "vpc-id"),
            availability_zones=list(net.azs),
            private_subnet_ids=ids,
        )
    Annotations.of(imported).acknowledge_warning(
        NO_ROUTE_TABLE_WARNING,
        "only PhysicalAiAutoNetwork creates gateway endpoints; no construct here reads the subnets' route tables",
    )
    return imported


# ---------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------
def cdk_json_context(path: Path | None = None) -> dict:
    """The effective settings (config.py), or the context of the cdk.json at path."""
    if path is None:
        return _config().effective(REPO)
    return json.loads(path.read_text()).get("context", {}) or {}


def _config():
    """stacks/config.py by path, because python3 -I does not put stacks/ on sys.path."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_pai_network_config", Path(__file__).with_name("config.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def from_cdk_json(region: str | None = None, path: Path | None = None) -> Attach | None:
    """The attach of the settings, checked as app.py checks it."""
    ctx = cdk_json_context(path)
    attach = parse(ctx.get(KEYS[0]), ctx.get(KEYS[1]), region or None)
    gpu = [r.strip() for r in str(ctx.get("gpuRegions") or "").split(",") if r.strip()] or [region or None]
    check_gpu_regions(attach, gpu)
    return attach


def dhcp_servers(vpc: dict, dhcp: dict) -> tuple[str | None, list[str], list[str]]:
    """(DHCP options ID, domain-name-servers, the servers that are not the Amazon resolver) of one VPC."""
    dhcp_id = vpc.get("DhcpOptionsId")
    sets = {d["DhcpOptionsId"]: d for d in dhcp.get("DhcpOptions") or []}
    servers = [
        val.get("Value")
        for c in (sets.get(dhcp_id) or {}).get("DhcpConfigurations") or []
        if c.get("Key") == "domain-name-servers"
        for val in c.get("Values") or []
    ]
    base2 = str(ipaddress.ip_network(vpc.get("CidrBlock", "0.0.0.0/32"), strict=False).network_address + 2)
    return dhcp_id, servers, [s for s in servers if s not in AMAZON_DNS | {base2}]


def context_lines(vpc_id: str, subnet_ids: list[str], described: dict, region: str | None = None) -> list[str]:
    """infra network-context: the [network] lines of pai.toml, subnets in AZ order. No default selection: the
    "private subnets" of a network can include other tiers."""
    by_id = {s["SubnetId"]: s for s in described.get("Subnets") or []}
    problems = []
    for sid in subnet_ids:
        s = by_id.get(sid)
        if s is None:
            problems.append(f"{sid}: not found in {vpc_id}")
        elif s.get("MapPublicIpOnLaunch"):
            problems.append(f"{sid}: maps public IPs on launch (a public subnet)")
        elif s.get("AssignIpv6AddressOnCreation"):
            problems.append(f"{sid}: assigns IPv6 addresses on creation")
    if problems:
        raise ValueError("; ".join(problems))
    pairs = sorted(((sid, by_id[sid]["AvailabilityZone"]) for sid in subnet_ids), key=lambda p: (p[1], p[0]))
    attach = parse(vpc_id, ",".join(f"{s}:{az}" for s, az in pairs), region)
    cfg = _config()

    def kv(key: str, value) -> str:
        return f"{cfg.BY_CTX[key].key} = {cfg.toml_value(value)}"

    return [
        f"[{cfg.BY_CTX[KEYS[0]].section}]",
        kv(KEYS[0], attach.vpc_id),
        kv(KEYS[1], [f"{s}:{az}" for s, az in attach.subnets]),
    ]


# ---------------------------------------------------------------------------------------------------------------
# Preflight P2-P13 (D9), from the <dir>/<name>.json files that bin/preflight.sh writes. A failed call leaves
# <name>.err instead.
# ---------------------------------------------------------------------------------------------------------------
AMAZON_DNS = {"AmazonProvidedDNS", "169.254.169.253"}
FREE_ADDRESSES_MIN = 32
# The buckets that the S3 endpoint policy must allow (D8)
S3_BUCKETS_NEEDED = (
    "the GPU and data lake buckets",
    "prod-<region>-starport-layer-bucket (ECR layers)",
    "dcv-license.<region> (DCV)",
    "the SSM agent's buckets",
    "the Amazon Linux repositories (ECS hosts)",
    "the public dataset buckets of data import (boreas, motional-nuscenes, argoverse, man-truckscenes; unsigned reads)",
)
PREFLIGHT_FILES = (
    "vpcs",
    "dns-support",
    "dns-hostnames",
    "dhcp-options",
    "subnets",
    "route-tables",
    "nat-gateways",
    "prefix-lists",
    "vpc-endpoints",
    "security-groups",
    "network-acls",
    "flow-logs",
)


def load_dir(d: Path) -> tuple[dict, dict]:
    """(<name> -> JSON, <name> -> error text)"""
    data, errors = {}, {}
    for name in PREFLIGHT_FILES:
        f, e = d / f"{name}.json", d / f"{name}.err"
        if f.is_file() and f.read_text().strip():
            data[name] = json.loads(f.read_text())
        else:
            errors[name] = (
                (e.read_text().strip().splitlines() or ["no answer"])[-1][:200] if e.is_file() else "no answer"
            )
    return data, errors


def _route_table(tables: list[dict], subnet_id: str) -> dict | None:
    """The explicit association, else the VPC's main table."""
    for t in tables:
        if any(a.get("SubnetId") == subnet_id for a in t.get("Associations") or []):
            return t
    return next((t for t in tables if any(a.get("Main") for a in t.get("Associations") or [])), None)


def _egress(table: dict | None, nats: dict[str, dict]) -> tuple[str, str]:
    """(PASS|WARN|FAIL, description) of the 0.0.0.0/0 route."""
    if table is None:
        return "FAIL", "no route table"
    default = [r for r in table.get("Routes") or [] if r.get("DestinationCidrBlock") == "0.0.0.0/0"]
    if not default:
        return "FAIL", (
            f"{table['RouteTableId']} has no 0.0.0.0/0 route: no egress (Hugging Face, PyPI, GitHub, NGC; "
            "AWS Batch needs external access to the Batch and ECS endpoints)"
        )
    r = default[0]
    if r.get("State") != "active":
        return "FAIL", f"{table['RouteTableId']}: the 0.0.0.0/0 route is {r.get('State')}"
    gw = r.get("GatewayId") or ""
    if nat_id := r.get("NatGatewayId"):
        nat = nats.get(nat_id)
        if nat is None:
            return "FAIL", f"0.0.0.0/0 -> {nat_id}, which describe-nat-gateways does not list in the VPC"
        if nat.get("State") != "available":
            return "FAIL", f"0.0.0.0/0 -> {nat_id} ({nat.get('State')})"
        if nat.get("ConnectivityType", "public") == "private":
            return "WARN", (
                f"0.0.0.0/0 -> private NAT gateway {nat_id}: egress depends on its next hop (transit or "
                "virtual private gateway), which preflight does not see"
            )
        return "PASS", f"0.0.0.0/0 -> NAT gateway {nat_id}"
    if tgw := r.get("TransitGatewayId"):
        return "PASS", f"0.0.0.0/0 -> transit gateway {tgw}"
    if core := r.get("CoreNetworkArn"):
        return "PASS", f"0.0.0.0/0 -> Cloud WAN core network {core}"
    if gw.startswith("vpce-") or r.get("VpcEndpointId"):
        return "PASS", f"0.0.0.0/0 -> firewall or Gateway Load Balancer endpoint {gw or r['VpcEndpointId']}"
    if eni := r.get("NetworkInterfaceId") or r.get("InstanceId"):
        return "PASS", f"0.0.0.0/0 -> appliance {eni}"
    if gw.startswith("igw-"):
        return "FAIL", f"0.0.0.0/0 -> internet gateway {gw}: a public subnet (ADR-001: no host in a public subnet)"
    target = gw or next((v for k, v in r.items() if k.endswith("Id") and k != "DestinationPrefixListId" and v), "?")
    return "WARN", f"0.0.0.0/0 -> {target}: egress through it is not checked"


def _full_access(policy: str | dict | None) -> bool:
    if not policy:
        return True
    doc = json.loads(policy) if isinstance(policy, str) else policy
    sts = doc.get("Statement") or []
    sts = sts if isinstance(sts, list) else [sts]

    def star(v) -> bool:
        return v == "*" or v == ["*"] or v == {"AWS": "*"} or v == {"AWS": ["*"]}

    return not any(s.get("Effect") == "Deny" for s in sts) and any(
        s.get("Effect") == "Allow"
        and star(s.get("Principal", "*"))
        and star(s.get("Action"))
        and star(s.get("Resource"))
        and not s.get("Condition")
        for s in sts
    )


def _allows_443(perm: dict) -> bool:
    p = str(perm.get("IpProtocol"))
    return p == "-1" or (p in ("tcp", "6") and perm.get("FromPort", 0) <= 443 <= perm.get("ToPort", 65535))


def _endpoint_reach(ep: dict, groups: dict[str, dict], subnet_cidrs: dict[str, str]) -> tuple[str, str]:
    """Do the groups of an interface endpoint with private DNS accept 443 from each subnet?"""
    name = ep.get("ServiceName", "?").rsplit(".", 1)[-1]
    label = f"{name} endpoint {ep.get('VpcEndpointId')}"
    perms = [
        p
        for g in ep.get("Groups") or []
        for p in (groups.get(g.get("GroupId")) or {}).get("IpPermissions") or []
        if _allows_443(p)
    ]
    cidrs = [
        ipaddress.ip_network(r["CidrIp"], strict=False)
        for p in perms
        for r in p.get("IpRanges") or []
        if r.get("CidrIp")
    ]
    missing = [
        sid
        for sid, c in subnet_cidrs.items()
        if not any(ipaddress.ip_network(c).subnet_of(n) for n in cidrs if n.version == 4)
    ]
    if not missing:
        return "PASS", f"{label}: 443 from every listed subnet"
    refs = [g.get("GroupId") for p in perms for g in p.get("UserIdGroupPairs") or []] + [
        pl.get("PrefixListId") for p in perms for pl in p.get("PrefixListIds") or []
    ]
    if refs:
        return "WARN", (
            f"{label}: no IPv4 rule on 443 covers {', '.join(missing)}; only {', '.join(sorted(set(refs)))} "
            "(a group reference admits only that group's hosts; check that the stacks' groups are allowed)"
        )
    return "FAIL", (
        f"{label}: its security groups allow no 443 from {', '.join(missing)}; with private DNS the service "
        "name resolves to the endpoint for the whole VPC, so the hosts cannot reach that service"
    )


def _nacl_open(acl: dict) -> bool:
    """True if each direction has an allow-all rule with only allow rules before it (a narrow deny still stops
    traffic)."""
    for egress in (False, True):
        rules = sorted(
            (e for e in acl.get("Entries") or [] if bool(e.get("Egress")) == egress and e.get("CidrBlock")),
            key=lambda e: e.get("RuleNumber", 32767),
        )
        for e in rules:
            if e.get("RuleAction") != "allow":
                return False
            if e.get("CidrBlock") == "0.0.0.0/0" and str(e.get("Protocol")) == "-1":
                break
        else:
            return False
    return True


def _private_dns_in_vpc(ep: dict) -> bool:
    """An interface endpoint whose private DNS answers in the VPC. With "private DNS only for inbound endpoints", S3
    lookups use the gateway endpoint route."""
    return (
        ep.get("VpcEndpointType") == "Interface"
        and bool(ep.get("PrivateDnsEnabled"))
        and not (ep.get("DnsOptions") or {}).get("PrivateDnsOnlyForInboundResolverEndpoint")
    )


def preflight(attach: Attach, data: dict, errors: dict, region: str, account: str) -> list[tuple[str, str]]:
    """Checks P2-P13 of D9 -> [(PASS|WARN|FAIL, message)]."""
    out: list[tuple[str, str]] = []
    add = lambda level, msg: out.append((level, msg))  # noqa: E731

    def failed(name: str, what: str) -> bool:
        if name in errors:
            add("FAIL", f"{what}: ec2 describe call failed ({errors[name]})")
            return True
        return False

    # P2: VPC
    if failed("vpcs", f"VPC {attach.vpc_id}"):
        return out
    vpcs = data["vpcs"].get("Vpcs") or []
    if not vpcs:
        add("FAIL", f"VPC {attach.vpc_id} not found in {region}")
        return out
    v = vpcs[0]
    if v.get("OwnerId") != account:
        add(
            "FAIL",
            f"VPC {attach.vpc_id} is owned by {v.get('OwnerId')}, not by this account: a VPC shared from another "
            "account is an organisation item (docs/organisation-rollout.md, shared VPC across accounts)",
        )
        return out
    if v.get("State") != "available":
        add("FAIL", f"VPC {attach.vpc_id}: {v.get('State')}")
    else:
        add("PASS", f"VPC {attach.vpc_id}: available, owned by this account, {v.get('CidrBlock')}")
    # P3: DNS
    for name, attr, key in (
        ("dns-support", "enableDnsSupport", "EnableDnsSupport"),
        ("dns-hostnames", "enableDnsHostnames", "EnableDnsHostnames"),
    ):
        if not failed(name, attr):
            on = (data[name].get(key) or {}).get("Value")
            add(
                "PASS" if on else "FAIL",
                f"{attr} {'true' if on else 'false'}"
                + ("" if on else " (interface endpoints' private DNS, Neptune and the hosts' names need it)"),
            )
    # P4: DHCP options. The security groups allow out only 443, 80 and 2049: they do not filter the Amazon DNS, but
    # block any other DNS server.
    if not failed("dhcp-options", "DHCP options"):
        dhcp_id, servers, custom = dhcp_servers(v, data["dhcp-options"])
        if custom:
            add(
                "FAIL",
                f"DHCP options {dhcp_id}: DNS server {', '.join(custom)} is not the Amazon resolver; the stacks' "
                "security groups allow only 443 / 80 / 2049 out, so lookups to it time out (keep AmazonProvidedDNS "
                "and use Route 53 Resolver rules; the network's own DNS servers: docs/organisation-rollout.md)",
            )
        elif not servers:
            add(
                "WARN",
                f"DHCP options {dhcp_id or 'none'}: no domain-name-servers; the hosts may get no DNS server "
                "(associate a set with AmazonProvidedDNS)",
            )
        else:
            add("PASS", f"DHCP options {dhcp_id}: {', '.join(servers)}")
    # P5 / P6 / P11 / P13: subnets
    by_id = {} if failed("subnets", "subnets") else {s["SubnetId"]: s for s in data["subnets"].get("Subnets") or []}
    cidrs: dict[str, str] = {}
    for sid, az in attach.subnets:
        if "subnets" in errors:
            break
        s = by_id.get(sid)
        if s is None:
            add("FAIL", f"{sid}: not found in {region}")
            continue
        if s.get("VpcId") != attach.vpc_id:
            add("FAIL", f"{sid}: in {s.get('VpcId')}, not in {attach.vpc_id}")
            continue
        cidrs[sid] = s.get("CidrBlock", "0.0.0.0/32")
        tags = {t.get("Key"): t.get("Value") for t in s.get("Tags") or []}
        name = f" {tags['Name']}" if tags.get("Name") else ""
        if s.get("State") != "available" or s.get("AvailabilityZone") != az:
            add("FAIL", f"{sid}{name}: {s.get('State')} in {s.get('AvailabilityZone')} (pai.toml lists {az})")
        else:
            add(
                "PASS",
                f"{sid}{name}: available in {az} (AZ ID {s.get('AvailabilityZoneId')}, for [tools.cache] skip_azs), "
                f"{s.get('CidrBlock')}",
            )
        if s.get("MapPublicIpOnLaunch") or s.get("AssignIpv6AddressOnCreation"):
            what = " and ".join(
                w
                for w, on in (
                    ("maps public IPs", s.get("MapPublicIpOnLaunch")),
                    ("assigns IPv6 addresses", s.get("AssignIpv6AddressOnCreation")),
                )
                if on
            )
            add("FAIL", f"{sid}: {what} on launch (ADR-001; every group of the stacks allows IPv4 egress only)")
        else:
            add("PASS", f"{sid}: no public or IPv6 address on launch")
        if s.get("AvailableIpAddressCount", FREE_ADDRESSES_MIN) < FREE_ADDRESSES_MIN:
            add(
                "WARN",
                f"{sid}: {s.get('AvailableIpAddressCount')} free addresses (Batch hosts, Fargate tasks, Lambda, "
                "Neptune interfaces, mount targets and runners share them)",
            )
        # P13: no tag is required; report only a CDK or EKS tag that marks the subnet public or isolated.
        kind = tags.get("aws-cdk:subnet-type")
        if kind == "Public" or tags.get("kubernetes.io/role/elb") == "1":
            add(
                "FAIL",
                f"{sid}: tagged as a public subnet ({'aws-cdk:subnet-type=Public' if kind == 'Public' else 'kubernetes.io/role/elb=1'})",
            )
        elif kind and kind != "Private":
            add("WARN", f"{sid}: tagged aws-cdk:subnet-type={kind} (a subnet without egress, if the tag holds)")
    # P7 / P8: routes
    tables = [] if failed("route-tables", "route tables") else data["route-tables"].get("RouteTables") or []
    nats = (
        {}
        if failed("nat-gateways", "NAT gateways")
        else {n["NatGatewayId"]: n for n in data["nat-gateways"].get("NatGateways") or []}
    )
    endpoints = (
        []
        if failed("vpc-endpoints", "VPC endpoints")
        else [e for e in data["vpc-endpoints"].get("VpcEndpoints") or [] if e.get("State", "").lower() == "available"]
    )
    by_vpce = {e.get("VpcEndpointId"): e for e in endpoints}
    s3_pl = (
        None
        if failed("prefix-lists", "S3 prefix list")
        else next(
            (
                p.get("PrefixListId")
                for p in data["prefix-lists"].get("PrefixLists") or []
                if p.get("PrefixListName") == f"com.amazonaws.{region}.s3"
            ),
            None,
        )
    )
    s3_service = f"com.amazonaws.{region}.s3"
    s3_interface = [e for e in endpoints if e.get("ServiceName") == s3_service and _private_dns_in_vpc(e)]
    # Without the subnets and route tables, neither egress nor the SSM path is checked.
    judged = bool(tables) and bool(cidrs)
    egress_ok = judged
    for sid in cidrs if tables else []:
        t = _route_table(tables, sid)
        level, msg = _egress(t, nats)
        egress_ok &= level != "FAIL"
        add(level, f"{sid} egress: {msg}")
        gw = next(
            (
                r.get("GatewayId")
                for r in (t or {}).get("Routes") or []
                if s3_pl
                and r.get("DestinationPrefixListId") == s3_pl
                and str(r.get("GatewayId", "")).startswith("vpce-")
                and r.get("State") == "active"
            ),
            None,
        )
        if gw:
            add("PASS", f"{sid} S3: gateway endpoint {gw}")
            ep = by_vpce.get(gw)
            if ep is not None and not _full_access(ep.get("PolicyDocument")):
                add(
                    "WARN",
                    f"S3 gateway endpoint {gw}: its policy is not full access; it must allow "
                    f"{', '.join(S3_BUCKETS_NEEDED)}",
                )
        elif s3_interface:
            add("PASS", f"{sid} S3: interface endpoint {s3_interface[0].get('VpcEndpointId')} with private DNS")
        elif level != "FAIL":
            add(
                "WARN",
                f"{sid} S3: through the default route only (per-GB egress charges on tens of GB per run; an S3 "
                "gateway endpoint on its route table avoids them)",
            )
        else:
            add("FAIL", f"{sid} S3: no route (no S3 gateway or interface endpoint, no egress)")
    # P9: interface endpoint reach, and the SSM path
    groups = (
        {}
        if failed("security-groups", "security groups")
        else {g["GroupId"]: g for g in data["security-groups"].get("SecurityGroups") or []}
    )
    private_dns = [e for e in endpoints if _private_dns_in_vpc(e)]
    if cidrs and "security-groups" not in errors:
        for ep in private_dns:
            add(*_endpoint_reach(ep, groups, cidrs))
    names = {e.get("ServiceName", "").rsplit(".", 1)[-1] for e in private_dns}
    ssm = sorted(names & {"ssm", "ssmmessages"})
    if len(ssm) == 2:
        add("PASS", "SSM: ssm and ssmmessages interface endpoints with private DNS (reachability above)")
    elif "vpc-endpoints" in errors or not judged:
        pass  # a FAIL above gives the reason
    elif egress_ok:
        if ssm:
            add("WARN", f"SSM: only the {ssm[0]} endpoint; the other service goes through the default route")
        else:
            add(
                "PASS",
                "SSM: no ssm / ssmmessages endpoints; Session Manager and the agents go through the egress above",
            )
    else:
        add(
            "FAIL",
            f"SSM: {f'only the {ssm[0]} endpoint' if ssm else 'no ssm / ssmmessages endpoints'} and no egress: "
            "Session Manager cannot reach the hosts",
        )
    # P10: network ACLs
    if not failed("network-acls", "network ACLs"):
        for acl in data["network-acls"].get("NetworkAcls") or []:
            on = sorted(a.get("SubnetId") for a in acl.get("Associations") or [] if a.get("SubnetId") in cidrs)
            if on and not _nacl_open(acl):
                add(
                    "WARN",
                    f"network ACL {acl.get('NetworkAclId')} on {', '.join(on)} is not allow-all: it must allow "
                    "443 / 80 out, the ephemeral ports "
                    "in and 2049 between the listed subnets",
                )
    # P12: flow logs (this app makes none in attach mode)
    if not failed("flow-logs", "flow logs"):
        ids = {attach.vpc_id, *attach.subnet_ids}
        logs = [f for f in data["flow-logs"].get("FlowLogs") or [] if f.get("ResourceId") in ids]
        if logs:
            add("PASS", f"flow logs: {', '.join(sorted({f.get('ResourceId') for f in logs}))}")
        else:
            add("WARN", f"no flow log on {attach.vpc_id} or the listed subnets (the stacks add none in attach mode)")
    return out


def _documents(text: str) -> dict:
    """Merges a stream of describe-* JSON answers into one dict (each call has its own keys)."""
    out, dec = {}, json.JSONDecoder()
    rest = text.strip()
    while rest:
        doc, end = dec.raw_decode(rest)
        out.update(doc)
        rest = rest[end:].lstrip()
    return out


def main(argv: list[str]) -> int:
    cmd, args = (argv[0], argv[1:]) if argv else ("", [])
    try:
        if cmd == "check" and len(args) <= 1:
            attach = from_cdk_json(args[0] if args else None)
            if attach:
                print(attach.vpc_id)
                for sid, az in attach.subnets:
                    print(f"{sid} {az}")
            return 0
        if cmd == "context" and len(args) in (2, 3):
            described = _documents(sys.stdin.read())
            ids = [s.strip() for s in args[1].split(",") if s.strip()]
            print("\n".join(context_lines(args[0], ids, described, args[2] if len(args) == 3 else None)))
            return 0
        if cmd == "agentcore-azs" and len(args) == 1:
            if args[0] not in AGENTCORE_VPC_AZ_IDS:
                return 1
            print(" ".join(AGENTCORE_VPC_AZ_IDS[args[0]]))
            return 0
        if cmd == "preflight" and len(args) == 3:
            attach = from_cdk_json(args[1])
            if attach is None:
                return 0
            data, errors = load_dir(Path(args[0]))
            for level, msg in preflight(attach, data, errors, args[1], args[2]):
                print(f"{level}\t{msg}")
            return 0
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    print(
        "usage: network.py check [<region>] | context <vpc-id> <subnet-id>,… [<region>] < describe-subnets.json | "
        "preflight <dir> <region> <account> | agentcore-azs <region>",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
