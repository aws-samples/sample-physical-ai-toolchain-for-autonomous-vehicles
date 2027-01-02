# Design: attach the stacks to an existing VPC (`pai.toml` `[network]`)

This record covers attach mode: with `vpc_id` and `private_subnets` in `[network]`, the stacks use an existing VPC in
place of `PhysicalAiAutoNetwork`. Choose the mode before the first deploy (D12). For your organisation's part, see
[the rollout items](../organisation-rollout.md#hardening-with-an-existing-vpc-network).

## Design

### D1. One region, every stack

`parse()` (`stacks/network.py`) requires one subnet per AZ, in two AZs or more, because S3 Files allows one mount
target per AZ and Neptune needs two AZs. `check_gpu_regions()` refuses any GPU region other than the VPC's: another
region would create its own VPC and NAT gateway.

### D3. What each stack creates in attach mode

`PhysicalAiAutoNetwork` is not created. The other stacks create their usual resources in the listed subnets. They
import the VPC from the listed IDs, so the synth needs no lookup and no credentials.

### D5. Security groups

Inbound rules name a group of the stacks, never a CIDR, because the stacks do not know the VPC's CIDRs and other
workloads share them. No group has a DNS rule, because groups do not filter the Amazon resolver (P4).

### D6. Launch IAM

IAM lets the launchers run instances only in the contract's subnets, never by VPC: the launch templates name no network
interface, so a `public-nat` subnet of the created VPC gives a public IP, and an attached VPC has other tiers.

### D7. Launch subnets

The launchers take the contract's subnets only, and skip one that maps public IPs or assigns IPv6, because an existing
VPC's settings can change. A stack without the contract key falls back to the `aws-cdk:subnet-type=Private` tag, so
deploy every stack after you attach.

### D8. Network needs

Each listed subnet needs egress on 443 and 80, never through an internet gateway, to the P14 hosts (`TARGETS` in
`containers/preflight_check/handler.py`) and their redirects, the Ubuntu archives, `public.ecr.aws` and the AWS APIs
without an endpoint. `pai data import tartan` also needs TCP 8080. A restrictive S3 endpoint policy must allow
`S3_BUCKETS_NEEDED`. Without an S3 endpoint, run data bills per GB as egress.

### D9. `pai preflight`

`pai preflight` reads the attached network. A WARN marks what a describe call cannot judge. P14 tries the path.
Without `vpc_id`, P1 to P13 give one `SKIP`.

- P1. Settings parse, and `--region` equals `--src-region`.
- P2. VPC available, own account.
- P3. DNS support and hostnames on.
- P4. DHCP names only the Amazon resolver.
- P5. Subnets available in their AZs.
- P6. No public IP or IPv6.
- P7. Default route active, not an internet gateway.
- P8. S3 through an endpoint (WARN: default route only).
- P9. Interface endpoints allow 443, and SSM is reachable.
- P10. Network ACLs allow all (WARN).
- P11. 32 free addresses per subnet (WARN).
- P12. Flow logs (WARN).
- P13. No subnet tagged public.
- P14. `PreflightCheck`, after `PhysicalAiAutoBase`, reaches the download hosts and checks `HfToken` and `NgcApiKey`.

### D10. `pai infra network-context`

`pai infra network-context --vpc-id <vpc-id> --subnets <subnet-id>,…` prints the `[network]` lines in AZ order. It
selects nothing by default, because an existing VPC's private subnets can include other tiers.

### D11. The deploy guard

`pai infra deploy` stops when the mode or VPC differs from the deployed stacks, the subnet list changes other than by
an append, or the list grew and it names stacks, because a deploy in the wrong mode replaces every network-bound
resource. `bin/deploy.sh` refuses the keys as `-c` flags, and a hand-run `npx cdk deploy` skips the guard.

### D12. Switching is a teardown

To switch, copy the data, tear down ([teardown.md](../teardown.md)), check that it finished, and deploy again. An
update in place fails half way, because CloudFormation creates each new mount target first and S3 Files allows one per
AZ. Mount targets follow the list position, so only an append is safe.

### D13. Outside the network

`PhysicalAiAutoHyperPod`, the CodeBuild of `PhysicalAiAutoCacheFill` and `PhysicalAiAutoLakeCacheFill`, and the
Lambdas outside a VPC do not use the attached network, and skip the organisation's egress.

### D15. What bills

The app creates no NAT gateway, EIP, flow-log group or S3 endpoint. Egress bills on the organisation's
network ([cost model](../cost-model.md#nat-data-and-caches)).

## Checks after deployment

On a test VPC, `pai preflight` passes, `pai infra diff` shows no VPC or NAT gateway, and no host has a public IP.
Batch hosts register with ECS, mount targets are `available` and `pai desktop connect` works. `pai infra teardown`
leaves the VPC.
