# ADR-001: No public IP for the GPU desktop, and DCV through an SSM port forward

**Status:** Accepted

## Context

The GPU desktop (`PhysicalAiAutoDesktop`, Amazon DCV) runs third-party code, and its role can read the artifacts
bucket and the NGC secret.

## Decision

- No GPU host is in a public subnet or has a public IP. The desktop has no key pair and no inbound rules, and allows
  egress on 443, 80 and NFS 2049 only.
- Operators reach DCV through `AWS-StartPortForwardingSession` (`pai desktop connect`), SSH through
  `AWS-StartSSHSession` (`pai desktop ssh`) and each web UI through its own forward (`pai desktop app`). IAM controls
  access with `ssm:StartSession`, and SSH also needs `ec2-instance-connect:SendSSHPublicKey`.
- DCV asks for a token (`--dcv-auth token`, the default). `pai desktop connect` reads the token from SSM, so the
  operator needs read access to it. With `--dcv-auth none`, any local process on either end can reach
  the session while the forward is open.
- When idle and at `--hours`, the desktop terminates, or stops with `--persist`
  ([desktop.md](../desktop.md#idle-and-hard-limits)).

## Consequences

- Operators need the AWS CLI and the Session Manager plugin. The forward carries TCP only, so DCV cannot use QUIC.
- The desktop must reach SSM and the DCV licence bucket. In your own VPC, SSM and S3 endpoints give that path
  ([network attach](../design/network-attach.md)).

## Alternatives considered

- **Ingress from an operator CIDR.** It exposes the desktop and needs upkeep of the CIDR and the keys.
- **DCV Connection Gateway or a load balancer.** It adds a public endpoint.
