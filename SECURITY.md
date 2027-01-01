# Security

## Reporting a security issue

If you discover a potential security issue in this project, notify AWS Security through the
[vulnerability reporting page](https://aws.amazon.com/security/vulnerability-reporting/) or by email to
[aws-security@amazon.com](mailto:aws-security@amazon.com). Do not open a public GitHub issue, and do not put the
details in a pull request or a commit message until AWS Security clears the issue.

In a report about this sample, include:

- the part of the repository: a stack, a `pai.toml` setting, a script, the `pai` CLI or the local UI
- what an attacker can do, and what they need first, for example credentials in the account or access to the desktop
- the steps that show the problem

Remove secrets, tokens, AWS account IDs, account ARNs, internal hostnames, run IDs and instance IDs from the report.
Do not attach outputs derived from the NVIDIA PhysicalAI-AV datasets. They are NVIDIA Confidential Information.

Report a vulnerability in NVIDIA software itself, not in how this repository uses it, to
[NVIDIA Product Security (PSIRT)](https://www.nvidia.com/en-us/security/).

## The security design

This repository is sample code for a single operator in one AWS account. For the hardening that an organisation must
add before it uses the pipeline, see [Security hardening](docs/organisation-rollout.md#security-hardening).
