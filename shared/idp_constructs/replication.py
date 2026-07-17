"""Shared S3 cross-region replication helper (§5.5).

Builds an IAM role + CfnBucket ReplicationConfiguration for source-side CRR.
"""
from __future__ import annotations

import aws_cdk as cdk
from aws_cdk import aws_iam as iam, aws_s3 as s3
from constructs import Construct


def build_replication_config(
    scope: Construct,
    source_bucket: s3.Bucket,
    destinations: list[dict[str, str]],
) -> tuple[iam.Role, s3.CfnBucket.ReplicationConfigurationProperty]:
    """Create an IAM role and replication config for S3 CRR.

    Args:
        scope: CDK construct scope.
        source_bucket: The L2 source bucket.
        destinations: List of ``{'bucket_arn': str, 'ssm_path': str}``.

    Returns:
        ``(role, replication_config)`` ready to assign to
        ``CfnBucket.replication_configuration``.
    """
    role = iam.Role(
        scope,
        "ReplicationRole",
        assumed_by=iam.ServicePrincipal("s3.amazonaws.com"),
        description="S3 CRR role for NCore output replication",
    )

    # Source permissions
    role.add_to_policy(iam.PolicyStatement(
        actions=["s3:GetReplicationConfiguration", "s3:ListBucket"],
        resources=[source_bucket.bucket_arn],
    ))
    role.add_to_policy(iam.PolicyStatement(
        actions=[
            "s3:GetObjectVersionForReplication",
            "s3:GetObjectVersionAcl",
            "s3:GetObjectVersionTagging",
        ],
        resources=[f"{source_bucket.bucket_arn}/*"],
    ))

    # Destination permissions
    dest_arns = [d["bucket_arn"] for d in destinations]
    dest_obj_arns = [f"{arn}/*" for arn in dest_arns]
    role.add_to_policy(iam.PolicyStatement(
        actions=["s3:ReplicateObject", "s3:ReplicateDelete", "s3:ReplicateTags"],
        resources=dest_obj_arns,
    ))

    # Build rules
    rules: list[s3.CfnBucket.ReplicationRuleProperty] = []
    for i, dest in enumerate(destinations):
        rules.append(s3.CfnBucket.ReplicationRuleProperty(
            id=f"repl-{i}",
            priority=i,
            status="Enabled",
            filter=s3.CfnBucket.ReplicationRuleFilterProperty(prefix=""),
            destination=s3.CfnBucket.ReplicationDestinationProperty(
                bucket=dest["bucket_arn"],
            ),
            delete_marker_replication=s3.CfnBucket.DeleteMarkerReplicationProperty(
                status="Enabled",
            ),
        ))

    config = s3.CfnBucket.ReplicationConfigurationProperty(
        role=role.role_arn,
        rules=rules,
    )
    return role, config
