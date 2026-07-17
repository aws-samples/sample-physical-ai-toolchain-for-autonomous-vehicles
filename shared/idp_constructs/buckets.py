"""Import-or-create helper for retained S3 buckets.

Buckets with RemovalPolicy.RETAIN survive `cdk destroy`. On a subsequent
deploy, CloudFormation tries to CREATE the bucket again (it is no longer in
any stack's state) and fails with "bucket already exists". This helper makes
deploys idempotent:

- Bucket exists in the account  -> import via Bucket.from_bucket_name()
  (no CFN resource is created; grants still work via identity policies)
- Bucket does not exist         -> create it as a regular CDK-managed bucket

The existence check runs at synth time via boto3. If the check cannot be
performed (no credentials, no network — e.g. unit tests), we default to
CREATE, which preserves the historical synth output.

Note: an imported bucket is NOT managed by the stack — properties like
versioning/encryption are not re-applied, and it is never deleted by CFN.
That is exactly the desired behavior for retained data buckets.
"""

from __future__ import annotations

from typing import Any

import aws_cdk.aws_s3 as s3
from aws_cdk import RemovalPolicy
from constructs import Construct


def bucket_exists(bucket_name: str, region: str) -> bool:
    """Synth-time check: does this bucket already exist in this account?

    Returns False on any failure (no creds, 404, etc.) so callers fall back
    to creating the bucket — the safe default for fresh accounts and tests.
    """
    try:
        import boto3
        from botocore.config import Config

        s3_client = boto3.client(
            "s3",
            region_name=region,
            config=Config(retries={"max_attempts": 2}, connect_timeout=5, read_timeout=10),
        )
        s3_client.head_bucket(Bucket=bucket_name)
        return True
    except Exception:
        return False


def import_or_create_bucket(
    scope: Construct,
    construct_id: str,
    *,
    bucket_name: str,
    region: str,
    **bucket_props: Any,
) -> s3.IBucket:
    """Return an existing bucket as an import, or create it if absent.

    Args:
        scope: CDK scope.
        construct_id: Logical ID for the construct.
        bucket_name: Fully resolved bucket name (must not contain unresolved
            CFN tokens — pass concrete account/region strings).
        region: Region used for the synth-time existence check.
        **bucket_props: Props forwarded to s3.Bucket() on the create path
            (removal_policy, encryption, versioned, ...).
    """
    if bucket_exists(bucket_name, region):
        return s3.Bucket.from_bucket_name(scope, construct_id, bucket_name)

    bucket_props.setdefault("removal_policy", RemovalPolicy.RETAIN)
    bucket_props.setdefault("auto_delete_objects", False)
    bucket_props.setdefault("block_public_access", s3.BlockPublicAccess.BLOCK_ALL)
    bucket_props.setdefault("encryption", s3.BucketEncryption.S3_MANAGED)
    return s3.Bucket(scope, construct_id, bucket_name=bucket_name, **bucket_props)
