"""The settings that every data bucket of the storage stacks shares. The bucket policies are kept on a stack delete,
as the buckets are: else the delete would remove the deny and TLS policies of the buckets that it keeps."""

from __future__ import annotations

from aws_cdk import Aws, Duration, RemovalPolicy, Stack, aws_iam as iam, aws_kms as kms, aws_s3 as s3
from constructs import Construct

from stacks.constants import BUCKET_NAME, BUCKET_NAMESPACE
from stacks.context import ctx_bool

PII_TAG = "pai-pii"  # a missing tag means unredacted


def _gate(scope: Construct, name: str) -> bool:
    """A boolean -c gate as app.py reads it (a missing value is off)."""
    return ctx_bool(scope.node.try_get_context, name, False)


def lake_read_condition(scope: Construct) -> dict | None:
    """The condition on s3:GetObject of the lake clips/ for compute roles. None by default, so a customer's own data
    reads out of the box. -c anonymise refuses an unredacted clip, -c piiStrictReads an untagged one too
    (docs/design/s3-layout.md)."""
    from stacks.layout import PII_READABLE, PII_TAG as tag

    key = f"s3:ExistingObjectTag/{tag}"
    if _gate(scope, "piiStrictReads"):
        return {"StringEquals": {key: list(PII_READABLE)}}
    if _gate(scope, "anonymise"):
        return {"StringNotEquals": {key: "unredacted"}}
    return None


LAKE_CLIPS = "clips/*"
LAKE_CLIP_VIDEOS = "clips/*.mp4"  # the clip videos, whose class tag the captions take


def lake_clips_read(scope: Construct, bucket_arn: str, sid: str | None = None) -> iam.PolicyStatement:
    """s3:GetObject of the data lake clips/* with lake_read_condition. Use it, not bucket.grant_read, which gives
    GetObject* (older versions too) without the condition. clips.json, done/ and *.tags.json have the class none, so
    they stay readable in every mode. The caller adds its list and KMS grants."""
    cond = lake_read_condition(scope)
    return iam.PolicyStatement(
        sid=sid,
        actions=["s3:GetObject"],
        resources=[f"{bucket_arn}/{LAKE_CLIPS}"],
        **({"conditions": cond} if cond else {}),
    )


def lake_clip_class_read(bucket_arn: str, sid: str | None = None) -> iam.PolicyStatement:
    """s3:GetObjectTagging of the clip videos only, for the caption writers: a caption gets its clip's pai-pii class,
    and an unreadable tag gives unredacted (caption.py clip_class). A GetObject of clips/* does not give the tags."""
    return iam.PolicyStatement(sid=sid, actions=["s3:GetObjectTagging"], resources=[f"{bucket_arn}/{LAKE_CLIP_VIDEOS}"])


# From the create date. Other days come from stacks/layout.py LIFECYCLE_DEFAULTS: tests/test_storage.py checks that
# the stacks write no literal number of days.
NOW = Duration.days(0)


def tidy(noncurrent_days: int, abort_days: int) -> s3.LifecycleRule:
    """The whole bucket. Incomplete multipart uploads abort, as a Spot interruption can leave a large upload that bills
    but does not show in a list. Expired-delete-marker and multipart rules cannot have tag filters, so this
    rule has none."""
    return s3.LifecycleRule(
        id="tidy",
        noncurrent_version_expiration=Duration.days(noncurrent_days),
        expired_object_delete_marker=True,
        abort_incomplete_multipart_upload_after=Duration.days(abort_days),
    )


def data_rule(prefix: str, expire_days: int | None = None) -> s3.LifecycleRule:
    """Intelligent-Tiering from the create date (objects under 128 KB stay in Frequent Access), and an optional
    expiry."""
    return s3.LifecycleRule(
        id=f"data-{prefix.strip('/').replace('/', '-')}",
        prefix=prefix,
        transitions=[s3.Transition(storage_class=s3.StorageClass.INTELLIGENT_TIERING, transition_after=NOW)],
        expiration=Duration.days(expire_days) if expire_days else None,
    )


def expire(prefix: str, days: int) -> s3.LifecycleRule:
    return s3.LifecycleRule(
        id=f"expire-{prefix.strip('/').replace('/', '-')}", prefix=prefix, expiration=Duration.days(days)
    )


def noncurrent(prefix: str, days: int) -> s3.LifecycleRule:
    return s3.LifecycleRule(
        id=f"noncurrent-{prefix.strip('/').replace('/', '-')}",
        prefix=prefix,
        noncurrent_version_expiration=Duration.days(days),
    )


def unredacted(prefixes: tuple[str, ...], days: int | None) -> list[s3.LifecycleRule]:
    """Unredacted copies expire after -c rawRetentionDays (none while the raw data is kept). A lifecycle age counts from
    each object's creation, so a copy made later lives that much longer."""
    return (
        [
            s3.LifecycleRule(
                id=f"unredacted-{p.strip('/').replace('/', '-')}",
                prefix=p,
                tag_filters={PII_TAG: "unredacted"},
                expiration=Duration.days(days),
            )
            for p in prefixes
        ]
        if days
        else []
    )


def grant_list_versions(bucket: s3.IBucket, role: iam.IGrantable, prefixes: list[str]) -> None:
    """s3:ListBucketVersions on the grant_put prefixes only: the end of a run tags each version of its folder
    (scripts/run_catalog.py tag_run)."""
    role.grant_principal.add_to_principal_policy(
        iam.PolicyStatement(
            actions=["s3:ListBucketVersions"],
            resources=[bucket.bucket_arn],
            conditions={"StringLike": {"s3:prefix": list(prefixes)}},
        )
    )
    deny_list_versions(bucket, role, prefixes)


def deny_list_versions(bucket: s3.IBucket, role: iam.IGrantable, prefixes: list[str] | None = None) -> None:
    """Deny s3:ListBucketVersions outside prefixes (None: everywhere). bucket.grant_read allows s3:List* with no
    condition, so without it a role reads the old content of the prefixes that it reads. A request without a prefix
    matches the deny too, as a negated condition matches when its key is absent."""
    role.grant_principal.add_to_principal_policy(
        iam.PolicyStatement(
            effect=iam.Effect.DENY,
            actions=["s3:ListBucketVersions"],
            resources=[bucket.bucket_arn],
            conditions={"StringNotLike": {"s3:prefix": list(prefixes)}} if prefixes else None,
        )
    )


def deny_sse_c(bucket: s3.IBucket) -> None:
    """Deny SSE-C writes in the bucket policy: a writer must not overwrite the current version with a key that the
    owner cannot read."""
    bucket.add_to_resource_policy(
        iam.PolicyStatement(
            sid="DenySseCWrites",
            effect=iam.Effect.DENY,
            principals=[iam.AnyPrincipal()],
            actions=["s3:PutObject"],
            resources=[bucket.arn_for_objects("*")],
            conditions={"Null": {"s3:x-amz-server-side-encryption-customer-algorithm": "false"}},
        )
    )


def _namespace(bucket: s3.Bucket) -> None:
    # The pinned aws-cdk-lib has no property for the account regional namespace
    bucket.node.default_child.add_property_override("BucketNamespace", BUCKET_NAMESPACE)


def access_log_bucket(scope: Construct, cid: str, purpose: str, days: int) -> s3.Bucket:
    """The server access logs of one data bucket (SSE-S3), which expire after `days`. An audit that needs more keeps a
    copy or uses CloudTrail data events (docs/organisation-rollout.md)."""
    b = s3.Bucket(
        scope,
        cid,
        bucket_name=BUCKET_NAME.format(purpose=purpose, account=Aws.ACCOUNT_ID, region=Aws.REGION),
        encryption=s3.BucketEncryption.S3_MANAGED,
        block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
        object_ownership=s3.ObjectOwnership.BUCKET_OWNER_ENFORCED,
        enforce_ssl=True,
        lifecycle_rules=[s3.LifecycleRule(expiration=Duration.days(days))],
        removal_policy=RemovalPolicy.RETAIN,
    )
    _namespace(b)
    return b


def data_bucket(
    scope: Construct,
    cid: str,
    purpose: str,
    key: kms.IKey,
    logs: s3.IBucket,
    *,
    bucket_key: bool,
    eventbridge: bool,
    lifecycle_rules: list[s3.LifecycleRule],
) -> s3.Bucket:
    """A data bucket, kept on a stack delete. eventbridge is set on the bucket itself, so no BucketNotificationsHandler
    Lambda (and no log group without a retention)."""
    # @secure_recommendation: KMS encryption, versioning, SSL enforced, access logs
    b = s3.Bucket(
        scope,
        cid,
        bucket_name=BUCKET_NAME.format(purpose=purpose, account=Aws.ACCOUNT_ID, region=Aws.REGION),
        encryption=s3.BucketEncryption.KMS,
        encryption_key=key,
        bucket_key_enabled=bucket_key,
        versioned=True,
        block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
        object_ownership=s3.ObjectOwnership.BUCKET_OWNER_ENFORCED,
        enforce_ssl=True,
        server_access_logs_bucket=logs,
        server_access_logs_prefix="logs/",
        lifecycle_rules=lifecycle_rules,
        removal_policy=RemovalPolicy.RETAIN,
    )
    if eventbridge:
        b.node.default_child.notification_configuration = s3.CfnBucket.NotificationConfigurationProperty(
            event_bridge_configuration=s3.CfnBucket.EventBridgeConfigurationProperty(event_bridge_enabled=True)
        )
    deny_sse_c(b)
    _namespace(b)
    return b


def retain_policies(*buckets: s3.Bucket) -> None:
    """DeletionPolicy Retain on the bucket policies. Call it after the last policy statement."""
    for b in buckets:
        if b.policy is not None:
            b.policy.apply_removal_policy(RemovalPolicy.RETAIN)


def metadata_key(scope: Construct, description: str) -> kms.Key:
    """The Region's S3 Metadata key, shared by every data bucket, as a configuration's key is fixed at create time. The
    queriers get Decrypt through the account delegation of the default key policy."""
    stack = Stack.of(scope)
    key = kms.Key(scope, "MetadataKey", enable_key_rotation=True, description=description)
    tables = f"arn:{stack.partition}:s3tables:{stack.region}:{stack.account}:bucket/aws-s3"
    key.add_to_resource_policy(
        iam.PolicyStatement(
            sid="S3MetadataTables",
            actions=["kms:GenerateDataKey", "kms:Decrypt"],
            resources=["*"],
            principals=[
                iam.ServicePrincipal("metadata.s3.amazonaws.com"),
                iam.ServicePrincipal("maintenance.s3tables.amazonaws.com"),
            ],
            conditions={"StringLike": {"kms:EncryptionContext:aws:s3:arn": f"{tables}/*"}},
        )
    )
    return key


def metadata_tables(bucket: s3.Bucket, key_arn: str, journal_days: int) -> None:
    """S3 Metadata journal and inventory tables. They hold key names, not objects."""
    enc = s3.CfnBucket.MetadataTableEncryptionConfigurationProperty(sse_algorithm="aws:kms", kms_key_arn=key_arn)
    bucket.node.default_child.metadata_configuration = s3.CfnBucket.MetadataConfigurationProperty(
        journal_table_configuration=s3.CfnBucket.JournalTableConfigurationProperty(
            record_expiration=s3.CfnBucket.RecordExpirationProperty(expiration="ENABLED", days=journal_days),
            encryption_configuration=enc,
        ),
        inventory_table_configuration=s3.CfnBucket.InventoryTableConfigurationProperty(
            configuration_state="ENABLED", encryption_configuration=enc
        ),
    )
